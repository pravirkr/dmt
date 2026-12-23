#include "fdmt_cuda_engine.cuh"

// CUDA FDMT engine: construction, path and memory planning.

namespace dmt::algorithms::detail::fdmt_cuda {

FDMTCudaEngine::FDMTCudaEngine(const plans::FDMTPlan& plan,
                               const detail::FDMTEngineConfig& cfg)
    : m_device_id(cfg.exec.device),
      m_use_box_smearing(cfg.use_box_smearing),
      m_int_tree(cfg.int_tree),
      m_mode(cfg.mode),
      m_nbeams(cfg.nbeams),
      m_plan(plan),
      m_host(cfg.exec.device) {
    if (m_nbeams == 0) {
        throw std::invalid_argument("FDMT (" DMT_GPU_NAME
                                    "): nbeams must be at least 1");
    }
    m_search_nbits = cfg.search_nbits;
    m_search_u32 =
        detail::int_search_fits_u32(m_plan, m_use_box_smearing, m_search_nbits);
    // Staggered subbands cross fused-group boundaries: fuse (and compute
    // direct levels) only below them.
    m_search_max_fuse =
        std::min(cfg.max_fuse_levels, m_plan.get_max_fuse_levels());
    m_search_upper = cfg.search_upper_levels;
    m_max_memory   = cfg.max_memory_bytes;
    m_max_top_ring = cfg.max_top_ring_bytes;
    m_path         = cfg.path;
    m_search_only  = cfg.search_only;
    // Automatic chunk: state within the fixed cache target when it fits,
    // else the budget rule.
    const SizeType elem = (m_search_nbits == 32 || m_search_u32)
                              ? sizeof(uint32_t)
                              : sizeof(uint64_t);
    const SizeType cached =
        cfg.chunk_nsamps == 0 ? detail::fdmt_gpu_cache_chunk(m_plan, cfg) : 0;
    m_chunk = cached != 0 ? cached
                          : detail::fdmt_chunk_nsamps(m_plan, m_mode, 1,
                                                      cfg.chunk_nsamps,
                                                      m_search_upper, elem);
    m_requested_fuse = cfg.fuse_levels;
    {
        // Deferred: every device buffer is sized here, allocated by
        // allocate().
        const gpu_utils::DeferScope defer(cfg.defer_allocation ? &m_pending
                                                               : nullptr);
        init_device_structures(cfg.fuse_levels);
    }
    if (m_mode == FDMTMode::kValid) {
        m_hist_hash = detail::fdmt_tree_history_hash(m_plan, m_nbeams,
                                                     m_use_box_smearing);
    }
    if (!cfg.defer_allocation) {
        run_kernel_setup();
        m_allocated = true;
    }
}

void FDMTCudaEngine::allocate() {
    if (m_allocated) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto planned = get_memory_usage();
    const auto before  = gpu_utils::device_memory_info();
    gpu_utils::check_free_memory("FDMT (" DMT_GPU_NAME ")", planned.total(),
                                 before, gpu_utils::kAdviceBudget);
    try {
        m_pending.materialize();
    } catch (const std::exception& e) {
        throw gpu_utils::allocation_failure("FDMT (" DMT_GPU_NAME ")",
                                            planned.total(), before, e,
                                            gpu_utils::kAdviceBudget);
    }
    if (m_fused) {
        bind_fused_pointers();
    }
    run_kernel_setup();
    const auto got = get_memory_usage();
    if (got.plan != planned.plan || got.state != planned.state ||
        got.history != planned.history || got.workspace != planned.workspace) {
        throw std::logic_error("FDMT (" DMT_GPU_NAME
                               "): allocation differs from the planned sizes");
    }
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): allocation failed");
    m_allocated = true;
}

void FDMTCudaEngine::init_device_structures(SizeType fuse_levels) {
    // Chunked execution (fdmt_chunk.hpp): the device tables describe rows
    // of the chunk length below the root (the root keeps the dmt
    // output's layout), so the kernels run unchanged on every chunk.
    const SizeType niters = m_plan.get_niters();
    const bool chunked    = m_chunk < m_plan.get_nsamps();
    plans::FDMTPlanContainer relaid =
        chunked
            ? detail::fdmt_relayout_container(m_plan.get_container(), niters,
                                              m_chunk, detail::kMaxFusedLevels)
            : plans::FDMTPlanContainer{};
    const gpu_utils::ScopedDevice dev(m_device_id);
    {
        // chan_dm plans: the level-0 boxes and their sweep order.
        const auto& pc = m_plan.get_container();
        m_chan_dm      = !pc.level0_boxes.empty();
        if (m_chan_dm) {
            std::vector<int> box0;
            box0.reserve(detail::kFDMTBoxInts * pc.level0_boxes.size());
            for (const auto& b : pc.level0_boxes) {
                box0.push_back(b.lag);
                box0.push_back(b.s);
                box0.push_back(b.point);
            }
            m_level0_box_d   = box0;
            m_level0_order_d = std::vector<int>(pc.level0_order.begin(),
                                                pc.level0_order.end());
        }
    }
    if (m_use_box_smearing) {
        // Level-0 box means (fdmt_box_weights.hpp), by |dt|: dyadic float
        // weights, and the packed-input rounding recipes on 2^-F.
        const auto weights = m_plan.get_box_weights();
        const auto box_max = weights.size();
        auto tables        = detail::make_fdmt_box_tables(
            weights, m_plan.get_box_fraction_bits(), m_plan.get_box_mean_bits(),
            m_search_nbits != 32);
        m_int_unit    = tables.int_unit;
        m_box_w_h     = std::move(tables.w_f32);
        m_box_w_d     = m_box_w_h;
        m_box_round_d = tables.round;
        for (const SizeType nbits : {1, 2, 4, 8, 16}) {
            // The rounding product's width is independent of the u32/u64
            // search state: it must hold S * mul + add (box_round_max()).
            m_box_round_u64[nbits] = !detail::box_round_fits_u32(
                bit_pack_utils::max_sample_value(nbits), box_max);
        }
    }

    // Precompute cumulative coordinate offsets per iteration
    const auto niters_plus_one = m_plan.get_niters() + 1;
    m_coords_sum_offsets.resize(niters_plus_one, 0);
    m_coords_copy_offsets.resize(niters_plus_one, 0);
    int sum_off  = 0;
    int copy_off = 0;
    for (size_t i = 0; i < niters_plus_one; ++i) {
        m_coords_sum_offsets[i]  = sum_off;
        m_coords_copy_offsets[i] = copy_off;
        sum_off +=
            static_cast<int>(m_plan.get_container().state_shape[i].ncoords_sum);
        copy_off += static_cast<int>(
            m_plan.get_container().state_shape[i].ncoords_copy);
    }

    m_float_levels.assign(m_plan.get_niters() + 1, Elem::kF32);
    for (const SizeType nbits : {1, 2, 4, 8, 16}) {
        m_int_levels[nbits] =
            detail::int_tree_level_types(m_plan, m_use_box_smearing, nbits);
    }
    m_levels_d.resize(m_plan.get_niters() + 1);
    const auto& pc_init = chunked ? relaid : m_plan.get_container();
    // The path follows the float rule (float-sized tiles) for every search
    // width; a uint64_t integer search then sizes its tiles by its element.
    configure_fusion(pc_init, fuse_levels);
    configure_direct(fuse_levels);
    if (m_fused && m_search_nbits != 32 && !m_search_u32) {
        configure_fusion(pc_init, fuse_levels, sizeof(uint64_t));
    }
    configure_top(relaid);
    if (m_search_nbits != 32) {
        const SizeType full_bytes =
            m_search_u32 ? sizeof(uint32_t) : sizeof(uint64_t);
        m_search_level_bytes.assign(niters + 1, full_bytes);
        if (!(m_direct && m_direct->skewed)) {
            const auto level_max = detail::int_search_level_max(
                m_plan, m_use_box_smearing, m_search_nbits);
            const SizeType searched =
                niters - (m_search_upper ? m_plan.get_subband_depth() : 0);
            const SizeType sink_min = searched > 0 ? searched - 1 : 0;
            const SizeType top_lim  = m_top ? m_top->level : niters;
            const SizeType cap      = std::min(sink_min, top_lim);
            SizeType cur_bytes      = 1;
            for (SizeType l = 0; l < cap; ++l) {
                const SizeType need = level_max[l] <= 0xFFU     ? SizeType{1}
                                      : level_max[l] <= 0xFFFFU ? SizeType{2}
                                                                : full_bytes;
                cur_bytes           = std::max(cur_bytes, need);
                m_search_level_bytes[l] = cur_bytes;
            }
        }
    }
    if (m_direct && m_direct->skewed) {
        for (const SizeType nbits : {1, 2, 4, 8, 16}) {
            m_int_levels[nbits].assign(niters + 1, Elem::kF32);
        }
    }
    const auto& pc =
        !relaid.state_shape.empty() ? relaid : m_plan.get_container();
    m_row_len0                      = pc.state_shape[0].nsamps;
    m_half_elems                    = 0;
    SizeType max_active_level_elems = 0;
    for (SizeType l = 0; l < niters; ++l) {
        if (m_direct && m_direct->skewed && l < m_direct->levels) {
            continue;
        }
        const bool is_win_top = m_direct && m_direct->skewed && m_top &&
                                m_top->skewed && m_top->target == niters &&
                                m_top->windowed && l == m_top->level;
        if (is_win_top) {
            max_active_level_elems =
                std::max(max_active_level_elems, pc.state_shape[l].nelements);
            continue;
        }
        if (m_direct && m_direct->skewed && m_top && m_top->skewed &&
            m_top->target == niters && !m_top->windowed && l > m_top->level) {
            continue;
        }
        const bool skew_level = m_direct && m_direct->skewed && m_top &&
                                (l <= m_top->level || m_top->windowed);
        const SizeType elems =
            skew_level
                ? pc.state_shape[l].nelements
                : (m_search_upper
                       ? detail::fdmt_regular_coords(m_plan.get_container(), l)
                       : pc.state_shape[l].ncoords) *
                      pc.state_shape[l].nsamps;
        m_half_elems           = std::max(m_half_elems, elems);
        max_active_level_elems = std::max(max_active_level_elems, elems);
    }
    check_int32_extents(max_active_level_elems);
    // The two state halves: level l < niters lives in half l % 2; sized for
    // 1 active beam (execute() and execute_search() run beam-by-beam; stepper
    // reset() grows lazily if m_nbeams > 1).
    m_state_internal_d.resize(
        ((m_search_nbits == 32 || m_search_u32) ? 2 : 4) * m_half_elems, 0.0F);
    if (m_mode == FDMTMode::kValid && !((m_direct && m_direct->skewed) ||
                                        (m_search_nbits != 32 && m_direct))) {
        const auto hist_size = m_nbeams * m_plan.get_history_size();
        m_history_a_d.resize(hist_size, 0.0F);
        m_history_b_d.resize(hist_size, 0.0F);
    }
    plans::transfer_fdmt_plan_to_device(pc, m_plan_d);
    if (m_mode == FDMTMode::kValid) {
        // FIFOs for the fused levels, a ring above (see m_tree_fifo_d).
        // Ordinary non-skewed FDMT allocates the full tree ring at
        // construction so save_history()/load_history(), stepper and
        // packed-fallback calls never allocate mid-stream; search-only and
        // skewed engines keep only their active ring levels.
        const auto tree = m_plan.get_tree_history_size();
        m_fifo_levels = m_fused ? static_cast<SizeType>(m_fused->args.fuse) : 0;
        m_fifo_size   = tree_history_through(m_fifo_levels);
        const bool need_full_ring =
            m_search_nbits == 32 && !m_search_only && !skew_history();
        if (need_full_ring) {
            m_ring_low_base       = m_fifo_size;
            m_ring_low_size       = tree - m_fifo_size;
            m_ring_high_orig_base = tree;
            m_ring_size           = tree - m_fifo_size;
            m_full_tree_ring      = true;
            check_tree_ring_extent(tree);
        } else {
            const SizeType low_first =
                m_direct ? (m_direct->levels + 1) : (m_fifo_levels + 1);
            const SizeType low_last = m_top ? m_top->level : niters;
            m_ring_low_base         = tree_history_through(low_first - 1);
            m_ring_low_size =
                (m_direct && m_direct->skewed && m_top)
                    ? 0
                    : (low_last >= low_first
                           ? tree_history_through(low_last) - m_ring_low_base
                           : 0);
            m_ring_high_orig_base = (m_top && m_top->target < niters)
                                        ? tree_history_through(m_top->target)
                                        : tree;
            const SizeType ring_high_size = tree - m_ring_high_orig_base;
            m_ring_size                   = m_ring_low_size + ring_high_size;
            m_full_tree_ring              = (m_ring_size == tree - m_fifo_size);
            check_tree_ring_extent(ring_high_size > 0 ? tree
                                   : m_ring_low_size > 0
                                       ? m_ring_low_base + m_ring_low_size
                                       : m_fifo_size);
        }
        // The integer search's FIFOs hold its uint32_t / uint64_t state in
        // top_words() floats per element (kernel_fused_levels).
        for (auto& fifo : m_tree_fifo_d) {
            fifo.resize(top_words() * m_nbeams * m_fifo_size, 0.0F);
        }
        if (m_search_nbits == 32) {
            m_tree_ring_d.resize(m_nbeams * m_ring_size, 0.0F);
        } else if (m_search_u32) {
            m_integer32_ring.resize(m_nbeams * m_ring_size, 0);
        } else {
            m_integer_ring.resize(m_nbeams * m_ring_size, 0);
        }
        if (m_search_only) {
            // Host-memory execute_search() stages one beam and one chunk at a
            // time.
            const SizeType rows = m_plan.get_nchans();
            if (m_search_nbits == 32) {
                m_search_in_f32_d.resize(rows * m_chunk);
            } else {
                m_search_in_packed_d.resize(
                    rows *
                    bit_pack_utils::packed_row_bytes(m_chunk, m_search_nbits));
            }
        }
    }
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): constructor failed");
}

std::string FDMTCudaEngine::summary() const {
    const auto mem = get_memory_usage();
    const auto mib = [](SizeType b) {
        return static_cast<double>(b) / 1048576.0;
    };
    const auto summary = fmt::format(
        "*** FDMT (" DMT_GPU_NAME ") ***\n"
        "Mode: {}, device {}, nbeams {}, chunk {} of {} samples, "
        "fuse_levels {}, int_tree {}\n"
        "Path: {}\n"
        "Device memory: plan {:.1f} MiB, state {:.1f} MiB, history {:.1f} "
        "MiB, workspace {:.1f} MiB (total {:.1f} MiB); output buffer "
        "{:.1f} MiB "
        "per execute()\n",
        fdmt_mode_to_string(m_mode), m_device_id, m_nbeams, m_chunk,
        m_plan.get_nsamps(), get_fuse_levels(), m_int_tree, selected_path(),
        mib(mem.plan), mib(mem.state), mib(mem.history), mib(mem.workspace),
        mib(mem.plan + mem.state + mem.history + mem.workspace),
        mib(mem.output));
    return m_plan.summary() + summary;
}

std::string FDMTCudaEngine::search_path() const {
    std::string path;
    if (m_direct) {
        path = fmt::format("{}direct levels 0-{}",
                           m_direct->skewed ? "skewed " : "", m_direct->levels);
    }
    if (m_top && m_top->windowed) {
        path += fmt::format("{}batched mid levels {}-{}, windowed top "
                            "{} -> {}",
                            path.empty() ? "" : ", ",
                            m_direct ? m_direct->levels : 0, m_top->level,
                            m_top->level, m_top->target);
    } else if (m_top) {
        path += fmt::format("{}direct top {} -> {}", path.empty() ? "" : ", ",
                            m_top->level, m_top->target);
    }
    return path;
}

FDMTMemoryUsage FDMTCudaEngine::get_memory_usage() const noexcept {
    const auto coord_bytes = [](const plans::FDMTCoordD& c) {
        return (c.nsamps.size() + c.buf_offset.size() + c.offset.size() +
                c.tail_buf_offset.size() + c.tail_nsamps.size() +
                c.head_buf_offset.size() + c.head_nsamps.size() +
                c.hist_offset.size()) *
               sizeof(int);
    };
    const auto copy_coord_bytes = [](const plans::FDMTCoordCopyD& c) {
        return (c.nsamps.size() + c.buf_offset.size() +
                c.tail_buf_offset.size() + c.tail_nsamps.size()) *
               sizeof(int);
    };
    const auto& g0 = m_plan_d.grids0;
    const SizeType plan_bytes =
        coord_bytes(m_plan_d.coordinates_sum) +
        copy_coord_bytes(m_plan_d.coordinates_copy) +
        ((g0.dt_grid.size() + g0.ndt.size() + g0.coord_offset.size() +
          m_level0_box_d.size() + m_level0_order_d.size()) *
         sizeof(int)) +
        (m_box_w_d.size() * sizeof(float)) +
        (m_box_round_d.size() * sizeof(detail::FDMTBoxRound));
    SizeType fused_bytes = 0;
    if (m_fused) {
        fused_bytes = (m_fused->group_info.size() + m_fused->coords.size() +
                       m_fused->dt_grid0.size() + m_fused->ndt0.size() +
                       m_fused->coord_offset0.size() + m_fused->box0.size() +
                       m_fused->order0.size()) *
                      sizeof(int);
    }
    return {
        .plan    = plan_bytes,
        .state   = m_state_internal_d.size() * sizeof(float),
        .history = (m_history_a_d.size() + m_history_b_d.size() +
                    m_tree_fifo_d[0].size() + m_tree_fifo_d[1].size() +
                    m_tree_ring_d.size() + (m_top ? m_top->ring.size() : 0)) *
                       sizeof(float) +
                   windowed_top_bytes() + direct_window_bytes() +
                   m_integer_ring.size() * sizeof(uint64_t) +
                   m_integer32_ring.size() * sizeof(uint32_t),
        // Fused or direct tables, the host execute_search() chunk, plus the
        // host-execute() staging once allocated.
        .workspace =
            fused_bytes + direct_workspace_bytes() + top_workspace_bytes() +
            (m_search_in_f32_d.size() * sizeof(float)) +
            m_search_in_packed_d.size() +
            (m_stage_wf_f32_d.size() * sizeof(float)) +
            m_stage_wf_packed_d.size() + (m_stage_dmt_d.size() * sizeof(float)),
        .output = m_nbeams * m_plan.get_dmt_size() * sizeof(float),
        .pinned = m_host.pinned_bytes(),
    };
}

void FDMTCudaEngine::check_int32_extents(
    SizeType max_active_level_elems) const {
    constexpr auto kMax =
        static_cast<SizeType>(std::numeric_limits<int32_t>::max());
    const auto check = [&](SizeType value, std::string_view what) {
        if (value > kMax) {
            throw std::invalid_argument(fmt::format(
                "FDMT (" DMT_GPU_NAME
                "): per-beam {} ({} elements) exceeds the 32-bit "
                "index range of the " DMT_GPU_NAME
                " backend ({}); use a smaller "
                "chunk_nsamps or block (nsamps), or fewer DM trials",
                what, value, kMax));
        }
    };
    check(std::max(m_half_elems, max_active_level_elems), "state level");
    if (!m_search_only) {
        // The search consumes chunk-sized levels; only a root-writing
        // execute indexes the full-block output plane.
        check(m_plan.get_dmt_size(), "output");
    }
    check(m_plan.get_nchans() * m_plan.get_nsamps(), "waterfall");
    check(m_plan.get_history_size(), "level-0 history");
}

void FDMTCudaEngine::check_root_output() const {
    if (m_search_only) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): this engine was built for the search only and "
            "writes no root output");
    }
}

void FDMTCudaEngine::check_tree_ring_extent(SizeType ring_elems) {
    if (ring_elems >
        static_cast<SizeType>(std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument(fmt::format(
            "FDMT (" DMT_GPU_NAME
            "): per-beam tree history ({} elements) exceeds the "
            "unsigned 32-bit index range of the CUDA backend ({}); use "
            "fewer DM trials or a lower maximum DM",
            ring_elems, std::numeric_limits<uint32_t>::max()));
    }
}

void FDMTCudaEngine::run_kernel_setup() {
    if (m_direct) {
        for (const auto& setup : m_direct->kernel_setup) {
            setup();
        }
        m_direct->kernel_setup.clear();
    }
    if (m_fused && m_fused->smem_bytes > kDefaultSmemBytes - 1024) {
        setup_fused_smem(m_fused->smem_bytes);
    }
}

SizeType FDMTCudaEngine::max_optin_smem_bytes() const {
    return gpu_utils::max_shared_mem_per_block(
        m_device_id, "FDMT (" DMT_GPU_NAME "): shared memory limit");
}

SizeType FDMTCudaEngine::auto_smem_bytes() const {
    // Fixed per-block scratch budget (24 KiB) so automatic fuse depth and
    // BeamState layouts depend on arguments alone; lowered only when the
    // kernel cannot launch on the device.
    constexpr SizeType kAutoSmemBudget = SizeType{24} << 10;
    return std::min({kAutoSmemBudget, kDefaultSmemBytes, fused_smem_limit()});
}

void FDMTCudaEngine::configure_fusion(const plans::FDMTPlanContainer& pc,
                                      SizeType requested,
                                      SizeType elem_bytes) {
    m_fused.reset();
    const SizeType niters  = m_plan.get_niters();
    const SizeType deepest = std::min(
        {niters, SizeType{detail::kMaxFusedLevels}, m_search_max_fuse});
    if (requested == 0 || deepest == 0) {
        return;
    }
    const bool automatic  = requested == kFDMTAutoFuse;
    const SizeType budget = auto_smem_bytes();
    const SizeType optin  = automatic ? budget : fused_smem_limit();
    // The tile plan counts float-sized elements.
    const SizeType per_float = elem_bytes / sizeof(float);
    for (SizeType f = automatic ? deepest : std::min(requested, deepest);
         f >= 1; --f) {
        const auto plan = detail::build_fused_tile_plan(pc, niters, f);
        // Never wider than the (32-rounded) level-F row itself.
        const int max_tile =
            std::min(kMaxTile, ((plan.ntiles_nsamps + 31) / 32) * 32);
        int tile = plan.max_tile_nsamps(budget / per_float, max_tile);
        if (automatic) {
            const int min_tile = std::min(kMinAutoTile, max_tile);
            if (tile < min_tile || 2 * plan.max_level0_halo > tile) {
                continue;
            }
        } else if (tile < 64) {
            tile = std::max(tile,
                            plan.max_tile_nsamps(optin / per_float, max_tile));
        }
        if (tile > 0) {
            adopt_fused_plan(plan, tile, elem_bytes);
            return;
        }
    }
}

void FDMTCudaEngine::adopt_fused_plan(const detail::FDMTFusedTilePlan& plan,
                                      int tile,
                                      SizeType elem_bytes) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    auto fused           = std::make_unique<FusedLevelsD>();
    fused->group_info    = plan.group_info;
    fused->coords        = plan.coords;
    fused->dt_grid0      = plan.dt_grid0;
    fused->ndt0          = plan.ndt0;
    fused->coord_offset0 = plan.coord_offset0;
    fused->box0          = plan.box0;
    fused->order0        = plan.order0;
    const auto hist_len =
        static_cast<int>(m_plan.get_container().state_shape[0].dt_max);
    // Pointers are bound below (bind_fused_pointers()).
    fused->args = detail::make_fused_tile_args(
        plan, tile, hist_len, nullptr, nullptr, nullptr, nullptr, nullptr, {});
    const auto [cap_a, cap_b] = plan.smem_floats(tile);
    fused->smem_bytes         = (cap_a + cap_b) * elem_bytes;
    fused->tile               = tile;
    fused->ntiles             = (plan.ntiles_nsamps + tile - 1) / tile;
    fused->ngroups            = plan.ngroups;
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): fused plan upload failed");
    logging::debug("FDMT (" DMT_GPU_NAME
                   "): fusing levels 0..{} (tile {} samples, {} "
                   "groups, {} B shared)",
                   plan.fuse, tile, plan.ngroups, fused->smem_bytes);
    m_fused = std::move(fused);
    bind_fused_pointers();
}

void FDMTCudaEngine::bind_fused_pointers() {
    auto& f        = *m_fused;
    const auto ptr = [](const auto& v) {
        return v.empty() ? nullptr : thrust::raw_pointer_cast(v.data());
    };
    f.args.group_info    = ptr(f.group_info);
    f.args.coords        = ptr(f.coords);
    f.args.dt_grid0      = ptr(f.dt_grid0);
    f.args.ndt0          = ptr(f.ndt0);
    f.args.coord_offset0 = ptr(f.coord_offset0);
    f.args.box0          = ptr(f.box0);
    f.args.order0        = ptr(f.order0);
    f.args.box           = box_means(0);
}

void FDMTCudaEngine::configure_skewed_direct_and_mid(
    plans::FDMTPlanContainer& relaid,
    detail::FDMTDirectTopPlan& top_plan,
    const detail::FDMTSkewWindows* win,
    const detail::FDMTSkewWindows* top_win) {
    if (relaid.state_shape.empty()) {
        relaid = detail::fdmt_relayout_container(m_plan.get_container(),
                                                 m_plan.get_niters(), m_chunk,
                                                 detail::kMaxFusedLevels);
    }
    const auto& pc       = m_plan.get_container();
    const SizeType k     = kDirectLevels;
    const SizeType top_k = top_plan.level;
    std::vector<std::vector<int32_t>> s_lo(top_k + 1);
    std::vector<std::vector<int32_t>> s_hi(top_k + 1);
    for (SizeType l = k; l <= top_k; ++l) {
        s_lo[l].assign(pc.state_shape[l].ncoords, INT32_MAX);
        s_hi[l].assign(pc.state_shape[l].ncoords, -1);
    }
    if (win != nullptr) {
        for (SizeType l = k; l <= top_k; ++l) {
            for (SizeType r = 0; r < pc.state_shape[l].ncoords; ++r) {
                if (win->used(l, r)) {
                    s_lo[l][r] = static_cast<int32_t>(win->s_lo[l][r]);
                    s_hi[l][r] = static_cast<int32_t>(win->s_hi[l][r]);
                }
            }
        }
    } else {
        for (SizeType r = 0; r < pc.state_shape[top_k].ncoords; ++r) {
            if (top_plan.row_s_hi[r] >= 0) {
                s_lo[top_k][r] = top_plan.row_s_lo[r];
                s_hi[top_k][r] = top_plan.row_s_lo[r];
            }
        }
    }
    for (SizeType l = top_k; l > k && win == nullptr; --l) {
        const auto in_stride  = pc.state_shape[l - 1].nsamps;
        const auto out_stride = pc.state_shape[l].nsamps;
        for (const auto& c : pc.coordinates_copy[l]) {
            const auto p = c.buf_offset / out_stride;
            const auto t = c.tail_buf_offset / in_stride;
            if (s_hi[l][p] < 0) {
                continue;
            }
            s_lo[l - 1][t] = std::min(s_lo[l - 1][t], s_lo[l][p]);
            s_hi[l - 1][t] = std::max(s_hi[l - 1][t], s_hi[l][p]);
        }
        for (const auto& c : pc.coordinates_sum[l]) {
            const auto p = c.buf_offset / out_stride;
            const auto t = c.tail_buf_offset / in_stride;
            const auto h = c.head_buf_offset / in_stride;
            const auto d = static_cast<int32_t>(c.delay);
            if (s_hi[l][p] < 0) {
                continue;
            }
            s_lo[l - 1][t] = std::min(s_lo[l - 1][t], s_lo[l][p]);
            s_hi[l - 1][t] = std::max(s_hi[l - 1][t], s_hi[l][p]);
            s_lo[l - 1][h] = std::min(s_lo[l - 1][h], s_lo[l][p] + d);
            s_hi[l - 1][h] = std::max(s_hi[l - 1][h], s_hi[l][p] + d);
        }
    }
    m_level_max_extra.assign(m_plan.get_niters() + 1, 0);
    std::vector<std::vector<int32_t>> sp(top_k + 1);
    for (SizeType l = k; l <= top_k; ++l) {
        sp[l].assign(pc.state_shape[l].ncoords, 0);
        for (SizeType r = 0; r < pc.state_shape[l].ncoords; ++r) {
            if (s_hi[l][r] >= 0) {
                sp[l][r]             = s_hi[l][r] - s_lo[l][r];
                m_level_max_extra[l] = std::max(
                    m_level_max_extra[l], static_cast<SizeType>(sp[l][r]));
            }
        }
    }
    const SizeType ngrids_top = pc.grids[top_k].size();
    for (SizeType f = 0; f < top_plan.out_row.size(); ++f) {
        std::ranges::stable_sort(
            top_plan.leaves.begin() + top_plan.leaf_off[f],
            top_plan.leaves.begin() + top_plan.leaf_off[f + 1], {},
            [](const detail::FDMTDirectTopLeaf& lf) { return lf.row; });
    }
    SizeType nbatches =
        ((win != nullptr || (!m_search_upper && top_plan.target_ring)) &&
         ngrids_top >= 24)
            ? 24
            : 1;
    std::vector<std::vector<SizeType>> batch_grid(top_k + 1);
    std::vector<std::vector<SizeType>> batch_coord(top_k + 1);
    const auto build_batch_bounds = [&](SizeType nb) {
        std::vector<SizeType> top_bounds(nb + 1, 0);
        top_bounds[nb] = ngrids_top;
        if (nb > 1) {
            const SizeType ngrids_k = pc.grids[k].size();
            std::vector<SizeType> cum_w(ngrids_top + 1, 0);
            for (SizeType g = 0; g < ngrids_top; ++g) {
                const SizeType gk0 = std::min(ngrids_k, g << (top_k - k));
                const SizeType gk1 = std::min(ngrids_k, (g + 1) << (top_k - k));
                const SizeType c0  = gk0 < ngrids_k
                                         ? pc.grids[k][gk0].coord_offset
                                         : pc.state_shape[k].ncoords;
                const SizeType c1  = gk1 < ngrids_k
                                         ? pc.grids[k][gk1].coord_offset
                                         : pc.state_shape[k].ncoords;
                SizeType w         = 1;
                for (SizeType r = c0; r < c1; ++r) {
                    if (s_hi[k][r] >= 0) {
                        w += m_chunk + static_cast<SizeType>(sp[k][r]);
                    }
                }
                cum_w[g + 1] = cum_w[g] + w;
            }
            const SizeType total_w = cum_w[ngrids_top];
            for (SizeType b = 1; b < nb; ++b) {
                const SizeType target_w = (b * total_w) / nb;
                SizeType g              = top_bounds[b - 1] + 1;
                const SizeType max_g    = ngrids_top - (nb - b);
                while (g < max_g && cum_w[g] < target_w) {
                    ++g;
                }
                top_bounds[b] = g;
            }
        }
        for (SizeType l = k; l <= top_k; ++l) {
            batch_grid[l].resize(nb + 1, 0);
            batch_coord[l].resize(nb + 1, 0);
            const SizeType ngrids_l = pc.grids[l].size();
            for (SizeType b = 0; b <= nb; ++b) {
                const SizeType g_top = top_bounds[b];
                const SizeType g_l =
                    (b == nb) ? ngrids_l
                              : std::min(ngrids_l, g_top << (top_k - l));
                batch_grid[l][b]  = g_l;
                batch_coord[l][b] = (g_l < ngrids_l)
                                        ? pc.grids[l][g_l].coord_offset
                                        : pc.state_shape[l].ncoords;
            }
        }
    };
    build_batch_bounds(nbatches);
    if (nbatches > 1) {
        bool valid_batches = true;
        for (SizeType f = 0; f < top_plan.out_row.size() && valid_batches;
             ++f) {
            const auto f0 = static_cast<SizeType>(top_plan.leaf_off[f]);
            const auto f1 = static_cast<SizeType>(top_plan.leaf_off[f + 1]);
            if (f1 - f0 != ngrids_top) {
                valid_batches = false;
                break;
            }
            for (SizeType b = 0; b < nbatches && valid_batches; ++b) {
                const auto c_lo = batch_coord[top_k][b];
                const auto c_hi = batch_coord[top_k][b + 1];
                for (SizeType m = batch_grid[top_k][b];
                     m < batch_grid[top_k][b + 1]; ++m) {
                    const auto r =
                        static_cast<SizeType>(top_plan.leaves[f0 + m].row);
                    if (r < c_lo || r >= c_hi) {
                        valid_batches = false;
                        break;
                    }
                }
            }
        }
        for (SizeType l = k + 1; l <= top_k && valid_batches; ++l) {
            const SizeType orig_in  = pc.state_shape[l - 1].nsamps;
            const SizeType orig_out = pc.state_shape[l].nsamps;
            SizeType b_cur          = 0;
            for (const auto& o : pc.coordinates_copy[l]) {
                const auto p = o.buf_offset / orig_out;
                const auto t = o.tail_buf_offset / orig_in;
                if (p < batch_coord[l][b_cur]) {
                    valid_batches = false;
                    break;
                }
                while (b_cur < nbatches && p >= batch_coord[l][b_cur + 1]) {
                    ++b_cur;
                }
                if (b_cur >= nbatches || t < batch_coord[l - 1][b_cur] ||
                    t >= batch_coord[l - 1][b_cur + 1]) {
                    valid_batches = false;
                    break;
                }
            }
            b_cur = 0;
            for (const auto& o : pc.coordinates_sum[l]) {
                const auto p = o.buf_offset / orig_out;
                const auto t = o.tail_buf_offset / orig_in;
                const auto h = o.head_buf_offset / orig_in;
                if (p < batch_coord[l][b_cur]) {
                    valid_batches = false;
                    break;
                }
                while (b_cur < nbatches && p >= batch_coord[l][b_cur + 1]) {
                    ++b_cur;
                }
                if (b_cur >= nbatches || t < batch_coord[l - 1][b_cur] ||
                    t >= batch_coord[l - 1][b_cur + 1] ||
                    h < batch_coord[l - 1][b_cur] ||
                    h >= batch_coord[l - 1][b_cur + 1]) {
                    valid_batches = false;
                    break;
                }
            }
        }
        if (!valid_batches) {
            nbatches = 1;
            build_batch_bounds(1);
        }
    }
    build_skewed_direct_from_windows(s_hi[k], sp[k], batch_grid[k]);
    if (!m_direct || !m_direct->skewed) {
        m_level_max_extra.clear();
        return;
    }
    m_skew_nbatches = nbatches;
    m_skew_batch_top_grid.resize(nbatches + 1, 0);
    for (SizeType b = 0; b <= nbatches; ++b) {
        m_skew_batch_top_grid[b] = static_cast<int>(batch_grid[top_k][b]);
    }
    m_skew_batch_sum_off.assign(top_k + 1, {});
    m_skew_batch_copy_off.assign(top_k + 1, {});
    relaid.state_shape[k].nsamps    = m_chunk + m_level_max_extra[k];
    relaid.state_shape[k].nelements = m_direct->total_elems;
    std::vector<std::vector<SizeType>> row_off(top_k + 1);
    row_off[k].resize(m_direct->row_off.size());
    for (SizeType r = 0; r < m_direct->row_off.size(); ++r) {
        row_off[k][r] = static_cast<SizeType>(m_direct->row_off[r]);
    }
    for (SizeType l = k + 1; l <= top_k; ++l) {
        const SizeType orig_in  = pc.state_shape[l - 1].nsamps;
        const SizeType orig_out = pc.state_shape[l].nsamps;
        const SizeType ncoords  = pc.state_shape[l].ncoords;
        row_off[l].resize(ncoords, 0);
        if (l == top_k && win != nullptr) {
            // Whole level in its own buffer (DirectTopD::win_top): each
            // row's full window (`top_win`), the batches writing its
            // newest samples after the carried spread.
            SizeType off = 0;
            for (SizeType p = 0; p < ncoords; ++p) {
                const SizeType full =
                    top_win->used(l, p) ? top_win->spread(l, p) : 0;
                row_off[l][p] = off + full;
                if (s_hi[l][p] >= 0) {
                    off += m_chunk + full;
                }
            }
            relaid.state_shape[l].nsamps    = m_chunk + m_level_max_extra[l];
            relaid.state_shape[l].nelements = off;
        } else if (l == top_k) {
            SizeType max_used_rows = 0;
            std::vector<int32_t> remap(ncoords, -1);
            for (SizeType b = 0; b < nbatches; ++b) {
                SizeType used_rows = 0;
                for (SizeType p = batch_coord[l][b]; p < batch_coord[l][b + 1];
                     ++p) {
                    row_off[l][p] = used_rows * m_chunk;
                    if (s_hi[l][p] >= 0) {
                        remap[p] = static_cast<int32_t>(used_rows);
                        ++used_rows;
                    }
                }
                max_used_rows = std::max(max_used_rows, used_rows);
            }
            for (auto& lf : top_plan.leaves) {
                lf.row = remap[static_cast<SizeType>(lf.row)];
            }
            if (!top_plan.target_ring) {
                std::vector<int32_t> new_ring_len(max_used_rows, 0);
                std::vector<int64_t> new_ring_off(max_used_rows, 0);
                for (SizeType p = 0; p < ncoords; ++p) {
                    if (remap[p] >= 0) {
                        const auto u    = static_cast<SizeType>(remap[p]);
                        new_ring_len[u] = top_plan.ring_len[p];
                        new_ring_off[u] = top_plan.ring_off[p];
                    }
                }
                top_plan.ring_len = std::move(new_ring_len);
                top_plan.ring_off = std::move(new_ring_off);
            }
            relaid.state_shape[l].nsamps    = m_chunk;
            relaid.state_shape[l].nelements = max_used_rows * m_chunk;
        } else {
            SizeType max_off = 0;
            for (SizeType b = 0; b < nbatches; ++b) {
                SizeType off = 0;
                for (SizeType p = batch_coord[l][b]; p < batch_coord[l][b + 1];
                     ++p) {
                    row_off[l][p] = off;
                    if (s_hi[l][p] >= 0) {
                        off += m_chunk + static_cast<SizeType>(sp[l][p]);
                    }
                }
                max_off = std::max(max_off, off);
            }
            relaid.state_shape[l].nsamps    = m_chunk + m_level_max_extra[l];
            relaid.state_shape[l].nelements = max_off;
        }
        m_skew_batch_copy_off[l].resize(nbatches + 1, 0);
        m_skew_batch_sum_off[l].resize(nbatches + 1, 0);
        SizeType i_copy = 0;
        SizeType i_sum  = 0;
        for (SizeType b = 0; b <= nbatches; ++b) {
            const SizeType c_lim = batch_coord[l][b];
            while (i_copy < pc.coordinates_copy[l].size() &&
                   (pc.coordinates_copy[l][i_copy].buf_offset / orig_out) <
                       c_lim) {
                ++i_copy;
            }
            m_skew_batch_copy_off[l][b] = static_cast<int>(i_copy);
            while (i_sum < pc.coordinates_sum[l].size() &&
                   (pc.coordinates_sum[l][i_sum].buf_offset / orig_out) <
                       c_lim) {
                ++i_sum;
            }
            m_skew_batch_sum_off[l][b] = static_cast<int>(i_sum);
        }
        relaid.state_shape[l].dt_max = 0;
        for (SizeType i = 0; i < relaid.coordinates_copy[l].size(); ++i) {
            auto& c                = relaid.coordinates_copy[l][i];
            const auto& o          = pc.coordinates_copy[l][i];
            const auto p           = o.buf_offset / orig_out;
            const auto t           = o.tail_buf_offset / orig_in;
            const bool used        = s_hi[l][p] >= 0;
            const SizeType extra_p = used ? static_cast<SizeType>(sp[l][p]) : 0;
            const SizeType shift_t =
                (used && s_hi[l - 1][t] >= s_hi[l][p])
                    ? static_cast<SizeType>(s_hi[l - 1][t] - s_hi[l][p])
                    : 0;
            c.nsamps          = used ? (m_chunk + extra_p) : 0;
            c.buf_offset      = row_off[l][p];
            c.tail_buf_offset = row_off[l - 1][t] + shift_t;
            c.tail_nsamps     = c.nsamps;
        }
        for (SizeType i = 0; i < relaid.coordinates_sum[l].size(); ++i) {
            auto& c                = relaid.coordinates_sum[l][i];
            const auto& o          = pc.coordinates_sum[l][i];
            const auto p           = o.buf_offset / orig_out;
            const auto t           = o.tail_buf_offset / orig_in;
            const auto h           = o.head_buf_offset / orig_in;
            const auto d           = static_cast<int32_t>(o.delay);
            const bool used        = s_hi[l][p] >= 0;
            const SizeType extra_p = used ? static_cast<SizeType>(sp[l][p]) : 0;
            const SizeType shift_t =
                (used && s_hi[l - 1][t] >= s_hi[l][p])
                    ? static_cast<SizeType>(s_hi[l - 1][t] - s_hi[l][p])
                    : 0;
            const SizeType shift_h =
                (used && s_hi[l - 1][h] >= s_hi[l][p] + d)
                    ? static_cast<SizeType>(s_hi[l - 1][h] - (s_hi[l][p] + d))
                    : 0;
            c.nsamps          = used ? (m_chunk + extra_p) : 0;
            c.buf_offset      = row_off[l][p];
            c.tail_buf_offset = row_off[l - 1][t] + shift_t;
            c.tail_nsamps     = c.nsamps;
            c.head_buf_offset = row_off[l - 1][h] + shift_h;
            c.head_nsamps     = c.nsamps;
            c.delay           = 0;
        }
    }
}

bool FDMTCudaEngine::configure_windowed_top(plans::FDMTPlanContainer& relaid,
                                            SizeType top_k) {
    const auto& pc           = m_plan.get_container();
    const SizeType root      = m_plan.get_niters();
    const SizeType k         = kDirectLevels;
    const SizeType sub_depth = m_plan.get_subband_depth();
    const auto win = detail::compute_skew_windows(m_plan, k, sub_depth);
    // Levels k..top_k compute only level top_k's n newest samples
    // (local windows); each level-top_k row carries the rest of its
    // window, spread(top_k, r) samples, over from the previous chunk
    // (as FDMTSkewCpu's level-F ring).
    const auto local =
        detail::compute_local_skew_windows(m_plan, win, k, top_k);
    detail::FDMTDirectTopPlan mid;
    mid.level  = top_k;
    mid.skewed = true;
    configure_skewed_direct_and_mid(relaid, mid, &local, &win);
    if (!m_direct || !m_direct->skewed) {
        m_level_max_extra.clear();
        return false;
    }
    const auto spread = [&](SizeType l, SizeType r) {
        return win.used(l, r) ? win.s_hi[l][r] - win.s_lo[l][r] : SizeType{0};
    };
    // Row offsets of levels top_k .. root: whole levels; the root's rows
    // m_chunk apart (its trials buffer).
    std::vector<std::vector<SizeType>> row_off(root + 1);
    for (SizeType l = top_k; l <= root; ++l) {
        const SizeType n = pc.state_shape[l].ncoords;
        row_off[l].assign(n, 0);
        SizeType off   = 0;
        SizeType extra = 0;
        for (SizeType r = 0; r < n; ++r) {
            if (l == root) {
                row_off[l][r] = r * m_chunk;
                continue;
            }
            row_off[l][r] = off;
            if (win.used(l, r)) {
                off += m_chunk + spread(l, r);
                extra = std::max(extra, spread(l, r));
            }
        }
        if (l > top_k) {
            m_level_max_extra[l]            = l == root ? 0 : extra;
            relaid.state_shape[l].nsamps    = m_chunk + m_level_max_extra[l];
            relaid.state_shape[l].nelements = l == root ? n * m_chunk : off;
            relaid.state_shape[l].dt_max    = 0;
        }
    }
    for (SizeType l = top_k + 1; l <= root; ++l) {
        const SizeType orig_in  = pc.state_shape[l - 1].nsamps;
        const SizeType orig_out = pc.state_shape[l].nsamps;
        const auto place = [&](plans::FDMTCoord& c, const plans::FDMTCoord& o,
                               bool sum) {
            const auto p    = o.buf_offset / orig_out;
            const bool used = win.used(l, p);
            const auto lo_p = used ? win.s_hi[l][p] : 0;
            const auto t    = o.tail_buf_offset / orig_in;
            c.nsamps        = used ? m_chunk + spread(l, p) : 0;
            c.buf_offset    = row_off[l][p];
            c.tail_buf_offset =
                row_off[l - 1][t] + (used ? win.s_hi[l - 1][t] - lo_p : 0);
            c.tail_nsamps = c.nsamps;
            if (sum) {
                const auto h = o.head_buf_offset / orig_in;
                c.head_buf_offset =
                    row_off[l - 1][h] +
                    (used ? win.s_hi[l - 1][h] - lo_p - o.delay : 0);
                c.head_nsamps = c.nsamps;
            }
            c.delay = 0;
        };
        for (SizeType i = 0; i < relaid.coordinates_copy[l].size(); ++i) {
            place(relaid.coordinates_copy[l][i], pc.coordinates_copy[l][i],
                  false);
        }
        for (SizeType i = 0; i < relaid.coordinates_sum[l].size(); ++i) {
            place(relaid.coordinates_sum[l][i], pc.coordinates_sum[l][i], true);
        }
    }
    auto t         = std::make_unique<DirectTopD>();
    t->level       = top_k;
    t->target      = root;
    t->skewed      = true;
    t->windowed    = true;
    t->target_ring = false;
    t->ntrials     = static_cast<int>(pc.state_shape[root].ncoords);
    t->hist_coords.resize(root + 1);
    t->hist_max_delay.assign(root + 1, 0);
    t->win_top_elems = relaid.state_shape[top_k].nelements;
    t->win_top.resize(m_nbeams * t->win_top_elems * top_words(), 0.0F);
    t->trials.resize(pc.state_shape[root].ncoords * m_chunk * top_words(),
                     0.0F);
    {
        std::vector<SizeType> c_off;
        std::vector<int32_t> c_len;
        for (SizeType r = 0; r < pc.state_shape[top_k].ncoords; ++r) {
            if (win.used(top_k, r) && spread(top_k, r) > 0) {
                c_off.push_back(row_off[top_k][r]);
                c_len.push_back(static_cast<int32_t>(spread(top_k, r)));
            }
        }
        t->carry_off = c_off;
        t->carry_len = c_len;
        detail::BeamLayoutHasher h{1469598103934665603ULL};
        for (const int32_t len : c_len) {
            h.mix_u64(static_cast<uint64_t>(len));
        }
        t->ring_len_hash = h.h;
    }
    t->emit_off.resize(root);
    t->emit_lag.resize(root);
    for (SizeType l = win.search_from; l < root; ++l) {
        const SizeType n = pc.state_shape[l].ncoords;
        std::vector<SizeType> off(n);
        std::vector<uint64_t> lag(n);
        for (SizeType r = 0; r < n; ++r) {
            lag[r]     = win.lag[l][r];
            off[r]     = row_off[l][r] + (win.s_hi[l][r] - win.lag[l][r]);
            t->max_lag = std::max<uint64_t>(t->max_lag, lag[r]);
        }
        t->emit_off[l] = off;
        t->emit_lag[l] = lag;
    }
    logging::debug(
        "FDMT (" DMT_GPU_NAME "): windowed top from level {} (subband "
        "depth {}, level {} {} MiB)",
        top_k, sub_depth, top_k, (t->win_top.size() * sizeof(float)) >> 20);
    m_top_filled = 0;
    m_top        = std::move(t);
    return true;
}

SizeType FDMTCudaEngine::windowed_top_bytes() const noexcept {
    if (!m_top || !m_top->windowed) {
        return 0;
    }
    SizeType b = (m_top->win_top.size() * sizeof(float)) +
                 (m_top->carry_off.size() * sizeof(SizeType)) +
                 (m_top->carry_len.size() * sizeof(int32_t));
    for (SizeType l = 0; l < m_top->emit_off.size(); ++l) {
        b += m_top->emit_off[l].size() * sizeof(SizeType) +
             m_top->emit_lag[l].size() * sizeof(uint64_t);
    }
    return b;
}

void FDMTCudaEngine::configure_top(plans::FDMTPlanContainer& relaid) {
    m_top.reset();
    if (!m_direct && !m_direct_eligible) {
        return;
    }
    const auto& pc           = m_plan.get_container();
    const SizeType root      = m_plan.get_niters();
    const SizeType sub_depth = m_plan.get_subband_depth();
    const SizeType k_direct  = m_direct ? m_direct->levels : kDirectLevels;
    const auto fallback_skewed_direct = [&]() {
        if (!m_direct && m_direct_eligible) {
            const std::vector<int32_t> zeros(pc.state_shape[k_direct].ncoords,
                                             0);
            build_skewed_direct_from_windows(zeros, zeros);
        }
    };
    // Subband search of a plan too wide for the unskewed direct levels:
    // the windowed top (no tree history above the direct levels).
    // The tree levels' history (all levels: the subband search reads
    // them) over the budget.
    using Path = detail::FDMTPath;
    const SizeType tree_hist_bytes =
        m_nbeams *
        (m_plan.get_history_size() + m_plan.get_tree_history_size()) *
        sizeof(float) * top_words();
    const bool big_history =
        m_path == Path::kAuto &&
        !detail::fits_memory_budget(tree_hist_bytes, m_max_memory);
    if (m_search_upper && m_direct_eligible &&
        (big_history || detail::is_skewed_path(m_path)) &&
        sub_depth + k_direct + 2 <= root) {
        const SizeType top_k =
            std::min(k_direct + (pc.state_shape[0].nchans > 4096 ? 3 : 2),
                     root - sub_depth - 1);

        if (configure_windowed_top(relaid, top_k)) {
            return;
        }
    }
    if (m_search_upper && sub_depth + 1 >= root) {
        fallback_skewed_direct();
        return;
    }
    const SizeType target  = m_search_upper ? (root - sub_depth - 1) : root;
    const SizeType ntrials = detail::fdmt_regular_coords(pc, target);
    const SizeType target_subs =
        std::max<SizeType>(1, pc.state_shape[target].nchans);
    SizeType level = k_direct + 1;
    while (level + 2 < target) {
        const SizeType leaves_saved =
            (ntrials * (pc.state_shape[level].nchans -
                        pc.state_shape[level + 1].nchans)) /
            target_subs;
        if (leaves_saved < 8 * pc.state_shape[level + 1].ncoords) {
            break;
        }
        ++level;
    }
    // When writing into m_levels_d[target], level and target must occupy
    // opposite ping-pong state halves (level % 2 != target % 2).
    if (target < root && (target - level) % 2 == 0) {
        ++level;
    }
    if (level + 1 >= target) {
        fallback_skewed_direct();
        return;
    }
    const SizeType orig_level = level;
    const SizeType budget_ring_bytes =
        m_max_memory > 0 ? std::min(m_max_memory / 2, SizeType{4} << 30)
                         : (SizeType{4} << 30);
    const SizeType max_ring_bytes =
        m_max_top_ring > 0 ? m_max_top_ring
                           : std::max(kMinTopRingBytes, budget_ring_bytes);
    const SizeType step = target < root ? 2 : 1;
    detail::FDMTDirectTopPlan plan;
    // Ordinary non-skewed FDMT allocates the full tree ring at construction
    // (32-bit offsets); if the full tree exceeds UINT32_MAX under kAuto,
    // take the skewed path instead.
    const bool tree_overflow =
        m_path == Path::kAuto && !m_search_only && m_search_nbits == 32 &&
        m_plan.get_tree_history_size() >
            static_cast<SizeType>(std::numeric_limits<uint32_t>::max());
    bool use_skewed =
        !m_direct || detail::is_skewed_path(m_path) || tree_overflow;
    if (!use_skewed) {
        plan = detail::build_fdmt_direct_top(m_plan, level, target, false);
        while (m_nbeams * static_cast<SizeType>(plan.ring_size) *
                   sizeof(float) * top_words() >
               max_ring_bytes) {
            if (level + step + 1 >= target) {
                use_skewed = true;
                break;
            }
            level += step;
            plan = detail::build_fdmt_direct_top(m_plan, level, target, false);
        }
    }
    if (use_skewed) {
        level = std::max<SizeType>(
            orig_level, k_direct + (pc.state_shape[0].nchans > 4096 ? 3 : 2));
        if (target < root && (target - level) % 2 == 0) {
            ++level;
        }
        if (level + 1 >= target) {
            level = orig_level;
        }
        plan = detail::build_fdmt_direct_top(m_plan, level, target, true,
                                             m_chunk, true);
        if (m_nbeams * static_cast<SizeType>(plan.ring_size) * sizeof(float) *
                top_words() >
            max_ring_bytes) {
            plan = detail::build_fdmt_direct_top(m_plan, level, target, true);
            while (m_nbeams * static_cast<SizeType>(plan.ring_size) *
                       sizeof(float) * top_words() >
                   max_ring_bytes) {
                if (level + step + 1 >= target) {
                    logging::debug("FDMT (" DMT_GPU_NAME
                                   "): skewed direct top rings over budget "
                                   "at every level; top disabled");
                    fallback_skewed_direct();
                    return;
                }
                level += step;
                plan =
                    detail::build_fdmt_direct_top(m_plan, level, target, true);
            }
        }
        configure_skewed_direct_and_mid(relaid, plan);
        if (!m_direct || !m_direct->skewed) {
            return;
        }
    }
    auto t         = std::make_unique<DirectTopD>();
    t->level       = level;
    t->target      = target;
    t->skewed      = plan.skewed;
    t->target_ring = plan.target_ring;
    t->ntrials     = static_cast<int>(plan.out_row.size());
    t->nrows       = static_cast<int>(plan.ring_len.size());
    t->max_ring    = plan.max_ring;
    t->ring_size   = plan.ring_size;
    t->out_row     = plan.out_row;
    t->leaf_off    = plan.leaf_off;
    t->leaves      = plan.leaves;
    t->ring_len    = plan.ring_len;
    t->ring_off    = plan.ring_off;
    {
        detail::BeamLayoutHasher h{1469598103934665603ULL};
        for (const int32_t len : plan.ring_len) {
            h.mix_u64(static_cast<uint64_t>(len));
        }
        t->ring_len_hash = h.h;
    }
    t->hist_leaves = plan.hist_leaves;
    // uint64_t rings (packed search) take two floats' storage each.
    t->ring.resize(
        m_nbeams * static_cast<SizeType>(plan.ring_size) * top_words(), 0.0F);
    t->hist_coords.resize(target + 1);
    t->hist_max_delay.assign(target + 1, 0);
    for (SizeType l = level + 1; l <= target; ++l) {
        if (l < plan.hist_coords.size()) {
            t->hist_coords[l] = plan.hist_coords[l];
            for (const auto& hc : plan.hist_coords[l]) {
                t->hist_max_delay[l] = std::max(t->hist_max_delay[l], hc.delay);
            }
        }
    }
    if (target == root && m_search_only) {
        t->trials.resize(plan.out_row.size() * m_chunk * top_words());
    }
    logging::debug("FDMT (" DMT_GPU_NAME
                   "): level {} summed from level {} (skewed={}, "
                   "target_ring={}, {} leaves, rings {} floats per beam)",
                   target, level, t->skewed, t->target_ring, plan.leaves.size(),
                   plan.ring_size);
    m_top_filled = static_cast<SizeType>(t->max_ring);
    m_top        = std::move(t);
}

SizeType FDMTCudaEngine::top_workspace_bytes() const noexcept {
    if (!m_top) {
        return 0;
    }
    const auto& t = *m_top;
    SizeType hist = 0;
    for (const auto& hc : t.hist_coords) {
        hist += hc.size() * sizeof(detail::FDMTDirectHistCoord);
    }
    return (t.trials.size() * sizeof(float)) +
           ((t.out_row.size() + t.leaf_off.size() + t.ring_len.size()) *
            sizeof(int32_t)) +
           (t.ring_off.size() * sizeof(int64_t)) +
           ((t.leaves.size() + t.hist_leaves.size()) *
            sizeof(detail::FDMTDirectTopLeaf)) +
           hist;
}

SizeType FDMTCudaEngine::direct_window_bytes() const noexcept {
    if (!m_direct) {
        return 0;
    }
    return ((m_direct->win[0].size() + m_direct->win[1].size() +
             m_direct->win_ring.size()) *
            sizeof(float)) +
           (m_direct->win_ring_u8.size() * sizeof(uint8_t)) +
           (m_direct->win_ring_u16.size() * sizeof(uint16_t));
}

SizeType FDMTCudaEngine::direct_workspace_bytes() const noexcept {
    if (!m_direct) {
        return 0;
    }
    const auto& d = *m_direct;
    SizeType hist = 0;
    for (const auto& hc : d.hist_coords) {
        hist += hc.size() * sizeof(detail::FDMTDirectHistCoord);
    }
    return (d.prefix_ds.size() * sizeof(detail::DirectFloat2)) +
           (d.prefix_u32.size() * sizeof(uint32_t)) +
           (d.nonpacked_flag.size() * sizeof(int)) +
           (d.subs.size() * sizeof(detail::FDMTDirectSub)) +
           ((d.leaf_off.size() + d.chan_ring_len.size()) * sizeof(int32_t)) +
           (d.chan_ring_off.size() * sizeof(int64_t)) +
           ((d.leaves.size() + d.hist_leaves.size()) *
            sizeof(detail::FDMTDirectLeaf)) +
           hist;
}

} // namespace dmt::algorithms::detail::fdmt_cuda

namespace dmt::algorithms {

SizeType detail::fdmt_gpu_cache_chunk(const plans::FDMTPlan& plan,
                                      const detail::FDMTEngineConfig& cfg) {
    if (cfg.mode != FDMTMode::kValid) {
        return 0;
    }
    const bool u32 = detail::int_search_fits_u32(plan, cfg.use_box_smearing,
                                                 cfg.search_nbits);
    const SizeType elem =
        (cfg.search_nbits == 32 || u32) ? sizeof(uint32_t) : sizeof(uint64_t);
    // Fixed 96 MiB target: chunk and path depend on arguments alone, never on
    // queried device L2 size.
    constexpr SizeType kGpuCacheBytes = SizeType{96} << 20;
    return detail::fdmt_cache_chunk(plan, 1, elem, kGpuCacheBytes,
                                    cfg.search_upper_levels);
}

namespace {
struct GpuPathAttempt {
    std::unique_ptr<detail::fdmt_cuda::FDMTCudaEngine> engine;
    SizeType needed{0};
    detail::FDMTPath built_path{detail::FDMTPath::kTree};
    std::string error;
};

GpuPathAttempt try_fdmt_gpu_path(const plans::FDMTPlan& plan,
                                 const detail::FDMTEngineConfig& cfg_in) {
    // Memory budget (FDMTEngineConfig::max_memory_bytes). An explicit chunk
    // (or a mode other than "valid") fits or reports `needed`; an automatic
    // chunk is halved while over the budget. (FDMTBoxcar's subband searches
    // pass an explicit chunk and path from their ordered list,
    // lib/fdmt_boxcar.cpp.) Every engine of the search is built deferred
    // (sized, not allocated); only the one returned is allocated.
    auto cfg             = cfg_in;
    cfg.defer_allocation = true;
    const auto fits      = [&](const detail::fdmt_cuda::FDMTCudaEngine& e) {
        return detail::fits_memory_budget(e.get_memory_usage().total(),
                                          cfg.max_memory_bytes);
    };
    auto engine =
        std::make_unique<detail::fdmt_cuda::FDMTCudaEngine>(plan, cfg);
    if (cfg.chunk_nsamps == 0 && cfg.mode == FDMTMode::kValid) {
        SizeType chunk = engine->get_chunk_nsamps();
        while (!fits(*engine) && chunk > 256) {
            chunk /= 2;
            auto c_cfg         = cfg;
            c_cfg.chunk_nsamps = chunk;
            engine.reset();
            engine = std::make_unique<detail::fdmt_cuda::FDMTCudaEngine>(plan,
                                                                         c_cfg);
        }
    }
    const SizeType used         = engine->get_memory_usage().total();
    const detail::FDMTPath path = engine->path();
    if (fits(*engine)) {
        return {.engine     = std::move(engine),
                .needed     = used,
                .built_path = path,
                .error      = {}};
    }
    return {
        .engine     = nullptr,
        .needed     = used,
        .built_path = path,
        .error      = fmt::format(
            "FDMT (" DMT_GPU_NAME "): this configuration needs {:.2f} "
            "GiB, over max_memory_bytes ({:.2f} GiB)",
            static_cast<double>(used) / (1 << 30),
            static_cast<double>(cfg.max_memory_bytes) / (1 << 30)),
    };
}

detail::FDMTEngineAttempt
try_fdmt_gpu_paths(const plans::FDMTPlan& plan,
                   const detail::FDMTEngineConfig& cfg) {
    auto first = try_fdmt_gpu_path(plan, cfg);
    if (first.engine) {
        if (!cfg.defer_allocation) {
            first.engine->allocate();
        }
        return {.engine = std::move(first.engine),
                .needed = first.needed,
                .error  = {}};
    }
    // The path is chosen from the tree history against the budget; when that
    // path is over the budget at every chunk, the skewed direct levels
    // (windowed top for a subband search) may still fit. A path the caller
    // fixed is not changed.
    if (cfg.path == detail::FDMTPath::kAuto &&
        !detail::is_skewed_path(first.built_path)) {
        auto skewed = cfg;
        skewed.path = detail::FDMTPath::kSkewed;
        auto second = try_fdmt_gpu_path(plan, skewed);
        if (second.engine) {
            if (!cfg.defer_allocation) {
                second.engine->allocate();
            }
            return {.engine = std::move(second.engine),
                    .needed = second.needed,
                    .error  = {}};
        }
        if (second.needed < first.needed) {
            return {.engine = nullptr,
                    .needed = second.needed,
                    .error  = std::move(second.error)};
        }
    }
    return {.engine = nullptr,
            .needed = first.needed,
            .error  = std::move(first.error)};
}
} // namespace

detail::FDMTEngineAttempt
detail::try_make_fdmt_gpu(const plans::FDMTPlan& plan,
                          const detail::FDMTEngineConfig& cfg) {
    auto res = try_fdmt_gpu_paths(plan, cfg);
    if (res.engine || cfg.max_top_ring_bytes != 0 ||
        cfg.max_memory_bytes / 2 <= fdmt_cuda::kMinTopRingBytes) {
        return res;
    }
    // The top level's rings may grow with the budget. When nothing fits that
    // way, take the limit of a small budget, so that a larger budget never
    // fails where a smaller one builds.
    auto small               = cfg;
    small.max_top_ring_bytes = fdmt_cuda::kMinTopRingBytes;
    auto retry               = try_fdmt_gpu_paths(plan, small);
    return retry.engine || retry.needed < res.needed ? std::move(retry)
                                                     : std::move(res);
}

std::unique_ptr<detail::FDMTEngine>
detail::make_fdmt_gpu(const plans::FDMTPlan& plan,
                      const detail::FDMTEngineConfig& cfg) {
    auto res = try_make_fdmt_gpu(plan, cfg);
    if (!res.engine) {
        detail::throw_memory_budget_error(res.error, res.needed,
                                          cfg.max_memory_bytes);
    }
    return std::move(res.engine);
}

} // namespace dmt::algorithms
