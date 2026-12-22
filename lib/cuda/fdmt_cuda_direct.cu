#include "fdmt_cuda_engine.cuh"
#include "fdmt_direct.cuh"

// CUDA FDMT engine: the direct levels and the direct top, with
// their shared-memory opt-ins next to their launches.

namespace dmt::algorithms::detail::fdmt_cuda {

template <typename TInt, typename TStore>
void FDMTCudaEngine::launch_direct_int(const FDMTInputPacked& input,
                                       TStore* out,
                                       cudaStream_t stream) {
    auto& d                = *m_direct;
    const int nchans       = static_cast<int>(m_plan.get_nchans());
    const int active       = static_cast<int>(m_active);
    const int valid_active = static_cast<int>(m_active_valid);
    if (d.skewed) {
        if constexpr (std::is_same_v<TStore, TInt>) {
            const dim3 wgrid((active + 255) / 256, std::min(nchans, kMaxGridY),
                             m_exec_beams);
            gpu_utils::check_kernel_launch_params(wgrid, dim3(256));
            const int row_stride = static_cast<int>(m_chunk);
            const auto b_stride_k =
                static_cast<int64_t>(level_beam_stride(d.levels));
            const auto lvl_ptr = [&](SizeType l) -> TInt* {
                return state_level_ptr<TInt>(l);
            };
            const auto run_skewed_ring = [&](auto& ring_vec) {
                using RingT = typename std::remove_reference_t<
                    decltype(ring_vec)>::value_type;
                auto* wring =
                    thrust::raw_pointer_cast(ring_vec.data()) +
                    (m_active_beam * static_cast<SizeType>(d.win_ring_size));
                detail::kernel_direct_write_ring<FDMTInputPacked, RingT>
                    <<<wgrid, 256, 0, stream>>>(
                        wring, d.win_ring_size,
                        thrust::raw_pointer_cast(d.chan_ring_off.data()),
                        thrust::raw_pointer_cast(d.chan_ring_len.data()), input,
                        nchans, active, m_chunk_pos, nullptr, valid_active);
                for (SizeType b = 0; b < m_skew_nbatches; ++b) {
                    const int32_t sub0    = d.batch_sub_off[b];
                    const int32_t nsubs_b = d.batch_sub_off[b + 1] - sub0;
                    if (nsubs_b > 0) {
                        const int ntiles_b    = (active + d.batch_max_extra[b] +
                                                 detail::kDirectTile - 1) /
                                                detail::kDirectTile;
                        const SizeType smem_b = d.batch_smem_u32[b];
                        const int smem_elems =
                            static_cast<int>(smem_b / sizeof(uint32_t));
                        const dim3 lgrid(nsubs_b, ntiles_b, m_exec_beams);
                        gpu_utils::check_kernel_launch_params(
                            lgrid, dim3(detail::kDirectWarps * 32));
                        detail::kernel_direct_level_skewed<RingT, uint32_t,
                                                           TInt><<<
                            lgrid, detail::kDirectWarps * 32, smem_b, stream>>>(
                            wring, d.win_ring_size,
                            thrust::raw_pointer_cast(d.chan_ring_off.data()),
                            thrust::raw_pointer_cast(d.chan_ring_len.data()),
                            thrust::raw_pointer_cast(d.subs.data()) + sub0,
                            thrust::raw_pointer_cast(d.leaf_off.data()),
                            thrust::raw_pointer_cast(d.leaves.data()), out,
                            row_stride, b_stride_k, smem_elems, m_chunk_pos,
                            active);
                    }
                    if (m_skew_nbatches > 1 && m_top) {
                        launch_skewed_batch_mid<TInt>(b, lvl_ptr, stream);
                    }
                }
            };
            if (m_search_nbits <= 8) {
                run_skewed_ring(d.win_ring_u8);
            } else {
                run_skewed_ring(d.win_ring_u16);
            }
            gpu_utils::check_last_gpu_error(
                "FDMT (" DMT_GPU_NAME "): integer skewed direct levels failed");
        }
        return;
    }
    auto* prefix = thrust::raw_pointer_cast(d.prefix_u32.data());
    const dim3 pgrid(nchans, 1, m_exec_beams);
    gpu_utils::check_kernel_launch_params(pgrid, dim3(detail::kPrefixThreads));
    detail::kernel_direct_prefix<FDMTInputPacked, uint32_t>
        <<<pgrid, detail::kPrefixThreads, 0, stream>>>(
            input, m_direct_win_in, d.window, nchans, active, prefix, d.pitch,
            valid_active);
    constexpr int kRows = detail::kDirectRowsPerWarp * detail::kDirectWarps;
    const int ntiles = (active + detail::kDirectTile - 1) / detail::kDirectTile;
    const auto total_z = static_cast<int64_t>(m_exec_beams) * ntiles;
    const dim3 grid(
        (d.max_rows + kRows - 1) / kRows, d.nsubs,
        static_cast<unsigned>(std::min<int64_t>(total_z, kMaxGridY)));
    gpu_utils::check_kernel_launch_params(grid,
                                          dim3(detail::kDirectWarps * 32));
    detail::kernel_direct_level<uint32_t, TInt, false, TStore>
        <<<grid, detail::kDirectWarps * 32, d.smem_u32, stream>>>(
            prefix, d.pitch, d.window, nchans,
            thrust::raw_pointer_cast(d.subs.data()),
            thrust::raw_pointer_cast(d.leaf_off.data()),
            thrust::raw_pointer_cast(d.leaves.data()), out,
            static_cast<int>(m_chunk), static_cast<int64_t>(m_half_elems),
            d.cpass_u32, active, ntiles, {}, total_z);
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): integer direct levels failed");
}

template <typename TRing, typename TState>
void FDMTCudaEngine::launch_top_ring_update(const TState* level_state,
                                            int64_t level_stride,
                                            cudaStream_t stream) {
    auto& t                = *m_top;
    constexpr int kWarps   = 8;
    constexpr int kSegment = 256;
    const int active       = static_cast<int>(m_active);
    const int newest       = std::min(t.max_ring, active);
    if (newest > 0) {
        auto* rings = active_top_ring<TRing>();
        const dim3 rgrid((t.nrows + kWarps - 1) / kWarps,
                         (newest + kSegment - 1) / kSegment, m_exec_beams);
        gpu_utils::check_kernel_launch_params(rgrid, dim3(kWarps * 32));
        detail::kernel_direct_top_ring<TRing, TState>
            <<<rgrid, kWarps * 32, 0, stream>>>(
                level_state, level_stride, static_cast<int>(m_chunk), rings,
                t.ring_size, thrust::raw_pointer_cast(t.ring_off.data()),
                thrust::raw_pointer_cast(t.ring_len.data()), t.nrows,
                m_chunk_pos, active, m_int_unit);
    }
}

template <typename T, typename TState, typename TRing>
void FDMTCudaEngine::run_top_impl(const TState* level_state,
                                  int64_t level_stride,
                                  T* out,
                                  int64_t out_beam_stride,
                                  int out_row_stride,
                                  cudaStream_t stream,
                                  bool update_meta) {
    auto& t              = *m_top;
    constexpr int kWarps = 8;
    constexpr int kSamps = 32 * detail::kTopSampsPerLane;
    const int active     = static_cast<int>(m_active);
    auto* rings          = active_top_ring<TRing>();
    if (t.target_ring) {
        if constexpr (std::is_same_v<T, TState> && std::is_same_v<T, TRing>) {
            const dim3 grid(t.ntrials, 1, m_exec_beams);
            gpu_utils::check_kernel_launch_params(grid, dim3(kWarps * 32));
            detail::kernel_direct_top_target<T>
                <<<grid, kWarps * 32, 0, stream>>>(
                    level_state, level_stride, static_cast<int>(m_chunk), rings,
                    t.ring_size, thrust::raw_pointer_cast(t.ring_off.data()),
                    thrust::raw_pointer_cast(t.ring_len.data()),
                    thrust::raw_pointer_cast(t.leaf_off.data()),
                    thrust::raw_pointer_cast(t.leaves.data()),
                    thrust::raw_pointer_cast(t.out_row.data()), t.ntrials, out,
                    out_beam_stride, out_row_stride, m_chunk_pos, active, 0,
                    m_skew_nbatches > 1 ? 0 : -1, true);
            gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                            "): direct top target failed");
            if (update_meta) {
                m_top_stale     = false;
                m_current_level = t.target;
            }
            return;
        } else {
            // use_top(): the target rings take float level k only.
            throw std::logic_error("FDMT (" DMT_GPU_NAME
                                   "): integer level k for target rings");
        }
    }
    const dim3 grid((t.ntrials + kWarps - 1) / kWarps,
                    (active + kSamps - 1) / kSamps, m_exec_beams);
    gpu_utils::check_kernel_launch_params(grid, dim3(kWarps * 32));
    detail::kernel_direct_top<T, TState, TRing>
        <<<grid, kWarps * 32, 0, stream>>>(
            level_state, level_stride, static_cast<int>(m_chunk), rings,
            t.ring_size, thrust::raw_pointer_cast(t.ring_off.data()),
            thrust::raw_pointer_cast(t.ring_len.data()),
            thrust::raw_pointer_cast(t.leaf_off.data()),
            thrust::raw_pointer_cast(t.leaves.data()),
            thrust::raw_pointer_cast(t.out_row.data()), t.ntrials, out,
            out_beam_stride, out_row_stride, m_chunk_pos, active, m_int_unit);
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): direct top failed");
    launch_top_ring_update<TRing, TState>(level_state, level_stride, stream);
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): direct top rings failed");
    if (update_meta) {
        m_top_filled    = std::min<SizeType>(static_cast<SizeType>(t.max_ring),
                                             m_top_filled + m_active);
        m_top_stale     = !t.skewed;
        m_current_level = t.target;
    }
}

template <typename TInt>
void FDMTCudaEngine::run_top_int(const TInt* level_state,
                                 TInt* out,
                                 int64_t out_beam_stride,
                                 cudaStream_t stream) {
    run_top_impl<TInt>(level_state, static_cast<int64_t>(m_half_elems), out,
                       out_beam_stride, static_cast<int>(m_chunk), stream,
                       false);
}

void FDMTCudaEngine::compute_direct_packed_support(
    const std::vector<int32_t>& leaf_off,
    const std::vector<detail::FDMTDirectLeaf>& leaves) {
    const SizeType mean_bits = m_plan.get_box_mean_bits();
    for (const SizeType nbits : {1, 2, 4, 8, 16}) {
        const uint64_t maxval = bit_pack_utils::max_sample_value(nbits);
        uint64_t largest      = 0;
        bool leaf_fits        = true;
        for (SizeType r = 0; r + 1 < leaf_off.size(); ++r) {
            uint64_t row = 0;
            for (auto m = leaf_off[r]; m < leaf_off[r + 1]; ++m) {
                const auto len = static_cast<SizeType>(leaves[m].s) + 1;
                if (maxval * static_cast<uint64_t>(len) >
                    std::numeric_limits<uint32_t>::max()) {
                    leaf_fits = false;
                }
                row +=
                    m_use_box_smearing
                        ? detail::box_round_apply<uint64_t>(
                              maxval * len, detail::box_round(len, mean_bits))
                        : maxval;
            }
            largest = std::max(largest, row);
        }
        m_direct_packed[nbits] =
            leaf_fits && largest <= std::numeric_limits<uint32_t>::max();
    }
}

void FDMTCudaEngine::configure_direct(SizeType requested) {
    m_direct.reset();
    m_direct_eligible     = false;
    m_direct_packed       = {};
    const SizeType levels = kDirectLevels;
    // The packed search (exact integers) takes them too: its level-0
    // boxes use the plan's integer dyadic weights unrounded, so level K
    // is an exact integer sum of weighted input boxes (uint32_t running
    // sums, kernel_direct_level<uint32_t, TInt>).
    const bool packed = m_search_nbits != 32;
    if (packed) {
        requested = m_requested_fuse;
    }
    if (m_path == detail::FDMTPath::kTree || m_mode != FDMTMode::kValid ||
        requested != kFDMTAutoFuse || m_plan.get_niters() <= levels ||
        m_search_max_fuse < levels || get_fuse_levels() >= levels) {
        return;
    }
    m_direct_eligible = true;
    const auto box_w  = detail::make_fdmt_direct_box_weights(
        m_plan.get_box_weights(), m_box_w_h, packed);
    auto plan = detail::build_fdmt_direct_plan(m_plan, levels,
                                               m_use_box_smearing, box_w);
    int span  = 0;
    for (const auto& sub : plan.subs) {
        span = std::max(span, sub.span);
    }
    const auto per_channel_u32 =
        static_cast<SizeType>(span + detail::kDirectTile + 1) *
        sizeof(uint32_t);
    const auto per_channel_ds =
        static_cast<SizeType>(span + detail::kDirectTile + 1) *
        sizeof(detail::DirectFloat2);
    const auto per_channel = packed ? per_channel_u32 : per_channel_ds;
    constexpr std::string_view kLimMsg =
        "FDMT (" DMT_GPU_NAME "): direct levels shared memory limit";
    const SizeType optin_ds =
        !packed ? gpu_utils::dynamic_smem_limit(
                      detail::kernel_direct_level<detail::DirectFloat2, float>,
                      m_device_id, kLimMsg)
                : 0;
    const SizeType optin_u32 =
        !packed ? std::min({gpu_utils::dynamic_smem_limit(
                                detail::kernel_direct_level<uint32_t, uint32_t,
                                                            true, uint8_t>,
                                m_device_id, kLimMsg),
                            gpu_utils::dynamic_smem_limit(
                                detail::kernel_direct_level<uint32_t, uint32_t,
                                                            true, uint16_t>,
                                m_device_id, kLimMsg),
                            gpu_utils::dynamic_smem_limit(
                                detail::kernel_direct_level<uint32_t, uint32_t,
                                                            true, float>,
                                m_device_id, kLimMsg)})
        : m_search_u32 ? gpu_utils::dynamic_smem_limit(
                             detail::kernel_direct_level<uint32_t, uint32_t>,
                             m_device_id, kLimMsg)
                       : gpu_utils::dynamic_smem_limit(
                             detail::kernel_direct_level<uint32_t, uint64_t>,
                             m_device_id, kLimMsg);
    const SizeType optin = packed ? optin_u32 : std::min(optin_ds, optin_u32);
    const SizeType nchans_1b = m_plan.get_nchans();
    const auto rows          = m_nbeams * nchans_1b;
    if (per_channel > optin ||
        nchans_1b * static_cast<SizeType>(plan.window) * sizeof(float) >
            (SizeType{256} << 20)) {
        return;
    }
    if (packed) {
        // uint32_t running sums over the window and a chunk.
        const auto maxval = static_cast<double>(
            bit_pack_utils::max_sample_value(m_search_nbits));
        if (static_cast<double>(plan.window + m_chunk + 1) * maxval >
            4294967295.0) {
            return;
        }
    } else {
        compute_direct_packed_support(plan.leaf_off, plan.leaves);
    }
    auto d         = std::make_unique<DirectLevelsD>();
    d->levels      = levels;
    d->window      = plan.window;
    d->nsubs       = static_cast<int>(plan.subs.size());
    d->max_rows    = plan.max_rows;
    d->cpass       = static_cast<int>(std::min<SizeType>(
        static_cast<SizeType>(plan.max_nc), optin / per_channel));
    d->smem        = static_cast<SizeType>(d->cpass) * per_channel;
    d->cpass_u32   = static_cast<int>(std::min<SizeType>(
        static_cast<SizeType>(plan.max_nc), optin_u32 / per_channel_u32));
    d->smem_u32    = static_cast<SizeType>(d->cpass_u32) * per_channel_u32;
    d->subs        = plan.subs;
    d->leaf_off    = plan.leaf_off;
    d->leaves      = plan.leaves;
    d->hist_leaves = plan.hist_leaves;
    d->hist_coords.resize(levels + 1);
    d->hist_max_delay.assign(levels + 1, 0);
    for (SizeType l = 1; l <= levels; ++l) {
        d->hist_coords[l] = plan.hist_coords[l];
        for (const auto& hc : plan.hist_coords[l]) {
            d->hist_max_delay[l] = std::max(d->hist_max_delay[l], hc.delay);
        }
    }
    for (auto& w : d->win) {
        w.resize(rows * static_cast<SizeType>(d->window), 0.0F);
    }
    d->pitch = d->window + static_cast<int>(m_chunk) + 1;
    if (packed) {
        d->prefix_u32.resize(nchans_1b * static_cast<SizeType>(d->pitch));
    } else {
        d->prefix_ds.resize(nchans_1b * static_cast<SizeType>(d->pitch));
        d->nonpacked_flag.resize(1, 0);
    }
    const SizeType smem     = d->smem;
    const SizeType smem_u32 = d->smem_u32;
    const auto opt_in       = [&](auto kernel, SizeType bytes) {
        d->kernel_setup.emplace_back([kernel, bytes] {
            gpu_utils::raise_dynamic_smem(
                kernel, bytes,
                "FDMT (" DMT_GPU_NAME "): direct levels shared-memory opt-in");
        });
    };
    if (!packed) {
        opt_in(detail::kernel_direct_level<detail::DirectFloat2, float>, smem);
        // Packed input, by level K's int_tree type (4 B/elem prefix SMEM).
        opt_in(detail::kernel_direct_level<uint32_t, uint32_t, true, uint8_t>,
               smem_u32);
        opt_in(detail::kernel_direct_level<uint32_t, uint32_t, true, uint16_t>,
               smem_u32);
        opt_in(detail::kernel_direct_level<uint32_t, uint32_t, true, float>,
               smem_u32);
    } else if (m_search_u32) {
        opt_in(detail::kernel_direct_level<uint32_t, uint32_t, false, uint8_t>,
               smem_u32);
        opt_in(detail::kernel_direct_level<uint32_t, uint32_t, false, uint16_t>,
               smem_u32);
        opt_in(detail::kernel_direct_level<uint32_t, uint32_t>, smem_u32);
    } else {
        opt_in(detail::kernel_direct_level<uint32_t, uint64_t, false, uint8_t>,
               smem_u32);
        opt_in(detail::kernel_direct_level<uint32_t, uint64_t, false, uint16_t>,
               smem_u32);
        opt_in(detail::kernel_direct_level<uint32_t, uint64_t>, smem_u32);
    }
    logging::debug(
        "FDMT (" DMT_GPU_NAME "): levels 0..{} direct ({} subbands, {} "
        "leaves, window {}, {} channels per pass, {} B shared)",
        levels, d->nsubs, plan.leaves.size(), d->window, d->cpass, d->smem);
    m_direct_filled = static_cast<SizeType>(d->window);
    m_direct        = std::move(d);
    m_fused.reset();
    if (m_allocated) {
        run_kernel_setup();
    }
}

template <typename T, typename PtrFn>
void FDMTCudaEngine::launch_skewed_batch_mid(SizeType b,
                                             PtrFn&& lvl_ptr,
                                             cudaStream_t stream) {
    const SizeType k     = m_direct->levels;
    const SizeType top_k = m_top->level;
    for (SizeType l = k + 1; l <= top_k; ++l) {
        const int sum_b0         = m_skew_batch_sum_off[l][b];
        const int sum_b1         = m_skew_batch_sum_off[l][b + 1];
        const int copy_b0        = m_skew_batch_copy_off[l][b];
        const int copy_b1        = m_skew_batch_copy_off[l][b + 1];
        const int ncoords_sum_b  = sum_b1 - sum_b0;
        const int ncoords_copy_b = copy_b1 - copy_b0;
        const int coords_max     = std::max(ncoords_sum_b, ncoords_copy_b);
        if (coords_max <= 0) {
            continue;
        }
        auto sums   = m_plan_d.coordinates_sum.get_raw_ptrs();
        auto copies = m_plan_d.coordinates_copy.get_raw_ptrs();
        sums.update_offsets(m_coords_sum_offsets[l] + sum_b0);
        copies.update_offsets(m_coords_copy_offsets[l] + copy_b0);
        const int nsamps_l = static_cast<int>(
            m_active +
            (l < m_level_max_extra.size() ? m_level_max_extra[l] : 0));
        (void)launch_execute_iter<FDMTMode::kValid, T, T, T>(
            lvl_ptr(l - 1), lvl_ptr(l), sums, copies, nullptr, nsamps_l,
            ncoords_sum_b, ncoords_copy_b, level_beam_stride(l - 1),
            level_beam_stride(l), 0, 0, m_chunk_pos, 1.0F,
            static_cast<int>(m_active), m_exec_beams, false,
            static_cast<int>(m_chunk), stream);
    }
    if (m_top && m_top->target_ring) {
        auto& t              = *m_top;
        constexpr int kWarps = 8;
        const dim3 grid(t.ntrials, 1, m_exec_beams);
        gpu_utils::check_kernel_launch_params(grid, dim3(kWarps * 32));
        auto* rings = active_top_ring<T>();
        detail::kernel_direct_top_target<T><<<grid, kWarps * 32, 0, stream>>>(
            lvl_ptr(top_k), static_cast<int64_t>(m_half_elems),
            static_cast<int>(m_chunk), rings, t.ring_size,
            thrust::raw_pointer_cast(t.ring_off.data()),
            thrust::raw_pointer_cast(t.ring_len.data()),
            thrust::raw_pointer_cast(t.leaf_off.data()),
            thrust::raw_pointer_cast(t.leaves.data()),
            thrust::raw_pointer_cast(t.out_row.data()), t.ntrials, nullptr, 0,
            0, m_chunk_pos, static_cast<int>(m_active),
            m_skew_batch_top_grid[b], m_skew_batch_top_grid[b + 1], false);
    }
}

bool FDMTCudaEngine::resolve_direct_nonpacked_f32(cudaStream_t stream) {
    if (!m_direct || m_direct->nonpacked_flag.empty()) {
        return false;
    }
    if (m_next_pos >= m_direct_f32_until) {
        if (m_direct_f32_has_nonpacked || m_direct_f32_dirty) {
            m_direct_f32_has_nonpacked = false;
            m_direct_f32_dirty         = false;
            gpu_utils::check_gpu_call(cudaMemsetAsync(
                thrust::raw_pointer_cast(m_direct->nonpacked_flag.data()), 0,
                sizeof(int), stream));
        }
        return false;
    }
    if (m_direct_f32_dirty) {
        int flag = 0;
        gpu_utils::check_gpu_call(cudaMemcpyAsync(
            &flag, thrust::raw_pointer_cast(m_direct->nonpacked_flag.data()),
            sizeof(int), cudaMemcpyDeviceToHost, stream));
        gpu_utils::check_gpu_call(cudaStreamSynchronize(stream));
        m_direct_f32_dirty = false;
        if (flag != 0) {
            m_direct_f32_has_nonpacked = true;
        } else if (!m_direct_f32_has_nonpacked) {
            m_direct_f32_until = 0;
            return false;
        }
    }
    return m_direct_f32_has_nonpacked;
}

template <typename Input>
void FDMTCudaEngine::launch_direct(const Input& input, cudaStream_t stream) {
    auto& d                = *m_direct;
    const int nchans       = static_cast<int>(m_plan.get_nchans());
    const int active       = static_cast<int>(m_active);
    const int valid_active = static_cast<int>(m_active_valid);
    if (d.skewed) {
        auto* wring = thrust::raw_pointer_cast(d.win_ring.data()) +
                      (m_active_beam * static_cast<SizeType>(d.win_ring_size));
        int* flag_p = d.nonpacked_flag.empty()
                          ? nullptr
                          : thrust::raw_pointer_cast(d.nonpacked_flag.data());
        const dim3 wgrid((active + 255) / 256, std::min(nchans, kMaxGridY),
                         m_exec_beams);
        gpu_utils::check_kernel_launch_params(wgrid, dim3(256));
        detail::kernel_direct_write_ring<Input, float>
            <<<wgrid, 256, 0, stream>>>(
                wring, d.win_ring_size,
                thrust::raw_pointer_cast(d.chan_ring_off.data()),
                thrust::raw_pointer_cast(d.chan_ring_len.data()), input, nchans,
                active, m_chunk_pos, flag_p, valid_active);
        const auto lvl_ptr = [&](SizeType l) {
            return reinterpret_cast<float*>(m_levels_d[l].base);
        };
        for (SizeType b = 0; b < m_skew_nbatches; ++b) {
            const int32_t sub0    = d.batch_sub_off[b];
            const int32_t nsubs_b = d.batch_sub_off[b + 1] - sub0;
            if (nsubs_b > 0) {
                const int ntiles_b =
                    (active + d.batch_max_extra[b] + detail::kDirectTile - 1) /
                    detail::kDirectTile;
                const SizeType smem_ds_b  = d.batch_smem[b];
                const SizeType smem_u32_b = d.batch_smem_u32[b];
                const int elems_ds_b =
                    static_cast<int>(smem_ds_b / sizeof(detail::DirectFloat2));
                const int elems_u32_b =
                    static_cast<int>(smem_u32_b / sizeof(uint32_t));
                const dim3 lgrid(nsubs_b, ntiles_b, m_exec_beams);
                gpu_utils::check_kernel_launch_params(
                    lgrid, dim3(detail::kDirectWarps * 32));
                const auto args_ds = std::make_tuple(
                    static_cast<const float*>(wring), d.win_ring_size,
                    thrust::raw_pointer_cast(d.chan_ring_off.data()),
                    thrust::raw_pointer_cast(d.chan_ring_len.data()),
                    thrust::raw_pointer_cast(d.subs.data()) + sub0,
                    thrust::raw_pointer_cast(d.leaf_off.data()),
                    thrust::raw_pointer_cast(d.leaves.data()),
                    lvl_ptr(d.levels), static_cast<int>(m_chunk),
                    level_beam_stride(d.levels), elems_ds_b, m_chunk_pos,
                    active);
                if constexpr (detail::kFDMTPackedInput<Input>) {
                    const SizeType eff = effective_nbits_at(
                        m_chunk_pos, static_cast<SizeType>(input.nbits));
                    // When m_direct_f32_has_nonpacked is false, any float
                    // history in reach holds exact integers in [0, 65535]
                    // (matching CPU skew's m_nonpacked_until), so check
                    // uint32 overflow at <=16 bits.
                    const SizeType sum_nbits = std::min<SizeType>(eff, 16);
                    const bool use_ds = (m_direct_f32_has_nonpacked &&
                                         m_chunk_pos < m_direct_f32_until) ||
                                        !m_direct_packed[sum_nbits];
                    if (use_ds) {
                        // Float history (possibly negative/fractional/>65535)
                        // is still within reach, or packed leaf sum > uint32:
                        // sum in DirectFloat2.
                        std::apply(
                            [&](auto... a) {
                                detail::kernel_direct_level_skewed<
                                    float, detail::DirectFloat2, float>
                                    <<<lgrid, detail::kDirectWarps * 32,
                                       smem_ds_b, stream>>>(a...);
                            },
                            args_ds);
                    } else {
                        // Packed input keeps the tree's rounded box means
                        // (exact integer sums, see FDMTDirectRound).
                        const auto bm = box_means_for(input);
                        const detail::FDMTDirectRound rnd{
                            .round = m_use_box_smearing ? bm.round : nullptr,
                            .round_u64 = bm.round_u64,
                            .unit      = m_use_box_smearing ? m_int_unit : 1.0F,
                        };
                        detail::kernel_direct_level_skewed<
                            float, uint32_t, uint32_t, true, float>
                            <<<lgrid, detail::kDirectWarps * 32, smem_u32_b,
                               stream>>>(
                                static_cast<const float*>(wring),
                                d.win_ring_size,
                                thrust::raw_pointer_cast(
                                    d.chan_ring_off.data()),
                                thrust::raw_pointer_cast(
                                    d.chan_ring_len.data()),
                                thrust::raw_pointer_cast(d.subs.data()) + sub0,
                                thrust::raw_pointer_cast(d.leaf_off.data()),
                                thrust::raw_pointer_cast(d.leaves.data()),
                                lvl_ptr(d.levels), static_cast<int>(m_chunk),
                                level_beam_stride(d.levels), elems_u32_b,
                                m_chunk_pos, active, rnd);
                    }
                } else {
                    std::apply(
                        [&](auto... a) {
                            detail::kernel_direct_level_skewed<
                                float, detail::DirectFloat2, float>
                                <<<lgrid, detail::kDirectWarps * 32, smem_ds_b,
                                   stream>>>(a...);
                        },
                        args_ds);
                }
            }
            if (m_skew_nbatches > 1 && m_top) {
                launch_skewed_batch_mid<float>(b, lvl_ptr, stream);
            }
        }
        gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                        "): skewed direct levels failed");
        return;
    }
    constexpr int kRows = detail::kDirectRowsPerWarp * detail::kDirectWarps;
    const int ntiles = (active + detail::kDirectTile - 1) / detail::kDirectTile;
    const auto total_z = static_cast<int64_t>(m_exec_beams) * ntiles;
    const dim3 grid(
        (d.max_rows + kRows - 1) / kRows, d.nsubs,
        static_cast<unsigned>(std::min<int64_t>(total_z, kMaxGridY)));
    gpu_utils::check_kernel_launch_params(grid,
                                          dim3(detail::kDirectWarps * 32));
    const dim3 pgrid(nchans, 1, m_exec_beams);
    gpu_utils::check_kernel_launch_params(pgrid, dim3(detail::kPrefixThreads));
    if constexpr (detail::kFDMTPackedInput<Input>) {
        const SizeType eff =
            effective_nbits_at(m_chunk_pos, static_cast<SizeType>(input.nbits));
        if ((m_direct_f32_has_nonpacked && m_chunk_pos < m_direct_f32_until) ||
            eff >= 32 || !m_direct_packed[eff]) {
            auto* prefix = thrust::raw_pointer_cast(d.prefix_ds.data());
            detail::kernel_direct_prefix<Input, detail::DirectFloat2>
                <<<pgrid, detail::kPrefixThreads, 0, stream>>>(
                    input, m_direct_win_in, d.window, nchans, active, prefix,
                    d.pitch, valid_active);
            detail::kernel_direct_level<detail::DirectFloat2, float>
                <<<grid, detail::kDirectWarps * 32, d.smem, stream>>>(
                    prefix, d.pitch, d.window, nchans,
                    thrust::raw_pointer_cast(d.subs.data()),
                    thrust::raw_pointer_cast(d.leaf_off.data()),
                    thrust::raw_pointer_cast(d.leaves.data()),
                    reinterpret_cast<float*>(m_levels_d[d.levels].base),
                    static_cast<int>(m_chunk), level_beam_stride(d.levels),
                    d.cpass, active, ntiles, {}, total_z);
        } else {
            // Packed input: level K exactly as the tree computes it, the
            // integer sum of the leaves' rounded box means (exact uint32_t
            // box sums from uint32_t running sums), in level K's type.
            auto* prefix = reinterpret_cast<uint32_t*>(
                thrust::raw_pointer_cast(d.prefix_ds.data()));
            detail::kernel_direct_prefix<Input, uint32_t>
                <<<pgrid, detail::kPrefixThreads, 0, stream>>>(
                    input, m_direct_win_in, d.window, nchans, active, prefix,
                    d.pitch, valid_active);
            const auto bm = box_means_for(input);
            const detail::FDMTDirectRound rnd{
                .round     = m_use_box_smearing ? bm.round : nullptr,
                .round_u64 = bm.round_u64,
                .unit      = m_use_box_smearing ? m_int_unit : 1.0F,
            };
            with_elem(m_levels_d[d.levels].type, [&](auto tag) {
                using TStore = decltype(tag);
                detail::kernel_direct_level<uint32_t, uint32_t, true, TStore>
                    <<<grid, detail::kDirectWarps * 32, d.smem_u32, stream>>>(
                        prefix, d.pitch, d.window, nchans,
                        thrust::raw_pointer_cast(d.subs.data()),
                        thrust::raw_pointer_cast(d.leaf_off.data()),
                        thrust::raw_pointer_cast(d.leaves.data()),
                        reinterpret_cast<TStore*>(m_levels_d[d.levels].base),
                        static_cast<int>(m_chunk), level_beam_stride(d.levels),
                        d.cpass_u32, active, ntiles, rnd, total_z);
            });
        }
    } else {
        auto* prefix = thrust::raw_pointer_cast(d.prefix_ds.data());
        detail::kernel_direct_prefix<Input, detail::DirectFloat2>
            <<<pgrid, detail::kPrefixThreads, 0, stream>>>(
                input, m_direct_win_in, d.window, nchans, active, prefix,
                d.pitch, valid_active);
        detail::kernel_direct_level<detail::DirectFloat2, float>
            <<<grid, detail::kDirectWarps * 32, d.smem, stream>>>(
                prefix, d.pitch, d.window, nchans,
                thrust::raw_pointer_cast(d.subs.data()),
                thrust::raw_pointer_cast(d.leaf_off.data()),
                thrust::raw_pointer_cast(d.leaves.data()),
                reinterpret_cast<float*>(m_levels_d[d.levels].base),
                static_cast<int>(m_chunk), level_beam_stride(d.levels), d.cpass,
                active, ntiles, {}, total_z);
    }
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): direct levels failed");
}

template <typename Input>
void FDMTCudaEngine::advance_direct_window(const Input& input,
                                           cudaStream_t stream) {
    if (!m_direct || m_direct->skewed || m_mode != FDMTMode::kValid) {
        return;
    }
    auto& d         = *m_direct;
    const int nsubs = static_cast<int>(m_plan.get_nchans());
    const dim3 block(256);
    const dim3 grid((d.window + 255) / 256, std::min(nsubs, kMaxGridY),
                    m_exec_beams);
    gpu_utils::check_kernel_launch_params(grid, block);
    int* flag_p = d.nonpacked_flag.empty()
                      ? nullptr
                      : thrust::raw_pointer_cast(d.nonpacked_flag.data());
    kernel_advance_history_window<Input><<<grid, block, 0, stream>>>(
        m_direct_win_out, m_direct_win_in, input, nsubs,
        static_cast<int>(m_active), d.window, flag_p,
        static_cast<int>(m_active_valid));
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): direct window update failed");
    m_direct_filled = std::min<SizeType>(static_cast<SizeType>(d.window),
                                         m_direct_filled + m_active);
}

void FDMTCudaEngine::rebuild_direct_history(cudaStream_t stream) const {
    if (!m_direct || !m_direct_stale || m_direct->skewed) {
        return;
    }
    const auto& d = *m_direct;
    const auto* win =
        thrust::raw_pointer_cast(m_direct->win[m_parity ? 1 : 0].data());
    auto* ring = const_cast<float*>( // NOLINT: device buffer, host const
        thrust::raw_pointer_cast(m_tree_ring_d.data()));
    for (SizeType l = 1; l <= d.levels; ++l) {
        const int n = static_cast<int>(d.hist_coords[l].size());
        if (n == 0) {
            continue;
        }
        const dim3 grid((d.hist_max_delay[l] + 255) / 256,
                        std::min(n, kMaxGridY), m_nbeams);
        const auto args = std::make_tuple(
            win, d.window, static_cast<int>(m_plan.get_nchans()),
            thrust::raw_pointer_cast(d.hist_coords[l].data()), n,
            thrust::raw_pointer_cast(d.hist_leaves.data()), ring,
            static_cast<int64_t>(m_ring_size),
            static_cast<int64_t>(m_fifo_size), m_next_pos);
        if (m_direct_nbits != 0) {
            // Packed direct chunks: the tree's rounded box means.
            const auto bm = box_means(m_direct_nbits);
            const detail::FDMTDirectRound rnd{
                .round     = m_use_box_smearing ? bm.round : nullptr,
                .round_u64 = bm.round_u64,
                .unit      = m_use_box_smearing ? m_int_unit : 1.0F,
            };
            std::apply(
                [&](auto... a) {
                    detail::kernel_direct_rebuild_history<true>
                        <<<grid, 256, 0, stream>>>(a..., rnd);
                },
                args);
        } else {
            std::apply(
                [&](auto... a) {
                    detail::kernel_direct_rebuild_history<>
                        <<<grid, 256, 0, stream>>>(a...);
                },
                args);
        }
    }
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): direct history rebuild failed");
    m_direct_stale = false;
}

void FDMTCudaEngine::build_skewed_direct_from_windows(
    const std::vector<int32_t>& s_hi_k,
    const std::vector<int32_t>& sp_k,
    const std::vector<SizeType>& batch_grid_off) {
    const SizeType k  = kDirectLevels;
    const bool packed = m_search_nbits != 32;
    const auto box_w  = detail::make_fdmt_direct_box_weights(
        m_plan.get_box_weights(), m_box_w_h, packed);
    auto dplan = detail::build_fdmt_direct_skewed_plan(
        m_plan, k, m_use_box_smearing, box_w, m_chunk, s_hi_k, sp_k,
        batch_grid_off);
    const auto per_channel_u32 =
        static_cast<SizeType>(dplan.max_span + detail::kDirectTile + 1) *
        sizeof(uint32_t);
    const auto per_channel_ds =
        static_cast<SizeType>(dplan.max_span + detail::kDirectTile + 1) *
        sizeof(detail::DirectFloat2);
    const auto per_channel = packed ? per_channel_u32 : per_channel_ds;
    constexpr std::string_view kLimMsg =
        "FDMT (" DMT_GPU_NAME "): skewed direct levels shared memory limit";
    const SizeType optin_ds  = !packed
                                   ? gpu_utils::dynamic_smem_limit(
                                         detail::kernel_direct_level_skewed<
                                             float, detail::DirectFloat2, float>,
                                         m_device_id, kLimMsg)
                                   : 0;
    const SizeType optin_u32 = [&]() -> SizeType {
        if (!packed) {
            return gpu_utils::dynamic_smem_limit(
                detail::kernel_direct_level_skewed<float, uint32_t, uint32_t,
                                                   true, float>,
                m_device_id, kLimMsg);
        }
        if (m_search_nbits <= 8 && m_search_u32) {
            return gpu_utils::dynamic_smem_limit(
                detail::kernel_direct_level_skewed<uint8_t, uint32_t, uint32_t>,
                m_device_id, kLimMsg);
        }
        if (m_search_nbits <= 8) {
            return gpu_utils::dynamic_smem_limit(
                detail::kernel_direct_level_skewed<uint8_t, uint32_t, uint64_t>,
                m_device_id, kLimMsg);
        }
        if (m_search_u32) {
            return gpu_utils::dynamic_smem_limit(
                detail::kernel_direct_level_skewed<uint16_t, uint32_t,
                                                   uint32_t>,
                m_device_id, kLimMsg);
        }
        return gpu_utils::dynamic_smem_limit(
            detail::kernel_direct_level_skewed<uint16_t, uint32_t, uint64_t>,
            m_device_id, kLimMsg);
    }();
    const SizeType optin = packed ? optin_u32 : std::min(optin_ds, optin_u32);
    if (per_channel > optin) {
        return;
    }
    if (!packed) {
        compute_direct_packed_support(dplan.leaf_off, dplan.leaves);
    }
    auto d           = std::make_unique<DirectLevelsD>();
    d->levels        = k;
    d->skewed        = true;
    d->window        = dplan.window;
    d->nsubs         = static_cast<int>(dplan.subs.size());
    d->max_rows      = dplan.max_rows;
    d->max_extra     = dplan.max_extra;
    d->total_elems   = static_cast<SizeType>(dplan.total_elems);
    d->win_ring_size = dplan.win_ring_size;
    d->row_off       = std::move(dplan.row_off);
    d->batch_sub_off = std::move(dplan.batch_sub_off);
    d->cpass         = static_cast<int>(std::min<SizeType>(
        static_cast<SizeType>(dplan.max_nc), optin / per_channel));
    d->smem          = static_cast<SizeType>(d->cpass) * per_channel;
    d->cpass_u32     = static_cast<int>(std::min<SizeType>(
        static_cast<SizeType>(dplan.max_nc), optin_u32 / per_channel_u32));
    d->smem_u32      = static_cast<SizeType>(d->cpass_u32) * per_channel_u32;
    // Per-batch tight SMEM and tile extent: wide fractional-bandwidth plans
    // (e.g. UWL 704-4032 MHz) have 10-100x smaller span/extra at the top of
    // the band than at the bottom, so sizing SMEM and tiles per batch avoids
    // forcing low-frequency 1-block/SM SMEM and 1-channel passes on the whole
    // band.
    const SizeType nbatches =
        d->batch_sub_off.size() > 1 ? d->batch_sub_off.size() - 1 : 0;
    d->batch_max_extra.resize(nbatches, 0);
    d->batch_smem.resize(nbatches, 0);
    d->batch_smem_u32.resize(nbatches, 0);
    for (SizeType b = 0; b < nbatches; ++b) {
        const int32_t s0 = d->batch_sub_off[b];
        const int32_t s1 = d->batch_sub_off[b + 1];
        int32_t b_span   = 0;
        int32_t b_nc     = 1;
        int32_t b_extra  = 0;
        for (int32_t s = s0; s < s1; ++s) {
            b_span  = std::max(b_span, dplan.subs[s].span);
            b_nc    = std::max(b_nc, dplan.subs[s].nc);
            b_extra = std::max(b_extra, dplan.subs[s].extra);
        }
        d->batch_max_extra[b] = b_extra;
        const auto pchan_ds =
            static_cast<SizeType>(b_span + detail::kDirectTile + 1) *
            sizeof(detail::DirectFloat2);
        const auto pchan_u32 =
            static_cast<SizeType>(b_span + detail::kDirectTile + 1) *
            sizeof(uint32_t);
        const SizeType cp_ds = std::max<SizeType>(
            1,
            std::min<SizeType>(static_cast<SizeType>(b_nc), optin / pchan_ds));
        const SizeType cp_u32 = std::max<SizeType>(
            1, std::min<SizeType>(static_cast<SizeType>(b_nc),
                                  optin_u32 / pchan_u32));
        d->batch_smem[b]     = std::min(optin, cp_ds * pchan_ds);
        d->batch_smem_u32[b] = std::min(optin_u32, cp_u32 * pchan_u32);
        d->smem              = std::max(d->smem, d->batch_smem[b]);
        d->smem_u32          = std::max(d->smem_u32, d->batch_smem_u32[b]);
    }
    d->subs          = dplan.subs;
    d->leaf_off      = dplan.leaf_off;
    d->leaves        = dplan.leaves;
    d->chan_ring_len = dplan.chan_ring_len;
    d->chan_ring_off = dplan.chan_ring_off;
    {
        uint64_t h = 1469598103934665603ULL;
        for (const int32_t len : dplan.chan_ring_len) {
            const auto x = static_cast<uint64_t>(len);
            for (int i = 0; i < 8; ++i) {
                h = (h ^ ((x >> (8 * i)) & 0xFFU)) * 1099511628211ULL;
            }
        }
        d->chan_ring_hash = h;
    }
    const auto total_ring = m_nbeams * static_cast<SizeType>(d->win_ring_size);
    if (!packed) {
        d->win_ring.resize(total_ring, 0.0F);
        d->nonpacked_flag.resize(1, 0);
    } else if (m_search_nbits <= 8) {
        d->win_ring_u8.resize(total_ring, 0);
    } else {
        d->win_ring_u16.resize(total_ring, 0);
    }
    const SizeType smem     = d->smem;
    const SizeType smem_u32 = d->smem_u32;
    const auto opt_in       = [&](auto kernel, SizeType bytes) {
        d->kernel_setup.emplace_back([kernel, bytes] {
            gpu_utils::raise_dynamic_smem(
                kernel, bytes,
                "FDMT (" DMT_GPU_NAME
                "): skewed direct levels shared-memory opt-in");
        });
    };
    if (!packed) {
        opt_in(detail::kernel_direct_level_skewed<float, detail::DirectFloat2,
                                                  float>,
               smem);
        // Packed blocks into the float ring (rounded box means, 4 B/elem SMEM).
        opt_in(detail::kernel_direct_level_skewed<float, uint32_t, uint32_t,
                                                  true, float>,
               smem_u32);
    } else if (m_search_nbits <= 8 && m_search_u32) {
        opt_in(detail::kernel_direct_level_skewed<uint8_t, uint32_t, uint32_t>,
               smem_u32);
    } else if (m_search_nbits <= 8) {
        opt_in(detail::kernel_direct_level_skewed<uint8_t, uint32_t, uint64_t>,
               smem_u32);
    } else if (m_search_u32) {
        opt_in(detail::kernel_direct_level_skewed<uint16_t, uint32_t, uint32_t>,
               smem_u32);
    } else {
        opt_in(detail::kernel_direct_level_skewed<uint16_t, uint32_t, uint64_t>,
               smem_u32);
    }
    logging::debug(
        "FDMT (" DMT_GPU_NAME
        "): levels 0..{} skewed direct ({} slices, {} leaves, "
        "win_ring {} MiB, max_span {}, max_extra {}, {} B shared)",
        k, d->nsubs, dplan.leaves.size(),
        (total_ring * (packed ? (m_search_nbits <= 8 ? 1 : 2) : 4)) >> 20,
        dplan.max_span, d->max_extra, d->smem);
    m_direct_filled = static_cast<SizeType>(d->window);
    m_direct        = std::move(d);
    m_fused.reset();
    if (m_allocated) {
        run_kernel_setup();
    }
}

void FDMTCudaEngine::promote_top_ring_to_f32(cudaStream_t stream) {
    if (!m_top || m_top_ring_elem == Elem::kF32) {
        return;
    }
    auto& t         = *m_top;
    const auto n    = static_cast<int64_t>(m_nbeams) * t.ring_size;
    float* ring_f32 = thrust::raw_pointer_cast(t.ring.data());
    if (n > 0) {
        // Widen in place from the top down without any temporary allocation or
        // mid-stream synchronization. In each pass [lo, hi), source bytes
        // [lo*S, hi*S) lie strictly below destination bytes [lo*4, hi*4)
        // whenever lo >= ceil(hi * S / 4); element 0 runs last on 1 thread.
        auto run = [&]<typename TRing>() {
            const auto* src         = reinterpret_cast<const TRing*>(ring_f32);
            constexpr int64_t kElem = static_cast<int64_t>(sizeof(TRing));
            constexpr int64_t kDst  = static_cast<int64_t>(sizeof(float));
            int64_t hi              = n;
            while (hi > 1) {
                const int64_t lo    = ((hi * kElem) + (kDst - 1)) / kDst;
                const int64_t count = hi - lo;
                const dim3 grid(static_cast<unsigned>((count + 255) / 256));
                detail::kernel_promote_top_ring<TRing>
                    <<<grid, 256, 0, stream>>>(src, ring_f32, lo, count,
                                               m_int_unit);
                hi = lo;
            }
            detail::kernel_promote_top_ring<TRing>
                <<<1, 1, 0, stream>>>(src, ring_f32, 0, 1, m_int_unit);
        };
        if (m_top_ring_elem == Elem::kU8) {
            run.template operator()<uint8_t>();
        } else {
            run.template operator()<uint16_t>();
        }
    }
    m_top_ring_elem = Elem::kF32;
}

void FDMTCudaEngine::ensure_top_ring_elem(Elem st_elem, cudaStream_t stream) {
    const auto& t           = *m_top;
    const bool allow_narrow = !t.skewed && !t.target_ring &&
                              m_search_nbits == 32 && st_elem != Elem::kF32 &&
                              (t.level + 16 >= t.target);
    if (m_top_ring_empty) {
        m_top_ring_elem  = allow_narrow ? st_elem : Elem::kF32;
        m_top_ring_empty = false;
        return;
    }
    if (m_top_ring_elem != Elem::kF32 &&
        (!allow_narrow || m_top_ring_elem != st_elem)) {
        promote_top_ring_to_f32(stream);
    }
}

void FDMTCudaEngine::run_top(float* out,
                             int64_t out_beam_stride,
                             int out_row_stride,
                             cudaStream_t stream) {
    const auto& t    = *m_top;
    const Elem st_el = m_levels_d[t.level].type;
    ensure_top_ring_elem(st_el, stream);
    // Packed input on int_tree levels: level k and its ring may be
    // uint8/uint16.
    with_elem(st_el, [&](auto tag) {
        using TState = decltype(tag);
        if (m_top_ring_elem == st_el && st_el != Elem::kF32) {
            run_top_impl<float, TState, TState>(
                reinterpret_cast<const TState*>(m_levels_d[t.level].base),
                level_beam_stride(t.level), out, out_beam_stride,
                out_row_stride, stream, true);
        } else {
            run_top_impl<float, TState, float>(
                reinterpret_cast<const TState*>(m_levels_d[t.level].base),
                level_beam_stride(t.level), out, out_beam_stride,
                out_row_stride, stream, true);
        }
    });
}

void FDMTCudaEngine::update_top_rings(cudaStream_t stream) {
    if (m_top->target_ring) {
        return;
    }
    const auto& t    = *m_top;
    const Elem st_el = m_levels_d[t.level].type;
    ensure_top_ring_elem(st_el, stream);
    with_elem(st_el, [&](auto tag) {
        using TState = decltype(tag);
        if (m_top_ring_elem == st_el && st_el != Elem::kF32) {
            launch_top_ring_update<TState, TState>(
                reinterpret_cast<const TState*>(m_levels_d[t.level].base),
                level_beam_stride(t.level), stream);
        } else {
            launch_top_ring_update<float, TState>(
                reinterpret_cast<const TState*>(m_levels_d[t.level].base),
                level_beam_stride(t.level), stream);
        }
    });
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): direct top rings failed");
    m_top_filled = std::min<SizeType>(static_cast<SizeType>(t.max_ring),
                                      m_top_filled + m_active);
}

void FDMTCudaEngine::rebuild_top_history(cudaStream_t stream) const {
    if (!m_top || !m_top_stale || m_top->skewed) {
        return;
    }
    const auto& t = *m_top;
    auto* ring    = const_cast<float*>( // NOLINT: device buffer, host const
        thrust::raw_pointer_cast(m_tree_ring_d.data()));
    with_elem(m_top_ring_elem, [&](auto tag) {
        using TRing          = decltype(tag);
        const auto* top_ring = reinterpret_cast<const TRing*>(
            thrust::raw_pointer_cast(t.ring.data()));
        for (SizeType l = t.level + 1; l <= t.target; ++l) {
            const int n = static_cast<int>(t.hist_coords[l].size());
            if (n == 0) {
                continue;
            }
            const dim3 grid((t.hist_max_delay[l] + 255) / 256,
                            std::min(n, kMaxGridY), m_nbeams);
            detail::kernel_direct_top_rebuild_history<TRing>
                <<<grid, 256, 0, stream>>>(
                    top_ring, t.ring_size,
                    thrust::raw_pointer_cast(t.ring_off.data()),
                    thrust::raw_pointer_cast(t.ring_len.data()),
                    thrust::raw_pointer_cast(t.hist_coords[l].data()), n,
                    thrust::raw_pointer_cast(t.hist_leaves.data()), ring,
                    static_cast<int64_t>(m_ring_size),
                    static_cast<int64_t>(m_fifo_size), m_next_pos, m_int_unit);
        }
    });
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): direct top history rebuild failed");
    m_top_stale = false;
}

// Called from fdmt_cuda_execute.cu.
template void FDMTCudaEngine::launch_direct_int<uint32_t, uint8_t>(
    const FDMTInputPacked& input, uint8_t* out, cudaStream_t stream);
template void FDMTCudaEngine::launch_direct_int<uint32_t, uint16_t>(
    const FDMTInputPacked& input, uint16_t* out, cudaStream_t stream);
template void FDMTCudaEngine::launch_direct_int<uint32_t, uint32_t>(
    const FDMTInputPacked& input, uint32_t* out, cudaStream_t stream);
template void FDMTCudaEngine::launch_direct_int<uint64_t, uint8_t>(
    const FDMTInputPacked& input, uint8_t* out, cudaStream_t stream);
template void FDMTCudaEngine::launch_direct_int<uint64_t, uint16_t>(
    const FDMTInputPacked& input, uint16_t* out, cudaStream_t stream);
template void FDMTCudaEngine::launch_direct_int<uint64_t, uint64_t>(
    const FDMTInputPacked& input, uint64_t* out, cudaStream_t stream);
template void FDMTCudaEngine::run_top_int<uint32_t>(const uint32_t* level_state,
                                                    uint32_t* out,
                                                    int64_t out_beam_stride,
                                                    cudaStream_t stream);
template void FDMTCudaEngine::run_top_int<uint64_t>(const uint64_t* level_state,
                                                    uint64_t* out,
                                                    int64_t out_beam_stride,
                                                    cudaStream_t stream);
template void FDMTCudaEngine::launch_direct<detail::FDMTInputF32>(
    const detail::FDMTInputF32& input, cudaStream_t stream);
template void FDMTCudaEngine::launch_direct<detail::FDMTInputPacked>(
    const detail::FDMTInputPacked& input, cudaStream_t stream);
template void FDMTCudaEngine::advance_direct_window<detail::FDMTInputF32>(
    const detail::FDMTInputF32& input, cudaStream_t stream);
template void FDMTCudaEngine::advance_direct_window<detail::FDMTInputPacked>(
    const detail::FDMTInputPacked& input, cudaStream_t stream);

} // namespace dmt::algorithms::detail::fdmt_cuda
