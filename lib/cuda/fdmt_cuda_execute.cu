#include "fdmt_cuda_engine.cuh"

// CUDA FDMT engine: execute(), the boxcar search input, the tree and
// fused levels, with their kernels.

namespace dmt::algorithms::detail::fdmt_cuda {

namespace {

/**
 * @brief Level-0 (per-channel) FDMT state initialization kernel.
 *
 * `dt_grid_sub` (this sub-band's local dt grid) is dense, contiguous, and
 * sorted ascending by construction (see `make_plan_iter0` in
 * fdmt_plan_build.cpp), but may start below zero when the plan's overall dt
 * range is negative or straddles zero. Level 0 has no notion of merge
 * *direction* -- that is resolved entirely by the sign-aware tail/head
 * reference swap in `make_plan` (see its doc comment), once per merge, above
 * this level. A row here only ever represents "this single channel's own
 * delay/smearing width of |dt| samples": rows +s and -s are always identical,
 * since a single leaf channel has no other channel to be earlier/later than.
 * This mirrors the CPU implementation's `fdmt_init_channel` in
 * lib/cpu/fdmt_cpu_execute.cpp exactly (see its doc comment for the full
 * rationale) -- every row lookup below is
 * indexed by magnitude `s`, and `write_matches` fans a computed row out to
 * whichever of the +s / -s dt indices are actually present in this
 * sub-band's grid.
 */
template <FDMTMode Mode,
          bool UseBoxSmearing,
          typename Input,
          typename TOut,
          bool HasChanDM = false>
__global__ void
kernel_init_fdmt(const Input waterfall,
                 TOut* __restrict__ state,
                 const int* __restrict__ grids0_dt_grid_ptr,
                 const int* __restrict__ grids0_ndt_ptr,
                 const int* __restrict__ grids0_coord_offset_ptr,
                 int nsubs,
                 int nsamps,
                 int row_stride,
                 int hist_len,
                 int state0_nelements,
                 const float* __restrict__ hist,
                 const detail::FDMTBoxMeans box,
                 const int* __restrict__ box0   = nullptr,
                 const int* __restrict__ order0 = nullptr) {
    const auto isamp =
        static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const auto i_sub = static_cast<int>(blockIdx.y);
    // 64-bit: beam-strided offsets (i_beam * per-beam size) exceed
    // int32 for large blocks with several beams.
    const auto i_beam = static_cast<int64_t>(blockIdx.z);
    if (i_sub >= nsubs || isamp >= nsamps) {
        return;
    }

    const auto* dt_grid_sub =
        &grids0_dt_grid_ptr[grids0_coord_offset_ptr[i_sub]];
    // `nsamps` samples of this chunk; rows `row_stride` apart.
    const auto buffer_offset = (i_beam * state0_nelements) +
                               (grids0_coord_offset_ptr[i_sub] * row_stride);
    const auto ndt_grid_sub  = grids0_ndt_ptr[i_sub];
    const auto wf_row        = (i_beam * nsubs) + i_sub;
    const auto hist_offset   = (i_beam * nsubs * hist_len) + (i_sub * hist_len);
    const auto dt_first      = dt_grid_sub[0];
    const auto dt_last       = dt_grid_sub[ndt_grid_sub - 1];

    // Lambda to fetch sample at relative index (isamp - shift), shift >= 0.
    auto get_sample = [&](int t) -> float {
        if (t >= 0) {
            return waterfall.load(wf_row, t);
        }
        if constexpr (Mode == FDMTMode::kRoll) {
            const int r = t % nsamps;
            return waterfall.load(wf_row, r < 0 ? r + nsamps : r);
        } else if constexpr (Mode == FDMTMode::kValid) {
            return (hist != nullptr) ? hist[hist_offset + hist_len + t] : 0.0F;
        } else {
            return 0.0F; // kFull: zero-padded before t=0
        }
    };

    // Box smearing writes each box's mean (fdmt_box_weights.hpp): the
    // dyadic float mean for float input; for packed input the exact integer
    // box sum (uint32, or uint64 when round_u64) rounded by its recipe, as
    // integer units for integer TOut (int_tree, exact within the type's plan
    // bound) or times 2^-F. The column helper is shared with the fused kernel,
    // so both agree bit for bit.
    const auto put = [&](int i_dt, auto val) {
        state[buffer_offset + (static_cast<int64_t>(i_dt) * row_stride) +
              isamp] = static_cast<TOut>(val);
    };
    if constexpr (HasChanDM) {
        // chan_dm plan: rows from the plan's level-0 boxes.
        const auto coff = grids0_coord_offset_ptr[i_sub];
        const int* bx   = box0 + (detail::kFDMTBoxInts * coff);
        const int* od   = order0 + coff;
        const int ndt   = ndt_grid_sub;
        (void)dt_first;
        (void)dt_last;
        if constexpr (detail::kFDMTPackedInput<Input>) {
            detail::fdmt_init_packed_column_lag<UseBoxSmearing, TOut>(
                box, ndt, bx, od, isamp, get_sample, put);
        } else {
            detail::fdmt_init_column_lag<UseBoxSmearing, float>(
                ndt, bx, od, isamp, get_sample, put,
                [&](int s, float sum) { return box.of_float(s, sum); });
        }
        return;
    }
    if constexpr (detail::kFDMTPackedInput<Input>) {
        detail::fdmt_init_packed_column<UseBoxSmearing, TOut>(
            box, dt_first, dt_last, isamp, get_sample, put);
    } else {
        detail::fdmt_init_column<UseBoxSmearing, float>(
            dt_first, dt_last, isamp, get_sample, put,
            [&](int s, float sum) { return box.of_float(s, sum); });
    }
}

/// Moves the last len[r] samples of each row's window (from index n) to
/// its front, in rounds of n so a round's reads never meet its writes.
template <typename T>
__global__ void kernel_carry_front(T* __restrict__ base,
                                   const SizeType* __restrict__ off,
                                   const int32_t* __restrict__ len,
                                   int n) {
    T* row       = base + off[blockIdx.x];
    const int sp = len[blockIdx.x];
    for (int b = 0; b < sp; b += n) {
        const int end = b + n < sp ? b + n : sp;
        for (int i = b + static_cast<int>(threadIdx.x); i < end;
             i += static_cast<int>(blockDim.x)) {
            row[i] = row[i + n];
        }
        __syncthreads();
    }
}

/// kernel_advance_tree_history: one warp per (coordinate, segment of
/// kAdvanceSegment samples), kAdvanceWarps coordinates per block, so the many
/// short-delay rows of the low levels do not idle a block each.
inline constexpr int kAdvanceWarps   = 8;
inline constexpr int kAdvanceSegment = 256;

/**
 * @brief Advances tree-level cross-block history on GPU (layout as in
 * kernel_execute_iter). A FIFO is shifted from hist_in into hist_out; a
 * ring (hist_in == hist_out) only receives the chunk's newest
 * min(delay, chunk) head samples in place, after the level's merges have
 * read it. Supports arbitrary block sizes and offsets.
 * Grid: x over coordinate groups (strided), y over segments, z over beams.
 */
template <typename TIn = float, typename THist = float>
__global__ __launch_bounds__(
    kAdvanceWarps *
    32) void kernel_advance_tree_history(const TIn* __restrict__ state_in,
                                         const plans::FDMTCoordDPtrs coords_sum,
                                         const THist* hist_in,
                                         THist* hist_out,
                                         int ncoords_sum_cur,
                                         int in_state_nelements,
                                         int64_t hist_stride,
                                         int64_t hist_base,
                                         uint64_t ring_pos,
                                         float int_unit,
                                         int active) {
    constexpr int kWarp = 32;
    const int lane      = static_cast<int>(threadIdx.x) % kWarp;
    const int warp      = static_cast<int>(threadIdx.x) / kWarp;
    const int seg0      = static_cast<int>(blockIdx.y) * kAdvanceSegment;
    // Existing FDMT keeps canonical float history; packed search keeps
    // exact integer history without a conversion through float.
    const float unit      = std::is_integral_v<TIn> ? int_unit : 1.0F;
    const auto to_history = [unit](TIn value) -> THist {
        if constexpr (std::is_integral_v<THist>) {
            return static_cast<THist>(value);
        } else {
            return static_cast<float>(value) * unit;
        }
    };
    // 64-bit: beam-strided offsets (i_beam * per-beam size) exceed
    // int32 for large blocks with several beams.
    const auto i_beam = static_cast<int64_t>(blockIdx.z);
    for (int i_coord = (static_cast<int>(blockIdx.x) * kAdvanceWarps) + warp;
         i_coord < ncoords_sum_cur;
         i_coord += static_cast<int>(gridDim.x) * kAdvanceWarps) {
        const auto offset = coords_sum.offset[i_coord];
        if (offset <= 0 || seg0 >= offset) {
            continue;
        }
        // `active` > 0: this chunk's length (see kernel_execute_iter).
        const auto nsamps_head =
            active > 0 ? active : coords_sum.head_nsamps[i_coord];
        const auto hist_off =
            (i_beam * hist_stride) +
            (static_cast<int64_t>(coords_sum.hist_offset[i_coord]) - hist_base);
        const auto head_idx_base =
            (i_beam * in_state_nelements) + coords_sum.head_buf_offset[i_coord];
        const bool ring  = ring_pos != kFifoHistory;
        const int newest = nsamps_head < offset ? nsamps_head : offset;
        const int count  = ring ? newest : offset;
        const int end =
            seg0 + kAdvanceSegment < count ? seg0 + kAdvanceSegment : count;
        const int first = nsamps_head - newest;
        const int slot0 =
            ring ? static_cast<int>((ring_pos + static_cast<uint64_t>(first)) %
                                    static_cast<uint64_t>(offset))
                 : 0;
        for (int k = seg0 + lane; k < end; k += kWarp) {
            if (ring) {
                int slot = slot0 + k;
                slot -= slot >= offset ? offset : 0;
                hist_out[hist_off + slot] =
                    to_history(state_in[head_idx_base + first + k]);
            } else if (nsamps_head >= offset) {
                hist_out[hist_off + k] = to_history(
                    state_in[head_idx_base + (nsamps_head - offset + k)]);
            } else if (k < offset - nsamps_head) {
                hist_out[hist_off + k] =
                    (hist_in != nullptr) ? hist_in[hist_off + k + nsamps_head]
                                         : THist{0};
            } else {
                hist_out[hist_off + k] = to_history(
                    state_in[head_idx_base + (k - (offset - nsamps_head))]);
            }
        }
    } // i_coord
}

/// @brief Thread-block execution policy of detail::fdmt_fused_tile: rows
/// strided over the block's warps, a row's cells over the warp's lanes, and
/// __syncthreads() as the barrier.
struct DeviceBlock {
    template <typename Row>
    __host__ __device__ void
    for_each_row(int nrows, int width, Row&& row) const {
#if DMT_GPU_DEVICE_PASS
        constexpr int kWarp = 32;
        const int lane      = static_cast<int>(threadIdx.x) % kWarp;
        const int nwarps    = static_cast<int>(blockDim.x) / kWarp;
        for (int r = static_cast<int>(threadIdx.x) / kWarp; r < nrows;
             r += nwarps) {
            auto cell = row(r);
            for (int j = lane; j < width; j += kWarp) {
                cell(j);
            }
        }
#else
        (void)nrows;
        (void)width;
        (void)row;
#endif
    }
    __host__ __device__ void sync() const {
#if DMT_GPU_DEVICE_PASS
        __syncthreads();
#endif
    }
};

/**
 * @brief Fused level-0 initialisation + tree merges 1..F (see
 * fdmt_fused_tile.hpp). One block per (time tile, channel group, beam);
 * dynamic shared memory holds the group's intermediate levels. Writes level
 * F, and in valid mode the fused levels' tree history, exactly as the
 * unfused kernels would. The integer search (uint32_t / uint64_t TOut)
 * keeps its levels and FIFO history as those integers.
 */
template <FDMTMode Mode,
          bool UseBoxSmearing,
          typename Input,
          typename TOut,
          bool HasChanDM = false>
__global__ void kernel_fused_levels(
    const Input waterfall,
    TOut* __restrict__ state_out,
    const detail::FDMTFusedTileArgs args,
    int64_t out_beam_stride,
    const float* __restrict__ hist0,
    const detail::FDMTFusedTileElem<TOut>* __restrict__ thist_in,
    detail::FDMTFusedTileElem<TOut>* __restrict__ thist_out,
    int64_t tree_hist_size) {
    // 16-byte aligned: uint64_t tiles.
    extern __shared__ __align__(16) unsigned char fused_smem[];
    auto* smem = reinterpret_cast<detail::FDMTFusedTileElem<TOut>*>(fused_smem);
    const auto i_beam       = static_cast<int64_t>(blockIdx.z);
    const auto hist0_stride = static_cast<int64_t>(args.nsubs) * args.hist_len;
    detail::fdmt_fused_tile<Mode, UseBoxSmearing, DeviceBlock, Input, TOut,
                            HasChanDM>(
        DeviceBlock{}, waterfall, i_beam * args.nsubs,
        state_out + (i_beam * out_beam_stride), args,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), smem,
        (hist0 != nullptr) ? hist0 + (i_beam * hist0_stride) : nullptr,
        (thist_in != nullptr) ? thist_in + (i_beam * tree_hist_size) : nullptr,
        (thist_out != nullptr) ? thist_out + (i_beam * tree_hist_size)
                               : nullptr);
}

} // namespace

namespace {
// Host rows -> device rows `dpitch` apart, in calls of at most about 2 MiB.
// Pageable pitched copies reach about half the bandwidth of one contiguous
// copy (L40); larger calls were slower still (meerkat L-band float search
// on host input: 291x real time with a whole-block copy, 209x with 8 MiB
// calls, 224x with 2 MiB calls). UWL plans lose <= 2%, packed input none.
void copy_rows_to_device(void* dst,
                         SizeType dpitch,
                         const void* src,
                         SizeType spitch,
                         SizeType width,
                         SizeType rows,
                         cudaStream_t stream) {
    constexpr SizeType kCallBytes = SizeType{2} << 20;
    const SizeType per_call       = std::max<SizeType>(1, kCallBytes / width);
    for (SizeType r0 = 0; r0 < rows; r0 += per_call) {
        const SizeType n = std::min(per_call, rows - r0);
        gpu_utils::check_gpu_call(
            cudaMemcpy2DAsync(
                static_cast<std::byte*>(dst) + (r0 * dpitch), dpitch,
                static_cast<const std::byte*>(src) + (r0 * spitch), spitch,
                width, n, cudaMemcpyHostToDevice, stream),
            "FDMT (" DMT_GPU_NAME "): host search input copy failed");
    }
}
} // namespace

void FDMTCudaEngine::execute_search(DeviceSpan<const float> waterfall,
                                    detail::FDMTSearchSink& sink,
                                    Stream queue) {
    check_inputs(waterfall.size(), m_nbeams * m_plan.get_dmt_size());
    const SizeType nchans = m_plan.get_nchans();
    const SizeType ns     = m_plan.get_nsamps();
    search_float(
        [&](SizeType beam, SizeType t0, SizeType /*active*/,
            cudaStream_t /*stream*/) {
            const detail::FDMTInputF32 input{.data   = waterfall.data() +
                                                       (beam * nchans * ns),
                                             .nsamps = static_cast<int>(ns),
                                             .keep   = active_search_keep()};
            return chunk_input(input, t0);
        },
        sink, queue);
}

void FDMTCudaEngine::execute_search(std::span<const float> waterfall,
                                    detail::FDMTSearchSink& sink) {
    check_inputs(waterfall.size(), m_nbeams * m_plan.get_dmt_size());
    if (!m_search_only || m_search_nbits != 32) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): host search needs a float search-only engine");
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    // Default stream, as the host overloads of FDMTBoxcar.
    const Stream queue{};
    const SizeType ns     = m_plan.get_nsamps();
    const SizeType nchans = m_plan.get_nchans();
    float* staged         = thrust::raw_pointer_cast(m_search_in_f32_d.data());
    search_float(
        [&](SizeType beam, SizeType t0, SizeType active, cudaStream_t stream) {
            // Rows of one beam's chunk, m_chunk apart; the previous chunk's
            // kernels are ahead of the copy on the same stream.
            copy_rows_to_device(staged, m_chunk * sizeof(float),
                                waterfall.data() + (beam * nchans * ns) + t0,
                                ns * sizeof(float), active * sizeof(float),
                                nchans, stream);
            return detail::FDMTInputF32{.data   = staged,
                                        .nsamps = static_cast<int>(m_chunk),
                                        .keep   = active_search_keep()};
        },
        sink, queue);
}

template <typename Source>
void FDMTCudaEngine::search_float(const Source& chunk_at,
                                  detail::FDMTSearchSink& sink,
                                  Stream queue) {
    const SizeType root = m_plan.get_niters();
    if (m_mode != FDMTMode::kValid || get_fuse_levels() >= root) {
        throw std::logic_error(
            "FDMT search requires valid mode and a separate root");
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(queue);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    // Rebuild stale histories across all beams once before beam-outer loop.
    const detail::FDMTInputF32 probe{};
    if (!use_direct(probe, m_float_levels)) {
        rebuild_direct_history(stream);
    }
    if (!use_top(m_float_levels)) {
        rebuild_top_history(stream);
    }
    const StreamCursors saved   = save_cursors();
    StreamCursors final_cursors = saved;
    for (SizeType beam = 0; beam < m_nbeams; ++beam) {
        restore_cursors(saved);
        m_active_beam = beam;
        m_exec_beams  = 1;
        for (SizeType t0 = 0; t0 < m_plan.get_nsamps(); t0 += m_chunk) {
            const SizeType active = std::min(m_chunk, m_plan.get_nsamps() - t0);
            m_active_valid =
                t0 < m_valid_nsamps ? std::min(active, m_valid_nsamps - t0) : 0;
            start(chunk_at(beam, t0, active, stream), m_float_levels, nullptr,
                  active, stream, true);
            const auto consume = [&](SizeType l, SizeType source) {
                const auto hist = tree_history(l);
                sink.consume(
                    l, {
                           .state = reinterpret_cast<const float*>(
                               m_levels_d[source].base),
                           .prev_state = l > 0 ? reinterpret_cast<const float*>(
                                                     m_levels_d[l - 1].base)
                                               : nullptr,
                           .history    = hist.in,
                           .row_stride =
                               m_chunk + (source < m_level_max_extra.size()
                                              ? m_level_max_extra[source]
                                              : 0),
                           .beam_stride    = 0,
                           .history_stride = 0,
                           .history_base   = static_cast<SizeType>(hist.base),
                           .nsamps         = m_active,
                           .sample_begin   = m_chunk_pos,
                           .history_ring   = hist.ring != kFifoHistory,
                           .beam_begin     = beam,
                           .beam_count     = 1,
                           .stream         = queue,
                       });
            };
            consume(m_current_level, m_current_level);
            if (m_top_chunk && m_top->target < root) {
                while (m_current_level < m_top->level) {
                    const SizeType next = m_current_level + 1;
                    execute_iter_device(next, stream, /*regular_only=*/true,
                                        /*advance_hist=*/true);
                    m_current_level = next;
                }
                run_top(
                    reinterpret_cast<float*>(m_levels_d[m_top->target].base),
                    level_beam_stride(m_top->target), static_cast<int>(m_chunk),
                    stream);
            }
            const SizeType last = (m_top_chunk && m_top->target == root)
                                      ? m_top->level
                                      : root - 1;
            while (m_current_level < last) {
                const SizeType next = m_current_level + 1;
                // The merge kernel may have advanced the regular rows'
                // rings itself; advance only the rest after the search read
                // the history.
                const int coord_begin =
                    execute_iter_device(next, stream, /*regular_only=*/true,
                                        /*advance_hist=*/false);
                m_current_level = next;
                consume(next, next);
                advance_tree_history<float>(
                    reinterpret_cast<const float*>(m_levels_d[next - 1].base),
                    next, stream, coord_begin);
            }
            if (m_top_chunk && m_top->windowed) {
                run_windowed_top<float>(
                    stream, [&](SizeType l, const float* st) {
                        sink.consume(l, windowed_input<float>(l, st, queue));
                    });
            } else if (m_top_chunk && m_top->target == root) {
                // The direct top materialises this chunk's trials.
                auto* trials = thrust::raw_pointer_cast(m_top->trials.data());
                const auto trial_stride =
                    m_plan.get_container().coordinates[root].size() * m_chunk;
                run_top(trials, static_cast<int64_t>(trial_stride),
                        static_cast<int>(m_chunk), stream);
                sink.consume(root, {
                                       .state             = trials,
                                       .row_stride        = m_chunk,
                                       .beam_stride       = 0,
                                       .nsamps            = m_active,
                                       .sample_begin      = m_chunk_pos,
                                       .materialized_root = true,
                                       .beam_begin        = beam,
                                       .beam_count        = 1,
                                       .stream            = queue,
                                   });
            } else {
                consume(root, root - 1);
                advance_tree_history<float>(
                    reinterpret_cast<const float*>(m_levels_d[root - 1].base),
                    root, stream);
            }
            m_current_level  = root;
            m_is_initialized = false;
        }
        if (beam == 0) {
            final_cursors = save_cursors();
        }
    }
    m_active_beam = 0;
    restore_cursors(final_cursors);
    work.mark();
}

void FDMTCudaEngine::execute_search(DeviceSpan<const uint8_t> waterfall,
                                    SizeType nbits,
                                    detail::FDMTSearchSink& sink,
                                    Stream queue) {
    if (nbits == 32 || nbits != m_search_nbits) {
        throw std::invalid_argument(
            "FDMT integer search: input bit depth mismatch");
    }
    check_packed_inputs(waterfall.size(), nbits,
                        m_nbeams * m_plan.get_dmt_size());
    const gpu_utils::ScopedDevice dev(m_device_id);
    const SizeType nchans = m_plan.get_nchans();
    const SizeType row_bytes =
        bit_pack_utils::packed_row_bytes(m_plan.get_nsamps(), nbits);
    search_packed(
        [&](SizeType beam, SizeType t0, SizeType /*active*/,
            cudaStream_t /*stream*/) {
            const FDMTInputPacked full{.data      = waterfall.data() +
                                                    (beam * nchans * row_bytes),
                                       .row_bytes = static_cast<int>(row_bytes),
                                       .nbits     = static_cast<int>(nbits),
                                       .keep      = active_search_keep(),
                                       .fill      = m_search_fill};
            return chunk_input(full, t0);
        },
        nbits, sink, queue);
}

void FDMTCudaEngine::execute_search(std::span<const uint8_t> waterfall,
                                    SizeType nbits,
                                    detail::FDMTSearchSink& sink) {
    if (nbits == 32 || nbits != m_search_nbits) {
        throw std::invalid_argument(
            "FDMT integer search: input bit depth mismatch");
    }
    check_packed_inputs(waterfall.size(), nbits,
                        m_nbeams * m_plan.get_dmt_size());
    if (!m_search_only) {
        throw std::logic_error("FDMT (" DMT_GPU_NAME
                               "): host search needs a search-only engine");
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    const Stream queue{};
    const SizeType nchans = m_plan.get_nchans();
    const SizeType row_bytes =
        bit_pack_utils::packed_row_bytes(m_plan.get_nsamps(), nbits);
    const SizeType staged_row =
        bit_pack_utils::packed_row_bytes(m_chunk, nbits);
    uint8_t* staged = thrust::raw_pointer_cast(m_search_in_packed_d.data());
    search_packed(
        [&](SizeType beam, SizeType t0, SizeType active, cudaStream_t stream) {
            // Chunks start on a whole byte (multiples of 64 samples).
            copy_rows_to_device(staged, staged_row,
                                waterfall.data() + (beam * nchans * row_bytes) +
                                    ((t0 * nbits) / 8),
                                row_bytes,
                                bit_pack_utils::packed_row_bytes(active, nbits),
                                nchans, stream);
            return FDMTInputPacked{.data      = staged,
                                   .row_bytes = static_cast<int>(staged_row),
                                   .nbits     = static_cast<int>(nbits),
                                   .keep      = active_search_keep(),
                                   .fill      = m_search_fill};
        },
        nbits, sink, queue);
}

template <typename Source>
void FDMTCudaEngine::search_packed(const Source& chunk_at,
                                   SizeType /*nbits*/,
                                   detail::FDMTSearchSink& sink,
                                   Stream queue) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(queue);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    const StreamCursors saved   = save_cursors();
    StreamCursors final_cursors = saved;
    for (SizeType beam = 0; beam < m_nbeams; ++beam) {
        restore_cursors(saved);
        m_active_beam = beam;
        m_exec_beams  = 1;
        if (m_search_u32) {
            execute_search_int_typed<uint32_t>(
                chunk_at,
                thrust::raw_pointer_cast(m_integer32_ring.data()) +
                    (beam * m_ring_size),
                sink, queue, stream);
        } else {
            execute_search_int_typed<uint64_t>(
                chunk_at,
                thrust::raw_pointer_cast(m_integer_ring.data()) +
                    (beam * m_ring_size),
                sink, queue, stream);
        }
        if (beam == 0) {
            final_cursors = save_cursors();
        }
    }
    m_active_beam = 0;
    restore_cursors(final_cursors);
    work.mark();
}

template <typename TInt, typename Source>
void FDMTCudaEngine::execute_search_int_typed(const Source& chunk_at,
                                              TInt* ring,
                                              detail::FDMTSearchSink& sink,
                                              Stream queue,
                                              cudaStream_t stream) {
    const SizeType root = m_plan.get_niters();
    if (m_direct) {
        execute_search_int_direct<TInt>(chunk_at, ring, sink, queue, stream);
        return;
    }
    // Levels 1..F of the fused kernel keep the FIFO pair (as integers); the
    // levels above them the ring (m_ring_size per beam from
    // ring_base_for_level()), as the float search.
    const SizeType fused = get_fuse_levels();
    const auto h_stride  = static_cast<int64_t>(m_ring_size);
    for (SizeType t0 = 0; t0 < m_plan.get_nsamps(); t0 += m_chunk) {
        m_active = std::min(m_chunk, m_plan.get_nsamps() - t0);
        m_active_valid =
            t0 < m_valid_nsamps ? std::min(m_active, m_valid_nsamps - t0) : 0;
        m_chunk_pos = m_next_pos;
        m_next_pos += m_active;
        // Ping-pong the level-0 history and the FIFOs once per chunk.
        const int in_half     = m_parity ? 1 : 0;
        m_fifo_in_ptr         = active_tree_fifo(in_half);
        m_fifo_out_ptr        = active_tree_fifo(1 - in_half);
        m_level0_hist_in_ptr  = active_level0_hist(m_parity);
        m_level0_hist_out_ptr = active_level0_hist(!m_parity);
        m_parity              = !m_parity;
        auto* state           = reinterpret_cast<TInt*>(
            thrust::raw_pointer_cast(m_state_internal_d.data()));
        const auto level_ptr = [&](SizeType l) {
            return state + (l % 2) * m_exec_beams * m_half_elems;
        };
        const FDMTInputPacked input =
            chunk_at(m_active_beam, t0, m_active, stream);
        if (fused > 0) {
            if (m_use_box_smearing) {
                launch_fused_typed<FDMTMode::kValid, true, FDMTInputPacked,
                                   TInt>(input, level_ptr(fused), stream);
            } else {
                launch_fused_typed<FDMTMode::kValid, false, FDMTInputPacked,
                                   TInt>(input, level_ptr(fused), stream);
            }
            advance_level0_history(input, stream);
        } else {
            initialise_device<FDMTInputPacked, TInt>(input, level_ptr(0),
                                                     stream);
        }
        for (SizeType l = fused; l <= root; ++l) {
            const auto& shape = m_plan.get_container().state_shape[l];
            auto sums         = m_plan_d.coordinates_sum.get_raw_ptrs();
            auto copies       = m_plan_d.coordinates_copy.get_raw_ptrs();
            sums.update_offsets(m_coords_sum_offsets[l]);
            copies.update_offsets(m_coords_copy_offsets[l]);
            const auto h_base = static_cast<int64_t>(ring_base_for_level(l));
            int adv_begin     = 0;
            if (l > fused && l < root) {
                const auto reg_sum =
                    detail::fdmt_regular_sum_coords(m_plan.get_container(), l);
                const bool fuse_ring =
                    launch_execute_iter<FDMTMode::kValid, TInt, TInt, TInt>(
                        level_ptr(l - 1), level_ptr(l), sums, copies, ring,
                        static_cast<int>(m_active), static_cast<int>(reg_sum),
                        static_cast<int>(shape.ncoords_copy),
                        static_cast<int>(m_half_elems),
                        static_cast<int>(m_half_elems), h_stride, h_base,
                        m_chunk_pos, 1.0F, static_cast<int>(m_active),
                        m_exec_beams, true, 0, stream);
                if (fuse_ring) {
                    adv_begin = static_cast<int>(reg_sum);
                }
            }
            // A fused level's history is the FIFO the chunk's merges read.
            const bool fifo = l > 0 && l <= fused;
            const auto* history =
                fifo ? reinterpret_cast<const TInt*>(m_fifo_in_ptr) : ring;
            detail::FDMTSearchInput in{
                .row_stride     = m_chunk,
                .beam_stride    = 0,
                .history_stride = 0,
                .history_base   = fifo ? 0 : static_cast<SizeType>(h_base),
                .nsamps         = m_active,
                .sample_begin   = m_chunk_pos,
                .history_ring   = !fifo,
                .beam_begin     = m_active_beam,
                .beam_count     = m_exec_beams,
                .stream         = queue,
            };
            if constexpr (std::is_same_v<TInt, uint32_t>) {
                in.integer32_state      = level_ptr(l == root ? root - 1 : l);
                in.integer32_prev_state = l > 0 ? level_ptr(l - 1) : nullptr;
                in.integer32_history    = history;
            } else {
                in.integer_state      = level_ptr(l == root ? root - 1 : l);
                in.integer_prev_state = l > 0 ? level_ptr(l - 1) : nullptr;
                in.integer_history    = history;
            }
            sink.consume(l, in);
            const int adv_count =
                static_cast<int>(shape.ncoords_sum) - adv_begin;
            if (l > fused && adv_count > 0 && shape.dt_max > 0) {
                // Ring: only the chunk's newest min(delay, chunk) samples.
                const auto newest = static_cast<int>(
                    std::min<SizeType>(shape.dt_max, m_active));
                sums.update_offsets(adv_begin);
                launch_advance_tree_history(
                    level_ptr(l - 1), sums, ring, ring, adv_count, newest,
                    static_cast<int>(m_half_elems), h_stride, h_base,
                    m_chunk_pos, 1.0F, stream);
            }
            gpu_utils::check_last_gpu_error(
                "FDMT integer search launch failed");
        }
    }
}

template <typename TInt, typename Source>
void FDMTCudaEngine::execute_search_int_direct(const Source& chunk_at,
                                               TInt* ring,
                                               detail::FDMTSearchSink& sink,
                                               Stream queue,
                                               cudaStream_t stream) {
    const SizeType root  = m_plan.get_niters();
    const auto h_stride  = static_cast<int64_t>(m_ring_size);
    const auto level_ptr = [&](SizeType l) { return state_level_ptr<TInt>(l); };
    const auto beam_stride = static_cast<int64_t>(m_half_elems);
    const auto consume     = [&](SizeType l, const TInt* src, const TInt* prev,
                                 int64_t src_beam_stride, bool materialized) {
        const SizeType src_lvl = l == root ? root - 1 : l;
        (void)src_beam_stride;
        detail::FDMTSearchInput in{
            .row_stride        = m_chunk + (src_lvl < m_level_max_extra.size()
                                                ? m_level_max_extra[src_lvl]
                                                : 0),
            .beam_stride       = 0,
            .history_stride    = 0,
            .history_base      = ring_base_for_level(l),
            .nsamps            = m_active,
            .sample_begin      = m_chunk_pos,
            .materialized_root = materialized,
            .history_ring      = true,
            .beam_begin        = m_active_beam,
            .beam_count        = m_exec_beams,
            .stream            = queue,
        };
        if constexpr (std::is_same_v<TInt, uint32_t>) {
            in.integer32_state      = src;
            in.integer32_prev_state = prev;
            in.integer32_history    = ring;
        } else {
            in.integer_state      = src;
            in.integer_prev_state = prev;
            in.integer_history    = ring;
        }
        sink.consume(l, in);
    };
    const auto merge = [&](SizeType l) {
        const auto& shape = m_plan.get_container().state_shape[l];
        auto sums         = m_plan_d.coordinates_sum.get_raw_ptrs();
        auto copies       = m_plan_d.coordinates_copy.get_raw_ptrs();
        sums.update_offsets(m_coords_sum_offsets[l]);
        copies.update_offsets(m_coords_copy_offsets[l]);
        const auto reg_sum =
            detail::fdmt_regular_sum_coords(m_plan.get_container(), l);
        const int nsamps_l = static_cast<int>(
            m_active +
            (l < m_level_max_extra.size() ? m_level_max_extra[l] : 0));
        const bool skewed_mid = m_direct->skewed && m_top && l <= m_top->level;
        const auto h_base     = static_cast<int64_t>(ring_base_for_level(l));
        bool fuse_ring        = false;
        with_search_elem<TInt>(l - 1, [&](auto in_tag) {
            using TIn = decltype(in_tag);
            with_search_elem<TInt>(l, [&](auto out_tag) {
                using TOut = decltype(out_tag);
                if constexpr (sizeof(TIn) <= sizeof(TOut)) {
                    fuse_ring =
                        launch_execute_iter<FDMTMode::kValid, TIn, TOut, TInt>(
                            search_level_ptr<TIn, TInt>(l - 1),
                            search_level_ptr<TOut, TInt>(l), sums, copies,
                            skewed_mid ? nullptr : ring, nsamps_l,
                            static_cast<int>(reg_sum),
                            static_cast<int>(shape.ncoords_copy),
                            static_cast<int>(m_half_elems),
                            static_cast<int>(m_half_elems), h_stride, h_base,
                            m_chunk_pos, 1.0F, static_cast<int>(m_active),
                            m_exec_beams, !skewed_mid,
                            skewed_mid ? static_cast<int>(m_chunk) : 0, stream);
                }
            });
        });
        return (skewed_mid || fuse_ring) ? static_cast<int>(reg_sum) : 0;
    };
    const auto advance = [&](SizeType l, int adv_begin) {
        if (m_direct->skewed && m_top && l <= m_top->level) {
            return;
        }
        const auto& shape   = m_plan.get_container().state_shape[l];
        const int adv_count = static_cast<int>(shape.ncoords_sum) - adv_begin;
        if (adv_count > 0 && shape.dt_max > 0 && ring != nullptr) {
            auto sums = m_plan_d.coordinates_sum.get_raw_ptrs();
            sums.update_offsets(m_coords_sum_offsets[l] + adv_begin);
            const auto newest =
                static_cast<int>(std::min<SizeType>(shape.dt_max, m_active));
            const auto h_base = static_cast<int64_t>(ring_base_for_level(l));
            with_search_elem<TInt>(l - 1, [&](auto in_tag) {
                using TIn = decltype(in_tag);
                launch_advance_tree_history(
                    search_level_ptr<TIn, TInt>(l - 1), sums, ring, ring,
                    adv_count, newest, static_cast<int>(m_half_elems), h_stride,
                    h_base, m_chunk_pos, 1.0F, stream);
            });
        }
    };
    const SizeType levels = m_direct->levels;
    for (SizeType t0 = 0; t0 < m_plan.get_nsamps(); t0 += m_chunk) {
        m_active = std::min(m_chunk, m_plan.get_nsamps() - t0);
        m_active_valid =
            t0 < m_valid_nsamps ? std::min(m_active, m_valid_nsamps - t0) : 0;
        m_chunk_pos = m_next_pos;
        m_next_pos += m_active;
        const int in = m_parity ? 1 : 0;
        if (!m_direct->skewed) {
            m_direct_win_in  = active_direct_win(in);
            m_direct_win_out = active_direct_win(1 - in);
        }
        m_parity = !m_parity;
        const FDMTInputPacked input =
            chunk_at(m_active_beam, t0, m_active, stream);
        with_search_elem<TInt>(levels, [&](auto store_tag) {
            using TStore = decltype(store_tag);
            launch_direct_int<TInt, TStore>(
                input, search_level_ptr<TStore, TInt>(levels), stream);
        });
        advance_direct_window(input, stream);
        SizeType level = (m_skew_nbatches > 1 && m_top) ? m_top->level : levels;
        consume(level, level_ptr(level), nullptr, beam_stride, false);
        const SizeType last = m_top ? m_top->level : root - 1;
        while (level < last) {
            ++level;
            const int adv_begin = merge(level);
            consume(level, level_ptr(level), level_ptr(level - 1), beam_stride,
                    false);
            advance(level, adv_begin);
        }
        if (m_top && m_top->windowed) {
            run_windowed_top<TInt>(stream, [&](SizeType l, const TInt* st) {
                sink.consume(l, windowed_input<TInt>(l, st, queue));
            });
            continue;
        }
        if (m_top) {
            if (m_top->target == root) {
                // The trials, materialised: the sink's root.
                auto* trials = reinterpret_cast<TInt*>(
                    thrust::raw_pointer_cast(m_top->trials.data()));
                const auto trial_stride = static_cast<int64_t>(
                    m_plan.get_container().coordinates[root].size() * m_chunk);
                run_top_int<TInt>(level_ptr(m_top->level), trials, trial_stride,
                                  stream);
                consume(root, trials, nullptr, trial_stride, true);
                gpu_utils::check_last_gpu_error(
                    "FDMT integer search (direct) launch failed");
                continue;
            }
            run_top_int<TInt>(level_ptr(m_top->level), level_ptr(m_top->target),
                              beam_stride, stream);
            level = m_top->target;
            consume(level, level_ptr(level), nullptr, beam_stride, false);
        }
        while (level + 1 < root) {
            ++level;
            const int adv_begin = merge(level);
            consume(level, level_ptr(level), level_ptr(level - 1), beam_stride,
                    false);
            advance(level, adv_begin);
        }
        // The root: merged on the fly by the sink from level root - 1.
        consume(root, level_ptr(root - 1), level_ptr(root - 1), beam_stride,
                false);
        advance(root, 0);
        gpu_utils::check_last_gpu_error(
            "FDMT integer search (direct) launch failed");
    }
}

void FDMTCudaEngine::ensure_host_staging(SizeType wf_bytes,
                                         SizeType dmt_elems,
                                         bool packed) {
    const SizeType cur_wf_bytes =
        packed ? m_stage_wf_packed_d.size()
               : (m_stage_wf_f32_d.size() * sizeof(float));
    const SizeType dmt_bytes     = dmt_elems * sizeof(float);
    const SizeType cur_dmt_bytes = m_stage_dmt_d.size() * sizeof(float);
    const SizeType add_wf =
        wf_bytes > cur_wf_bytes ? wf_bytes - cur_wf_bytes : SizeType{0};
    const SizeType add_dmt =
        dmt_bytes > cur_dmt_bytes ? dmt_bytes - cur_dmt_bytes : SizeType{0};
    const SizeType add_total = add_wf + add_dmt;
    if (add_total == 0) {
        return;
    }
    const auto before = gpu_utils::device_memory_info();
    gpu_utils::check_free_memory("FDMT (" DMT_GPU_NAME ")", add_total, before,
                                 gpu_utils::kAdviceBudget);
    const SizeType old_wf_elems =
        packed ? m_stage_wf_packed_d.size() : m_stage_wf_f32_d.size();
    try {
        if (packed) {
            if (m_stage_wf_packed_d.size() < wf_bytes) {
                m_stage_wf_packed_d.resize(wf_bytes);
            }
        } else {
            const SizeType wf_elems = wf_bytes / sizeof(float);
            if (m_stage_wf_f32_d.size() < wf_elems) {
                m_stage_wf_f32_d.resize(wf_elems);
            }
        }
        if (m_stage_dmt_d.size() < dmt_elems) {
            m_stage_dmt_d.resize(dmt_elems);
        }
    } catch (const std::exception& e) {
        if (packed) {
            m_stage_wf_packed_d.resize(old_wf_elems);
            m_stage_wf_packed_d.shrink_to_fit();
        } else {
            m_stage_wf_f32_d.resize(old_wf_elems);
            m_stage_wf_f32_d.shrink_to_fit();
        }
        throw gpu_utils::allocation_failure("FDMT (" DMT_GPU_NAME ")",
                                            add_total, before, e,
                                            gpu_utils::kAdviceBudget);
    }
}

void FDMTCudaEngine::execute(std::span<const float> waterfall_h,
                             std::span<float> dmt_h) {
    check_inputs(waterfall_h.size(), dmt_h.size());
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_device_work.wait();
    const SizeType wf_beam  = m_plan.get_nchans() * m_plan.get_nsamps();
    const SizeType dmt_beam = m_plan.get_dmt_size();
    ensure_host_staging(wf_beam * sizeof(float), dmt_beam, /*packed=*/false);
    const detail::FDMTInputF32 probe{};
    if (!use_direct(probe, m_float_levels)) {
        rebuild_direct_history(m_host.stream());
    }
    if (!use_top(m_float_levels)) {
        rebuild_top_history(m_host.stream());
    }
    const StreamCursors saved   = save_cursors();
    StreamCursors final_cursors = saved;
    for (SizeType beam = 0; beam < m_nbeams; ++beam) {
        restore_cursors(saved);
        m_active_beam = beam;
        m_exec_beams  = 1;
        stage_to_device(m_stage_wf_f32_d,
                        waterfall_h.subspan(beam * wf_beam, wf_beam));
        const FDMTInputF32 input{
            .data   = thrust::raw_pointer_cast(m_stage_wf_f32_d.data()),
            .nsamps = static_cast<int>(m_plan.get_nsamps()),
        };
        run_block(input, m_float_levels,
                  cuda::std::span<float>(
                      thrust::raw_pointer_cast(m_stage_dmt_d.data()), dmt_beam),
                  m_host.stream());
        copy_result_to_host(dmt_h.subspan(beam * dmt_beam, dmt_beam));
        if (beam == 0) {
            final_cursors = save_cursors();
        }
    }
    m_active_beam = 0;
    restore_cursors(final_cursors);
}

void FDMTCudaEngine::execute_d(cuda::std::span<const float> waterfall_d,
                               cuda::std::span<float> dmt_d,
                               cudaStream_t stream) {
    check_root_output();
    check_inputs(waterfall_d.size(), dmt_d.size());
    const SizeType wf_beam  = m_plan.get_nchans() * m_plan.get_nsamps();
    const SizeType dmt_beam = m_plan.get_dmt_size();
    const detail::FDMTInputF32 probe{};
    if (!use_direct(probe, m_float_levels)) {
        rebuild_direct_history(stream);
    }
    if (!use_top(m_float_levels)) {
        rebuild_top_history(stream);
    }
    const StreamCursors saved   = save_cursors();
    StreamCursors final_cursors = saved;
    for (SizeType beam = 0; beam < m_nbeams; ++beam) {
        restore_cursors(saved);
        m_active_beam = beam;
        m_exec_beams  = 1;
        const FDMTInputF32 input{
            .data   = waterfall_d.data() + (beam * wf_beam),
            .nsamps = static_cast<int>(m_plan.get_nsamps()),
        };
        run_block(input, m_float_levels,
                  dmt_d.subspan(beam * dmt_beam, dmt_beam), stream);
        if (beam == 0) {
            final_cursors = save_cursors();
        }
    }
    m_active_beam = 0;
    restore_cursors(final_cursors);
}

template <typename Input>
void FDMTCudaEngine::run_block(const Input& input,
                               const std::vector<detail::FDMTLevelType>& types,
                               cuda::std::span<float> dmt_d,
                               cudaStream_t stream) {
    const SizeType nsamps = m_plan.get_nsamps();
    for (SizeType t0 = 0; t0 < nsamps; t0 += m_chunk) {
        const SizeType active = std::min(m_chunk, nsamps - t0);
        m_active_valid =
            t0 < m_valid_nsamps ? std::min(active, m_valid_nsamps - t0) : 0;
        start(chunk_input(input, t0), types, dmt_d.data() + t0, active, stream,
              /*fuse=*/true);
        if (m_top_chunk) {
            advance(m_top->level - m_current_level, Stream{stream});
            run_top(dmt_d.data() + t0, level_beam_stride(m_plan.get_niters()),
                    static_cast<int>(nsamps), stream);
        } else {
            advance_until_remaining(0, Stream{stream});
        }
    }
    finalize(Stream{stream});
}

void FDMTCudaEngine::execute(std::span<const uint8_t> waterfall_h,
                             SizeType nbits,
                             std::span<float> dmt_h) {
    check_packed_inputs(waterfall_h.size(), nbits, dmt_h.size());
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_device_work.wait();
    const auto row_bytes =
        bit_pack_utils::packed_row_bytes(m_plan.get_nsamps(), nbits);
    const SizeType wf_beam  = m_plan.get_nchans() * row_bytes;
    const SizeType dmt_beam = m_plan.get_dmt_size();
    // Only the packed bytes of one beam cross PCIe at a time.
    ensure_host_staging(wf_beam, dmt_beam, /*packed=*/true);
    const bool float_hist_in_reach =
        resolve_direct_nonpacked_f32(m_host.stream());
    const SizeType eff_nbits = effective_nbits_at(m_next_pos, nbits);
    const auto& types        = (m_int_tree && !(m_direct && m_direct->skewed) &&
                                !float_hist_in_reach && eff_nbits < 32)
                                   ? m_int_levels[eff_nbits]
                                   : m_float_levels;
    const FDMTInputPacked probe{
        .data = nullptr, .row_bytes = 0, .nbits = static_cast<int>(nbits)};
    if (!use_direct(probe, types)) {
        rebuild_direct_history(m_host.stream());
    }
    if (!use_top(types)) {
        rebuild_top_history(m_host.stream());
    }
    const StreamCursors saved   = save_cursors();
    StreamCursors final_cursors = saved;
    for (SizeType beam = 0; beam < m_nbeams; ++beam) {
        restore_cursors(saved);
        m_active_beam = beam;
        m_exec_beams  = 1;
        stage_to_device(m_stage_wf_packed_d,
                        waterfall_h.subspan(beam * wf_beam, wf_beam));
        const FDMTInputPacked input{
            .data      = thrust::raw_pointer_cast(m_stage_wf_packed_d.data()),
            .row_bytes = static_cast<int>(row_bytes),
            .nbits     = static_cast<int>(nbits)};
        run_block(input, types,
                  cuda::std::span<float>(
                      thrust::raw_pointer_cast(m_stage_dmt_d.data()), dmt_beam),
                  m_host.stream());
        copy_result_to_host(dmt_h.subspan(beam * dmt_beam, dmt_beam));
        if (beam == 0) {
            final_cursors = save_cursors();
        }
    }
    m_active_beam = 0;
    restore_cursors(final_cursors);
}

template <typename T>
void FDMTCudaEngine::stage_to_device(thrust::device_vector<T>& dst,
                                     std::span<const T> src) {
    if (dst.size() < src.size()) {
        dst.resize(src.size());
    }
    m_host.to_device(thrust::raw_pointer_cast(dst.data()), src.data(),
                     src.size_bytes());
}

void FDMTCudaEngine::copy_result_to_host(std::span<float> dmt_h) {
    std::vector<gpu_host::ChunkedStager::Segment> segs;
    segs.push_back({dmt_h.data(),
                    thrust::raw_pointer_cast(m_stage_dmt_d.data()),
                    dmt_h.size_bytes()});
    m_host.to_host(segs);
}

void FDMTCudaEngine::execute_d(cuda::std::span<const uint8_t> waterfall_d,
                               SizeType nbits,
                               cuda::std::span<float> dmt_d,
                               cudaStream_t stream) {
    check_root_output();
    check_packed_inputs(waterfall_d.size(), nbits, dmt_d.size());
    const auto row_bytes =
        bit_pack_utils::packed_row_bytes(m_plan.get_nsamps(), nbits);
    const SizeType wf_beam         = m_plan.get_nchans() * row_bytes;
    const SizeType dmt_beam        = m_plan.get_dmt_size();
    const bool float_hist_in_reach = resolve_direct_nonpacked_f32(stream);
    const SizeType eff_nbits       = effective_nbits_at(m_next_pos, nbits);
    const auto& types = (m_int_tree && !(m_direct && m_direct->skewed) &&
                         !float_hist_in_reach && eff_nbits < 32)
                            ? m_int_levels[eff_nbits]
                            : m_float_levels;
    const FDMTInputPacked probe{
        .data = nullptr, .row_bytes = 0, .nbits = static_cast<int>(nbits)};
    if (!use_direct(probe, types)) {
        rebuild_direct_history(stream);
    }
    if (!use_top(types)) {
        rebuild_top_history(stream);
    }
    const StreamCursors saved   = save_cursors();
    StreamCursors final_cursors = saved;
    for (SizeType beam = 0; beam < m_nbeams; ++beam) {
        restore_cursors(saved);
        m_active_beam = beam;
        m_exec_beams  = 1;
        const FDMTInputPacked input{.data =
                                        waterfall_d.data() + (beam * wf_beam),
                                    .row_bytes = static_cast<int>(row_bytes),
                                    .nbits     = static_cast<int>(nbits)};
        run_block(input, types, dmt_d.subspan(beam * dmt_beam, dmt_beam),
                  stream);
        if (beam == 0) {
            final_cursors = save_cursors();
        }
    }
    m_active_beam = 0;
    restore_cursors(final_cursors);
}

void FDMTCudaEngine::execute(DeviceSpan<const float> d_waterfall,
                             DeviceSpan<float> d_dmt,
                             Stream stream) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto s = to_cuda(stream);
    gpu_utils::ScopedDeviceWork work(m_device_work, s);
    execute_d(to_cuda(d_waterfall), to_cuda(d_dmt), s);
    work.mark();
}

void FDMTCudaEngine::execute(DeviceSpan<const uint8_t> d_waterfall,
                             SizeType nbits,
                             DeviceSpan<float> d_dmt,
                             Stream stream) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto s = to_cuda(stream);
    gpu_utils::ScopedDeviceWork work(m_device_work, s);
    execute_d(to_cuda(d_waterfall), nbits, to_cuda(d_dmt), s);
    work.mark();
}

void FDMTCudaEngine::reset(DeviceSpan<const uint8_t> d_waterfall,
                           SizeType nbits,
                           DeviceSpan<float> d_dmt,
                           Stream stream) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto s = to_cuda(stream);
    gpu_utils::ScopedDeviceWork work(m_device_work, s);
    reset_impl(to_cuda(d_waterfall), nbits, to_cuda(d_dmt), s);
    work.mark();
}

void FDMTCudaEngine::reset(DeviceSpan<const float> d_waterfall,
                           DeviceSpan<float> d_dmt,
                           Stream stream) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto s = to_cuda(stream);
    gpu_utils::ScopedDeviceWork work(m_device_work, s);
    reset_impl(to_cuda(d_waterfall), to_cuda(d_dmt), s);
    work.mark();
}

void FDMTCudaEngine::reset(std::span<const float> waterfall_h,
                           std::span<float> dmt_h) {
    check_root_output();
    check_stepper_block();
    check_inputs(waterfall_h.size(), dmt_h.size());
    const auto out_h = dmt_h.first(m_nbeams * m_plan.get_dmt_size());
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_device_work.wait();
    ensure_host_staging(waterfall_h.size_bytes(), out_h.size(),
                        /*packed=*/false);
    stage_to_device(m_stage_wf_f32_d, waterfall_h);
    reset_impl(cuda::std::span<const float>(
                   thrust::raw_pointer_cast(m_stage_wf_f32_d.data()),
                   waterfall_h.size()),
               stage_dmt_span(), m_host.stream());
    gpu_utils::check_gpu_call(cudaStreamSynchronize(m_host.stream()),
                              "FDMT (" DMT_GPU_NAME "): reset");
    m_host_dmt = out_h;
}

void FDMTCudaEngine::reset(std::span<const uint8_t> waterfall_h,
                           SizeType nbits,
                           std::span<float> dmt_h) {
    check_root_output();
    check_stepper_block();
    check_packed_inputs(waterfall_h.size(), nbits, dmt_h.size());
    const auto out_h = dmt_h.first(m_nbeams * m_plan.get_dmt_size());
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_device_work.wait();
    ensure_host_staging(waterfall_h.size_bytes(), out_h.size(),
                        /*packed=*/true);
    stage_to_device(m_stage_wf_packed_d, waterfall_h);
    reset_impl(cuda::std::span<const uint8_t>(
                   thrust::raw_pointer_cast(m_stage_wf_packed_d.data()),
                   waterfall_h.size()),
               nbits, stage_dmt_span(), m_host.stream());
    gpu_utils::check_gpu_call(cudaStreamSynchronize(m_host.stream()),
                              "FDMT (" DMT_GPU_NAME "): reset");
    m_host_dmt = out_h;
}

void FDMTCudaEngine::check_stepper_block() const {
    if (m_direct && m_direct->skewed) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): the stepper is not supported on the skewed-window "
            "path; raise max_memory_bytes or use execute()");
    }
    if (m_chunk < m_plan.get_nsamps()) {
        throw std::logic_error(fmt::format(
            "FDMT (" DMT_GPU_NAME
            "): the stepper runs whole blocks, but this engine "
            "executes blocks of {} samples in chunks of {} "
            "(chunk_nsamps); construct with chunk_nsamps >= nsamps to "
            "step through levels.",
            m_plan.get_nsamps(), m_chunk));
    }
}

void FDMTCudaEngine::reset_impl(cuda::std::span<const uint8_t> d_waterfall,
                                SizeType nbits,
                                cuda::std::span<float> d_dmt,
                                cudaStream_t stream) {
    check_root_output();
    check_stepper_block();
    check_packed_inputs(d_waterfall.size(), nbits, d_dmt.size());
    ensure_stepper_state();
    m_active_beam = 0;
    m_exec_beams  = m_nbeams;
    const auto row_bytes =
        bit_pack_utils::packed_row_bytes(m_plan.get_nsamps(), nbits);
    const FDMTInputPacked input{.data      = d_waterfall.data(),
                                .row_bytes = static_cast<int>(row_bytes),
                                .nbits     = static_cast<int>(nbits)};
    const SizeType eff_nbits = effective_nbits_at(m_next_pos, nbits);
    const auto& types = (m_int_tree && eff_nbits < 32) ? m_int_levels[eff_nbits]
                                                       : m_float_levels;
    start(input, types, d_dmt.data(), m_plan.get_nsamps(), stream,
          /*fuse=*/false);
}

void FDMTCudaEngine::reset_impl(cuda::std::span<const float> d_waterfall,
                                cuda::std::span<float> d_dmt,
                                cudaStream_t stream) {
    check_root_output();
    check_stepper_block();
    check_inputs(d_waterfall.size(), d_dmt.size());
    ensure_stepper_state();
    m_active_beam = 0;
    m_exec_beams  = m_nbeams;
    const FDMTInputF32 input{
        .data   = d_waterfall.data(),
        .nsamps = static_cast<int>(m_plan.get_nsamps()),
    };
    start(input, m_float_levels, d_dmt.data(), m_plan.get_nsamps(), stream,
          /*fuse=*/false);
}

void FDMTCudaEngine::check_inputs(SizeType waterfall_size,
                                  SizeType dmt_size) const {
    const auto nchans = m_plan.get_nchans();
    const auto nsamps = m_plan.get_nsamps();
    if (waterfall_size != m_nbeams * nchans * nsamps) {
        throw std::invalid_argument(
            fmt::format("FDMT (" DMT_GPU_NAME "): Invalid size of waterfall. "
                        "Expected {}, got {}",
                        m_nbeams * nchans * nsamps, waterfall_size));
    }
    if (dmt_size < m_nbeams * m_plan.get_dmt_size()) {
        throw std::invalid_argument(fmt::format(
            "FDMT (" DMT_GPU_NAME "): Invalid size of dmt. Expected at "
            "least {}, got {}",
            m_nbeams * m_plan.get_dmt_size(), dmt_size));
    }
}

void FDMTCudaEngine::check_packed_inputs(SizeType waterfall_bytes,
                                         SizeType nbits,
                                         SizeType dmt_size) const {
    if (nbits != 1 && nbits != 2 && nbits != 4 && nbits != 8 && nbits != 16) {
        throw std::invalid_argument(fmt::format(
            "FDMT (" DMT_GPU_NAME "): nbits={} must be one of 1, 2, 4, 8, 16",
            nbits));
    }
    const auto row_bytes =
        bit_pack_utils::packed_row_bytes(m_plan.get_nsamps(), nbits);
    const auto expected = m_nbeams * m_plan.get_nchans() * row_bytes;
    if (waterfall_bytes != expected) {
        throw std::invalid_argument(
            fmt::format("FDMT (" DMT_GPU_NAME
                        "): Invalid size of packed waterfall (nbits={}). "
                        "Expected {} bytes, got {}",
                        nbits, expected, waterfall_bytes));
    }
    if (dmt_size < m_nbeams * m_plan.get_dmt_size()) {
        throw std::invalid_argument(fmt::format(
            "FDMT (" DMT_GPU_NAME "): Invalid size of dmt. Expected at "
            "least {}, got {}",
            m_nbeams * m_plan.get_dmt_size(), dmt_size));
    }
}

template <typename TIn, typename THist>
void FDMTCudaEngine::launch_advance_tree_history(
    const TIn* in_ptr,
    const plans::FDMTCoordDPtrs& coords,
    const THist* hist_in,
    THist* hist_out,
    int count,
    int max_offset,
    int in_state_nelements,
    int64_t hist_stride,
    int64_t hist_base,
    uint64_t ring_pos,
    float int_unit,
    cudaStream_t stream) const {
    const dim3 block(kAdvanceWarps * 32);
    const dim3 grid((count + kAdvanceWarps - 1) / kAdvanceWarps,
                    (max_offset + kAdvanceSegment - 1) / kAdvanceSegment,
                    m_exec_beams);
    gpu_utils::check_kernel_launch_params(grid, block);
    kernel_advance_tree_history<TIn, THist><<<grid, block, 0, stream>>>(
        in_ptr, coords, hist_in, hist_out, count, in_state_nelements,
        hist_stride, hist_base, ring_pos, int_unit, static_cast<int>(m_active));
}

template <FDMTMode Mode, bool Smear, typename Input, typename TOut>
void FDMTCudaEngine::launch_fused_typed(const Input& input,
                                        TOut* out,
                                        cudaStream_t stream) {
    if constexpr (Mode == FDMTMode::kValid) {
        if (m_chan_dm) {
            launch_fused_kernel<Mode, Smear, Input, TOut, true>(input, out,
                                                                stream);
            return;
        }
    }
    launch_fused_kernel<Mode, Smear, Input, TOut, false>(input, out, stream);
}

SizeType FDMTCudaEngine::fused_smem_limit() const {
    constexpr std::string_view kMsg =
        "FDMT (" DMT_GPU_NAME "): fused shared memory limit";
    const auto lim_smear = [&](auto mode_tag, auto chandm_tag, auto smear_tag) {
        constexpr FDMTMode Mode  = decltype(mode_tag)::value;
        constexpr bool HasChanDM = decltype(chandm_tag)::value;
        constexpr bool Smear     = decltype(smear_tag)::value;
        SizeType lim             = std::min(
            gpu_utils::dynamic_smem_limit(
                kernel_fused_levels<Mode, Smear, detail::FDMTInputF32, float,
                                    HasChanDM>,
                m_device_id, kMsg),
            gpu_utils::dynamic_smem_limit(
                kernel_fused_levels<Mode, Smear, detail::FDMTInputPacked, float,
                                    HasChanDM>,
                m_device_id, kMsg));
        if (m_int_tree) {
            lim = std::min({
                lim,
                gpu_utils::dynamic_smem_limit(
                    kernel_fused_levels<Mode, Smear, detail::FDMTInputPacked,
                                        uint8_t, HasChanDM>,
                    m_device_id, kMsg),
                gpu_utils::dynamic_smem_limit(
                    kernel_fused_levels<Mode, Smear, detail::FDMTInputPacked,
                                        uint16_t, HasChanDM>,
                    m_device_id, kMsg),
            });
        }
        if constexpr (Mode == FDMTMode::kValid) {
            // The integer search (valid mode only).
            if (m_search_nbits != 32) {
                lim = std::min(
                    lim, m_search_u32
                             ? gpu_utils::dynamic_smem_limit(
                                   kernel_fused_levels<Mode, Smear,
                                                       detail::FDMTInputPacked,
                                                       uint32_t, HasChanDM>,
                                   m_device_id, kMsg)
                             : gpu_utils::dynamic_smem_limit(
                                   kernel_fused_levels<Mode, Smear,
                                                       detail::FDMTInputPacked,
                                                       uint64_t, HasChanDM>,
                                   m_device_id, kMsg));
            }
        }
        return lim;
    };
    const auto lim_mode = [&](auto mode_tag, auto chandm_tag) {
        return m_use_box_smearing
                   ? lim_smear(mode_tag, chandm_tag, std::true_type{})
                   : lim_smear(mode_tag, chandm_tag, std::false_type{});
    };
    using Full  = std::integral_constant<FDMTMode, FDMTMode::kFull>;
    using Roll  = std::integral_constant<FDMTMode, FDMTMode::kRoll>;
    using Valid = std::integral_constant<FDMTMode, FDMTMode::kValid>;
    if (m_mode == FDMTMode::kFull) {
        return lim_mode(Full{}, std::false_type{});
    }
    if (m_mode == FDMTMode::kRoll) {
        return lim_mode(Roll{}, std::false_type{});
    }
    return m_chan_dm ? lim_mode(Valid{}, std::true_type{})
                     : lim_mode(Valid{}, std::false_type{});
}

void FDMTCudaEngine::setup_fused_smem(SizeType smem_bytes) const {
    constexpr std::string_view kMsg =
        "FDMT (" DMT_GPU_NAME "): fused levels shared-memory opt-in";
    const auto opt_smear = [&](auto mode_tag, auto chandm_tag, auto smear_tag) {
        constexpr FDMTMode Mode  = decltype(mode_tag)::value;
        constexpr bool HasChanDM = decltype(chandm_tag)::value;
        constexpr bool Smear     = decltype(smear_tag)::value;
        gpu_utils::raise_dynamic_smem(
            kernel_fused_levels<Mode, Smear, detail::FDMTInputF32, float,
                                HasChanDM>,
            smem_bytes, kMsg);
        gpu_utils::raise_dynamic_smem(
            kernel_fused_levels<Mode, Smear, detail::FDMTInputPacked, float,
                                HasChanDM>,
            smem_bytes, kMsg);
        if (m_int_tree) {
            gpu_utils::raise_dynamic_smem(
                kernel_fused_levels<Mode, Smear, detail::FDMTInputPacked,
                                    uint8_t, HasChanDM>,
                smem_bytes, kMsg);
            gpu_utils::raise_dynamic_smem(
                kernel_fused_levels<Mode, Smear, detail::FDMTInputPacked,
                                    uint16_t, HasChanDM>,
                smem_bytes, kMsg);
        }
        if constexpr (Mode == FDMTMode::kValid) {
            if (m_search_nbits != 32) {
                if (m_search_u32) {
                    gpu_utils::raise_dynamic_smem(
                        kernel_fused_levels<Mode, Smear,
                                            detail::FDMTInputPacked, uint32_t,
                                            HasChanDM>,
                        smem_bytes, kMsg);
                } else {
                    gpu_utils::raise_dynamic_smem(
                        kernel_fused_levels<Mode, Smear,
                                            detail::FDMTInputPacked, uint64_t,
                                            HasChanDM>,
                        smem_bytes, kMsg);
                }
            }
        }
    };
    const auto opt_mode = [&](auto mode_tag, auto chandm_tag) {
        if (m_use_box_smearing) {
            opt_smear(mode_tag, chandm_tag, std::true_type{});
        } else {
            opt_smear(mode_tag, chandm_tag, std::false_type{});
        }
    };
    using Full  = std::integral_constant<FDMTMode, FDMTMode::kFull>;
    using Roll  = std::integral_constant<FDMTMode, FDMTMode::kRoll>;
    using Valid = std::integral_constant<FDMTMode, FDMTMode::kValid>;
    if (m_mode == FDMTMode::kFull) {
        opt_mode(Full{}, std::false_type{});
    } else if (m_mode == FDMTMode::kRoll) {
        opt_mode(Roll{}, std::false_type{});
    } else if (m_chan_dm) {
        opt_mode(Valid{}, std::true_type{});
    } else {
        opt_mode(Valid{}, std::false_type{});
    }
}

template <FDMTMode Mode,
          bool Smear,
          typename Input,
          typename TOut,
          bool HasChanDM>
void FDMTCudaEngine::launch_fused_kernel(const Input& input,
                                         TOut* out,
                                         cudaStream_t stream) {
    const auto& f    = *m_fused;
    const bool valid = Mode == FDMTMode::kValid;
    // Valid mode: this chunk's samples only.
    const int ntiles =
        valid ? static_cast<int>((m_active + f.tile - 1) / f.tile) : f.ntiles;
    const dim3 grid_size(static_cast<unsigned>(ntiles),
                         static_cast<unsigned>(f.ngroups),
                         static_cast<unsigned>(m_exec_beams));
    const dim3 block_size(kFusedThreads);
    gpu_utils::check_kernel_launch_params(grid_size, block_size);
    auto args   = f.args;
    args.box    = box_means_for(input);
    args.active = valid ? static_cast<int>(m_active) : 0;
    // The FIFO buffers hold the tile's element (integers for the integer
    // search; see init_device_structures()).
    using TTile = detail::FDMTFusedTileElem<TOut>;
    kernel_fused_levels<Mode, Smear, Input, TOut, HasChanDM>
        <<<grid_size, block_size, f.smem_bytes, stream>>>(
            input, out, args,
            static_cast<int64_t>(level_beam_stride(f.args.fuse)),
            valid ? m_level0_hist_in_ptr : nullptr,
            valid ? reinterpret_cast<const TTile*>(m_fifo_in_ptr) : nullptr,
            valid ? reinterpret_cast<TTile*>(m_fifo_out_ptr) : nullptr,
            static_cast<int64_t>(m_fifo_size));
    gpu_utils::check_last_gpu_error("kernel_fused_levels launch failed");
}

template <typename Input>
void FDMTCudaEngine::launch_fused(const Input& input, cudaStream_t stream) {
    const SizeType fuse = get_fuse_levels();
    with_elem(m_levels_d[fuse].type, [&](auto tag) {
        using TOut        = decltype(tag);
        auto* out         = reinterpret_cast<TOut*>(m_levels_d[fuse].base);
        const auto launch = [&](auto mode_tag, auto smear_tag) {
            launch_fused_typed<decltype(mode_tag)::value,
                               decltype(smear_tag)::value, Input, TOut>(
                input, out, stream);
        };
        using Full  = std::integral_constant<FDMTMode, FDMTMode::kFull>;
        using Roll  = std::integral_constant<FDMTMode, FDMTMode::kRoll>;
        using Valid = std::integral_constant<FDMTMode, FDMTMode::kValid>;
        if (m_mode == FDMTMode::kFull) {
            m_use_box_smearing ? launch(Full{}, std::true_type{})
                               : launch(Full{}, std::false_type{});
        } else if (m_mode == FDMTMode::kRoll) {
            m_use_box_smearing ? launch(Roll{}, std::true_type{})
                               : launch(Roll{}, std::false_type{});
        } else {
            m_use_box_smearing ? launch(Valid{}, std::true_type{})
                               : launch(Valid{}, std::false_type{});
        }
    });
    advance_level0_history(input, stream);
}

void FDMTCudaEngine::layout_levels(const std::vector<Elem>& types, float* dmt) {
    const SizeType niters = m_plan.get_niters();
    auto* internal        = reinterpret_cast<std::byte*>(
        thrust::raw_pointer_cast(m_state_internal_d.data()));
    const SizeType half = m_exec_beams * m_half_elems * sizeof(float);
    for (SizeType l = 0; l < niters; ++l) {
        m_levels_d[l] = {.base = internal + ((l % 2) * half), .type = types[l]};
    }
    if (m_top && m_top->windowed) {
        m_levels_d[m_top->level].base = reinterpret_cast<std::byte*>(
            thrust::raw_pointer_cast(m_top->win_top.data()) +
            (m_active_beam * m_top->win_top_elems * top_words()));
    }
    m_levels_d[niters] = {.base = reinterpret_cast<std::byte*>(dmt),
                          .type = Elem::kF32};
}

void FDMTCudaEngine::check_previous_block_finished() const {
    // In "valid" mode every block must reach the root before the next
    // one starts or history is saved: levels a stepper run never executed
    // would skip this block's history update, leaving torn cross-block state.
    if (m_mode == FDMTMode::kValid && m_is_initialized && !is_finished()) {
        throw std::logic_error(fmt::format(
            "FDMT (" DMT_GPU_NAME
            "): the previous block's stepper run stopped at "
            "level {} of {}. In mode='valid' every block must be finalized "
            "before the next reset()/execute()/save_history(), or its "
            "cross-block history is lost. Call finalize(), or reset_history() "
            "to abandon the stream.",
            m_current_level, total_levels() - 1));
    }
}

template <typename Input>
void FDMTCudaEngine::start(const Input& input,
                           const std::vector<Elem>& types,
                           float* dmt,
                           SizeType active,
                           cudaStream_t stream,
                           bool fuse) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    check_previous_block_finished();
    m_stream = stream;
    m_active = active;
    if (m_valid_nsamps == std::numeric_limits<SizeType>::max()) {
        m_active_valid = active;
    }
    m_current_level    = 0;
    m_host_dmt         = {};
    m_host_level_valid = false;

    const bool direct = fuse && use_direct(input, types);
    m_top_chunk       = fuse && use_top(types);
    if (m_mode == FDMTMode::kValid) {
        // Tree levels after direct chunks lag behind: rebuild their
        // histories (at the current position) before the tree runs.
        if (!direct) {
            rebuild_direct_history(stream);
        }
        if (!m_top_chunk) {
            rebuild_top_history(stream);
        }
        // Ping-pong the level-0 history and the fused levels' FIFOs once
        // per chunk (not per level): all levels of one chunk must agree
        // on which buffer is "previous" vs "this". The ring stays put;
        // its slots follow the stream position.
        const int in = m_parity ? 1 : 0;
        if (m_direct && !m_direct->skewed) {
            m_direct_win_in  = active_direct_win(in);
            m_direct_win_out = active_direct_win(1 - in);
        }
        m_fifo_in_ptr         = active_tree_fifo(in);
        m_fifo_out_ptr        = active_tree_fifo(1 - in);
        m_level0_hist_in_ptr  = active_level0_hist(m_parity);
        m_level0_hist_out_ptr = active_level0_hist(!m_parity);
        m_parity              = !m_parity;
        m_chunk_pos           = m_next_pos;
        m_next_pos += active;
    }

    layout_levels(types, dmt);
    if (direct) {
        launch_direct(input, stream);
        if (!m_direct->skewed) {
            advance_level0_history(input, stream);
        }
        if constexpr (detail::kFDMTPackedInput<Input>) {
            m_direct_nbits =
                (m_direct_f32_has_nonpacked && m_chunk_pos < m_direct_f32_until)
                    ? 0
                    : static_cast<SizeType>(input.nbits);
        } else {
            m_direct_nbits = 0;
        }
        m_current_level =
            (m_skew_nbatches > 1 && m_top) ? m_top->level : m_direct->levels;
        m_direct_stale = !m_direct->skewed;
    } else if (fuse && m_fused) {
        launch_fused(input, stream);
        m_current_level = get_fuse_levels();
    } else {
        with_elem(m_levels_d[0].type, [&](auto tag0) {
            using T0 = decltype(tag0);
            initialise_device<Input, T0>(
                input, reinterpret_cast<T0*>(m_levels_d[0].base), stream);
        });
    }
    if (m_mode == FDMTMode::kValid) {
        if constexpr (detail::kFDMTPackedInput<Input>) {
            note_input_width(static_cast<SizeType>(input.nbits), m_next_pos);
        } else {
            note_input_width(32, m_next_pos);
        }
    }
    if (m_mode == FDMTMode::kValid && m_direct) {
        if constexpr (!detail::kFDMTPackedInput<Input>) {
            const uint64_t horizon =
                m_next_pos + static_cast<uint64_t>(m_direct->window) +
                (m_direct->skewed ? static_cast<uint64_t>(m_chunk) : 0ULL);
            m_direct_f32_until = std::max(m_direct_f32_until, horizon);
            m_direct_f32_dirty = true;
        }
    }
    if (m_direct && !m_direct->skewed) {
        advance_direct_window(input, stream);
    }
    m_is_initialized = true;
}

template <typename T, typename Consume>
void FDMTCudaEngine::run_windowed_top(cudaStream_t stream, Consume&& consume) {
    auto& t                       = *m_top;
    const SizeType root           = m_plan.get_niters();
    const SizeType first_searched = root - m_plan.get_subband_depth();
    for (SizeType l = t.level + 1; l <= root; ++l) {
        const auto& shape = m_plan.get_container().state_shape[l];
        auto sums         = m_plan_d.coordinates_sum.get_raw_ptrs();
        auto copies       = m_plan_d.coordinates_copy.get_raw_ptrs();
        sums.update_offsets(m_coords_sum_offsets[l]);
        copies.update_offsets(m_coords_copy_offsets[l]);
        const int nsum  = static_cast<int>(shape.ncoords_sum);
        const int ncopy = static_cast<int>(shape.ncoords_copy);
        T* out = l == root ? reinterpret_cast<T*>(
                                 thrust::raw_pointer_cast(t.trials.data()))
                           : state_level_ptr<T>(l);
        const int nsamps_l = static_cast<int>(m_active + m_level_max_extra[l]);
        (void)launch_execute_iter<FDMTMode::kValid, T, T, T>(
            state_level_ptr<T>(l - 1), out, sums, copies, nullptr, nsamps_l,
            nsum, ncopy, 0, 0, 0, 0, m_chunk_pos, 1.0F,
            static_cast<int>(m_active), 1, false, static_cast<int>(m_chunk),
            stream);
        if (l == t.level + 1 && !t.carry_len.empty()) {
            // Level top_k has been read: carry each row's last spread
            // samples to the front for the next chunk.
            const auto nrows = static_cast<int>(t.carry_len.size());
            gpu_utils::check_kernel_launch_params(dim3(nrows), dim3(256));
            kernel_carry_front<T><<<nrows, 256, 0, stream>>>(
                state_level_ptr<T>(t.level),
                thrust::raw_pointer_cast(t.carry_off.data()),
                thrust::raw_pointer_cast(t.carry_len.data()),
                static_cast<int>(m_active));
        }
        if (l >= first_searched) {
            consume(l, static_cast<const T*>(out));
        }
    }
    gpu_utils::check_last_gpu_error("FDMT (" DMT_GPU_NAME
                                    "): windowed top failed");
    m_top_stale     = false;
    m_current_level = root;
}

template <typename T>
detail::FDMTSearchInput
FDMTCudaEngine::windowed_input(SizeType l, const T* state, Stream queue) const {
    detail::FDMTSearchInput in{
        .row_stride        = m_chunk,
        .nsamps            = m_active,
        .sample_begin      = m_chunk_pos,
        .materialized_root = true,
        .beam_begin        = m_active_beam,
        .beam_count        = m_exec_beams,
        .stream            = queue,
    };
    if constexpr (std::is_same_v<T, float>) {
        in.state = state;
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        in.integer32_state = state;
    } else {
        in.integer_state = state;
    }
    if (l < m_plan.get_niters()) {
        in.row_offset = thrust::raw_pointer_cast(m_top->emit_off[l].data());
        in.row_lag    = thrust::raw_pointer_cast(m_top->emit_lag[l].data());
    }
    return in;
}

int FDMTCudaEngine::execute_iter_device(SizeType next_level,
                                        cudaStream_t stream,
                                        bool regular_only,
                                        bool advance_hist) {
    const int fused_coords =
        execute_iter_levels(next_level, stream, regular_only, advance_hist);
    // The tree produced the direct top's level: keep its rings current
    // (a top chunk stores them after its trials read them).
    if (m_top && next_level == m_top->level && !m_top_chunk &&
        m_mode == FDMTMode::kValid) {
        // Integer levels too: the rings hold them as float (their units).
        update_top_rings(stream);
    }
    return fused_coords;
}

int FDMTCudaEngine::execute_iter_levels(SizeType next_level,
                                        cudaStream_t stream,
                                        bool regular_only,
                                        bool advance_hist) {
    int fused_coords = 0;
    with_elem(m_levels_d[next_level - 1].type, [&](auto tag_in) {
        using TIn = decltype(tag_in);
        with_elem(m_levels_d[next_level].type, [&](auto tag_out) {
            using TOut = decltype(tag_out);
            // Levels only ever widen (see detail::int_tree_level_types).
            if constexpr (sizeof(TIn) <= sizeof(TOut) &&
                          !(std::is_floating_point_v<TIn> &&
                            !std::is_floating_point_v<TOut>)) {
                fused_coords = execute_iter_typed<TIn, TOut>(
                    reinterpret_cast<const TIn*>(
                        m_levels_d[next_level - 1].base),
                    reinterpret_cast<TOut*>(m_levels_d[next_level].base),
                    next_level, stream, regular_only, advance_hist);
            } else {
                throw std::logic_error("FDMT (" DMT_GPU_NAME
                                       "): invalid narrowing level transition");
            }
        });
    });
    return fused_coords;
}

template <typename TIn, typename TOut>
int FDMTCudaEngine::execute_iter_typed(const TIn* __restrict__ in_ptr,
                                       TOut* __restrict__ out_ptr,
                                       SizeType next_level,
                                       cudaStream_t stream,
                                       bool regular_only,
                                       bool advance_hist) {
    const auto& pc    = m_plan.get_container();
    const auto& shape = pc.state_shape[next_level];
    int fused_coords  = 0;
    // Valid mode: this chunk's samples (rows keep their table strides).
    const bool valid  = m_mode == FDMTMode::kValid;
    const int active  = valid ? static_cast<int>(m_active) : 0;
    const int extra_l = (valid && next_level < m_level_max_extra.size())
                            ? static_cast<int>(m_level_max_extra[next_level])
                            : 0;
    const int nsamps =
        valid ? (active + extra_l) : static_cast<int>(shape.nsamps);
    const int ncoords_sum_cur = static_cast<int>(
        regular_only ? detail::fdmt_regular_sum_coords(pc, next_level)
                     : shape.ncoords_sum);
    const int ncoords_copy_cur = static_cast<int>(shape.ncoords_copy);

    auto coords_sum_cur  = m_plan_d.coordinates_sum.get_raw_ptrs();
    auto coords_copy_cur = m_plan_d.coordinates_copy.get_raw_ptrs();
    coords_sum_cur.update_offsets(m_coords_sum_offsets[next_level]);
    coords_copy_cur.update_offsets(m_coords_copy_offsets[next_level]);

    // Beams are level_beam_stride() elements apart in each level.
    const auto in_state_nelements  = level_beam_stride(next_level - 1);
    const auto out_state_nelements = level_beam_stride(next_level);
    const auto hist                = tree_history(next_level);

    if (m_mode == FDMTMode::kFull) {
        (void)launch_execute_iter<FDMTMode::kFull, TIn, TOut>(
            in_ptr, out_ptr, coords_sum_cur, coords_copy_cur, hist.in, nsamps,
            ncoords_sum_cur, ncoords_copy_cur, in_state_nelements,
            out_state_nelements, hist.stride, hist.base, hist.ring, m_int_unit,
            active, m_exec_beams, false, 0, stream);
    } else if (m_mode == FDMTMode::kRoll) {
        (void)launch_execute_iter<FDMTMode::kRoll, TIn, TOut>(
            in_ptr, out_ptr, coords_sum_cur, coords_copy_cur, hist.in, nsamps,
            ncoords_sum_cur, ncoords_copy_cur, in_state_nelements,
            out_state_nelements, hist.stride, hist.base, hist.ring, m_int_unit,
            active, m_exec_beams, false, 0, stream);
    } else {
        const bool skewed_mid =
            m_direct && m_direct->skewed && m_top && next_level <= m_top->level;
        const bool allow_fuse = valid && !skewed_mid &&
                                hist.ring != kFifoHistory &&
                                hist.out != nullptr;
        const bool fuse_ring = launch_execute_iter<FDMTMode::kValid, TIn, TOut>(
            in_ptr, out_ptr, coords_sum_cur, coords_copy_cur,
            skewed_mid ? nullptr : hist.in, nsamps, ncoords_sum_cur,
            ncoords_copy_cur, in_state_nelements, out_state_nelements,
            hist.stride, hist.base, hist.ring, m_int_unit, active, m_exec_beams,
            allow_fuse, skewed_mid ? static_cast<int>(m_chunk) : 0, stream);

        fused_coords = (skewed_mid || fuse_ring) ? ncoords_sum_cur : 0;
        if (advance_hist && !skewed_mid) {
            advance_tree_history<TIn>(in_ptr, next_level, stream, fused_coords);
        }
    }
    gpu_utils::check_last_gpu_error("kernel_execute_iter launch failed");
    return fused_coords;
}

template <typename TIn>
void FDMTCudaEngine::advance_tree_history(const TIn* in_ptr,
                                          SizeType level,
                                          cudaStream_t stream,
                                          int coord_begin) {
    const auto& shape = m_plan.get_container().state_shape[level];
    const int count   = static_cast<int>(shape.ncoords_sum) - coord_begin;
    const auto hist   = tree_history(level);
    // A ring takes only the chunk's newest min(delay, chunk) samples.
    const int max_offset = static_cast<int>(
        hist.ring == kFifoHistory ? shape.dt_max
                                  : std::min<SizeType>(shape.dt_max, m_active));
    if (hist.out == nullptr || count <= 0 || max_offset == 0) {
        return;
    }
    auto coords = m_plan_d.coordinates_sum.get_raw_ptrs();
    coords.update_offsets(m_coords_sum_offsets[level] + coord_begin);
    launch_advance_tree_history(in_ptr, coords, hist.in, hist.out, count,
                                max_offset, level_beam_stride(level - 1),
                                hist.stride, hist.base, hist.ring, m_int_unit,
                                stream);
    gpu_utils::check_last_gpu_error(
        "kernel_advance_tree_history launch failed");
}

template <FDMTMode Mode, bool Smear, typename Input, typename TOut>
void FDMTCudaEngine::launch_init(const Input& waterfall_d,
                                 TOut* __restrict__ state_d,
                                 dim3 grid_size,
                                 dim3 block_size,
                                 cudaStream_t stream) {
    const auto& plan_c = m_plan.get_container();
    if constexpr (Mode == FDMTMode::kValid) {
        if (m_chan_dm) {
            kernel_init_fdmt<Mode, Smear, Input, TOut, true>
                <<<grid_size, block_size, 0, stream>>>(
                    waterfall_d, state_d, m_plan_d.grids0.dt_grid.data().get(),
                    m_plan_d.grids0.ndt.data().get(),
                    m_plan_d.grids0.coord_offset.data().get(),
                    static_cast<int>(plan_c.state_shape[0].nchans),
                    static_cast<int>(m_active), static_cast<int>(m_row_len0),
                    static_cast<int>(plan_c.state_shape[0].dt_max),
                    level_beam_stride(0), m_level0_hist_in_ptr,
                    box_means_for(waterfall_d),
                    thrust::raw_pointer_cast(m_level0_box_d.data()),
                    thrust::raw_pointer_cast(m_level0_order_d.data()));
            return;
        }
    }
    kernel_init_fdmt<Mode, Smear, Input, TOut>
        <<<grid_size, block_size, 0, stream>>>(
            waterfall_d, state_d, m_plan_d.grids0.dt_grid.data().get(),
            m_plan_d.grids0.ndt.data().get(),
            m_plan_d.grids0.coord_offset.data().get(),
            static_cast<int>(plan_c.state_shape[0].nchans),
            static_cast<int>(m_active), static_cast<int>(m_row_len0),
            static_cast<int>(plan_c.state_shape[0].dt_max),
            level_beam_stride(0), m_level0_hist_in_ptr,
            box_means_for(waterfall_d));
}

template <typename Input, typename TOut>
void FDMTCudaEngine::initialise_device(const Input& waterfall_d,
                                       TOut* __restrict__ state_d,
                                       cudaStream_t stream) {
    const auto& plan_c    = m_plan.get_container();
    const int nsubs       = static_cast<int>(plan_c.state_shape[0].nchans);
    const int nsamps      = static_cast<int>(m_active);
    const int threads     = nsamps <= 256 ? 256 : (nsamps <= 512 ? 512 : 1024);
    const dim3 block_size = dim3(threads, 1);
    const dim3 grid_size =
        dim3((nsamps + block_size.x - 1) / block_size.x, nsubs, m_exec_beams);
    gpu_utils::check_kernel_launch_params(grid_size, block_size);

    const auto launch = [&](auto mode_tag, auto smear_tag) {
        launch_init<decltype(mode_tag)::value, decltype(smear_tag)::value,
                    Input, TOut>(waterfall_d, state_d, grid_size, block_size,
                                 stream);
    };
    using Full  = std::integral_constant<FDMTMode, FDMTMode::kFull>;
    using Roll  = std::integral_constant<FDMTMode, FDMTMode::kRoll>;
    using Valid = std::integral_constant<FDMTMode, FDMTMode::kValid>;
    if (m_mode == FDMTMode::kFull) {
        if (m_use_box_smearing) {
            launch(Full{}, std::true_type{});
        } else {
            launch(Full{}, std::false_type{});
        }
    } else if (m_mode == FDMTMode::kRoll) {
        if (m_use_box_smearing) {
            launch(Roll{}, std::true_type{});
        } else {
            launch(Roll{}, std::false_type{});
        }
    } else {
        if (m_use_box_smearing) {
            launch(Valid{}, std::true_type{});
        } else {
            launch(Valid{}, std::false_type{});
        }
    }
    gpu_utils::check_last_gpu_error("kernel_init_fdmt launch failed");

    advance_level0_history(waterfall_d, stream);
}

template <typename Input>
void FDMTCudaEngine::advance_level0_history(const Input& waterfall_d,
                                            cudaStream_t stream) {
    const auto& plan_c = m_plan.get_container();
    const int nsubs    = static_cast<int>(plan_c.state_shape[0].nchans);
    const int nsamps   = static_cast<int>(m_active);
    // The last dt0_max raw samples of every channel.
    const int dt_max_final = static_cast<int>(plan_c.state_shape[0].dt_max);
    if (m_mode == FDMTMode::kValid && m_level0_hist_out_ptr != nullptr &&
        dt_max_final > 0) {
        const dim3 block_hist = dim3(256, 1);
        const dim3 grid_hist =
            dim3((dt_max_final + block_hist.x - 1) / block_hist.x,
                 std::min(nsubs, kMaxGridY), m_exec_beams);
        gpu_utils::check_kernel_launch_params(grid_hist, block_hist);
        kernel_advance_history_window<Input>
            <<<grid_hist, block_hist, 0, stream>>>(
                m_level0_hist_out_ptr, m_level0_hist_in_ptr, waterfall_d, nsubs,
                nsamps, dt_max_final, nullptr,
                static_cast<int>(m_active_valid));
        gpu_utils::check_last_gpu_error(
            "kernel_advance_history_window launch failed");
    }
}

} // namespace dmt::algorithms::detail::fdmt_cuda
