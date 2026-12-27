#include <bit>
#include <optional>

#include "lib/cuda/fdmt_cuda_engine.cuh"

// CUDA FDMT engine: the stepper and the stream history.

namespace dmt::algorithms::detail::fdmt_cuda {

namespace {

/**
 * @brief Linearizes ring tree histories (kernel_execute_iter) into the
 * oldest-first layout of save_history(): element k of a coordinate with
 * delay d is the ring slot (pos + k) mod d, pos being the next chunk's
 * stream sample.
 */
__global__ void kernel_tree_ring_to_fifo(const float* __restrict__ ring,
                                         float* __restrict__ fifo,
                                         const plans::FDMTCoordDPtrs coords,
                                         int ncoords,
                                         int64_t ring_stride,
                                         int64_t fifo_stride,
                                         int64_t ring_base,
                                         uint64_t pos) {
    const auto k = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const auto i_beam = static_cast<int64_t>(blockIdx.z);
    for (int i = static_cast<int>(blockIdx.y); i < ncoords;
         i += static_cast<int>(gridDim.y)) {
        const int d = coords.offset[i];
        if (d <= 0 || k >= d) {
            continue;
        }
        const auto off = static_cast<int64_t>(coords.hist_offset[i]);
        int slot       = static_cast<int>(pos % static_cast<uint64_t>(d)) + k;
        slot -= slot >= d ? d : 0;
        fifo[(i_beam * fifo_stride) + off + k] =
            ring[(i_beam * ring_stride) + off - ring_base + slot];
    }
}

/// `n` floats from src to dst, on `stream`.
void copy_floats(float* dst,
                 const float* src,
                 SizeType n,
                 cudaMemcpyKind kind,
                 cudaStream_t stream,
                 std::string_view what) {
    if (n > 0) {
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(dst, src, n * sizeof(float), kind, stream), what);
    }
}

/// `width` floats of each beam, the beams `dpitch` and `spitch` floats apart.
void copy_beams(float* dst,
                SizeType dpitch,
                const float* src,
                SizeType spitch,
                SizeType width,
                SizeType nbeams,
                cudaMemcpyKind kind,
                cudaStream_t stream,
                std::string_view what) {
    if (width > 0) {
        gpu_utils::check_gpu_call(cudaMemcpy2DAsync(dst, dpitch * sizeof(float),
                                                    src, spitch * sizeof(float),
                                                    width * sizeof(float),
                                                    nbeams, kind, stream),
                                  what);
    }
}

constexpr std::string_view kSaveHistory = "FDMT::save_history";
constexpr std::string_view kLoadHistory = "FDMT::load_history";

void check_save_size(SizeType expected, SizeType got) {
    if (got != expected) {
        throw std::invalid_argument(
            fmt::format("FDMT::save_history: Invalid output size. Expected {}, "
                        "got {}",
                        expected, got));
    }
}

} // namespace

void FDMTCudaEngine::reset_cursors(uint64_t pos,
                                   SizeType direct_filled,
                                   SizeType top_filled,
                                   bool top_ring_empty) noexcept {
    m_chunk_pos                = pos;
    m_next_pos                 = pos;
    m_width                    = {};
    m_direct_filled            = direct_filled;
    m_direct_stale             = false;
    m_direct_f32_until         = 0;
    m_direct_f32_dirty         = false;
    m_direct_f32_has_nonpacked = false;
    m_top_filled               = top_filled;
    m_top_ring_elem            = Elem::kF32;
    m_top_ring_empty           = top_ring_empty;
    m_top_stale                = false;
    m_is_initialized           = false;
}

void FDMTCudaEngine::zero_history(cudaStream_t stream, bool throw_on_error) {
    std::optional<gpu_utils::ScopedDevice> dev;
    if (throw_on_error) {
        dev.emplace(m_device_id);
    } else {
        dev.emplace(m_device_id, gpu_utils::ScopedDevice::kNoThrow);
    }
    const auto zero_vec = [&](auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        if (!v.empty()) {
            const cudaError_t err =
                cudaMemsetAsync(thrust::raw_pointer_cast(v.data()), 0,
                                v.size() * sizeof(ElemT), stream);
            if (throw_on_error) {
                gpu_utils::check_gpu_call(err);
            }
        }
    };
    for (auto* v : {&m_history_a_d, &m_history_b_d, &m_tree_fifo_d[0],
                    &m_tree_fifo_d[1], &m_tree_ring_d}) {
        zero_vec(*v);
    }
    zero_vec(m_integer_ring);
    zero_vec(m_integer32_ring);
    if (m_direct) {
        for (auto& w : m_direct->win) {
            zero_vec(w);
        }
        zero_vec(m_direct->win_ring);
        zero_vec(m_direct->win_ring_u8);
        zero_vec(m_direct->win_ring_u16);
        zero_vec(m_direct->nonpacked_flag);
    }
    if (m_top) {
        zero_vec(m_top->ring);
        // The windowed top's carried spreads start the next chunk's merges.
        zero_vec(m_top->win_top);
    }
    m_parity        = false;
    m_direct_nbits  = 0;
    m_hist_pos_base = 0;
    // An all-zero window and all-zero rings are consistent with all-zero tree
    // histories.
    reset_cursors(0, direct_reach(), top_reach(), /*top_ring_empty=*/true);
}

void FDMTCudaEngine::reset_search_history(Stream queue) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(queue);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    zero_history(stream, true);
    work.mark();
}

void FDMTCudaEngine::advance(SizeType levels, Stream stream_in) {
    require_stepper();
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_host_level_valid         = false;
    cudaStream_t stream        = to_cuda(stream_in);
    cudaStream_t active_stream = stream ? stream : m_stream;
    gpu_utils::ScopedDeviceWork work(m_device_work, active_stream);
    const auto total_lvl    = total_levels();
    const auto target_level = std::min(m_current_level + levels, total_lvl - 1);

    while (m_current_level < target_level) {
        execute_iter_device(m_current_level + 1, active_stream);
        m_current_level++;
    }
    work.mark();
}

void FDMTCudaEngine::advance_until_remaining(SizeType remaining_levels,
                                             Stream stream) {
    require_stepper();
    const auto total_lvl = total_levels();
    if (remaining_levels >= total_lvl) {
        return;
    }
    const auto target_level = total_lvl - 1 - remaining_levels;
    if (target_level > m_current_level) {
        advance(target_level - m_current_level, stream);
    }
}

DeviceSpan<const float> FDMTCudaEngine::view_level_data_device() const {
    require_stepper();
    const auto& shape = m_plan.get_container().state_shape[m_current_level];
    // Beam 0's state at the current level, matching view_level_data().
    return {current_level_f32(), shape.nelements, device()};
}

std::span<const float> FDMTCudaEngine::view_level_data() const {
    const float* level = host_level_snapshot();
    return {level,
            m_plan.get_container().state_shape[m_current_level].nelements};
}

FDMTSubbandView FDMTCudaEngine::view_subband(SizeType subband_idx) const {
    const float* level = host_level_snapshot();
    check_subband_idx(subband_idx);
    const auto& pc   = m_plan.get_container();
    const auto& grid = pc.grids[m_current_level][subband_idx];
    const auto n     = pc.state_shape[m_current_level].nsamps;
    return detail::make_subband_view<FDMTSubbandView>(
        grid, subband_idx, n, {level + (grid.coord_offset * n), grid.ndt * n});
}

FDMTSubbandDeviceView
FDMTCudaEngine::view_subband_device(SizeType subband_idx) const {
    require_stepper();
    check_subband_idx(subband_idx);
    const auto& pc   = m_plan.get_container();
    const auto& grid = pc.grids[m_current_level][subband_idx];
    const auto n     = pc.state_shape[m_current_level].nsamps;
    return detail::make_subband_view<FDMTSubbandDeviceView>(
        grid, subband_idx, n,
        {current_level_f32() + (grid.coord_offset * n), grid.ndt * n,
         device()});
}

void FDMTCudaEngine::finalize(Stream stream_in) {
    require_stepper();
    const gpu_utils::ScopedDevice dev(m_device_id);
    cudaStream_t stream        = to_cuda(stream_in);
    cudaStream_t active_stream = stream ? stream : m_stream;
    {
        gpu_utils::ScopedDeviceWork work(m_device_work, active_stream);
        advance_until_remaining(0, Stream{active_stream});
        // The root is written straight into dmt: nothing to copy.
        work.mark();
    }
    if (!m_host_dmt.empty()) {
        // Host-memory stepper: the result goes back to the caller's
        // buffer (through the staging stream).
        gpu_utils::check_gpu_call(cudaStreamSynchronize(active_stream));
        copy_result_to_host(m_host_dmt);
        m_host_dmt = {};
    }
    m_host_level_valid = false;
    m_is_initialized   = false;
}

// Synchronous: device work of earlier
// calls (on any stream) ends before the zeroing, and the zeroing (on an
// engine-owned non-blocking stream) ends before this returns, so a following
// call on any stream reads zeros without stalling unrelated GPU streams.
// noexcept: an error stays sticky in the context and surfaces at the next call.
void FDMTCudaEngine::reset_history() noexcept {
    const gpu_utils::ScopedDevice dev(m_device_id,
                                      gpu_utils::ScopedDevice::kNoThrow);
    try {
        m_device_work.wait();
    } catch (...) { // NOLINT(bugprone-empty-catch)
    }
    cudaStream_t s = m_util_stream;
    if (s == nullptr &&
        cudaStreamCreateWithFlags(&m_util_stream, cudaStreamNonBlocking) ==
            cudaSuccess) {
        s = m_util_stream;
    }
    zero_history(s, false);
    (void)cudaStreamSynchronize(s);
}

SizeType FDMTCudaEngine::beam_state_bytes() const noexcept {
    if (m_mode != FDMTMode::kValid) {
        return 0;
    }
    SizeType bytes = 0;
    for_each_beam_buffer(*this, [&](const auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        bytes += (v.size() / m_nbeams) * sizeof(ElemT);
    });
    return bytes;
}

detail::BeamScalars FDMTCudaEngine::default_beam_scalars() const noexcept {
    detail::BeamScalars sc{};
    sc.words[4]  = direct_reach();                    // m_direct_filled
    sc.words[9]  = top_reach();                       // m_top_filled
    sc.words[10] = static_cast<uint64_t>(Elem::kF32); // m_top_ring_elem
    sc.words[11] = 1ULL;                              // m_top_ring_empty
    return sc;
}

uint64_t FDMTCudaEngine::beam_state_layout_hash() const noexcept {
    detail::BeamLayoutHasher h;
    h.mix_u64(0x46444D54475055ULL); // GPU layout tag
    h.mix_u64(m_hist_hash);
    h.mix_u64(static_cast<uint64_t>(m_mode));
    h.mix_u64(m_use_box_smearing ? 1ULL : 0ULL);
    h.mix_u64(m_search_nbits);
    h.mix_u64(m_search_u32 ? 1ULL : 0ULL);
    h.mix_u64(direct_levels());
    h.mix_u64(m_top ? static_cast<uint64_t>(m_top->level) : 0ULL);
    h.mix_u64(m_top && m_top->windowed ? 1ULL : 0ULL);
    h.mix_u64(skew_history() ? 1ULL : 0ULL);
    h.mix_u64(m_fifo_levels);
    if (m_direct && m_direct->skewed) {
        h.mix_u64(skew_layout_hash());
    }
    if (m_top) {
        h.mix_u64(m_top->target);
        h.mix_u64(m_top->ring_len_hash);
        h.mix_u64(m_top->target_ring ? 1ULL : 0ULL);
    }
    h.mix_u64(beam_state_bytes());
    return h.h;
}

void FDMTCudaEngine::validate_beam_scalars(
    const detail::BeamScalars& sc) const {
    if (m_mode != FDMTMode::kValid) {
        return;
    }
    const uint64_t max_direct = direct_reach();
    const uint64_t max_top    = top_reach();
    if (sc.words[0] > 1ULL || sc.words[4] > max_direct ||
        sc.words[9] > max_top || sc.words[10] > 2ULL) {
        throw std::invalid_argument(fmt::format(
            "FDMT::load_beam_state: invalid engine scalars (parity={}, "
            "direct_filled={}/{}, top_filled={}/{}, top_elem={})",
            sc.words[0], sc.words[4], max_direct, sc.words[9], max_top,
            sc.words[10]));
    }
    detail::FDMTWidthHorizon::validate(sc, sc.words[2], wide_reach());
    const uint64_t dnb = sc.words[detail::kFDMTDirectNbitsWord];
    if (dnb != 0ULL && dnb != 1ULL && dnb != 2ULL && dnb != 4ULL &&
        dnb != 8ULL && dnb != 16ULL) {
        throw std::invalid_argument(fmt::format(
            "FDMT::load_beam_state: invalid direct_nbits scalar {}", dnb));
    }
}

void FDMTCudaEngine::import_beam_state(const void* src,
                                       const detail::BeamScalars& sc,
                                       Stream s_in) {
    if (m_mode != FDMTMode::kValid) {
        m_is_initialized = false;
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(s_in);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    const auto* p = static_cast<const uint8_t*>(src);
    m_parity      = (sc.words[0] != 0ULL);
    for_each_beam_buffer(*this, [&](auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        const SizeType b = v.size() * sizeof(ElemT);
        if (b > 0) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(thrust::raw_pointer_cast(v.data()), p, b,
                                cudaMemcpyDeviceToDevice, stream));
            p += b;
        }
    });
    work.mark();
    m_chunk_pos                = static_cast<SizeType>(sc.words[1]);
    m_next_pos                 = static_cast<SizeType>(sc.words[2]);
    m_hist_pos_base            = sc.words[3];
    m_direct_filled            = static_cast<SizeType>(sc.words[4]);
    m_direct_stale             = (sc.words[5] != 0ULL);
    m_direct_f32_until         = sc.words[6];
    m_direct_f32_dirty         = (sc.words[7] != 0ULL);
    m_direct_f32_has_nonpacked = (sc.words[8] != 0ULL);
    m_top_filled               = static_cast<SizeType>(sc.words[9]);
    m_top_ring_elem            = static_cast<Elem>(sc.words[10]);
    m_top_ring_empty           = (sc.words[11] != 0ULL);
    m_top_stale                = (sc.words[12] != 0ULL);
    m_width.load(sc);
    m_direct_nbits =
        static_cast<SizeType>(sc.words[detail::kFDMTDirectNbitsWord]);
    m_is_initialized = false;
}

void FDMTCudaEngine::export_beam_state(void* dst,
                                       detail::BeamScalars& sc,
                                       Stream s_in) const {
    sc = {};
    if (m_mode != FDMTMode::kValid) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(s_in);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    auto* p = static_cast<uint8_t*>(dst);
    for_each_beam_buffer(*this, [&](const auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        const SizeType b = v.size() * sizeof(ElemT);
        if (b > 0) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(p, thrust::raw_pointer_cast(v.data()), b,
                                cudaMemcpyDeviceToDevice, stream));
            p += b;
        }
    });
    work.mark();
    sc.words[0]  = m_parity ? 1ULL : 0ULL;
    sc.words[1]  = static_cast<uint64_t>(m_chunk_pos);
    sc.words[2]  = static_cast<uint64_t>(m_next_pos);
    sc.words[3]  = m_hist_pos_base;
    sc.words[4]  = static_cast<uint64_t>(m_direct_filled);
    sc.words[5]  = m_direct_stale ? 1ULL : 0ULL;
    sc.words[6]  = m_direct_f32_until;
    sc.words[7]  = m_direct_f32_dirty ? 1ULL : 0ULL;
    sc.words[8]  = m_direct_f32_has_nonpacked ? 1ULL : 0ULL;
    sc.words[9]  = static_cast<uint64_t>(m_top_filled);
    sc.words[10] = static_cast<uint64_t>(m_top_ring_elem);
    sc.words[11] = m_top_ring_empty ? 1ULL : 0ULL;
    sc.words[12] = m_top_stale ? 1ULL : 0ULL;
    m_width.store(sc);
    sc.words[detail::kFDMTDirectNbitsWord] =
        static_cast<uint64_t>(m_direct_nbits);
}

SizeType FDMTCudaEngine::history_state_size() const noexcept {
    if (skew_history()) {
        SizeType n = detail::kFDMTHistHeader;
        for (const auto& b : skew_hist_buffers()) {
            n += b.size;
        }
        return n;
    }
    // The header (fdmt_history.hpp), then the level-0 input history and the
    // tree history, as on the CPU; 0 without a history.
    const SizeType n =
        m_mode == FDMTMode::kValid && m_search_nbits == 32
            ? m_history_a_d.size() +
                  (m_plan.get_tree_history_size() == 0
                       ? 0
                       : m_nbeams * m_plan.get_tree_history_size())
            : 0;
    return n == 0 ? 0 : detail::kFDMTHistHeader + n;
}

FDMTCudaEngine::HistoryHeader FDMTCudaEngine::history_header() const {
    HistoryHeader hdr{};
    if (skew_history()) {
        detail::put16(hdr, 0, detail::kFDMTSkewHistMagic, 1);
        detail::put16(hdr, 1, kSkewHistVersion, 1);
        detail::put16(hdr, 2, skew_layout_hash(), 4);
        detail::put16(hdr, 6, m_next_pos, 4);
    } else {
        detail::write_fdmt_tree_history_header(hdr, m_hist_hash,
                                               m_hist_pos_base + m_next_pos);
    }
    return hdr;
}

uint64_t
FDMTCudaEngine::check_history_header(std::span<const float> hdr) const {
    if (!skew_history()) {
        return detail::check_fdmt_tree_history_header(hdr, m_hist_hash);
    }
    constexpr const char* kBadSkewHeader =
        "FDMT::load_history: not a skewed-window history";
    if (detail::get16(hdr, 0, 1, kBadSkewHeader) !=
            detail::kFDMTSkewHistMagic ||
        detail::get16(hdr, 1, 1, kBadSkewHeader) != kSkewHistVersion) {
        throw std::invalid_argument(
            "FDMT::load_history: not a skewed-window history (it was "
            "saved by a different engine path)");
    }
    if (detail::get16(hdr, 2, 4, kBadSkewHeader) != skew_layout_hash()) {
        throw std::invalid_argument(
            "FDMT::load_history: the history was saved by an engine with "
            "a different skewed-window layout (plan, chunk_nsamps, beams "
            "or direct levels)");
    }
    return detail::get16(hdr, 6, 4, kBadSkewHeader);
}

void FDMTCudaEngine::save_payload(float* dst,
                                  cudaMemcpyKind kind,
                                  cudaStream_t stream) const {
    if (skew_history()) {
        for (const auto& b : skew_hist_buffers()) {
            copy_floats(dst, b.data, b.size, kind, stream, kSaveHistory);
            dst += b.size;
        }
        return;
    }
    rebuild_direct_history(stream);
    rebuild_top_history(stream);
    const auto& level0 = next_level0_history();
    copy_floats(dst, data_or_null(level0), level0.size(), kind, stream,
                kSaveHistory);
    float* tree      = dst + level0.size();
    const auto total = m_plan.get_tree_history_size();
    copy_beams(tree, total, data_or_null(next_tree_fifo()), m_fifo_size,
               m_fifo_size, m_nbeams, kind, stream, kSaveHistory);
    if (kind == cudaMemcpyDeviceToHost) {
        copy_beams(tree + m_fifo_size, total, data_or_null(m_tree_ring_d),
                   m_ring_size, m_ring_size, m_nbeams, kind, stream,
                   kSaveHistory);
        return;
    }
    const auto& pc   = m_plan.get_container();
    const auto first = m_fifo_levels + 1;
    int count        = 0;
    int max_delay    = 0;
    for (SizeType l = first; l <= m_plan.get_niters(); ++l) {
        count += static_cast<int>(pc.state_shape[l].ncoords_sum);
        max_delay =
            std::max(max_delay, static_cast<int>(pc.state_shape[l].dt_max));
    }
    if (m_tree_ring_d.empty() || count == 0 || max_delay == 0) {
        return;
    }
    auto coords = m_plan_d.coordinates_sum.get_raw_ptrs();
    coords.update_offsets(m_coords_sum_offsets[first]);
    const dim3 grid((max_delay + 255) / 256, std::min(count, kMaxGridY),
                    m_nbeams);
    kernel_tree_ring_to_fifo<<<grid, 256, 0, stream>>>(
        thrust::raw_pointer_cast(m_tree_ring_d.data()), tree, coords, count,
        static_cast<int64_t>(m_ring_size), static_cast<int64_t>(total),
        static_cast<int64_t>(m_fifo_size), m_next_pos);
    gpu_utils::check_last_gpu_error("FDMT::save_history failed");
}

void FDMTCudaEngine::load_payload(uint64_t pos,
                                  const float* src,
                                  cudaMemcpyKind kind,
                                  cudaStream_t stream) {
    if (m_direct && !m_direct->nonpacked_flag.empty()) {
        gpu_utils::check_gpu_call(
            cudaMemsetAsync(
                thrust::raw_pointer_cast(m_direct->nonpacked_flag.data()), 0,
                sizeof(int), stream),
            kLoadHistory);
    }
    if (skew_history()) {
        for (const auto& b : skew_hist_buffers()) {
            copy_floats(b.data, src, b.size, kind, stream, kLoadHistory);
            src += b.size;
        }
        // Whether the window holds other values than integers in [0, 65535]
        // is read back by the first packed block that needs it.
        const auto& ring  = m_direct->win_ring;
        const auto blocks = static_cast<int>(
            std::min<SizeType>((ring.size() + 255) / 256, 1024));
        kernel_scan_u16_ring<<<blocks, 256, 0, stream>>>(
            thrust::raw_pointer_cast(ring.data()), ring.size(),
            thrust::raw_pointer_cast(m_direct->nonpacked_flag.data()));
        gpu_utils::check_last_gpu_error(kLoadHistory);
        reset_cursors(pos, direct_reach(), top_reach(),
                      /*top_ring_empty=*/false);
        m_width.note(32, pos + wide_reach());
        m_direct_f32_dirty = true;
        m_direct_f32_until = pos + direct_reach() + m_chunk;
        return;
    }
    auto& level0 = next_level0_history();
    copy_floats(data_or_null(level0), src, level0.size(), kind, stream,
                kLoadHistory);
    const float* tree = src + level0.size();
    const auto total  = m_plan.get_tree_history_size();
    copy_beams(data_or_null(next_tree_fifo()), m_fifo_size, tree, total,
               m_fifo_size, m_nbeams, kind, stream, kLoadHistory);
    copy_beams(data_or_null(m_tree_ring_d), m_ring_size, tree + m_fifo_size,
               total, m_ring_size, m_nbeams, kind, stream, kLoadHistory);
    // The loaded format holds no input window or top rings: execute() runs
    // the tree (from the loaded histories) until they have refilled.
    reset_cursors(0, 0, 0, /*top_ring_empty=*/true);
    m_width.note(32, wide_reach());
    m_hist_pos_base = pos;
    m_direct_nbits  = 0;
}

void FDMTCudaEngine::save_history(DeviceSpan<float> out,
                                  Stream stream_in) const {
    check_previous_block_finished();
    check_save_size(history_state_size(), out.size());
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(stream_in);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    if (!out.empty()) {
        // Pageable source: returns once the header has been staged.
        const auto hdr = history_header();
        copy_floats(out.data(), hdr.data(), hdr.size(), cudaMemcpyHostToDevice,
                    stream, kSaveHistory);
        save_payload(out.data() + hdr.size(), cudaMemcpyDeviceToDevice, stream);
    }
    work.mark();
}

void FDMTCudaEngine::load_history(DeviceSpan<const float> in,
                                  Stream stream_in) {
    if (in.size() != history_state_size()) {
        detail::throw_fdmt_history_size(history_state_size(), in.size());
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(stream_in);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    if (in.empty()) {
        m_hist_pos_base = 0;
        reset_cursors(0, 0, 0, /*top_ring_empty=*/true);
    } else {
        // The header is checked on the host before anything is replaced.
        HistoryHeader hdr{};
        copy_floats(hdr.data(), in.data(), hdr.size(), cudaMemcpyDeviceToHost,
                    stream, kLoadHistory);
        gpu_utils::check_gpu_call(cudaStreamSynchronize(stream), kLoadHistory);
        load_payload(check_history_header(hdr), in.data() + hdr.size(),
                     cudaMemcpyDeviceToDevice, stream);
    }
    work.mark();
}

void FDMTCudaEngine::save_history(std::span<float> out) const {
    check_previous_block_finished();
    check_save_size(history_state_size(), out.size());
    if (out.empty()) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_device_work.wait();
    const auto hdr     = history_header();
    const auto payload = out.subspan(hdr.size());
    std::ranges::copy(hdr, out.begin());
    const auto stream = m_host.stream();
    // Also on a throw: no copy may outlive the caller's buffer.
    const ScopeExit wait(
        [stream]() noexcept { (void)cudaStreamSynchronize(stream); });
    save_payload(payload.data(), cudaMemcpyDeviceToHost, stream);
    gpu_utils::check_gpu_call(cudaStreamSynchronize(stream), kSaveHistory);
    if (skew_history() || m_ring_size == 0) {
        return;
    }
    // Linearizes the tree rings (kernel_tree_ring_to_fifo on the host).
    float* tree    = payload.data() + next_level0_history().size();
    const auto& pc = m_plan.get_container();
    for (SizeType beam = 0; beam < m_nbeams; ++beam) {
        float* beam_tree = tree + (beam * m_plan.get_tree_history_size());
        for (SizeType l = m_fifo_levels + 1; l <= m_plan.get_niters(); ++l) {
            for (const auto& c : pc.coordinates_sum[l]) {
                if (c.delay > 1) {
                    float* slot = beam_tree + c.hist_offset;
                    std::rotate(slot, slot + (m_next_pos % c.delay),
                                slot + c.delay);
                }
            }
        }
    }
}

void FDMTCudaEngine::load_history(std::span<const float> in) {
    if (in.size() != history_state_size()) {
        detail::throw_fdmt_history_size(history_state_size(), in.size());
    }
    if (in.empty()) {
        m_hist_pos_base = 0;
        reset_cursors(0, 0, 0, /*top_ring_empty=*/true);
        return;
    }
    const uint64_t pos = check_history_header(in);
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_device_work.wait();
    const auto stream = m_host.stream();
    // Also on a throw: no copy may outlive the caller's buffer.
    const ScopeExit wait(
        [stream]() noexcept { (void)cudaStreamSynchronize(stream); });
    load_payload(pos, in.data() + detail::kFDMTHistHeader,
                 cudaMemcpyHostToDevice, stream);
    gpu_utils::check_gpu_call(cudaStreamSynchronize(stream), kLoadHistory);
}

const float* FDMTCudaEngine::host_level_snapshot() const {
    require_stepper();
    const float* level_d = current_level_f32();
    if (!m_host_level_valid) {
        const auto nelements =
            m_plan.get_container().state_shape[m_current_level].nelements;
        m_host_level.resize(nelements);
        const gpu_utils::ScopedDevice dev(m_device_id);
        m_device_work.wait();
        cudaMemcpy(m_host_level.data(), level_d, nelements * sizeof(float),
                   cudaMemcpyDeviceToHost);
        gpu_utils::check_last_gpu_error("FDMT::view (host): D->H copy failed");
        m_host_level_valid = true;
    }
    return m_host_level.data();
}

void FDMTCudaEngine::check_subband_idx(SizeType subband_idx) const {
    const auto nsubs = m_plan.get_container().grids[m_current_level].size();
    if (subband_idx >= nsubs) {
        throw std::out_of_range(fmt::format("FDMT (" DMT_GPU_NAME
                                            "): Subband index {} out of range "
                                            "(current level has {} "
                                            "subbands)",
                                            subband_idx, nsubs));
    }
}

std::vector<FDMTCudaEngine::SkewHistBuffer>
FDMTCudaEngine::skew_hist_buffers() const {
    std::vector<SkewHistBuffer> v;
    const auto add = [&](const gpu_utils::PlannedVector<float>& b) {
        if (!b.empty()) {
            v.push_back({const_cast<float*>( // NOLINT
                             thrust::raw_pointer_cast(b.data())),
                         b.size()});
        }
    };
    add(m_direct->win_ring);
    if (m_top) {
        add(m_top->ring);
        add(m_top->win_top); // windowed top: carried level-top_k spreads
    }
    add(m_tree_ring_d);
    add(next_tree_fifo());
    add(next_level0_history());
    return v;
}

uint64_t FDMTCudaEngine::skew_layout_hash() const {
    detail::BeamLayoutHasher h{1469598103934665603ULL};
    h.mix_u64(m_hist_hash);
    h.mix_u64(m_plan.get_nchans());
    if (const double cd = m_plan.get_chan_dm(); cd != 0.0) {
        h.mix_u64(std::bit_cast<uint64_t>(cd));
    }
    h.mix_u64(m_use_box_smearing ? 1ULL : 0ULL);
    h.mix_u64(m_nbeams);
    h.mix_u64(m_chunk);
    h.mix_u64(m_direct->levels);
    h.mix_u64(static_cast<uint64_t>(m_direct->win_ring_size));
    h.mix_u64(m_direct->chan_ring_hash);
    h.mix_u64(m_top ? m_top->level : 0);
    h.mix_u64((m_top && m_top->windowed) ? 1ULL : 0ULL);
    h.mix_u64(m_top ? static_cast<uint64_t>(m_top->ring_size) : 0);
    h.mix_u64(m_top ? m_top->ring_len_hash : 0);
    for (const auto& b : skew_hist_buffers()) {
        h.mix_u64(b.size);
    }
    return h.h;
}

} // namespace dmt::algorithms::detail::fdmt_cuda
