#include <bit>
#include <optional>

#include "fdmt_cuda_engine.cuh"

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

} // namespace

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
        // An all-zero window is consistent with all-zero tree histories.
        m_direct_filled = static_cast<SizeType>(m_direct->window);
    }
    m_direct_stale             = false;
    m_direct_nbits             = 0;
    m_direct_f32_until         = 0;
    m_direct_f32_dirty         = false;
    m_direct_f32_has_nonpacked = false;
    m_width_until.fill(0);
    if (m_top) {
        zero_vec(m_top->ring);
        // The windowed top's carried spreads start the next chunk's merges.
        zero_vec(m_top->win_top);
        m_top_filled = static_cast<SizeType>(m_top->max_ring);
    }
    m_top_ring_elem  = Elem::kF32;
    m_top_ring_empty = true;
    m_top_stale      = false;
    m_parity         = false;
    // Abandons any unfinished stepper block along with its stream.
    m_is_initialized = false;
    m_chunk_pos      = 0;
    m_next_pos       = 0;
    m_hist_pos_base  = 0;
}

void FDMTCudaEngine::reset_search_history(Stream queue) {
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(queue);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    zero_history(stream, true);
    work.mark();
}

void FDMTCudaEngine::advance(SizeType levels, Stream stream_in) {
    if (!m_is_initialized) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): Stepper is not initialized. Call reset() first.");
    }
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
    if (!m_is_initialized) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): Stepper is not initialized. Call reset() first.");
    }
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
    if (!m_is_initialized) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): Stepper is not initialized. Call reset() first.");
    }
    const auto& shape = m_plan.get_container().state_shape[m_current_level];
    // Beam 0's state at the current level, matching view_level_data().
    return {current_level_f32(), shape.nelements, device()};
}

std::span<const float> FDMTCudaEngine::view_level_data() const {
    const float* level = host_level_snapshot();
    return {level,
            m_plan.get_container().state_shape[m_current_level].nelements};
}

cuda::std::span<const float>
FDMTCudaEngine::view_subband_data(SizeType subband_idx) const {
    if (!m_is_initialized) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): Stepper is not initialized. Call reset() first.");
    }
    check_subband_idx(subband_idx);
    const auto& grid =
        m_plan.get_container().grids[m_current_level][subband_idx];
    const auto nsamps =
        m_plan.get_container().state_shape[m_current_level].nsamps;
    const auto offset = grid.coord_offset * nsamps;
    const auto count  = grid.ndt * nsamps;
    return cuda::std::span<const float>(current_level_f32() + offset, count);
}

FDMTSubbandView FDMTCudaEngine::view_subband(SizeType subband_idx) const {
    const float* level = host_level_snapshot();
    check_subband_idx(subband_idx);
    const auto& grid =
        m_plan.get_container().grids[m_current_level][subband_idx];
    const auto nsamps =
        m_plan.get_container().state_shape[m_current_level].nsamps;
    return FDMTSubbandView{
        .data = std::span<const float>(level + (grid.coord_offset * nsamps),
                                       grid.ndt * nsamps),
        .subband_idx = subband_idx,
        .ndt         = grid.ndt,
        .nsamps      = nsamps,
        .f_start     = grid.f_start,
        .f_end       = grid.f_end,
        .dt_grid     = std::span<const IndexType>(grid.dt_grid.data(),
                                                  grid.dt_grid.size()),
        .chan_begin  = grid.chan_begin,
        .chan_end    = grid.chan_end,
        .staggered   = grid.staggered,
    };
}

FDMTSubbandDeviceView
FDMTCudaEngine::view_subband_device(SizeType subband_idx) const {
    if (!m_is_initialized) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): Stepper is not initialized. Call reset() first.");
    }
    check_subband_idx(subband_idx);
    const auto& grid =
        m_plan.get_container().grids[m_current_level][subband_idx];
    const auto nsamps =
        m_plan.get_container().state_shape[m_current_level].nsamps;
    const auto data = view_subband_data(subband_idx);
    return FDMTSubbandDeviceView{
        .data = DeviceSpan<const float>(data.data(), data.size(), device()),
        .subband_idx = subband_idx,
        .ndt         = grid.ndt,
        .nsamps      = nsamps,
        .f_start     = grid.f_start,
        .f_end       = grid.f_end,
        .dt_grid     = std::span<const IndexType>(grid.dt_grid.data(),
                                                  grid.dt_grid.size()),
        .chan_begin  = grid.chan_begin,
        .chan_end    = grid.chan_end,
        .staggered   = grid.staggered,
    };
}

void FDMTCudaEngine::finalize(Stream stream_in) {
    if (!m_is_initialized) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): Stepper is not initialized. Call reset() first.");
    }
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

// Synchronous, as before zero_history() was shared: device work of earlier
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
    SizeType bytes     = 0;
    const auto add_vec = [&](const auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        bytes += (v.size() / m_nbeams) * sizeof(ElemT);
    };
    // Active side only of ping-pong pairs (m_history_a_d/b_d, tree_fifo[0/1],
    // direct->win[0/1]); single copy of all ring buffers.
    add_vec(m_history_a_d);
    add_vec(m_tree_fifo_d[0]);
    add_vec(m_tree_ring_d);
    add_vec(m_integer_ring);
    add_vec(m_integer32_ring);
    if (m_direct) {
        add_vec(m_direct->win[0]);
        add_vec(m_direct->win_ring);
        add_vec(m_direct->win_ring_u8);
        add_vec(m_direct->win_ring_u16);
        add_vec(m_direct->nonpacked_flag);
    }
    if (m_top) {
        add_vec(m_top->ring);
        add_vec(m_top->win_top);
    }
    return bytes;
}

detail::BeamScalars FDMTCudaEngine::default_beam_scalars() const noexcept {
    detail::BeamScalars sc{};
    sc.words[0]  = 0; // m_parity
    sc.words[1]  = 0; // m_chunk_pos
    sc.words[2]  = 0; // m_next_pos
    sc.words[3]  = 0; // m_hist_pos_base
    sc.words[4]  = m_direct ? static_cast<uint64_t>(m_direct->window) : 0ULL;
    sc.words[5]  = 0; // m_direct_stale
    sc.words[6]  = 0; // m_direct_f32_until
    sc.words[7]  = 0; // m_direct_f32_dirty
    sc.words[8]  = 0; // m_direct_f32_has_nonpacked
    sc.words[9]  = m_top ? static_cast<uint64_t>(m_top->max_ring) : 0ULL;
    sc.words[10] = static_cast<uint64_t>(Elem::kF32); // m_top_ring_elem
    sc.words[11] = 1ULL;                              // m_top_ring_empty
    sc.words[12] = 0;                                 // m_top_stale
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
    const uint64_t max_direct =
        m_direct ? static_cast<uint64_t>(m_direct->window) : 0ULL;
    const uint64_t max_top =
        m_top ? static_cast<uint64_t>(m_top->max_ring) : 0ULL;
    if (sc.words[0] > 1ULL || sc.words[4] > max_direct ||
        sc.words[9] > max_top || sc.words[10] > 2ULL) {
        throw std::invalid_argument(fmt::format(
            "FDMT::load_beam_state: invalid engine scalars (parity={}, "
            "direct_filled={}/{}, top_filled={}/{}, top_elem={})",
            sc.words[0], sc.words[4], max_direct, sc.words[9], max_top,
            sc.words[10]));
    }
    const uint64_t pos   = sc.words[2];
    const uint64_t reach = wide_reach();
    for (const SizeType idx : detail::kFDMTWidthWords) {
        const uint64_t w = sc.words[idx];
        if (w > pos && w - pos > reach) {
            throw std::invalid_argument(fmt::format(
                "FDMT::load_beam_state: invalid width horizon {} at pos {} "
                "(max reach {})",
                w, pos, reach));
        }
    }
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
    const auto* p      = static_cast<const uint8_t*>(src);
    m_parity           = (sc.words[0] != 0ULL);
    const int in_half  = m_parity ? 1 : 0;
    const auto copy_in = [&](auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        const SizeType b = v.size() * sizeof(ElemT);
        if (b > 0) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(thrust::raw_pointer_cast(v.data()), p, b,
                                cudaMemcpyDeviceToDevice, stream));
            p += b;
        }
    };
    copy_in(m_parity ? m_history_b_d : m_history_a_d);
    copy_in(m_tree_fifo_d[in_half]);
    copy_in(m_tree_ring_d);
    copy_in(m_integer_ring);
    copy_in(m_integer32_ring);
    if (m_direct) {
        copy_in(m_direct->win[in_half]);
        copy_in(m_direct->win_ring);
        copy_in(m_direct->win_ring_u8);
        copy_in(m_direct->win_ring_u16);
        copy_in(m_direct->nonpacked_flag);
    }
    if (m_top) {
        copy_in(m_top->ring);
        copy_in(m_top->win_top);
    }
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
    for (SizeType i = 0; i < m_width_until.size(); ++i) {
        m_width_until[i] = sc.words[detail::kFDMTWidthWords[i]];
    }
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
    auto* p             = static_cast<uint8_t*>(dst);
    const int in_half   = m_parity ? 1 : 0;
    const auto copy_out = [&](const auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        const SizeType b = v.size() * sizeof(ElemT);
        if (b > 0) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(p, thrust::raw_pointer_cast(v.data()), b,
                                cudaMemcpyDeviceToDevice, stream));
            p += b;
        }
    };
    copy_out(m_parity ? m_history_b_d : m_history_a_d);
    copy_out(m_tree_fifo_d[in_half]);
    copy_out(m_tree_ring_d);
    copy_out(m_integer_ring);
    copy_out(m_integer32_ring);
    if (m_direct) {
        copy_out(m_direct->win[in_half]);
        copy_out(m_direct->win_ring);
        copy_out(m_direct->win_ring_u8);
        copy_out(m_direct->win_ring_u16);
        copy_out(m_direct->nonpacked_flag);
    }
    if (m_top) {
        copy_out(m_top->ring);
        copy_out(m_top->win_top);
    }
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
    for (SizeType i = 0; i < m_width_until.size(); ++i) {
        sc.words[detail::kFDMTWidthWords[i]] = m_width_until[i];
    }
    sc.words[detail::kFDMTDirectNbitsWord] =
        static_cast<uint64_t>(m_direct_nbits);
}

SizeType FDMTCudaEngine::history_state_size() const noexcept {
    if (skew_history()) {
        SizeType n = kSkewHistHeader;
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

void FDMTCudaEngine::save_history(DeviceSpan<float> out_d,
                                  Stream stream_in) const {
    check_previous_block_finished();
    const cuda::std::span<float> out = to_cuda(out_d);
    if (out.size() != history_state_size()) {
        throw std::invalid_argument(
            fmt::format("FDMT::save_history: Invalid output size. Expected {}, "
                        "got {}",
                        history_state_size(), out.size()));
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(stream_in);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    save_history_d(out.data(), stream);
    work.mark();
}

void FDMTCudaEngine::load_history(DeviceSpan<const float> in_d,
                                  Stream stream_in) {
    const cuda::std::span<const float> in = to_cuda(in_d);
    if (in.size() != history_state_size()) {
        detail::throw_fdmt_history_size(history_state_size(), in.size());
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    const auto stream = to_cuda(stream_in);
    gpu_utils::ScopedDeviceWork work(m_device_work, stream);
    load_history_d(in.data(), stream);
    work.mark();
}

void FDMTCudaEngine::save_history(std::span<float> out) const {
    check_previous_block_finished();
    if (out.size() != history_state_size()) {
        throw std::invalid_argument(
            fmt::format("FDMT::save_history: Invalid output size. Expected {}, "
                        "got {}",
                        history_state_size(), out.size()));
    }
    if (out.empty()) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_device_work.wait();
    if (skew_history()) {
        std::array<float, kSkewHistHeader> hdr{};
        detail::put16(hdr, 0, kSkewHistMagic, 1);
        detail::put16(hdr, 1, kSkewHistVersion, 1);
        detail::put16(hdr, 2, skew_layout_hash(), 4);
        detail::put16(hdr, 6, m_next_pos, 4);
        std::ranges::copy(hdr, out.begin());
        SizeType off = kSkewHistHeader;
        for (const auto& b : skew_hist_buffers()) {
            gpu_utils::check_gpu_call(cudaMemcpy(out.data() + off, b.data,
                                                 b.size * sizeof(float),
                                                 cudaMemcpyDeviceToHost),
                                      "FDMT::save_history");
            off += b.size;
        }
        return;
    }
    detail::write_fdmt_tree_history_header(out, m_hist_hash,
                                           m_hist_pos_base + m_next_pos);
    rebuild_direct_history(m_host.stream());
    rebuild_top_history(m_host.stream());
    gpu_utils::check_gpu_call(cudaStreamSynchronize(m_host.stream()),
                              "FDMT::save_history");
    float* dst         = out.data() + detail::kFDMTHistHeader;
    const auto& level0 = next_level0_history();
    if (!level0.empty()) {
        gpu_utils::check_gpu_call(
            cudaMemcpy(dst, thrust::raw_pointer_cast(level0.data()),
                       level0.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "FDMT::save_history");
    }
    float* tree      = dst + level0.size();
    const auto total = m_plan.get_tree_history_size();
    if (m_fifo_size > 0) {
        gpu_utils::check_gpu_call(
            cudaMemcpy2D(tree, total * sizeof(float),
                         thrust::raw_pointer_cast(next_tree_fifo().data()),
                         m_fifo_size * sizeof(float),
                         m_fifo_size * sizeof(float), m_nbeams,
                         cudaMemcpyDeviceToHost),
            "FDMT::save_history");
    }
    if (m_ring_size > 0) {
        gpu_utils::check_gpu_call(
            cudaMemcpy2D(tree + m_fifo_size, total * sizeof(float),
                         thrust::raw_pointer_cast(m_tree_ring_d.data()),
                         m_ring_size * sizeof(float),
                         m_ring_size * sizeof(float), m_nbeams,
                         cudaMemcpyDeviceToHost),
            "FDMT::save_history");
        const auto& pc = m_plan.get_container();
        for (SizeType beam = 0; beam < m_nbeams; ++beam) {
            float* beam_tree = tree + (beam * total);
            for (SizeType l = m_fifo_levels + 1; l <= m_plan.get_niters();
                 ++l) {
                for (const auto& c : pc.coordinates_sum[l]) {
                    if (c.delay <= 1) {
                        continue;
                    }
                    const auto rot = static_cast<SizeType>(
                        m_next_pos % static_cast<uint64_t>(c.delay));
                    if (rot != 0) {
                        float* slot = beam_tree + c.hist_offset;
                        std::rotate(slot, slot + rot, slot + c.delay);
                    }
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
        m_hist_pos_base            = 0;
        m_chunk_pos                = 0;
        m_next_pos                 = 0;
        m_is_initialized           = false;
        m_direct_filled            = 0;
        m_direct_stale             = false;
        m_direct_f32_until         = 0;
        m_direct_f32_dirty         = false;
        m_direct_f32_has_nonpacked = false;
        m_top_filled               = 0;
        m_top_stale                = false;
        return;
    }
    if (skew_history()) {
        const uint64_t pos =
            check_skew_history_header(in.subspan(0, kSkewHistHeader));
        const gpu_utils::ScopedDevice dev(m_device_id);
        m_device_work.wait();
        SizeType off = kSkewHistHeader;
        for (const auto& b : skew_hist_buffers()) {
            gpu_utils::check_gpu_call(cudaMemcpy(b.data, in.data() + off,
                                                 b.size * sizeof(float),
                                                 cudaMemcpyHostToDevice),
                                      "FDMT::load_history");
            off += b.size;
        }
        m_chunk_pos = pos;
        m_next_pos  = pos;
        m_width_until.fill(0);
        m_width_until[5]  = pos + wide_reach();
        m_is_initialized  = false;
        m_direct_stale    = false;
        m_top_stale       = false;
        m_direct_filled   = static_cast<SizeType>(m_direct->window);
        bool all_u16      = true;
        const SizeType rn = m_direct->win_ring.size();
        for (SizeType i = 0; i < rn; ++i) {
            const float v = in[kSkewHistHeader + i];
            if (!utils::is_finite_bits(v) || v < 0.0F || v > 65535.0F ||
                v != std::nearbyint(v)) {
                all_u16 = false;
                break;
            }
        }
        if (!m_direct->nonpacked_flag.empty()) {
            const int flag_val = all_u16 ? 0 : 1;
            gpu_utils::check_gpu_call(
                cudaMemcpy(
                    thrust::raw_pointer_cast(m_direct->nonpacked_flag.data()),
                    &flag_val, sizeof(int), cudaMemcpyHostToDevice),
                "FDMT::load_history");
        }
        m_direct_f32_dirty         = false;
        m_direct_f32_has_nonpacked = !all_u16;
        m_direct_f32_until =
            all_u16 ? 0ULL
                    : (pos + static_cast<uint64_t>(m_direct->window) +
                       static_cast<uint64_t>(m_chunk));
        if (m_top) {
            m_top_filled     = static_cast<SizeType>(m_top->max_ring);
            m_top_ring_elem  = Elem::kF32;
            m_top_ring_empty = false;
        }
        return;
    }
    const uint64_t pos_base =
        detail::check_fdmt_tree_history_header(in, m_hist_hash);
    const gpu_utils::ScopedDevice dev(m_device_id);
    m_device_work.wait();
    m_hist_pos_base = pos_base;
    if (m_direct && !m_direct->nonpacked_flag.empty()) {
        const int flag_val = 0;
        gpu_utils::check_gpu_call(
            cudaMemcpy(
                thrust::raw_pointer_cast(m_direct->nonpacked_flag.data()),
                &flag_val, sizeof(int), cudaMemcpyHostToDevice),
            "FDMT::load_history");
    }
    m_width_until.fill(0);
    if (!in.empty()) {
        m_width_until[5] = wide_reach();
    }
    const float* src = in.data() + detail::kFDMTHistHeader;
    auto& level0     = next_level0_history();
    if (!level0.empty()) {
        gpu_utils::check_gpu_call(
            cudaMemcpy(thrust::raw_pointer_cast(level0.data()), src,
                       level0.size() * sizeof(float), cudaMemcpyHostToDevice),
            "FDMT::load_history");
    }
    const float* tree = src + level0.size();
    const auto total  = m_plan.get_tree_history_size();
    if (m_fifo_size > 0) {
        gpu_utils::check_gpu_call(
            cudaMemcpy2D(thrust::raw_pointer_cast(next_tree_fifo().data()),
                         m_fifo_size * sizeof(float), tree,
                         total * sizeof(float), m_fifo_size * sizeof(float),
                         m_nbeams, cudaMemcpyHostToDevice),
            "FDMT::load_history");
    }
    if (m_ring_size > 0) {
        gpu_utils::check_gpu_call(
            cudaMemcpy2D(thrust::raw_pointer_cast(m_tree_ring_d.data()),
                         m_ring_size * sizeof(float), tree + m_fifo_size,
                         total * sizeof(float), m_ring_size * sizeof(float),
                         m_nbeams, cudaMemcpyHostToDevice),
            "FDMT::load_history");
    }
    m_chunk_pos                = 0;
    m_next_pos                 = 0;
    m_is_initialized           = false;
    m_direct_filled            = 0;
    m_direct_stale             = false;
    m_direct_nbits             = 0;
    m_direct_f32_until         = 0;
    m_direct_f32_dirty         = false;
    m_direct_f32_has_nonpacked = false;
    m_top_filled               = 0;
    m_top_ring_elem            = Elem::kF32;
    m_top_ring_empty           = true;
    m_top_stale                = false;
}

const float* FDMTCudaEngine::host_level_snapshot() const {
    if (!m_is_initialized) {
        throw std::logic_error(
            "FDMT (" DMT_GPU_NAME
            "): Stepper is not initialized. Call reset() first.");
    }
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

void FDMTCudaEngine::save_skew_history_d(float* dst,
                                         cudaStream_t stream) const {
    std::array<float, kSkewHistHeader> hdr{};
    detail::put16(hdr, 0, kSkewHistMagic, 1);
    detail::put16(hdr, 1, kSkewHistVersion, 1);
    detail::put16(hdr, 2, skew_layout_hash(), 4);
    detail::put16(hdr, 6, m_next_pos, 4);
    // Pageable source: returns once the header has been staged.
    gpu_utils::check_gpu_call(cudaMemcpyAsync(dst, hdr.data(), sizeof(hdr),
                                              cudaMemcpyHostToDevice, stream),
                              "FDMT::save_history");
    SizeType off = kSkewHistHeader;
    for (const auto& b : skew_hist_buffers()) {
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(dst + off, b.data, b.size * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
            "FDMT::save_history");
        off += b.size;
    }
}

uint64_t
FDMTCudaEngine::check_skew_history_header(std::span<const float> hdr) const {
    constexpr const char* kBadSkewHeader =
        "FDMT::load_history: not a skewed-window history";
    if (detail::get16(hdr, 0, 1, kBadSkewHeader) != kSkewHistMagic ||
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

void FDMTCudaEngine::load_skew_history_d(const float* src,
                                         cudaStream_t stream) {
    std::array<float, kSkewHistHeader> hdr{};
    gpu_utils::check_gpu_call(cudaMemcpyAsync(hdr.data(), src, sizeof(hdr),
                                              cudaMemcpyDeviceToHost, stream),
                              "FDMT::load_history");
    gpu_utils::check_gpu_call(cudaStreamSynchronize(stream),
                              "FDMT::load_history");
    const uint64_t pos = check_skew_history_header(hdr);
    SizeType off       = kSkewHistHeader;
    for (const auto& b : skew_hist_buffers()) {
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(b.data, src + off, b.size * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
            "FDMT::load_history");
        off += b.size;
    }
    m_chunk_pos = pos;
    m_next_pos  = pos;
    m_width_until.fill(0);
    m_width_until[5] = pos + wide_reach();
    m_is_initialized = false;
    m_direct_stale   = false;
    m_top_stale      = false;
    m_direct_filled  = static_cast<SizeType>(m_direct->window);
    if (!m_direct->nonpacked_flag.empty() && !m_direct->win_ring.empty()) {
        int* flag_p = thrust::raw_pointer_cast(m_direct->nonpacked_flag.data());
        gpu_utils::check_gpu_call(
            cudaMemsetAsync(flag_p, 0, sizeof(int), stream),
            "FDMT::load_history");
        const SizeType rn = m_direct->win_ring.size();
        const int blocks =
            static_cast<int>(std::min<SizeType>((rn + 255) / 256, 1024));
        kernel_scan_u16_ring<<<blocks, 256, 0, stream>>>(
            thrust::raw_pointer_cast(m_direct->win_ring.data()), rn, flag_p);
        gpu_utils::check_last_gpu_error("FDMT::load_history");
        m_direct_f32_dirty         = true;
        m_direct_f32_has_nonpacked = false;
        m_direct_f32_until = pos + static_cast<uint64_t>(m_direct->window) +
                             static_cast<uint64_t>(m_chunk);
    } else {
        m_direct_f32_dirty         = false;
        m_direct_f32_has_nonpacked = false;
        m_direct_f32_until         = 0;
    }
    if (m_top) {
        m_top_filled = static_cast<SizeType>(m_top->max_ring);
    }
}

void FDMTCudaEngine::save_history_d(float* dst, cudaStream_t stream) const {
    if (skew_history()) {
        save_skew_history_d(dst, stream);
        return;
    }
    if (history_state_size() == 0) {
        return;
    }
    std::array<float, detail::kFDMTHistHeader> hdr{};
    detail::write_fdmt_tree_history_header(hdr, m_hist_hash,
                                           m_hist_pos_base + m_next_pos);
    // Pageable source: returns once the header has been staged.
    gpu_utils::check_gpu_call(cudaMemcpyAsync(dst, hdr.data(), sizeof(hdr),
                                              cudaMemcpyHostToDevice, stream),
                              "FDMT::save_history");
    dst += detail::kFDMTHistHeader;
    rebuild_direct_history(stream);
    rebuild_top_history(stream);
    const auto& level0 = next_level0_history();
    if (!level0.empty()) {
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(dst, thrust::raw_pointer_cast(level0.data()),
                            level0.size() * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
            "FDMT::save_history");
    }
    float* tree      = dst + level0.size();
    const auto total = m_plan.get_tree_history_size();
    if (m_fifo_size > 0) {
        gpu_utils::check_gpu_call(
            cudaMemcpy2DAsync(tree, total * sizeof(float),
                              thrust::raw_pointer_cast(next_tree_fifo().data()),
                              m_fifo_size * sizeof(float),
                              m_fifo_size * sizeof(float), m_nbeams,
                              cudaMemcpyDeviceToDevice, stream),
            "FDMT::save_history");
    }
    for_each_ring_level([&](plans::FDMTCoordDPtrs coords, int count,
                            int max_delay) {
        const dim3 block(256);
        const dim3 grid((max_delay + 255) / 256, std::min(count, kMaxGridY),
                        m_nbeams);
        kernel_tree_ring_to_fifo<<<grid, block, 0, stream>>>(
            thrust::raw_pointer_cast(m_tree_ring_d.data()), tree, coords, count,
            static_cast<int64_t>(m_ring_size), static_cast<int64_t>(total),
            static_cast<int64_t>(m_fifo_size), m_next_pos);
    });
    gpu_utils::check_last_gpu_error("FDMT::save_history failed");
}

void FDMTCudaEngine::load_history_d(const float* src, cudaStream_t stream) {
    if (skew_history()) {
        load_skew_history_d(src, stream);
        return;
    }
    uint64_t pos_base = 0;
    if (history_state_size() != 0) {
        // The header is checked on the host before anything is replaced.
        std::array<float, detail::kFDMTHistHeader> hdr{};
        gpu_utils::check_gpu_call(cudaMemcpyAsync(hdr.data(), src, sizeof(hdr),
                                                  cudaMemcpyDeviceToHost,
                                                  stream),
                                  "FDMT::load_history");
        gpu_utils::check_gpu_call(cudaStreamSynchronize(stream),
                                  "FDMT::load_history");
        pos_base = detail::check_fdmt_tree_history_header(hdr, m_hist_hash);
        src += detail::kFDMTHistHeader;
    }
    m_hist_pos_base = pos_base;
    if (m_direct && !m_direct->nonpacked_flag.empty()) {
        gpu_utils::check_gpu_call(
            cudaMemsetAsync(
                thrust::raw_pointer_cast(m_direct->nonpacked_flag.data()), 0,
                sizeof(int), stream),
            "FDMT::load_history");
    }
    m_width_until.fill(0);
    if (history_state_size() != 0) {
        m_width_until[5] = wide_reach();
    }
    auto& level0 = next_level0_history();
    if (!level0.empty()) {
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(thrust::raw_pointer_cast(level0.data()), src,
                            level0.size() * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
            "FDMT::load_history");
    }
    const float* tree = src + level0.size();
    const auto total  = m_plan.get_tree_history_size();
    const auto copy   = [&](float* dst, SizeType pitch, SizeType from,
                            SizeType width) {
        if (width > 0) {
            gpu_utils::check_gpu_call(
                cudaMemcpy2DAsync(dst, pitch * sizeof(float), tree + from,
                                  total * sizeof(float), width * sizeof(float),
                                  m_nbeams, cudaMemcpyDeviceToDevice, stream),
                "FDMT::load_history");
        }
    };
    if (!m_tree_fifo_d[0].empty() || !m_tree_ring_d.empty()) {
        copy(thrust::raw_pointer_cast(next_tree_fifo().data()), m_fifo_size, 0,
             m_fifo_size);
        copy(thrust::raw_pointer_cast(m_tree_ring_d.data()), m_ring_size,
             m_fifo_size, m_ring_size);
    }
    m_chunk_pos      = 0;
    m_next_pos       = 0;
    m_is_initialized = false;
    // The loaded format holds no input window: execute() runs the tree
    // (from the loaded histories) until the window has refilled.
    m_direct_filled            = 0;
    m_direct_stale             = false;
    m_direct_nbits             = 0;
    m_direct_f32_until         = 0;
    m_direct_f32_dirty         = false;
    m_direct_f32_has_nonpacked = false;
    m_top_filled               = 0;
    m_top_ring_elem            = Elem::kF32;
    m_top_ring_empty           = true;
    m_top_stale                = false;
}

template <typename F> void FDMTCudaEngine::for_each_ring_level(F&& f) const {
    if (m_tree_ring_d.empty()) {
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
    if (count == 0 || max_delay == 0) {
        return;
    }
    auto coords = m_plan_d.coordinates_sum.get_raw_ptrs();
    coords.update_offsets(m_coords_sum_offsets[first]);
    f(coords, count, max_delay);
}

} // namespace dmt::algorithms::detail::fdmt_cuda
