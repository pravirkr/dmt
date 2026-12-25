#include "dmt/algorithms/ddmt.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <thrust/device_vector.h>

#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/ddmt_history.hpp"
#include "dmt/ddmt_kernel.cuh"
#include "dmt/engines.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_utils.cuh"
#include "dmt/host_staging.cuh"
#include "dmt/logging.hpp"
#include "dmt/sdmt_kernel.cuh"

namespace dmt::algorithms {

namespace {

using ddmt_gpu::DDMTAcc;
using ddmt_gpu::DDMTSegments;
using ddmt_gpu::TileCfg;
using ddmt_gpu::TileShape;
using gpu_host::PinnedBuffer;

// Default input samples per host-path chunk; bounds pinned/device staging
// for very large inputs and lets H2D copy / kernel / D2H copy of
// consecutive chunks overlap. Same order of magnitude as dedisp's gulp.
constexpr SizeType kDefaultGulpSamples = 65536;
// Smallest automatic chunk when not constrained by max_memory_bytes.
constexpr SizeType kMinAutoChunk = 16384;
// Host slab cap (bytes) when streaming delay/offset tables to the GPU.
constexpr SizeType kUploadSlabBytes = SizeType{4} << 20;

// Tiled-kernel configurations (see TileCfg). "Wide" tiles 64 DM trials per
// block, "narrow" 16; both cover 256 output samples. Chosen once per engine
// from the plan's delay spread and the device's shared memory (select_cfg).
using FloatWide    = TileCfg<32, 4, 4, 16, 8>;
using FloatNarrow  = TileCfg<32, 4, 4, 4, 8>;
using ByteWide     = TileCfg<32, 8, 2, 8, 16, 2>;
using ByteNarrow   = TileCfg<32, 4, 2, 4, 16>;
using Word16Wide   = TileCfg<32, 4, 2, 16, 8>;
using Word16Narrow = TileCfg<32, 4, 2, 4, 8>;

template <unsigned NBITS, bool kWide> struct CfgFor;
template <> struct CfgFor<32, true> {
    using type = FloatWide;
};
template <> struct CfgFor<32, false> {
    using type = FloatNarrow;
};
template <> struct CfgFor<16, true> {
    using type = Word16Wide;
};
template <> struct CfgFor<16, false> {
    using type = Word16Narrow;
};
template <unsigned NBITS> struct CfgFor<NBITS, true> {
    using type = ByteWide;
};
template <unsigned NBITS> struct CfgFor<NBITS, false> {
    using type = ByteNarrow;
};

enum class KernelKind : uint8_t { kWide, kNarrow, kBitSlice, kDirect, kShared };

// SDMT kernel shapes (sdmt_gpu::sdmt_kernel<NBITS, TY, DPT, SPW>): TY warps
// of DPT trials each, 32 * SPW output samples per block.
template <int TY_, int DPT_, int SPW_> struct SdmtCfg {
    static constexpr int kTY  = TY_;
    static constexpr int kDPT = DPT_;
    static constexpr int kSPW = SPW_;
    static constexpr int kTDM = TY_ * DPT_;
    static constexpr int kBT  = 32 * SPW_;
};
using SdmtCfgs =
    std::tuple<SdmtCfg<8, 16, 8>, SdmtCfg<8, 16, 4>, SdmtCfg<8, 8, 4>>;
inline constexpr int kNumSdmtCfgs = std::tuple_size_v<SdmtCfgs>;

/// Calls f.template operator()<Cfg>() for SDMT configuration @p i.
template <int I = 0, typename F> void with_sdmt_cfg(int i, F&& f) {
    if constexpr (I < kNumSdmtCfgs) {
        if (i == I) {
            f.template operator()<std::tuple_element_t<I, SdmtCfgs>>();
            return;
        }
        with_sdmt_cfg<I + 1>(i, std::forward<F>(f));
    }
}

/// Grow-only raw device byte buffer (exact reserve to avoid 2x over-alloc).
class DeviceBytes {
public:
    void release() { thrust::device_vector<uint8_t>().swap(m_buf); }
    void reserve(SizeType n) {
        if (n > m_buf.capacity()) {
            release();
            m_buf.reserve(n);
        }
        if (n > m_buf.size()) {
            m_buf.resize(n);
        }
    }
    [[nodiscard]] uint8_t* data() noexcept {
        return thrust::raw_pointer_cast(m_buf.data());
    }
    [[nodiscard]] const uint8_t* data() const noexcept {
        return thrust::raw_pointer_cast(m_buf.data());
    }
    [[nodiscard]] SizeType bytes() const noexcept { return m_buf.capacity(); }

private:
    thrust::device_vector<uint8_t> m_buf;
};

cudaStream_t to_cuda(Stream stream) {
    return static_cast<cudaStream_t>(stream.native);
}

using bit_pack_utils::is_packed_width;
using bit_pack_utils::row_bytes_for;

template <typename F>
void dispatch_nbits(SizeType nbits, const char* tag, F&& f) {
    bit_pack_utils::dispatch_nbits(nbits, std::forward<F>(f), tag);
}

struct StreamDrainGuard {
    cudaStream_t s1{nullptr};
    cudaStream_t s2{nullptr};
    cudaStream_t s3{nullptr};
    bool active{true};
    ~StreamDrainGuard() noexcept {
        if (!active) {
            return;
        }
        for (auto* s : {s1, s2, s3}) {
            if (s != nullptr) {
                cudaStreamSynchronize(s);
            }
        }
    }
};

class DDMTCudaEngine final : public detail::DDMTEngine {
public:
    DDMTCudaEngine(const plans::DDMTPlan& plan,
                   const detail::DDMTEngineConfig& cfg,
                   bool shared_sums)
        : m_plan(plan),
          m_device_id(cfg.exec.device),
          m_nbeams(cfg.nbeams),
          m_max_memory_bytes(cfg.max_memory_bytes),
          m_shared_sums(shared_sums),
          m_force_shared_sums(cfg.force_shared_sums),
          m_estimate_only(cfg.defer_allocation) {
        init();
    }

    ~DDMTCudaEngine() override { destroy_streams(); }
    DDMTCudaEngine(const DDMTCudaEngine&)            = delete;
    DDMTCudaEngine& operator=(const DDMTCudaEngine&) = delete;
    DDMTCudaEngine(DDMTCudaEngine&&)                 = delete;
    DDMTCudaEngine& operator=(DDMTCudaEngine&&)      = delete;

    // ---- Streaming state -------------------------------------------------

    [[nodiscard]] SizeType
    get_output_nsamps(SizeType input_nsamps) const noexcept override {
        const auto total = m_history_len + input_nsamps;
        return total > m_max_delay ? total - m_max_delay : 0;
    }

    void reset_history() noexcept override {
        m_history_len = 0;
        if (m_estimate_only || m_hist_bytes_per_buf == 0) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        if (m_exec_stream != nullptr && m_hist_ready != nullptr) {
            cudaStreamWaitEvent(m_exec_stream, m_hist_ready, 0);
            cudaMemsetAsync(m_hist.data(), 0, m_hist_bytes_per_buf,
                            m_exec_stream);
            cudaEventRecord(m_hist_ready, m_exec_stream);
        }
    }

    [[nodiscard]] SizeType history_state_size() const noexcept override {
        const auto rows = m_nbeams * m_plan.get_nchans();
        if (m_plan.get_nbits() == 32) {
            return detail::kDDMTHistHeaderFloats + (rows * m_max_delay);
        }
        return detail::kDDMTHistHeaderBytes + (rows * m_hist_row_bytes);
    }

    void set_gulp_size(SizeType gulp_size) override {
        m_gulp_is_default = gulp_size == 0;
        m_gulp            = m_gulp_is_default ? kDefaultGulpSamples : gulp_size;
    }
    [[nodiscard]] SizeType get_gulp_size() const noexcept override {
        return m_gulp;
    }

    [[nodiscard]] DDMTMemoryUsage memory_usage() const noexcept override {
        return m_estimate_only ? m_planned : held();
    }

    [[nodiscard]] std::string selected_path() const override {
        switch (m_kind) {
        case KernelKind::kWide:
            return "tiled_wide";
        case KernelKind::kNarrow:
            return "tiled_narrow";
        case KernelKind::kBitSlice:
            return "tiled_bitslice";
        case KernelKind::kShared:
            return "shared_sums";
        case KernelKind::kDirect:
            return "direct";
        }
        return "direct";
    }

    [[nodiscard]] DDMTMemoryEstimate estimate(SizeType nsamps) override {
        DDMTMemoryEstimate e{.usage = memory_usage()};
        const auto nbits = m_plan.get_nbits();
        dispatch_nbits(nbits, tag(), [&]<unsigned NBITS>() {
            const auto c   = host_caps<NBITS>(nsamps, 0);
            e.host_staging = 2 * (c.in + c.out);
            e.host_pinned  = 2 * (c.in + c.out);
            if constexpr (NBITS != 32) {
                const auto t =
                    host_caps<NBITS>(nsamps, bit_pack_utils::packed_row_bytes(
                                                 m_plan.get_nchans(), NBITS));
                e.time_major_staging        = 2 * (t.in + t.out + t.cm);
                e.time_major_pinned         = 2 * (t.in + t.out);
                e.device_time_major_staging = tm_scratch_bytes(nsamps);
            }
        });
        if (const auto h = held(); h.total() + h.pinned != 0) {
            throw std::logic_error(fmt::format(
                "{} (" DMT_GPU_NAME "): an estimate-only engine allocated "
                "memory",
                name()));
        }
        return e;
    }

    // ---- History snapshots -----------------------------------------------

    template <typename T> void save_history_host_impl(std::span<T> out) const {
        constexpr SizeType kHdr = std::is_same_v<T, float>
                                      ? detail::kDDMTHistHeaderFloats
                                      : detail::kDDMTHistHeaderBytes;
        check_size(out.size(), history_state_size(), "save_history");
        detail::write_ddmt_history_header(out.first(kHdr), m_hist_hash,
                                          m_history_len, m_hist_row_bytes);
        const SizeType payload = out.size() - kHdr;
        if (payload == 0) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        gpu_utils::check_gpu_call(
            cudaStreamWaitEvent(m_dtoh_stream, m_hist_ready, 0));
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(out.data() + kHdr, m_hist.data(),
                            payload * sizeof(T), cudaMemcpyDeviceToHost,
                            m_dtoh_stream),
            fmt::format("{}::save_history D2H copy failed", name()));
        gpu_utils::check_gpu_call(cudaStreamSynchronize(m_dtoh_stream));
    }
    template <typename T> void load_history_host_impl(std::span<const T> in) {
        constexpr SizeType kHdr = std::is_same_v<T, float>
                                      ? detail::kDDMTHistHeaderFloats
                                      : detail::kDDMTHistHeaderBytes;
        check_size(in.size(), history_state_size(), "load_history");
        const SizeType loaded_len = detail::check_ddmt_history_header(
            in.first(kHdr), m_hist_hash, m_max_delay, m_hist_row_bytes, name());
        const SizeType payload = in.size() - kHdr;
        load_history_bytes(reinterpret_cast<const uint8_t*>(in.data() + kHdr),
                           payload * sizeof(T), loaded_len,
                           cudaMemcpyHostToDevice, m_htod_stream);
        gpu_utils::check_gpu_call(cudaStreamSynchronize(m_htod_stream));
    }
    template <typename T>
    void save_history_device_impl(DeviceSpan<T> d_out, Stream stream) const {
        constexpr SizeType kHdr = std::is_same_v<T, float>
                                      ? detail::kDDMTHistHeaderFloats
                                      : detail::kDDMTHistHeaderBytes;
        check_size(d_out.size(), history_state_size(), "save_history");
        std::array<T, kHdr> hdr{};
        detail::write_ddmt_history_header(hdr, m_hist_hash, m_history_len,
                                          m_hist_row_bytes);
        const auto s = to_cuda(stream);
        const gpu_utils::ScopedDevice dev(m_device_id);
        gpu_utils::check_gpu_call(cudaStreamWaitEvent(s, m_hist_ready, 0));
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(d_out.data(), hdr.data(), sizeof(hdr),
                            cudaMemcpyHostToDevice, s),
            fmt::format("{}::save_history header copy failed", name()));
        const SizeType payload = d_out.size() - kHdr;
        if (payload > 0) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(d_out.data() + kHdr, m_hist.data(),
                                payload * sizeof(T), cudaMemcpyDeviceToDevice,
                                s),
                fmt::format("{}::save_history D2D copy failed", name()));
        }
        gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, s));
    }
    template <typename T>
    void load_history_device_impl(DeviceSpan<const T> d_in, Stream stream) {
        constexpr SizeType kHdr = std::is_same_v<T, float>
                                      ? detail::kDDMTHistHeaderFloats
                                      : detail::kDDMTHistHeaderBytes;
        check_size(d_in.size(), history_state_size(), "load_history");
        const auto s = to_cuda(stream);
        const gpu_utils::ScopedDevice dev(m_device_id);
        // The snapshot may still be being written by a save on another stream.
        gpu_utils::check_gpu_call(cudaStreamWaitEvent(s, m_hist_ready, 0));
        std::array<T, kHdr> hdr{};
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(hdr.data(), d_in.data(), sizeof(hdr),
                            cudaMemcpyDeviceToHost, s),
            fmt::format("{}::load_history header copy failed", name()));
        gpu_utils::check_gpu_call(cudaStreamSynchronize(s));
        const SizeType loaded_len = detail::check_ddmt_history_header(
            hdr, m_hist_hash, m_max_delay, m_hist_row_bytes, name());
        const SizeType payload = d_in.size() - kHdr;
        load_history_bytes(reinterpret_cast<const uint8_t*>(d_in.data() + kHdr),
                           payload * sizeof(T), loaded_len,
                           cudaMemcpyDeviceToDevice, s);
    }

    void save_history(std::span<float> out) const override {
        check_float("save_history(float)");
        save_history_host_impl(out);
    }
    void save_history(std::span<uint8_t> out) const override {
        check_packed("save_history(uint8_t)");
        save_history_host_impl(out);
    }
    void load_history(std::span<const float> in) override {
        check_float("load_history(float)");
        load_history_host_impl(in);
    }
    void load_history(std::span<const uint8_t> in) override {
        check_packed("load_history(uint8_t)");
        load_history_host_impl(in);
    }
    void save_history(DeviceSpan<float> d_out, Stream stream) const override {
        check_float("save_history(device float)");
        save_history_device_impl(d_out, stream);
    }
    void save_history(DeviceSpan<uint8_t> d_out, Stream stream) const override {
        check_packed("save_history(device uint8_t)");
        save_history_device_impl(d_out, stream);
    }
    void load_history(DeviceSpan<const float> d_in, Stream stream) override {
        check_float("load_history(device float)");
        load_history_device_impl(d_in, stream);
    }
    void load_history(DeviceSpan<const uint8_t> d_in, Stream stream) override {
        check_packed("load_history(device uint8_t)");
        load_history_device_impl(d_in, stream);
    }

    // ---- Execute: device memory ------------------------------------------

    void execute(DeviceSpan<const float> d_waterfall,
                 DeviceSpan<float> d_dmt,
                 Stream stream) override {
        check_float("execute(device float)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto rows = m_nbeams * m_plan.get_nchans();
        if (rows == 0 || d_waterfall.size() % rows != 0) {
            throw std::invalid_argument(
                fmt::format("{}: waterfall size {} is not a multiple of "
                            "nbeams * nchans = {}",
                            name(), d_waterfall.size(), rows));
        }
        const auto nsamps = d_waterfall.size() / rows;
        check_size(d_dmt.size(), out_size(nsamps), "execute (output)");
        check_int32_extents(nsamps, "execute(device float)");
        const auto s = to_cuda(stream);
        core<32>(reinterpret_cast<const uint8_t*>(d_waterfall.data()),
                 nsamps * sizeof(float), nsamps, d_dmt.data(), s);
    }

    void execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                 SizeType nsamps,
                 DeviceSpan<int32_t> d_dmt,
                 Stream stream) override {
        check_packed("execute(device packed)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto nbits     = m_plan.get_nbits();
        const auto rows      = m_nbeams * m_plan.get_nchans();
        const auto row_bytes = bit_pack_utils::packed_row_bytes(nsamps, nbits);
        check_size(d_waterfall_packed.size(), rows * row_bytes,
                   "execute (packed input bytes)");
        check_size(d_dmt.size(), out_size(nsamps), "execute (output)");
        check_int32_extents(nsamps, "execute(device packed)");
        const auto s = to_cuda(stream);
        dispatch_nbits(nbits, tag(), [&]<unsigned NBITS>() {
            if constexpr (NBITS != 32) {
                core<NBITS>(d_waterfall_packed.data(), row_bytes, nsamps,
                            d_dmt.data(), s);
            }
        });
    }

    void execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                            SizeType nsamps,
                            DeviceSpan<int32_t> d_dmt,
                            Stream stream) override {
        check_packed("execute_time_major(device)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto nbits      = m_plan.get_nbits();
        const auto nchans     = m_plan.get_nchans();
        const auto samp_bytes = bit_pack_utils::packed_row_bytes(nchans, nbits);
        check_size(d_filterbank_packed.size(), m_nbeams * nsamps * samp_bytes,
                   "execute_time_major (input bytes)");
        check_size(d_dmt.size(), out_size(nsamps),
                   "execute_time_major (output)");
        check_int32_extents(nsamps, "execute_time_major(device)");
        const auto s         = to_cuda(stream);
        const auto row_bytes = bit_pack_utils::packed_row_bytes(nsamps, nbits);
        const auto b_slab    = tm_slab_beams(nsamps);
        const auto need      = tm_scratch_bytes(nsamps);
        if (need > m_tm_scratch.bytes()) {
            const auto fixed = held().plan + held().history;
            // Wait for any previous async user of m_tm_scratch before freeing
            // and reallocating it from the host.
            gpu_utils::check_gpu_call(cudaEventSynchronize(m_hist_ready));
            if (m_max_memory_bytes > 0) {
                SizeType host_dev = 0;
                for (int i = 0; i < 2; ++i) {
                    host_dev += m_d_in[i].bytes() + m_d_out[i].bytes() +
                                m_d_cm[i].bytes();
                }
                if (fixed + need + host_dev > m_max_memory_bytes) {
                    for (int i = 0; i < 2; ++i) {
                        m_d_in[i].release();
                        m_d_out[i].release();
                        m_d_cm[i].release();
                    }
                }
            }
            m_tm_scratch.release();
            const auto mem_before = gpu_utils::device_memory_info();
            gpu_utils::check_free_memory(tag(), need, mem_before,
                                         gpu_utils::kAdviceBudget);
            m_tm_scratch.reserve(need);
        }
        // Order this call after any previous user of m_tm_scratch / history.
        gpu_utils::check_gpu_call(cudaStreamWaitEvent(s, m_hist_ready, 0));
        const SizeType start_len = m_history_len;
        const SizeType n_out     = get_output_nsamps(nsamps);
        dispatch_nbits(nbits, tag(), [&]<unsigned NBITS>() {
            if constexpr (NBITS != 32) {
                for (SizeType b0 = 0; b0 < m_nbeams; b0 += b_slab) {
                    const SizeType nb = std::min(b_slab, m_nbeams - b0);
                    launch_transpose<NBITS>(
                        d_filterbank_packed.data() + (b0 * nsamps * samp_bytes),
                        samp_bytes, nsamps * samp_bytes, nsamps, nb,
                        m_tm_scratch.data(), row_bytes, s);
                    core_beams<NBITS>(b0, nb, start_len, m_tm_scratch.data(),
                                      row_bytes, nsamps,
                                      d_dmt.data() + (b0 * m_ndm * n_out), s);
                }
            }
        });
        gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, s));
        if (nsamps > 0) {
            m_history_len = std::min(start_len + nsamps, m_max_delay);
        }
    }

    // ---- Execute: host memory --------------------------------------------

    void execute(std::span<const float> waterfall,
                 std::span<float> dmt) override {
        check_float("execute(float)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto nchans = m_plan.get_nchans();
        const auto rows   = m_nbeams * nchans;
        if (rows == 0 || waterfall.size() % rows != 0) {
            throw std::invalid_argument(
                fmt::format("{}: waterfall size {} is not a multiple of "
                            "nbeams * nchans = {}",
                            name(), waterfall.size(), rows));
        }
        const auto nsamps = waterfall.size() / rows;
        check_size(dmt.size(), out_size(nsamps), "execute (output)");
        run_host<32>(nsamps, dmt.data(),
                     [&](SizeType beam0, SizeType nb, SizeType n0, SizeType n1,
                         uint8_t* h_dst, SizeType& bytes) {
                         const auto cnt   = n1 - n0;
                         const auto nrows = nb * nchans;
                         bytes            = nrows * cnt * sizeof(float);
                         auto* dst        = reinterpret_cast<float*>(h_dst);
                         const auto row0  = beam0 * nchans;
                         for (SizeType r = 0; r < nrows; ++r) {
                             std::memcpy(dst + (r * cnt),
                                         &waterfall[((row0 + r) * nsamps) + n0],
                                         cnt * sizeof(float));
                         }
                         return cnt * sizeof(float);
                     });
    }

    void execute(std::span<const uint8_t> waterfall_packed,
                 SizeType nsamps,
                 std::span<int32_t> dmt) override {
        check_packed("execute(packed)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto nbits     = m_plan.get_nbits();
        const auto nchans    = m_plan.get_nchans();
        const auto rows      = m_nbeams * nchans;
        const auto row_bytes = bit_pack_utils::packed_row_bytes(nsamps, nbits);
        check_size(waterfall_packed.size(), rows * row_bytes,
                   "execute (packed input bytes)");
        check_size(dmt.size(), out_size(nsamps), "execute (output)");
        dispatch_nbits(nbits, tag(), [&]<unsigned NBITS>() {
            if constexpr (NBITS != 32) {
                // Chunk starts are multiples of 8 samples, so byte-aligned.
                run_host<NBITS>(
                    nsamps, dmt.data(),
                    [&](SizeType beam0, SizeType nb, SizeType n0, SizeType n1,
                        uint8_t* h_dst, SizeType& bytes) {
                        const auto b0 =
                            bit_pack_utils::packed_row_bytes(n0, NBITS);
                        const auto b1 =
                            bit_pack_utils::packed_row_bytes(n1, NBITS);
                        const auto cnt   = b1 - b0;
                        const auto nrows = nb * nchans;
                        bytes            = nrows * cnt;
                        const auto row0  = beam0 * nchans;
                        for (SizeType r = 0; r < nrows; ++r) {
                            std::memcpy(
                                h_dst + (r * cnt),
                                &waterfall_packed[((row0 + r) * row_bytes) +
                                                  b0],
                                cnt);
                        }
                        return cnt;
                    });
            }
        });
    }

    void execute_time_major(std::span<const uint8_t> filterbank_packed,
                            SizeType nsamps,
                            std::span<int32_t> dmt) override {
        check_packed("execute_time_major");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto nbits      = m_plan.get_nbits();
        const auto nchans     = m_plan.get_nchans();
        const auto samp_bytes = bit_pack_utils::packed_row_bytes(nchans, nbits);
        check_size(filterbank_packed.size(), m_nbeams * nsamps * samp_bytes,
                   "execute_time_major (input bytes)");
        check_size(dmt.size(), out_size(nsamps), "execute_time_major (output)");
        dispatch_nbits(nbits, tag(), [&]<unsigned NBITS>() {
            if constexpr (NBITS != 32) {
                run_host<NBITS>(
                    nsamps, dmt.data(),
                    [&](SizeType beam0, SizeType nb, SizeType n0, SizeType n1,
                        uint8_t* h_dst, SizeType& bytes) {
                        const auto cnt = (n1 - n0) * samp_bytes;
                        bytes          = nb * cnt;
                        for (SizeType bi = 0; bi < nb; ++bi) {
                            std::memcpy(
                                h_dst + (bi * cnt),
                                &filterbank_packed[((beam0 + bi) * nsamps *
                                                    samp_bytes) +
                                                   (n0 * samp_bytes)],
                                cnt);
                        }
                        // Time-major chunk: transposed on the device.
                        return SizeType{0};
                    },
                    samp_bytes);
            }
        });
    }

    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        return m_plan.get_container().nchans * m_hist_row_bytes;
    }
    [[nodiscard]] detail::BeamScalars
    default_beam_scalars() const noexcept override {
        return {};
    }
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override {
        return m_hist_hash;
    }
    [[nodiscard]] Stream beam_host_stream() noexcept override {
        return Stream{m_exec_stream};
    }
    void validate_beam_scalars(const detail::BeamScalars& sc) const override {
        if (sc.words[0] > static_cast<uint64_t>(m_max_delay)) {
            throw std::invalid_argument(fmt::format(
                "{}::load_beam_state: invalid history length {} (max {})",
                name(), sc.words[0], m_max_delay));
        }
    }
    void import_beam_state(const void* src,
                           const detail::BeamScalars& sc,
                           Stream s_in) override {
        const SizeType bytes = beam_state_bytes();
        const auto s         = static_cast<cudaStream_t>(s_in.native);
        if (bytes > 0) {
            const gpu_utils::ScopedDevice dev(m_device_id);
            if (m_hist_ready != nullptr) {
                gpu_utils::check_gpu_call(
                    cudaStreamWaitEvent(s, m_hist_ready, 0));
            }
            gpu_utils::check_gpu_call(cudaMemcpyAsync(
                m_hist.data(), src, bytes, cudaMemcpyDeviceToDevice, s));
            if (m_hist_ready != nullptr) {
                gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, s));
            }
        }
        m_history_len = static_cast<SizeType>(sc.words[0]);
    }
    void export_beam_state(void* dst,
                           detail::BeamScalars& sc,
                           Stream s_in) const override {
        const SizeType bytes = beam_state_bytes();
        const auto s         = static_cast<cudaStream_t>(s_in.native);
        if (bytes > 0) {
            const gpu_utils::ScopedDevice dev(m_device_id);
            if (m_hist_ready != nullptr) {
                gpu_utils::check_gpu_call(
                    cudaStreamWaitEvent(s, m_hist_ready, 0));
            }
            gpu_utils::check_gpu_call(cudaMemcpyAsync(
                dst, m_hist.data(), bytes, cudaMemcpyDeviceToDevice, s));
            if (m_hist_ready != nullptr) {
                gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, s));
            }
        }
        sc          = {};
        sc.words[0] = static_cast<uint64_t>(m_history_len);
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return detail::kGPUBackend;
    }

private:
    [[nodiscard]] const char* name() const noexcept {
        return m_shared_sums ? "SDMT" : "DDMT";
    }
    [[nodiscard]] const char* tag() const noexcept {
        return m_shared_sums ? "SDMT (" DMT_GPU_NAME ")"
                             : "DDMT (" DMT_GPU_NAME ")";
    }

    const plans::DDMTPlan& m_plan; // owned by the DDMT facade
    int m_device_id;
    SizeType m_nbeams;
    SizeType m_max_memory_bytes{kDDMTDefaultMaxMemory};
    bool m_shared_sums;       // SDMT: use the shared-sum kernel when it pays
    bool m_force_shared_sums; // SDMT: use shared-sum kernel whenever it fits
    // Estimate-only: plan tables and history are sized into m_planned,
    // never uploaded.
    bool m_estimate_only;
    /// The chosen kernel's shared-memory opt-in (run by init() outside
    /// estimates).
    std::function<void()> m_kernel_setup;
    DDMTMemoryUsage m_planned{};
    SizeType m_max_delay{0};
    SizeType m_ndm{0};
    SizeType m_gulp{kDefaultGulpSamples};
    bool m_gulp_is_default{true};
    uint64_t m_hist_hash{0};

    // DM sort order (empty on device when dm_arr is already sorted).
    std::vector<SizeType> m_order;
    bool m_is_sorted{true};
    thrust::device_vector<int> m_order_d;

    // Plan tables on the device.
    thrust::device_vector<int> m_delay_d;  // (ndm, nchans), direct kernel
    thrust::device_vector<int> m_active_d; // active (unmasked) channels
    int m_nact{0};
    KernelKind m_kind{KernelKind::kDirect};
    int m_spread{0};
    int m_tiled_tdm{0};
    int m_tiled_ch{0};
    thrust::device_vector<int16_t> m_offs_d; // [tile][active][TDM]
    thrust::device_vector<int> m_base_d;     // [tile][active]
    // SDMT programs (sdmt_gpu_plan.hpp).
    int m_sdmt_cfg{0};
    int m_sdmt_max_nodes{0};
    SizeType m_sdmt_smem{0};
    thrust::device_vector<int> m_sdmt_tile_sub_d;
    thrust::device_vector<sdmt_gpu::SubProg> m_sdmt_subs_d;
    thrust::device_vector<sdmt_gpu::Window> m_sdmt_wins_d;
    thrust::device_vector<sdmt_gpu::Node> m_sdmt_nodes_d;
    thrust::device_vector<int> m_sdmt_trials_d;

    // Retained history: single linear buffer (m_history_len samples per row,
    // row stride m_hist_row_bytes), updated in-place. m_hist_ready marks the
    // latest update.
    DeviceBytes m_hist;
    SizeType m_hist_bytes_per_buf{0};
    SizeType m_hist_row_bytes{0};
    SizeType m_history_len{0};
    cudaEvent_t m_hist_ready{nullptr};

    DeviceBytes m_tm_scratch;

    // Host-path pipeline (double-buffered slabs of up to 64 MiB, at least 1
    // beam, outside max_memory_bytes).
    cudaStream_t m_htod_stream = nullptr;
    cudaStream_t m_exec_stream = nullptr;
    cudaStream_t m_dtoh_stream = nullptr;
    cudaEvent_t m_htod_done[2] = {nullptr, nullptr};
    cudaEvent_t m_exec_done[2] = {nullptr, nullptr};
    cudaEvent_t m_dtoh_done[2] = {nullptr, nullptr};
    PinnedBuffer<uint8_t> m_h_in[2];
    PinnedBuffer<uint8_t> m_h_out[2];
    DeviceBytes m_d_in[2];
    DeviceBytes m_d_cm[2]; // channel-major staging for time-major input
    DeviceBytes m_d_out[2];

    [[nodiscard]] const int* order_d_ptr() const noexcept {
        return m_order_d.empty() ? nullptr
                                 : thrust::raw_pointer_cast(m_order_d.data());
    }

    // Memory the device buffers hold now.
    [[nodiscard]] DDMTMemoryUsage held() const noexcept {
        DDMTMemoryUsage u{
            .plan =
                (m_delay_d.capacity() + m_active_d.capacity() +
                 m_base_d.capacity() + m_order_d.capacity() +
                 m_sdmt_tile_sub_d.capacity() + m_sdmt_trials_d.capacity()) *
                    sizeof(int) +
                (m_offs_d.capacity() * sizeof(int16_t)) +
                (m_sdmt_subs_d.capacity() * sizeof(sdmt_gpu::SubProg)) +
                (m_sdmt_wins_d.capacity() * sizeof(sdmt_gpu::Window)) +
                (m_sdmt_nodes_d.capacity() * sizeof(sdmt_gpu::Node)),
            .history = m_hist.bytes(),
            .staging = m_tm_scratch.bytes(),
            .pinned  = 0};
        for (int i = 0; i < 2; ++i) {
            u.staging +=
                m_d_in[i].bytes() + m_d_cm[i].bytes() + m_d_out[i].bytes();
            u.pinned += m_h_in[i].capacity() + m_h_out[i].capacity();
        }
        return u;
    }

    // Beam slab for device-memory time-major calls: caps scratch to fit
    // max_memory_bytes (and <=128 MiB when unlimited, minimum 1 beam).
    [[nodiscard]] SizeType tm_slab_beams(SizeType nsamps) const noexcept {
        const SizeType beam_bytes =
            m_plan.get_nchans() *
            bit_pack_utils::packed_row_bytes(nsamps, m_plan.get_nbits());
        if (beam_bytes == 0 || m_nbeams <= 1) {
            return m_nbeams;
        }
        constexpr SizeType kUnlimTmTarget = SizeType{128} << 20U;
        const auto u                      = memory_usage();
        const SizeType fixed              = u.plan + u.history;
        const SizeType avail =
            m_max_memory_bytes == 0
                ? kUnlimTmTarget
                : (fixed < m_max_memory_bytes ? m_max_memory_bytes - fixed
                                              : SizeType{0});
        return std::clamp<SizeType>(
            std::min(avail, kUnlimTmTarget) / beam_bytes, 1, m_nbeams);
    }

    // Device scratch of a device-memory time-major call.
    [[nodiscard]] SizeType tm_scratch_bytes(SizeType nsamps) const noexcept {
        return tm_slab_beams(nsamps) * m_plan.get_nchans() *
               bit_pack_utils::packed_row_bytes(nsamps, m_plan.get_nbits());
    }

    // Host-path chunk, beam slab, and per-buffer bytes of a call of nsamps
    // samples (samp_bytes > 0: time-major input).
    static constexpr SizeType kMaxHostSlabBytes = SizeType{64} << 20;
    struct HostCaps {
        SizeType chunk{};
        SizeType nb_slab{1}; // beams staged together per chunk
        SizeType in{};       // pinned and device input (nb_slab beams)
        SizeType out{};      // pinned and device output (nb_slab beams)
        SizeType cm{};       // device channel-major copy (time-major)
    };
    template <unsigned NBITS>
    [[nodiscard]] HostCaps host_caps_for(SizeType nsamps,
                                         SizeType chunk,
                                         SizeType nb_slab,
                                         SizeType samp_bytes) const noexcept {
        const auto nchans = m_plan.get_nchans();
        HostCaps c;
        c.chunk           = chunk;
        c.nb_slab         = nb_slab;
        const auto n      = std::min(c.chunk, nsamps);
        const auto cm_row = row_bytes_for(n, NBITS);
        c.in  = nb_slab * (samp_bytes > 0 ? n * samp_bytes : nchans * cm_row);
        c.out = nb_slab * m_ndm * n * sizeof(DDMTAcc<NBITS>);
        c.cm  = nb_slab * (samp_bytes > 0 ? nchans * cm_row : 0);
        return c;
    }
    template <unsigned NBITS>
    [[nodiscard]] HostCaps host_caps(SizeType nsamps,
                                     SizeType samp_bytes) const {
        if (nsamps == 0) {
            return HostCaps{
                .chunk = 8, .nb_slab = 1, .in = 0, .out = 0, .cm = 0};
        }
        auto gulp = m_gulp;
        if (m_gulp_is_default) {
            gulp =
                std::clamp<SizeType>((nsamps + 2) / 3, kMinAutoChunk, m_gulp);
        }
        const SizeType desired = std::max<SizeType>(8, (gulp + 7) / 8 * 8);
        const auto base_u      = m_estimate_only ? m_planned : held();
        const auto fixed       = base_u.plan + base_u.history;
        const auto staging     = [&](const HostCaps& hc) {
            return 2 * (hc.in + hc.out + hc.cm);
        };
        const auto with_slab = [&](const HostCaps& c1) {
            const SizeType per_beam = staging(c1);
            SizeType limit          = kMaxHostSlabBytes;
            if (m_max_memory_bytes > 0) {
                const SizeType rem =
                    m_max_memory_bytes > fixed ? m_max_memory_bytes - fixed : 0;
                limit = std::min(limit, rem);
            }
            const SizeType nb_slab =
                per_beam > 0
                    ? std::clamp<SizeType>(limit / per_beam, 1, m_nbeams)
                    : m_nbeams;
            return nb_slab == 1 ? c1
                                : host_caps_for<NBITS>(nsamps, c1.chunk,
                                                       nb_slab, samp_bytes);
        };
        auto c = host_caps_for<NBITS>(nsamps, desired, 1, samp_bytes);
        if (m_max_memory_bytes == 0 ||
            fixed + staging(c) <= m_max_memory_bytes) {
            return with_slab(c);
        }
        if (!m_gulp_is_default) {
            // Host staging sits outside max_memory_bytes: honour explicit gulp.
            return c;
        }
        // Binary-search the largest 8-sample-aligned chunk in [floor_n,
        // desired] that fits the budget; if even floor_n exceeds it, use
        // floor_n anyway (host staging sits outside the budget).
        const SizeType floor_n = std::max<SizeType>(
            8, (std::min(desired, kMinAutoChunk) + 7) / 8 * 8);
        const auto min_c = host_caps_for<NBITS>(nsamps, floor_n, 1, samp_bytes);
        if (fixed + staging(min_c) > m_max_memory_bytes) {
            return min_c;
        }
        SizeType lo = floor_n / 8; // in units of 8 samples
        SizeType hi = desired / 8;
        while (lo < hi) {
            const SizeType mid = lo + ((hi - lo + 1) / 2);
            const auto cand =
                host_caps_for<NBITS>(nsamps, mid * 8, 1, samp_bytes);
            if (fixed + staging(cand) <= m_max_memory_bytes) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return with_slab(host_caps_for<NBITS>(nsamps, lo * 8, 1, samp_bytes));
    }

    [[nodiscard]] SizeType out_size(SizeType nsamps) const noexcept {
        return m_nbeams * m_ndm * get_output_nsamps(nsamps);
    }

    void check_float(std::string_view what) const {
        if (m_plan.get_nbits() != 32) {
            throw std::invalid_argument(fmt::format(
                "{}::{}: plan nbits={} != 32; use the packed-integer "
                "overload instead",
                name(), what, m_plan.get_nbits()));
        }
    }
    void check_packed(std::string_view what) const {
        if (!is_packed_width(m_plan.get_nbits())) {
            throw std::invalid_argument(fmt::format(
                "{}::{}: plan nbits={} is not a supported packed width "
                "(1,2,4,8,16); use the float overload for nbits==32",
                name(), what, m_plan.get_nbits()));
        }
    }
    void
    check_size(SizeType got, SizeType expected, std::string_view what) const {
        if (got != expected) {
            throw std::invalid_argument(fmt::format(
                "{} (" DMT_GPU_NAME "): {} buffer size mismatch: expected "
                "{}, got {}",
                name(), what, expected, got));
        }
    }
    void check_int32_extents(SizeType nsamps, std::string_view what) const {
        check_int32_extents(m_history_len, nsamps, what);
    }
    void check_int32_extents(SizeType history_len,
                             SizeType nsamps,
                             std::string_view what) const {
        constexpr auto kMax =
            static_cast<SizeType>(std::numeric_limits<int>::max());
        // Leave headroom for kernel time tile (256) + tile spread + vector pad
        // so signed int sample indices inside kernels never wrap.
        const auto headroom =
            static_cast<SizeType>(256 + std::max(0, m_spread) + 64);
        const auto limit = kMax > headroom ? kMax - headroom : 0;
        if (nsamps > limit || history_len > limit - nsamps) {
            throw std::invalid_argument(fmt::format(
                "{} (" DMT_GPU_NAME
                "): {} history ({}) + samples ({}) exceeds the 32-bit "
                "sample index range ({}); split the device call into smaller "
                "chunks",
                name(), what, history_len, nsamps, limit));
        }
    }

    void load_history_bytes(const uint8_t* src,
                            SizeType bytes,
                            SizeType loaded_len,
                            cudaMemcpyKind kind,
                            cudaStream_t stream) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        gpu_utils::check_gpu_call(cudaStreamWaitEvent(stream, m_hist_ready, 0));
        if (bytes > 0) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(m_hist.data(), src, bytes, kind, stream),
                fmt::format("{}::load_history copy failed", name()));
        }
        gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, stream));
        m_history_len = loaded_len;
    }

    // ---- Setup -------------------------------------------------------------

    void init() {
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto& pc    = m_plan.get_container();
        m_ndm             = pc.dm_arr.size();
        m_max_delay       = m_plan.get_max_delay();
        const auto nchans = pc.nchans;
        const auto nbits  = pc.nbits;
        m_hist_row_bytes  = detail::ddmt_history_row_bytes(m_max_delay, nbits);
        m_hist_hash       = detail::ddmt_history_hash(m_plan, m_nbeams);
        m_hist_bytes_per_buf = m_nbeams * nchans * m_hist_row_bytes;
        m_planned.history    = m_hist_bytes_per_buf;

        // Stable DM sort so unsorted DM grids still tile & share on GPU.
        m_order.resize(m_ndm);
        for (SizeType i = 0; i < m_ndm; ++i) {
            m_order[i] = i;
        }
        std::ranges::stable_sort(m_order, [&](SizeType a, SizeType b) {
            return pc.dm_arr[a] < pc.dm_arr[b];
        });
        m_is_sorted = true;
        for (SizeType i = 0; i < m_ndm; ++i) {
            if (m_order[i] != i) {
                m_is_sorted = false;
                break;
            }
        }

        std::vector<int> active;
        active.reserve(nchans);
        for (SizeType c = 0; c < nchans; ++c) {
            if (pc.kill_mask[c] != 0) {
                active.push_back(static_cast<int>(c));
            }
        }
        m_nact = static_cast<int>(active.size());

        // Plan kernel & compute exact device plan bytes BEFORE allocating GPU
        // memory.
        std::optional<sdmt_gpu::Plan> sdmt_plan;
        dispatch_nbits(nbits, tag(), [&]<unsigned NBITS>() {
            if (m_shared_sums) {
                sdmt_plan = select_shared<NBITS>(active);
            }
            if (!sdmt_plan) {
                select_kernel<NBITS>(active);
            }
        });

        // Compute exact planned device bytes.
        m_planned.plan = 0;
        if (m_kind == KernelKind::kShared) {
            const auto& sp = *sdmt_plan;
            m_planned.plan =
                (sp.tile_sub.size() + sp.trials.size()) * sizeof(int) +
                (sp.subs.size() * sizeof(sdmt_gpu::SubProg)) +
                (sp.wins.size() * sizeof(sdmt_gpu::Window)) +
                (sp.nodes.size() * sizeof(sdmt_gpu::Node));
            if (!m_is_sorted) {
                m_planned.plan += m_ndm * sizeof(int);
            }
        } else {
            m_planned.plan += active.size() * sizeof(int);
            if (m_kind == KernelKind::kDirect) {
                m_planned.plan += m_ndm * nchans * sizeof(int);
            } else {
                const auto ntile =
                    (m_ndm + static_cast<SizeType>(m_tiled_tdm) - 1) /
                    static_cast<SizeType>(m_tiled_tdm);
                const auto base_n = ntile * active.size();
                m_planned.plan += (base_n * sizeof(int)) +
                                  (base_n * static_cast<SizeType>(m_tiled_tdm) *
                                   sizeof(int16_t));
                if (!m_is_sorted) {
                    m_planned.plan += m_ndm * sizeof(int);
                }
            }
        }

        const SizeType fixed = m_planned.plan + m_planned.history;
        if (m_max_memory_bytes > 0 && fixed > m_max_memory_bytes) {
            throw MemoryBudgetError(
                fmt::format("{} (" DMT_GPU_NAME
                            "): requires {:.2f} MiB of device memory (plan "
                            "{:.2f} MiB + history {:.2f} MiB), exceeding "
                            "max_memory_bytes ({:.2f} MiB)",
                            name(), static_cast<double>(fixed) / 1048576.0,
                            static_cast<double>(m_planned.plan) / 1048576.0,
                            static_cast<double>(m_planned.history) / 1048576.0,
                            static_cast<double>(m_max_memory_bytes) /
                                1048576.0),
                fixed, m_max_memory_bytes);
        }

        if (m_estimate_only) {
            return; // estimates allocate no device memory, streams, or events
        }

        // Single construction-time free-memory precheck before allocating.
        const auto mem_before = gpu_utils::device_memory_info();
        gpu_utils::check_free_memory(tag(), fixed, mem_before,
                                     gpu_utils::kAdviceBudget);

        try {
            m_hist.reserve(m_hist_bytes_per_buf);
            if (m_hist_bytes_per_buf > 0) {
                gpu_utils::check_gpu_call(
                    cudaMemset(m_hist.data(), 0, m_hist_bytes_per_buf),
                    fmt::format("{}: history memset failed", name()));
            }
            if (m_kind == KernelKind::kShared) {
                const auto& sp = *sdmt_plan;
                upload_exact(m_sdmt_tile_sub_d, sp.tile_sub);
                upload_exact(m_sdmt_subs_d, sp.subs);
                upload_exact(m_sdmt_wins_d, sp.wins);
                upload_exact(m_sdmt_nodes_d, sp.nodes);
                upload_exact(m_sdmt_trials_d, sp.trials);
                if (!m_is_sorted) {
                    upload_order();
                }
            } else {
                upload_exact(m_active_d, active);
                if (m_kind == KernelKind::kDirect) {
                    upload_direct_delays();
                } else {
                    upload_tile_tables(active, m_tiled_tdm);
                    if (!m_is_sorted) {
                        upload_order();
                    }
                }
            }
        } catch (const gpu_utils::DeviceAllocationError&) {
            throw;
        } catch (const std::exception& e) {
            throw gpu_utils::allocation_failure(tag(), fixed, mem_before, e,
                                                gpu_utils::kAdviceBudget);
        }

        if (m_kernel_setup) {
            m_kernel_setup();
        }
        gpu_utils::check_gpu_call(cudaStreamCreate(&m_htod_stream),
                                  "Failed to create H2D stream");
        gpu_utils::check_gpu_call(cudaStreamCreate(&m_exec_stream),
                                  "Failed to create execute stream");
        gpu_utils::check_gpu_call(cudaStreamCreate(&m_dtoh_stream),
                                  "Failed to create D2H stream");
        for (int i = 0; i < 2; ++i) {
            gpu_utils::check_gpu_call(cudaEventCreateWithFlags(
                &m_htod_done[i], cudaEventDisableTiming));
            gpu_utils::check_gpu_call(cudaEventCreateWithFlags(
                &m_exec_done[i], cudaEventDisableTiming));
            gpu_utils::check_gpu_call(cudaEventCreateWithFlags(
                &m_dtoh_done[i], cudaEventDisableTiming));
        }
        gpu_utils::check_gpu_call(
            cudaEventCreateWithFlags(&m_hist_ready, cudaEventDisableTiming));
        gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, m_exec_stream));
    }

    template <typename T>
    static void upload_exact(thrust::device_vector<T>& d,
                             const std::vector<T>& h) {
        d.reserve(h.size());
        d.assign(h.begin(), h.end());
    }

    void upload_order() {
        std::vector<int> h_ord(m_ndm);
        for (SizeType i = 0; i < m_ndm; ++i) {
            h_ord[i] = static_cast<int>(m_order[i]);
        }
        upload_exact(m_order_d, h_ord);
    }

    /// Streams the full (ndm x nchans) int32 delay table to device in bounded
    /// <=4 MiB host slabs (no giant host vector).
    void upload_direct_delays() {
        const auto nchans = m_plan.get_nchans();
        const auto total  = m_ndm * nchans;
        m_delay_d.reserve(total);
        m_delay_d.resize(total);
        if (total == 0) {
            return;
        }
        const SizeType slab_dms = std::max<SizeType>(
            1, kUploadSlabBytes / (nchans * sizeof(int32_t)));
        std::vector<int32_t> slab(std::min(slab_dms, m_ndm) * nchans);
        auto* dst = thrust::raw_pointer_cast(m_delay_d.data());
        for (SizeType d0 = 0; d0 < m_ndm; d0 += slab_dms) {
            const SizeType nd = std::min(slab_dms, m_ndm - d0);
            m_plan.fill_delays(d0, nd, 0, nchans,
                               std::span<int32_t>(slab.data(), nd * nchans));
            gpu_utils::check_gpu_call(
                cudaMemcpy(dst + (d0 * nchans), slab.data(),
                           nd * nchans * sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                fmt::format("{}: delay table slab upload failed", name()));
        }
    }

    /// Builds and streams tiled base/offs tables to device in bounded <=4 MiB
    /// host slabs (sorted DM order).
    void upload_tile_tables(const std::vector<int>& active, int tdm) {
        const auto nact   = active.size();
        const auto td     = static_cast<SizeType>(tdm);
        const auto ntile  = (m_ndm + td - 1) / td;
        const auto base_n = ntile * nact;
        const auto offs_n = base_n * td;
        m_base_d.reserve(base_n);
        m_base_d.resize(base_n);
        m_offs_d.reserve(offs_n);
        m_offs_d.resize(offs_n);
        if (base_n == 0) {
            return;
        }
        const SizeType tile_bytes = (nact * sizeof(int)) +
                                    (nact * td * sizeof(int16_t)) +
                                    (td * nact * sizeof(int32_t));
        const SizeType slab_tiles = std::max<SizeType>(
            1, kUploadSlabBytes / std::max<SizeType>(1, tile_bytes));
        std::vector<int> h_base(std::min(slab_tiles, ntile) * nact);
        std::vector<int16_t> h_offs(std::min(slab_tiles, ntile) * nact * td);
        std::vector<SizeType> tile_dms(td);
        std::vector<int32_t> tile_dly(td * nact);

        auto* base_dst = thrust::raw_pointer_cast(m_base_d.data());
        auto* offs_dst = thrust::raw_pointer_cast(m_offs_d.data());
        for (SizeType t0 = 0; t0 < ntile; t0 += slab_tiles) {
            const SizeType nt = std::min(slab_tiles, ntile - t0);
            for (SizeType ti = 0; ti < nt; ++ti) {
                const SizeType t = t0 + ti;
                for (SizeType d = 0; d < td; ++d) {
                    const SizeType slot = std::min((t * td) + d, m_ndm - 1);
                    tile_dms[d]         = m_order[slot];
                }
                m_plan.fill_delays_indexed(tile_dms, active, tile_dly);
                for (SizeType k = 0; k < nact; ++k) {
                    // Sorted tile: min lies at endpoint 0 or td - 1.
                    const int mn =
                        std::min(tile_dly[k], tile_dly[((td - 1) * nact) + k]);
                    const SizeType tk = (ti * nact) + k;
                    h_base[tk]        = mn;
                    int16_t* o_out    = h_offs.data() + (tk * td);
                    for (SizeType d = 0; d < td; ++d) {
                        o_out[d] =
                            static_cast<int16_t>(tile_dly[(d * nact) + k] - mn);
                    }
                }
            }
            gpu_utils::check_gpu_call(
                cudaMemcpy(base_dst + (t0 * nact), h_base.data(),
                           nt * nact * sizeof(int), cudaMemcpyHostToDevice),
                fmt::format("{}: tile base upload failed", name()));
            gpu_utils::check_gpu_call(
                cudaMemcpy(offs_dst + (t0 * nact * td), h_offs.data(),
                           nt * nact * td * sizeof(int16_t),
                           cudaMemcpyHostToDevice),
                fmt::format("{}: tile offs upload failed", name()));
        }
    }

    void destroy_streams() noexcept {
        const gpu_utils::ScopedDevice dev(m_device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        // Drain all streams and the latest history event before destroying
        // streams/events and releasing host/device buffers.
        for (auto* s : {m_htod_stream, m_exec_stream, m_dtoh_stream}) {
            if (s != nullptr) {
                cudaStreamSynchronize(s);
            }
        }
        if (m_hist_ready != nullptr) {
            cudaEventSynchronize(m_hist_ready);
            cudaEventDestroy(m_hist_ready);
            m_hist_ready = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            for (auto* e : {m_htod_done[i], m_exec_done[i], m_dtoh_done[i]}) {
                if (e != nullptr) {
                    cudaEventDestroy(e);
                }
            }
        }
        for (auto* s : {m_htod_stream, m_exec_stream, m_dtoh_stream}) {
            if (s != nullptr) {
                cudaStreamDestroy(s);
            }
        }
    }

    /// Largest (tile-base-relative) delay offset over sorted DM tiles of @p
    /// tdm.
    [[nodiscard]] int tile_spread(const std::vector<int>& active,
                                  int tdm) const {
        const auto ndm  = m_ndm;
        const auto td   = static_cast<SizeType>(tdm);
        const auto nact = active.size();
        std::vector<int32_t> ends(2 * nact);
        int spread = 0;
        for (SizeType t0 = 0; t0 < ndm; t0 += td) {
            const SizeType t1      = std::min(t0 + td, ndm);
            const SizeType pair[2] = {m_order[t0], m_order[t1 - 1]};
            m_plan.fill_delays_indexed(pair, active, ends);
            for (SizeType k = 0; k < nact; ++k) {
                spread = std::max(spread, std::abs(ends[nact + k] - ends[k]));
            }
        }
        return spread;
    }

    /// Picks the tiled kernel for this plan. Tries the preferred 48 KiB
    /// per-block shared-memory budget first, shrinking the channel chunk down
    /// to 1, then the device's per-block limit, then the direct kernel.
    template <unsigned NBITS>
    void select_kernel(const std::vector<int>& active) {
        m_kind      = KernelKind::kDirect;
        m_spread    = 0;
        m_tiled_tdm = 0;
        m_tiled_ch  = 0;
        if (m_ndm == 0 || active.empty()) {
            return;
        }
        // Fixed preferred per-block shared-memory budget (capped by the
        // device's per-block dynamic limit) so kernel choice and memory do not
        // depend on per-SM shared memory.
        constexpr SizeType kPreferredSmemBytes = SizeType{48} << 10;

        if constexpr (NBITS == 1 || NBITS == 2) {
            constexpr std::uint64_t kMaxSample = (1ULL << NBITS) - 1ULL;
            const std::uint64_t max_sum =
                static_cast<std::uint64_t>(active.size()) * kMaxSample;
            if (active.size() >= 128 && max_sum <= 65535ULL) {
                using Shape        = ddmt_gpu::BitSliceShape<NBITS>;
                const auto kernel  = ddmt_gpu::ddmt_bitslice_kernel<NBITS>;
                const auto per_blk = gpu_utils::dynamic_smem_limit(
                    kernel, m_device_id, "DDMT: shared memory limit");
                const auto budget = std::min(per_blk, kPreferredSmemBytes);
                const int spread  = tile_spread(active, Shape::kTDM);
                if (spread < 32768) {
                    for (int ch = Shape::kMaxChunk; ch >= 16; ch /= 2) {
                        const auto bytes = Shape::smem_bytes(spread, ch);
                        if (bytes <= budget) {
                            m_spread       = spread;
                            m_tiled_tdm    = Shape::kTDM;
                            m_tiled_ch     = ch;
                            m_kind         = KernelKind::kBitSlice;
                            m_kernel_setup = [kernel, bytes] {
                                gpu_utils::raise_dynamic_smem(
                                    kernel, bytes,
                                    "DDMT: setting bitslice kernel shared "
                                    "memory failed");
                            };
                            return;
                        }
                    }
                }
            }
        }

        auto try_cfg = [&]<bool kWide>(bool two_blocks) {
            using Cfg          = typename CfgFor<NBITS, kWide>::type;
            using Shape        = TileShape<NBITS, Cfg>;
            const auto kernel  = ddmt_gpu::ddmt_tiled_kernel<NBITS, Cfg>;
            const auto per_blk = gpu_utils::dynamic_smem_limit(
                kernel, m_device_id, "DDMT: shared memory limit");
            const auto budget =
                two_blocks ? std::min(per_blk, kPreferredSmemBytes) : per_blk;
            if (!kWide || m_ndm > static_cast<SizeType>(Shape::kTDM / 2)) {
                const int spread = tile_spread(active, Shape::kTDM);
                if (spread < 32768) {
                    for (int ch = Cfg::kChunk; ch >= 1; ch /= 2) {
                        const auto bytes = Shape::smem_bytes(spread, ch);
                        if (bytes <= budget) {
                            m_spread    = spread;
                            m_tiled_tdm = Shape::kTDM;
                            m_tiled_ch  = ch;
                            m_kind =
                                kWide ? KernelKind::kWide : KernelKind::kNarrow;
                            m_kernel_setup = [kernel, bytes] {
                                gpu_utils::raise_dynamic_smem(
                                    kernel, bytes,
                                    "DDMT: setting tiled kernel shared memory "
                                    "failed");
                            };
                            return true;
                        }
                    }
                }
            }
            return false;
        };
        if (try_cfg.template operator()<true>(/*two_blocks=*/true)) {
            return;
        }
        if (try_cfg.template operator()<false>(/*two_blocks=*/true)) {
            return;
        }
        if (try_cfg.template operator()<true>(/*two_blocks=*/false)) {
            return;
        }
        try_cfg.template operator()<false>(/*two_blocks=*/false);
    }

    template <unsigned NBITS>
    std::optional<sdmt_gpu::Plan>
    select_shared(const std::vector<int>& active) {
        if (m_ndm == 0 || active.empty()) {
            return std::nullopt;
        }
        using E                                = sdmt_gpu::Elem<NBITS>;
        constexpr int W                        = sdmt_gpu::kArenaW<NBITS>;
        constexpr SizeType kPreferredSmemBytes = SizeType{48} << 10;
        const auto per_blk = gpu_utils::max_shared_mem_per_block(
            m_device_id, "SDMT: shared memory limit");
        const auto budget = std::min(per_blk, kPreferredSmemBytes);

        // Single-pass preference: build TDM=128 first when ndm > 64; only try
        // TDM=64 if TDM=128 does not fit or splits subbands heavily.
        const auto na = static_cast<SizeType>(active.size());
        const auto min_sub_ch =
            (na + sdmt_gpu::kSubband - 1) / sdmt_gpu::kSubband;
        std::optional<sdmt_gpu::Plan> best;
        int best_cfg = 0;
        for (int ci = 0; ci < kNumSdmtCfgs; ++ci) {
            bool stop_early = false;
            with_sdmt_cfg(ci, [&]<class Cfg>() {
                if constexpr (Cfg::kSPW == 8 && NBITS > 4) {
                    return;
                } else {
                    if (Cfg::kTDM > 64 &&
                        m_ndm <= static_cast<SizeType>(Cfg::kTDM / 2)) {
                        return;
                    }
                    const auto table =
                        sdmt_gpu::trial_table_bytes(Cfg::kTDM) +
                        sdmt_gpu::node_table_bytes(sdmt_gpu::kMaxNodes);
                    if (budget <= table) {
                        return;
                    }
                    const auto max_arena =
                        static_cast<int>((budget - table) / sizeof(E));
                    auto plan = sdmt_gpu::build_plan(
                        m_plan, m_order, active, Cfg::kTDM, Cfg::kBT, max_arena,
                        sdmt_gpu::kMaxNodes, W);
                    if (plan.arena <= max_arena &&
                        (!best || plan.ops < best->ops)) {
                        const auto ntile =
                            (m_ndm + static_cast<SizeType>(Cfg::kTDM) - 1) /
                            static_cast<SizeType>(Cfg::kTDM);
                        const bool low_split =
                            plan.subs.size() <= (ntile * min_sub_ch * 3) / 2;
                        best       = std::move(plan);
                        best_cfg   = ci;
                        stop_early = low_split;
                    }
                }
            });
            if (stop_early) {
                break;
            }
        }
        if (!best) {
            logging::debug("SDMT ({}): no shared-sum program fits; running "
                           "the DDMT kernel",
                           DMT_GPU_NAME);
            return std::nullopt;
        }
        // Portable dimensionless cost selector (no chip-specific rate tables).
        // For 4/8/16/32b, DDMT and SDMT share matched SWAR lane widths, so
        // shared sums win once ddmt / ops exceeds 2.2 (<=4b) or 1.9 (>=8b).
        // For 1-bit when bit-sliced CSA DDMT is available (32 samples/word vs
        // 4 samples/word in uint8 SDMT), shared sums need ~4x higher op-ratio
        // (~8.5x) to beat bit-sliced DDMT.
        const bool bitslice_1b =
            (NBITS == 1) && (active.size() >= 128) && (active.size() <= 65535);
        const double min_op_ratio =
            bitslice_1b ? 8.5 : (NBITS <= 4 ? 2.2 : 1.9);
        const double op_ratio =
            best->ops > 0.0 ? (best->ddmt / best->ops) : 0.0;
        if (op_ratio < min_op_ratio && !m_force_shared_sums) {
            logging::debug("SDMT ({}): shared sums do not pay (op ratio "
                           "{:.2f}x < {:.2f}x); running the DDMT kernel",
                           DMT_GPU_NAME, op_ratio, min_op_ratio);
            return std::nullopt;
        }
        logging::debug("SDMT ({}): shared-sum kernel, DM tiles of {}, {} "
                       "programs, arena {} elements ({}B/elem), op ratio "
                       "{:.2f}x",
                       DMT_GPU_NAME, best->tdm, best->subs.size(), best->arena,
                       sizeof(E), op_ratio);
        m_kind           = KernelKind::kShared;
        m_sdmt_cfg       = best_cfg;
        m_sdmt_max_nodes = best->max_nodes;
        m_sdmt_smem = sdmt_gpu::smem_bytes<NBITS>(best->tdm, best->max_nodes,
                                                  best->arena);
        m_spread    = 0;
        for (const auto& sp : best->subs) {
            m_spread = std::max(m_spread, sp.wlen);
        }
        with_sdmt_cfg(best_cfg, [&]<class Cfg>() {
            if constexpr (!(Cfg::kSPW == 8 && NBITS > 4)) {
                const auto kernel = sdmt_gpu::sdmt_kernel<NBITS, Cfg::kTY,
                                                          Cfg::kDPT, Cfg::kSPW>;
                const auto bytes  = m_sdmt_smem;
                m_kernel_setup    = [kernel, bytes] {
                    gpu_utils::raise_dynamic_smem(
                        kernel, bytes,
                        "SDMT: setting kernel shared memory failed");
                };
            }
        });
        return best;
    }

    template <unsigned NBITS, class Cfg>
    void launch_shared(const DDMTSegments& seg,
                       SizeType n_out,
                       SizeType nbeams_run,
                       DDMTAcc<NBITS>* d_out,
                       SizeType out_dm_stride,
                       SizeType out_beam_stride,
                       cudaStream_t stream) const {
        const dim3 block(32, Cfg::kTY);
        const auto ntiles = (m_ndm + Cfg::kTDM - 1) / Cfg::kTDM;
        const dim3 grid(
            static_cast<unsigned>((n_out + Cfg::kBT - 1) / Cfg::kBT),
            static_cast<unsigned>(std::min<SizeType>(ntiles, 65535)),
            static_cast<unsigned>(nbeams_run));
        gpu_utils::check_kernel_launch_params(grid, block);
        sdmt_gpu::sdmt_kernel<NBITS, Cfg::kTY, Cfg::kDPT, Cfg::kSPW>
            <<<grid, block, m_sdmt_smem, stream>>>(
                seg, d_out, out_dm_stride, out_beam_stride,
                thrust::raw_pointer_cast(m_sdmt_subs_d.data()),
                thrust::raw_pointer_cast(m_sdmt_wins_d.data()),
                thrust::raw_pointer_cast(m_sdmt_nodes_d.data()),
                thrust::raw_pointer_cast(m_sdmt_trials_d.data()),
                thrust::raw_pointer_cast(m_sdmt_tile_sub_d.data()),
                order_d_ptr(), m_sdmt_max_nodes,
                static_cast<int>(m_plan.get_nchans()), static_cast<int>(m_ndm),
                static_cast<int>(n_out));
        gpu_utils::check_last_gpu_error("sdmt_kernel launch failed");
    }

    // ---- Kernels -----------------------------------------------------------

    template <unsigned NBITS, class Cfg>
    void launch_tiled(const DDMTSegments& seg,
                      SizeType n_out,
                      SizeType nbeams_run,
                      DDMTAcc<NBITS>* d_out,
                      SizeType out_dm_stride,
                      SizeType out_beam_stride,
                      cudaStream_t stream) const {
        using Shape = TileShape<NBITS, Cfg>;
        const dim3 block(Cfg::kTX, Cfg::kTY);
        const auto ntiles = (m_ndm + Shape::kTDM - 1) / Shape::kTDM;
        const dim3 grid(
            static_cast<unsigned>((n_out + Shape::kBT - 1) / Shape::kBT),
            static_cast<unsigned>(std::min<SizeType>(ntiles, 65535)),
            static_cast<unsigned>(nbeams_run));
        gpu_utils::check_kernel_launch_params(grid, block);
        ddmt_gpu::ddmt_tiled_kernel<NBITS, Cfg>
            <<<grid, block, Shape::smem_bytes(m_spread, m_tiled_ch), stream>>>(
                seg, d_out, out_dm_stride, out_beam_stride,
                thrust::raw_pointer_cast(m_offs_d.data()),
                thrust::raw_pointer_cast(m_base_d.data()),
                thrust::raw_pointer_cast(m_active_d.data()), order_d_ptr(),
                m_nact, static_cast<int>(m_plan.get_nchans()),
                static_cast<int>(m_ndm), static_cast<int>(n_out),
                Shape::words(m_spread), m_tiled_ch);
        gpu_utils::check_last_gpu_error("ddmt_tiled_kernel launch failed");
    }

    /// Dedisperses output samples [0, n_out) of the stream in @p seg.
    template <unsigned NBITS>
    void dedisperse(const DDMTSegments& seg,
                    SizeType n_out,
                    SizeType nbeams_run,
                    DDMTAcc<NBITS>* d_out,
                    SizeType out_dm_stride,
                    SizeType out_beam_stride,
                    cudaStream_t stream) const {
        if (n_out == 0 || m_ndm == 0) {
            return;
        }
        switch (m_kind) {
        case KernelKind::kWide:
            launch_tiled<NBITS, typename CfgFor<NBITS, true>::type>(
                seg, n_out, nbeams_run, d_out, out_dm_stride, out_beam_stride,
                stream);
            return;
        case KernelKind::kNarrow:
            launch_tiled<NBITS, typename CfgFor<NBITS, false>::type>(
                seg, n_out, nbeams_run, d_out, out_dm_stride, out_beam_stride,
                stream);
            return;
        case KernelKind::kBitSlice:
            if constexpr (NBITS == 1 || NBITS == 2) {
                using Shape = ddmt_gpu::BitSliceShape<NBITS>;
                const dim3 block(Shape::kTDM);
                const auto ntiles = (m_ndm + Shape::kTDM - 1) / Shape::kTDM;
                const dim3 grid(
                    static_cast<unsigned>((n_out + Shape::kBT - 1) /
                                          Shape::kBT),
                    static_cast<unsigned>(std::min<SizeType>(ntiles, 65535)),
                    static_cast<unsigned>(nbeams_run));
                gpu_utils::check_kernel_launch_params(grid, block);
                ddmt_gpu::ddmt_bitslice_kernel<NBITS>
                    <<<grid, block, Shape::smem_bytes(m_spread, m_tiled_ch),
                       stream>>>(seg, d_out, out_dm_stride, out_beam_stride,
                                 thrust::raw_pointer_cast(m_offs_d.data()),
                                 thrust::raw_pointer_cast(m_base_d.data()),
                                 thrust::raw_pointer_cast(m_active_d.data()),
                                 order_d_ptr(), m_nact,
                                 static_cast<int>(m_plan.get_nchans()),
                                 static_cast<int>(m_ndm),
                                 static_cast<int>(n_out),
                                 Shape::row_words(m_spread), m_tiled_ch);
                gpu_utils::check_last_gpu_error(
                    "ddmt_bitslice_kernel launch failed");
            }
            return;
        case KernelKind::kShared:
            with_sdmt_cfg(m_sdmt_cfg, [&]<class Cfg>() {
                if constexpr (!(Cfg::kSPW == 8 && NBITS > 4)) {
                    launch_shared<NBITS, Cfg>(seg, n_out, nbeams_run, d_out,
                                              out_dm_stride, out_beam_stride,
                                              stream);
                }
            });
            return;
        case KernelKind::kDirect:
            break;
        }
        const dim3 block(256);
        const dim3 grid(static_cast<unsigned>((n_out + 255) / 256),
                        static_cast<unsigned>(std::min<SizeType>(m_ndm, 65535)),
                        static_cast<unsigned>(nbeams_run));
        gpu_utils::check_kernel_launch_params(grid, block);
        ddmt_gpu::ddmt_direct_kernel<NBITS><<<grid, block, 0, stream>>>(
            seg, d_out, out_dm_stride, out_beam_stride,
            thrust::raw_pointer_cast(m_delay_d.data()),
            thrust::raw_pointer_cast(m_active_d.data()), m_nact,
            static_cast<int>(m_plan.get_nchans()), static_cast<int>(m_ndm),
            static_cast<int>(n_out));
        gpu_utils::check_last_gpu_error("ddmt_direct_kernel launch failed");
    }

    template <unsigned NBITS>
    void launch_copy_tail(const DDMTSegments& seg,
                          SizeType start,
                          SizeType len,
                          SizeType nrows,
                          uint8_t* dst,
                          cudaStream_t stream) const {
        if (len == 0 || nrows == 0) {
            return;
        }
        constexpr SizeType kPer = NBITS < 8 ? 8 / NBITS : 1;
        const auto units        = (len + kPer - 1) / kPer;
        const auto ry           = std::min<SizeType>(nrows, 65535);
        const dim3 block(256);
        const dim3 grid(static_cast<unsigned>((units + 255) / 256),
                        static_cast<unsigned>(ry),
                        static_cast<unsigned>((nrows + ry - 1) / ry));
        gpu_utils::check_kernel_launch_params(grid, block);
        ddmt_gpu::ddmt_copy_tail_kernel<NBITS><<<grid, block, 0, stream>>>(
            seg, static_cast<int>(start), static_cast<int>(len), dst,
            m_hist_row_bytes, nrows);
        gpu_utils::check_last_gpu_error("ddmt_copy_tail_kernel launch failed");
    }

    template <unsigned NBITS>
    void launch_transpose(const uint8_t* d_src,
                          SizeType samp_bytes,
                          SizeType src_beam_stride,
                          SizeType nsamps,
                          SizeType nbeams_run,
                          uint8_t* d_dst,
                          SizeType dst_row_bytes,
                          cudaStream_t stream) const {
        if (nsamps == 0 || nbeams_run == 0) {
            return;
        }
        constexpr SizeType kTS    = 32 * (NBITS < 8 ? 8 / NBITS : 1);
        constexpr SizeType kMaxYZ = 65535;
        const auto nchans         = m_plan.get_nchans();
        const dim3 block(32, 8);
        const dim3 grid(
            static_cast<unsigned>((nsamps + kTS - 1) / kTS),
            static_cast<unsigned>(std::min((nchans + 31) / 32, kMaxYZ)),
            static_cast<unsigned>(std::min(nbeams_run, kMaxYZ)));
        gpu_utils::check_kernel_launch_params(grid, block);
        ddmt_gpu::ddmt_transpose_kernel<NBITS><<<grid, block, 0, stream>>>(
            d_src, samp_bytes, src_beam_stride, static_cast<int>(nsamps),
            static_cast<int>(nchans), nbeams_run, d_dst, dst_row_bytes);
        gpu_utils::check_last_gpu_error("ddmt_transpose_kernel launch failed");
    }

    template <unsigned NBITS>
    void launch_update_history(uint8_t* hist,
                               SizeType a_len,
                               const uint8_t* d_new,
                               SizeType new_row_bytes,
                               SizeType n_new,
                               SizeType nrows,
                               cudaStream_t stream) const {
        const SizeType total   = a_len + n_new;
        const SizeType new_len = std::min(total, m_max_delay);
        if (new_len == 0 || nrows == 0) {
            return;
        }
        const SizeType start = total - new_len;
        if (start >= a_len) {
            // Disjoint copy strictly from d_new: use fast 2D copy kernel.
            if (new_len < m_max_delay && m_hist_row_bytes > 0) {
                gpu_utils::check_gpu_call(
                    cudaMemsetAsync(hist, 0, nrows * m_hist_row_bytes, stream));
            }
            DDMTSegments seg;
            seg.a           = hist;
            seg.a_row_bytes = m_hist_row_bytes;
            seg.a_len       = static_cast<int>(a_len);
            seg.b           = d_new;
            seg.b_row_bytes = new_row_bytes;
            seg.total       = static_cast<int>(total);
            launch_copy_tail<NBITS>(seg, start, new_len, nrows, hist, stream);
            return;
        }
        const auto gx = std::min<SizeType>(nrows, 65535);
        const auto gy = (nrows + gx - 1) / gx;
        const dim3 block(256);
        const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
        gpu_utils::check_kernel_launch_params(grid, block);
        ddmt_gpu::ddmt_shift_append_history_kernel<NBITS>
            <<<grid, block, 0, stream>>>(hist, m_hist_row_bytes,
                                         static_cast<int>(a_len), d_new,
                                         new_row_bytes, static_cast<int>(start),
                                         static_cast<int>(new_len), nrows);
        gpu_utils::check_last_gpu_error(
            "ddmt_shift_append_history_kernel launch failed");
    }

    /**
     * @brief One streaming step for a contiguous beam slab [beam0, beam0 + nb),
     * caller manages m_hist_ready and m_history_len.
     */
    template <unsigned NBITS>
    SizeType core_beams(SizeType beam0,
                        SizeType nbeams_run,
                        SizeType cur_len,
                        const uint8_t* d_new,
                        SizeType new_row_bytes,
                        SizeType n_new,
                        DDMTAcc<NBITS>* d_out,
                        cudaStream_t stream) {
        if (n_new == 0 || nbeams_run == 0) {
            return 0;
        }
        const auto nchans           = m_plan.get_nchans();
        const SizeType beam_hist_sz = nchans * m_hist_row_bytes;
        uint8_t* hist_ptr           = m_hist.data() + (beam0 * beam_hist_sz);
        const auto total            = cur_len + n_new;
        const auto n_out = total > m_max_delay ? total - m_max_delay : 0;
        DDMTSegments seg;
        seg.a           = hist_ptr;
        seg.a_row_bytes = m_hist_row_bytes;
        seg.a_len       = static_cast<int>(cur_len);
        seg.b           = d_new;
        seg.b_row_bytes = new_row_bytes;
        seg.total       = static_cast<int>(total);
        dedisperse<NBITS>(seg, n_out, nbeams_run, d_out, n_out, m_ndm * n_out,
                          stream);
        launch_update_history<NBITS>(hist_ptr, cur_len, d_new, new_row_bytes,
                                     n_new, nbeams_run * nchans, stream);
        return n_out;
    }

    /**
     * @brief One streaming step for all beams, fully on @p stream.
     */
    template <unsigned NBITS>
    SizeType core(const uint8_t* d_new,
                  SizeType new_row_bytes,
                  SizeType n_new,
                  DDMTAcc<NBITS>* d_out,
                  cudaStream_t stream) {
        gpu_utils::check_gpu_call(cudaStreamWaitEvent(stream, m_hist_ready, 0));
        if (n_new == 0) {
            gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, stream));
            return 0;
        }
        const SizeType n_out =
            core_beams<NBITS>(0, m_nbeams, m_history_len, d_new, new_row_bytes,
                              n_new, d_out, stream);
        gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, stream));
        m_history_len = std::min(m_history_len + n_new, m_max_delay);
        return n_out;
    }

    /**
     * @brief Host-memory execute: streams double-buffered slabs of up to
     * 64 MiB (at least one beam), outside max_memory_bytes, overlapping
     * H2D / kernel / D2H across chunks and beam slabs. Automatic gulp is
     * shortened to fit max_memory_bytes where it can; an explicit gulp is used
     * as given.
     */
    template <unsigned NBITS, typename Stage>
    void run_host(SizeType nsamps,
                  DDMTAcc<NBITS>* h_out,
                  Stage&& stage,
                  SizeType samp_bytes = 0) {
        using Acc = DDMTAcc<NBITS>;
        if (nsamps == 0) {
            return;
        }
        const auto n_total = get_output_nsamps(nsamps);
        const auto caps    = host_caps<NBITS>(nsamps, samp_bytes);
        const auto chunk   = caps.chunk;
        const auto nchunk  = (nsamps + chunk - 1) / chunk;
        // The longest history + samples is in the last full chunk or in the
        // last chunk: check both before anything is allocated or run.
        const auto len_at = [&](SizeType k) {
            return std::min(m_history_len + (k * chunk), m_max_delay);
        };
        if (nchunk > 1) {
            check_int32_extents(len_at(nchunk - 2), chunk, "execute(host)");
        }
        check_int32_extents(len_at(nchunk - 1), nsamps - ((nchunk - 1) * chunk),
                            "execute(host)");
        if (m_max_memory_bytes > 0) {
            const auto fixed    = held().plan + held().history;
            SizeType after_host = 0;
            bool need_grow      = false;
            for (int i = 0; i < 2; ++i) {
                const SizeType di  = m_d_in[i].bytes();
                const SizeType do_ = m_d_out[i].bytes();
                const SizeType dc  = m_d_cm[i].bytes();
                const SizeType ni  = caps.in;
                const SizeType no  = caps.out;
                const SizeType nc  = samp_bytes > 0 ? caps.cm : 0;
                if (ni > di || no > do_ || nc > dc) {
                    need_grow = true;
                }
                after_host +=
                    std::max(di, ni) + std::max(do_, no) + std::max(dc, nc);
            }
            if (m_tm_scratch.bytes() > 0 &&
                fixed + after_host + m_tm_scratch.bytes() >
                    m_max_memory_bytes) {
                gpu_utils::check_gpu_call(cudaEventSynchronize(m_hist_ready));
                m_tm_scratch.release();
            }
            if (need_grow && fixed + after_host > m_max_memory_bytes) {
                for (int i = 0; i < 2; ++i) {
                    m_d_in[i].release();
                    m_d_out[i].release();
                    m_d_cm[i].release();
                }
            }
        }
        SizeType add_dev = 0;
        for (int i = 0; i < 2; ++i) {
            if (caps.in > m_d_in[i].bytes()) {
                add_dev += caps.in - m_d_in[i].bytes();
            }
            if (caps.out > m_d_out[i].bytes()) {
                add_dev += caps.out - m_d_out[i].bytes();
            }
            if (samp_bytes > 0 && caps.cm > m_d_cm[i].bytes()) {
                add_dev += caps.cm - m_d_cm[i].bytes();
            }
        }
        const auto mem_before = add_dev > 0 ? gpu_utils::device_memory_info()
                                            : gpu_utils::DeviceMemoryInfo{};
        if (add_dev > 0) {
            gpu_utils::check_free_memory(tag(), add_dev, mem_before,
                                         gpu_utils::kAdviceBudget);
        }
        try {
            for (int i = 0; i < 2; ++i) {
                m_h_in[i].reserve(caps.in);
                m_d_in[i].reserve(caps.in);
                m_h_out[i].reserve(caps.out);
                m_d_out[i].reserve(caps.out);
                if (samp_bytes > 0) {
                    m_d_cm[i].reserve(caps.cm);
                }
            }
        } catch (const std::exception& e) {
            for (int i = 0; i < 2; ++i) {
                m_d_in[i].release();
                m_d_out[i].release();
                m_d_cm[i].release();
            }
            throw gpu_utils::allocation_failure(tag(), add_dev, mem_before, e,
                                                gpu_utils::kAdviceBudget);
        }
        StreamDrainGuard drain_guard{m_htod_stream, m_exec_stream,
                                     m_dtoh_stream, true};
        gpu_utils::check_gpu_call(
            cudaStreamWaitEvent(m_exec_stream, m_hist_ready, 0));

        struct Pending {
            SizeType beam0{0};
            SizeType nb{0};
            SizeType n_out{0};
            SizeType pos{0};
            int buf{0};
            bool valid{false};
        } prev;
        auto drain = [&](const Pending& p) {
            if (!p.valid) {
                return;
            }
            gpu_utils::check_gpu_call(cudaEventSynchronize(m_dtoh_done[p.buf]));
            const auto* src =
                reinterpret_cast<const Acc*>(m_h_out[p.buf].data());
            for (SizeType bi = 0; bi < p.nb; ++bi) {
                const auto* src_b = src + (bi * m_ndm * p.n_out);
                auto* beam_out    = h_out + ((p.beam0 + bi) * m_ndm * n_total);
                for (SizeType dm = 0; dm < m_ndm; ++dm) {
                    std::memcpy(beam_out + (dm * n_total) + p.pos,
                                src_b + (dm * p.n_out), p.n_out * sizeof(Acc));
                }
            }
        };

        const SizeType start_len  = m_history_len;
        SizeType final_len        = start_len;
        SizeType global_chunk_idx = 0;
        const SizeType nb_slab    = caps.nb_slab;

        for (SizeType beam0 = 0; beam0 < m_nbeams; beam0 += nb_slab) {
            const SizeType nb = std::min(nb_slab, m_nbeams - beam0);
            SizeType cur_len  = start_len;
            SizeType out_pos  = 0;
            for (SizeType k = 0; k < nchunk; ++k, ++global_chunk_idx) {
                const int buf = static_cast<int>(global_chunk_idx % 2);
                const auto n0 = k * chunk;
                const auto n1 = std::min(nsamps, n0 + chunk);
                const auto nn = n1 - n0;
                if (global_chunk_idx >= 2) {
                    gpu_utils::check_gpu_call(
                        cudaEventSynchronize(m_dtoh_done[buf]));
                }
                SizeType bytes = 0;
                const auto row_str =
                    stage(beam0, nb, n0, n1, m_h_in[buf].data(), bytes);
                gpu_utils::check_gpu_call(
                    cudaMemcpyAsync(m_d_in[buf].data(), m_h_in[buf].data(),
                                    bytes, cudaMemcpyHostToDevice,
                                    m_htod_stream),
                    fmt::format("{}: H2D copy failed", name()));
                gpu_utils::check_gpu_call(
                    cudaEventRecord(m_htod_done[buf], m_htod_stream));
                gpu_utils::check_gpu_call(
                    cudaStreamWaitEvent(m_exec_stream, m_htod_done[buf], 0));

                const uint8_t* d_cm = m_d_in[buf].data();
                SizeType cm_stride  = row_str;
                if constexpr (NBITS != 32) {
                    if (samp_bytes > 0) {
                        cm_stride = row_bytes_for(nn, NBITS);
                        launch_transpose<NBITS>(
                            m_d_in[buf].data(), samp_bytes, nn * samp_bytes, nn,
                            nb, m_d_cm[buf].data(), cm_stride, m_exec_stream);
                        d_cm = m_d_cm[buf].data();
                    }
                }
                auto* d_out = reinterpret_cast<Acc*>(m_d_out[buf].data());
                const auto n_out =
                    core_beams<NBITS>(beam0, nb, cur_len, d_cm, cm_stride, nn,
                                      d_out, m_exec_stream);
                cur_len = std::min(cur_len + nn, m_max_delay);

                gpu_utils::check_gpu_call(
                    cudaEventRecord(m_exec_done[buf], m_exec_stream));
                gpu_utils::check_gpu_call(
                    cudaStreamWaitEvent(m_dtoh_stream, m_exec_done[buf], 0));
                if (n_out > 0) {
                    gpu_utils::check_gpu_call(
                        cudaMemcpyAsync(m_h_out[buf].data(), d_out,
                                        nb * m_ndm * n_out * sizeof(Acc),
                                        cudaMemcpyDeviceToHost, m_dtoh_stream),
                        fmt::format("{}: D2H copy failed", name()));
                }
                gpu_utils::check_gpu_call(
                    cudaEventRecord(m_dtoh_done[buf], m_dtoh_stream));

                drain(prev);
                prev = {beam0, nb, n_out, out_pos, buf, n_out > 0};
                out_pos += n_out;
            }
            final_len = cur_len;
        }
        drain(prev);
        gpu_utils::check_gpu_call(cudaEventRecord(m_hist_ready, m_exec_stream));
        gpu_utils::check_gpu_call(cudaStreamSynchronize(m_exec_stream));
        m_history_len      = final_len;
        drain_guard.active = false;
    }
};

} // namespace

std::unique_ptr<detail::DDMTEngine>
detail::make_ddmt_gpu(const plans::DDMTPlan& plan,
                      const detail::DDMTEngineConfig& cfg) {
    return std::make_unique<DDMTCudaEngine>(plan, cfg, false);
}

std::unique_ptr<detail::DDMTEngine>
detail::make_sdmt_gpu(const plans::DDMTPlan& plan,
                      const detail::DDMTEngineConfig& cfg) {
    return std::make_unique<DDMTCudaEngine>(plan, cfg, true);
}

} // namespace dmt::algorithms
