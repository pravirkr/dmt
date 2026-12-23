#include "dmt/unpacker_cuda.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>

#include "dmt/baseband_decode.cuh"
#include "dmt/baseband_layout.hpp"
#include "dmt/fourier_gpu.cuh"

namespace dmt::utils {

namespace {

// Where one subband's elements live: element e of (pol, ri, t) is
// data[e] (8-bit) or a field of data[e / per_byte].
struct SubbandDesc {
    const uint8_t* data;
    uint64_t base; // subband offset (elements)
    uint64_t pol;  // element strides
    uint64_t ri;
    uint64_t time;
    uint64_t valid; // raw samples of the subband that are data
};

// Samples per thread per row: enough thread blocks per row to keep the
// GPU busy, halving m_partials while float sums of 8-bit data stay exact
// up to the warp level (32 x 8 x 2 x 128^2 = 8.4M < 2^24).
constexpr uint64_t kStatsPer = 8;

// Warps per thread block (one statistics partial each per row and tile).
constexpr uint64_t kWarps = fourier_gpu::kBlock / 32;

// Statistics slots per subband: clips, sum re, sum im, sum |x|^2, each per
// polarisation.
constexpr unsigned kStatsSlots = 8;

// Thread block (x tile, y row) decodes samples [x * kStatsPer * kBlock, ...)
// of FFT block rows (subband, FFT block) y, y + gridDim.y, ... of subbands
// [sub_begin, sub_begin + nsub): both polarisations. im_sign -1 conjugates
// (lower sideband). Each warp writes the sums of the row's own samples
// ([0, step), and all of the last FFT block) in its part of the tile to
// partials[((row * gridDim.x + x) * kWarps + warp) * 8 + slot]; no atomics
// or block-wide barriers in the hot loop (stats_kernel adds them up).
template <BasebandDec D>
__global__ void __launch_bounds__(fourier_gpu::kBlock)
    unpack_kernel(const SubbandDesc* __restrict__ desc,
                  BasebandDecodeParams dec,
                  float im_sign,
                  float level_lo,
                  float level_hi,
                  uint64_t sub_begin,
                  uint64_t nsub,
                  uint64_t nfft,
                  uint64_t nbin,
                  uint64_t step,
                  float2* __restrict__ out,
                  float* __restrict__ partials) {
    const uint64_t nrows = nsub * nfft;
    const uint64_t tile =
        static_cast<uint64_t>(blockIdx.x) * kStatsPer * fourier_gpu::kBlock;
    const unsigned lane = threadIdx.x % 32U;
    const unsigned warp = threadIdx.x / 32U;
    for (uint64_t r = blockIdx.y; r < nrows; r += gridDim.y) {
        const uint64_t row     = r + (sub_begin * nfft); // s * nfft + j
        const uint64_t j       = row % nfft;
        const uint64_t s       = row / nfft;
        const SubbandDesc d    = desc[s];
        const uint64_t own     = j + 1 == nfft ? nbin : step;
        float2* dst            = out + (row * 2 * nbin);
        float acc[kStatsSlots] = {};
        for (uint64_t k = 0; k < kStatsPer; ++k) {
            const uint64_t i = tile + (k * fourier_gpu::kBlock) + threadIdx.x;
            if (i >= nbin) {
                break;
            }
            if ((j * step) + i >= d.valid) {
                // Past the data (execute_tail()): zero, not counted.
                dst[i]        = {0.0F, 0.0F};
                dst[nbin + i] = {0.0F, 0.0F};
                continue;
            }
            const uint64_t e0 = d.base + (((j * step) + i) * d.time);
            float a0          = 0.0F;
            float b0          = 0.0F;
            float a1          = 0.0F;
            float b1          = 0.0F;
            decode_baseband_sample_t<D>(d.data, e0, d.pol, d.ri, dec, a0, b0,
                                        a1, b1);
            float c0 = 0.0F;
            float c1 = 0.0F;
            if constexpr (D == BasebandDec::kF32 ||
                          D == BasebandDec::kGeneric) {
                if (dec.nbits == 32U) {
                    auto sanitize = [](float& v) -> float {
                        if ((__float_as_uint(v) & 0x7F800000U) == 0x7F800000U) {
                            v = 0.0F;
                            return 1.0F;
                        }
                        return 0.0F;
                    };
                    c0 = sanitize(a0) + sanitize(b0);
                    c1 = sanitize(a1) + sanitize(b1);
                } else {
                    c0 =
                        static_cast<float>((a0 <= level_lo) + (a0 >= level_hi) +
                                           (b0 <= level_lo) + (b0 >= level_hi));
                    c1 =
                        static_cast<float>((a1 <= level_lo) + (a1 >= level_hi) +
                                           (b1 <= level_lo) + (b1 >= level_hi));
                }
            } else {
                c0 = static_cast<float>((a0 <= level_lo) + (a0 >= level_hi) +
                                        (b0 <= level_lo) + (b0 >= level_hi));
                c1 = static_cast<float>((a1 <= level_lo) + (a1 >= level_hi) +
                                        (b1 <= level_lo) + (b1 >= level_hi));
            }
            dst[i]        = {a0, im_sign * b0};
            dst[nbin + i] = {a1, im_sign * b1};
            if (i < own) {
                acc[0] += c0;
                acc[1] += c1;
                acc[2] += a0;
                acc[3] += a1;
                acc[4] += b0;
                acc[5] += b1;
                acc[6] += (a0 * a0) + (b0 * b0);
                acc[7] += (a1 * a1) + (b1 * b1);
            }
        }
        const float v = fourier_gpu::warp_sum_slots(acc);
        if (lane % (32U / kStatsSlots) == 0) {
            partials[(((((row * gridDim.x) + blockIdx.x) * kWarps) + warp) *
                      kStatsSlots) +
                     (lane / (32U / kStatsSlots))] = v;
        }
    }
}

// Thread block s: the (kStatsSlots) statistics of subband s, in double, from
// its nper = nfft * ntile * kWarps partial groups.
__global__ void stats_kernel(const float* __restrict__ partials,
                             uint64_t nper,
                             double* __restrict__ stats) {
    __shared__ double red[kStatsSlots][fourier_gpu::kBlock];
    const float* p          = partials + (blockIdx.x * nper * kStatsSlots);
    double acc[kStatsSlots] = {};
    for (uint64_t g = threadIdx.x; g < nper; g += blockDim.x) {
#pragma unroll
        for (uint64_t q = 0; q < kStatsSlots; ++q) {
            acc[q] += static_cast<double>(p[(g * kStatsSlots) + q]);
        }
    }
#pragma unroll
    for (uint64_t q = 0; q < kStatsSlots; ++q) {
        red[q][threadIdx.x] = acc[q];
    }
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h /= 2) {
        if (threadIdx.x < h) {
#pragma unroll
            for (uint64_t q = 0; q < kStatsSlots; ++q) {
                red[q][threadIdx.x] += red[q][threadIdx.x + h];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < kStatsSlots) {
        stats[(blockIdx.x * kStatsSlots) + threadIdx.x] = red[threadIdx.x][0];
    }
}

} // namespace

class BasebandUnpackerCUDA::Impl {
public:
    Impl(const BasebandFormat& format,
         std::span<const SizeType> subband_groups,
         SizeType nbin,
         SizeType nfft,
         SizeType noverlap,
         int device_id)
        : m_format(format),
          m_groups(subband_groups.begin(), subband_groups.end()),
          m_nbin(nbin),
          m_nfft(nfft),
          m_noverlap(noverlap),
          m_device_id(device_id),
          m_desc_stage(device_id) {
        if (m_groups.empty() || noverlap >= (nbin + 1) / 2 || nfft == 0) {
            throw std::invalid_argument(fmt::format(
                "BasebandUnpackerCUDA: invalid geometry (groups={}, nbin={}, "
                "noverlap={}, nfft={})",
                m_groups.size(), nbin, noverlap, nfft));
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        m_step   = m_nbin - (2 * m_noverlap);
        m_nsamps = (m_nfft * m_step) + (2 * m_noverlap);
        m_nsub   = 0;
        m_strides.reserve(m_groups.size());
        for (const auto g : m_groups) {
            if (g == 0) {
                throw std::invalid_argument(
                    "BasebandUnpackerCUDA: subband_groups entries must be "
                    "positive");
            }
            m_strides.push_back(baseband_strides(m_format, m_nsamps, g));
            m_nsub += g;
        }
        {
            // The encoding's extreme levels (clip counts).
            const auto table = make_decode_table(m_format);
            m_level_lo       = table.value[0][0];
            m_level_hi       = m_level_lo;
            for (const auto& byte : table.value) {
                for (SizeType k = 0; k < table.per_byte; ++k) {
                    m_level_lo = std::min(m_level_lo, byte[k]);
                    m_level_hi = std::max(m_level_hi, byte[k]);
                }
            }
            if (m_format.nbits == 32) { // float32: no clipping levels
                m_level_lo = std::numeric_limits<float>::lowest();
                m_level_hi = std::numeric_limits<float>::max();
            }
        }
        m_stats.reserve(m_nsub * kStatsSlots);
        m_partials.reserve_zeroed(m_nsub * m_nfft * ntiles() * kWarps *
                                  kStatsSlots);
        m_desc_h.resize(m_nsub);
        m_desc.reserve(m_nsub);
    }

    SizeType block_nsamps() const noexcept { return m_nsamps; }
    SizeType input_size(SizeType igroup) const {
        return baseband_block_bytes(m_format, m_nsamps, m_groups.at(igroup));
    }
    SizeType output_size() const noexcept {
        return m_nsub * m_nfft * 2 * m_nbin;
    }
    SizeType memory_bytes() const noexcept {
        return m_desc.bytes() + m_stats.bytes() + m_partials.bytes();
    }

    void execute(std::span<const cuda::std::span<const uint8_t>> groups,
                 cuda::std::span<ComplexTypeGPU> out,
                 cudaStream_t stream) {
        prepare(groups, stream, {});
        unpack(out, 0, m_nsub, stream);
    }

    void prepare(std::span<const cuda::std::span<const uint8_t>> groups,
                 cudaStream_t stream,
                 std::span<const SizeType> valid) {
        if (!valid.empty() && valid.size() != m_nsub) {
            throw std::invalid_argument(fmt::format(
                "BasebandUnpackerCUDA: {} valid counts, expected {} (nsub)",
                valid.size(), m_nsub));
        }
        if (groups.size() != m_groups.size()) {
            throw std::invalid_argument(
                fmt::format("CohFDMT: expected {} input group(s), got {}",
                            m_groups.size(), groups.size()));
        }
        SizeType isub = 0;
        for (SizeType g = 0; g < groups.size(); ++g) {
            if (groups[g].size() != input_size(g)) {
                throw std::invalid_argument(fmt::format(
                    "CohFDMT: input group {} has {} bytes, expected {}", g,
                    groups[g].size(), input_size(g)));
            }
            const auto& st = m_strides[g];
            for (SizeType s = 0; s < m_groups[g]; ++s, ++isub) {
                // Descriptors in ascending frequency; isub is the input's
                // order.
                const SizeType k =
                    m_format.descending ? m_nsub - 1 - isub : isub;
                m_desc_h[k] = {.data = groups[g].data(),
                               .base = s * st.freq,
                               .pol  = st.pol,
                               .ri   = st.ri,
                               .time = st.time,
                               .valid =
                                   valid.empty()
                                       ? std::numeric_limits<uint64_t>::max()
                                       : valid[k]};
            }
        }
        m_desc_stage.upload(m_desc.data(), m_desc_h.data(), m_nsub, stream,
                            "BasebandUnpackerCUDA: descriptor upload failed");
    }

    const double* stats(cudaStream_t stream) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        stats_kernel<<<static_cast<unsigned>(m_nsub), fourier_gpu::kBlock, 0,
                       stream>>>(m_partials.data(), m_nfft * ntiles() * kWarps,
                                 m_stats.data());
        gpu_utils::check_last_gpu_error("BasebandUnpackerCUDA: stats kernel");
        return m_stats.data();
    }

    // Thread blocks (tiles) per FFT block row.
    [[nodiscard]] SizeType ntiles() const noexcept {
        const auto per = kStatsPer * fourier_gpu::kBlock;
        return (m_nbin + per - 1) / per;
    }

    void unpack(cuda::std::span<ComplexTypeGPU> out,
                SizeType sub_begin,
                SizeType sub_end,
                cudaStream_t stream) {
        if (out.size() != output_size()) {
            throw std::invalid_argument(fmt::format(
                "BasebandUnpackerCUDA: output has {} elements, expected {}",
                out.size(), output_size()));
        }
        if (sub_begin > sub_end || sub_end > m_nsub) {
            throw std::invalid_argument(fmt::format(
                "BasebandUnpackerCUDA: subband range [{}, {}) out of [0, {})",
                sub_begin, sub_end, m_nsub));
        }
        if (sub_begin == sub_end) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto nsub = sub_end - sub_begin;
        const auto rows = nsub * m_nfft;
        const dim3 grid(static_cast<unsigned>(ntiles()),
                        static_cast<unsigned>(
                            std::min<SizeType>(rows, fourier_gpu::kMaxGridY)));
        const auto dec_params = make_decode_params(m_format);
        const float im_sign   = m_format.lower_sideband ? -1.0F : 1.0F;
        auto* out_f2          = reinterpret_cast<float2*>(out.data());
        auto launch           = [&]<BasebandDec D>() {
            unpack_kernel<D><<<grid, fourier_gpu::kBlock, 0, stream>>>(
                m_desc.data(), dec_params, im_sign, m_level_lo, m_level_hi,
                sub_begin, nsub, m_nfft, m_nbin, m_step, out_f2,
                m_partials.data());
        };
        BasebandDec mode = classify_baseband_dec(m_format, m_strides[0]);
        for (SizeType g = 1; g < m_strides.size(); ++g) {
            if (classify_baseband_dec(m_format, m_strides[g]) != mode) {
                mode = BasebandDec::kGeneric;
                break;
            }
        }
        switch (mode) {
        case BasebandDec::kS8:
            launch.template operator()<BasebandDec::kS8>();
            break;
        case BasebandDec::kU8:
            launch.template operator()<BasebandDec::kU8>();
            break;
        case BasebandDec::kB2:
            launch.template operator()<BasebandDec::kB2>();
            break;
        case BasebandDec::kB4:
            launch.template operator()<BasebandDec::kB4>();
            break;
        case BasebandDec::kF32:
            launch.template operator()<BasebandDec::kF32>();
            break;
        case BasebandDec::kGeneric:
            launch.template operator()<BasebandDec::kGeneric>();
            break;
        }
        gpu_utils::check_last_gpu_error("BasebandUnpackerCUDA: unpack kernel");
    }

private:
    BasebandFormat m_format;
    std::vector<SizeType> m_groups;
    SizeType m_nbin;
    SizeType m_nfft;
    SizeType m_noverlap;
    int m_device_id;
    SizeType m_step{};
    SizeType m_nsamps{};
    SizeType m_nsub{};
    std::vector<BasebandStrides> m_strides;
    std::vector<SubbandDesc> m_desc_h;
    fourier_gpu::DevBuf<SubbandDesc> m_desc;
    gpu_utils::PinnedStage<SubbandDesc> m_desc_stage;
    fourier_gpu::DevBuf<double> m_stats;   // (nsub, kStatsSlots)
    fourier_gpu::DevBuf<float> m_partials; // (nsub, nfft, tile, warp, slot)
    float m_level_lo{};
    float m_level_hi{};
};

BasebandUnpackerCUDA::BasebandUnpackerCUDA(
    const BasebandFormat& format,
    std::span<const SizeType> subband_groups,
    SizeType nbin,
    SizeType nfft,
    SizeType noverlap,
    int device_id)
    : m_impl(std::make_unique<Impl>(
          format, subband_groups, nbin, nfft, noverlap, device_id)) {}
BasebandUnpackerCUDA::~BasebandUnpackerCUDA() = default;
BasebandUnpackerCUDA::BasebandUnpackerCUDA(BasebandUnpackerCUDA&&) noexcept =
    default;
BasebandUnpackerCUDA&
BasebandUnpackerCUDA::operator=(BasebandUnpackerCUDA&&) noexcept = default;
SizeType BasebandUnpackerCUDA::block_nsamps() const noexcept {
    return m_impl->block_nsamps();
}
SizeType BasebandUnpackerCUDA::input_size(SizeType igroup) const {
    return m_impl->input_size(igroup);
}
SizeType BasebandUnpackerCUDA::output_size() const noexcept {
    return m_impl->output_size();
}
SizeType BasebandUnpackerCUDA::memory_bytes() const noexcept {
    return m_impl->memory_bytes();
}
const double* BasebandUnpackerCUDA::stats(cudaStream_t stream) {
    return m_impl->stats(stream);
}
void BasebandUnpackerCUDA::execute(
    std::span<const cuda::std::span<const uint8_t>> groups,
    cuda::std::span<ComplexTypeGPU> out,
    cudaStream_t stream) {
    m_impl->execute(groups, out, stream);
}
void BasebandUnpackerCUDA::prepare(
    std::span<const cuda::std::span<const uint8_t>> groups,
    cudaStream_t stream,
    std::span<const SizeType> valid) {
    m_impl->prepare(groups, stream, valid);
}
void BasebandUnpackerCUDA::unpack(cuda::std::span<ComplexTypeGPU> out,
                                  SizeType sub_begin,
                                  SizeType sub_end,
                                  cudaStream_t stream) {
    m_impl->unpack(out, sub_begin, sub_end, stream);
}

} // namespace dmt::utils
