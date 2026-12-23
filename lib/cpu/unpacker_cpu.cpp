#include "dmt/unpacker.hpp"

#include <algorithm>
#include <bit>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>

#include "dmt/baseband_decode.hpp"
#include "dmt/baseband_layout.hpp"

namespace dmt::utils {

class BasebandUnpackerCPU::Impl {
public:
    Impl(const BasebandFormat& format,
         std::span<const SizeType> subband_groups,
         SizeType nbin,
         SizeType nfft,
         SizeType noverlap,
         int nthreads)
        : m_format(format),
          m_groups(subband_groups.begin(), subband_groups.end()),
          m_nbin(nbin),
          m_nfft(nfft),
          m_noverlap(noverlap),
          m_nthreads(std::max(1, nthreads)),
          m_table(make_decode_table(format)) {
        // The encoding's extreme levels (clip counts; float32 has none).
        m_level_lo = m_table.value[0][0];
        m_level_hi = m_level_lo;
        for (const auto& byte : m_table.value) {
            for (SizeType k = 0; k < m_table.per_byte; ++k) {
                m_level_lo = std::min(m_level_lo, byte[k]);
                m_level_hi = std::max(m_level_hi, byte[k]);
            }
        }
        if (format.nbits == 32) {
            m_level_lo = std::numeric_limits<float>::lowest();
            m_level_hi = std::numeric_limits<float>::max();
        }
        if (m_groups.empty() || noverlap >= (nbin + 1) / 2 || nfft == 0) {
            throw std::invalid_argument(fmt::format(
                "BasebandUnpackerCPU: invalid geometry (groups={}, nbin={}, "
                "noverlap={}, nfft={})",
                m_groups.size(), nbin, noverlap, nfft));
        }
        m_step          = m_nbin - (2 * m_noverlap);
        m_nsamps        = (m_nfft * m_step) + (2 * m_noverlap);
        SizeType offset = 0;
        for (const auto g : m_groups) {
            if (g == 0) {
                throw std::invalid_argument(
                    "BasebandUnpackerCPU: subband_groups entries must be "
                    "positive");
            }
            for (SizeType s = 0; s < g; ++s) {
                m_sub_group.push_back(m_group_offset.size());
            }
            m_group_offset.push_back(offset);
            m_strides.push_back(baseband_strides(m_format, m_nsamps, g));
            offset += g;
        }
        m_nsub = offset;
    }

    SizeType block_nsamps() const noexcept { return m_nsamps; }
    SizeType input_size(SizeType igroup) const {
        return baseband_block_bytes(m_format, m_nsamps, m_groups.at(igroup));
    }
    SizeType output_size() const noexcept {
        return m_nsub * m_nfft * 2 * m_nbin;
    }

    void validate(std::span<const std::span<const uint8_t>> groups) const {
        if (groups.size() != m_groups.size()) {
            throw std::invalid_argument(
                fmt::format("CohFDMT: expected {} input group(s), got {}",
                            m_groups.size(), groups.size()));
        }
        for (SizeType g = 0; g < groups.size(); ++g) {
            if (groups[g].size() != input_size(g)) {
                throw std::invalid_argument(fmt::format(
                    "CohFDMT: input group {} has {} bytes, expected {} "
                    "(block_nsamps={} x {} subbands x 4 x {} bits / 8)",
                    g, groups[g].size(), input_size(g), m_nsamps, m_groups[g],
                    m_format.nbits));
            }
        }
    }

    void unpack_block(std::span<const std::span<const uint8_t>> groups,
                      SizeType isub,
                      SizeType ifft,
                      ComplexType* pol0,
                      ComplexType* pol1,
                      BasebandRawStats* stats,
                      SizeType valid) const noexcept {
        // isub counts up in frequency; m is its place in the input's order.
        const SizeType m    = m_format.descending ? m_nsub - 1 - isub : isub;
        const SizeType g    = m_sub_group[m];
        const auto& st      = m_strides[g];
        const uint8_t* data = groups[g].data();
        const SizeType base =
            ((m - m_group_offset[g]) * st.freq) + (ifft * m_step * st.time);
        decode_block(data, base, st, pol0, pol1);
        // Samples of this FFT block that are data.
        const SizeType start = ifft * m_step;
        const SizeType have =
            valid > start ? std::min(m_nbin, valid - start) : 0;
        std::fill(pol0 + have, pol0 + m_nbin, ComplexType{});
        std::fill(pol1 + have, pol1 + m_nbin, ComplexType{});
        const SizeType own =
            std::min(ifft + 1 == m_nfft ? m_nbin : m_step, have);
        if (m_format.nbits == 32) {
            const uint64_t c0 = sanitize_f32(pol0, have, own);
            const uint64_t c1 = sanitize_f32(pol1, have, own);
            if (stats != nullptr) {
                stats->clips[0] += c0;
                stats->clips[1] += c1;
            }
        }
        if (stats != nullptr) {
            accumulate(pol0, own, *stats, 0);
            accumulate(pol1, own, *stats, 1);
        }
        if (m_format.lower_sideband) {
            // Lower sideband: conjugating the voltages turns the spectrum
            // back to upper sideband (exact: a sign flip).
            for (SizeType i = 0; i < m_nbin; ++i) {
                pol0[i] = std::conj(pol0[i]);
                pol1[i] = std::conj(pol1[i]);
            }
        }
    }

    // Replace non-finite float32 samples with 0 across [0, have) so FFTs are
    // never poisoned, and count non-finite components within [0, own) as clips.
    static uint64_t
    sanitize_f32(ComplexType* x, SizeType have, SizeType own) noexcept {
        uint64_t clips = 0;
        for (SizeType i = 0; i < have; ++i) {
            float a       = x[i].real();
            float b       = x[i].imag();
            bool modified = false;
            if ((std::bit_cast<uint32_t>(a) & 0x7F800000U) == 0x7F800000U) {
                a        = 0.0F;
                modified = true;
                if (i < own) {
                    ++clips;
                }
            }
            if ((std::bit_cast<uint32_t>(b) & 0x7F800000U) == 0x7F800000U) {
                b        = 0.0F;
                modified = true;
                if (i < own) {
                    ++clips;
                }
            }
            if (modified) {
                x[i] = {a, b};
            }
        }
        return clips;
    }

    // Float sums over chunks of kStatsChunk samples (exact for 8-bit data:
    // 256 x 2 x 128^2 < 2^24; vectorises 16 wide), double across chunks.
    static constexpr SizeType kStatsChunk = 256;

    void accumulate(const ComplexType* x,
                    SizeType n,
                    BasebandRawStats& st,
                    SizeType p) const noexcept {
        const auto* v     = reinterpret_cast<const float*>(x);
        const float lo    = m_level_lo;
        const float hi    = m_level_hi;
        const bool is_f32 = m_format.nbits == 32;
        double clips      = 0.0;
        double re         = 0.0;
        double im         = 0.0;
        double pw         = 0.0;
        if (is_f32) {
            for (SizeType k0 = 0; k0 < n; k0 += kStatsChunk) {
                const float* __restrict__ c = v + (2 * k0);
                const SizeType len          = std::min(kStatsChunk, n - k0);
                float fr                    = 0.0F;
                float fi                    = 0.0F;
                float fp                    = 0.0F;
#pragma omp simd reduction(+ : fr, fi, fp)
                for (SizeType i = 0; i < len; ++i) {
                    const float a = c[2 * i];
                    const float b = c[(2 * i) + 1];
                    fr += a;
                    fi += b;
                    fp += (a * a) + (b * b);
                }
                re += static_cast<double>(fr);
                im += static_cast<double>(fi);
                pw += static_cast<double>(fp);
            }
        } else {
            for (SizeType k0 = 0; k0 < n; k0 += kStatsChunk) {
                const float* __restrict__ c = v + (2 * k0);
                const SizeType len          = std::min(kStatsChunk, n - k0);
                float fc                    = 0.0F;
                float fr                    = 0.0F;
                float fi                    = 0.0F;
                float fp                    = 0.0F;
#pragma omp simd reduction(+ : fc, fr, fi, fp)
                for (SizeType i = 0; i < len; ++i) {
                    const float a = c[2 * i];
                    const float b = c[(2 * i) + 1];
                    fc += static_cast<float>(a <= lo) +
                          static_cast<float>(a >= hi) +
                          static_cast<float>(b <= lo) +
                          static_cast<float>(b >= hi);
                    fr += a;
                    fi += b;
                    fp += (a * a) + (b * b);
                }
                clips += static_cast<double>(fc);
                re += static_cast<double>(fr);
                im += static_cast<double>(fi);
                pw += static_cast<double>(fp);
            }
        }
        st.clips[p] += static_cast<uint64_t>(clips);
        st.sum_re[p] += re;
        st.sum_im[p] += im;
        st.power[p] += pw;
    }

    void decode_block(const uint8_t* data,
                      SizeType base,
                      const BasebandStrides& st,
                      ComplexType* pol0,
                      ComplexType* pol1) const noexcept {
        decode_baseband_block(m_format, m_table, data, base, st, m_nbin, 1.0F,
                              pol0, pol1);
    }

    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<ComplexType> out) const {
        validate(groups);
        if (out.size() != output_size()) {
            throw std::invalid_argument(fmt::format(
                "BasebandUnpackerCPU: output has {} elements, expected {}",
                out.size(), output_size()));
        }
        const auto nrows     = m_nsub * m_nfft;
        ComplexType* out_ptr = out.data();
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
        for (SizeType row = 0; row < nrows; ++row) {
            ComplexType* dst = out_ptr + (row * 2 * m_nbin);
            unpack_block(groups, row / m_nfft, row % m_nfft, dst, dst + m_nbin,
                         nullptr, std::numeric_limits<SizeType>::max());
        }
    }

private:
    BasebandFormat m_format;
    std::vector<SizeType> m_groups;
    std::vector<SizeType> m_group_offset;
    std::vector<SizeType> m_sub_group;
    std::vector<BasebandStrides> m_strides;
    SizeType m_nbin;
    SizeType m_nfft;
    SizeType m_noverlap;
    SizeType m_step{};
    SizeType m_nsamps{};
    SizeType m_nsub{};
    int m_nthreads;
    BasebandDecodeTable m_table;
    float m_level_lo{};
    float m_level_hi{};
};

BasebandUnpackerCPU::BasebandUnpackerCPU(
    const BasebandFormat& format,
    std::span<const SizeType> subband_groups,
    SizeType nbin,
    SizeType nfft,
    SizeType noverlap,
    int nthreads)
    : m_impl(std::make_unique<Impl>(
          format, subband_groups, nbin, nfft, noverlap, nthreads)) {}
BasebandUnpackerCPU::~BasebandUnpackerCPU() = default;
BasebandUnpackerCPU::BasebandUnpackerCPU(BasebandUnpackerCPU&&) noexcept =
    default;
BasebandUnpackerCPU&
BasebandUnpackerCPU::operator=(BasebandUnpackerCPU&&) noexcept = default;
SizeType BasebandUnpackerCPU::block_nsamps() const noexcept {
    return m_impl->block_nsamps();
}
SizeType BasebandUnpackerCPU::input_size(SizeType igroup) const {
    return m_impl->input_size(igroup);
}
SizeType BasebandUnpackerCPU::output_size() const noexcept {
    return m_impl->output_size();
}
void BasebandUnpackerCPU::validate(
    std::span<const std::span<const uint8_t>> groups) const {
    m_impl->validate(groups);
}
void BasebandUnpackerCPU::unpack_block(
    std::span<const std::span<const uint8_t>> groups,
    SizeType isub,
    SizeType ifft,
    ComplexType* pol0,
    ComplexType* pol1,
    BasebandRawStats* stats,
    SizeType valid) const noexcept {
    m_impl->unpack_block(groups, isub, ifft, pol0, pol1, stats, valid);
}
void BasebandUnpackerCPU::execute(
    std::span<const std::span<const uint8_t>> groups,
    std::span<ComplexType> out) const {
    m_impl->execute(groups, out);
}

} // namespace dmt::utils
