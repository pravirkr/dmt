#include "dmt/algorithms/baseband_dechirp.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <omp.h>

#include "dmt/common/types.hpp"

#include "dmt/baseband_dechirp_common.hpp"
#include "dmt/baseband_layout.hpp"
#include "dmt/engines.hpp"
#include "dmt/fft.hpp"
#include "dmt/planned_vector.hpp"
#include "dmt/simd_math.hpp"

namespace dmt::algorithms {

namespace {

template <bool Signed> inline float decode8(uint8_t b) noexcept {
    if constexpr (Signed) {
        return static_cast<float>(static_cast<int8_t>(b));
    } else {
        return static_cast<float>(b) - 128.0F;
    }
}

class BasebandDechirpCpuEngine final : public detail::BasebandDechirpEngine {
public:
    BasebandDechirpCpuEngine(const detail::BasebandDechirpGeometry& geom,
                             const detail::BasebandDechirpEngineConfig& cfg)
        : m_geom(geom),
          m_nthreads(std::max(1, cfg.exec.nthreads)),
          m_table(utils::make_decode_table(geom.config.format)),
          m_im_sign(geom.config.format.lower_sideband ? -1.0F : 1.0F),
          m_stride(utils::fft_row_stride<ComplexType>(geom.nbin)),
          m_fwd(utils::FFTKind::kC2CForward, geom.nbin, 2, m_stride, m_stride),
          m_inv(utils::FFTKind::kC2CBackward, geom.nbin, 2, m_stride, m_stride),
          m_allocated(!cfg.defer_allocation) {
        m_deferred.defer(cfg.defer_allocation);
        const auto nt = static_cast<SizeType>(m_nthreads);
        m_deferred.resize(m_scratch, nt * 2 * m_stride);
    }

    void allocate() override {
        if (m_allocated) {
            return;
        }
        const auto planned = memory_usage();
        m_deferred.materialize();
        m_allocated    = true;
        const auto got = memory_usage();
        if (got.workspace != planned.workspace) {
            throw std::logic_error(
                "BasebandDechirp (cpu): allocated memory differs from the "
                "plan");
        }
    }

    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<ComplexType> out) override {
        detail::validate_dechirp_groups(m_geom, groups);
        detail::validate_dechirp_output(m_geom, out.size());

        const auto nsub          = m_geom.config.nsub;
        const auto nbin          = m_geom.nbin;
        const auto half          = (nbin + 1) / 2;
        const auto noverlap      = m_geom.noverlap;
        const auto step          = m_geom.step;
        const auto block_nsamps  = m_geom.block_nsamps;
        const auto output_nsamps = m_geom.output_nsamps;
        const auto nfft          = m_geom.nfft;
        const bool desc          = m_geom.config.format.descending;
        const double bw_sub      = static_cast<double>(m_geom.config.bw_sub);
        const double bw_bin      = bw_sub / static_cast<double>(nbin);
        const double inv_bw_sub  = 1.0 / bw_sub;
        const float inv_nbin     = 1.0F / static_cast<float>(nbin);
        const SizeType scratch_per_thread = 2 * m_stride;
        const SizeType total_tasks        = nsub * nfft;

        ComplexType* scratch_all = m_scratch.data();
        ComplexType* out_ptr     = out.data();

#pragma omp parallel num_threads(m_nthreads)
        {
            const auto tid       = static_cast<SizeType>(omp_get_thread_num());
            ComplexType* scratch = scratch_all + (tid * scratch_per_thread);
            ComplexType* pol0    = scratch;
            ComplexType* pol1    = scratch + m_stride;

#pragma omp for schedule(static)
            for (SizeType task = 0; task < total_tasks; ++task) {
                const SizeType s    = task / nfft;
                const SizeType j    = task % nfft;
                const SizeType m    = desc ? (nsub - 1 - s) : s;
                const SizeType g    = m_geom.sub_group[m];
                const auto& st      = m_geom.strides[g];
                const uint8_t* data = groups[g].data();
                const SizeType sub_base =
                    (m - m_geom.group_offset[g]) * st.freq;

                const SizeType out_start = j * step;
                const bool last          = (j + 1 == nfft);
                const SizeType keep = last ? (output_nsamps - out_start) : step;
                const SizeType in_start =
                    last ? (block_nsamps - nbin) : out_start;
                const SizeType keep_offset =
                    last ? (nbin - noverlap - keep) : noverlap;

                decode_block(data, sub_base + (in_start * st.time), st, pol0,
                             pol1);
                m_fwd.c2c(scratch);

                const double fc    = m_geom.f_sub[s];
                const double coeff = m_geom.chirp_coeff[s];
                const double r_s   = m_geom.r_sub[s];
                apply_chirp(pol0, pol1, nbin, half, bw_bin, inv_bw_sub, fc,
                            coeff, r_s, inv_nbin);

                m_inv.c2c(scratch);

                // Write contiguous FTPRI complex64: (s, out_start + t, pol).
                ComplexType* dst =
                    out_ptr + (((s * output_nsamps) + out_start) * 2);
                const ComplexType* src0 = pol0 + keep_offset;
                const ComplexType* src1 = pol1 + keep_offset;
                for (SizeType t = 0; t < keep; ++t) {
                    dst[2 * t]       = src0[t];
                    dst[(2 * t) + 1] = src1[t];
                }
            }
        }
    }

    [[nodiscard]] BasebandDechirpMemoryUsage
    memory_usage() const noexcept override {
        const SizeType scratch_bytes =
            m_deferred.size(m_scratch) * sizeof(ComplexType);
        const SizeType table_bytes = sizeof(utils::BasebandDecodeTable);
        return {.workspace = scratch_bytes + table_bytes,
                .output    = m_geom.output_size * sizeof(ComplexType)};
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return Backend::kCPU;
    }

private:
    static void apply_chirp(ComplexType* __restrict__ pol0,
                            ComplexType* __restrict__ pol1,
                            SizeType nbin,
                            SizeType half,
                            double bw_bin,
                            double inv_bw_sub,
                            double fc,
                            double coeff,
                            double r_s,
                            float inv_nbin) noexcept {
        const auto nbin_d = static_cast<double>(nbin);
        for (SizeType b = 0; b < nbin; ++b) {
            const double kk = b < half ? static_cast<double>(b)
                                       : static_cast<double>(b) - nbin_d;
            const double fp = kk * bw_bin;
            const double phi =
                (coeff * fp * fp / (fc + fp)) - (fp * inv_bw_sub * r_s);
            const auto turn = static_cast<float>(phi - std::nearbyint(phi));
            float sn        = 0.0F;
            float cs        = 0.0F;
            simd::sincos_turns(turn, sn, cs);
            const float hr = cs * inv_nbin;
            const float hi = sn * inv_nbin;

            const float a0 = pol0[b].real();
            const float b0 = pol0[b].imag();
            pol0[b]        = {(a0 * hr) - (b0 * hi), (a0 * hi) + (b0 * hr)};

            const float a1 = pol1[b].real();
            const float b1 = pol1[b].imag();
            pol1[b]        = {(a1 * hr) - (b1 * hi), (a1 * hi) + (b1 * hr)};
        }
    }

    void decode_block(const uint8_t* data,
                      SizeType base,
                      const utils::BasebandStrides& st,
                      ComplexType* pol0,
                      ComplexType* pol1) const noexcept {
        const auto nbin  = m_geom.nbin;
        const auto nbits = m_geom.config.format.nbits;
        const bool sign  = m_geom.config.format.is_signed;
        const float ims  = m_im_sign;

        if (nbits == 32) {
            const auto* f = reinterpret_cast<const float*>(data);
            for (SizeType i = 0; i < nbin; ++i) {
                const SizeType e0 = base + (i * st.time);
                const SizeType e1 = e0 + st.pol;
                pol0[i]           = {f[e0], ims * f[e0 + st.ri]};
                pol1[i]           = {f[e1], ims * f[e1 + st.ri]};
            }
            return;
        }
        if (nbits == 8) {
            if (st.ri == 1 && st.pol == 2 && st.time == 4) {
                const uint8_t* p = data + base;
                if (sign) {
                    for (SizeType i = 0; i < nbin; ++i) {
                        pol0[i] = {decode8<true>(p[4 * i]),
                                   ims * decode8<true>(p[(4 * i) + 1])};
                        pol1[i] = {decode8<true>(p[(4 * i) + 2]),
                                   ims * decode8<true>(p[(4 * i) + 3])};
                    }
                } else {
                    for (SizeType i = 0; i < nbin; ++i) {
                        pol0[i] = {decode8<false>(p[4 * i]),
                                   ims * decode8<false>(p[(4 * i) + 1])};
                        pol1[i] = {decode8<false>(p[(4 * i) + 2]),
                                   ims * decode8<false>(p[(4 * i) + 3])};
                    }
                }
                return;
            }
            if (sign) {
                for (SizeType i = 0; i < nbin; ++i) {
                    const SizeType e0 = base + (i * st.time);
                    const SizeType e1 = e0 + st.pol;
                    pol0[i]           = {decode8<true>(data[e0]),
                                         ims * decode8<true>(data[e0 + st.ri])};
                    pol1[i]           = {decode8<true>(data[e1]),
                                         ims * decode8<true>(data[e1 + st.ri])};
                }
            } else {
                for (SizeType i = 0; i < nbin; ++i) {
                    const SizeType e0 = base + (i * st.time);
                    const SizeType e1 = e0 + st.pol;
                    pol0[i] = {decode8<false>(data[e0]),
                               ims * decode8<false>(data[e0 + st.ri])};
                    pol1[i] = {decode8<false>(data[e1]),
                               ims * decode8<false>(data[e1 + st.ri])};
                }
            }
            return;
        }

        // Sub-byte packed 2-bit or 4-bit via LUT.
        const SizeType per = 8 / nbits;
        const auto lut     = [&](SizeType e) noexcept -> float {
            return m_table.value[data[e / per]][e % per];
        };
        for (SizeType i = 0; i < nbin; ++i) {
            const SizeType e0 = base + (i * st.time);
            const SizeType e1 = e0 + st.pol;
            pol0[i]           = {lut(e0), ims * lut(e0 + st.ri)};
            pol1[i]           = {lut(e1), ims * lut(e1 + st.ri)};
        }
    }

    const detail::BasebandDechirpGeometry& m_geom;
    int m_nthreads;
    utils::BasebandDecodeTable m_table;
    float m_im_sign;
    SizeType m_stride;
    utils::FFTWRowPlan m_fwd;
    utils::FFTWRowPlan m_inv;
    utils::FFTVector<ComplexType> m_scratch;
    planned::HostPlan m_deferred;
    bool m_allocated{false};
};

} // namespace

namespace detail {

std::unique_ptr<BasebandDechirpEngine>
make_baseband_dechirp_cpu(const BasebandDechirpGeometry& geom,
                          const BasebandDechirpEngineConfig& cfg) {
    return std::make_unique<BasebandDechirpCpuEngine>(geom, cfg);
}

} // namespace detail

} // namespace dmt::algorithms
