#include "dmt/algorithms/baseband_dechirp.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <omp.h>

#include "dmt/common/types.hpp"

#include "dmt/baseband_dechirp_common.hpp"
#include "dmt/baseband_decode.hpp"
#include "dmt/baseband_layout.hpp"
#include "dmt/engines.hpp"
#include "dmt/fft.hpp"
#include "dmt/planned_vector.hpp"
#include "dmt/simd_math.hpp"

namespace dmt::algorithms {

namespace {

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
        m_deferred.resize(m_chirp_buf, nt * m_stride);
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
        ComplexType* chirp_all   = m_chirp_buf.data();
        ComplexType* out_ptr     = out.data();

#pragma omp parallel num_threads(m_nthreads)
        {
            const auto tid       = static_cast<SizeType>(omp_get_thread_num());
            ComplexType* scratch = scratch_all + (tid * scratch_per_thread);
            ComplexType* pol0    = scratch;
            ComplexType* pol1    = scratch + m_stride;
            ComplexType* chirp   = chirp_all + (tid * m_stride);
            SizeType cached_sub  = std::numeric_limits<SizeType>::max();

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

                utils::decode_baseband_block(m_geom.config.format, m_table,
                                             data,
                                             sub_base + (in_start * st.time),
                                             st, nbin, m_im_sign, pol0, pol1);
                m_fwd.c2c(scratch);

                if (s != cached_sub) {
                    build_chirp(chirp, nbin, half, bw_bin, inv_bw_sub,
                                m_geom.f_sub[s], m_geom.chirp_coeff[s],
                                m_geom.r_sub[s], inv_nbin);
                    cached_sub = s;
                }
                multiply_chirp(pol0, pol1, chirp, nbin);

                m_inv.c2c(scratch);

                // Write contiguous FTPRI complex64: (s, out_start + t, pol).
                auto* dst = reinterpret_cast<float*>(
                    out_ptr + (((s * output_nsamps) + out_start) * 2));
                const auto* src0 =
                    reinterpret_cast<const float*>(pol0 + keep_offset);
                const auto* src1 =
                    reinterpret_cast<const float*>(pol1 + keep_offset);
#pragma omp simd
                for (SizeType t = 0; t < keep; ++t) {
                    dst[4 * t]       = src0[2 * t];
                    dst[(4 * t) + 1] = src0[(2 * t) + 1];
                    dst[(4 * t) + 2] = src1[2 * t];
                    dst[(4 * t) + 3] = src1[(2 * t) + 1];
                }
            }
        }
    }

    [[nodiscard]] BasebandDechirpMemoryUsage
    memory_usage() const noexcept override {
        const SizeType scratch_bytes =
            (m_deferred.size(m_scratch) + m_deferred.size(m_chirp_buf)) *
            sizeof(ComplexType);
        const SizeType table_bytes = sizeof(utils::BasebandDecodeTable);
        return {.workspace = scratch_bytes + table_bytes,
                .output    = m_geom.output_size * sizeof(ComplexType)};
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return Backend::kCPU;
    }

private:
    static void build_chirp(ComplexType* __restrict__ chirp,
                            SizeType nbin,
                            SizeType half,
                            double bw_bin,
                            double inv_bw_sub,
                            double fc,
                            double coeff,
                            double r_s,
                            float inv_nbin) noexcept {
        auto* out         = reinterpret_cast<float*>(chirp);
        const auto nbin_d = static_cast<double>(nbin);
#pragma omp simd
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
            out[2 * b]       = cs * inv_nbin;
            out[(2 * b) + 1] = sn * inv_nbin;
        }
    }

    static void multiply_chirp(ComplexType* __restrict__ pol0,
                               ComplexType* __restrict__ pol1,
                               const ComplexType* __restrict__ chirp,
                               SizeType nbin) noexcept {
        auto* p0      = reinterpret_cast<float*>(pol0);
        auto* p1      = reinterpret_cast<float*>(pol1);
        const auto* h = reinterpret_cast<const float*>(chirp);
#pragma omp simd
        for (SizeType b = 0; b < nbin; ++b) {
            const float hr  = h[2 * b];
            const float hi  = h[(2 * b) + 1];
            const float a0  = p0[2 * b];
            const float b0  = p0[(2 * b) + 1];
            const float a1  = p1[2 * b];
            const float b1  = p1[(2 * b) + 1];
            p0[2 * b]       = (a0 * hr) - (b0 * hi);
            p0[(2 * b) + 1] = (a0 * hi) + (b0 * hr);
            p1[2 * b]       = (a1 * hr) - (b1 * hi);
            p1[(2 * b) + 1] = (a1 * hi) + (b1 * hr);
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
    utils::FFTVector<ComplexType> m_chirp_buf;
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
