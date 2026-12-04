#include "dmt/algorithms/baseband_filterbank.hpp"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <omp.h>

#include "dmt/common/types.hpp"

#include "dmt/baseband_filterbank_common.hpp"
#include "dmt/baseband_layout.hpp"
#include "dmt/engines.hpp"
#include "dmt/fft.hpp"
#include "dmt/planned_vector.hpp"

namespace dmt::algorithms {

namespace {

template <bool Signed> inline float decode8(uint8_t b) noexcept {
    if constexpr (Signed) {
        return static_cast<float>(static_cast<int8_t>(b));
    } else {
        return static_cast<float>(b) - 128.0F;
    }
}

class BasebandFilterbankCpuEngine final
    : public detail::BasebandFilterbankEngine {
public:
    BasebandFilterbankCpuEngine(
        const detail::BasebandFilterbankGeometry& geom,
        const detail::BasebandFilterbankEngineConfig& cfg)
        : m_geom(geom),
          m_nthreads(std::max(1, cfg.exec.nthreads)),
          m_table(utils::make_decode_table(geom.config.format)),
          m_window(detail::make_channel_window(geom.n_v)),
          m_im_sign(geom.config.format.lower_sideband ? -1.0F : 1.0F),
          m_stride(utils::fft_row_stride<ComplexType>(geom.n_v)),
          m_batch(choose_batch(m_stride, geom.tscrunch)),
          m_allocated(!cfg.defer_allocation) {
        if (geom.n_v > 1) {
            m_fft_full.emplace(utils::FFTKind::kC2CForward, geom.n_v,
                               2 * m_batch, m_stride, m_stride);
            if (const SizeType rem = geom.tscrunch % m_batch; rem != 0) {
                m_fft_rem.emplace(utils::FFTKind::kC2CForward, geom.n_v,
                                  2 * rem, m_stride, m_stride);
            }
        }
        m_deferred.defer(cfg.defer_allocation);
        const auto nt = static_cast<SizeType>(m_nthreads);
        m_deferred.resize(m_scratch, nt * m_batch * 2 * m_stride);
        m_deferred.resize(m_acc, nt * geom.npol * geom.n_v);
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
                "BasebandFilterbank (cpu): allocated memory differs from the "
                "plan");
        }
    }

    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<float> out) override {
        detail::validate_filterbank_groups(m_geom, groups);
        detail::validate_filterbank_output(m_geom, out.size());

        const auto nsub                   = m_geom.config.nsub;
        const auto n_v                    = m_geom.n_v;
        const auto half                   = n_v / 2;
        const auto shift                  = n_v - half;
        const auto hop                    = m_geom.hop;
        const auto tscrunch               = m_geom.tscrunch;
        const auto nout                   = m_geom.nout;
        const auto nchans                 = m_geom.nchans;
        const auto npol                   = m_geom.npol;
        const bool per_pol                = m_geom.config.per_pol;
        const bool desc                   = m_geom.config.format.descending;
        const double inv_tscrunch         = 1.0 / static_cast<double>(tscrunch);
        const SizeType plane              = nout * nchans;
        const SizeType scratch_per_thread = m_batch * 2 * m_stride;
        const SizeType acc_per_thread     = npol * n_v;
        const SizeType total_tasks        = nsub * nout;

        ComplexType* scratch_all = m_scratch.data();
        double* acc_all          = m_acc.data();
        float* out_ptr           = out.data();

#pragma omp parallel num_threads(m_nthreads)
        {
            const auto tid       = static_cast<SizeType>(omp_get_thread_num());
            ComplexType* scratch = scratch_all + (tid * scratch_per_thread);
            double* acc0         = acc_all + (tid * acc_per_thread);
            double* acc1         = per_pol ? (acc0 + n_v) : nullptr;

#pragma omp for schedule(static)
            for (SizeType task = 0; task < total_tasks; ++task) {
                const SizeType isub = task / nout;
                const SizeType t    = task % nout;
                const SizeType m    = desc ? (nsub - 1 - isub) : isub;
                const SizeType g    = m_geom.sub_group[m];
                const auto& st      = m_geom.strides[g];
                const uint8_t* data = groups[g].data();
                const SizeType sub_base =
                    (m - m_geom.group_offset[g]) * st.freq;

                std::fill_n(acc0, n_v, 0.0);
                if (per_pol) {
                    std::fill_n(acc1, n_v, 0.0);
                }

                const SizeType f0 = t * tscrunch;
                for (SizeType k = 0; k < tscrunch; k += m_batch) {
                    const SizeType count = std::min(m_batch, tscrunch - k);
                    for (SizeType q = 0; q < count; ++q) {
                        const SizeType sample0 = (f0 + k + q) * hop;
                        const SizeType base    = sub_base + (sample0 * st.time);
                        ComplexType* pol0      = scratch + (2 * q * m_stride);
                        ComplexType* pol1      = pol0 + m_stride;
                        decode_windowed(data, base, st, pol0, pol1);
                    }
                    if (n_v > 1) {
                        if (count == m_batch) {
                            // Built whenever n_v > 1.
                            // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
                            m_fft_full->c2c(scratch);
                        } else {
                            // Built whenever n_v > 1 and tscrunch % m_batch !=
                            // 0.
                            // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
                            m_fft_rem->c2c(scratch);
                        }
                    }
                    for (SizeType q = 0; q < count; ++q) {
                        const auto* x0 = reinterpret_cast<const float*>(
                            scratch + (2 * q * m_stride));
                        const auto* x1 = reinterpret_cast<const float*>(
                            scratch + (((2 * q) + 1) * m_stride));
                        if (per_pol) {
                            accumulate_per_pol(x0 + (2 * shift),
                                               x1 + (2 * shift), acc0, acc1,
                                               half);
                            accumulate_per_pol(x0, x1, acc0 + half, acc1 + half,
                                               shift);
                        } else {
                            accumulate_stokes_i(x0 + (2 * shift),
                                                x1 + (2 * shift), acc0, half);
                            accumulate_stokes_i(x0, x1, acc0 + half, shift);
                        }
                    }
                }

                const SizeType pos = (t * nchans) + (isub * n_v);
                float* dst0        = out_ptr + pos;
                if (per_pol) {
                    float* dst1 = out_ptr + plane + pos;
#pragma omp simd
                    for (SizeType u = 0; u < n_v; ++u) {
                        dst0[u] = static_cast<float>(acc0[u] * inv_tscrunch);
                        dst1[u] = static_cast<float>(acc1[u] * inv_tscrunch);
                    }
                } else {
#pragma omp simd
                    for (SizeType u = 0; u < n_v; ++u) {
                        dst0[u] = static_cast<float>(acc0[u] * inv_tscrunch);
                    }
                }
            }
        }
    }

    [[nodiscard]] BasebandFilterbankMemoryUsage
    memory_usage() const noexcept override {
        const SizeType scratch_bytes =
            m_deferred.size(m_scratch) * sizeof(ComplexType);
        const SizeType acc_bytes   = m_deferred.size(m_acc) * sizeof(double);
        const SizeType table_bytes = (m_window.size() * sizeof(ComplexType)) +
                                     sizeof(utils::BasebandDecodeTable);
        return {.workspace = scratch_bytes + acc_bytes + table_bytes,
                .output    = m_geom.output_size * sizeof(float)};
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return Backend::kCPU;
    }

private:
    static SizeType choose_batch(SizeType stride, SizeType tscrunch) noexcept {
        constexpr SizeType kTargetElems = 16384;
        constexpr SizeType kMaxBatch    = 16;
        const SizeType by_cache = std::max<SizeType>(1, kTargetElems / stride);
        return std::min({by_cache, kMaxBatch, tscrunch});
    }

    static void accumulate_stokes_i(const float* __restrict__ x0,
                                    const float* __restrict__ x1,
                                    double* __restrict__ acc,
                                    SizeType len) noexcept {
#pragma omp simd
        for (SizeType u = 0; u < len; ++u) {
            const float a0 = x0[2 * u];
            const float b0 = x0[(2 * u) + 1];
            const float a1 = x1[2 * u];
            const float b1 = x1[(2 * u) + 1];
            const float p  = ((a0 * a0) + (b0 * b0)) + ((a1 * a1) + (b1 * b1));
            acc[u] += static_cast<double>(p);
        }
    }

    static void accumulate_per_pol(const float* __restrict__ x0,
                                   const float* __restrict__ x1,
                                   double* __restrict__ acc0,
                                   double* __restrict__ acc1,
                                   SizeType len) noexcept {
#pragma omp simd
        for (SizeType u = 0; u < len; ++u) {
            const float a0 = x0[2 * u];
            const float b0 = x0[(2 * u) + 1];
            const float a1 = x1[2 * u];
            const float b1 = x1[(2 * u) + 1];
            acc0[u] += static_cast<double>((a0 * a0) + (b0 * b0));
            acc1[u] += static_cast<double>((a1 * a1) + (b1 * b1));
        }
    }

    void decode_windowed(const uint8_t* data,
                         SizeType base,
                         const utils::BasebandStrides& st,
                         ComplexType* pol0,
                         ComplexType* pol1) const noexcept {
        const auto& fmt        = m_geom.config.format;
        const bool interleaved = st.ri == 1 && st.pol == 2 && st.time == 4;
        if (fmt.nbits == 32) {
            strided32(data, base, st, pol0, pol1);
            return;
        }
        if (fmt.nbits == 8) {
            if (interleaved) {
                if (fmt.is_signed) {
                    interleaved8<true>(data + base, pol0, pol1);
                } else {
                    interleaved8<false>(data + base, pol0, pol1);
                }
            } else if (fmt.is_signed) {
                strided8<true>(data, base, st, pol0, pol1);
            } else {
                strided8<false>(data, base, st, pol0, pol1);
            }
            return;
        }
        if (m_table.per_byte == 2) {
            strided_lut<2>(data, base, st, pol0, pol1);
        } else {
            strided_lut<4>(data, base, st, pol0, pol1);
        }
    }

    template <bool Signed>
    void interleaved8(const uint8_t* __restrict__ src,
                      ComplexType* __restrict__ pol0,
                      ComplexType* __restrict__ pol1) const noexcept {
        auto* d0                          = reinterpret_cast<float*>(pol0);
        auto* d1                          = reinterpret_cast<float*>(pol1);
        const ComplexType* __restrict__ w = m_window.data();
        const float sgn                   = m_im_sign;
        const SizeType n_v                = m_geom.n_v;
#pragma omp simd
        for (SizeType i = 0; i < n_v; ++i) {
            const float wr  = w[i].real();
            const float wi  = w[i].imag();
            const float a0  = decode8<Signed>(src[4 * i]);
            const float b0  = sgn * decode8<Signed>(src[(4 * i) + 1]);
            const float a1  = decode8<Signed>(src[(4 * i) + 2]);
            const float b1  = sgn * decode8<Signed>(src[(4 * i) + 3]);
            d0[2 * i]       = (wr * a0) - (wi * b0);
            d0[(2 * i) + 1] = (wr * b0) + (wi * a0);
            d1[2 * i]       = (wr * a1) - (wi * b1);
            d1[(2 * i) + 1] = (wr * b1) + (wi * a1);
        }
    }

    template <bool Signed>
    void strided8(const uint8_t* __restrict__ data,
                  SizeType base,
                  const utils::BasebandStrides& st,
                  ComplexType* __restrict__ pol0,
                  ComplexType* __restrict__ pol1) const noexcept {
        auto* d0                          = reinterpret_cast<float*>(pol0);
        auto* d1                          = reinterpret_cast<float*>(pol1);
        const uint8_t* p0                 = data + base;
        const uint8_t* p1                 = data + base + st.pol;
        const ComplexType* __restrict__ w = m_window.data();
        const float sgn                   = m_im_sign;
        const SizeType ts                 = st.time;
        const SizeType ri                 = st.ri;
        const SizeType n_v                = m_geom.n_v;
        for (SizeType i = 0; i < n_v; ++i) {
            const float wr  = w[i].real();
            const float wi  = w[i].imag();
            const float a0  = decode8<Signed>(p0[i * ts]);
            const float b0  = sgn * decode8<Signed>(p0[(i * ts) + ri]);
            const float a1  = decode8<Signed>(p1[i * ts]);
            const float b1  = sgn * decode8<Signed>(p1[(i * ts) + ri]);
            d0[2 * i]       = (wr * a0) - (wi * b0);
            d0[(2 * i) + 1] = (wr * b0) + (wi * a0);
            d1[2 * i]       = (wr * a1) - (wi * b1);
            d1[(2 * i) + 1] = (wr * b1) + (wi * a1);
        }
    }

    void strided32(const uint8_t* __restrict__ data,
                   SizeType base,
                   const utils::BasebandStrides& st,
                   ComplexType* __restrict__ pol0,
                   ComplexType* __restrict__ pol1) const noexcept {
        const ComplexType* __restrict__ w = m_window.data();
        const float sgn                   = m_im_sign;
        const SizeType ts                 = st.time;
        const SizeType n_v                = m_geom.n_v;
        for (SizeType i = 0; i < n_v; ++i) {
            ComplexType c0{};
            ComplexType c1{};
            std::memcpy(&c0, data + (4 * (base + (i * ts))),
                        sizeof(ComplexType));
            std::memcpy(&c1, data + (4 * (base + st.pol + (i * ts))),
                        sizeof(ComplexType));
            const float wr = w[i].real();
            const float wi = w[i].imag();
            const float a0 = c0.real();
            const float b0 = sgn * c0.imag();
            const float a1 = c1.real();
            const float b1 = sgn * c1.imag();
            pol0[i]        = {(wr * a0) - (wi * b0), (wr * b0) + (wi * a0)};
            pol1[i]        = {(wr * a1) - (wi * b1), (wr * b1) + (wi * a1)};
        }
    }

    template <SizeType PerByte>
    void strided_lut(const uint8_t* __restrict__ data,
                     SizeType base,
                     const utils::BasebandStrides& st,
                     ComplexType* __restrict__ pol0,
                     ComplexType* __restrict__ pol1) const noexcept {
        const auto& v                     = m_table.value;
        const ComplexType* __restrict__ w = m_window.data();
        const float sgn                   = m_im_sign;
        const SizeType n_v                = m_geom.n_v;
        const auto at                     = [&](SizeType e) {
            return v[data[e / PerByte]][e % PerByte];
        };
        for (SizeType i = 0; i < n_v; ++i) {
            const SizeType e0 = base + (i * st.time);
            const SizeType e1 = e0 + st.pol;
            const float wr    = w[i].real();
            const float wi    = w[i].imag();
            const float a0    = at(e0);
            const float b0    = sgn * at(e0 + st.ri);
            const float a1    = at(e1);
            const float b1    = sgn * at(e1 + st.ri);
            pol0[i]           = {(wr * a0) - (wi * b0), (wr * b0) + (wi * a0)};
            pol1[i]           = {(wr * a1) - (wi * b1), (wr * b1) + (wi * a1)};
        }
    }

    const detail::BasebandFilterbankGeometry& m_geom;
    int m_nthreads;
    utils::BasebandDecodeTable m_table;
    std::vector<ComplexType> m_window;
    float m_im_sign;
    SizeType m_stride;
    SizeType m_batch;
    std::optional<utils::FFTWRowPlan> m_fft_full;
    std::optional<utils::FFTWRowPlan> m_fft_rem;
    utils::FFTVector<ComplexType> m_scratch;
    std::vector<double> m_acc;
    planned::HostPlan m_deferred;
    bool m_allocated{false};
};

} // namespace

namespace detail {

std::unique_ptr<BasebandFilterbankEngine>
make_baseband_filterbank_cpu(const BasebandFilterbankGeometry& geom,
                             const BasebandFilterbankEngineConfig& cfg) {
    return std::make_unique<BasebandFilterbankCpuEngine>(geom, cfg);
}

} // namespace detail

} // namespace dmt::algorithms
