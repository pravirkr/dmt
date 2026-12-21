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

#include "dmt/baseband_decode.hpp"
#include "dmt/baseband_filterbank_common.hpp"
#include "dmt/baseband_layout.hpp"
#include "dmt/engines.hpp"
#include "dmt/fft.hpp"
#include "dmt/planned_vector.hpp"

namespace dmt::algorithms {

namespace {

class BasebandFilterbankCpuEngine final
    : public detail::BasebandFilterbankEngine {
public:
    BasebandFilterbankCpuEngine(
        const detail::BasebandFilterbankGeometry& geom,
        const detail::BasebandFilterbankEngineConfig& cfg)
        : m_geom(geom),
          m_nthreads(std::max(1, cfg.exec.nthreads)),
          m_table(utils::make_decode_table(geom.config.format)),
          m_window(geom.n_v > 1 ? detail::make_channel_window(geom.n_v)
                                : std::vector<ComplexType>{}),
          m_real_window((geom.n_v & 1U) == 1U),
          m_im_sign(geom.config.format.lower_sideband ? -1.0F : 1.0F),
          m_stride(utils::fft_row_stride<ComplexType>(geom.n_v)),
          m_batch(choose_batch(m_stride, geom.tscrunch)),
          // Cache-line-padded per-thread accumulator stride (multiple of 8
          // doubles + 64-byte guard) to eliminate adjacent-line false sharing.
          m_acc_stride((((geom.npol * geom.n_v) + 7U) & ~SizeType{7}) + 8U),
          m_allocated(!cfg.defer_allocation) {
        if (geom.n_v > 1 && geom.n_v != 8) {
            m_fft_full.emplace(utils::FFTKind::kC2CForward, geom.n_v,
                               2 * m_batch, m_stride, m_stride);
            // Build remainder plans lazily or for chunked tscrunch: cover
            // tscrunch % m_batch when chunked by m_batch.
            if (const SizeType rem = geom.tscrunch % m_batch; rem != 0) {
                m_fft_rem.emplace(utils::FFTKind::kC2CForward, geom.n_v,
                                  2 * rem, m_stride, m_stride);
            }
            if (m_nthreads > 1 &&
                geom.config.nsub * geom.nout <
                    static_cast<SizeType>(m_nthreads) &&
                geom.tscrunch >= 2 * m_batch) {
                m_frame_chunks =
                    std::min<SizeType>(static_cast<SizeType>(m_nthreads),
                                       (geom.tscrunch + m_batch - 1) / m_batch);
                m_fft_one.emplace(utils::FFTKind::kC2CForward, geom.n_v, 2,
                                  m_stride, m_stride);
            }
        }
        m_deferred.defer(cfg.defer_allocation);
        const auto nt = static_cast<SizeType>(m_nthreads);
        if (geom.n_v > 1 && geom.n_v != 8) {
            m_deferred.resize(m_scratch, nt * m_batch * 2 * m_stride);
            m_deferred.resize(m_acc, nt * m_acc_stride);
        }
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

        const auto nsub            = m_geom.config.nsub;
        const auto n_v             = m_geom.n_v;
        const auto half            = n_v / 2;
        const auto shift           = n_v - half;
        const auto hop             = m_geom.hop;
        const auto tscrunch        = m_geom.tscrunch;
        const auto nout            = m_geom.nout;
        const auto nchans          = m_geom.nchans;
        const bool per_pol         = m_geom.config.per_pol;
        const bool desc            = m_geom.config.format.descending;
        const double inv_tscrunch  = 1.0 / static_cast<double>(tscrunch);
        const SizeType plane       = nout * nchans;
        const SizeType total_tasks = nsub * nout;
        float* out_ptr             = out.data();

        // Direct n_v == 1 path (zero scratch, no windowing, no FFT).
        if (n_v == 1) {
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
            for (SizeType task = 0; task < total_tasks; ++task) {
                const SizeType isub = task / nout;
                const SizeType t    = task % nout;
                const SizeType m    = desc ? (nsub - 1 - isub) : isub;
                const SizeType g    = m_geom.sub_group[m];
                const auto& st      = m_geom.strides[g];
                const uint8_t* data = groups[g].data();
                const SizeType base = ((m - m_geom.group_offset[g]) * st.freq) +
                                      (t * tscrunch * st.time);
                double acc0         = 0.0;
                double acc1         = 0.0;
                accumulate_nv1(data, base, st, tscrunch, acc0, acc1);
                const SizeType pos = (t * nchans) + isub;
                if (per_pol) {
                    out_ptr[pos] = static_cast<float>(acc0 * inv_tscrunch);
                    out_ptr[plane + pos] =
                        static_cast<float>(acc1 * inv_tscrunch);
                } else {
                    out_ptr[pos] =
                        static_cast<float>((acc0 + acc1) * inv_tscrunch);
                }
            }
            return;
        }

        // Direct n_v == 8 (hop == 4) path: register-only radix-4/2 8-point DFT
        // + FP64 accumulation (zero scratch, zero FFTW call overhead).
        if (n_v == 8 && hop == 4) {
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
            for (SizeType task = 0; task < total_tasks; ++task) {
                const SizeType isub = task / nout;
                const SizeType t    = task % nout;
                const SizeType m    = desc ? (nsub - 1 - isub) : isub;
                const SizeType g    = m_geom.sub_group[m];
                const auto& st      = m_geom.strides[g];
                const uint8_t* data = groups[g].data();
                const SizeType sub_base =
                    (m - m_geom.group_offset[g]) * st.freq;
                double acc0[8] = {};
                double acc1[8] = {};
                accumulate_nv8(data, sub_base, st, t * tscrunch, tscrunch,
                               per_pol, acc0, acc1);
                const SizeType pos = (t * nchans) + (isub * 8);
                float* dst0        = out_ptr + pos;
                if (per_pol) {
                    float* dst1 = out_ptr + plane + pos;
                    for (SizeType u = 0; u < 8; ++u) {
                        dst0[u] = static_cast<float>(acc0[u] * inv_tscrunch);
                        dst1[u] = static_cast<float>(acc1[u] * inv_tscrunch);
                    }
                } else {
                    for (SizeType u = 0; u < 8; ++u) {
                        dst0[u] = static_cast<float>(acc0[u] * inv_tscrunch);
                    }
                }
            }
            return;
        }

        const SizeType scratch_per_thread = m_batch * 2 * m_stride;
        const SizeType acc_per_thread     = m_acc_stride;
        ComplexType* scratch_all          = m_scratch.data();
        double* acc_all                   = m_acc.data();

        const auto run_frame_range = [&](const uint8_t* data, SizeType sub_base,
                                         const utils::BasebandStrides& st,
                                         SizeType f_start, SizeType f_count,
                                         ComplexType* scratch, double* acc0,
                                         double* acc1) {
            std::fill_n(acc0, n_v, 0.0);
            if (per_pol) {
                std::fill_n(acc1, n_v, 0.0);
            }
            for (SizeType k = 0; k < f_count; k += m_batch) {
                const SizeType count = std::min(m_batch, f_count - k);
                for (SizeType q = 0; q < count; ++q) {
                    const SizeType sample0 = (f_start + k + q) * hop;
                    const SizeType base    = sub_base + (sample0 * st.time);
                    ComplexType* pol0      = scratch + (2 * q * m_stride);
                    ComplexType* pol1      = pol0 + m_stride;
                    decode_windowed(data, base, st, pol0, pol1);
                }
                if (count == m_batch) {
                    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
                    m_fft_full->c2c(scratch);
                } else if (m_fft_rem && count == (tscrunch % m_batch)) {
                    m_fft_rem->c2c(scratch);
                } else {
                    for (SizeType q = 0; q < count; ++q) {
                        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
                        m_fft_one->c2c(scratch + (2 * q * m_stride));
                    }
                }
                for (SizeType q = 0; q < count; ++q) {
                    const auto* x0 = reinterpret_cast<const float*>(
                        scratch + (2 * q * m_stride));
                    const auto* x1 = reinterpret_cast<const float*>(
                        scratch + (((2 * q) + 1) * m_stride));
                    if (per_pol) {
                        accumulate_per_pol(x0 + (2 * shift), x1 + (2 * shift),
                                           acc0, acc1, half);
                        accumulate_per_pol(x0, x1, acc0 + half, acc1 + half,
                                           shift);
                    } else {
                        accumulate_stokes_i(x0 + (2 * shift), x1 + (2 * shift),
                                            acc0, half);
                        accumulate_stokes_i(x0, x1, acc0 + half, shift);
                    }
                }
            }
        };

        // Deterministic geometry-only frame chunking when total_tasks <
        // nthreads.
        if (m_frame_chunks > 1) {
            const SizeType nc = m_frame_chunks;
            for (SizeType task = 0; task < total_tasks; ++task) {
                const SizeType isub = task / nout;
                const SizeType t    = task % nout;
                const SizeType m    = desc ? (nsub - 1 - isub) : isub;
                const SizeType g    = m_geom.sub_group[m];
                const auto& st      = m_geom.strides[g];
                const uint8_t* data = groups[g].data();
                const SizeType sub_base =
                    (m - m_geom.group_offset[g]) * st.freq;
                const SizeType f0 = t * tscrunch;

#pragma omp parallel for num_threads(static_cast<int>(nc)) schedule(static)
                for (SizeType c = 0; c < nc; ++c) {
                    const SizeType k0 = (c * tscrunch) / nc;
                    const SizeType k1 = ((c + 1) * tscrunch) / nc;
                    ComplexType* sc   = scratch_all + (c * scratch_per_thread);
                    double* a0        = acc_all + (c * acc_per_thread);
                    double* a1        = per_pol ? (a0 + n_v) : nullptr;
                    run_frame_range(data, sub_base, st, f0 + k0, k1 - k0, sc,
                                    a0, a1);
                }
                // Deterministic sequential reduction across chunks in FP64.
                double* a0 = acc_all;
                double* a1 = per_pol ? (a0 + n_v) : nullptr;
                for (SizeType c = 1; c < nc; ++c) {
                    const double* c0 = acc_all + (c * acc_per_thread);
                    for (SizeType u = 0; u < n_v; ++u) {
                        a0[u] += c0[u];
                    }
                    if (per_pol) {
                        const double* c1 = c0 + n_v;
                        for (SizeType u = 0; u < n_v; ++u) {
                            a1[u] += c1[u];
                        }
                    }
                }
                const SizeType pos = (t * nchans) + (isub * n_v);
                float* dst0        = out_ptr + pos;
                if (per_pol) {
                    float* dst1 = out_ptr + plane + pos;
#pragma omp simd
                    for (SizeType u = 0; u < n_v; ++u) {
                        dst0[u] = static_cast<float>(a0[u] * inv_tscrunch);
                        dst1[u] = static_cast<float>(a1[u] * inv_tscrunch);
                    }
                } else {
#pragma omp simd
                    for (SizeType u = 0; u < n_v; ++u) {
                        dst0[u] = static_cast<float>(a0[u] * inv_tscrunch);
                    }
                }
            }
            return;
        }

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
                const SizeType f0 = t * tscrunch;

                run_frame_range(data, sub_base, st, f0, tscrunch, scratch, acc0,
                                acc1);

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

    static inline void dft8_detect_add(const float* __restrict__ x,
                                       double* __restrict__ acc) noexcept {
        constexpr float kC = 0.7071067811865475244F;
        // Even 4-pt DFT: indices 0, 2, 4, 6
        const float t0r = x[0] + x[8];
        const float t0i = x[1] + x[9];
        const float t1r = x[0] - x[8];
        const float t1i = x[1] - x[9];
        const float t2r = x[4] + x[12];
        const float t2i = x[5] + x[13];
        const float t3r = x[4] - x[12];
        const float t3i = x[5] - x[13];
        const float e0r = t0r + t2r;
        const float e0i = t0i + t2i;
        const float e2r = t0r - t2r;
        const float e2i = t0i - t2i;
        const float e1r = t1r + t3i;
        const float e1i = t1i - t3r;
        const float e3r = t1r - t3i;
        const float e3i = t1i + t3r;

        // Odd 4-pt DFT: indices 1, 3, 5, 7
        const float u0r = x[2] + x[10];
        const float u0i = x[3] + x[11];
        const float u1r = x[2] - x[10];
        const float u1i = x[3] - x[11];
        const float u2r = x[6] + x[14];
        const float u2i = x[7] + x[15];
        const float u3r = x[6] - x[14];
        const float u3i = x[7] - x[15];
        const float o0r = u0r + u2r;
        const float o0i = u0i + u2i;
        const float o2r = u0r - u2r;
        const float o2i = u0i - u2i;
        const float o1r = u1r + u3i;
        const float o1i = u1i - u3r;
        const float o3r = u1r - u3i;
        const float o3i = u1i + u3r;

        // Combine with W_8^k = exp(-2*pi*i*k/8) and fftshift [4,5,6,7,0,1,2,3]
        const float w1r = kC * (o1r + o1i);
        const float w1i = kC * (o1i - o1r);
        const float w2r = o2i;
        const float w2i = -o2r;
        const float w3r = kC * (o3i - o3r);
        const float w3i = -kC * (o3r + o3i);

        const float y4r = e0r - o0r;
        const float y4i = e0i - o0i;
        const float y5r = e1r - w1r;
        const float y5i = e1i - w1i;
        const float y6r = e2r - w2r;
        const float y6i = e2i - w2i;
        const float y7r = e3r - w3r;
        const float y7i = e3i - w3i;
        const float y0r = e0r + o0r;
        const float y0i = e0i + o0i;
        const float y1r = e1r + w1r;
        const float y1i = e1i + w1i;
        const float y2r = e2r + w2r;
        const float y2i = e2i + w2i;
        const float y3r = e3r + w3r;
        const float y3i = e3i + w3i;

        acc[0] += static_cast<double>((y4r * y4r) + (y4i * y4i));
        acc[1] += static_cast<double>((y5r * y5r) + (y5i * y5i));
        acc[2] += static_cast<double>((y6r * y6r) + (y6i * y6i));
        acc[3] += static_cast<double>((y7r * y7r) + (y7i * y7i));
        acc[4] += static_cast<double>((y0r * y0r) + (y0i * y0i));
        acc[5] += static_cast<double>((y1r * y1r) + (y1i * y1i));
        acc[6] += static_cast<double>((y2r * y2r) + (y2i * y2i));
        acc[7] += static_cast<double>((y3r * y3r) + (y3i * y3i));
    }

    void accumulate_nv8(const uint8_t* data,
                        SizeType sub_base,
                        const utils::BasebandStrides& st,
                        SizeType f0,
                        SizeType tscrunch,
                        bool per_pol,
                        double* acc0,
                        double* acc1) const noexcept {
        const auto& fmt        = m_geom.config.format;
        const bool interleaved = (st.ri == 1 && st.pol == 2 && st.time == 4);
        const float im_sign    = m_im_sign;
        const ComplexType* w   = m_window.data();
        if (fmt.nbits == 8 && interleaved && fmt.is_signed) {
            constexpr float kC = 0.7071067811865475244F;
            const float w0r = w[0].real(), w0i = w[0].imag();
            const float w1r = w[1].real(), w1i = w[1].imag();
            const float w2r = w[2].real(), w2i = w[2].imag();
            const float w3r = w[3].real(), w3i = w[3].imag();
            const float w4r = w[4].real(), w4i = w[4].imag();
            const float w5r = w[5].real(), w5i = w[5].imag();
            const float w6r = w[6].real(), w6i = w[6].imag();
            const float w7r = w[7].real(), w7i = w[7].imag();
            const uint8_t* __restrict__ base_ptr = data + sub_base + (f0 * 16);
            constexpr SizeType kVec              = 8;
            SizeType k                           = 0;
            for (; k + kVec <= tscrunch; k += kVec) {
                for (SizeType pol = 0; pol < 2; ++pol) {
                    const SizeType off = pol * 2;
                    alignas(32) float a0[kVec], b0[kVec], a1[kVec], b1[kVec];
                    alignas(32) float a2[kVec], b2[kVec], a3[kVec], b3[kVec];
                    alignas(32) float a4[kVec], b4[kVec], a5[kVec], b5[kVec];
                    alignas(32) float a6[kVec], b6[kVec], a7[kVec], b7[kVec];
                    for (SizeType j = 0; j < kVec; ++j) {
                        const uint8_t* p = base_ptr + ((k + j) * 16) + off;
                        a0[j]            = utils::decode8_cpu<true>(p[0]);
                        b0[j]            = utils::decode8_cpu<true>(p[1]);
                        a1[j]            = utils::decode8_cpu<true>(p[4]);
                        b1[j]            = utils::decode8_cpu<true>(p[5]);
                        a2[j]            = utils::decode8_cpu<true>(p[8]);
                        b2[j]            = utils::decode8_cpu<true>(p[9]);
                        a3[j]            = utils::decode8_cpu<true>(p[12]);
                        b3[j]            = utils::decode8_cpu<true>(p[13]);
                        a4[j]            = utils::decode8_cpu<true>(p[16]);
                        b4[j]            = utils::decode8_cpu<true>(p[17]);
                        a5[j]            = utils::decode8_cpu<true>(p[20]);
                        b5[j]            = utils::decode8_cpu<true>(p[21]);
                        a6[j]            = utils::decode8_cpu<true>(p[24]);
                        b6[j]            = utils::decode8_cpu<true>(p[25]);
                        a7[j]            = utils::decode8_cpu<true>(p[28]);
                        b7[j]            = utils::decode8_cpu<true>(p[29]);
                    }
                    alignas(32) float p0[kVec], p1[kVec], p2[kVec], p3[kVec];
                    alignas(32) float p4[kVec], p5[kVec], p6[kVec], p7[kVec];
#pragma omp simd
                    for (SizeType j = 0; j < kVec; ++j) {
                        const float bi0 = im_sign * b0[j];
                        const float bi1 = im_sign * b1[j];
                        const float bi2 = im_sign * b2[j];
                        const float bi3 = im_sign * b3[j];
                        const float bi4 = im_sign * b4[j];
                        const float bi5 = im_sign * b5[j];
                        const float bi6 = im_sign * b6[j];
                        const float bi7 = im_sign * b7[j];

                        const float x0r = (w0r * a0[j]) - (w0i * bi0);
                        const float x0i = (w0r * bi0) + (w0i * a0[j]);
                        const float x1r = (w1r * a1[j]) - (w1i * bi1);
                        const float x1i = (w1r * bi1) + (w1i * a1[j]);
                        const float x2r = (w2r * a2[j]) - (w2i * bi2);
                        const float x2i = (w2r * bi2) + (w2i * a2[j]);
                        const float x3r = (w3r * a3[j]) - (w3i * bi3);
                        const float x3i = (w3r * bi3) + (w3i * a3[j]);
                        const float x4r = (w4r * a4[j]) - (w4i * bi4);
                        const float x4i = (w4r * bi4) + (w4i * a4[j]);
                        const float x5r = (w5r * a5[j]) - (w5i * bi5);
                        const float x5i = (w5r * bi5) + (w5i * a5[j]);
                        const float x6r = (w6r * a6[j]) - (w6i * bi6);
                        const float x6i = (w6r * bi6) + (w6i * a6[j]);
                        const float x7r = (w7r * a7[j]) - (w7i * bi7);
                        const float x7i = (w7r * bi7) + (w7i * a7[j]);

                        const float t0r = x0r + x4r, t0i = x0i + x4i;
                        const float t1r = x0r - x4r, t1i = x0i - x4i;
                        const float t2r = x2r + x6r, t2i = x2i + x6i;
                        const float t3r = x2r - x6r, t3i = x2i - x6i;
                        const float e0r = t0r + t2r, e0i = t0i + t2i;
                        const float e2r = t0r - t2r, e2i = t0i - t2i;
                        const float e1r = t1r + t3i, e1i = t1i - t3r;
                        const float e3r = t1r - t3i, e3i = t1i + t3r;

                        const float u0r = x1r + x5r, u0i = x1i + x5i;
                        const float u1r = x1r - x5r, u1i = x1i - x5i;
                        const float u2r = x3r + x7r, u2i = x3i + x7i;
                        const float u3r = x3r - x7r, u3i = x3i - x7i;
                        const float o0r = u0r + u2r, o0i = u0i + u2i;
                        const float o2r = u0r - u2r, o2i = u0i - u2i;
                        const float o1r = u1r + u3i, o1i = u1i - u3r;
                        const float o3r = u1r - u3i, o3i = u1i + u3r;

                        const float tw1r = kC * (o1r + o1i);
                        const float tw1i = kC * (o1i - o1r);
                        const float tw2r = o2i;
                        const float tw2i = -o2r;
                        const float tw3r = kC * (o3i - o3r);
                        const float tw3i = -kC * (o3r + o3i);

                        const float y4r = e0r - o0r, y4i = e0i - o0i;
                        const float y5r = e1r - tw1r, y5i = e1i - tw1i;
                        const float y6r = e2r - tw2r, y6i = e2i - tw2i;
                        const float y7r = e3r - tw3r, y7i = e3i - tw3i;
                        const float y0r = e0r + o0r, y0i = e0i + o0i;
                        const float y1r = e1r + tw1r, y1i = e1i + tw1i;
                        const float y2r = e2r + tw2r, y2i = e2i + tw2i;
                        const float y3r = e3r + tw3r, y3i = e3i + tw3i;

                        p0[j] = (y4r * y4r) + (y4i * y4i);
                        p1[j] = (y5r * y5r) + (y5i * y5i);
                        p2[j] = (y6r * y6r) + (y6i * y6i);
                        p3[j] = (y7r * y7r) + (y7i * y7i);
                        p4[j] = (y0r * y0r) + (y0i * y0i);
                        p5[j] = (y1r * y1r) + (y1i * y1i);
                        p6[j] = (y2r * y2r) + (y2i * y2i);
                        p7[j] = (y3r * y3r) + (y3i * y3i);
                    }
                    double* dst = (pol == 0 || !per_pol) ? acc0 : acc1;
                    for (SizeType j = 0; j < kVec; ++j) {
                        dst[0] += static_cast<double>(p0[j]);
                        dst[1] += static_cast<double>(p1[j]);
                        dst[2] += static_cast<double>(p2[j]);
                        dst[3] += static_cast<double>(p3[j]);
                        dst[4] += static_cast<double>(p4[j]);
                        dst[5] += static_cast<double>(p5[j]);
                        dst[6] += static_cast<double>(p6[j]);
                        dst[7] += static_cast<double>(p7[j]);
                    }
                }
            }
            ComplexType p0[8];
            ComplexType p1[8];
            auto* d0     = reinterpret_cast<float*>(p0);
            auto* d1     = reinterpret_cast<float*>(p1);
            double* dst1 = per_pol ? acc1 : acc0;
            for (; k < tscrunch; ++k) {
                const SizeType base = sub_base + ((f0 + k) * 4 * st.time);
                decode_windowed(data, base, st, p0, p1);
                dft8_detect_add(d0, acc0);
                dft8_detect_add(d1, dst1);
            }
            return;
        }
        ComplexType p0[8];
        ComplexType p1[8];
        auto* d0     = reinterpret_cast<float*>(p0);
        auto* d1     = reinterpret_cast<float*>(p1);
        double* dst1 = per_pol ? acc1 : acc0;
        for (SizeType k = 0; k < tscrunch; ++k) {
            const SizeType base = sub_base + ((f0 + k) * 4 * st.time);
            decode_windowed(data, base, st, p0, p1);
            dft8_detect_add(d0, acc0);
            dft8_detect_add(d1, dst1);
        }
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

    void accumulate_nv1(const uint8_t* data,
                        SizeType base,
                        const utils::BasebandStrides& st,
                        SizeType n,
                        double& acc0,
                        double& acc1) const noexcept {
        const auto& fmt        = m_geom.config.format;
        const bool interleaved = (st.ri == 1 && st.pol == 2 && st.time == 4);
        double s0              = 0.0;
        double s1              = 0.0;
        if (fmt.nbits == 8 && interleaved) {
            const uint8_t* src = data + base;
            if (fmt.is_signed) {
#pragma omp simd reduction(+ : s0, s1)
                for (SizeType i = 0; i < n; ++i) {
                    const float a0 = utils::decode8_cpu<true>(src[4 * i]);
                    const float b0 = utils::decode8_cpu<true>(src[(4 * i) + 1]);
                    const float a1 = utils::decode8_cpu<true>(src[(4 * i) + 2]);
                    const float b1 = utils::decode8_cpu<true>(src[(4 * i) + 3]);
                    s0 += static_cast<double>((a0 * a0) + (b0 * b0));
                    s1 += static_cast<double>((a1 * a1) + (b1 * b1));
                }
            } else {
#pragma omp simd reduction(+ : s0, s1)
                for (SizeType i = 0; i < n; ++i) {
                    const float a0 = utils::decode8_cpu<false>(src[4 * i]);
                    const float b0 =
                        utils::decode8_cpu<false>(src[(4 * i) + 1]);
                    const float a1 =
                        utils::decode8_cpu<false>(src[(4 * i) + 2]);
                    const float b1 =
                        utils::decode8_cpu<false>(src[(4 * i) + 3]);
                    s0 += static_cast<double>((a0 * a0) + (b0 * b0));
                    s1 += static_cast<double>((a1 * a1) + (b1 * b1));
                }
            }
        } else if (fmt.nbits == 2 && interleaved && (base & 3U) == 0U) {
            const uint8_t* src = data + (base >> 2U);
            const auto& v      = m_table.value;
            for (SizeType i = 0; i < n; ++i) {
                const auto& r = v[src[i]];
                s0 += static_cast<double>((r[0] * r[0]) + (r[1] * r[1]));
                s1 += static_cast<double>((r[2] * r[2]) + (r[3] * r[3]));
            }
        } else if (fmt.nbits == 4 && interleaved && (base & 1U) == 0U) {
            const uint8_t* src = data + (base >> 1U);
            const auto& v      = m_table.value;
            for (SizeType i = 0; i < n; ++i) {
                const auto& r0 = v[src[2 * i]];
                const auto& r1 = v[src[(2 * i) + 1]];
                s0 += static_cast<double>((r0[0] * r0[0]) + (r0[1] * r0[1]));
                s1 += static_cast<double>((r1[0] * r1[0]) + (r1[1] * r1[1]));
            }
        } else {
            // Chunked general fallback using shared decoder (256-sample stack
            // buffer).
            constexpr SizeType kChunk = 256;
            ComplexType p0[kChunk];
            ComplexType p1[kChunk];
            for (SizeType i0 = 0; i0 < n; i0 += kChunk) {
                const SizeType len = std::min(kChunk, n - i0);
                utils::decode_baseband_block(fmt, m_table, data,
                                             base + (i0 * st.time), st, len,
                                             1.0F, p0, p1);
                for (SizeType i = 0; i < len; ++i) {
                    s0 += static_cast<double>((p0[i].real() * p0[i].real()) +
                                              (p0[i].imag() * p0[i].imag()));
                    s1 += static_cast<double>((p1[i].real() * p1[i].real()) +
                                              (p1[i].imag() * p1[i].imag()));
                }
            }
        }
        acc0 = s0;
        acc1 = s1;
    }

    void decode_windowed(const uint8_t* data,
                         SizeType base,
                         const utils::BasebandStrides& st,
                         ComplexType* pol0,
                         ComplexType* pol1) const noexcept {
        const SizeType n_v                = m_geom.n_v;
        const auto& fmt                   = m_geom.config.format;
        auto* d0                          = reinterpret_cast<float*>(pol0);
        auto* d1                          = reinterpret_cast<float*>(pol1);
        const ComplexType* __restrict__ w = m_window.data();
        const float im_sign               = m_im_sign;
        const bool interleaved = (st.ri == 1 && st.pol == 2 && st.time == 4);
        // Single-pass fused decode + window multiply for interleaved 8-bit:
        // avoids the intermediate write/reload of pol0/pol1.
        if (fmt.nbits == 8 && interleaved) {
            const uint8_t* __restrict__ src = data + base;
            if (m_real_window) {
                if (fmt.is_signed) {
#pragma omp simd
                    for (SizeType i = 0; i < n_v; ++i) {
                        const float wr = w[i].real();
                        d0[2 * i] = wr * utils::decode8_cpu<true>(src[4 * i]);
                        d0[(2 * i) + 1] =
                            wr * im_sign *
                            utils::decode8_cpu<true>(src[(4 * i) + 1]);
                        d1[2 * i] =
                            wr * utils::decode8_cpu<true>(src[(4 * i) + 2]);
                        d1[(2 * i) + 1] =
                            wr * im_sign *
                            utils::decode8_cpu<true>(src[(4 * i) + 3]);
                    }
                } else {
#pragma omp simd
                    for (SizeType i = 0; i < n_v; ++i) {
                        const float wr = w[i].real();
                        d0[2 * i] = wr * utils::decode8_cpu<false>(src[4 * i]);
                        d0[(2 * i) + 1] =
                            wr * im_sign *
                            utils::decode8_cpu<false>(src[(4 * i) + 1]);
                        d1[2 * i] =
                            wr * utils::decode8_cpu<false>(src[(4 * i) + 2]);
                        d1[(2 * i) + 1] =
                            wr * im_sign *
                            utils::decode8_cpu<false>(src[(4 * i) + 3]);
                    }
                }
            } else {
                if (fmt.is_signed) {
#pragma omp simd
                    for (SizeType i = 0; i < n_v; ++i) {
                        const float wr = w[i].real();
                        const float wi = w[i].imag();
                        const float a0 = utils::decode8_cpu<true>(src[4 * i]);
                        const float b0 = im_sign * utils::decode8_cpu<true>(
                                                       src[(4 * i) + 1]);
                        const float a1 =
                            utils::decode8_cpu<true>(src[(4 * i) + 2]);
                        const float b1  = im_sign * utils::decode8_cpu<true>(
                                                        src[(4 * i) + 3]);
                        d0[2 * i]       = (wr * a0) - (wi * b0);
                        d0[(2 * i) + 1] = (wr * b0) + (wi * a0);
                        d1[2 * i]       = (wr * a1) - (wi * b1);
                        d1[(2 * i) + 1] = (wr * b1) + (wi * a1);
                    }
                } else {
#pragma omp simd
                    for (SizeType i = 0; i < n_v; ++i) {
                        const float wr = w[i].real();
                        const float wi = w[i].imag();
                        const float a0 = utils::decode8_cpu<false>(src[4 * i]);
                        const float b0 = im_sign * utils::decode8_cpu<false>(
                                                       src[(4 * i) + 1]);
                        const float a1 =
                            utils::decode8_cpu<false>(src[(4 * i) + 2]);
                        const float b1  = im_sign * utils::decode8_cpu<false>(
                                                        src[(4 * i) + 3]);
                        d0[2 * i]       = (wr * a0) - (wi * b0);
                        d0[(2 * i) + 1] = (wr * b0) + (wi * a0);
                        d1[2 * i]       = (wr * a1) - (wi * b1);
                        d1[(2 * i) + 1] = (wr * b1) + (wi * a1);
                    }
                }
            }
            return;
        }
        utils::decode_baseband_block(fmt, m_table, data, base, st, n_v, im_sign,
                                     pol0, pol1);
        if (m_real_window) {
            // Odd n_v: window is purely real (imag == 0.0F).
#pragma omp simd
            for (SizeType i = 0; i < n_v; ++i) {
                const float wr = w[i].real();
                d0[2 * i] *= wr;
                d0[(2 * i) + 1] *= wr;
                d1[2 * i] *= wr;
                d1[(2 * i) + 1] *= wr;
            }
        } else {
#pragma omp simd
            for (SizeType i = 0; i < n_v; ++i) {
                const float wr  = w[i].real();
                const float wi  = w[i].imag();
                const float a0  = d0[2 * i];
                const float b0  = d0[(2 * i) + 1];
                const float a1  = d1[2 * i];
                const float b1  = d1[(2 * i) + 1];
                d0[2 * i]       = (wr * a0) - (wi * b0);
                d0[(2 * i) + 1] = (wr * b0) + (wi * a0);
                d1[2 * i]       = (wr * a1) - (wi * b1);
                d1[(2 * i) + 1] = (wr * b1) + (wi * a1);
            }
        }
    }

    const detail::BasebandFilterbankGeometry& m_geom;
    int m_nthreads;
    utils::BasebandDecodeTable m_table;
    std::vector<ComplexType> m_window;
    bool m_real_window{false};
    float m_im_sign;
    SizeType m_stride;
    SizeType m_batch;
    SizeType m_acc_stride;
    SizeType m_frame_chunks{1};
    std::optional<utils::FFTWRowPlan> m_fft_full;
    std::optional<utils::FFTWRowPlan> m_fft_rem;
    std::optional<utils::FFTWRowPlan> m_fft_one;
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
