#include "dmt/nufft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>

#if defined(__AVX2__)
#include "dmt/x86_intrinsics.hpp"
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "dmt/dm_utils.hpp"
#include "dmt/fft.hpp"
#include "dmt/simd_math.hpp"

namespace dmt::nufft {

namespace {

// Grid padding (cells) on each side, >= the widest kernel, so spreading
// never wraps inside the point loop; the pads are folded back once. 16
// complex floats keep the transformed part 64-byte aligned.
constexpr SizeType kPad = 16;
constexpr int kMaxWidth = 8;

// GCC drops __attribute__((vector_size(N))) on an alias template when N
// depends on the parameter, so kernel_vec_t<KP> becomes plain float and
// vec[i] fails ("subscripted value is neither array nor pointer"). Literal
// sizes in explicit specializations stay real vectors on GCC and Clang.
template <int KP> struct kernel_vec_type;

template <> struct kernel_vec_type<4> {
    using type = float __attribute__((vector_size(16)));
};

template <> struct kernel_vec_type<8> {
    using type = float __attribute__((vector_size(32)));
};

template <int KP> using kernel_vec_t = kernel_vec_type<KP>::type;

// Copy KP lanes into a real float[KP]. GNU vectors do not subscript reliably
// in C++ (a reference or a dependent type is not an array), and handing the
// vector object itself to spread_point trips -Warray-bounds. memcpy into an
// ordinary array is the portable materialization.
template <int KP>
inline void store_kernel_lanes(kernel_vec_t<KP> vec, float* dst) noexcept {
    static_assert(sizeof(kernel_vec_t<KP>) == KP * sizeof(float));
    std::memcpy(dst, &vec, sizeof(vec));
}

// dst[2k] += ar * v[k], dst[2k + 1] += ai * v[k] for k < KP: one point's
// kernel values (padded to KP lanes with zeros) spread onto KP interleaved
// complex cells.
template <int KP>
inline void spread_point(float* __restrict__ dst,
                         const float* __restrict__ v,
                         float ar,
                         float ai) noexcept {
#if defined(__AVX512F__)
    if constexpr (KP == 8) {
        const __m128 a2 = _mm_unpacklo_ps(_mm_set_ss(ar), _mm_set_ss(ai));
        const __m512 a =
            _mm512_castpd_ps(_mm512_broadcastsd_pd(_mm_castps_pd(a2)));
        const __m256 kv = _mm256_loadu_ps(v);
        const __m512 kv2 =
            _mm512_insertf32x8(_mm512_castps256_ps512(kv), kv, 1);
        const __m512i idx =
            _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        const __m512 d = _mm512_permutexvar_ps(idx, kv2);
        _mm512_storeu_ps(dst, _mm512_fmadd_ps(d, a, _mm512_loadu_ps(dst)));
        return;
    }
#endif
#if defined(__AVX2__)
    if constexpr (KP == 4) {
        const __m256 a  = _mm256_setr_ps(ar, ai, ar, ai, ar, ai, ar, ai);
        const __m128 kv = _mm_loadu_ps(v);
        const __m128 lo = _mm_unpacklo_ps(kv, kv); // k0 k0 k1 k1
        const __m128 hi = _mm_unpackhi_ps(kv, kv); // k2 k2 k3 k3
        const __m256 d =
            _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
        _mm256_storeu_ps(dst, _mm256_fmadd_ps(d, a, _mm256_loadu_ps(dst)));
        return;
    }
    const __m256 a = _mm256_setr_ps(ar, ai, ar, ai, ar, ai, ar, ai);
    for (int k = 0; k < KP; k += 8) {
        const __m256 kv = _mm256_loadu_ps(v + k);
        const __m256 lo = _mm256_unpacklo_ps(kv, kv); // k0 k0 k1 k1 | k4 ..
        const __m256 hi = _mm256_unpackhi_ps(kv, kv); // k2 k2 k3 k3 | k6 ..
        const __m256 d0 = _mm256_permute2f128_ps(lo, hi, 0x20);
        const __m256 d1 = _mm256_permute2f128_ps(lo, hi, 0x31);
        float* p        = dst + (2 * k);
        _mm256_storeu_ps(p, _mm256_fmadd_ps(d0, a, _mm256_loadu_ps(p)));
        _mm256_storeu_ps(p + 8, _mm256_fmadd_ps(d1, a, _mm256_loadu_ps(p + 8)));
    }
#elif defined(__ARM_NEON)
    const float32x4_t a = {ar, ai, ar, ai};
    for (int k = 0; k < KP; k += 4) {
        const float32x4_t kv = vld1q_f32(v + k);
        float* p             = dst + (2 * k);
        vst1q_f32(p, vfmaq_f32(vld1q_f32(p), vzip1q_f32(kv, kv), a));
        vst1q_f32(p + 4, vfmaq_f32(vld1q_f32(p + 4), vzip2q_f32(kv, kv), a));
    }
#else
#pragma omp simd
    for (int j = 0; j < 2 * KP; ++j) {
        dst[j] += ((j & 1) != 0 ? ai : ar) * v[j >> 1];
    }
#endif
}

// Gauss-Legendre nodes and weights on [-1, 1] (Newton on P_n).
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(static_cast<SizeType>(n));
    w.resize(static_cast<SizeType>(n));
    for (int i = 0; i < n; ++i) {
        double z  = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5));
        double dp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0;
            double p1 = z;
            for (int k = 2; k <= n; ++k) {
                const double p2 =
                    (((2.0 * k - 1.0) * z * p1) - ((k - 1.0) * p0)) / k;
                p0 = p1;
                p1 = p2;
            }
            dp             = n * ((z * p1) - p0) / ((z * z) - 1.0);
            const double d = p1 / dp;
            z -= d;
            if (std::abs(d) < 1e-16) {
                break;
            }
        }
        x[static_cast<SizeType>(i)] = z;
        w[static_cast<SizeType>(i)] = 2.0 / ((1.0 - (z * z)) * dp * dp);
    }
}

} // namespace

class Type1Plan::Impl {
public:
    Impl(SizeType modes, double tol, bool with_cpu_fft) : m_modes(modes) {
        if (modes == 0) {
            throw std::invalid_argument("NUFFT: modes must be >= 1");
        }
        if (!utils::is_finite_bits(tol) || tol < 1.0E-7 || tol > 1.0E-2) {
            throw std::invalid_argument(
                fmt::format("NUFFT: tolerance {} outside [1e-7, 1e-2]", tol));
        }
        m_w    = Type1Plan::width_for(tol);
        m_beta = 2.30 * m_w;
        m_nf   = Type1Plan::fine_grid_for(modes, tol);
        m_half = modes / 2;
        if (with_cpu_fft) {
            m_fft = std::make_unique<utils::FFTWRowPlan>(
                utils::FFTKind::kC2CBackward, m_nf);
        }

        // Kernel Fourier transform at the centred modes m = d - half:
        // Psi(m) = int psi(t) cos(2 pi m t / nf) dt, t in [-w/2, w/2].
        std::vector<double> gx;
        std::vector<double> gw;
        gauss_legendre(2 * m_w + 40, gx, gw);
        const double hw = 0.5 * m_w;
        m_inv_psi.resize(modes);
        for (SizeType d = 0; d < modes; ++d) {
            const double m =
                static_cast<double>(d) - static_cast<double>(m_half);
            double acc = 0.0;
            for (SizeType q = 0; q < gx.size(); ++q) {
                const double t = hw * gx[q];
                const double z = gx[q];
                acc += gw[q] * hw *
                       std::exp(m_beta * (std::sqrt(1.0 - (z * z)) - 1.0)) *
                       std::cos(2.0 * std::numbers::pi * m * t /
                                static_cast<double>(m_nf));
            }
            m_inv_psi[d] = static_cast<float>(1.0 / acc);
        }

        // Kernel values on the w cells a point touches, as polynomials in
        // u = 2 s - 1, s in [0, 1) the point's offset from the first cell
        // (cell k holds psi(s - w/2 + k)): Chebyshev interpolation in double,
        // converted to monomials for Horner evaluation (the kernel is smooth
        // on each cell, so the float Horner stays accurate, as in FINUFFT).
        m_deg        = m_w + 2;
        const int np = m_deg + 1;
        if (np < 6 || np > 11) {
            throw std::logic_error(fmt::format(
                "NUFFT: unsupported kernel polynomial size {}", np));
        }
        m_cheb.assign(static_cast<SizeType>(m_w * np), 0.0F);
        for (int k = 0; k < m_w; ++k) {
            std::vector<double> val(static_cast<SizeType>(np));
            for (int j = 0; j < np; ++j) {
                const double u = std::cos(std::numbers::pi * (j + 0.5) / np);
                const double t = (0.5 * (u + 1.0)) - hw + k;
                const double z = t / hw;
                val[static_cast<SizeType>(j)] =
                    std::abs(z) >= 1.0
                        ? 0.0
                        : std::exp(m_beta * (std::sqrt(1.0 - (z * z)) - 1.0));
            }
            std::vector<double> cheb_d(static_cast<SizeType>(np));
            for (int n = 0; n < np; ++n) {
                double c = 0.0;
                for (int j = 0; j < np; ++j) {
                    c += val[static_cast<SizeType>(j)] *
                         std::cos(std::numbers::pi * n * (j + 0.5) / np);
                }
                c *= (n == 0 ? 1.0 : 2.0) / np;
                cheb_d[static_cast<SizeType>(n)] = c;
            }
            // Chebyshev -> monomial in u (double), for Horner evaluation.
            std::vector<double> mono(static_cast<SizeType>(np), 0.0);
            std::vector<double> tm2(static_cast<SizeType>(np), 0.0); // T_{n-2}
            std::vector<double> tm1(static_cast<SizeType>(np), 0.0); // T_{n-1}
            tm2[0] = 1.0;                                            // T_0
            if (np > 1) {
                tm1[1] = 1.0; // T_1
            }
            for (int n = 0; n < np; ++n) {
                std::vector<double> tn(static_cast<SizeType>(np), 0.0);
                if (n == 0) {
                    tn = tm2;
                } else if (n == 1) {
                    tn = tm1;
                } else {
                    for (int q = 0; q < np; ++q) {
                        const double up =
                            q > 0 ? tm1[static_cast<SizeType>(q - 1)] : 0.0;
                        tn[static_cast<SizeType>(q)] =
                            (2.0 * up) - tm2[static_cast<SizeType>(q)];
                    }
                    tm2 = tm1;
                    tm1 = tn;
                }
                for (int q = 0; q < np; ++q) {
                    mono[static_cast<SizeType>(q)] +=
                        cheb_d[static_cast<SizeType>(n)] *
                        tn[static_cast<SizeType>(q)];
                }
            }
            for (int q = 0; q < np; ++q) {
                m_cheb[static_cast<SizeType>((k * np) + q)] =
                    static_cast<float>(mono[static_cast<SizeType>(q)]);
            }
        }
        // Transposed [n][kp] copy, zero past w, for the per-point Horner,
        // plus even/odd symmetric half-width tables [ne][4] / [no][4] using
        // p_{w-1-k}(u) = p_k(-u) for KP == 8 (w in 5..8).
        const int kp = (m_w <= 4) ? 4 : kMaxWidth;
        m_coef_t.assign(static_cast<SizeType>(np * kp), 0.0F);
        for (int k = 0; k < m_w; ++k) {
            for (int q = 0; q < np; ++q) {
                m_coef_t[static_cast<SizeType>((q * kp) + k)] =
                    m_cheb[static_cast<SizeType>((k * np) + q)];
            }
        }
        const int n_even = (np + 1) / 2;
        const int n_odd  = np / 2;
        const int half_w = (m_w + 1) / 2;
        m_even_t.assign(static_cast<SizeType>(n_even * 4), 0.0F);
        m_odd_t.assign(static_cast<SizeType>(n_odd * 4), 0.0F);
        for (int k = 0; k < half_w && k < 4; ++k) {
            for (int m = 0; m < n_even; ++m) {
                m_even_t[static_cast<SizeType>((m * 4) + k)] =
                    m_cheb[static_cast<SizeType>((k * np) + (2 * m))];
            }
            const bool is_mid = ((m_w & 1) != 0) && (k == m_w / 2);
            for (int m = 0; m < n_odd; ++m) {
                m_odd_t[static_cast<SizeType>((m * 4) + k)] =
                    is_mid
                        ? 0.0F
                        : m_cheb[static_cast<SizeType>((k * np) + (2 * m) + 1)];
            }
        }
    }

    // Generic points: locate, centre, then the located-point path.
    void execute(std::span<const double> x,
                 std::span<const ComplexType> a,
                 std::span<ComplexType> f,
                 utils::FFTVector<ComplexType>& scratch,
                 bool centred) const {
        const auto np = x.size();
        const Type1Plan::Locator loc{static_cast<double>(m_nf), 0.5 * m_w};
        const auto halfd = static_cast<double>(m_half);
        std::vector<std::int32_t> l0(np);
        std::vector<float> u(np);
        std::vector<float> ar(np);
        std::vector<float> ai(np);
        for (SizeType j = 0; j < np; ++j) {
            locate(x[j], loc, l0[j], u[j]);
            ComplexType aj = a[j];
            if (!centred) { // shift to centred modes: exp(2 pi i half x_j)
                float sn = 0.0F;
                float cs = 0.0F;
                simd::sincos_turns(
                    static_cast<float>(simd::wrap_turns(halfd * x[j])), sn, cs);
                aj *= ComplexType(cs, sn);
            }
            ar[j] = aj.real();
            ai[j] = aj.imag();
        }
        execute_points(l0.data(), u.data(), ar.data(), ai.data(), np, f,
                       scratch);
    }

    // Located points: per point, the kernel on its KP cells by one Horner
    // pass over a KP-lane vector (coefficients transposed, zero past w), then
    // one vector multiply-add into the grid. Consecutive points alternate
    // between two grid copies, so the read-modify-write of overlapping cells
    // (sorted channels land on neighbouring cells) does not serialise.
    template <int KP, int NC>
    void spread_located(const std::int32_t* l0,
                        const float* u,
                        const float* ar,
                        const float* ai,
                        SizeType np,
                        float* g0) const noexcept {
#if defined(__AVX512F__)
        if constexpr (KP == 8) {
            constexpr int kNE = (NC + 1) / 2;
            constexpr int kNO = NC / 2;
            const int half_w  = (m_w + 1) / 2;
            const auto wmask  = static_cast<__mmask16>((1U << (2 * m_w)) - 1U);
            const __m512i u_bcast = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2,
                                                      2, 2, 2, 3, 3, 3, 3);
            __m512i perm[4];
            for (int p = 0; p < 4; ++p) {
                alignas(64) int idx[16];
                const int base = 4 * p;
                for (int c = 0; c < 8; ++c) {
                    const int src =
                        (c < half_w)
                            ? (base + c)
                            : ((c < m_w) ? (16 + base + (m_w - 1 - c)) : 0);
                    idx[2 * c]     = src;
                    idx[2 * c + 1] = src;
                }
                perm[p] = _mm512_load_si512(idx);
            }
            __m512 ce[kNE];
            for (int m = 0; m < kNE; ++m) {
                ce[m] = _mm512_broadcast_f32x4(
                    _mm_loadu_ps(m_even_t.data() + (m * 4)));
            }
            __m512 co[kNO];
            for (int m = 0; m < kNO; ++m) {
                co[m] = _mm512_broadcast_f32x4(
                    _mm_loadu_ps(m_odd_t.data() + (m * 4)));
            }
            const auto spread_quad = [&](__m512 lo, __m512 hi, SizeType j0,
                                         SizeType j1, SizeType j2,
                                         SizeType j3) {
                const SizeType js[4] = {j0, j1, j2, j3};
                for (int p = 0; p < 4; ++p) {
                    const SizeType idx_j = js[p];
                    const __m512 d =
                        _mm512_maskz_permutex2var_ps(wmask, lo, perm[p], hi);
                    const __m128 as = _mm_unpacklo_ps(_mm_set_ss(ar[idx_j]),
                                                      _mm_set_ss(ai[idx_j]));
                    const __m512 a  = _mm512_castpd_ps(
                        _mm512_broadcastsd_pd(_mm_castps_pd(as)));
                    float* dst = g0 + (2 * l0[idx_j]);
                    _mm512_storeu_ps(
                        dst, _mm512_fmadd_ps(d, a, _mm512_loadu_ps(dst)));
                }
            };
            // Interleave 8 strided point streams (distance Q = np / 8) using
            // even/odd symmetric Horner (4 points per zmm, ~40% fewer FMAs).
            const SizeType q = np / 8;
            for (SizeType j = 0; j < q; ++j) {
                const SizeType i0 = j;
                const SizeType i1 = j + q;
                const SizeType i2 = j + (2 * q);
                const SizeType i3 = j + (3 * q);
                const SizeType i4 = j + (4 * q);
                const SizeType i5 = j + (5 * q);
                const SizeType i6 = j + (6 * q);
                const SizeType i7 = j + (7 * q);
                const __m512 u0   = _mm512_permutexvar_ps(
                    u_bcast, _mm512_castps128_ps512(
                                 _mm_setr_ps(u[i0], u[i1], u[i2], u[i3])));
                const __m512 u1 = _mm512_permutexvar_ps(
                    u_bcast, _mm512_castps128_ps512(
                                 _mm_setr_ps(u[i4], u[i5], u[i6], u[i7])));
                const __m512 u2_0 = _mm512_mul_ps(u0, u0);
                const __m512 u2_1 = _mm512_mul_ps(u1, u1);
                __m512 e0         = ce[kNE - 1];
                __m512 e1         = ce[kNE - 1];
                __m512 o0         = co[kNO - 1];
                __m512 o1         = co[kNO - 1];
#pragma GCC unroll 8
                for (int m = kNE - 2; m >= 0; --m) {
                    const __m512 em = ce[m];
                    e0              = _mm512_fmadd_ps(e0, u2_0, em);
                    e1              = _mm512_fmadd_ps(e1, u2_1, em);
                }
#pragma GCC unroll 8
                for (int m = kNO - 2; m >= 0; --m) {
                    const __m512 om = co[m];
                    o0              = _mm512_fmadd_ps(o0, u2_0, om);
                    o1              = _mm512_fmadd_ps(o1, u2_1, om);
                }
                const __m512 lo0 = _mm512_fmadd_ps(u0, o0, e0);
                const __m512 hi0 = _mm512_fnmadd_ps(u0, o0, e0);
                const __m512 lo1 = _mm512_fmadd_ps(u1, o1, e1);
                const __m512 hi1 = _mm512_fnmadd_ps(u1, o1, e1);
                spread_quad(lo0, hi0, i0, i1, i2, i3);
                spread_quad(lo1, hi1, i4, i5, i6, i7);
            }
            const __m512i idx_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4,
                                                     4, 5, 5, 6, 6, 7, 7);
            for (SizeType j = 8 * q; j < np; ++j) {
                __m256 w = _mm256_loadu_ps(m_coef_t.data() + ((NC - 1) * 8));
                const __m256 uj = _mm256_set1_ps(u[j]);
                for (int n = NC - 2; n >= 0; --n) {
                    w = _mm256_fmadd_ps(
                        w, uj, _mm256_loadu_ps(m_coef_t.data() + (n * 8)));
                }
                const __m512 d0 = _mm512_permutexvar_ps(
                    idx_lo,
                    _mm512_insertf32x8(_mm512_castps256_ps512(w), w, 1));
                const __m128 a0s =
                    _mm_unpacklo_ps(_mm_set_ss(ar[j]), _mm_set_ss(ai[j]));
                const __m512 a0 =
                    _mm512_castpd_ps(_mm512_broadcastsd_pd(_mm_castps_pd(a0s)));
                float* p0 = g0 + (2 * l0[j]);
                _mm512_storeu_ps(p0,
                                 _mm512_fmadd_ps(d0, a0, _mm512_loadu_ps(p0)));
            }
            return;
        }
#elif defined(__AVX2__)
        if constexpr (KP == 8) {
            constexpr int kNE = (NC + 1) / 2;
            constexpr int kNO = NC / 2;
            __m256 ce[kNE];
            for (int m = 0; m < kNE; ++m) {
                const __m128 cm = _mm_loadu_ps(m_even_t.data() + (m * 4));
                ce[m] = _mm256_insertf128_ps(_mm256_castps128_ps256(cm), cm, 1);
            }
            __m256 co[kNO];
            for (int m = 0; m < kNO; ++m) {
                const __m128 cm = _mm_loadu_ps(m_odd_t.data() + (m * 4));
                co[m] = _mm256_insertf128_ps(_mm256_castps128_ps256(cm), cm, 1);
            }
            const auto unpack_spread_pair = [&](__m256 lo, __m256 hi,
                                                SizeType j0, SizeType j1) {
                alignas(32) float vlo[8];
                alignas(32) float vhi[8];
                _mm256_store_ps(vlo, lo);
                _mm256_store_ps(vhi, hi);
                const int half_w     = (m_w + 1) / 2;
                const SizeType js[2] = {j0, j1};
                for (int p = 0; p < 2; ++p) {
                    alignas(32) float t0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    const int off           = 4 * p;
                    for (int c = 0; c < half_w; ++c) {
                        t0[c] = vlo[off + c];
                    }
                    for (int c = half_w; c < m_w; ++c) {
                        t0[c] = vhi[off + (m_w - 1 - c)];
                    }
                    spread_point<8>(g0 + (2 * l0[js[p]]), t0, ar[js[p]],
                                    ai[js[p]]);
                }
            };
            const SizeType q = np / 8;
            for (SizeType j = 0; j < q; ++j) {
                const SizeType idx[8] = {j,           j + q,       j + (2 * q),
                                         j + (3 * q), j + (4 * q), j + (5 * q),
                                         j + (6 * q), j + (7 * q)};
                __m256 uv[4];
                __m256 u2[4];
                __m256 ev[4];
                __m256 ov[4];
                for (int p = 0; p < 4; ++p) {
                    uv[p] = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(u[idx[2 * p]])),
                        _mm_set1_ps(u[idx[2 * p + 1]]), 1);
                    u2[p] = _mm256_mul_ps(uv[p], uv[p]);
                    ev[p] = ce[kNE - 1];
                    ov[p] = co[kNO - 1];
                }
#pragma GCC unroll 8
                for (int m = kNE - 2; m >= 0; --m) {
                    const __m256 em = ce[m];
                    for (int p = 0; p < 4; ++p) {
                        ev[p] = _mm256_fmadd_ps(ev[p], u2[p], em);
                    }
                }
#pragma GCC unroll 8
                for (int m = kNO - 2; m >= 0; --m) {
                    const __m256 om = co[m];
                    for (int p = 0; p < 4; ++p) {
                        ov[p] = _mm256_fmadd_ps(ov[p], u2[p], om);
                    }
                }
                for (int p = 0; p < 4; ++p) {
                    const __m256 lo = _mm256_fmadd_ps(uv[p], ov[p], ev[p]);
                    const __m256 hi = _mm256_fnmadd_ps(uv[p], ov[p], ev[p]);
                    unpack_spread_pair(lo, hi, idx[2 * p], idx[2 * p + 1]);
                }
            }
            for (SizeType j = 8 * q; j < np; ++j) {
                __m256 w = _mm256_loadu_ps(m_coef_t.data() + ((NC - 1) * 8));
                const __m256 uj = _mm256_set1_ps(u[j]);
                for (int n = NC - 2; n >= 0; --n) {
                    w = _mm256_fmadd_ps(
                        w, uj, _mm256_loadu_ps(m_coef_t.data() + (n * 8)));
                }
                alignas(32) float t0[8];
                _mm256_store_ps(t0, w);
                spread_point<8>(g0 + (2 * l0[j]), t0, ar[j], ai[j]);
            }
            return;
        }
#endif
        using V          = kernel_vec_t<KP>;
        constexpr int kP = 8;
        const auto* c    = reinterpret_cast<const V*>(m_coef_t.data());
        V v[kP];
        const SizeType q = np / kP;
        for (SizeType j = 0; j < q; ++j) {
            for (int p = 0; p < kP; ++p) {
                v[p] = c[NC - 1];
            }
#pragma GCC unroll 24
            for (int n = NC - 2; n >= 0; --n) {
                const V cn = c[n];
                for (int p = 0; p < kP; ++p) {
                    v[p] = (v[p] * u[j + (static_cast<SizeType>(p) * q)]) + cn;
                }
            }
            for (int p = 0; p < kP; ++p) {
                const SizeType idx = j + (static_cast<SizeType>(p) * q);
                alignas(64) float t0[KP];
                store_kernel_lanes<KP>(v[p], t0);
                spread_point<KP>(g0 + (2 * l0[idx]), t0, ar[idx], ai[idx]);
            }
        }
        for (SizeType j = kP * q; j < np; ++j) {
            V w = c[NC - 1];
            for (int n = NC - 2; n >= 0; --n) {
                w = (w * u[j]) + c[n];
            }
            alignas(64) float t0[KP];
            store_kernel_lanes<KP>(w, t0);
            spread_point<KP>(g0 + (2 * l0[j]), t0, ar[j], ai[j]);
        }
    }

    template <int KP>
    void spread_located_nc(const std::int32_t* l0,
                           const float* u,
                           const float* ar,
                           const float* ai,
                           SizeType np,
                           float* g0) const noexcept {
        switch (m_deg + 1) {
#define DMT_NUFFT_NC(n)                                                        \
    case n:                                                                    \
        spread_located<KP, n>(l0, u, ar, ai, np, g0);                          \
        return;
            DMT_NUFFT_NC(6)
            DMT_NUFFT_NC(7)
            DMT_NUFFT_NC(8)
            DMT_NUFFT_NC(9)
            DMT_NUFFT_NC(10)
            DMT_NUFFT_NC(11)
#undef DMT_NUFFT_NC
        default:
            std::abort();
        }
    }

    [[nodiscard]] SizeType points_scratch_size() const noexcept {
        return m_nf + (2 * kPad);
    }

    void execute_points(const std::int32_t* l0,
                        const float* u,
                        const float* ar,
                        const float* ai,
                        SizeType np,
                        std::span<ComplexType> f,
                        utils::FFTVector<ComplexType>& scratch,
                        float scale = 1.0F) const {
        const auto ext_n = m_nf + (2 * kPad);
        if (scratch.size() < ext_n) {
            scratch.assign(ext_n, ComplexType{});
        }
        ComplexType* e0 = scratch.data();
        std::fill_n(e0, ext_n, ComplexType{});
        auto* g0 = reinterpret_cast<float*>(e0 + kPad);
        if (m_w <= 4) {
            spread_located_nc<4>(l0, u, ar, ai, np, g0);
        } else {
            spread_located_nc<kMaxWidth>(l0, u, ar, ai, np, g0);
        }
        finish(e0, f, scale);
    }

    // Pads -> periodic grid, FFT, deconvolution of the wanted modes.
    void finish(ComplexType* ext,
                std::span<ComplexType> f,
                float scale = 1.0F) const {
        ComplexType* grid         = ext + kPad;
        const SizeType left_shift = m_nf - (kPad % m_nf);
        for (SizeType l = 0; l < kPad; ++l) {
            grid[l % m_nf] += grid[m_nf + l];        // right overflow
            grid[(l + left_shift) % m_nf] += ext[l]; // left overflow
        }
        if (!m_fft) {
            throw std::logic_error(
                "NUFFT: execute() called on a table-only Type1Plan");
        }
        m_fft->c2c(grid);
        const auto half = static_cast<SizeType>(m_half);
        // m = d - half >= 0: grid[m]; m < 0: grid[nf + m].
        for (SizeType d = 0; d < std::min(half, m_modes); ++d) {
            f[d] = grid[m_nf - half + d] * (m_inv_psi[d] * scale);
        }
        for (SizeType d = half; d < m_modes; ++d) {
            f[d] = grid[d - half] * (m_inv_psi[d] * scale);
        }
    }

    SizeType m_modes;
    int m_w{};
    int m_deg{};
    std::vector<float> m_cheb; // [w][deg + 1] monomial coefficients
    utils::FFTVector<float>
        m_coef_t; // [deg + 1][kMaxWidth], zero past w (64 B aligned)
    utils::FFTVector<float> m_even_t; // [(deg + 2) / 2][4] symmetric even terms
    utils::FFTVector<float> m_odd_t;  // [(deg + 1) / 2][4] symmetric odd terms
    double m_beta{};
    SizeType m_nf{};
    SizeType m_half{};
    std::vector<float> m_inv_psi;
    std::unique_ptr<utils::FFTWRowPlan> m_fft;
};

Type1Plan::Type1Plan(SizeType modes, double tol, bool with_cpu_fft)
    : m_impl(std::make_unique<Impl>(modes, tol, with_cpu_fft)) {}
Type1Plan::~Type1Plan()                                     = default;
Type1Plan::Type1Plan(Type1Plan&& other) noexcept            = default;
Type1Plan& Type1Plan::operator=(Type1Plan&& other) noexcept = default;

SizeType Type1Plan::scratch_size() const noexcept {
    return m_impl->points_scratch_size();
}
SizeType Type1Plan::memory_bytes() const noexcept {
    return (m_impl->m_cheb.size() + m_impl->m_coef_t.size() +
            m_impl->m_even_t.size() + m_impl->m_odd_t.size() +
            m_impl->m_inv_psi.size()) *
           sizeof(float);
}
SizeType Type1Plan::modes() const noexcept { return m_impl->m_modes; }
SizeType Type1Plan::fine_grid() const noexcept { return m_impl->m_nf; }

// Width and shape for upsampling 2 (Barnett et al. 2019).
int Type1Plan::width_for(double tol) {
    return std::clamp(static_cast<int>(std::ceil(-std::log10(tol))) + 1, 2,
                      kMaxWidth);
}

SizeType Type1Plan::memory_bytes_for(SizeType modes, double tol) {
    const int w  = width_for(tol);
    const int np = w + 3;
    const int kp = (w <= 4) ? 4 : kMaxWidth;
    return (static_cast<SizeType>(w * np) + static_cast<SizeType>(np * kp) +
            static_cast<SizeType>(np * 4) + modes) *
           sizeof(float);
}

// Fine grid: >= 2 M cells; among the FFT-friendly lengths up to 15% longer,
// pick the lowest arithmetic radix-weighted n log n cost (portable across
// FFTW, cuFFT and rocFFT, with zero FFTW planner calls or mutex contention).
SizeType Type1Plan::fine_grid_for(SizeType modes, double tol) {
    const auto w         = static_cast<SizeType>(width_for(tol));
    const SizeType n_min = std::max<SizeType>(2 * modes, 2 * w);
    SizeType nf          = utils::next_fft_size(n_min);
    double best          = std::numeric_limits<double>::max();
    for (SizeType n = nf; n <= n_min + (n_min / 7);
         n          = utils::next_fft_size(n + 1)) {
        SizeType t = n;
        int c3     = 0;
        int c5     = 0;
        int c7     = 0;
        while ((t & 1U) == 0U) {
            t >>= 1U;
        }
        while (t % 3U == 0U) {
            t /= 3U;
            ++c3;
        }
        while (t % 5U == 0U) {
            t /= 5U;
            ++c5;
        }
        while (t % 7U == 0U) {
            t /= 7U;
            ++c7;
        }
        const double nd = static_cast<double>(n);
        // For large C2C grids (> 8192), mixed radix-5 factors (e.g. 15360 =
        // 2^10*3*5) trigger multi-pass fallbacks in GPU FFT libraries; gently
        // prefer 3-smooth / power-of-2 sizes (e.g. 12288, 16384) there.
        const double w5     = (n > 8192) ? 0.20 : 0.08;
        const double factor = 1.0 + (0.04 * c3) + (w5 * c5) + (0.25 * c7);
        const double cost   = factor * nd * std::log2(nd);
        if (cost < best) {
            best = cost;
            nf   = n;
        }
    }
    return nf;
}
int Type1Plan::width() const noexcept { return m_impl->m_w; }

void Type1Plan::execute(std::span<const double> x,
                        std::span<const ComplexType> a,
                        std::span<ComplexType> f,
                        utils::FFTVector<ComplexType>& scratch,
                        bool centred) const {
    if (x.size() != a.size() || f.size() != m_impl->m_modes) {
        throw std::invalid_argument("NUFFT: size mismatch in execute()");
    }
    if (x.empty()) {
        std::fill(f.begin(), f.end(), ComplexType{});
        return;
    }
    m_impl->execute(x, a, f, scratch, centred);
}
SizeType Type1Plan::half() const noexcept { return m_impl->m_half; }
Type1Plan::Locator Type1Plan::locator() const noexcept {
    return {static_cast<double>(m_impl->m_nf), 0.5 * m_impl->m_w};
}
void Type1Plan::execute_points(std::span<const std::int32_t> l0,
                               std::span<const float> u,
                               std::span<const float> ar,
                               std::span<const float> ai,
                               std::span<ComplexType> f,
                               utils::FFTVector<ComplexType>& scratch,
                               float scale) const {
    const auto np = l0.size();
    if (u.size() != np || ar.size() != np || ai.size() != np ||
        f.size() != m_impl->m_modes) {
        throw std::invalid_argument("NUFFT: size mismatch in execute_points()");
    }
    m_impl->execute_points(l0.data(), u.data(), ar.data(), ai.data(), np, f,
                           scratch, scale);
}
double Type1Plan::beta() const noexcept { return m_impl->m_beta; }
std::span<const float> Type1Plan::deconvolution() const noexcept {
    return m_impl->m_inv_psi;
}
std::span<const float> Type1Plan::kernel_monomials() const noexcept {
    return m_impl->m_cheb;
}
int Type1Plan::kernel_degree() const noexcept { return m_impl->m_deg; }

} // namespace dmt::nufft
