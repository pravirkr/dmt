/**
 * @file ddmt_cpu.cpp
 * @brief DDMT CPU engine: direct (brute-force) delay-and-sum. Every trial
 * sums every active channel; nothing is shared between trials.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "dmt/bitslice_csa.hpp"

#include "ddmt_cpu_engine.hpp"

namespace dmt::algorithms {

namespace {

using ddmt_cpu::Acc;
using ddmt_cpu::kMaxSources;
using ddmt_cpu::kPad;
using ddmt_cpu::kU16FlushChans;
using ddmt_cpu::Segments;
using ddmt_cpu::stage_window;
using ddmt_cpu::Tiling;
using ddmt_cpu::Win;

// Partial accumulator lane type for DDMT: <=8-bit accumulates in uint16
// (<=4-bit sums groups of <=16 uint8 channels in 8-bit SIMD registers before
// widening into uint16, flushing to int32 only every kU16FlushChans).
template <unsigned NBITS>
using DirectPart = std::conditional_t<NBITS <= 8, uint16_t, Win<NBITS>>;

// Channels summed per staged pass: 16 for <=8-bit (16*15 = 240 <= 255 in
// uint8 SIMD lanes), 10 for 16-bit and float32 to keep staged windows compact
// and avoid GPR pointer spill.
template <typename W> constexpr int kChanGroup = sizeof(W) <= 2 ? 16 : 10;
static_assert(kChanGroup<uint8_t> <= kMaxSources);
static_assert(kChanGroup<uint16_t> <= kMaxSources);
static_assert(kChanGroup<float> <= kMaxSources);

constexpr SizeType align64(SizeType n) noexcept {
    return (n + 63U) & ~SizeType{63};
}

// Channel group size for AVX-512 bit-sliced 1-bit and 2-bit DDMT:
// 64 channels * 192 B = 12 KiB (1b) / 24 KiB (2b), fitting inside L1D.
constexpr int kBsChanGroup       = 64;
constexpr SizeType kBsGuardBytes = 16;

constexpr bool can_use_cpu_bitslice(SizeType nbits, SizeType nact) noexcept {
#if defined(__AVX512F__)
    if (nbits != 1 && nbits != 2) {
        return false;
    }
    // 1-bit wins from 64+ active channels; 2-bit pays de-interleave staging
    // overhead and wins above ~1024 active channels.
    const SizeType min_ch = (nbits == 1) ? SizeType{64} : SizeType{1024};
    if (nact < min_ch) {
        return false;
    }
    const std::uint64_t max_sum =
        static_cast<std::uint64_t>(nact) * ((1ULL << nbits) - 1ULL);
    return max_sum <= 65535ULL;
#else
    (void)nbits;
    (void)nact;
    return false;
#endif
}

#if defined(__AVX512F__)
namespace bs = dmt::algorithms::bitslice;

/// Copies @p nbits_copy logical bits starting at @p src_bit of @p src (row
/// length @p row_bytes) to bit 0 of @p dst, masking trailing bits in the last
/// written byte to 0.
inline void extract_bits_aligned0(const uint8_t* src,
                                  SizeType row_bytes,
                                  SizeType src_bit,
                                  SizeType nbits_copy,
                                  uint8_t* dst) noexcept {
    if (nbits_copy == 0) {
        return;
    }
    const SizeType byte0  = src_bit >> 3U;
    const unsigned shift  = static_cast<unsigned>(src_bit & 7U);
    const SizeType nbytes = (nbits_copy + 7U) >> 3U;
    if (shift == 0U) {
        std::memcpy(dst, src + byte0, nbytes);
    } else {
        const unsigned inv = 8U - shift;
        for (SizeType i = 0; i < nbytes; ++i) {
            const uint32_t lo = src[byte0 + i];
            const uint32_t hi =
                (byte0 + i + 1 < row_bytes) ? src[byte0 + i + 1] : 0U;
            dst[i] = static_cast<uint8_t>((lo >> shift) | (hi << inv));
        }
    }
    const unsigned tail = static_cast<unsigned>(nbits_copy & 7U);
    if (tail != 0U) {
        dst[nbytes - 1] &= static_cast<uint8_t>((1U << tail) - 1U);
    }
}

/// Copies @p bit_len logical bits [bit0, bit0 + bit_len) of two-segment row
/// @p r (each sample is NBITS wide, so a_bits = seg.a_len * NBITS) into @p dst
/// starting at bit 0, zeroing any tail bits plus kBsGuardBytes trailing bytes.
template <unsigned NBITS>
inline void stage_bits_raw(const Segments& seg,
                           SizeType r,
                           SizeType bit0,
                           SizeType bit_len,
                           uint8_t* dst) noexcept {
    const SizeType a_bits      = seg.a_len * NBITS;
    const SizeType total_bytes = (bit_len + 7U) >> 3U;
    const SizeType n_a =
        (bit0 < a_bits) ? std::min(bit_len, a_bits - bit0) : SizeType{0};
    const SizeType n_b = bit_len - n_a;

    if (n_a > 0) {
        const uint8_t* row_a = seg.a + (r * seg.a_row_bytes);
        extract_bits_aligned0(row_a, seg.a_row_bytes, bit0, n_a, dst);
    }
    if (n_b > 0) {
        const uint8_t* row_b = seg.b + (r * seg.b_row_bytes);
        if (n_a == 0) {
            extract_bits_aligned0(row_b, seg.b_row_bytes, bit0 - a_bits, n_b,
                                  dst);
        } else {
            // Segment A wrote [0, n_a) with trailing bits in dst[n_a >> 3]
            // masked to 0; append [0, n_b) of row_b at logical bit offset n_a.
            const SizeType dst_byte = n_a >> 3U;
            const unsigned dst_sh   = static_cast<unsigned>(n_a & 7U);
            const SizeType b_bytes  = (n_b + 7U) >> 3U;
            if (dst_sh == 0U) {
                std::memcpy(dst + dst_byte, row_b, b_bytes);
            } else {
                const unsigned inv = 8U - dst_sh;
                for (SizeType i = 0; i < b_bytes; ++i) {
                    const uint32_t v = row_b[i];
                    dst[dst_byte + i] |= static_cast<uint8_t>(v << dst_sh);
                    dst[dst_byte + i + 1] = static_cast<uint8_t>(v >> inv);
                }
            }
            const unsigned tail = static_cast<unsigned>(bit_len & 7U);
            if (tail != 0U) {
                dst[total_bytes - 1] &= static_cast<uint8_t>((1U << tail) - 1U);
            }
        }
    }
    std::memset(dst + total_bytes, 0, kBsGuardBytes);
}

inline bs::Vec512 load_shifted_512(const uint8_t* row, int bit_off) noexcept {
    const int byte_off   = bit_off >> 3;
    const unsigned shift = static_cast<unsigned>(bit_off & 7);
    const __m512i v0 =
        _mm512_loadu_si512(reinterpret_cast<const void*>(row + byte_off));
#if defined(__AVX512VBMI2__)
    const __m512i v1 =
        _mm512_loadu_si512(reinterpret_cast<const void*>(row + byte_off + 8));
    return bs::Vec512{_mm512_shrdv_epi64(
        v0, v1, _mm512_set1_epi64(static_cast<long long>(shift)))};
#else
    if (shift == 0U) {
        return bs::Vec512{v0};
    }
    const __m512i v1 =
        _mm512_loadu_si512(reinterpret_cast<const void*>(row + byte_off + 8));
    const __m128i sr = _mm_cvtsi32_si128(static_cast<int>(shift));
    const __m128i sl = _mm_cvtsi32_si128(static_cast<int>(64U - shift));
    return bs::Vec512{
        _mm512_or_si512(_mm512_srl_epi64(v0, sr), _mm512_sll_epi64(v1, sl))};
#endif
}
#endif // __AVX512F__

class DirectAlgo {
public:
    static constexpr const char* kName = "DDMT";
    // Output samples per work unit (time tile).
    static constexpr int kTimeTile     = 512;
    static constexpr bool kDeferTiling = true;

    DirectAlgo(const plans::DDMTPlan& plan,
               const Tiling& tiling,
               int nthreads,
               SizeType nbeams,
               bool defer_allocation)
        : m_plan(plan),
          m_t(tiling),
          m_nthreads(nthreads),
          m_nbeams(nbeams),
          m_deferred(defer_allocation) {
        compute_scratch_layout();
        if (defer_allocation) {
            return;
        }
        if (m_scratch_total > 0) {
            m_scratch.reserve(m_scratch_total);
            m_scratch.resize(m_scratch_total, 0);
        }
        // offs stored group-major inside each DM tile: [td][k0][d][j] so the
        // inner DM loop walks a single contiguous 8 KiB slice instead of
        // striding by nact (~21 KiB) across every DM.
        const auto nact = m_t.active.size();
        const auto tdm  = static_cast<SizeType>(m_t.tdm);
        m_offs.assign(m_t.ndm * nact, 0);
        if (m_t.ndm == 0 || nact == 0) {
            return;
        }
        const SizeType gsz =
            m_use_bitslice
                ? SizeType{kBsChanGroup}
                : (m_plan.get_nbits() <= 8 ? SizeType{kChanGroup<uint8_t>}
                                           : SizeType{kChanGroup<float>});
        const SizeType ntd = m_t.ntile();
        std::vector<int32_t> row(nact);
        for (SizeType td = 0; td < ntd; ++td) {
            const SizeType d0 = td * tdm;
            const SizeType nd = std::min(tdm, m_t.ndm - d0);
            const int* base   = m_t.base.data() + (td * nact);
            uint16_t* toffs   = m_offs.data() + (d0 * nact);
            for (SizeType d = 0; d < nd; ++d) {
                const SizeType dm_idx = m_t.order[d0 + d];
                plan.fill_delays_indexed(std::span<const SizeType>(&dm_idx, 1),
                                         m_t.active, row);
                for (SizeType k0 = 0; k0 < nact; k0 += gsz) {
                    const SizeType ng = std::min(gsz, nact - k0);
                    uint16_t* gd      = toffs + (k0 * nd) + (d * ng);
                    for (SizeType j = 0; j < ng; ++j) {
                        gd[j] =
                            static_cast<uint16_t>(row[k0 + j] - base[k0 + j]);
                    }
                }
            }
        }
    }

    /**
     * @brief Delay-and-sum over output samples [0, n_out).
     * @details
     * Work units are (beam, time tile, DM tile), DM tile fastest so that
     * concurrently running units read overlapping input. Per group of
     * kChanGroup active channels a unit stages each channel's window
     * [t0 + base, t0 + base + T + spread) once (unpacked and widened;
     * two-segment aware), and every trial of the tile adds the group's
     * delayed slices into its accumulator row in one kernel call.
     */
    template <unsigned NBITS>
    void dedisperse(const Segments& seg,
                    SizeType n_out,
                    Acc<NBITS>* out,
                    SizeType nbeams_run = 0) {
        using A           = Acc<NBITS>;
        using W           = Win<NBITS>;
        using P           = DirectPart<NBITS>;
        constexpr bool kU = NBITS <= 8;
        const auto nb     = nbeams_run > 0 ? nbeams_run : m_nbeams;
        const auto nchans = m_plan.get_nchans();
        const auto nact   = static_cast<int>(m_t.active.size());
        if (n_out == 0 || m_t.ndm == 0 || nb == 0) {
            return;
        }
        if (nact == 0) {
            std::fill_n(out, nb * m_t.ndm * n_out, A{0});
            return;
        }
#if defined(__AVX512F__)
        if constexpr (NBITS == 1 || NBITS == 2) {
            if (m_use_bitslice) {
                dedisperse_bitslice<NBITS>(seg, n_out, out, nb);
                return;
            }
        }
#endif
        const bool need_acc = kU && (nact > kU16FlushChans<NBITS>);
        const auto tdm      = static_cast<SizeType>(m_t.tdm);
        // Window rows padded to an odd number of cache lines apart: input
        // rows are often a multiple of 4 KiB apart, and reading several in
        // step would thrash L1 sets.
        const auto wstride = m_wstride;
        const auto ntt     = (n_out + kTimeTile - 1) / kTimeTile;
        const auto ntd     = (m_t.ndm + tdm - 1) / tdm;
        const auto nunits  = nb * ntt * ntd;
        const auto ndm     = m_t.ndm;
        const auto nacts   = static_cast<SizeType>(nact);

#pragma omp parallel num_threads(m_nthreads)
        {
            const auto tid  = static_cast<SizeType>(omp_get_thread_num());
            uint8_t* base_s = m_scratch.data() + (tid * m_thread_stride);
            auto* win       = reinterpret_cast<W*>(base_s + m_off_win);
            auto* part      = reinterpret_cast<P*>(base_s + m_off_part);
            auto* acc       = reinterpret_cast<A*>(base_s + m_off_acc);
            const W* ptr[kChanGroup<W>];

            const auto run_unit = [&](SizeType u) {
                const auto beam = u / (ntt * ntd);
                const auto rem  = u % (ntt * ntd);
                const auto tt   = rem / ntd;
                const auto td   = rem % ntd;
                const auto t0   = tt * kTimeTile;
                const int cnt =
                    static_cast<int>(std::min<SizeType>(kTimeTile, n_out - t0));
                const auto nd        = std::min(tdm, ndm - (td * tdm));
                const auto row0      = beam * nchans;
                const int* base      = m_t.base.data() + (td * nacts);
                const int* spread    = m_t.spreads.data() + (td * nacts);
                const uint16_t* offs = m_offs.data() + (td * tdm * nacts);

                std::fill_n(part, nd * kTimeTile, P{0});
                if (need_acc) {
                    std::fill_n(acc, nd * kTimeTile, A{0});
                }
                int since_flush = 0;
                for (int k0 = 0; k0 < nact; k0 += kChanGroup<W>) {
                    const int ng = std::min(kChanGroup<W>, nact - k0);
                    for (int j = 0; j < ng; ++j) {
                        const auto k   = k0 + j;
                        const auto r   = row0 + m_t.active[k];
                        const auto g0  = t0 + static_cast<SizeType>(base[k]);
                        const auto len = static_cast<SizeType>(cnt + spread[k]);
                        stage_window<NBITS>(seg, r, g0, len,
                                            win + (j * wstride));
                    }
                    const uint16_t* goffs =
                        offs + (static_cast<SizeType>(k0) * nd);
                    for (SizeType d = 0; d < nd; ++d) {
                        const uint16_t* od =
                            goffs + (d * static_cast<SizeType>(ng));
                        for (int j = 0; j < ng; ++j) {
                            ptr[j] = win + (j * wstride) + od[j];
                        }
                        if constexpr (NBITS <= 4) {
                            ddmt_cpu::sum_u8_into_u16<kChanGroup<W>>(
                                part + (d * kTimeTile), ptr, ng, cnt);
                        } else {
                            ddmt_cpu::sum_into<kChanGroup<W>>(
                                part + (d * kTimeTile), ptr, ng, cnt,
                                /*accumulate=*/true);
                        }
                    }
                    if constexpr (kU) {
                        if (need_acc) {
                            since_flush += ng;
                            if (k0 + kChanGroup<W> >= nact ||
                                since_flush + kChanGroup<W> >
                                    kU16FlushChans<NBITS>) {
                                ddmt_cpu::flush(part, acc, nd, cnt, kTimeTile);
                                since_flush = 0;
                            }
                        }
                    }
                }
                auto* ob = out + (beam * ndm * n_out);
                for (SizeType d = 0; d < nd; ++d) {
                    auto* o = ob + (m_t.order[(td * tdm) + d] * n_out) + t0;
                    if (need_acc) {
                        std::copy_n(acc + (d * kTimeTile), cnt, o);
                    } else {
                        const P* p = part + (d * kTimeTile);
                        for (int s = 0; s < cnt; ++s) {
                            o[s] = static_cast<A>(p[s]);
                        }
                    }
                }
            };
            const SizeType per_beam = ntt * ntd;
            const SizeType nc =
                m_nthreads > 1 ? nb - (nb % static_cast<SizeType>(m_nthreads))
                               : 0;
            if (nc > 0) {
#pragma omp for schedule(static) nowait
                for (SizeType beam = 0; beam < nc; ++beam) {
                    const SizeType u0 = beam * per_beam;
                    for (SizeType u = u0; u < u0 + per_beam; ++u) {
                        run_unit(u);
                    }
                }
            }
            if (nc < nb) {
#pragma omp for schedule(dynamic, 1)
                for (SizeType u = nc * per_beam; u < nunits; ++u) {
                    run_unit(u);
                }
            }
        }
    }

private:
#if defined(__AVX512F__)
    template <unsigned NBITS>
    void dedisperse_bitslice(const Segments& seg,
                             SizeType n_out,
                             int32_t* out,
                             SizeType nb) {
        static_assert(NBITS == 1 || NBITS == 2);
        const auto nchans  = m_plan.get_nchans();
        const auto nact    = static_cast<int>(m_t.active.size());
        const auto tdm     = static_cast<SizeType>(m_t.tdm);
        const auto bstride = m_wstride;
        const auto ntt     = (n_out + kTimeTile - 1) / kTimeTile;
        const auto ntd     = (m_t.ndm + tdm - 1) / tdm;
        const auto nunits  = nb * ntt * ntd;
        const auto ndm     = m_t.ndm;
        const auto nacts   = static_cast<SizeType>(nact);

#pragma omp parallel num_threads(m_nthreads)
        {
            const auto tid  = static_cast<SizeType>(omp_get_thread_num());
            uint8_t* base_s = m_scratch.data() + (tid * m_thread_stride);
            uint8_t* win_b0 = base_s + m_off_win;
            uint8_t* win_b1 =
                NBITS == 2 ? (win_b0 + (kBsChanGroup * bstride)) : nullptr;
            uint8_t* planes_raw = base_s + m_off_part;
            uint8_t* tmp_2b     = NBITS == 2 ? (base_s + m_off_acc) : nullptr;
            alignas(64) int32_t out_tmp[kTimeTile];

#pragma omp for schedule(dynamic, 1)
            for (SizeType u = 0; u < nunits; ++u) {
                const auto beam = u / (ntt * ntd);
                const auto rem  = u % (ntt * ntd);
                const auto tt   = rem / ntd;
                const auto td   = rem % ntd;
                const auto t0   = tt * kTimeTile;
                const int cnt =
                    static_cast<int>(std::min<SizeType>(kTimeTile, n_out - t0));
                const auto nd        = std::min(tdm, ndm - (td * tdm));
                const auto row0      = beam * nchans;
                const int* base      = m_t.base.data() + (td * nacts);
                const int* spread    = m_t.spreads.data() + (td * nacts);
                const uint16_t* offs = m_offs.data() + (td * tdm * nacts);
                auto* ob             = out + (beam * ndm * n_out);

                for (int k0 = 0; k0 < nact; k0 += kBsChanGroup) {
                    const int ng        = std::min(kBsChanGroup, nact - k0);
                    const bool is_first = (k0 == 0);
                    const bool is_last  = (k0 + ng >= nact);
                    for (int j = 0; j < ng; ++j) {
                        const auto k   = k0 + j;
                        const auto r   = row0 + m_t.active[k];
                        const auto g0  = t0 + static_cast<SizeType>(base[k]);
                        const auto len = static_cast<SizeType>(cnt + spread[k]);
                        if constexpr (NBITS == 1) {
                            stage_bits_raw<1>(seg, r, g0, len,
                                              win_b0 + (j * bstride));
                        } else {
                            stage_bits_raw<2>(seg, r, g0 * 2U, len * 2U,
                                              tmp_2b);
                            const SizeType nwords64 = (len + 63U) >> 6U;
                            uint8_t* dst0           = win_b0 + (j * bstride);
                            uint8_t* dst1           = win_b1 + (j * bstride);
                            for (SizeType q = 0; q < nwords64; ++q) {
                                uint64_t w0 = 0;
                                uint64_t w1 = 0;
                                std::memcpy(&w0, tmp_2b + (q * 16U), 8);
                                std::memcpy(&w1, tmp_2b + (q * 16U) + 8U, 8);
                                uint64_t b0_64 = 0;
                                uint64_t b1_64 = 0;
                                bs::deinterleave_2bit_64(w0, w1, b0_64, b1_64);
                                std::memcpy(dst0 + (q * 8U), &b0_64, 8);
                                std::memcpy(dst1 + (q * 8U), &b1_64, 8);
                            }
                            const SizeType pbytes = (len + 7U) >> 3U;
                            const unsigned tail =
                                static_cast<unsigned>(len & 7U);
                            if (tail != 0U) {
                                const auto mask =
                                    static_cast<uint8_t>((1U << tail) - 1U);
                                dst0[pbytes - 1] &= mask;
                                dst1[pbytes - 1] &= mask;
                            }
                            std::memset(dst0 + pbytes, 0, kBsGuardBytes);
                            std::memset(dst1 + pbytes, 0, kBsGuardBytes);
                        }
                    }

                    const uint16_t* goffs =
                        offs + (static_cast<SizeType>(k0) * nd);
                    for (SizeType d = 0; d < nd; ++d) {
                        const uint16_t* od =
                            goffs + (d * static_cast<SizeType>(ng));
                        bs::Vec512 p[16];
                        if (is_first) {
                            for (int pl = 0; pl < 16; ++pl) {
                                p[pl] = bs::WordOps<bs::Vec512>::zero();
                            }
                        } else {
                            const uint8_t* srcp = planes_raw + (d * 16U * 64U);
                            for (int pl = 0; pl < 16; ++pl) {
                                p[pl].v = _mm512_loadu_si512(srcp + (pl * 64));
                            }
                        }

                        if constexpr (NBITS == 1) {
                            int j = 0;
                            for (; j + 32 <= ng; j += 32) {
                                bs::add_1bit_group32_fn<16, bs::Vec512>(
                                    p, [&](int i) {
                                        return load_shifted_512(
                                            win_b0 + ((j + i) * bstride),
                                            od[j + i]);
                                    });
                            }
                            for (; j + 16 <= ng; j += 16) {
                                bs::add_1bit_group16_fn<16, bs::Vec512>(
                                    p, [&](int i) {
                                        return load_shifted_512(
                                            win_b0 + ((j + i) * bstride),
                                            od[j + i]);
                                    });
                            }
                            for (; j < ng; ++j) {
                                bs::ripple_add<0, 16>(
                                    p, load_shifted_512(win_b0 + (j * bstride),
                                                        od[j]));
                            }
                        } else {
                            int j = 0;
                            for (; j + 16 <= ng; j += 16) {
                                bs::add_2bit_group16_fn<16, bs::Vec512>(
                                    p,
                                    [&](int i) {
                                        return load_shifted_512(
                                            win_b0 + ((j + i) * bstride),
                                            od[j + i]);
                                    },
                                    [&](int i) {
                                        return load_shifted_512(
                                            win_b1 + ((j + i) * bstride),
                                            od[j + i]);
                                    });
                            }
                            for (; j < ng; ++j) {
                                const int off = od[j];
                                bs::ripple_add<0, 16>(
                                    p, load_shifted_512(win_b0 + (j * bstride),
                                                        off));
                                bs::ripple_add<1, 16>(
                                    p, load_shifted_512(win_b1 + (j * bstride),
                                                        off));
                            }
                        }

                        if (!is_last) {
                            uint8_t* dstp = planes_raw + (d * 16U * 64U);
                            for (int pl = 0; pl < 16; ++pl) {
                                _mm512_storeu_si512(dstp + (pl * 64), p[pl].v);
                            }
                        } else {
                            bs::transpose_16x16(p);
                            bs::extract_transposed_512(p, out_tmp);
                            auto* o =
                                ob + (m_t.order[(td * tdm) + d] * n_out) + t0;
                            std::copy_n(out_tmp, cnt, o);
                        }
                    }
                }
            }
        }
    }
#endif // __AVX512F__

    void compute_scratch_layout() {
        if (m_t.ndm == 0 || m_t.active.empty()) {
            return;
        }
        const auto tdm = static_cast<SizeType>(m_t.tdm);
        m_use_bitslice =
            can_use_cpu_bitslice(m_plan.get_nbits(), m_t.active.size());
#if defined(__AVX512F__)
        if (m_use_bitslice) {
            const SizeType nbits = m_plan.get_nbits();
            const SizeType wbits =
                static_cast<SizeType>(kTimeTile + m_t.spread);
            const SizeType wbytes = ((wbits + 7U) >> 3U) + kBsGuardBytes;
            m_wstride             = (((wbytes + 63U) / 64U) | 1U) * 64U;
            const SizeType win_bytes =
                static_cast<SizeType>(kBsChanGroup) * nbits * m_wstride;
            const SizeType part_bytes = tdm * 16U * sizeof(bs::Vec512);
            const SizeType tmp_bytes =
                nbits == 2 ? align64((((wbits * 2U) + 7U) >> 3U) +
                                     (2U * kBsGuardBytes))
                           : SizeType{0};
            m_off_win       = 0;
            m_off_part      = align64(m_off_win + win_bytes);
            m_off_acc       = align64(m_off_part + part_bytes);
            m_thread_stride = align64(m_off_acc + tmp_bytes);
            m_scratch_total =
                static_cast<SizeType>(m_nthreads) * m_thread_stride;
            return;
        }
#endif
        ddmt_cpu::dispatch_nbits(m_plan.get_nbits(), [&]<unsigned NBITS>() {
            using W           = Win<NBITS>;
            using P           = DirectPart<NBITS>;
            using A           = Acc<NBITS>;
            constexpr bool kU = NBITS <= 8;
            const bool need_acc =
                kU && (m_t.active.size() >
                       static_cast<SizeType>(kU16FlushChans<NBITS>));
            constexpr SizeType kLine = 64 / sizeof(W);
            const auto wlen =
                static_cast<SizeType>(kTimeTile + m_t.spread + kPad);
            m_wstride = (((wlen + kLine - 1) / kLine) | 1) * kLine;
            const SizeType win_bytes  = kChanGroup<W> * m_wstride * sizeof(W);
            const SizeType part_bytes = ((tdm * kTimeTile) + kPad) * sizeof(P);
            const SizeType acc_bytes =
                need_acc ? (tdm * kTimeTile * sizeof(A)) : 0;
            m_off_win       = 0;
            m_off_part      = align64(m_off_win + win_bytes);
            m_off_acc       = align64(m_off_part + part_bytes);
            m_thread_stride = align64(m_off_acc + acc_bytes);
            m_scratch_total =
                static_cast<SizeType>(m_nthreads) * m_thread_stride;
        });
    }

    const plans::DDMTPlan& m_plan;
    const Tiling& m_t;
    int m_nthreads;
    SizeType m_nbeams;
    bool m_deferred{false};
    bool m_use_bitslice{false};
    std::vector<uint16_t> m_offs; // [tile slot][active]: delay - base
    SizeType m_wstride{0};
    SizeType m_off_win{0};
    SizeType m_off_part{0};
    SizeType m_off_acc{0};
    SizeType m_thread_stride{0};
    SizeType m_scratch_total{0};
    std::vector<uint8_t> m_scratch;

public:
    [[nodiscard]] SizeType memory_bytes() const noexcept {
        if (m_deferred) {
            return (m_t.ndm * m_t.active.size() * sizeof(uint16_t)) +
                   m_scratch_total;
        }
        return (m_offs.capacity() * sizeof(uint16_t)) + m_scratch.capacity();
    }
    [[nodiscard]] std::string selected_path() const { return "direct"; }
};

} // namespace

std::unique_ptr<detail::DDMTEngine>
detail::make_ddmt_cpu(const plans::DDMTPlan& plan,
                      const detail::DDMTEngineConfig& cfg) {
    if (!cfg.defer_allocation && cfg.max_memory_bytes > 0) {
        auto probe             = cfg;
        probe.defer_allocation = true;
        static_cast<void>(ddmt_cpu::CpuEngine<DirectAlgo>(plan, probe));
    }
    return std::make_unique<ddmt_cpu::CpuEngine<DirectAlgo>>(plan, cfg);
}

} // namespace dmt::algorithms
