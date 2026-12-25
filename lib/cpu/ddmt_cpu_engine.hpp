#pragma once

/**
 * @file ddmt_cpu_engine.hpp
 * @brief Shared parts of the DDMT and SDMT CPU engines: input staging, the
 * DM-tile layout, and the streaming engine (history, entry points) around an
 * algorithm's dedisperse().
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <omp.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/ddmt_history.hpp"
#include "dmt/engines.hpp"
#include "dmt/planned_vector.hpp"
#include "dmt/time_major_transpose.hpp"

#include "ddmt_cpu_kernels.hpp"

namespace dmt::algorithms::ddmt_cpu {

// Matches the GPU engine's default; see DDMT::set_gulp_size().
inline constexpr SizeType kDefaultGulpSamples = 65536;
// Largest DM tile (trials sharing one set of staged windows).
inline constexpr int kMaxTileDM = 256;
// Byte-family inputs accumulate in uint16_t partial sums (<=4-bit sums
// groups of <=16 uint8_t channels in 8-bit SIMD lanes before widening into
// uint16_t) and flush to int32_t before they could overflow: after at most
// this many channels.
template <unsigned NBITS>
inline constexpr int kU16FlushChans =
    NBITS <= 8
        ? static_cast<int>(65535U / ((1U << (NBITS <= 8 ? NBITS : 1U)) - 1U))
        : 0;

using bit_pack_utils::is_packed_width;
using bit_pack_utils::row_bytes_for;

template <typename F> void dispatch_nbits(SizeType nbits, F&& f) {
    bit_pack_utils::dispatch_nbits(nbits, std::forward<F>(f), "DDMT");
}

constexpr SizeType align64(SizeType n) noexcept {
    return (n + 63U) & ~SizeType{63};
}

template <unsigned NBITS>
using Acc = std::conditional_t<NBITS == 32, float, int32_t>;
/// Staged window lane type: <=4-bit unpack directly to uint8 (64-wide AVX-512
/// / 32-wide AVX2 / 16-wide NEON), 8-bit to uint16 (DDMT's direct path keeps
/// uint8), 16-bit to uint32, 32-bit float.
template <unsigned NBITS>
using Win = std::conditional_t<
    NBITS == 32,
    float,
    std::conditional_t<NBITS == 16,
                       uint32_t,
                       std::conditional_t<NBITS == 8, uint16_t, uint8_t>>>;

/// Partial-accumulator lane type for CPU DDMT and SDMT: uint16_t for <=8-bit,
/// else Win<NBITS>.
template <unsigned NBITS>
using Part = std::conditional_t<NBITS <= 8, uint16_t, Win<NBITS>>;

/**
 * @brief Two-segment view of a beam-major input (see the GPU engine's
 * DDMTSegments): stream sample g of row r is A[r][g] for g < a_len and
 * B[r][g - a_len] otherwise.
 */
struct Segments {
    const uint8_t* a{nullptr};
    SizeType a_row_bytes{0};
    SizeType a_len{0};
    const uint8_t* b{nullptr};
    SizeType b_row_bytes{0};
    SizeType total{0};
};

/// Unpacks samples [first, first + count) of a packed row into @p out.
template <unsigned NBITS, typename T>
void unpack_range(const uint8_t* row, SizeType first, SizeType count, T* out) {
    if constexpr (NBITS == 32) {
        std::memcpy(out, reinterpret_cast<const float*>(row) + first,
                    count * sizeof(float));
    } else if constexpr (NBITS >= 8) {
        bit_pack_utils::unpack_row<NBITS>(row + (first * (NBITS / 8)), count,
                                          out);
    } else {
        constexpr SizeType kPer = 8 / NBITS;
        SizeType i              = 0;
        for (; i < count && (first + i) % kPer != 0; ++i) {
            out[i] = static_cast<T>(
                bit_pack_utils::read_packed_sample<NBITS>(row, first + i));
        }
        if (i < count) {
            if constexpr (std::is_same_v<T, uint8_t>) {
                const auto* bytes = row + ((first + i) / kPer);
                const auto nfull  = (count - i) / kPer;
                bit_pack_utils::detail::unpack_bytes_u8<NBITS>(bytes, nfull,
                                                               out + i);
                for (SizeType s = i + (nfull * kPer); s < count; ++s) {
                    out[s] = static_cast<T>(
                        bit_pack_utils::read_packed_sample<NBITS>(row,
                                                                  first + s));
                }
            } else {
                static_assert(!std::is_same_v<T, uint16_t>,
                              "sub-byte staging uses uint8_t");
                bit_pack_utils::unpack_row<NBITS>(row + ((first + i) / kPer),
                                                  count - i, out + i);
            }
        }
    }
}

/// Writes stream samples [g0, g0 + len) of row @p r into @p out (zeros
/// past the end of the stream).
template <unsigned NBITS, typename T>
void stage_window(
    const Segments& seg, SizeType r, SizeType g0, SizeType len, T* out) {
    const auto end = g0 + len;
    auto g         = g0;
    if (g < seg.a_len) {
        const auto n = std::min(end, seg.a_len) - g;
        unpack_range<NBITS>(seg.a + (r * seg.a_row_bytes), g, n, out);
        g += n;
    }
    if (g < end && g < seg.total) {
        const auto n = std::min(end, seg.total) - g;
        unpack_range<NBITS>(seg.b + (r * seg.b_row_bytes), g - seg.a_len, n,
                            out + (g - g0));
        g += n;
    }
    if (g < end) {
        std::fill(out + (g - g0), out + len, T{0});
    }
}

/// Updates a single linear history buffer in-place so each row retains the
/// last `new_len = min(a_len + n_new, max_delay)` samples of `[hist, b]`,
/// zero-padding any unused tail bits/bytes up to `hist_row_bytes`.
template <unsigned NBITS>
void update_history_inplace(uint8_t* hist,
                            SizeType hist_row_bytes,
                            SizeType a_len,
                            const uint8_t* b,
                            SizeType b_row_bytes,
                            SizeType n_new,
                            SizeType nrows,
                            SizeType max_delay,
                            int nthreads) {
    const SizeType total   = a_len + n_new;
    const SizeType new_len = std::min(total, max_delay);
    if (new_len == 0 || nrows == 0) {
        return;
    }
    const SizeType start = total - new_len;
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (SizeType r = 0; r < nrows; ++r) {
        uint8_t* drow       = hist + (r * hist_row_bytes);
        const uint8_t* brow = b + (r * b_row_bytes);
        if (start >= a_len) {
            const SizeType b_from = start - a_len;
            if constexpr (NBITS == 32) {
                std::memcpy(drow, brow + (b_from * sizeof(float)),
                            new_len * sizeof(float));
            } else {
                bit_pack_utils::copy_packed_samples<NBITS>(brow, b_from, drow,
                                                           0, new_len);
            }
        } else {
            const SizeType keep = a_len - start;
            if (start > 0) {
                if constexpr (NBITS >= 8) {
                    constexpr SizeType kBytes = NBITS / 8;
                    std::memmove(drow, drow + (start * kBytes), keep * kBytes);
                } else {
                    constexpr SizeType kPer = 8 / NBITS;
                    if (start % kPer == 0) {
                        std::memmove(drow, drow + (start / kPer),
                                     (keep + kPer - 1) / kPer);
                    } else {
                        const SizeType byte_off = start / kPer;
                        const auto bit_shift =
                            static_cast<unsigned>((start % kPer) * NBITS);
                        const SizeType a_bytes    = (a_len + kPer - 1) / kPer;
                        const SizeType keep_bytes = (keep + kPer - 1) / kPer;
                        for (SizeType u = 0; u < keep_bytes; ++u) {
                            const uint32_t lo = drow[u + byte_off];
                            const uint32_t hi = (u + byte_off + 1 < a_bytes)
                                                    ? drow[u + byte_off + 1]
                                                    : 0U;
                            drow[u]           = static_cast<uint8_t>(
                                ((lo | (hi << 8U)) >> bit_shift) & 0xFFU);
                        }
                    }
                }
            }
            if (n_new > 0) {
                if constexpr (NBITS == 32) {
                    std::memcpy(drow + (keep * sizeof(float)), brow,
                                n_new * sizeof(float));
                } else {
                    bit_pack_utils::copy_packed_samples<NBITS>(brow, 0, drow,
                                                               keep, n_new);
                }
            }
        }
        // Zero-pad unused high bits in the final partial byte and any trailing
        // bytes so cold/partial save_history() snapshots stay deterministic.
        if constexpr (NBITS < 8) {
            constexpr SizeType kPer   = 8 / NBITS;
            const SizeType full_bytes = new_len / kPer;
            const SizeType rem        = new_len % kPer;
            if (rem != 0) {
                drow[full_bytes] &= static_cast<uint8_t>(
                    (1U << static_cast<unsigned>(rem * NBITS)) - 1U);
            }
            const SizeType used_bytes = full_bytes + (rem != 0 ? 1 : 0);
            if (used_bytes < hist_row_bytes) {
                std::memset(drow + used_bytes, 0, hist_row_bytes - used_bytes);
            }
        } else {
            const SizeType used_bytes = new_len * (NBITS / 8);
            if (used_bytes < hist_row_bytes) {
                std::memset(drow + used_bytes, 0, hist_row_bytes - used_bytes);
            }
        }
    }
}

/**
 * @brief DM-tile layout shared by the CPU engines.
 * @details
 * Trials are ordered by DM (tile slot i holds trial order[i]), so unsorted
 * grids still tile, and cut into tiles of the widest power of two (up to
 * kMaxTileDM) whose per-channel delay spread is at most one time tile. For
 * each tile and active channel, base is the smallest delay (the start of the
 * channel's staged window) and spreads the largest minus the smallest.
 */
struct Tiling {
    std::vector<int> active;     // unmasked channels, ascending
    std::vector<SizeType> order; // tile slot -> trial
    SizeType ndm{0};
    int tdm{1};               // DM trials per tile
    int spread{0};            // largest delay offset within a DM tile
    std::vector<int> base;    // [tile][active]
    std::vector<int> spreads; // [tile][active]
    planned::HostPlan deferred;

    [[nodiscard]] SizeType memory_bytes() const noexcept {
        return ((active.size() + deferred.size(base) + deferred.size(spreads)) *
                sizeof(int)) +
               (order.size() * sizeof(SizeType));
    }

    Tiling(const plans::DDMTPlan& plan,
           int time_tile,
           bool defer_tables = false) {
        deferred.defer(defer_tables);
        const auto& pc            = plan.get_container();
        ndm                       = pc.dm_arr.size();
        const SizeType nact_count = static_cast<SizeType>(std::ranges::count_if(
            pc.kill_mask, [](uint8_t v) { return v != 0; }));
        active.reserve(nact_count);
        for (SizeType c = 0; c < pc.nchans; ++c) {
            if (pc.kill_mask[c] != 0) {
                active.push_back(static_cast<int>(c));
            }
        }
        order.resize(ndm);
        for (SizeType i = 0; i < ndm; ++i) {
            order[i] = i;
        }
        std::ranges::stable_sort(order, [&](SizeType a, SizeType b) {
            return pc.dm_arr[a] < pc.dm_arr[b];
        });
        if (ndm == 0 || active.empty()) {
            return;
        }
        for (int t = kMaxTileDM; t >= 2; t /= 2) {
            if (static_cast<SizeType>(t) >= 2 * ndm) {
                continue;
            }
            const auto s = tile_spread(plan, t);
            if (std::cmp_less_equal(s, time_tile)) {
                tdm    = t;
                spread = static_cast<int>(s);
                break;
            }
        }
        const auto nact = active.size();
        const auto nt   = ntile();
        const auto td   = static_cast<SizeType>(tdm);
        deferred.assign(base, nt * nact, 0);
        deferred.assign(spreads, nt * nact, 0);
        if (defer_tables) {
            return;
        }
        std::vector<int32_t> ends(2 * nact);
        for (SizeType t = 0; t < nt; ++t) {
            const auto d_end       = std::min(td, ndm - (t * td));
            const SizeType pair[2] = {order[t * td],
                                      order[(t * td) + d_end - 1]};
            plan.fill_delays_indexed(pair, active, ends);
            for (SizeType k = 0; k < nact; ++k) {
                const int a             = ends[k];
                const int b             = ends[nact + k];
                const int mn            = std::min(a, b);
                const int mx            = std::max(a, b);
                base[(t * nact) + k]    = mn;
                spreads[(t * nact) + k] = mx - mn;
            }
        }
    }

    [[nodiscard]] SizeType ntile() const noexcept {
        const auto td = static_cast<SizeType>(tdm);
        return (ndm + td - 1) / td;
    }

    /// Largest delay offset inside DM tiles of @p t trials. Because `order` is
    /// sorted by DM and delay(dm, c) is monotone in DM for every channel, each
    /// tile's min and max lie at its endpoints.
    [[nodiscard]] SizeType tile_spread(const plans::DDMTPlan& plan,
                                       int t) const {
        const auto n    = static_cast<int>(ndm);
        const auto nact = active.size();
        std::vector<int32_t> ends(2 * nact);
        SizeType s = 0;
        for (int t0 = 0; t0 < n; t0 += t) {
            const int t1           = std::min(t0 + t, n);
            const SizeType pair[2] = {order[static_cast<SizeType>(t0)],
                                      order[static_cast<SizeType>(t1 - 1)]};
            plan.fill_delays_indexed(pair, active, ends);
            for (SizeType k = 0; k < nact; ++k) {
                const int diff = std::abs(ends[nact + k] - ends[k]);
                s              = std::max(s, static_cast<SizeType>(diff));
            }
        }
        return s;
    }
};

/// Per-thread scratch: staged windows (at offset 0), slots, partial sums and
/// accumulators, each block starting on a cache line. Offsets and strides in
/// bytes, wstride in window elements.
struct ScratchLayout {
    SizeType wstride{0};
    SizeType off_slots{0};
    SizeType off_part{0};
    SizeType off_acc{0};
    SizeType thread_stride{0};
    SizeType total{0};

    /// nwin windows and nslots slots of type W for time tiles of `time_tile`.
    template <unsigned NBITS, typename W>
    static ScratchLayout make(const Tiling& t,
                              int time_tile,
                              SizeType nwin,
                              SizeType nslots,
                              int nthreads) {
        const bool need_acc =
            NBITS <= 8 &&
            std::cmp_greater(t.active.size(), kU16FlushChans<NBITS>);
        const SizeType tile_elems =
            static_cast<SizeType>(t.tdm) * static_cast<SizeType>(time_tile);
        constexpr SizeType kLine = 64 / sizeof(W);
        const auto wlen = static_cast<SizeType>(time_tile + t.spread + kPad);
        ScratchLayout l;
        // Window rows an odd number of cache lines apart: input rows are often
        // a multiple of 4 KiB apart, and reading several in step would thrash
        // L1 sets.
        l.wstride   = (((wlen + kLine - 1) / kLine) | 1) * kLine;
        l.off_slots = align64(nwin * l.wstride * sizeof(W));
        l.off_part  = align64(l.off_slots + (nslots * l.wstride * sizeof(W)));
        l.off_acc =
            align64(l.off_part + ((tile_elems + kPad) * sizeof(Part<NBITS>)));
        l.thread_stride = align64(
            l.off_acc + (need_acc ? tile_elems * sizeof(Acc<NBITS>) : 0));
        l.total = static_cast<SizeType>(nthreads) * l.thread_stride;
        return l;
    }
};

/// Adds the uint16 partial sums into the int32 accumulators (rows @p stride
/// apart), zeroing the partials.
template <typename P, typename A>
inline void flush(P* part, A* acc, SizeType nd, int cnt, SizeType stride) {
    for (SizeType d = 0; d < nd; ++d) {
        P* __restrict__ p = part + (d * stride);
        A* __restrict__ a = acc + (d * stride);
#pragma omp simd
        for (int s = 0; s < cnt; ++s) {
            a[s] += static_cast<A>(p[s]);
            p[s] = 0;
        }
    }
}

/// Writes one DM tile's completed rows into @p ob (beam output buffer).
template <typename A, typename P>
inline void store_rows(A* ob,
                       const SizeType* order,
                       SizeType nd,
                       SizeType n_out,
                       SizeType t0,
                       int cnt,
                       SizeType time_tile,
                       bool need_acc,
                       const A* acc,
                       const P* part) noexcept {
    for (SizeType d = 0; d < nd; ++d) {
        auto* o = ob + (order[d] * n_out) + t0;
        if (need_acc) {
            std::copy_n(acc + (d * time_tile), cnt, o);
        } else {
            const P* p = part + (d * time_tile);
            for (int s = 0; s < cnt; ++s) {
                o[s] = static_cast<A>(p[s]);
            }
        }
    }
}

/// Runs work units [0, nb * per_beam) inside an active OpenMP parallel region:
/// full thread-rounds of whole beams statically, then leftover beams
/// dynamically per unit.
template <class Fn>
inline void for_each_unit(SizeType nb,
                          SizeType per_beam,
                          int nthreads,
                          const Fn& run_unit) {
    const SizeType nunits = nb * per_beam;
    const SizeType nc =
        nthreads > 1 ? nb - (nb % static_cast<SizeType>(nthreads)) : 0;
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

/**
 * @brief Streaming CPU engine around an algorithm.
 * @details
 * Holds the stream history and implements every entry point; each call
 * dedisperses the retained history followed by the new samples through
 * `Algo::dedisperse<NBITS>(Segments, n_out, out, nbeams_run)`. `Algo` provides
 * `kName`, `kTimeTile` and a constructor from (plan, tiling, nthreads,
 * defer_allocation).
 */
template <class Algo>
class CpuEngine final : public algorithms::detail::DDMTEngine {
public:
    CpuEngine(const plans::DDMTPlan& plan,
              const algorithms::detail::DDMTEngineConfig& cfg)
        : m_plan(plan),
          m_nthreads(std::max(1, cfg.exec.nthreads)),
          m_nbeams(cfg.nbeams),
          m_max_memory_bytes(cfg.max_memory_bytes),
          m_tiling(plan,
                   Algo::kTimeTile,
                   cfg.defer_allocation && Algo::kDeferTiling),
          m_algo(plan, m_tiling, m_nthreads, cfg.defer_allocation) {
        m_deferred.defer(cfg.defer_allocation);
        const auto& pc = m_plan.get_container();
        m_ndm          = pc.dm_arr.size();
        m_max_delay    = m_plan.get_max_delay();
        m_hist_row_bytes =
            algorithms::detail::ddmt_history_row_bytes(m_max_delay, pc.nbits);
        m_hist_hash = algorithms::detail::ddmt_history_hash(m_plan, m_nbeams);
        const SizeType hist_bytes = m_nbeams * pc.nchans * m_hist_row_bytes;
        const SizeType plan_bytes =
            m_tiling.memory_bytes() + m_algo.memory_bytes();
        const SizeType required = plan_bytes + hist_bytes;
        if (m_max_memory_bytes > 0 && required > m_max_memory_bytes) {
            throw MemoryBudgetError(
                fmt::format(
                    "{} (cpu): requires {:.2f} MiB (plan {:.2f} MiB + "
                    "history {:.2f} MiB), exceeding max_memory_bytes "
                    "({:.2f} MiB)",
                    Algo::kName, static_cast<double>(required) / 1048576.0,
                    static_cast<double>(plan_bytes) / 1048576.0,
                    static_cast<double>(hist_bytes) / 1048576.0,
                    static_cast<double>(m_max_memory_bytes) / 1048576.0),
                required, m_max_memory_bytes);
        }
        m_deferred.assign(m_hist, m_nbeams * pc.nchans * m_hist_row_bytes, 0);
    }

    // Per-thread scratch windows are counted in `plan`; only the time-major
    // transpose copy is per-call temporary, so held memory is call-independent.
    [[nodiscard]] DDMTMemoryUsage memory_usage() const noexcept override {
        return {.plan    = m_tiling.memory_bytes() + m_algo.memory_bytes(),
                .history = m_deferred.size(m_hist),
                .staging = 0,
                .pinned  = 0};
    }
    [[nodiscard]] DDMTMemoryEstimate estimate(SizeType /*nsamps*/) override {
        return {.usage = memory_usage()};
    }
    [[nodiscard]] std::string selected_path() const override {
        return std::string(m_algo.selected_path());
    }

    // Number of output samples execute() will produce for a block of
    // `input_nsamps` new samples, given the currently retained history
    // (see reset_history()'s doc comment for the streaming model).
    [[nodiscard]] SizeType
    get_output_nsamps(SizeType input_nsamps) const noexcept override {
        const auto total = m_history_len + input_nsamps;
        return total > m_max_delay ? total - m_max_delay : 0;
    }

    void reset_history() noexcept override {
        m_history_len = 0;
        std::ranges::fill(m_hist, uint8_t{0});
    }

    void set_gulp_size(SizeType gulp_size) override {
        m_gulp = gulp_size == 0 ? kDefaultGulpSamples : gulp_size;
    }
    [[nodiscard]] SizeType get_gulp_size() const noexcept override {
        return m_gulp;
    }

    [[nodiscard]] SizeType history_state_size() const noexcept override {
        const auto rows = m_nbeams * m_plan.get_nchans();
        if (m_plan.get_nbits() == 32) {
            return algorithms::detail::kDDMTHistHeaderFloats +
                   (rows * m_max_delay);
        }
        return algorithms::detail::kDDMTHistHeaderBytes +
               (rows * m_hist_row_bytes);
    }

    template <typename T> void save_history_impl(std::span<T> out) const {
        constexpr SizeType kHdr =
            std::is_same_v<T, float> ? algorithms::detail::kDDMTHistHeaderFloats
                                     : algorithms::detail::kDDMTHistHeaderBytes;
        check_size(out.size(), history_state_size(), "save_history");
        algorithms::detail::write_ddmt_history_header(
            out.first(kHdr), m_hist_hash, m_history_len, m_hist_row_bytes);
        const SizeType payload = out.size() - kHdr;
        if (payload > 0) {
            std::memcpy(out.data() + kHdr, m_hist.data(), payload * sizeof(T));
        }
    }

    template <typename T> void load_history_impl(std::span<const T> in) {
        constexpr SizeType kHdr =
            std::is_same_v<T, float> ? algorithms::detail::kDDMTHistHeaderFloats
                                     : algorithms::detail::kDDMTHistHeaderBytes;
        check_size(in.size(), history_state_size(), "load_history");
        const SizeType loaded_len =
            algorithms::detail::check_ddmt_history_header(
                in.first(kHdr), m_hist_hash, m_max_delay, m_hist_row_bytes,
                Algo::kName);
        const SizeType payload = in.size() - kHdr;
        if (payload > 0) {
            std::memcpy(m_hist.data(), in.data() + kHdr, payload * sizeof(T));
        }
        m_history_len = loaded_len;
    }

    void save_history(std::span<float> out) const override {
        check_float("save_history(float)");
        save_history_impl(out);
    }

    void save_history(std::span<uint8_t> out) const override {
        check_packed("save_history(uint8_t)");
        save_history_impl(out);
    }

    void load_history(std::span<const float> in) override {
        check_float("load_history(float)");
        load_history_impl(in);
    }

    void load_history(std::span<const uint8_t> in) override {
        check_packed("load_history(uint8_t)");
        load_history_impl(in);
    }

    void execute(std::span<const float> waterfall,
                 std::span<float> dmt) override {
        check_float("execute(float)");
        const auto rows = m_nbeams * m_plan.get_nchans();
        if (rows == 0 || waterfall.size() % rows != 0) {
            throw std::invalid_argument(
                fmt::format("{}: waterfall size {} is not a multiple of "
                            "nbeams * nchans = {}",
                            Algo::kName, waterfall.size(), rows));
        }
        const auto nsamps = waterfall.size() / rows;
        check_size(dmt.size(), out_size(nsamps), "execute (output)");
        core<32>(reinterpret_cast<const uint8_t*>(waterfall.data()),
                 nsamps * sizeof(float), nsamps, dmt.data());
    }

    void execute(std::span<const uint8_t> waterfall_packed,
                 SizeType nsamps,
                 std::span<int32_t> dmt) override {
        check_packed("execute(packed)");
        const auto nbits     = m_plan.get_nbits();
        const auto rows      = m_nbeams * m_plan.get_nchans();
        const auto row_bytes = bit_pack_utils::packed_row_bytes(nsamps, nbits);
        if (waterfall_packed.size() != rows * row_bytes) {
            throw std::invalid_argument(fmt::format(
                "{}: Packed input buffer size mismatch: expected {} "
                "bytes ({} beams x {} chans x {} bytes/row), got {}",
                Algo::kName, rows * row_bytes, m_nbeams, m_plan.get_nchans(),
                row_bytes, waterfall_packed.size()));
        }
        check_size(dmt.size(), out_size(nsamps), "execute (output)");
        dispatch_nbits(nbits, [&]<unsigned NBITS>() {
            if constexpr (NBITS != 32) {
                core<NBITS>(waterfall_packed.data(), row_bytes, nsamps,
                            dmt.data());
            }
        });
    }

    // Time-major input is transposed to channel-major packed rows, then
    // streamed exactly like execute(packed): it shares the stream history.
    void execute_time_major(std::span<const uint8_t> filterbank_packed,
                            SizeType nsamps,
                            std::span<int32_t> dmt) override {
        check_packed("execute_time_major");
        const auto nbits      = m_plan.get_nbits();
        const auto nchans     = m_plan.get_nchans();
        const auto samp_bytes = bit_pack_utils::packed_row_bytes(nchans, nbits);
        if (filterbank_packed.size() != m_nbeams * nsamps * samp_bytes) {
            throw std::invalid_argument(fmt::format(
                "{}: Time-major input buffer size mismatch: expected {}, "
                "got {}",
                Algo::kName, m_nbeams * nsamps * samp_bytes,
                filterbank_packed.size()));
        }
        check_size(dmt.size(), out_size(nsamps), "execute_time_major (output)");
        const auto row_bytes  = bit_pack_utils::packed_row_bytes(nsamps, nbits);
        const auto beam_bytes = nchans * row_bytes;
        const auto n_out      = get_output_nsamps(nsamps);
        const SizeType b_slab = std::min<SizeType>(
            m_nbeams,
            std::max<SizeType>(1, (SizeType{64} << 20U) /
                                      std::max<SizeType>(beam_bytes, 1)));
        std::vector<uint8_t> tm_scratch(b_slab * beam_bytes);
        const SizeType start_len = m_history_len;
        dispatch_nbits(nbits, [&]<unsigned NBITS>() {
            if constexpr (NBITS != 32) {
                for (SizeType b0 = 0; b0 < m_nbeams; b0 += b_slab) {
                    const SizeType nb = std::min(b_slab, m_nbeams - b0);
                    bit_pack_utils::transpose_time_major_packed<NBITS>(
                        filterbank_packed.data() + (b0 * nsamps * samp_bytes),
                        nb, nchans, nsamps, samp_bytes, tm_scratch.data(),
                        row_bytes, m_nthreads);
                    core_beams<NBITS>(b0, nb, tm_scratch.data(), row_bytes,
                                      nsamps, start_len,
                                      dmt.data() + (b0 * m_ndm * n_out));
                }
            }
        });
        if (nsamps > 0) {
            m_history_len = std::min(start_len + nsamps, m_max_delay);
        }
    }

    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        return m_plan.get_container().nchans * m_hist_row_bytes;
    }
    [[nodiscard]] algorithms::detail::BeamScalars
    default_beam_scalars() const noexcept override {
        return {};
    }
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override {
        return m_hist_hash;
    }
    void validate_beam_scalars(
        const algorithms::detail::BeamScalars& sc) const override {
        if (sc.words[0] > static_cast<uint64_t>(m_max_delay)) {
            throw std::invalid_argument(fmt::format(
                "{}::load_beam_state: invalid history length {} (max {})",
                Algo::kName, sc.words[0], m_max_delay));
        }
    }
    void import_beam_state(const void* src,
                           const algorithms::detail::BeamScalars& sc,
                           Stream /*s*/) override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            std::memcpy(m_hist.data(), src, bytes);
        }
        m_history_len = static_cast<SizeType>(sc.words[0]);
    }
    void export_beam_state(void* dst,
                           algorithms::detail::BeamScalars& sc,
                           Stream /*s*/) const override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            std::memcpy(dst, m_hist.data(), bytes);
        }
        sc          = {};
        sc.words[0] = static_cast<uint64_t>(m_history_len);
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return Backend::kCPU;
    }

private:
    const plans::DDMTPlan& m_plan; // owned by the DDMT facade
    int m_nthreads;
    SizeType m_nbeams;
    SizeType m_max_memory_bytes{kDDMTDefaultMaxMemory};
    SizeType m_max_delay{0};
    SizeType m_ndm{0};
    SizeType m_gulp{kDefaultGulpSamples};
    uint64_t m_hist_hash{0};
    Tiling m_tiling;
    Algo m_algo;

    // Retained history (m_history_len samples/row, row stride
    // m_hist_row_bytes; floats stored as bytes), updated in-place.
    std::vector<uint8_t> m_hist;
    // History sizes recorded, not allocated, in estimate-only engines.
    planned::HostPlan m_deferred;
    SizeType m_hist_row_bytes{0};
    SizeType m_history_len{0};

    [[nodiscard]] SizeType out_size(SizeType nsamps) const noexcept {
        return m_nbeams * m_ndm * get_output_nsamps(nsamps);
    }

    void check_float(std::string_view what) const {
        if (m_plan.get_nbits() != 32) {
            throw std::invalid_argument(fmt::format(
                "{}::{}: plan nbits={} != 32; use the packed-integer "
                "overload instead",
                Algo::kName, what, m_plan.get_nbits()));
        }
    }
    void check_packed(std::string_view what) const {
        if (!is_packed_width(m_plan.get_nbits())) {
            throw std::invalid_argument(fmt::format(
                "{}::{}: plan nbits={} is not a supported packed width "
                "(1,2,4,8,16); use the float overload for nbits==32",
                Algo::kName, what, m_plan.get_nbits()));
        }
    }
    static void
    check_size(SizeType got, SizeType expected, std::string_view what) {
        if (got != expected) {
            throw std::invalid_argument(
                fmt::format("{}: {} buffer size mismatch: expected {}, "
                            "got {}",
                            Algo::kName, what, expected, got));
        }
    }

    /**
     * @brief One streaming step: dedisperses the retained history followed
     * by @p n_new new samples (rows of @p new_row_bytes at @p data) into
     * @p out (nbeams, ndm, n_out), then retains the last max_delay samples.
     */
    template <unsigned NBITS>
    void core_beams(SizeType beam0,
                    SizeType nbeams_run,
                    const uint8_t* data,
                    SizeType new_row_bytes,
                    SizeType n_new,
                    SizeType cur_hist_len,
                    Acc<NBITS>* out) {
        const SizeType nchans = m_plan.get_nchans();
        const SizeType row0   = beam0 * nchans;
        const SizeType nrows  = nbeams_run * nchans;
        uint8_t* hist_ptr     = m_hist.data() + (row0 * m_hist_row_bytes);
        Segments seg;
        seg.a           = hist_ptr;
        seg.a_row_bytes = m_hist_row_bytes;
        seg.a_len       = cur_hist_len;
        seg.b           = data;
        seg.b_row_bytes = new_row_bytes;
        seg.total       = cur_hist_len + n_new;
        const auto n_out =
            seg.total > m_max_delay ? seg.total - m_max_delay : 0;
        if (n_out > 0 && m_ndm > 0) {
            m_algo.template dedisperse<NBITS>(seg, n_out, out, nbeams_run);
        }
        if (n_new == 0) {
            return;
        }
        update_history_inplace<NBITS>(hist_ptr, m_hist_row_bytes, cur_hist_len,
                                      data, new_row_bytes, n_new, nrows,
                                      m_max_delay, m_nthreads);
    }

    template <unsigned NBITS>
    void core(const uint8_t* data,
              SizeType new_row_bytes,
              SizeType n_new,
              Acc<NBITS>* out) {
        core_beams<NBITS>(0, m_nbeams, data, new_row_bytes, n_new,
                          m_history_len, out);
        if (n_new > 0) {
            m_history_len = std::min(m_history_len + n_new, m_max_delay);
        }
    }
};

} // namespace dmt::algorithms::ddmt_cpu
