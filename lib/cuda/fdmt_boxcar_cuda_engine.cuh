#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <thrust/device_vector.h>

#include "dmt/boxcar.hpp"
#include "dmt/boxcar_runs.hpp"
#include "dmt/device_macros.hpp"
#include "dmt/fdmt_variance.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"
#include "dmt/host_staging.cuh"
#include "dmt/kadane_cuda.cuh"
#include "dmt/kadane_monoid.hpp"
#include "dmt/kadane_plan.hpp"

namespace dmt::algorithms::detail::fdmt_boxcar_cuda {

inline constexpr int kItems = 4;
inline constexpr int kWarp =
    gpu_compat::kLogicalWarp; // a 64-lane wavefront holds two
// Width and threshold tables are staged in shared memory up to this count;
// longer tables are read through the cache.
inline constexpr SizeType kSharedFilters = 512;
// Widest boxcar of the fast path (prefix ring in shared memory); wider
// boxes take the device-memory ring (kGlobalRing), with no speed promise.
inline constexpr SizeType kFastMaxWidth = 4096;
inline constexpr int kGlobalBlock       = 256;

// Radix-select key length for OverflowPolicy::kKeepBrightest:
// 18 bytes (4B snr + 8B peak + 4B rank + 2B filter).
inline constexpr int kKeepKeyBytes = 18;

struct KeepSelect {
    uint64_t n        = 0; ///< entries in the stores
    uint64_t k        = 0; ///< still to select within the prefix
    uint32_t resolved = 0; ///< 0: active, 1: fixed by prefix, 2: emit none
    uint32_t depth    = 0;
    uint8_t prefix[kKeepKeyBytes]{};
};

/// One GPU block's contiguous row slice of a selection bucket (all planes when
/// max_candidates_per_plane == 0, else one plane).
struct KeepBlockTask {
    uint32_t bucket    = 0;
    uint32_t row_begin = 0;
    uint32_t row_count = 0;
    uint32_t sub_block = 0;
    uint32_t sub_grid  = 1;
};

// Fixed part of the block's shared memory. The dynamic part follows it:
// the prefix ring (a power of two of at least max_width + kBlockTile entries),
// then optionally the thresholds and widths of the row.
// Coalesced tile staging, warp-level run summaries, and warp-batched keep
// staging live in disjoint phases and share one aligned scratch buffer.
template <typename T, int kBlockThreads> struct BoxcarShared {
    static constexpr int kBlockWarps = kBlockThreads / kWarp;
    static constexpr int kBlockTile  = kBlockThreads * kItems;
    static constexpr int kPaddedTile = kBlockTile + (kBlockTile >> 5);
    static constexpr size_t kStageBytes =
        static_cast<size_t>(kPaddedTile) * sizeof(T);
    static constexpr size_t kWarpRunsBytes =
        static_cast<size_t>(kBlockWarps) * sizeof(BoxcarRunSummary);
    static constexpr size_t kKeepBytes =
        static_cast<size_t>(kWarp) * sizeof(BoxcarKeepEntry) + sizeof(uint32_t);
    static constexpr size_t kScratchBytes =
        (kStageBytes >= kWarpRunsBytes && kStageBytes >= kKeepBytes)
            ? kStageBytes
            : (kWarpRunsBytes >= kKeepBytes ? kWarpRunsBytes : kKeepBytes);

    alignas(16) uint8_t scratch[kScratchBytes];
    T warp_totals[kBlockWarps];

    DMT_D __forceinline__ T* stage_buf() noexcept {
        return reinterpret_cast<T*>(scratch);
    }
    DMT_D __forceinline__ BoxcarRunSummary* warp_runs() noexcept {
        return reinterpret_cast<BoxcarRunSummary*>(scratch);
    }
    DMT_D __forceinline__ BoxcarKeepEntry* keep_buf() noexcept {
        return reinterpret_cast<BoxcarKeepEntry*>(scratch);
    }
    DMT_D __forceinline__ uint32_t* keep_valid() noexcept {
        return reinterpret_cast<uint32_t*>(
            scratch + (static_cast<size_t>(kWarp) * sizeof(BoxcarKeepEntry)));
    }
};

template <typename T> DMT_D inline T shfl_up(T value, int delta) {
    return gpu_compat::shfl_up(value, static_cast<unsigned>(delta));
}

DMT_D inline uint64_t increment(uint64_t* count) {
    return atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ULL);
}

/// Where a row's candidates go (kDropNew): the call's slots, or with
/// BoxcarConfig::max_candidates_per_plane its plane's counter and share of
/// a staging buffer (compacted after the call).
struct PlaneShare {
    uint64_t* slots;
    SizeType capacity;
    SizeType base;
};
DMT_HD inline PlaneShare plane_share(uint64_t* slots,
                                     SizeType capacity,
                                     uint64_t* plane_slots,
                                     SizeType plane_cap,
                                     uint32_t plane) {
    if (plane_cap == 0) {
        return {slots, capacity, 0};
    }
    return {plane_slots + plane, plane_cap, plane * plane_cap};
}

struct CandidateWriter {
    RawCandidate* candidates;
    CandidateCounts* counts;
    uint64_t* slots;
    uint64_t* per_dm;
    const uint32_t* widths;
    RawCandidate prototype;
    SizeType capacity;
    SizeType dm_cap;
    SizeType base       = 0; ///< first slot (a plane's share), else 0
    const double* means = nullptr;
    const float* scales = nullptr;
    double unit         = 1;
    bool integer        = false;
    bool use_trapezoid  = false;
    uint64_t emit_from  = 0;

    DMT_D void operator()(const BoxcarPeak& peak) const {
        if (peak.peak < emit_from) {
            return;
        }
        increment(&counts->total_detected);
        // Every detection counts in its row (per-plane counts); dm_cap is
        // SIZE_MAX when max_cands_per_dm is 0.
        if (increment(per_dm) >= dm_cap) {
            increment(&counts->dropped_per_dm);
            return;
        }
        const uint64_t slot = increment(slots);
        if (slot >= capacity) {
            increment(&counts->dropped_global);
            return;
        }
        RawCandidate candidate = prototype;
        candidate.peak_sample  = peak.peak;
        candidate.begin_sample = peak.begin;
        candidate.end_sample   = peak.end;
        candidate.snr =
            integer ? static_cast<float>((static_cast<double>(peak.raw_sum) -
                                          means[peak.filter]) *
                                         (scales[peak.filter] * unit))
                    : peak.snr;
        candidate.filter_idx = peak.filter;
        candidate.width      = widths[peak.filter];
        if (peak.mask_transition) {
            candidate.flags |= kCandidateFlagMaskTransition;
        }
        if (use_trapezoid && trapezoid_edge_width(candidate.width) > 0) {
            candidate.flags |= kCandidateFlagTrapezoid;
        }
        candidates[base + slot] = candidate;
        increment(&counts->emitted_count);
    }
};

// OverflowPolicy::kKeepBrightest. Within one row: brighter() restricted to
// the fields that differ (S/N, peak sample, width).
DMT_D inline bool keep_brighter(const BoxcarKeepEntry& a,
                                const BoxcarKeepEntry& b) {
    if (a.snr != b.snr) {
        return a.snr > b.snr;
    }
    if (a.peak != b.peak) {
        return a.peak < b.peak;
    }
    return a.filter < b.filter;
}

// A row's store: a heap of at most q entries, dimmest at the top, with
// `*count` entries. One thread inserts at a time.
DMT_D inline void keep_insert(BoxcarKeepEntry* store,
                              uint64_t* count,
                              SizeType q,
                              const BoxcarKeepEntry& entry,
                              CandidateCounts* counts) {
    uint64_t n = *count;
    if (n < q) {
        uint64_t i = n;
        store[i]   = entry;
        while (i > 0) {
            const uint64_t p = (i - 1) / 2;
            if (!keep_brighter(store[p], store[i])) {
                break;
            }
            const BoxcarKeepEntry t = store[p];
            store[p]                = store[i];
            store[i]                = t;
            i                       = p;
        }
        *count = n + 1;
        return;
    }
    increment(&counts->dropped_per_dm);
    if (!keep_brighter(entry, store[0])) {
        return;
    }
    store[0]   = entry;
    uint64_t i = 0;
    for (;;) {
        const uint64_t l = (2 * i) + 1;
        if (l >= q) {
            break;
        }
        const uint64_t r = l + 1;
        const uint64_t c =
            (r < q && keep_brighter(store[l], store[r])) ? r : l; // dimmer
        if (!keep_brighter(store[i], store[c])) {
            break;
        }
        const BoxcarKeepEntry t = store[c];
        store[c]                = store[i];
        store[i]                = t;
        i                       = c;
    }
}

// Pop the dimmest entry (root) from a row's min-heap of size *n >= 1.
DMT_D inline void keep_pop_dimmest(BoxcarKeepEntry* store, uint64_t& n) {
    --n;
    if (n == 0) {
        return;
    }
    store[0]   = store[n];
    uint64_t i = 0;
    for (;;) {
        const uint64_t l = (2 * i) + 1;
        if (l >= n) {
            break;
        }
        const uint64_t r = l + 1;
        const uint64_t c = (r < n && keep_brighter(store[l], store[r])) ? r : l;
        if (!keep_brighter(store[i], store[c])) {
            break;
        }
        const BoxcarKeepEntry t = store[c];
        store[c]                = store[i];
        store[i]                = t;
        i                       = c;
    }
}

// Per-kernel parameters for kKeepBrightest / kKeepBrightestByWidth stores.
struct KeepStoreParams {
    BoxcarKeepEntry* entries = nullptr;
    uint64_t* per_dm_wide    = nullptr;
    uint64_t* detected       = nullptr;
    SizeType q               = 0;
    SizeType stride          = 0;
    uint32_t split_filter    = 0;
};

// A thread's single pending candidate since the last keep_drain(). Draining
// per sample item `j` avoids an addressable local array (which forces NVCC
// local-memory stack spills of ~136-256 B/thread).
struct KeepPending {
    BoxcarKeepEntry entry{};
    bool has = false;
};

// kKeepBrightest / kKeepBrightestByWidth emission in the scoring kernel: the
// S/N is final here; a candidate dimmer than its band's full store root is
// dropped at once, the rest wait in KeepPending for keep_drain().
struct KeepWriter {
    CandidateCounts* counts;
    BoxcarKeepEntry* store; // this row's narrow (and optional wide at +q) store
    uint64_t* count;        // entries in the narrow (or single) store
    uint64_t* count_wide;   // entries in the wide store (nullptr if unsplit)
    uint64_t* detected;     // the row's detections (per-plane counts)
    SizeType q;
    uint32_t split_filter; // 0: single band; >0: narrow iff filter < split
    KeepPending* pending;
    const double* means = nullptr;
    const float* scales = nullptr;
    double unit         = 1;
    bool integer        = false;
    uint64_t emit_from  = 0;

    DMT_D void operator()(const BoxcarPeak& peak) const {
        if (peak.peak < emit_from) {
            return;
        }
        increment(&counts->total_detected);
        increment(detected);
        const float snr =
            integer ? static_cast<float>((static_cast<double>(peak.raw_sum) -
                                          means[peak.filter]) *
                                         (scales[peak.filter] * unit))
                    : peak.snr;
        const bool wide = split_filter != 0 && peak.filter >= split_filter;
        const BoxcarKeepEntry* band_store = wide ? (store + q) : store;
        const uint64_t* band_count        = wide ? count_wide : count;
        if (*band_count >= q && snr < band_store[0].snr) {
            increment(&counts->dropped_per_dm);
            return;
        }
        pending->entry = {
            peak.peak,
            peak.begin,
            peak.end,
            snr,
            static_cast<uint16_t>(peak.filter),
            peak.mask_transition
                ? static_cast<uint16_t>(kCandidateFlagMaskTransition)
                : uint16_t{0}};
        pending->has = true;
    }
};

// Block-uniform: drain each thread's single pending candidate into the row's
// store in warp-sized batches using the aliased shared.keep_buf() scratch.
template <typename T, int kBlockThreads>
DMT_D inline void keep_drain(BoxcarShared<T, kBlockThreads>& shared,
                             KeepPending& pending,
                             const KeepWriter& writer) {
    if (__syncthreads_or(pending.has) == 0) {
        return;
    }
    constexpr int kBlockWarps = kBlockThreads / kWarp;
    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid / kWarp;
    const int lane            = tid % kWarp;
    BoxcarKeepEntry* buf      = shared.keep_buf();
    uint32_t* valid_flags     = shared.keep_valid();
    for (int w = 0; w < kBlockWarps; ++w) {
        if (tid == 0) {
            *valid_flags = 0U;
        }
        __syncthreads();
        if (warp == w && pending.has) {
            buf[lane] = pending.entry;
            atomicOr(valid_flags, 1U << static_cast<unsigned>(lane));
            pending.has = false;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t mask = *valid_flags;
            while (mask != 0U) {
                const int i = __ffs(static_cast<int>(mask)) - 1;
                mask &= mask - 1U;
                const BoxcarKeepEntry& e = buf[i];
                const bool wide =
                    writer.split_filter != 0 && e.filter >= writer.split_filter;
                keep_insert(wide ? (writer.store + writer.q) : writer.store,
                            wide ? writer.count_wide : writer.count, writer.q,
                            e, writer.counts);
            }
        }
        __syncthreads();
    }
}

// Ordered block prefix of each thread's four consecutive input samples,
// written to ring[position + 1 .. position + kBlockTile]: a warp shuffle scan
// and one scan of the warp totals. The ring is rebased after every tile, so
// float32 prefixes stay near the magnitude of one tile and the lookback.
template <typename T, int kBlockThreads>
DMT_D inline void prefix_tile(BoxcarShared<T, kBlockThreads>& shared,
                              T* ring,
                              uint32_t mask,
                              const T (&x)[kItems],
                              uint32_t position,
                              T base) {
    constexpr int kBlockWarps = kBlockThreads / kWarp;
    const int tid             = static_cast<int>(threadIdx.x);
    const int lane            = tid % kWarp;
    const int warp            = tid / kWarp;
    T total                   = 0;
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
        total += x[j];
    }
    T inclusive = total;
#pragma unroll
    for (int offset = 1; offset < kWarp; offset *= 2) {
        const T left = shfl_up(inclusive, offset);
        if (lane >= offset) {
            inclusive += left;
        }
    }
    if (lane == kWarp - 1) {
        shared.warp_totals[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
        T w = lane < kBlockWarps ? shared.warp_totals[lane] : T{0};
#pragma unroll
        for (int offset = 1; offset < kBlockWarps; offset *= 2) {
            const T left = shfl_up(w, offset);
            if (lane >= offset) {
                w += left;
            }
        }
        if (lane < kBlockWarps) {
            shared.warp_totals[lane] = w;
        }
    }
    __syncthreads();
    // Exclusive scan from the lane below: no later sample (nor the zeros
    // past a short tail) enters a prefix.
    T exclusive = shfl_up(inclusive, 1);
    if (lane == 0) {
        exclusive = T{0};
    }
    T running =
        base + exclusive + (warp > 0 ? shared.warp_totals[warp - 1] : T{0});
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
        running += x[j];
        ring[(position + tid * kItems + j + 1) & mask] = running;
    }
    __syncthreads();
}

DMT_D __forceinline__ BoxcarRunSummary shfl_up_summary(BoxcarRunSummary s,
                                                       int delta) {
    BoxcarRunSummary out{};
    out.trailing.begin           = shfl_up(s.trailing.begin, delta);
    out.trailing.end             = shfl_up(s.trailing.end, delta);
    out.trailing.peak            = shfl_up(s.trailing.peak, delta);
    out.trailing.snr             = shfl_up(s.trailing.snr, delta);
    out.trailing.filter          = shfl_up(s.trailing.filter, delta);
    out.trailing.raw_sum         = shfl_up(s.trailing.raw_sum, delta);
    const uint32_t flags         = (s.trailing.open ? 1U : 0U) |
                                   (s.trailing.mask_transition ? 2U : 0U) |
                                   (s.all ? 4U : 0U);
    const uint32_t out_flags     = shfl_up(flags, delta);
    out.trailing.open            = (out_flags & 1U) != 0U;
    out.trailing.mask_transition = (out_flags & 2U) != 0U;
    out.all                      = (out_flags & 4U) != 0U;
    return out;
}

// Scan trailing-run summaries to give each worker the state of every
// preceding sample (two-phase logical-warp shuffle scan + warp-summary prefix,
// HIP Wave64-safe via kLogicalWarp = 32). Each worker then emits only
// excursions ending within its own four samples.
template <typename T,
          int kBlockThreads,
          bool kKeep,
          typename Writer,
          typename Pending>
DMT_D inline void reduce_runs(BoxcarShared<T, kBlockThreads>& shared,
                              const bool (&above)[kItems],
                              const float (&snr)[kItems],
                              const uint32_t (&filters)[kItems],
                              const bool (&mask_tr)[kItems],
                              uint64_t start,
                              int n,
                              BoxcarPeak* persistent,
                              const Writer& writer,
                              Pending& pending,
                              const uint64_t (&raw_sum)[kItems],
                              int integer) {
    constexpr int kBlockWarps = kBlockThreads / kWarp;
    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid / kWarp;
    const int lane            = tid % kWarp;
    const int first           = tid * kItems;
    BoxcarRunSummary summary;
    for (int j = 0; j < kItems && first + j < n; ++j) {
        if (!above[j]) {
            summary.all           = false;
            summary.trailing.open = false;
        } else {
            const auto ignore = [] DMT_D(const BoxcarPeak&) {};
            if (integer == 2) {
                boxcar_integer_snr_peak_step(summary.trailing, true, snr[j],
                                             raw_sum[j], start + first + j,
                                             filters[j], ignore, mask_tr[j]);
            } else if (integer == 1) {
                boxcar_integer_peak_step(summary.trailing, true, raw_sum[j],
                                         start + first + j, filters[j], ignore,
                                         mask_tr[j]);
            } else {
                boxcar_peak_step(summary.trailing, true, snr[j],
                                 start + first + j, filters[j], ignore,
                                 mask_tr[j]);
            }
        }
    }
    // Phase 1: inclusive scan within each 32-lane logical warp.
    for (int delta = 1; delta < kWarp; delta <<= 1) {
        const auto left = shfl_up_summary(summary, delta);
        if (lane >= delta) {
            summary = boxcar_join(left, summary, integer);
        }
    }
    const auto prev_in_warp = shfl_up_summary(summary, 1);
    BoxcarRunSummary* wruns = shared.warp_runs();
    if (lane == kWarp - 1) {
        wruns[warp] = summary;
    }
    __syncthreads();
    // Phase 2: thread 0 computes exclusive warp prefixes (including `carried`)
    // and updates *persistent in a single sequential pass (<= 8 warps).
    if (tid == 0) {
        BoxcarRunSummary acc{*persistent, true};
        for (int w = 0; w < kBlockWarps; ++w) {
            const BoxcarRunSummary w_tot = wruns[w];
            wruns[w]                     = acc;
            acc                          = boxcar_join(acc, w_tot, integer);
        }
        *persistent = acc.trailing;
    }
    __syncthreads();
    const BoxcarRunSummary wp = wruns[warp];
    BoxcarPeak incoming = lane == 0
                              ? wp.trailing
                              : boxcar_join(wp, prev_in_warp, integer).trailing;
    for (int j = 0; j < kItems; ++j) {
        if (first + j < n) {
            if (integer == 2) {
                boxcar_integer_snr_peak_step(incoming, above[j], snr[j],
                                             raw_sum[j], start + first + j,
                                             filters[j], writer, mask_tr[j]);
            } else if (integer == 1) {
                boxcar_integer_peak_step(incoming, above[j], raw_sum[j],
                                         start + first + j, filters[j], writer,
                                         mask_tr[j]);
            } else {
                boxcar_peak_step(incoming, above[j], snr[j], start + first + j,
                                 filters[j], writer, mask_tr[j]);
            }
        }
        if constexpr (kKeep) {
            keep_drain(shared, pending, writer);
        }
    }
    __syncthreads();
}

// Per-call kill masks (float rows): the tables of the (at most two) ring
// entries a call's endpoints can reach, older first. Per entry: its first
// stream sample, steady [0] and transition [1] thresholds and inverse
// sigmas (rows x filters; null: the constructor tables) and whether it has
// a transition (its first support + W - 1 endpoints per row use [1]).
// count 0: the constructor tables only.
struct BlockTables {
    uint64_t first[2]{0, 0};
    const float* thr[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
    const float* inv[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
    /// Packed rows: the integer cutoffs (null: the constructor's).
    const uint64_t* ithr[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
    bool transition[2]{false, false};
    int count               = 0;
    const uint64_t* support = nullptr;
};

// Entry `e` (and table `k`) of a BlockTables kernel argument, chosen by
// selects: indexing a kernel parameter at run time makes the kernel copy it
// to local memory, read back on every sample of the bookkeeping.
template <typename P>
DMT_D __forceinline__ P block_pick(const P (&a)[2], int e) {
    return e != 0 ? a[1] : a[0];
}

template <typename P>
DMT_D __forceinline__ P block_pick(const P (&a)[2][2], int e, int k) {
    const P p0 = k != 0 ? a[0][1] : a[0][0];
    const P p1 = k != 0 ? a[1][1] : a[1][0];
    return e != 0 ? p1 : p0;
}

// The entry of stream sample `s` (the older one for samples before the
// newer's first).
DMT_D inline int block_entry(const BlockTables& bt, uint64_t s) {
    return bt.count == 2 && s >= bt.first[1] ? 1 : 0;
}

// Table (0 steady, 1 transition) of entry `e` for endpoint `s` and width w.
DMT_D inline int block_table(const BlockTables& bt,
                             int e,
                             uint64_t s,
                             uint32_t width,
                             uint64_t support) {
    return block_pick(bt.transition, e) &&
                   s < block_pick(bt.first, e) + support + width - 1
               ? 1
               : 0;
}

// Lagged row slice (skewed-window subband search) and drain() stop guard.
DMT_D __forceinline__ bool setup_row_input(FDMTSearchInput& input,
                                           const BoxcarRow* rows,
                                           SizeType row_base,
                                           SizeType ndm,
                                           SizeType task) {
    if (input.row_lag != nullptr) {
        FDMTSearchInput lagged;
        if (!lagged_row_input(input, rows[row_base + (task % ndm)].row,
                              lagged)) {
            return false;
        }
        input = lagged;
    }
    return stop_row_input(input);
}

struct NoKeep {};

template <typename T, bool kBlockNoise, bool kKeep, typename Pending>
DMT_D __forceinline__ std::conditional_t<kKeep, KeepWriter, CandidateWriter>
make_row_writer(const BoxcarRow& row,
                SizeType beam,
                SizeType row_index,
                SizeType index,
                SizeType nfilters,
                const uint32_t* widths,
                const float* inv_sigma,
                const double* means,
                double unit,
                PeakFindingMode mode,
                RawCandidate* candidates,
                CandidateCounts* counts,
                uint64_t* slots,
                uint64_t* per_dm_all,
                SizeType capacity,
                SizeType dm_cap,
                const KeepStoreParams& keep,
                uint64_t* plane_slots,
                SizeType plane_cap,
                bool use_trapezoid,
                uint64_t emit_from,
                Pending& pending) {
    const double* row_means =
        means != nullptr ? means + (row_index * nfilters) : nullptr;
    const float* row_scales = inv_sigma + (row_index * nfilters);
    // Packed rows under per-call masks carry their S/N in the peak.
    const bool integer = std::is_integral_v<T> && !kBlockNoise &&
                         mode != PeakFindingMode::kContiguousPeakAcrossWidths;
    if constexpr (kKeep) {
        (void)use_trapezoid;
        return KeepWriter{counts,
                          keep.entries + (index * keep.stride),
                          per_dm_all + index,
                          keep.per_dm_wide != nullptr ? keep.per_dm_wide + index
                                                      : nullptr,
                          keep.detected + index,
                          keep.q,
                          keep.split_filter,
                          &pending,
                          row_means,
                          row_scales,
                          unit,
                          integer,
                          emit_from};
    } else {
        (void)keep;
        (void)pending;
        RawCandidate prototype = row.candidate;
        prototype.beam_idx     = static_cast<uint32_t>(beam);
        const PlaneShare share =
            plane_share(slots, capacity, plane_slots, plane_cap, row.plane);
        CandidateWriter writer{candidates,         counts, share.slots,
                               per_dm_all + index, widths, prototype,
                               share.capacity,     dm_cap};
        writer.base          = share.base;
        writer.means         = row_means;
        writer.scales        = row_scales;
        writer.unit          = unit;
        writer.integer       = integer;
        writer.use_trapezoid = use_trapezoid;
        writer.emit_from     = emit_from;
        return writer;
    }
}

template <typename T> DMT_D __forceinline__ T clamp_int_thr(uint64_t v) {
    if constexpr (std::is_same_v<T, uint32_t>) {
        return v >= static_cast<uint64_t>(UINT32_MAX)
                   ? UINT32_MAX
                   : static_cast<uint32_t>(v);
    } else {
        return static_cast<T>(v);
    }
}

template <typename T> struct ThrView {
    const T* shared_ptr      = nullptr;
    const uint64_t* global_i = nullptr;
    const float* global_f    = nullptr;

    DMT_D __forceinline__ T operator[](SizeType f) const {
        if (shared_ptr != nullptr) {
            return shared_ptr[f];
        }
        if constexpr (std::is_integral_v<T>) {
            return clamp_int_thr<T>(global_i[f]);
        } else {
            return global_f[f];
        }
    }
};

template <typename T, bool kBlockNoise> struct RowNoise {
    const float* plane_thr     = nullptr;
    const float* plane_inv     = nullptr;
    const uint64_t* plane_ithr = nullptr;
    const float* inv_row       = nullptr;
    const float* thr_float     = nullptr;
    const uint64_t* thr_int    = nullptr;
    uint64_t row_support       = 0;
    uint8_t active_mask        = 0;
    bool mixed                 = false;
    bool custom                = false;
    bool has_transition        = false;

    DMT_D __forceinline__ bool is_mixed() const {
        if constexpr (kBlockNoise) {
            return mixed;
        } else {
            return false;
        }
    }

    DMT_D __forceinline__ uint64_t support() const {
        if constexpr (kBlockNoise) {
            return row_support;
        } else {
            return 0;
        }
    }

    DMT_D __forceinline__ const T* thr_row() const {
        if constexpr (std::is_integral_v<T>) {
            return thr_int;
        } else {
            return thr_float;
        }
    }

    DMT_D __forceinline__ ThrView<T> thr_view(const T* s_thr) const {
        return {s_thr, thr_int, thr_float};
    }

    DMT_D __forceinline__ uint64_t min_ithr_at(SizeType f,
                                               const BlockTables& bt,
                                               SizeType row_off) const {
        if constexpr (kBlockNoise) {
            if (mixed) {
                bool have       = false;
                uint64_t th     = 0;
                const auto fold = [&](int e, int k) {
                    if ((active_mask & (1U << ((e << 1) | k))) != 0U) {
                        const uint64_t* p = bt.ithr[e][k];
                        const uint64_t v =
                            (p != nullptr ? p + row_off : plane_ithr)[f];
                        th   = (!have || v < th) ? v : th;
                        have = true;
                    }
                };
                fold(0, 0);
                fold(0, 1);
                fold(1, 0);
                fold(1, 1);
                return th;
            }
        } else {
            (void)bt;
            (void)row_off;
        }
        return thr_int[f];
    }

    DMT_D __forceinline__ float
    min_fthr_at(SizeType f, const BlockTables& bt, SizeType row_off) const {
        if constexpr (kBlockNoise) {
            if (mixed) {
                bool have       = false;
                float th        = 0.0F;
                const auto fold = [&](int e, int k) {
                    if ((active_mask & (1U << ((e << 1) | k))) != 0U) {
                        const float* p = bt.thr[e][k];
                        const float v =
                            (p != nullptr ? p + row_off : plane_thr)[f];
                        th   = (!have || v < th) ? v : th;
                        have = true;
                    }
                };
                fold(0, 0);
                fold(0, 1);
                fold(1, 0);
                fold(1, 1);
                return th;
            }
        } else {
            (void)bt;
            (void)row_off;
        }
        return thr_float[f];
    }

    DMT_D __forceinline__ T min_thr_at(SizeType f,
                                       const BlockTables& bt,
                                       SizeType row_off) const {
        if constexpr (std::is_integral_v<T>) {
            return clamp_int_thr<T>(min_ithr_at(f, bt, row_off));
        } else {
            return min_fthr_at(f, bt, row_off);
        }
    }
};

// Resolve the per-call kill-mask tables active for this row's sample range.
// One table: the row reads it as the constructor's. Several ("mixed"): the
// screen takes their per-width minimum (a lower bound for every endpoint)
// and the bookkeeping picks the table per sample. Tracking active (e, k)
// slots in a 4-bit mask keeps the prologue entirely in registers (no local-
// memory array spill per thread).
template <typename T, bool kBlockNoise>
DMT_D __forceinline__ RowNoise<T, kBlockNoise>
resolve_row_noise(const FDMTSearchInput& input,
                  SizeType row_index,
                  SizeType nfilters,
                  SizeType max_width,
                  const uint32_t* widths,
                  const float* thresholds,
                  const float* inv_sigma,
                  const uint64_t* integer_thresholds,
                  const BlockTables& block_tables) {
    RowNoise<T, kBlockNoise> noise;
    const SizeType row_off = row_index * nfilters;
    noise.plane_thr        = thresholds + row_off;
    noise.plane_inv        = inv_sigma + row_off;
    noise.inv_row          = noise.plane_inv;
    noise.thr_float        = noise.plane_thr;
    if constexpr (std::is_integral_v<T>) {
        noise.plane_ithr = integer_thresholds + row_off;
    }
    noise.thr_int = noise.plane_ithr;
    if constexpr (kBlockNoise) {
        if (block_tables.count > 0) {
            noise.row_support        = block_tables.support[row_index];
            const uint64_t s0        = input.sample_begin;
            const uint64_t s1        = s0 + input.nsamps - 1;
            const int e0             = block_entry(block_tables, s0);
            const int e1             = block_entry(block_tables, s1);
            const float* first_t     = nullptr;
            const float* first_v     = nullptr;
            const uint64_t* first_it = nullptr;
            int n_distinct           = 0;
            const auto add           = [&](int e, int k) {
                const float* t     = block_pick(block_tables.thr, e, k);
                const float* v     = block_pick(block_tables.inv, e, k);
                const uint64_t* it = block_pick(block_tables.ithr, e, k);
                t  = t != nullptr ? t + row_off : noise.plane_thr;
                v  = v != nullptr ? v + row_off : noise.plane_inv;
                it = it != nullptr ? it + row_off : noise.plane_ithr;
                if (n_distinct == 0) {
                    first_t    = t;
                    first_v    = v;
                    first_it   = it;
                    n_distinct = 1;
                    noise.active_mask |=
                        static_cast<uint8_t>(1U << ((e << 1) | k));
                } else if (t != first_t) {
                    n_distinct = 2;
                    noise.active_mask |=
                        static_cast<uint8_t>(1U << ((e << 1) | k));
                }
            };
            for (int e = e0; e <= e1; ++e) {
                const uint64_t first = block_pick(block_tables.first, e);
                const uint64_t lo    = e == e0 ? s0 : first;
                const uint64_t hi =
                    e < e1 ? block_pick(block_tables.first, e + 1) - 1 : s1;
                if (!block_pick(block_tables.transition, e)) {
                    add(e, 0);
                    continue;
                }
                // Transition [1] before first + support + w - 1 (as high as
                // max_width - 1), steady [0] from widths[0] - 1 onward.
                if (lo < first + noise.row_support + max_width - 1) {
                    add(e, 1);
                    noise.has_transition = true;
                }
                if (hi + 1 >= first + noise.row_support + widths[0]) {
                    add(e, 0);
                }
            }
            if (n_distinct == 1) {
                noise.thr_float = first_t;
                noise.inv_row   = first_v;
                noise.thr_int   = first_it;
            } else {
                noise.mixed = true;
            }
        }
        noise.custom = noise.mixed || noise.thr_float != noise.plane_thr;
    }
    return noise;
}

template <typename T, int kBlockThreads, bool kBlockNoise>
DMT_D __forceinline__ void
stage_row_tables(T* s_thr,
                 uint32_t* s_widths,
                 const uint32_t* widths,
                 SizeType nfilters,
                 const RowNoise<T, kBlockNoise>& noise,
                 const BlockTables& block_tables,
                 SizeType row_off) {
    const int tid = static_cast<int>(threadIdx.x);
    for (SizeType f = tid; f < nfilters; f += kBlockThreads) {
        s_thr[f]    = noise.min_thr_at(f, block_tables, row_off);
        s_widths[f] = widths[f];
    }
}

template <int kBlockThreads>
DMT_D __forceinline__ bool any_open_peaks(const BoxcarPeak* peaks,
                                          SizeType peak_count,
                                          PeakFindingMode mode) {
    const int tid = static_cast<int>(threadIdx.x);
    bool open     = false;
    if (mode != PeakFindingMode::kAllAboveThreshold) {
        for (SizeType f = tid; f < peak_count; f += kBlockThreads) {
            open = open || peaks[f].open;
        }
    }
    return __syncthreads_or(open) != 0;
}

template <typename T, typename C, int kBlockThreads>
DMT_D __forceinline__ void
bootstrap_carry_ring(BoxcarShared<T, kBlockThreads>& shared,
                     T* ring,
                     uint32_t mask,
                     const C* carry,
                     SizeType max_width,
                     uint32_t lookback,
                     uint64_t sample_begin) {
    constexpr int kBlockTile = kBlockThreads * kItems;
    const int tid            = static_cast<int>(threadIdx.x);
    if (sample_begin == 0 || carry == nullptr) {
        for (uint32_t j = tid; j <= lookback; j += kBlockThreads) {
            ring[j & mask] = T{0};
        }
        __syncthreads();
        return;
    }
    if (tid == 0) {
        ring[0] = 0;
    }
    __syncthreads();
    // Bootstrap only the short raw carry, never an entire DM-time row.
    const auto carry0  = static_cast<uint32_t>(sample_begin % max_width);
    const auto width32 = static_cast<uint32_t>(max_width);
    for (uint32_t p = 0; p < lookback; p += kBlockTile) {
        const T base = ring[p & mask];
        T x[kItems];
        for (int j = 0; j < kItems; ++j) {
            const uint32_t t    = p + (tid * kItems) + j;
            const uint32_t back = t < lookback ? lookback - t : 0U;
            x[j] = t < lookback && sample_begin >= back
                       ? carry[carry0 >= back ? carry0 - back
                                              : carry0 + width32 - back]
                       : T{0};
        }
        prefix_tile<T, kBlockThreads>(shared, ring, mask, x, p, base);
    }
}

template <typename T, int kBlockThreads, bool kFull = false>
DMT_D __forceinline__ void
load_tile_samples(BoxcarShared<T, kBlockThreads>& shared,
                  const FDMTSearchInput& input,
                  const BoxcarRow& row,
                  SizeType beam,
                  SizeType t0,
                  int n,
                  bool root,
                  SizeType ring0,
                  T (&x)[kItems]) {
    const int tid = static_cast<int>(threadIdx.x);
    T* stage      = shared.stage_buf();
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int local = tid + (j * kBlockThreads);
        T v             = T{0};
        if (kFull || local < n) {
            if constexpr (std::is_same_v<T, uint32_t>) {
                v = static_cast<uint32_t>(boxcar_integer_sample_typed<uint32_t>(
                    input.integer32_state, input.integer32_prev_state,
                    input.integer32_history, input, row, beam,
                    t0 + static_cast<SizeType>(local), root, ring0));
            } else if constexpr (std::is_integral_v<T>) {
                v = boxcar_integer_sample(input, row, beam,
                                          t0 + static_cast<SizeType>(local),
                                          root, ring0);
            } else {
                v = boxcar_sample(input, row, beam,
                                  t0 + static_cast<SizeType>(local), root,
                                  ring0);
            }
        }
        stage[local + (local >> 5)] = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int local = (tid * kItems) + j;
        x[j]            = stage[local + (local >> 5)];
    }
}

// Exact per-width / across-width / all-above-threshold scoring and peak
// bookkeeping for one tile whose prefix sums already sit in `ring`.
// Outlined (__noinline__) so the rare hit path does not bloat register
// pressure or force local-memory spills in the hot tile loop.
template <typename T,
          int kBlockThreads,
          bool kBlockNoise,
          bool kKeep,
          typename ThrTable,
          typename Writer,
          typename Pending>
DMT_D __forceinline__ void
score_tile_bookkeeping(BoxcarShared<T, kBlockThreads>& shared,
                       const T* ring,
                       uint32_t mask,
                       uint32_t position,
                       int n,
                       uint64_t start,
                       const BoxcarRow& row,
                       SizeType row_index,
                       const uint32_t* wtab,
                       const ThrTable& ttab,
                       SizeType nfilters,
                       const RowNoise<T, kBlockNoise>& noise,
                       const BlockTables& block_tables,
                       const double* means,
                       double unit,
                       PeakFindingMode mode,
                       bool skip_cold,
                       bool use_trapezoid,
                       BoxcarPeak* peaks,
                       const Writer& out,
                       Pending& pending) {
    const int tid = static_cast<int>(threadIdx.x);
    float best[kItems];
    uint32_t best_filter[kItems];
    T current[kItems];
    uint64_t raw_sums[kItems]{};
    for (int j = 0; j < kItems; ++j) {
        current[j]     = ring[(position + (tid * kItems) + j + 1) & mask];
        best[j]        = -1.0F;
        best_filter[j] = 0;
    }
    constexpr uint32_t kAcrossTrBit = 1U << 31;
    for (SizeType f = 0; f < nfilters; ++f) {
        bool above[kItems];
        bool mask_tr[kItems];
        float snr[kItems];
        uint32_t filters[kItems];
        const uint32_t width = wtab[f];
        const uint32_t w_edge =
            use_trapezoid ? trapezoid_edge_width(width) : 0U;
        T threshold = ttab[f];
        float scale = noise.inv_row[f];
        bool f_hit  = false;
        for (int j = 0; j < kItems; ++j) {
            const uint32_t local  = (tid * kItems) + j;
            const uint64_t sample = start + local;
            bool is_tr            = false;
            if constexpr (kBlockNoise) {
                if (noise.is_mixed()) {
                    const int e    = block_entry(block_tables, sample);
                    const int k    = block_table(block_tables, e, sample, width,
                                                 noise.support());
                    is_tr          = (k == 1);
                    const float* v = block_pick(block_tables.inv, e, k);
                    if constexpr (std::is_integral_v<T>) {
                        const uint64_t* it =
                            block_pick(block_tables.ithr, e, k);
                        threshold = clamp_int_thr<T>(
                            it != nullptr ? it[(row_index * nfilters) + f]
                                          : noise.plane_ithr[f]);
                    } else {
                        const float* t = block_pick(block_tables.thr, e, k);
                        threshold = t != nullptr ? t[(row_index * nfilters) + f]
                                                 : noise.plane_thr[f];
                    }
                    scale = v != nullptr ? v[(row_index * nfilters) + f]
                                         : noise.plane_inv[f];
                }
            }
            const uint32_t idx = position + local + 1;
            T sum              = current[j] - ring[(idx - width) & mask];
            if (w_edge > 0) {
                sum += ring[(idx - w_edge) & mask] -
                       ring[(idx - width + w_edge) & mask];
            }
            above[j] = local < static_cast<uint32_t>(n) &&
                       (!skip_cold || sample >= row.warmup + width - 1) &&
                       sum >= threshold;
            if constexpr (kBlockNoise) {
                if (above[j] && !noise.is_mixed() && noise.has_transition) {
                    const int e = block_entry(block_tables, sample);
                    is_tr       = block_table(block_tables, e, sample, width,
                                              noise.support()) == 1;
                }
            }
            mask_tr[j] = above[j] && is_tr;
            f_hit      = f_hit || above[j];
            snr[j]     = 0;
            if constexpr (std::is_integral_v<T>) {
                // In per-width and all modes, integer threshold crossings stay
                // integer until a candidate is emitted. Across-width comparison
                // needs real S/N at each sample.
                raw_sums[j] = sum;
                if (above[j] &&
                    (kBlockNoise ||
                     mode == PeakFindingMode::kContiguousPeakAcrossWidths)) {
                    snr[j] =
                        static_cast<float>((static_cast<double>(sum) -
                                            means[(row_index * nfilters) + f]) *
                                           (scale * unit));
                }
            } else {
                snr[j] = above[j] ? sum * scale : 0.0F;
            }
            filters[j] = static_cast<uint32_t>(f);
            if (mode == PeakFindingMode::kContiguousPeakAcrossWidths) {
                if (above[j] && snr[j] > best[j]) {
                    best[j] = snr[j];
                    best_filter[j] =
                        filters[j] | (mask_tr[j] ? kAcrossTrBit : 0U);
                }
            } else if (mode == PeakFindingMode::kAllAboveThreshold) {
                if (above[j]) {
                    BoxcarPeak peak{sample,     sample, sample,    snr[j],
                                    filters[j], true,   mask_tr[j]};
                    if constexpr (std::is_integral_v<T>) {
                        peak.raw_sum = sum;
                    }
                    out(peak);
                }
                if constexpr (kKeep) {
                    keep_drain(shared, pending, out);
                }
            }
        }
        if (mode == PeakFindingMode::kContiguousPeakPerWidth &&
            __syncthreads_or(f_hit || peaks[f].open) != 0) {
            reduce_runs<T, kBlockThreads, kKeep>(
                shared, above, snr, filters, mask_tr, start, n, peaks + f, out,
                pending, raw_sums,
                std::is_integral_v<T> ? (kBlockNoise ? 2 : 1) : 0);
        }
    }
    if (mode == PeakFindingMode::kContiguousPeakAcrossWidths) {
        bool above[kItems];
        bool mask_tr[kItems];
        uint32_t clean_filter[kItems];
        for (int j = 0; j < kItems; ++j) {
            above[j]        = best[j] >= 0;
            mask_tr[j]      = (best_filter[j] & kAcrossTrBit) != 0U;
            clean_filter[j] = best_filter[j] & ~kAcrossTrBit;
        }
        reduce_runs<T, kBlockThreads, kKeep>(shared, above, best, clean_filter,
                                             mask_tr, start, n, peaks, out,
                                             pending, raw_sums, false);
    }
}

template <typename T, int kBlockThreads>
DMT_D __forceinline__ void
recenter_prefix_ring(T* ring, uint32_t mask, uint32_t end, uint32_t lookback) {
    const int tid  = static_cast<int>(threadIdx.x);
    const T origin = ring[(end - lookback) & mask];
    __syncthreads();
    for (uint32_t j = tid; j <= lookback; j += kBlockThreads) {
        ring[(end - lookback + j) & mask] -= origin;
    }
    __syncthreads();
}

template <typename T, typename C, int kBlockThreads>
DMT_D __forceinline__ void save_row_carry(const FDMTSearchInput& input,
                                          const BoxcarRow& row,
                                          SizeType beam,
                                          bool root,
                                          SizeType max_width,
                                          SizeType ring0,
                                          C* carry) {
    const SizeType lookback = max_width - 1;
    if (lookback == 0 || carry == nullptr) {
        return;
    }
    const int tid       = static_cast<int>(threadIdx.x);
    const SizeType keep = input.nsamps < lookback ? input.nsamps : lookback;
    // Carry slot of the first kept sample; the kept samples follow it.
    const auto keep0 = static_cast<uint32_t>(
        (input.sample_begin + input.nsamps - keep) % max_width);
    const auto width32 = static_cast<uint32_t>(max_width);
    for (SizeType t = tid; t < keep; t += kBlockThreads) {
        const SizeType sample = input.nsamps - keep + t;
        uint32_t slot         = keep0 + static_cast<uint32_t>(t);
        slot -= slot >= width32 ? width32 : 0U;
        if constexpr (std::is_integral_v<T>) {
            carry[slot] = static_cast<C>(
                boxcar_integer_sample(input, row, beam, sample, root, ring0));
        } else {
            carry[slot] = boxcar_sample(input, row, beam, sample, root, ring0);
        }
    }
}

// Exact integer carry save directly from the prefix ring already in SMEM:
// avoids re-reading state, prev_state, and history from global memory.
template <typename T, typename C, int kBlockThreads>
DMT_D __forceinline__ void save_row_carry_from_ring(const T* ring,
                                                    uint32_t mask,
                                                    uint64_t sample_begin,
                                                    SizeType nsamps,
                                                    SizeType max_width,
                                                    C* carry) {
    const SizeType lookback = max_width - 1;
    if (lookback == 0 || carry == nullptr) {
        return;
    }
    const int tid       = static_cast<int>(threadIdx.x);
    const SizeType keep = nsamps < lookback ? nsamps : lookback;
    const uint32_t end  = static_cast<uint32_t>(lookback + nsamps);
    const auto keep0 =
        static_cast<uint32_t>((sample_begin + nsamps - keep) % max_width);
    const auto width32 = static_cast<uint32_t>(max_width);
    for (SizeType t = tid; t < keep; t += kBlockThreads) {
        uint32_t slot = keep0 + static_cast<uint32_t>(t);
        slot -= slot >= width32 ? width32 : 0U;
        const uint32_t idx =
            end - static_cast<uint32_t>(keep) + static_cast<uint32_t>(t);
        carry[slot] =
            static_cast<C>(ring[(idx + 1U) & mask] - ring[idx & mask]);
    }
}

template <typename T> inline T* raw(thrust::device_vector<T>& v) {
    return thrust::raw_pointer_cast(v.data());
}

template <typename T> inline const T* raw(const thrust::device_vector<T>& v) {
    return thrust::raw_pointer_cast(v.data());
}

inline constexpr SizeType kResultBatchSlots = 16;

struct TrialBatchHeader {
    CandidateCounts counts[kResultBatchSlots];
    uint32_t offsets[kResultBatchSlots];
    uint32_t used;
    uint32_t overflow;
};

class FDMTBoxcarCudaEngine final : public FDMTBoxcarEngine {
public:
    FDMTBoxcarCudaEngine(const plans::FDMTPlan& plan,
                         const BoxcarConfig& config,
                         const std::vector<plans::BoxcarPlanePlan>& planes,
                         const FDMTEngineConfig& cfg,
                         std::unique_ptr<BoxcarDriver> driver,
                         std::vector<std::pair<SizeType, SizeType>> kill_runs);
    ~FDMTBoxcarCudaEngine() override;

    FDMTBoxcarCudaEngine(const FDMTBoxcarCudaEngine&)            = delete;
    FDMTBoxcarCudaEngine& operator=(const FDMTBoxcarCudaEngine&) = delete;
    FDMTBoxcarCudaEngine(FDMTBoxcarCudaEngine&&)                 = delete;
    FDMTBoxcarCudaEngine& operator=(FDMTBoxcarCudaEngine&&)      = delete;

    CandidateResultView execute(std::span<const float> waterfall) override;
    CandidateDeviceResultView execute(DeviceSpan<const float> waterfall,
                                      Stream queue) override;
    CandidateResultView execute(std::span<const uint8_t> waterfall) override;
    CandidateDeviceResultView execute(DeviceSpan<const uint8_t> waterfall,
                                      Stream queue) override;
    using FDMTBoxcarEngine::execute_driven;
    CandidateResultView execute_driven(uint64_t first_sample,
                                       SizeType n,
                                       bool flush_end,
                                       uint64_t emit_from) override;
    CandidateDeviceResultView execute_driven(uint64_t first_sample,
                                             SizeType n,
                                             bool flush_end,
                                             uint64_t emit_from,
                                             Stream queue) override;
    CandidateResultView flush() override;
    [[nodiscard]] bool zero_blocks() const noexcept override;
    CandidateResultView execute_zero() override;
    CandidateDeviceResultView flush_device(Stream queue) override;
    CandidateResultView copy_result(Stream queue) override;
    [[nodiscard]] SizeType result_batch_slots() const noexcept override;
    void begin_result_batch(SizeType nslots, Stream queue) override;
    void stash_result(SizeType slot, Stream queue) override;
    bool drain_result_batch(SizeType nslots,
                            Stream queue,
                            std::vector<CandidateCounts>& counts,
                            std::vector<uint32_t>& offsets,
                            std::vector<RawCandidate>& cands) override;

    void set_search_stop(uint64_t stop) noexcept override;
    void set_valid_nsamps(SizeType n_valid) noexcept override;
    [[nodiscard]] bool has_float_staging() const noexcept override;
    [[nodiscard]] float* float_staging() noexcept override;
    [[nodiscard]] uint64_t stream_position() const noexcept override;
    [[nodiscard]] uint64_t search_latency() const noexcept override;
    [[nodiscard]] uint64_t open_begin_min() const noexcept override;
    [[nodiscard]] SizeType block_noise_bytes() const noexcept override;
    [[nodiscard]] SizeType block_noise_host_bytes() const noexcept override;
    void enable_block_noise(
        std::shared_ptr<const std::vector<uint64_t>> support) override;
    void rescore_open_peaks(Stream queue) override;
    void push_block_noise(BlockNoise entry) override;
    void drop_block_noise() noexcept override;
    [[nodiscard]] uint64_t noise_catch_all_begin() const noexcept override;
    void reset_history(Stream queue) override;
    void consume(SizeType level, const FDMTSearchInput& input) override;
    using FDMTBoxcarEngine::allocate;
    void allocate(SizeType extra_budgeted) override;
    void allocate_host();
    [[nodiscard]] FDMTBoxcarMemoryUsage memory_usage() const noexcept override;
    [[nodiscard]] SizeType chunk_nsamps() const noexcept override;
    [[nodiscard]] FDMTPath path() const noexcept override;
    [[nodiscard]] std::string search_path() const override;
    [[nodiscard]] std::string selected_path() const override;
    [[nodiscard]] SizeType direct_levels() const noexcept override;
    [[nodiscard]] SizeType fuse_levels() const noexcept override;
    [[nodiscard]] SizeType beam_state_bytes() const noexcept override;
    [[nodiscard]] BeamScalars default_beam_scalars() const noexcept override;
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override;
    [[nodiscard]] Stream beam_host_stream() noexcept override { return {}; }
    void validate_beam_scalars(const BeamScalars& sc) const override;
    void import_beam_state(const void* src,
                           const BeamScalars& sc,
                           Stream s) override;
    void export_beam_state(void* dst, BeamScalars& sc, Stream s) const override;
    [[nodiscard]] const BlockNoiseRing* noise_ring() const noexcept override {
        return &m_noise_ring;
    }
    void
    restore_noise_ring(std::vector<BlockNoise> entries,
                       bool has_catch_all,
                       std::shared_ptr<const NoiseTables> catch_all) override {
        m_noise_ring.restore(std::move(entries), has_catch_all,
                             std::move(catch_all));
        m_block_tables      = {};
        m_prev_block_tables = {};
    }

private:
    struct LevelGroup {
        SizeType level;
        SizeType row_begin;
        SizeType row_count;
        bool ring_may_wrap = false;
    };

    struct TableSlot {
        thrust::device_vector<float> device; ///< thresholds, then inv sigma
        gpu_host::PinnedBuffer<float> host;
        uint64_t id          = 0; ///< NoiseTables::id held (0: none)
        cudaEvent_t copied   = nullptr;
        cudaEvent_t released = nullptr;
        bool copy_pending    = false;
        bool release_pending = false;
    };

    // Checks that `kernel` can take `smem` bytes of dynamic shared memory
    // (a read-only query) and queues its opt-in and carveout for
    // allocate(): estimates and deferred constructions set no attributes.
    template <typename Kernel>
    void configure_kernel(Kernel kernel, SizeType smem = 0) {
        const SizeType bytes = smem != 0 ? smem : m_smem;
        const auto limit     = gpu_utils::dynamic_smem_limit(
            kernel, m_device, "FDMTBoxcar: shared memory limit");
        if (bytes > limit) {
            throw std::invalid_argument(fmt::format(
                "FDMTBoxcar: the search kernel needs {} B of shared memory "
                "per block; the device allows {} B",
                bytes, limit));
        }
        m_kernel_setup.emplace_back([kernel, bytes] {
            gpu_utils::raise_dynamic_smem(kernel, bytes,
                                          "FDMTBoxcar: shared-memory opt-in");
#if !defined(DMT_ENABLE_HIP)
            // Several resident rows per SM need the shared-memory carveout.
            gpu_utils::check_gpu_call(
                cudaFuncSetAttribute(
                    kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared),
                "FDMTBoxcar: shared-memory carveout");
#endif
        });
        if (m_allocated) {
            run_kernel_setup();
        }
    }

    // The queued kernel attributes (allocate() and non-deferred
    // construction).
    void run_kernel_setup() {
        for (const auto& setup : m_kernel_setup) {
            setup();
        }
        m_kernel_setup.clear();
    }

    template <typename T, typename HeaderBytes>
    [[nodiscard]] SizeType block_shared_need(int threads,
                                             bool screen,
                                             HeaderBytes header_bytes) const {
        const auto need = [&]<int kBlockThreads>() {
            const SizeType ring =
                std::bit_ceil(m_width + SizeType{kBlockThreads * kItems});
            SizeType bytes =
                header_bytes(std::integral_constant<int, kBlockThreads>{}) +
                (ring * sizeof(T));
            if (screen) {
                // The width screen's range minimum (s_screen) holds floats
                // for every input type.
                bytes = ((bytes + 15) / 16 * 16) + (ring * sizeof(float));
            }
            return bytes;
        };
        return threads == 64    ? need.template operator()<64>()
               : threads == 128 ? need.template operator()<128>()
                                : need.template operator()<256>();
    }

    template <typename T>
    [[nodiscard]] SizeType shared_need(int threads, bool screen) const {
        return block_shared_need<T>(threads, screen,
                                    []<int K>(std::integral_constant<int, K>) {
                                        return sizeof(BoxcarShared<T, K>);
                                    });
    }

    // Shared block-size policy for prefix and float Kadane: float Kadane's
    // Stage 2 prefix sum is associated per block tile (threads * kItems), so
    // only the same block size as prefix gives bit-identical float S/N.
    template <typename T>
    [[nodiscard]] int select_prefix_block_threads(SizeType limit,
                                                  bool& shrunk) const {
        const SizeType eff_chunk =
            std::min(m_driver->chunk_nsamps(), m_plan.get_nsamps());
        int threads = eff_chunk <= 64 * kItems    ? 64
                      : eff_chunk <= 128 * kItems ? 128
                                                  : 256;
        while (threads > 64 && shared_need<T>(threads, false) > limit) {
            threads /= 2;
            shrunk = true;
        }
        return threads;
    }

    template <typename T, int kBlockThreads>
    void configure_shared_layout(SizeType header_bytes,
                                 SizeType limit,
                                 bool with_screen,
                                 const char* label) {
        constexpr SizeType kBlockTile = kBlockThreads * kItems;
        const SizeType ring           = std::bit_ceil(m_width + kBlockTile);
        const SizeType fixed          = header_bytes + (ring * sizeof(T));
        const SizeType tables = m_filters * (sizeof(T) + sizeof(uint32_t));
        const auto total_with = [&](SizeType extra) {
            SizeType bytes = fixed + extra;
            if (with_screen) {
                bytes = ((bytes + 15) / 16 * 16) + (ring * sizeof(float));
            }
            return bytes;
        };
        m_block_threads = kBlockThreads;
        m_mask          = static_cast<uint32_t>(ring - 1);
        m_shared_tables =
            m_filters <= kSharedFilters && total_with(tables) <= limit;
        m_smem          = fixed + (m_shared_tables ? tables : 0);
        m_screen_offset = 0;
        if (with_screen) {
            m_smem          = (m_smem + 15) / 16 * 16;
            m_screen_offset = m_smem;
            m_smem += ring * sizeof(float); // s_screen: floats for every T
        }
        m_group_offset = 0;
        m_smem_noise   = m_smem;
        if (with_screen &&
            m_smem + (m_screen_groups_d.size() * sizeof(float)) <= limit) {
            m_group_offset = m_smem;
            m_smem_noise = m_smem + (m_screen_groups_d.size() * sizeof(float));
            if constexpr (std::is_floating_point_v<T>) {
                m_smem = m_smem_noise;
            }
        }
        if (m_smem > limit) {
            throw std::invalid_argument(fmt::format(
                "{}: max_boxcar {} needs {} B of shared memory per block; "
                "the device allows {} B",
                label, m_width, m_smem, limit));
        }
    }

    // Prefix / kNone / wide-ring path (fdmt_boxcar_cuda_prefix.cu).
    void init_prefix_screen();
    void update_level_wrap_flags(bool use_box_smearing);
    template <typename T> void configure_shared();
    template <typename T, int kBlockThreads>
    void configure_shared_block(SizeType limit);
    template <typename T> void configure_global(SizeType limit);
    template <typename T,
              int kBlockThreads,
              bool kScreen,
              bool kBlockNoise,
              typename C,
              bool kGlobalRing = false>
    void configure_variants();
    template <typename T, typename C = T>
    void launch_score(const FDMTSearchInput& input,
                      const LevelGroup& g,
                      dim3 grid,
                      dim3 block,
                      C* carry);
    template <typename T, bool kBlockNoise, typename C>
    void launch_score_global(const FDMTSearchInput& input,
                             const LevelGroup& g,
                             dim3 grid,
                             dim3 block,
                             C* carry);
    template <typename T, int kBlockThreads, typename C>
    void launch_score_block(const FDMTSearchInput& input,
                            const LevelGroup& g,
                            dim3 grid,
                            dim3 block,
                            C* carry);
    template <typename T,
              int kBlockThreads,
              bool kScreen,
              bool kBlockNoise,
              typename C>
    void launch_score_kernel(const FDMTSearchInput& input,
                             const LevelGroup& g,
                             dim3 grid,
                             dim3 block,
                             C* carry);
    template <typename T,
              int kBlockThreads,
              bool kScreen,
              bool kBlockNoise,
              typename C,
              bool kKeep,
              bool kGlobalRing = false>
    void launch_score_args(const FDMTSearchInput& stopped,
                           const LevelGroup& g,
                           dim3 grid,
                           dim3 block,
                           C* carry,
                           cudaStream_t stream,
                           SizeType task_base = 0);

    // Kadane Design C gate path (fdmt_boxcar_cuda_kadane.cu).
    void populate_row_int_m1(std::span<const double> means);
    void init_kadane(bool use_box_smearing,
                     std::span<const double> means,
                     std::span<const uint64_t> cutoffs);
    void reset_kadane(cudaStream_t stream);
    template <typename T, typename SegT>
    [[nodiscard]] bool try_configure_shared_kadane();
    template <typename T, typename SegT, int kBlockThreads>
    void configure_shared_kadane_block(SizeType limit);
    template <typename T,
              typename SegT,
              int kBlockThreads,
              bool kUseIntGate,
              bool kBlockNoise,
              typename C>
    void configure_kadane_variants();
    [[nodiscard]] kadane::KadaneGateDeviceView make_kadane_view() noexcept;
    template <typename T, typename C = T>
    void launch_score_kadane(const FDMTSearchInput& input,
                             const LevelGroup& g,
                             dim3 grid,
                             dim3 block,
                             C* carry);

    // Common helpers (fdmt_boxcar_cuda.cu).
    /// One block's search (`search()` runs the driver) between the block
    /// noise commit and the result bookkeeping, on `queue`; the stream
    /// position then advances by `n`.
    template <typename Search>
    CandidateDeviceResultView run_search(Stream queue,
                                         SizeType n,
                                         const Search& search,
                                         bool flush_end     = false,
                                         uint64_t emit_from = 0);
    void launch_flush_open_peaks(cudaStream_t stream, uint64_t emit_from);
    /// Killed rows read as zero by the transform itself (FDMT drivers, or
    /// a zero block): flags set for this block, true. False: the driver
    /// reads a staging copy with the rows zeroed (masked()).
    bool keep_rows(Stream queue);
    template <typename T>
    DeviceSpan<const T> masked(DeviceSpan<const T> block,
                               thrust::device_vector<T>& buffer,
                               Stream queue);
    /// `call_fill`: packed input under per-call masks; rows the runs kill
    /// but the constructor keeps read input_mean (flag 2).
    void set_keep(const std::vector<std::pair<SizeType, SizeType>>& runs,
                  Stream queue,
                  bool call_fill = false);
    void finish_keep(cudaStream_t stream);
    void shift_candidate_times(cudaStream_t stream);
    void update_open_begin(cudaStream_t stream, bool skip_kernel = false);
    [[nodiscard]] SizeType ring_size() const noexcept;
    /// Entries the search latency needs: 1 + ceil(latency / nsamps); over
    /// ring_size() (2) the oldest kept entry takes the catch-all.
    [[nodiscard]] SizeType ring_needed() const noexcept;
    /// max_cands_per_dm for the writers: SIZE_MAX when 0 (no cap).
    [[nodiscard]] SizeType dm_cap() const noexcept {
        return m_config.max_cands_per_dm == 0 ? SIZE_MAX
                                              : m_config.max_cands_per_dm;
    }
    /// The call's counters per plane, from the rows' counters and the
    /// emitted candidates (after the call's candidates are final).
    void plane_counts(cudaStream_t stream);
    /// A table slot's device and pinned buffers and events.
    void allocate_slot(TableSlot& slot);
    [[nodiscard]] SizeType slot_count() const noexcept;
    [[nodiscard]] SizeType table_floats() const noexcept;
    /// Floats of one table set on the device: thresholds and inverse
    /// sigmas, plus the integer cutoffs (as pairs of floats) when packed.
    [[nodiscard]] SizeType slot_floats() const noexcept;
    /// Open packed per-width peaks take their S/N (the first per-call mask).
    void sync_peak_snr();
    void reset_block_noise();
    const float* slot_of(const NoiseTables* tables, cudaStream_t stream);
    void commit_block_noise(cudaStream_t stream);
    void undo_commit() noexcept;
    void release_slots(cudaStream_t stream);
    void validate_packed(SizeType size) const;
    void validate_input(SizeType size) const;
    void begin_result(SizeType samples, Stream queue);
    CandidateDeviceResultView device_view();

    const plans::FDMTPlan& m_plan;
    BoxcarConfig m_config;
    const std::vector<plans::BoxcarPlanePlan>& m_planes;
    SizeType m_beams;
    int m_device;
    std::vector<BoxcarRow> m_rows;
    SizeType m_width;
    SizeType m_filters;
    SizeType m_peak_count;
    bool m_carry32          = false;
    bool m_prefix32         = false;
    bool m_stateless_scorer = false;
    std::unique_ptr<BoxcarDriver> m_driver;
    /// Killed channel runs: read as zero by the transform (m_keep_d) or
    /// zeroed in m_input_d.
    std::vector<std::pair<SizeType, SizeType>> m_kill_runs;
    bool m_keep_in_transform = false;
    /// kKeepBrightest / kKeepBrightestByWidth: max_cands_per_dm entries per
    /// (beam, row) (2 * q when split by width), the rows' brighter() ranks,
    /// the selection state and histogram (0: kDropNew).
    SizeType m_bright_q            = 0;
    SizeType m_bright_stride       = 0;
    uint32_t m_bright_split_filter = 0;
    uint32_t m_bright_step2_split  = 0;
    SizeType m_bright_groups       = 0;
    bool m_bright_select           = false;
    gpu_utils::PlannedVector<BoxcarKeepEntry> m_bright_d;
    gpu_utils::PlannedVector<uint64_t> m_per_dm_wide_d;
    gpu_utils::PlannedVector<uint32_t> m_bright_rank_d;
    gpu_utils::PlannedVector<KeepSelect> m_bright_sel_d;
    gpu_utils::PlannedVector<uint64_t> m_bright_hist_d;
    gpu_utils::PlannedVector<KeepBlockTask> m_bright_tasks_d;
    [[nodiscard]] KeepStoreParams make_keep_params() {
        return {raw(m_bright_d),
                m_per_dm_wide_d.size() > 0 ? raw(m_per_dm_wide_d) : nullptr,
                raw(m_row_detected_d),
                m_bright_q,
                m_bright_stride,
                m_bright_split_filter};
    }
    /// One byte per input row (beam, channel), for m_keep_runs.
    gpu_utils::PlannedVector<uint8_t> m_keep_d;
    std::vector<uint8_t> m_keep_h;
    std::vector<std::pair<SizeType, SizeType>> m_keep_runs;
    bool m_keep_fill = false; ///< m_keep_d holds flag 2 (call_fill)
    /// execute_zero(): the block's input reads as zero (every row killed).
    bool m_zero_block = false;
    std::vector<LevelGroup> m_level_groups;
    gpu_utils::PlannedVector<BoxcarRow> m_rows_d;
    gpu_utils::PlannedVector<uint32_t> m_widths_d;
    gpu_utils::PlannedVector<float> m_thresholds_d, m_scales_d, m_carry_d,
        m_input_d;
    gpu_utils::PlannedVector<uint64_t> m_integer_carry, m_integer_thresholds;
    gpu_utils::PlannedVector<uint32_t> m_integer_carry32;
    gpu_utils::PlannedVector<double> m_integer_means;
    double m_integer_unit = 1;
    int m_block_threads   = 256;
    // Fallbacks taken to fit max_boxcar in shared memory (configure_shared).
    bool m_screen_dropped  = false;
    bool m_block_shrunk    = false;
    bool m_kadane_fallback = false;
    // kGlobalRing: rings of m_ring_batch blocks (uint64_t words, viewed as
    // T), reused by each batch of a launch.
    bool m_global_ring    = false;
    SizeType m_ring_batch = 0;
    gpu_utils::PlannedVector<uint64_t> m_ring_d;
    gpu_utils::PlannedVector<BoxcarScreenGroup> m_screen_groups_d;
    gpu_utils::PlannedVector<float> m_screen_thresholds_d;
    gpu_utils::PlannedVector<float> m_screen_m1_d; ///< packed: mean per sample
    SizeType m_screen_offset = 0;
    uint32_t m_mask          = 0;
    bool m_shared_tables     = false;
    SizeType m_smem          = 0;
    /// Shared bytes of the prefix kernel's per-call mask instances: m_smem
    /// plus the group bounds (float rows include them in m_smem as well).
    SizeType m_smem_noise = 0;
    gpu_utils::PlannedVector<BoxcarPeak> m_peaks_d;
    gpu_utils::PlannedVector<uint8_t> m_open_d; ///< any peak open, per task
    gpu_utils::PlannedVector<uint64_t> m_per_dm_d, m_slots_d;
    gpu_utils::PlannedVector<CandidateCounts> m_counts_d;
    gpu_utils::PlannedVector<RawCandidate> m_candidates_d;
    planned::PlannedHostVector<RawCandidate> m_candidates_h;
    CandidateCounts m_counts_h{};
    /// Per-plane counts: kKeepBrightest's detections per (beam, row), the
    /// first plane of each subband level (boxcar_level_offsets), and the
    /// call's counters per plane (device; host after copy_result()).
    gpu_utils::PlannedVector<uint64_t> m_row_detected_d;
    gpu_utils::PlannedVector<uint32_t> m_level_offset_d;
    gpu_utils::PlannedVector<CandidateCounts> m_plane_counts_d;
    std::vector<CandidateCounts> m_plane_counts_h;
    /// BoxcarConfig::max_candidates_per_plane (0: off): each plane's
    /// counter and, under kDropNew, the staging buffer of the shares.
    SizeType m_plane_cap = 0;
    gpu_utils::PlannedVector<uint64_t> m_plane_slots_d;
    gpu_utils::PlannedVector<RawCandidate> m_plane_scratch_d;
    /// Where the writers put candidates: the staging buffer of the planes'
    /// shares, or the call's candidates.
    [[nodiscard]] RawCandidate* candidate_out() {
        return m_plane_scratch_d.size() > 0 ? raw(m_plane_scratch_d)
                                            : raw(m_candidates_d);
    }
    cudaStream_t util_stream();

    mutable gpu_utils::DeviceWorkFence m_work;
    cudaStream_t m_util_stream = nullptr;
    uint64_t m_position        = 0;
    uint64_t m_search_stop     = UINT64_MAX; // drain(): end of stream
    uint64_t m_emit_from       = 0;          // lead-in emission filter
    uint64_t m_result_begin    = 0;
    SizeType m_result_samples  = 0;
    SizeType m_group_offset    = 0;
    gpu_utils::PlannedVector<TrialBatchHeader> m_batch_hdr_d;
    gpu_utils::PlannedVector<RawCandidate> m_batch_cands_d;
    gpu_host::PinnedBuffer<TrialBatchHeader> m_batch_hdr_h;
    gpu_utils::PlannedVector<uint64_t> m_oldest_d; ///< candidate frontier
    gpu_host::PinnedBuffer<uint64_t> m_oldest_h;
    // Per-call kill masks: off until the first one.
    BlockNoiseRing m_noise_ring;
    std::vector<std::unique_ptr<TableSlot>> m_slots;
    gpu_utils::PlannedVector<uint64_t> m_support_d;
    BlockTables m_block_tables{};
    BlockTables m_prev_block_tables{};

    // --- Kadane gate (`kKadane`) plan & device state ---
    kadane::KadaneGatePlan m_kadane_plan;
    bool m_kadane_int32 = false;
    bool m_any_edge_lag = false;
    gpu_utils::PlannedVector<float> m_kadane_bias_d;
    gpu_utils::PlannedVector<float> m_kadane_cut_d;
    gpu_utils::PlannedVector<int32_t> m_kadane_ibias_d;
    gpu_utils::PlannedVector<int32_t> m_kadane_icut_d;
    gpu_utils::PlannedVector<uint8_t> m_kadane_disabled_d;
    gpu_utils::PlannedVector<double> m_row_int_m1_d;
    gpu_utils::PlannedVector<float> m_kadane_fc_d;
    gpu_utils::PlannedVector<int32_t> m_kadane_ic_d;
    gpu_utils::PlannedVector<kadane::LagWindow<float>> m_lag_f32_d;
    gpu_utils::PlannedVector<kadane::LagWindow<int32_t>> m_lag_i32_d;
    /// Buffers a deferred construction left for allocate() (declared last:
    /// destroyed first, after nothing else refers to it).
    gpu_utils::PendingList m_deferred;
    bool m_allocated = false;
    /// Kernel attributes set by allocate() (configure_kernel()).
    std::vector<std::function<void()>> m_kernel_setup;
};

} // namespace dmt::algorithms::detail::fdmt_boxcar_cuda
