#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <thrust/device_vector.h>

#include "dmt/bit_pack_utils.hpp"
#include "dmt/boxcar.hpp"
#include "dmt/boxcar_runs.hpp"
#include "dmt/fdmt_int_tree.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_utils.cuh"
#include "dmt/host_staging.cuh"

#include "fdmt_boxcar_cuda_engine.cuh"

// GPU FDMTBoxcar engine: lifecycle, memory accounting, per-block noise ring,
// kKeepBrightest radix selection, streaming entrypoints, flush, candidate
// frontier, and consume() dispatch across BoxcarScreenMode.

namespace dmt::algorithms::detail::fdmt_boxcar_cuda {
namespace {

// Packed per-width peaks open when per-call masks start: their S/N from
// the constructor's tables (as CandidateWriter computes it at emission).
__global__ void kernel_sync_peak_snr(BoxcarPeak* peaks,
                                     SizeType count,
                                     SizeType peak_count,
                                     SizeType nrows,
                                     SizeType nfilters,
                                     const double* means,
                                     const float* scales,
                                     double unit) {
    const SizeType i = blockIdx.x * SizeType{blockDim.x} + threadIdx.x;
    if (i >= count || !peaks[i].open) {
        return;
    }
    BoxcarPeak& peak = peaks[i];
    const SizeType k = (((i / peak_count) % nrows) * nfilters) + peak.filter;
    peak.snr         = static_cast<float>(
        (static_cast<double>(peak.raw_sum) - means[k]) * (scales[k] * unit));
}

__global__ void kernel_flush_boxcar(const BoxcarRow* rows,
                                    SizeType nrows,
                                    SizeType peak_count,
                                    BoxcarPeak* peaks,
                                    uint8_t* open,
                                    const uint32_t* widths,
                                    RawCandidate* candidates,
                                    CandidateCounts* counts,
                                    uint64_t* slots,
                                    uint64_t* per_dm,
                                    SizeType capacity,
                                    SizeType dm_cap,
                                    SizeType tasks,
                                    const double* means,
                                    const float* scales,
                                    SizeType nfilters,
                                    double unit,
                                    bool integer,
                                    KeepStoreParams keep,
                                    uint64_t* plane_slots,
                                    SizeType plane_cap,
                                    bool use_trapezoid,
                                    uint64_t emit_from) {
    const SizeType index =
        static_cast<SizeType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= tasks) {
        return;
    }
    if (keep.q != 0) {
        // kKeepBrightest / kKeepBrightestByWidth: this thread owns the row's
        // store.
        const SizeType row_index   = index % nrows;
        BoxcarKeepEntry* row_store = keep.entries + (index * keep.stride);
        for (SizeType f = 0; f < peak_count; ++f) {
            auto& peak = peaks[index * peak_count + f];
            if (peak.open) {
                const BoxcarPeak saved = peak;
                peak.open              = false;
                if (saved.peak < emit_from) {
                    continue;
                }
                increment(&counts->total_detected);
                increment(keep.detected + index);
                const float snr =
                    integer ? static_cast<float>(
                                  (static_cast<double>(saved.raw_sum) -
                                   means[row_index * nfilters + saved.filter]) *
                                  (scales[row_index * nfilters + saved.filter] *
                                   unit))
                            : saved.snr;
                const bool wide =
                    keep.split_filter != 0 && saved.filter >= keep.split_filter;
                keep_insert(
                    wide ? (row_store + keep.q) : row_store,
                    wide ? (keep.per_dm_wide + index) : (per_dm + index),
                    keep.q,
                    {saved.peak, saved.begin, saved.end, snr,
                     static_cast<uint16_t>(saved.filter),
                     saved.mask_transition
                         ? static_cast<uint16_t>(kCandidateFlagMaskTransition)
                         : uint16_t{0}},
                    counts);
            }
        }
        open[index] = 0;
        return;
    }
    const SizeType row_index = index % nrows;
    auto prototype           = rows[row_index].candidate;
    prototype.beam_idx       = static_cast<uint32_t>(index / nrows);
    const PlaneShare share   = plane_share(slots, capacity, plane_slots,
                                           plane_cap, rows[row_index].plane);
    CandidateWriter writer{candidates,     counts, share.slots,
                           per_dm + index, widths, prototype,
                           share.capacity, dm_cap};
    writer.base          = share.base;
    writer.means         = means ? means + row_index * nfilters : nullptr;
    writer.scales        = scales + row_index * nfilters;
    writer.unit          = unit;
    writer.integer       = integer;
    writer.use_trapezoid = use_trapezoid;
    writer.emit_from     = emit_from;
    for (SizeType f = 0; f < peak_count; ++f) {
        auto& peak = peaks[index * peak_count + f];
        if (peak.open) {
            writer(peak);
            peak.open = false;
        }
    }
    open[index] = 0;
}

// kKeepBrightest, end of a call: the stores' entries become the call's
// candidates, or, when there are more than `capacity`, exactly the
// `capacity` brightest. Keys order the entries as brighter() does:
//   0..3  : S/N (descending)
//   4..11 : peak_sample (ascending)
//   12..15: row rank (beam and row in brighter() order)
//   16..17: filter_idx (ascending)
// 18 bytes uniquely identify every candidate of a call.
DMT_D inline uint8_t
keep_key_byte(const BoxcarKeepEntry& e, uint32_t rank, int d) {
    if (d < 4) {
        uint32_t u = std::bit_cast<uint32_t>(e.snr);
        u          = (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
        u          = ~u; // larger S/N first
        return static_cast<uint8_t>(u >> (8 * (3 - d)));
    }
    if (d < 12) {
        return static_cast<uint8_t>(e.peak >> (8 * (11 - d)));
    }
    if (d < 16) {
        return static_cast<uint8_t>(rank >> (8 * (15 - d)));
    }
    return static_cast<uint8_t>(e.filter >> (8 * (17 - d)));
}

// Whether an entry is selected: its key's first `depth` bytes are at most
// the prefix.
DMT_D inline bool
keep_selected(const BoxcarKeepEntry& e, uint32_t rank, const KeepSelect& sel) {
    for (uint32_t d = 0; d < sel.depth; ++d) {
        const uint8_t b = keep_key_byte(e, rank, static_cast<int>(d));
        if (b != sel.prefix[d]) {
            return b < sel.prefix[d];
        }
    }
    return true;
}

// After kernel_keep_init: count entries per selection group across each
// bucket's contiguous row range (O(tasks) total across all planes).
__global__ void kernel_keep_count(const BoxcarKeepEntry* keep_all,
                                  const uint64_t* per_dm,
                                  SizeType nrows,
                                  SizeType beams,
                                  SizeType stride,
                                  uint32_t step2_split,
                                  const KeepBlockTask* tasks,
                                  KeepSelect* sel) {
    const KeepBlockTask bt = tasks[blockIdx.x];
    const SizeType p_tasks = beams * bt.row_count;
    const SizeType first =
        (static_cast<SizeType>(bt.sub_block) * blockDim.x) + threadIdx.x;
    const SizeType step = static_cast<SizeType>(bt.sub_grid) * blockDim.x;
    if (step2_split == 0U) {
        uint64_t local = 0;
        for (SizeType u = first; u < p_tasks; u += step) {
            const SizeType index = ((u / bt.row_count) * nrows) + bt.row_begin +
                                   (u % bt.row_count);
            local += per_dm[index];
        }
        if (local != 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&sel[bt.bucket].n),
                      static_cast<unsigned long long>(local));
        }
        return;
    }
    uint64_t local_n = 0;
    uint64_t local_w = 0;
    for (SizeType u = first; u < p_tasks; u += step) {
        const SizeType index =
            ((u / bt.row_count) * nrows) + bt.row_begin + (u % bt.row_count);
        const uint64_t cnt               = per_dm[index];
        const BoxcarKeepEntry* row_store = keep_all + (index * stride);
        for (uint64_t r = 0; r < cnt; ++r) {
            if (row_store[r].filter < step2_split) {
                ++local_n;
            } else {
                ++local_w;
            }
        }
    }
    const SizeType g0 = SizeType{2} * bt.bucket;
    if (local_n != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&sel[g0].n),
                  static_cast<unsigned long long>(local_n));
    }
    if (local_w != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&sel[g0 + 1].n),
                  static_cast<unsigned long long>(local_w));
    }
}

// chan_dm plans: candidates report the bottom-edge arrival, the row's
// sample less the plan's level-0 causal delay (saturating at 0).
__global__ void kernel_shift_candidate_times(RawCandidate* candidates,
                                             const CandidateCounts* counts,
                                             SizeType capacity,
                                             uint64_t lag) {
    const auto n = static_cast<SizeType>(
        counts->emitted_count < capacity ? counts->emitted_count : capacity);
    for (SizeType i = (blockIdx.x * blockDim.x) + threadIdx.x; i < n;
         i += static_cast<SizeType>(gridDim.x) * blockDim.x) {
        auto& c        = candidates[i];
        c.peak_sample  = c.peak_sample > lag ? c.peak_sample - lag : 0;
        c.begin_sample = c.begin_sample > lag ? c.begin_sample - lag : 0;
        c.end_sample   = c.end_sample > lag ? c.end_sample - lag : 0;
    }
}

__global__ void kernel_keep_init(KeepSelect* sel, SizeType num_groups) {
    const SizeType g =
        (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (g < num_groups) {
        sel[g] = KeepSelect{};
    }
}

__global__ void kernel_keep_resolve_all(KeepSelect* sel,
                                        SizeType nbuckets,
                                        SizeType cap,
                                        uint32_t step2_split) {
    const SizeType b =
        (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (b >= nbuckets) {
        return;
    }
    if (step2_split == 0U) {
        sel[b].k = cap;
        if (cap == 0) {
            sel[b].resolved = 2;
        } else if (sel[b].n <= sel[b].k) {
            sel[b].resolved = 1; // depth 0: every entry
        }
        return;
    }
    const SizeType g0 = SizeType{2} * b;
    const auto sp     = soft_floor_split(sel[g0].n, sel[g0 + 1].n, cap);
    sel[g0].k         = sp.keep_narrow;
    sel[g0 + 1].k     = sp.keep_wide;
    if (sp.keep_narrow == 0) {
        sel[g0].resolved = 2;
    } else if (sel[g0].n <= sp.keep_narrow) {
        sel[g0].resolved = 1;
    }
    if (sp.keep_wide == 0) {
        sel[g0 + 1].resolved = 2;
    } else if (sel[g0 + 1].n <= sp.keep_wide) {
        sel[g0 + 1].resolved = 1;
    }
}

// Histogram of byte `d` of keys matching each group's prefix so far, batched
// across all planes (and narrow/wide bands) in one launch.
__global__ void kernel_keep_hist(const BoxcarKeepEntry* keep_all,
                                 const uint64_t* per_dm,
                                 const uint32_t* rank,
                                 SizeType nrows,
                                 SizeType beams,
                                 SizeType q,
                                 SizeType stride,
                                 uint32_t step2_split,
                                 const KeepBlockTask* tasks,
                                 const KeepSelect* sel,
                                 uint64_t* hist,
                                 int d) {
    __shared__ uint32_t local[2][256];
    const KeepBlockTask bt = tasks[blockIdx.x];
    const SizeType g0 =
        step2_split != 0U ? (SizeType{2} * bt.bucket) : SizeType{bt.bucket};
    const bool r0 = sel[g0].resolved != 0;
    const bool r1 = step2_split == 0U || sel[g0 + 1].resolved != 0;
    if (r0 && r1) {
        return;
    }
    for (int b = static_cast<int>(threadIdx.x); b < 256;
         b += static_cast<int>(blockDim.x)) {
        if (!r0) {
            local[0][b] = 0;
        }
        if (!r1) {
            local[1][b] = 0;
        }
    }
    __syncthreads();
    const SizeType total = beams * bt.row_count * q;
    const SizeType first =
        (static_cast<SizeType>(bt.sub_block) * blockDim.x) + threadIdx.x;
    const SizeType step = static_cast<SizeType>(bt.sub_grid) * blockDim.x;
    for (SizeType s = first; s < total; s += step) {
        const SizeType u     = s / q;
        const SizeType rem   = s % q;
        const SizeType beam  = u / bt.row_count;
        const SizeType row_i = bt.row_begin + (u % bt.row_count);
        const SizeType index = (beam * nrows) + row_i;
        if (rem >= per_dm[index]) {
            continue;
        }
        const BoxcarKeepEntry& e = keep_all[(index * stride) + rem];
        const int band = (step2_split != 0U && e.filter >= step2_split) ? 1 : 0;
        if ((band == 0 && r0) || (band == 1 && r1)) {
            continue;
        }
        const KeepSelect& sg = sel[g0 + band];
        const auto r = static_cast<uint32_t>((beam * nrows) + rank[row_i]);
        bool match   = true;
        for (int j = 0; j < d && match; ++j) {
            match = keep_key_byte(e, r, j) == sg.prefix[j];
        }
        if (match) {
            atomicAdd(&local[band][keep_key_byte(e, r, d)], 1U);
        }
    }
    __syncthreads();
    for (int b = static_cast<int>(threadIdx.x); b < 256;
         b += static_cast<int>(blockDim.x)) {
        if (!r0 && local[0][b] != 0) {
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&hist[(g0 * 256) + b]),
                static_cast<unsigned long long>(local[0][b]));
        }
        if (!r1 && local[1][b] != 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(
                          &hist[((g0 + 1) * 256) + b]),
                      static_cast<unsigned long long>(local[1][b]));
        }
    }
}

// Byte `d` of the k-th key for every selection group; clears histograms.
__global__ void
kernel_keep_pick(KeepSelect* sel, uint64_t* hist, SizeType num_groups, int d) {
    const SizeType g =
        (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (g >= num_groups) {
        return;
    }
    KeepSelect& s = sel[g];
    uint64_t* h   = hist + (g * 256);
    if (s.resolved == 0) {
        uint64_t below = 0;
        for (int b = 0; b < 256; ++b) {
            if (below + h[b] >= s.k) {
                s.prefix[d] = static_cast<uint8_t>(b);
                s.k -= below;
                s.depth = static_cast<uint32_t>(d) + 1;
                // The whole bin is selected: no later byte matters.
                if (h[b] == s.k || d + 1 == kKeepKeyBytes) {
                    s.resolved = 1;
                }
                break;
            }
            below += h[b];
        }
    }
    for (int b = 0; b < 256; ++b) {
        h[b] = 0;
    }
}

// The selected entries as candidates across all planes and bands; counts
// follow.
__global__ void kernel_keep_emit(const BoxcarKeepEntry* keep_all,
                                 const uint64_t* per_dm,
                                 const uint32_t* rank,
                                 const BoxcarRow* rows,
                                 const uint32_t* widths,
                                 SizeType nrows,
                                 SizeType beams,
                                 SizeType q,
                                 SizeType stride,
                                 uint32_t step2_split,
                                 bool use_trapezoid,
                                 const KeepBlockTask* tasks,
                                 const KeepSelect* sel,
                                 RawCandidate* candidates,
                                 CandidateCounts* counts,
                                 uint64_t* slots) {
    const KeepBlockTask bt = tasks[blockIdx.x];
    const SizeType g0 =
        step2_split != 0U ? (SizeType{2} * bt.bucket) : SizeType{bt.bucket};
    const bool e0 = sel[g0].n == 0 || sel[g0].resolved == 2;
    const bool e1 =
        step2_split == 0U || sel[g0 + 1].n == 0 || sel[g0 + 1].resolved == 2;
    if (e0 && e1) {
        return;
    }
    const SizeType total = beams * bt.row_count * q;
    const SizeType first =
        (static_cast<SizeType>(bt.sub_block) * blockDim.x) + threadIdx.x;
    const SizeType step = static_cast<SizeType>(bt.sub_grid) * blockDim.x;
    for (SizeType s = first; s < total; s += step) {
        const SizeType u     = s / q;
        const SizeType rem   = s % q;
        const SizeType beam  = u / bt.row_count;
        const SizeType row_i = bt.row_begin + (u % bt.row_count);
        const SizeType index = (beam * nrows) + row_i;
        if (rem >= per_dm[index]) {
            continue;
        }
        const BoxcarKeepEntry& e = keep_all[(index * stride) + rem];
        const SizeType g =
            g0 + ((step2_split != 0U && e.filter >= step2_split) ? 1 : 0);
        const KeepSelect& sg = sel[g];
        if (sg.resolved == 2) {
            continue;
        }
        const auto r = static_cast<uint32_t>((beam * nrows) + rank[row_i]);
        if (!keep_selected(e, r, sg)) {
            continue;
        }
        RawCandidate c = rows[row_i].candidate;
        c.beam_idx     = static_cast<uint32_t>(beam);
        c.peak_sample  = e.peak;
        c.begin_sample = e.begin;
        c.end_sample   = e.end;
        c.snr          = e.snr;
        c.filter_idx   = e.filter;
        c.width        = widths[e.filter];
        c.flags |= e.flags;
        if (use_trapezoid && trapezoid_edge_width(c.width) > 0) {
            c.flags |= kCandidateFlagTrapezoid;
        }
        candidates[increment(slots)] = c;
        increment(&counts->emitted_count);
    }
}

__global__ void kernel_keep_finish(const KeepSelect* sel,
                                   SizeType num_groups,
                                   CandidateCounts* counts) {
    uint64_t total = 0;
    for (SizeType g = 0; g < num_groups; ++g) {
        total += sel[g].n;
    }
    counts->dropped_global = total - counts->emitted_count;
}

// BoxcarConfig::max_candidates_per_plane, kDropNew: the planes' shares of
// the staging buffer, in plane order, to the front of the candidates.
__global__ void kernel_plane_compact(const RawCandidate* staged,
                                     const uint64_t* plane_slots,
                                     SizeType nplanes,
                                     SizeType cap,
                                     RawCandidate* candidates) {
    const SizeType total = nplanes * cap;
    for (SizeType s =
             static_cast<SizeType>(blockIdx.x) * blockDim.x + threadIdx.x;
         s < total; s += static_cast<SizeType>(gridDim.x) * blockDim.x) {
        const SizeType p = s / cap;
        const SizeType i = s % cap;
        const auto taken = [&](SizeType q) {
            return plane_slots[q] < cap ? plane_slots[q] : cap;
        };
        if (i >= taken(p)) {
            continue;
        }
        SizeType off = 0;
        for (SizeType q = 0; q < p; ++q) {
            off += taken(q);
        }
        candidates[off + i] = staged[s];
    }
}

DMT_D inline void add_count(uint64_t* to, uint64_t v) {
    if (v != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(to),
                  static_cast<unsigned long long>(v));
    }
}

// kKeepBrightestByWidth, end of a call: compact each row's narrow ([0, q))
// and wide ([q, 2q)) min-heaps into at most q entries at [0, keep_n + keep_w),
// enforcing the soft-floor budget and crediting discarded entries to
// dropped_per_dm.
__global__ void kernel_keep_compact_bands(BoxcarKeepEntry* keep_all,
                                          uint64_t* per_dm,
                                          const uint64_t* per_dm_wide,
                                          SizeType tasks,
                                          SizeType q,
                                          SizeType stride,
                                          CandidateCounts* counts) {
    const SizeType first =
        (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const SizeType step = static_cast<SizeType>(gridDim.x) * blockDim.x;
    for (SizeType index = first; index < tasks; index += step) {
        uint64_t n_narrow = per_dm[index];
        uint64_t n_wide   = per_dm_wide[index];
        if (n_narrow == 0 && n_wide == 0) {
            continue;
        }
        const auto sp            = soft_floor_split(n_narrow, n_wide, q);
        const uint64_t keep_n    = sp.keep_narrow;
        const uint64_t keep_w    = sp.keep_wide;
        const uint64_t discarded = (n_narrow - keep_n) + (n_wide - keep_w);
        BoxcarKeepEntry* narrow  = keep_all + (index * stride);
        BoxcarKeepEntry* wide    = narrow + q;
        while (n_narrow > keep_n) {
            keep_pop_dimmest(narrow, n_narrow);
        }
        while (n_wide > keep_w) {
            keep_pop_dimmest(wide, n_wide);
        }
        for (uint64_t j = 0; j < keep_w; ++j) {
            narrow[keep_n + j] = wide[j];
        }
        per_dm[index] = keep_n + keep_w;
        if (discarded != 0) {
            add_count(&counts->dropped_per_dm, discarded);
        }
    }
}

// Per-plane counters of a call (zeroed before): detections and per-row
// drops from the rows' counters (kDropNew: per_dm counts every detection,
// drops past dm_cap; kKeepBrightest: detected per row, per_dm the kept
// ones), emitted from the call's candidates.
__global__ void kernel_plane_counts(const BoxcarRow* rows,
                                    SizeType nrows,
                                    SizeType tasks,
                                    const uint64_t* per_dm,
                                    const uint64_t* detected,
                                    SizeType dm_cap,
                                    const RawCandidate* candidates,
                                    const CandidateCounts* counts,
                                    SizeType capacity,
                                    const uint32_t* level_offset,
                                    CandidateCounts* plane) {
    const SizeType stride = static_cast<SizeType>(gridDim.x) * blockDim.x;
    const SizeType first =
        (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
    for (SizeType i = first; i < tasks; i += stride) {
        const RawCandidate& c = rows[i % nrows].candidate;
        CandidateCounts& out =
            plane[level_offset[c.subband_level] + c.subband_idx];
        const uint64_t n = per_dm[i];
        if (detected != nullptr) {
            add_count(&out.total_detected, detected[i]);
            add_count(&out.dropped_per_dm, detected[i] - n);
        } else {
            add_count(&out.total_detected, n);
            add_count(&out.dropped_per_dm, n > dm_cap ? n - dm_cap : 0);
        }
    }
    const SizeType emitted =
        counts->emitted_count < capacity ? counts->emitted_count : capacity;
    for (SizeType j = first; j < emitted; j += stride) {
        const RawCandidate& c = candidates[j];
        add_count(
            &plane[level_offset[c.subband_level] + c.subband_idx].emitted_count,
            1);
    }
}

__global__ void kernel_plane_counts_finish(CandidateCounts* plane,
                                           SizeType nplanes) {
    for (SizeType p = threadIdx.x; p < nplanes; p += blockDim.x) {
        plane[p].dropped_global = plane[p].total_detected -
                                  plane[p].dropped_per_dm -
                                  plane[p].emitted_count;
    }
}

__global__ void
kernel_stash_trial_result(const CandidateCounts* __restrict__ counts,
                          const RawCandidate* __restrict__ cands,
                          TrialBatchHeader* __restrict__ hdr,
                          RawCandidate* __restrict__ batch_cands,
                          uint32_t batch_cap,
                          uint32_t slot) {
    const uint32_t n    = static_cast<uint32_t>(counts->emitted_count);
    const uint32_t used = hdr->used;
    const bool fits =
        (hdr->overflow == 0U) && (n <= batch_cap) && (used <= batch_cap - n);
    if (fits && n > 0U) {
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            batch_cands[used + i] = cands[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        hdr->counts[slot]  = *counts;
        hdr->offsets[slot] = used;
        if (fits) {
            hdr->used = used + n;
        } else {
            hdr->overflow = 1U;
        }
    }
}

// Candidate frontier: the smallest begin sample of the open excursions,
// min-reduced into *oldest (preset to UINT64_MAX). Only rows flagged open
// are read.
__global__ void kernel_open_begin(const BoxcarPeak* peaks,
                                  const uint8_t* open,
                                  SizeType tasks,
                                  SizeType peak_count,
                                  uint64_t* oldest) {
    uint64_t local = UINT64_MAX;
    for (SizeType i =
             static_cast<SizeType>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < tasks; i += static_cast<SizeType>(gridDim.x) * blockDim.x) {
        if (open[i] == 0) {
            continue;
        }
        for (SizeType f = 0; f < peak_count; ++f) {
            const BoxcarPeak& p = peaks[i * peak_count + f];
            if (p.open && p.begin < local) {
                local = p.begin;
            }
        }
    }
    if (local != UINT64_MAX) {
        atomicMin(reinterpret_cast<unsigned long long*>(oldest),
                  static_cast<unsigned long long>(local));
    }
}

} // namespace

FDMTBoxcarCudaEngine::FDMTBoxcarCudaEngine(
    const plans::FDMTPlan& plan,
    const BoxcarConfig& config,
    const std::vector<plans::BoxcarPlanePlan>& planes,
    const FDMTEngineConfig& cfg,
    std::unique_ptr<BoxcarDriver> driver,
    std::vector<std::pair<SizeType, SizeType>> kill_runs)
    : m_plan(plan),
      m_config(config),
      m_planes(planes),
      m_beams(cfg.nbeams),
      m_device(cfg.exec.device),
      m_rows(make_boxcar_rows(plan, planes)),
      m_width(planes.front().widths.back()),
      m_filters(planes.front().widths.size()),
      m_peak_count(config.peak_mode == PeakFindingMode::kContiguousPeakPerWidth
                       ? m_filters
                       : SizeType{1}),
      m_carry32(
          config.input_nbits != 32 &&
          int_search_fits_u32(plan, cfg.use_box_smearing, config.input_nbits)),
      m_stateless_scorer(cfg.stateless_scorer) {
    const gpu_utils::ScopedDevice dev(m_device);
    // Deferred: the device buffers below are sized, not allocated, until
    // allocate().
    const gpu_utils::DeferScope defer(cfg.defer_allocation ? &m_deferred
                                                           : nullptr);
    if (m_rows.size() > SIZE_MAX / m_beams / m_width ||
        m_rows.size() > SIZE_MAX / m_beams / m_peak_count ||
        m_rows.size() * m_beams > static_cast<SizeType>(INT32_MAX)) {
        throw std::invalid_argument(
            "FDMTBoxcar: GPU search extent exceeds limits");
    }
    m_driver    = std::move(driver);
    m_kill_runs = std::move(kill_runs);
    // FDMT reads killed rows as zero itself (one byte per row); other
    // drivers read a staging copy with the rows zeroed.
    m_keep_in_transform = m_driver->set_search_keep(nullptr, 0.0F);
    // A subband search or chan_dm plan may pad the stream on drain(): its
    // zero blocks are read as killed rows (execute_zero()).
    if ((!m_kill_runs.empty() || plan.get_subband_depth() > 0 ||
         plan.get_level0_causal_delay() > 0) &&
        m_keep_in_transform) {
        // The transform's row flags (one byte per beam and channel), filled
        // by the first call that needs them.
        m_keep_d.resize(m_beams * plan.get_nchans());
    }
    if (!m_keep_in_transform && config.input_nbits == 32 &&
        !m_driver->stages_host_input()) {
        // The float block the driver reads (FDMT-FFT segments): host input is
        // copied here and killed rows are zeroed here, inside the budget.
        m_input_d.resize(m_beams * plan.get_nchans() * plan.get_nsamps());
    }
    std::vector<float> thresholds;
    std::vector<float> scales;
    SizeType row_offset = 0;
    for (const auto& p : planes) {
        thresholds.insert(thresholds.end(), p.raw_thresh_lut.begin(),
                          p.raw_thresh_lut.end());
        scales.insert(scales.end(), p.inv_sigma_lut.begin(),
                      p.inv_sigma_lut.end());
        const SizeType count = p.dm_grid.size();
        if (count > 0) {
            if (m_level_groups.empty() ||
                m_level_groups.back().level != p.level) {
                m_level_groups.push_back({.level     = p.level,
                                          .row_begin = row_offset,
                                          .row_count = count});
            } else {
                m_level_groups.back().row_count += count;
            }
        }
        row_offset += count;
    }
    m_rows_d             = m_rows;
    m_widths_d           = planes.front().widths;
    m_thresholds_d       = thresholds;
    m_scales_d           = scales;
    const SizeType tasks = m_rows.size() * m_beams;
    m_integer_unit =
        cfg.use_box_smearing
            ? std::ldexp(1.0, -static_cast<int>(plan.get_box_fraction_bits()))
            : 1.0;

    std::vector<double> means;
    std::vector<uint64_t> cutoffs;
    for (const auto& p : planes) {
        means.insert(means.end(), p.integer_mean_lut.begin(),
                     p.integer_mean_lut.end());
        cutoffs.insert(cutoffs.end(), p.integer_thresh_lut.begin(),
                       p.integer_thresh_lut.end());
    }
    m_integer_means      = means;
    m_integer_thresholds = cutoffs;
    m_peaks_d.resize(tasks * m_peak_count);
    m_open_d.resize(tasks, 0);
    m_per_dm_d.resize(tasks, 0);
    m_level_offset_d = boxcar_level_offsets(planes);
    m_plane_counts_d.resize(planes.size());
    m_plane_counts_h.resize(planes.size());
    m_plane_cap = config.max_candidates_per_plane;
    if (m_plane_cap != 0) {
        check_plane_share(config, planes.size());
        m_plane_slots_d.resize(planes.size(), 0);
        if (!is_keep_brightest(config.overflow_policy)) {
            m_plane_scratch_d.resize(planes.size() * m_plane_cap);
        }
    }

    // Initialize kKeepBrightest / kKeepBrightestByWidth state BEFORE kernel
    // shared-memory configuration so configure_variants /
    // configure_kadane_variants opt in the kKeep=true kernel instances as well.
    if (is_keep_brightest(config.overflow_policy)) {
        m_bright_q = config.max_cands_per_dm;
        m_bright_split_filter =
            keep_width_split_point(config.overflow_policy, m_bright_q,
                                   planes.front().widths, config.max_boxcar);
        m_bright_stride =
            m_bright_split_filter != 0 ? (2 * m_bright_q) : m_bright_q;
        if (m_bright_stride > 0 && tasks > SIZE_MAX / m_bright_stride) {
            throw std::invalid_argument(
                "FDMTBoxcar: GPU keep-store size overflow");
        }
        m_bright_d.resize(tasks * m_bright_stride);
        if (m_bright_split_filter != 0) {
            m_per_dm_wide_d.resize(tasks, 0);
        }
        m_row_detected_d.resize(tasks, 0);
        // Each row's place in brighter() order among the rows (equal
        // S/N, sample and beam): the key's row rank.
        std::vector<uint32_t> order(m_rows.size());
        std::iota(order.begin(), order.end(), 0U);
        std::ranges::sort(order, [&](uint32_t a, uint32_t b) {
            return brighter(m_rows[a].candidate, m_rows[b].candidate);
        });
        std::vector<uint32_t> rank(m_rows.size());
        for (SizeType i = 0; i < order.size(); ++i) {
            rank[order[i]] = static_cast<uint32_t>(i);
        }
        m_bright_rank_d = rank;
        const SizeType step2_cap =
            m_plane_cap != 0 ? m_plane_cap : config.max_candidates;
        m_bright_step2_split =
            keep_width_split_point(config.overflow_policy, step2_cap,
                                   planes.front().widths, config.max_boxcar);
        const SizeType nbuckets = m_plane_cap != 0 ? planes.size() : 1;
        m_bright_groups =
            m_bright_step2_split != 0U ? (SizeType{2} * nbuckets) : nbuckets;
        m_bright_sel_d.resize(m_bright_groups);
        m_bright_hist_d.resize(m_bright_groups * 256, 0);
        // Partition GPU selection blocks over each bucket's contiguous row
        // range (O(P) across planes, bounded total grid).
        constexpr SizeType kThreads   = 256;
        constexpr SizeType kMaxBlocks = 4096;
        struct BucketRange {
            uint32_t bucket;
            uint32_t row_begin;
            uint32_t row_count;
            SizeType ideal;
        };
        std::vector<BucketRange> ranges;
        SizeType ideal_sum = 0;
        m_bright_select    = false;
        if (m_plane_cap == 0) {
            if (!m_rows.empty()) {
                const SizeType b_slots = tasks * m_bright_q;
                const SizeType ideal =
                    std::max<SizeType>(1, (b_slots + kThreads - 1) / kThreads);
                ranges.push_back(
                    {0U, 0U, static_cast<uint32_t>(m_rows.size()), ideal});
                ideal_sum       = ideal;
                m_bright_select = b_slots > config.max_candidates;
            }
        } else {
            SizeType off = 0;
            for (SizeType p = 0; p < planes.size(); ++p) {
                const SizeType rc = planes[p].dm_grid.size();
                if (rc > 0) {
                    const SizeType b_slots = m_beams * rc * m_bright_q;
                    const SizeType ideal   = std::max<SizeType>(
                        1, (b_slots + kThreads - 1) / kThreads);
                    ranges.push_back({static_cast<uint32_t>(p),
                                      static_cast<uint32_t>(off),
                                      static_cast<uint32_t>(rc), ideal});
                    ideal_sum += ideal;
                    if (b_slots > m_plane_cap) {
                        m_bright_select = true;
                    }
                }
                off += rc;
            }
        }
        std::vector<KeepBlockTask> block_tasks;
        const SizeType budget =
            kMaxBlocks > ranges.size() ? kMaxBlocks - ranges.size() : 0;
        for (const auto& br : ranges) {
            SizeType nb = br.ideal;
            if (ideal_sum > kMaxBlocks) {
                nb = 1 + (budget * br.ideal) / ideal_sum;
            }
            nb = std::max<SizeType>(1, std::min(nb, br.ideal));
            for (SizeType sb = 0; sb < nb; ++sb) {
                block_tasks.push_back({br.bucket, br.row_begin, br.row_count,
                                       static_cast<uint32_t>(sb),
                                       static_cast<uint32_t>(nb)});
            }
        }
        m_bright_tasks_d = block_tasks;
    }

    if (!m_stateless_scorer) {
        if (config.input_nbits == 32) {
            m_carry_d.resize(tasks * m_width, 0);
        } else if (m_carry32) {
            // uint32_t whenever every tree value fits (int_search_fits_u32),
            // as the FDMT engines' own state: half the carry's bytes.
            m_integer_carry32.resize(tasks * m_width, 0);
        } else {
            m_integer_carry.resize(tasks * m_width, 0);
        }
    } else {
        m_batch_hdr_d.resize(1);
        const SizeType bcap =
            std::min<SizeType>(config.max_candidates, SizeType{16384});
        if (bcap > 0) {
            m_batch_cands_d.resize(bcap);
        }
    }

    if (m_carry32) {
        const auto level_max  = int_search_level_max(plan, cfg.use_box_smearing,
                                                     config.input_nbits);
        uint64_t max_searched = 0U;
        for (const auto& g : m_level_groups) {
            if (g.level < level_max.size()) {
                max_searched = std::max(max_searched, level_max[g.level]);
            }
        }
        // Prefix ring stays exact in uint32_t (modulo 2^32) whenever every
        // boxcar or trapezoid sum on every searched level is strictly below
        // UINT32_MAX (leaving UINT32_MAX as an unreachable sentinel for
        // clamped 64-bit cutoffs).
        const uint64_t sum_factor = config.use_trapezoid
                                        ? (SizeType{2} * m_width)
                                        : static_cast<uint64_t>(m_width);
        constexpr uint64_t kMaxExactU32 =
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 1ULL;
        m_prefix32 =
            sum_factor > 0U && max_searched <= (kMaxExactU32 / sum_factor);
    }

    if (config.screen_mode == BoxcarScreenMode::kKadane) {
        init_kadane(cfg.use_box_smearing, means, cutoffs);
    } else {
        if (config.screen_mode == BoxcarScreenMode::kPrefix) {
            init_prefix_screen();
        }
        if (config.input_nbits == 32) {
            configure_shared<float>();
        } else if (m_prefix32) {
            configure_shared<uint32_t>();
            update_level_wrap_flags(cfg.use_box_smearing);
        } else {
            configure_shared<uint64_t>();
        }
    }

    m_candidates_d.resize(config.max_candidates);
    m_counts_d.resize(1);
    m_slots_d.resize(1, 0);
    m_candidates_h.resize(config.max_candidates);
    m_oldest_d.resize(1, UINT64_MAX);
    if (!cfg.defer_allocation) {
        allocate_host();
        run_kernel_setup();
    }
    m_allocated = !cfg.defer_allocation;
}

void FDMTBoxcarCudaEngine::update_level_wrap_flags(bool use_box_smearing) {
    if (!m_prefix32) {
        return;
    }
    const auto level_max =
        int_search_level_max(m_plan, use_box_smearing, m_config.input_nbits);
    const uint64_t tile_span = static_cast<uint64_t>(m_width - 1) +
                               static_cast<uint64_t>(m_block_threads * kItems);
    constexpr uint64_t kMaxNoWrap =
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 1ULL;
    for (auto& g : m_level_groups) {
        const uint64_t m =
            g.level < level_max.size() ? level_max[g.level] : UINT64_MAX;
        g.ring_may_wrap = tile_span > 0U && m > (kMaxNoWrap / tile_span);
    }
}

// Pinned host words (no pinned memory while deferred: estimates make none).
void FDMTBoxcarCudaEngine::allocate_host() {
    m_oldest_h.reserve(1);
    *m_oldest_h.data() = UINT64_MAX;
    if (m_stateless_scorer) {
        m_batch_hdr_h.reserve(1);
    }
}

void FDMTBoxcarCudaEngine::allocate(SizeType extra_budgeted) {
    if (m_allocated) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device);
    const auto planned  = memory_usage();
    const auto budgeted = planned.budgeted() + extra_budgeted;
    const auto before   = gpu_utils::device_memory_info();
    gpu_utils::check_free_memory("FDMTBoxcar (" DMT_GPU_NAME ")", budgeted,
                                 before, gpu_utils::kAdviceBoxcar);
    try {
        // The transform first: its failure reports this engine's need.
        m_driver->allocate();
        m_deferred.materialize();
    } catch (const std::logic_error&) {
        throw; // the transform's own plan check, not an allocation
    } catch (const std::exception& e) {
        throw gpu_utils::allocation_failure("FDMTBoxcar (" DMT_GPU_NAME ")",
                                            budgeted, before, e,
                                            gpu_utils::kAdviceBoxcar);
    }
    allocate_host();
    run_kernel_setup();
    try {
        // Table slots of per-call masks enabled during the construction.
        for (auto& slot : m_slots) {
            if (slot->copied == nullptr) {
                allocate_slot(*slot);
            }
        }
    } catch (const std::bad_alloc& e) {
        throw gpu_utils::allocation_failure("FDMTBoxcar (" DMT_GPU_NAME ")",
                                            budgeted, before, e,
                                            gpu_utils::kAdviceBoxcar);
    }
    const auto got = memory_usage();
    if (got.total() != planned.total() || got.history != planned.history ||
        got.peaks != planned.peaks || got.workspace != planned.workspace ||
        got.candidates != planned.candidates ||
        got.staging != planned.staging || got.host != planned.host) {
        throw std::logic_error("FDMTBoxcar (" DMT_GPU_NAME
                               "): allocation differs from the planned sizes");
    }
    gpu_utils::check_last_gpu_error("FDMTBoxcar (" DMT_GPU_NAME
                                    "): allocation failed");
    m_allocated = true;
}

FDMTBoxcarCudaEngine::~FDMTBoxcarCudaEngine() {
    // Destruction must not release search buffers while queued work
    // still references them, including on a nondefault stream.
    const gpu_utils::ScopedDevice dev(m_device,
                                      gpu_utils::ScopedDevice::kNoThrow);
    try {
        m_work.wait();
    } catch (...) { // NOLINT(bugprone-empty-catch)
    }
    for (auto& slot : m_slots) {
        if (slot->copied != nullptr) {
            (void)cudaEventDestroy(slot->copied);
        }
        if (slot->released != nullptr) {
            (void)cudaEventDestroy(slot->released);
        }
    }
    if (m_util_stream != nullptr) {
        (void)cudaStreamDestroy(m_util_stream);
    }
}

CandidateResultView
FDMTBoxcarCudaEngine::execute(std::span<const float> waterfall) {
    if (m_config.input_nbits != 32) {
        throw std::invalid_argument("FDMTBoxcar: expected packed uint8 input");
    }
    validate_input(waterfall.size());
    const gpu_utils::ScopedDevice dev(m_device);
    m_work.wait();
    if (m_driver->stages_host_input()) {
        // The transform copies each chunk or beam into its own staging buffer.
        (void)run_search({}, m_plan.get_nsamps(), [&] {
            if (m_keep_in_transform && !keep_rows({})) {
                throw std::logic_error("FDMTBoxcar (" DMT_GPU_NAME
                                       "): host staging "
                                       "without kept rows");
            }
            m_driver->search(waterfall, *this);
        });
        return copy_result({});
    }
    if (m_input_d.size() != waterfall.size()) {
        throw std::logic_error("FDMTBoxcar (" DMT_GPU_NAME
                               "): host float staging buffer not reserved");
    }
    gpu_utils::check_gpu_call(cudaMemcpyAsync(raw(m_input_d), waterfall.data(),
                                              waterfall.size_bytes(),
                                              cudaMemcpyHostToDevice, nullptr));
    (void)execute(DeviceSpan<const float>(raw(m_input_d), waterfall.size(),
                                          {kGPUBackend, m_device}),
                  {});
    return copy_result({});
}

CandidateDeviceResultView
FDMTBoxcarCudaEngine::execute(DeviceSpan<const float> waterfall, Stream queue) {
    if (m_config.input_nbits != 32) {
        throw std::invalid_argument("FDMTBoxcar: expected packed uint8 input");
    }
    validate_input(waterfall.size());
    return run_search(queue, m_plan.get_nsamps(), [&] {
        m_driver->search(masked(waterfall, m_input_d, queue), *this, queue);
    });
}

template <typename Search>
CandidateDeviceResultView FDMTBoxcarCudaEngine::run_search(Stream queue,
                                                           SizeType n,
                                                           const Search& search,
                                                           bool flush_end,
                                                           uint64_t emit_from) {
    const auto stream = static_cast<cudaStream_t>(queue.native);
    // Before the table uploads, which go to the current device.
    const gpu_utils::ScopedDevice dev(m_device);
    gpu_utils::ScopedDeviceWork work(m_work, stream);
    commit_block_noise(stream);
    m_emit_from = emit_from;
    try {
        begin_result(n, queue);
        search();
        if (flush_end &&
            m_config.peak_mode != PeakFindingMode::kAllAboveThreshold) {
            launch_flush_open_peaks(stream, emit_from);
        }
    } catch (...) {
        m_emit_from = 0;
        undo_commit();
        throw;
    }
    m_emit_from = 0;
    m_noise_ring.finish_commit();
    m_position += n;
    finish_keep(stream);
    plane_counts(stream);
    shift_candidate_times(stream);
    release_slots(stream);
    if (!m_stateless_scorer) {
        update_open_begin(stream, flush_end);
    }
    work.mark();
    return device_view();
}

CandidateResultView
FDMTBoxcarCudaEngine::execute(std::span<const uint8_t> waterfall) {
    validate_packed(waterfall.size());
    if (!m_driver->stages_host_input()) {
        throw std::logic_error(
            "FDMTBoxcar (" DMT_GPU_NAME
            "): packed host input requires a staging driver");
    }
    const gpu_utils::ScopedDevice dev(m_device);
    m_work.wait();
    const SizeType nbits = m_driver->packed_float_search()
                               ? m_driver->search_nbits()
                               : m_config.input_nbits;
    (void)run_search({}, m_plan.get_nsamps(), [&] {
        if (!m_driver->packed_float_search() && !keep_rows({})) {
            throw std::logic_error("FDMTBoxcar (" DMT_GPU_NAME
                                   "): host staging "
                                   "without kept rows");
        }
        m_driver->search(waterfall, nbits, *this);
    });
    return copy_result({});
}

CandidateDeviceResultView
FDMTBoxcarCudaEngine::execute(DeviceSpan<const uint8_t> waterfall,
                              Stream queue) {
    validate_packed(waterfall.size());
    const SizeType nbits = m_driver->packed_float_search()
                               ? m_driver->search_nbits()
                               : m_config.input_nbits;
    return run_search(queue, m_plan.get_nsamps(), [&] {
        if (!m_driver->packed_float_search() && !keep_rows(queue)) {
            throw std::logic_error(
                "FDMTBoxcar (" DMT_GPU_NAME
                "): packed input requires a driver with kept "
                "rows");
        }
        m_driver->search(waterfall, nbits, *this, queue);
    });
}

CandidateResultView FDMTBoxcarCudaEngine::execute_driven(uint64_t first_sample,
                                                         SizeType n,
                                                         bool flush_end,
                                                         uint64_t emit_from) {
    (void)execute_driven(first_sample, n, flush_end, emit_from, {});
    return copy_result({});
}

CandidateDeviceResultView
FDMTBoxcarCudaEngine::execute_driven(uint64_t first_sample,
                                     SizeType n,
                                     bool flush_end,
                                     uint64_t emit_from,
                                     Stream queue) {
    if (n > m_plan.get_nsamps()) {
        throw std::invalid_argument(
            "FDMTBoxcar: driven block longer than the plan's nsamps");
    }
    if (first_sample > UINT64_MAX - n) {
        throw std::overflow_error("FDMTBoxcar: stream sample index overflow");
    }
    const uint64_t position = m_position;
    m_position              = first_sample;
    try {
        return run_search(
            queue, n, [&] { m_driver->search_driven(*this, queue); }, flush_end,
            emit_from);
    } catch (...) {
        m_position = position;
        throw;
    }
}

bool FDMTBoxcarCudaEngine::zero_blocks() const noexcept {
    return (m_keep_in_transform &&
            m_keep_d.size() == m_beams * m_plan.get_nchans()) ||
           m_driver->search_zero_supported();
}

CandidateResultView FDMTBoxcarCudaEngine::execute_zero() {
    if (!zero_blocks()) {
        throw std::logic_error("FDMTBoxcar (" DMT_GPU_NAME
                               "): no zero-block execute");
    }
    const gpu_utils::ScopedDevice dev(m_device);
    m_work.wait();
    const SizeType rows = m_beams * m_plan.get_nchans();
    if (!m_keep_in_transform) {
        // FDMTFFTBoxcar: search one all-zero block inside the FFT engine
        // without allocating or copying a full input buffer.
        (void)run_search({}, m_plan.get_nsamps(),
                         [&] { m_driver->search_zero(*this); });
        return copy_result({});
    }
    // Any valid device address: every row is killed, so the transform reads
    // no sample of the block (FDMTInputF32/FDMTInputPacked::load).
    m_zero_block = true;
    try {
        if (m_config.input_nbits == 32) {
            (void)execute(DeviceSpan<const float>(
                              reinterpret_cast<const float*>(raw(m_keep_d)),
                              rows * m_plan.get_nsamps(),
                              {kGPUBackend, m_device}),
                          {});
        } else {
            (void)execute(
                DeviceSpan<const uint8_t>(
                    raw(m_keep_d),
                    rows * bit_pack_utils::packed_row_bytes(
                               m_plan.get_nsamps(), m_config.input_nbits),
                    {kGPUBackend, m_device}),
                {});
        }
    } catch (...) {
        m_zero_block = false;
        throw;
    }
    m_zero_block = false;
    return copy_result({});
}

CandidateResultView FDMTBoxcarCudaEngine::flush() {
    const gpu_utils::ScopedDevice dev(m_device);
    m_work.wait();
    (void)flush_device({});
    return copy_result({});
}

void FDMTBoxcarCudaEngine::launch_flush_open_peaks(cudaStream_t stream,
                                                   uint64_t emit_from) {
    const auto tasks = m_rows.size() * m_beams;
    kernel_flush_boxcar<<<(tasks + 127) / 128, 128, 0, stream>>>(
        raw(m_rows_d), m_rows.size(), m_peak_count, raw(m_peaks_d),
        raw(m_open_d), raw(m_widths_d), candidate_out(), raw(m_counts_d),
        raw(m_slots_d), raw(m_per_dm_d), m_config.max_candidates, dm_cap(),
        tasks, raw(m_integer_means), raw(m_scales_d), m_filters, m_integer_unit,
        // Packed peaks under per-call masks carry their own S/N.
        m_config.input_nbits != 32 && !m_noise_ring.enabled() &&
            m_config.peak_mode != PeakFindingMode::kContiguousPeakAcrossWidths,
        make_keep_params(), raw(m_plane_slots_d), m_plane_cap,
        m_config.use_trapezoid, emit_from);
    gpu_utils::check_last_gpu_error("FDMTBoxcar flush failed");
}

CandidateDeviceResultView FDMTBoxcarCudaEngine::flush_device(Stream queue) {
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    gpu_utils::ScopedDeviceWork work(m_work, stream);
    begin_result(0, queue);
    launch_flush_open_peaks(stream, 0);
    finish_keep(stream);
    plane_counts(stream);
    shift_candidate_times(stream);
    update_open_begin(stream, true);
    work.mark();
    return device_view();
}

CandidateResultView FDMTBoxcarCudaEngine::copy_result(Stream queue) {
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    m_work.order(stream);
    gpu_utils::check_gpu_call(cudaMemcpyAsync(&m_counts_h, raw(m_counts_d),
                                              sizeof(CandidateCounts),
                                              cudaMemcpyDeviceToHost, stream));
    gpu_utils::check_gpu_call(
        cudaMemcpyAsync(m_plane_counts_h.data(), raw(m_plane_counts_d),
                        m_plane_counts_h.size() * sizeof(CandidateCounts),
                        cudaMemcpyDeviceToHost, stream));
    gpu_utils::check_gpu_call(cudaStreamSynchronize(stream));
    if (m_counts_h.emitted_count > 0) {
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(m_candidates_h.data(), raw(m_candidates_d),
                            m_counts_h.emitted_count * sizeof(RawCandidate),
                            cudaMemcpyDeviceToHost, stream));
        gpu_utils::check_gpu_call(cudaStreamSynchronize(stream));
    }
    return {m_counts_h,
            {m_candidates_h.data(),
             static_cast<SizeType>(m_counts_h.emitted_count)},
            m_result_begin,
            m_result_samples,
            m_plane_counts_h};
}

SizeType FDMTBoxcarCudaEngine::result_batch_slots() const noexcept {
    return m_stateless_scorer ? kResultBatchSlots : SizeType{0};
}

void FDMTBoxcarCudaEngine::begin_result_batch(SizeType /*nslots*/,
                                              Stream queue) {
    if (!m_stateless_scorer) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    gpu_utils::ScopedDeviceWork work(m_work, stream);
    auto* base = reinterpret_cast<uint8_t*>(raw(m_batch_hdr_d));
    gpu_utils::check_gpu_call(
        cudaMemsetAsync(base + offsetof(TrialBatchHeader, used), 0,
                        2 * sizeof(uint32_t), stream));
    work.mark();
}

void FDMTBoxcarCudaEngine::stash_result(SizeType slot, Stream queue) {
    if (!m_stateless_scorer) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    gpu_utils::ScopedDeviceWork work(m_work, stream);
    kernel_stash_trial_result<<<1, 128, 0, stream>>>(
        raw(m_counts_d), raw(m_candidates_d), raw(m_batch_hdr_d),
        m_batch_cands_d.empty() ? nullptr : raw(m_batch_cands_d),
        static_cast<uint32_t>(m_batch_cands_d.size()),
        static_cast<uint32_t>(slot));
    gpu_utils::check_last_gpu_error("FDMTBoxcar stash trial result failed");
    work.mark();
}

bool FDMTBoxcarCudaEngine::drain_result_batch(
    SizeType nslots,
    Stream queue,
    std::vector<CandidateCounts>& counts,
    std::vector<uint32_t>& offsets,
    std::vector<RawCandidate>& cands) {
    if (!m_stateless_scorer || nslots > kResultBatchSlots) {
        return false;
    }
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    m_work.order(stream);
    gpu_utils::check_gpu_call(cudaMemcpyAsync(
        m_batch_hdr_h.data(), raw(m_batch_hdr_d), sizeof(TrialBatchHeader),
        cudaMemcpyDeviceToHost, stream));
    gpu_utils::check_gpu_call(cudaStreamSynchronize(stream));
    const auto& hdr = *m_batch_hdr_h.data();
    if (hdr.overflow != 0U) {
        return false;
    }
    counts.assign(hdr.counts, hdr.counts + nslots);
    offsets.assign(hdr.offsets, hdr.offsets + nslots);
    cands.resize(hdr.used);
    if (hdr.used > 0U) {
        gpu_utils::check_gpu_call(cudaMemcpyAsync(
            cands.data(), raw(m_batch_cands_d),
            static_cast<SizeType>(hdr.used) * sizeof(RawCandidate),
            cudaMemcpyDeviceToHost, stream));
        gpu_utils::check_gpu_call(cudaStreamSynchronize(stream));
    }
    return true;
}

void FDMTBoxcarCudaEngine::set_search_stop(uint64_t stop) noexcept {
    m_search_stop = stop;
}

// A short last block (drain(tail)): the transform reads its padding as zero
// where that matters (FDMT-FFT); the causal FDMT driver ignores it.
void FDMTBoxcarCudaEngine::set_valid_nsamps(SizeType n_valid) noexcept {
    m_driver->set_valid_nsamps(n_valid);
}

bool FDMTBoxcarCudaEngine::has_float_staging() const noexcept {
    return m_config.input_nbits == 32 &&
           m_input_d.size() ==
               m_beams * m_plan.get_nchans() * m_plan.get_nsamps();
}

float* FDMTBoxcarCudaEngine::float_staging() noexcept {
    return has_float_staging() ? raw(m_input_d) : nullptr;
}

uint64_t FDMTBoxcarCudaEngine::stream_position() const noexcept {
    return m_position;
}

uint64_t FDMTBoxcarCudaEngine::search_latency() const noexcept {
    return m_driver->search_latency();
}

uint64_t FDMTBoxcarCudaEngine::open_begin_min() const noexcept {
    return m_oldest_h.data() != nullptr ? *m_oldest_h.data() : UINT64_MAX;
}

SizeType FDMTBoxcarCudaEngine::block_noise_bytes() const noexcept {
    // Staging (unless allocated), the row supports, and the table slots
    // on the device and in pinned host memory.
    const SizeType full = m_beams * m_plan.get_nchans() * m_plan.get_nsamps();
    const SizeType staging =
        m_keep_in_transform
            ? (m_keep_d.empty() ? m_beams * m_plan.get_nchans() : 0)
        : m_input_d.size() < full ? (full - m_input_d.size()) * sizeof(float)
                                  : 0;
    // Device bytes only (the host halves of the slots are not budgeted).
    return staging + (m_rows.size() * sizeof(uint64_t)) +
           (slot_count() * slot_floats() * sizeof(float));
}

SizeType FDMTBoxcarCudaEngine::block_noise_host_bytes() const noexcept {
    // The table slots' pinned host halves (memory_usage() plan and host).
    return slot_count() * slot_floats() * sizeof(float);
}

void FDMTBoxcarCudaEngine::enable_block_noise(
    std::shared_ptr<const std::vector<uint64_t>> support) {
    if (m_config.input_nbits != 32 && !m_keep_in_transform) {
        throw std::logic_error("FDMTBoxcar (" DMT_GPU_NAME
                               "): per-call kill masks on "
                               "packed input need a driver with kept rows");
    }
    const gpu_utils::ScopedDevice dev(m_device);
    const SizeType full = m_beams * m_plan.get_nchans() * m_plan.get_nsamps();
    if (!m_keep_in_transform && m_input_d.size() < full) {
        if (!m_allocated) {
            throw std::logic_error("FDMTBoxcar (" DMT_GPU_NAME
                                   "): per-call masks declared "
                                   "on a driver without kept rows");
        }
        m_work.wait(); // the staging buffer may still be read
        m_input_d.resize(full);
    }
    {
        // Sized, not allocated, while the construction is deferred
        // (BoxcarConfig::per_call_masks): allocate() makes them.
        const gpu_utils::DeferScope defer(m_allocated ? nullptr : &m_deferred);
        if (m_keep_in_transform && m_keep_d.size() == 0) {
            m_keep_d.resize(m_beams * m_plan.get_nchans());
        }
        m_support_d = *support;
    }
    m_slots.clear();
    for (SizeType i = 0; i < slot_count(); ++i) {
        m_slots.push_back(std::make_unique<TableSlot>());
        if (m_allocated) {
            allocate_slot(*m_slots.back());
        }
    }
    m_noise_ring.enable(ring_needed(), ring_size(), m_kill_runs);
    m_block_tables      = {};
    m_prev_block_tables = {};
    // Packed rows: S/N of what is open when the masks start.
    if (m_allocated && m_config.input_nbits != 32 &&
        m_config.peak_mode == PeakFindingMode::kContiguousPeakPerWidth) {
        sync_peak_snr();
    }
}

void FDMTBoxcarCudaEngine::allocate_slot(TableSlot& slot) {
    slot.device.resize(slot_floats());
    slot.host.reserve(slot_floats());
    gpu_utils::check_gpu_call(
        cudaEventCreateWithFlags(&slot.copied, cudaEventDisableTiming),
        "FDMTBoxcar: event creation failed");
    gpu_utils::check_gpu_call(
        cudaEventCreateWithFlags(&slot.released, cudaEventDisableTiming),
        "FDMTBoxcar: event creation failed");
}

void FDMTBoxcarCudaEngine::push_block_noise(BlockNoise entry) {
    m_noise_ring.push(std::move(entry));
}

void FDMTBoxcarCudaEngine::drop_block_noise() noexcept {
    if (m_noise_ring.drop()) {
        m_block_tables = m_prev_block_tables;
    }
}

void FDMTBoxcarCudaEngine::reset_history(Stream queue) {
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    gpu_utils::ScopedDeviceWork work(m_work, stream);
    if (m_noise_ring.enabled()) {
        reset_block_noise();
    }
    m_search_stop = UINT64_MAX;
    m_driver->reset(queue);
    if (!m_carry_d.empty()) {
        gpu_utils::check_gpu_call(cudaMemsetAsync(
            raw(m_carry_d), 0, m_carry_d.size() * sizeof(float), stream));
    }
    gpu_utils::check_gpu_call(cudaMemsetAsync(
        raw(m_peaks_d), 0, m_peaks_d.size() * sizeof(BoxcarPeak), stream));
    gpu_utils::check_gpu_call(
        cudaMemsetAsync(raw(m_open_d), 0, m_open_d.size(), stream));
    if (!m_integer_carry.empty()) {
        gpu_utils::check_gpu_call(
            cudaMemsetAsync(raw(m_integer_carry), 0,
                            m_integer_carry.size() * sizeof(uint64_t), stream));
    }
    if (!m_integer_carry32.empty()) {
        gpu_utils::check_gpu_call(cudaMemsetAsync(
            raw(m_integer_carry32), 0,
            m_integer_carry32.size() * sizeof(uint32_t), stream));
    }
    reset_kadane(stream);
    m_position = 0;
    if (!m_stateless_scorer) {
        begin_result(0, queue);
        update_open_begin(stream);
    }
    work.mark();
}

SizeType FDMTBoxcarCudaEngine::beam_state_bytes() const noexcept {
    SizeType bytes = m_driver->beam_state_bytes();
    const auto add = [&](const auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        bytes += (v.size() / m_beams) * sizeof(ElemT);
    };
    add(m_carry_d);
    add(m_integer_carry);
    add(m_integer_carry32);
    add(m_peaks_d);
    add(m_open_d);
    add(m_kadane_fc_d);
    add(m_kadane_ic_d);
    add(m_lag_f32_d);
    add(m_lag_i32_d);
    return bytes;
}

BeamScalars FDMTBoxcarCudaEngine::default_beam_scalars() const noexcept {
    BeamScalars sc = m_driver->default_beam_scalars();
    sc.words[16]   = 0;          // m_position
    sc.words[17]   = UINT64_MAX; // m_search_stop
    sc.words[18]   = UINT64_MAX; // *m_oldest_h
    return sc;
}

uint64_t FDMTBoxcarCudaEngine::beam_state_layout_hash() const noexcept {
    BeamLayoutHasher h;
    h.mix_u64(0x424F58475055ULL);
    h.mix_u64(m_driver->beam_state_layout_hash());
    h.mix_u64(m_rows.size());
    h.mix_u64(m_filters);
    h.mix_u64(m_peak_count);
    h.mix_u64(static_cast<uint64_t>(m_config.screen_mode));
    h.mix_u64(m_config.input_nbits);
    h.mix_u64(m_prefix32 ? 1ULL : 0ULL);
    h.mix_u64(m_kadane_fallback ? 1ULL : 0ULL);
    h.mix_u64(m_kadane_int32 ? 1ULL : 0ULL);
    h.mix_u64(m_any_edge_lag ? 1ULL : 0ULL);
    h.mix_u64(beam_state_bytes());
    return h.h;
}

void FDMTBoxcarCudaEngine::validate_beam_scalars(const BeamScalars& sc) const {
    m_driver->validate_beam_scalars(sc);
}

void FDMTBoxcarCudaEngine::import_beam_state(const void* src,
                                             const BeamScalars& sc,
                                             Stream queue) {
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    gpu_utils::ScopedDeviceWork work(m_work, stream);
    const auto* p            = static_cast<const uint8_t*>(src);
    const SizeType drv_bytes = m_driver->beam_state_bytes();
    m_driver->import_beam_state(p, sc, queue);
    p += drv_bytes;
    const auto copy_in = [&](auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        const SizeType b = v.size() * sizeof(ElemT);
        if (b > 0) {
            gpu_utils::check_gpu_call(cudaMemcpyAsync(
                raw(v), p, b, cudaMemcpyDeviceToDevice, stream));
            p += b;
        }
    };
    copy_in(m_carry_d);
    copy_in(m_integer_carry);
    copy_in(m_integer_carry32);
    copy_in(m_peaks_d);
    copy_in(m_open_d);
    copy_in(m_kadane_fc_d);
    copy_in(m_kadane_ic_d);
    copy_in(m_lag_f32_d);
    copy_in(m_lag_i32_d);
    work.mark();
    m_position    = sc.words[16];
    m_search_stop = sc.words[17];
    if (m_oldest_h.data() != nullptr) {
        *m_oldest_h.data() = sc.words[18];
    }
    m_driver->set_valid_nsamps(std::numeric_limits<SizeType>::max());
}

void FDMTBoxcarCudaEngine::export_beam_state(void* dst,
                                             BeamScalars& sc,
                                             Stream queue) const {
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    gpu_utils::ScopedDeviceWork work(m_work, stream);
    sc                       = {};
    auto* p                  = static_cast<uint8_t*>(dst);
    const SizeType drv_bytes = m_driver->beam_state_bytes();
    m_driver->export_beam_state(p, sc, queue);
    p += drv_bytes;
    const auto copy_out = [&](const auto& v) {
        using ElemT = typename std::remove_reference_t<decltype(v)>::value_type;
        const SizeType b = v.size() * sizeof(ElemT);
        if (b > 0) {
            gpu_utils::check_gpu_call(cudaMemcpyAsync(
                p, raw(v), b, cudaMemcpyDeviceToDevice, stream));
            p += b;
        }
    };
    copy_out(m_carry_d);
    copy_out(m_integer_carry);
    copy_out(m_integer_carry32);
    copy_out(m_peaks_d);
    copy_out(m_open_d);
    copy_out(m_kadane_fc_d);
    copy_out(m_kadane_ic_d);
    copy_out(m_lag_f32_d);
    copy_out(m_lag_i32_d);
    work.mark();
    sc.words[16] = m_position;
    sc.words[17] = m_search_stop;
    sc.words[18] =
        m_oldest_h.data() != nullptr ? *m_oldest_h.data() : UINT64_MAX;
}

void FDMTBoxcarCudaEngine::consume(SizeType level,
                                   const FDMTSearchInput& input) {
    if (input.nsamps == 0) {
        return;
    }
    for (const auto& g : m_level_groups) {
        if (g.level != level) {
            continue;
        }
        const SizeType r0 = std::min(input.row_begin, g.row_count);
        const SizeType rc = std::min(input.row_count, g.row_count - r0);
        if (rc == 0) {
            continue;
        }
        const LevelGroup sub{.level         = g.level,
                             .row_begin     = g.row_begin + r0,
                             .row_count     = rc,
                             .ring_may_wrap = g.ring_may_wrap};
        const SizeType beams =
            input.beam_begin < m_beams
                ? std::min(input.beam_count, m_beams - input.beam_begin)
                : SizeType{0};
        if (beams == 0) {
            continue;
        }
        const dim3 grid(sub.row_count * beams);
        const dim3 block(m_block_threads);
        gpu_utils::check_kernel_launch_params(grid, block);
        if (m_config.screen_mode == BoxcarScreenMode::kKadane &&
            !m_kadane_fallback) {
            if (m_config.input_nbits == 32) {
                launch_score_kadane<float>(input, sub, grid, block,
                                           m_carry_d.empty() ? nullptr
                                                             : raw(m_carry_d));
            } else if (m_prefix32) {
                launch_score_kadane<uint32_t, uint32_t>(
                    input, sub, grid, block,
                    m_integer_carry32.empty() ? nullptr
                                              : raw(m_integer_carry32));
            } else if (!m_integer_carry32.empty()) {
                launch_score_kadane<uint64_t, uint32_t>(input, sub, grid, block,
                                                        raw(m_integer_carry32));
            } else {
                launch_score_kadane<uint64_t>(
                    input, sub, grid, block,
                    m_integer_carry.empty() ? nullptr : raw(m_integer_carry));
            }
        } else {
            if (m_config.input_nbits == 32) {
                launch_score<float>(input, sub, grid, block,
                                    m_carry_d.empty() ? nullptr
                                                      : raw(m_carry_d));
            } else if (m_prefix32) {
                launch_score<uint32_t, uint32_t>(input, sub, grid, block,
                                                 m_integer_carry32.empty()
                                                     ? nullptr
                                                     : raw(m_integer_carry32));
            } else if (!m_integer_carry32.empty()) {
                launch_score<uint64_t, uint32_t>(input, sub, grid, block,
                                                 raw(m_integer_carry32));
            } else {
                launch_score<uint64_t>(
                    input, sub, grid, block,
                    m_integer_carry.empty() ? nullptr : raw(m_integer_carry));
            }
        }
        gpu_utils::check_last_gpu_error("FDMTBoxcar scoring failed");
    }
}

FDMTBoxcarMemoryUsage FDMTBoxcarCudaEngine::memory_usage() const noexcept {
    const auto fdmt    = m_driver->memory();
    SizeType host_plan = m_plan.get_container().get_memory_usage() +
                         (m_rows.size() * sizeof(BoxcarRow)) +
                         (m_level_groups.size() * sizeof(LevelGroup)) +
                         m_kadane_plan.memory_bytes();
    for (const auto& p : m_planes) {
        host_plan +=
            sizeof(p) +
            ((p.widths.size() + p.coord_indices.size()) * sizeof(uint32_t)) +
            (p.dm_grid.size() * sizeof(float)) +
            ((p.warmup_samples.size() + p.integer_thresh_lut.size()) *
             sizeof(uint64_t)) +
            (p.integer_mean_lut.size() * sizeof(double)) +
            ((p.inv_sigma_lut.size() + p.raw_thresh_lut.size()) *
             sizeof(float));
    }
    const SizeType kadane_plan_d =
        ((m_kadane_bias_d.size() + m_kadane_cut_d.size()) * sizeof(float)) +
        ((m_kadane_ibias_d.size() + m_kadane_icut_d.size()) * sizeof(int32_t)) +
        (m_kadane_disabled_d.size() * sizeof(uint8_t)) +
        (m_row_int_m1_d.size() * sizeof(double));
    const SizeType kadane_hist_d =
        (m_kadane_fc_d.size() * sizeof(float)) +
        (m_kadane_ic_d.size() * sizeof(int32_t)) +
        (m_lag_f32_d.size() * sizeof(kadane::LagWindow<float>)) +
        (m_lag_i32_d.size() * sizeof(kadane::LagWindow<int32_t>));
    const SizeType drv_staging = m_driver->host_staging_bytes();
    return {
        .plan  = fdmt.plan + host_plan + (m_rows_d.size() * sizeof(BoxcarRow)) +
                 (m_widths_d.size() * sizeof(uint32_t)) +
                 (m_screen_groups_d.size() * sizeof(BoxcarScreenGroup)) +
                 ((m_screen_thresholds_d.size() + m_screen_m1_d.size()) *
                  sizeof(float)) +
                 (m_integer_means.size() * sizeof(double)) +
                 (m_integer_thresholds.size() * sizeof(uint64_t)) +
                 ((m_thresholds_d.size() + m_scales_d.size()) * sizeof(float)) +
                 (m_support_d.size() * sizeof(uint64_t)) +
                 (m_slots.size() * 2 * slot_floats() * sizeof(float)) +
                 (m_level_offset_d.size() * sizeof(uint32_t)) + kadane_plan_d,
        .state = fdmt.state,
        .history    = fdmt.history + (m_carry_d.size() * sizeof(float)) +
                      (m_integer_carry.size() * sizeof(uint64_t)) +
                      (m_integer_carry32.size() * sizeof(uint32_t)) +
                      kadane_hist_d,
        .peaks      = (m_peaks_d.size() * sizeof(BoxcarPeak)) + m_open_d.size(),
        .workspace  = (fdmt.workspace - drv_staging) +
                      (m_per_dm_d.size() * sizeof(uint64_t)) +
                      (m_per_dm_wide_d.size() * sizeof(uint64_t)) +
                      (m_ring_d.size() * sizeof(uint64_t)) +
                      sizeof(CandidateCounts) +
                      (m_row_detected_d.size() * sizeof(uint64_t)) +
                      (m_plane_counts_d.size() * sizeof(CandidateCounts)) +
                      (m_plane_slots_d.size() * sizeof(uint64_t)) +
                      sizeof(uint64_t) + (2 * sizeof(uint64_t)) +
                      ((m_batch_hdr_d.size() +
                        (m_stateless_scorer ? SizeType{1} : SizeType{0})) *
                       sizeof(TrialBatchHeader)), // frontier+batch
        .candidates = ((m_candidates_d.size() + m_candidates_h.size() +
                        m_plane_scratch_d.size() + m_batch_cands_d.size()) *
                       sizeof(RawCandidate)) +
                      (m_plane_counts_h.size() * sizeof(CandidateCounts)) +
                      (m_bright_d.size() * sizeof(BoxcarKeepEntry)) +
                      (m_bright_rank_d.size() * sizeof(uint32_t)) +
                      (sizeof(KeepSelect) * m_bright_sel_d.size()) +
                      (m_bright_hist_d.size() * sizeof(uint64_t)) +
                      (m_bright_tasks_d.size() * sizeof(KeepBlockTask)),
        .staging =
            (m_input_d.size() * sizeof(float)) + m_keep_d.size() + drv_staging,
        .host = host_plan + (m_slots.size() * slot_floats() * sizeof(float)) +
                (m_candidates_h.size() * sizeof(RawCandidate)) +
                (m_plane_counts_h.size() * sizeof(CandidateCounts)) +
                (m_stateless_scorer ? sizeof(TrialBatchHeader) : SizeType{0})};
}

SizeType FDMTBoxcarCudaEngine::chunk_nsamps() const noexcept {
    return m_driver->chunk_nsamps();
}

FDMTPath FDMTBoxcarCudaEngine::path() const noexcept {
    return m_driver->path();
}

std::string FDMTBoxcarCudaEngine::search_path() const {
    std::string path = m_driver->search_path();
    if (m_global_ring) {
        path += " (boxcar: device-memory ring)";
    } else if (m_screen_dropped || m_block_shrunk) {
        path += fmt::format(" (boxcar: {}-thread blocks{})", m_block_threads,
                            m_screen_dropped ? ", no width screen" : "");
    }
    return path;
}

std::string FDMTBoxcarCudaEngine::selected_path() const {
    std::string path = m_driver->selected_path();
    if (m_global_ring) {
        path += " (boxcar: device-memory ring)";
    } else if (m_screen_dropped || m_block_shrunk) {
        path += fmt::format(" (boxcar: {}-thread blocks{})", m_block_threads,
                            m_screen_dropped ? ", no width screen" : "");
    }
    return path;
}

SizeType FDMTBoxcarCudaEngine::direct_levels() const noexcept {
    return m_driver->direct_levels();
}

SizeType FDMTBoxcarCudaEngine::fuse_levels() const noexcept {
    return m_driver->fuse_levels();
}

bool FDMTBoxcarCudaEngine::keep_rows(Stream queue) {
    if (m_zero_block) {
        // Every row killed; the transform never reads the block.
        const std::vector<std::pair<SizeType, SizeType>> all{
            {SizeType{0}, m_plan.get_nchans()}};
        set_keep(all, queue);
        return true;
    }
    if (m_keep_in_transform) {
        const auto& runs = m_noise_ring.enabled()
                               ? m_noise_ring.current_kill_runs()
                               : m_kill_runs;
        set_keep(runs, queue,
                 m_noise_ring.enabled() && m_config.input_nbits != 32);
        return true;
    }
    return false;
}

template <typename T>
DeviceSpan<const T> FDMTBoxcarCudaEngine::masked(
    DeviceSpan<const T> block, thrust::device_vector<T>& buffer, Stream queue) {
    if (keep_rows(queue)) {
        return block;
    }
    const auto& runs =
        m_noise_ring.enabled() ? m_noise_ring.current_kill_runs() : m_kill_runs;
    if (runs.empty()) {
        return block;
    }
    const auto stream = static_cast<cudaStream_t>(queue.native);
    T* dst            = raw(buffer);
    if (block.data() != dst) {
        // The previous block's search may still read the buffer.
        m_work.order(stream);
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(dst, block.data(), block.size_bytes(),
                            cudaMemcpyDeviceToDevice, stream));
    }
    const SizeType nchans = m_plan.get_nchans();
    const SizeType row    = block.size_bytes() / (m_beams * nchans);
    for (const auto& [c0, c1] : runs) {
        // Channels [c0, c1) of every beam: rows nchans rows apart.
        gpu_utils::check_gpu_call(cudaMemset2DAsync(
            reinterpret_cast<std::byte*>(dst) + (c0 * row), nchans * row, 0,
            (c1 - c0) * row, m_beams, stream));
    }
    return {dst, block.size(), block.device};
}

void FDMTBoxcarCudaEngine::set_keep(
    const std::vector<std::pair<SizeType, SizeType>>& runs,
    Stream queue,
    bool call_fill) {
    if (runs.empty()) {
        (void)m_driver->set_search_keep(nullptr, 0.0F);
        return;
    }
    if (m_keep_d.empty() || runs != m_keep_runs || call_fill != m_keep_fill) {
        const SizeType nchans = m_plan.get_nchans();
        m_keep_h.assign(m_beams * nchans, 1);
        // Packed per-call masks: the call's kills read the mean code (2),
        // the constructor's read zero (0).
        const uint8_t killed = call_fill ? 2 : 0;
        for (SizeType b = 0; b < m_beams; ++b) {
            for (const auto& [c0, c1] : runs) {
                std::fill_n(m_keep_h.begin() +
                                static_cast<std::ptrdiff_t>(b * nchans + c0),
                            c1 - c0, killed);
            }
            if (call_fill) {
                for (const auto& [c0, c1] : m_kill_runs) {
                    std::fill_n(m_keep_h.begin() + static_cast<std::ptrdiff_t>(
                                                       b * nchans + c0),
                                c1 - c0, uint8_t{0});
                }
            }
        }
        if (m_keep_d.empty()) {
            m_keep_d.resize(m_keep_h.size());
        }
        const auto stream = static_cast<cudaStream_t>(queue.native);
        m_work.order(stream);
        // Pageable source: staged before the call returns.
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(raw(m_keep_d), m_keep_h.data(), m_keep_h.size(),
                            cudaMemcpyHostToDevice, stream));
        m_keep_runs = runs;
        m_keep_fill = call_fill;
    }
    (void)m_driver->set_search_keep(raw(m_keep_d), m_config.input_mean);
}

void FDMTBoxcarCudaEngine::shift_candidate_times(cudaStream_t stream) {
    const uint64_t lag = m_plan.get_level0_causal_delay();
    if (lag == 0) {
        return;
    }
    kernel_shift_candidate_times<<<256, 256, 0, stream>>>(
        raw(m_candidates_d), raw(m_counts_d), m_config.max_candidates, lag);
    gpu_utils::check_last_gpu_error("FDMTBoxcar candidate times failed");
}

void FDMTBoxcarCudaEngine::plane_counts(cudaStream_t stream) {
    if (m_plane_cap != 0 && m_bright_q == 0) {
        // kDropNew planes' shares: staged, compacted in plane order.
        const SizeType total = m_planes.size() * m_plane_cap;
        kernel_plane_compact<<<static_cast<unsigned>(std::min<SizeType>(
                                   (total + 255) / 256, 1024)),
                               256, 0, stream>>>(
            raw(m_plane_scratch_d), raw(m_plane_slots_d), m_planes.size(),
            m_plane_cap, raw(m_candidates_d));
    }
    // begin_result() zeroed the counters.
    const SizeType tasks = m_rows.size() * m_beams;
    const SizeType work  = std::max(tasks, m_config.max_candidates);
    const auto blocks =
        static_cast<unsigned>(std::min<SizeType>((work + 255) / 256, 1024));
    kernel_plane_counts<<<blocks, 256, 0, stream>>>(
        raw(m_rows_d), m_rows.size(), tasks, raw(m_per_dm_d),
        m_row_detected_d.size() > 0 ? raw(m_row_detected_d) : nullptr, dm_cap(),
        raw(m_candidates_d), raw(m_counts_d), m_config.max_candidates,
        raw(m_level_offset_d), raw(m_plane_counts_d));
    kernel_plane_counts_finish<<<1, 32, 0, stream>>>(raw(m_plane_counts_d),
                                                     m_plane_counts_d.size());
    gpu_utils::check_last_gpu_error("FDMTBoxcar plane counts failed");
}

void FDMTBoxcarCudaEngine::finish_keep(cudaStream_t stream) {
    if (m_bright_q == 0) {
        return;
    }
    const SizeType tasks   = m_rows.size() * m_beams;
    constexpr int kThreads = 256;
    const auto count_blocks =
        static_cast<unsigned>(std::min<SizeType>((tasks + 255) / 256, 1024));
    if (m_bright_split_filter != 0) {
        kernel_keep_compact_bands<<<count_blocks, 256, 0, stream>>>(
            raw(m_bright_d), raw(m_per_dm_d), raw(m_per_dm_wide_d), tasks,
            m_bright_q, m_bright_stride, raw(m_counts_d));
    }
    const SizeType nbuckets = m_plane_cap != 0 ? m_planes.size() : 1;
    const SizeType cap =
        m_plane_cap != 0 ? m_plane_cap : m_config.max_candidates;
    const auto group_blocks =
        static_cast<unsigned>((m_bright_groups + kThreads - 1) / kThreads);
    const auto bucket_blocks =
        static_cast<unsigned>((nbuckets + kThreads - 1) / kThreads);
    KeepSelect* sel = raw(m_bright_sel_d);
    kernel_keep_init<<<group_blocks, kThreads, 0, stream>>>(sel,
                                                            m_bright_groups);
    const auto task_grid = static_cast<unsigned>(m_bright_tasks_d.size());
    if (task_grid > 0) {
        kernel_keep_count<<<task_grid, kThreads, 0, stream>>>(
            raw(m_bright_d), raw(m_per_dm_d), m_rows.size(), m_beams,
            m_bright_stride, m_bright_step2_split, raw(m_bright_tasks_d), sel);
    }
    kernel_keep_resolve_all<<<bucket_blocks, kThreads, 0, stream>>>(
        sel, nbuckets, cap, m_bright_step2_split);
    if (task_grid > 0 && m_bright_select) {
        for (int d = 0; d < kKeepKeyBytes; ++d) {
            kernel_keep_hist<<<task_grid, kThreads, 0, stream>>>(
                raw(m_bright_d), raw(m_per_dm_d), raw(m_bright_rank_d),
                m_rows.size(), m_beams, m_bright_q, m_bright_stride,
                m_bright_step2_split, raw(m_bright_tasks_d), sel,
                raw(m_bright_hist_d), d);
            kernel_keep_pick<<<group_blocks, kThreads, 0, stream>>>(
                sel, raw(m_bright_hist_d), m_bright_groups, d);
        }
    }
    if (task_grid > 0) {
        kernel_keep_emit<<<task_grid, kThreads, 0, stream>>>(
            raw(m_bright_d), raw(m_per_dm_d), raw(m_bright_rank_d),
            raw(m_rows_d), raw(m_widths_d), m_rows.size(), m_beams, m_bright_q,
            m_bright_stride, m_bright_step2_split, m_config.use_trapezoid,
            raw(m_bright_tasks_d), sel, raw(m_candidates_d), raw(m_counts_d),
            raw(m_slots_d));
    }
    kernel_keep_finish<<<1, 1, 0, stream>>>(sel, m_bright_groups,
                                            raw(m_counts_d));
    gpu_utils::check_last_gpu_error("FDMTBoxcar keep-brightest failed");
}

void FDMTBoxcarCudaEngine::update_open_begin(cudaStream_t stream,
                                             bool skip_kernel) {
    gpu_utils::check_gpu_call(
        cudaMemsetAsync(raw(m_oldest_d), 0xFF, sizeof(uint64_t), stream));
    if (!skip_kernel &&
        m_config.peak_mode != PeakFindingMode::kAllAboveThreshold) {
        const SizeType tasks = m_rows.size() * m_beams;
        const auto blocks    = static_cast<unsigned>(
            std::min<SizeType>((tasks + 255) / 256, 1024));
        kernel_open_begin<<<blocks, 256, 0, stream>>>(
            raw(m_peaks_d), raw(m_open_d), tasks, m_peak_count,
            raw(m_oldest_d));
        gpu_utils::check_last_gpu_error("FDMTBoxcar frontier failed");
    }
    gpu_utils::check_gpu_call(cudaMemcpyAsync(m_oldest_h.data(),
                                              raw(m_oldest_d), sizeof(uint64_t),
                                              cudaMemcpyDeviceToHost, stream));
}

SizeType FDMTBoxcarCudaEngine::ring_needed() const noexcept {
    const uint64_t ns = m_plan.get_nsamps();
    return 1 + static_cast<SizeType>((search_latency() + ns - 1) / ns);
}

SizeType FDMTBoxcarCudaEngine::ring_size() const noexcept {
    // The kernels read two entries; older blocks share the catch-all.
    return std::min<SizeType>(ring_needed(), 2);
}

uint64_t FDMTBoxcarCudaEngine::noise_catch_all_begin() const noexcept {
    return m_noise_ring.catch_all_begin(m_position, m_plan.get_nsamps());
}

SizeType FDMTBoxcarCudaEngine::slot_count() const noexcept {
    // With the catch-all: one more, for the replaced front's tables kept
    // until the call completes (an evicted entry, the replaced front's two,
    // the catch-all and the newest entry's two).
    return (2 * ring_size()) + 2 + (ring_needed() > ring_size() ? 1 : 0);
}

SizeType FDMTBoxcarCudaEngine::table_floats() const noexcept {
    return m_rows.size() * m_filters;
}

cudaStream_t FDMTBoxcarCudaEngine::util_stream() {
    if (m_util_stream == nullptr) {
        gpu_utils::check_gpu_call(
            cudaStreamCreateWithFlags(&m_util_stream, cudaStreamNonBlocking),
            "FDMTBoxcar: utility stream creation failed");
    }
    return m_util_stream;
}

void FDMTBoxcarCudaEngine::rescore_open_peaks(Stream queue) {
    if (m_config.input_nbits == 32 ||
        m_config.peak_mode != PeakFindingMode::kContiguousPeakPerWidth) {
        return;
    }
    const SizeType count = m_peaks_d.size();
    if (count == 0) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_device);
    const auto s = static_cast<cudaStream_t>(queue.native);
    gpu_utils::ScopedDeviceWork work(m_work, s);
    kernel_sync_peak_snr<<<(count + 255) / 256, 256, 0, s>>>(
        raw(m_peaks_d), count, m_peak_count, m_rows.size(), m_filters,
        raw(m_integer_means), raw(m_scales_d), m_integer_unit);
    gpu_utils::check_last_gpu_error("FDMTBoxcar: peak S/N sync failed");
    work.mark();
}

void FDMTBoxcarCudaEngine::sync_peak_snr() {
    const gpu_utils::ScopedDevice dev(m_device);
    // Queued calls may still update the peaks: after them, before the next.
    m_work.wait();
    const SizeType count = m_peaks_d.size();
    if (count == 0) {
        return;
    }
    const cudaStream_t s = util_stream();
    kernel_sync_peak_snr<<<(count + 255) / 256, 256, 0, s>>>(
        raw(m_peaks_d), count, m_peak_count, m_rows.size(), m_filters,
        raw(m_integer_means), raw(m_scales_d), m_integer_unit);
    gpu_utils::check_last_gpu_error("FDMTBoxcar: peak S/N sync failed");
    gpu_utils::check_gpu_call(cudaStreamSynchronize(s),
                              "FDMTBoxcar: peak S/N sync failed");
}

SizeType FDMTBoxcarCudaEngine::slot_floats() const noexcept {
    return (m_config.input_nbits != 32 ? 4 : 2) * table_floats();
}

void FDMTBoxcarCudaEngine::reset_block_noise() {
    m_noise_ring.reset(m_kill_runs);
    m_block_tables      = {};
    m_prev_block_tables = {};
}

const float* FDMTBoxcarCudaEngine::slot_of(const NoiseTables* tables,
                                           cudaStream_t stream) {
    if (tables == nullptr) {
        return nullptr;
    }
    for (auto& slot : m_slots) {
        if (slot->id == tables->id) {
            return raw(slot->device);
        }
    }
    for (auto& slot : m_slots) {
        if (slot->id != 0 && m_noise_ring.references_table(slot->id)) {
            continue;
        }
        // The previous copy out of the pinned buffer has finished
        // before it is overwritten; the device buffer is rewritten only
        // after the kernels that read it (stream order, no host wait).
        if (slot->copy_pending) {
            gpu_utils::check_gpu_call(cudaEventSynchronize(slot->copied),
                                      "FDMTBoxcar: table copy failed");
        }
        const SizeType n = table_floats();
        std::copy_n(tables->thresh.data(), n, slot->host.data());
        std::copy_n(tables->inv_sigma.data(), n, slot->host.data() + n);
        if (m_config.input_nbits != 32) {
            // The integer cutoffs after them (8-byte aligned: 2n floats).
            std::memcpy(slot->host.data() + (2 * n),
                        tables->integer_thresh.data(), n * sizeof(uint64_t));
        }
        if (slot->release_pending) {
            gpu_utils::check_gpu_call(
                cudaStreamWaitEvent(stream, slot->released, 0),
                "FDMTBoxcar: stream wait failed");
        }
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(raw(slot->device), slot->host.data(),
                            slot_floats() * sizeof(float),
                            cudaMemcpyHostToDevice, stream),
            "FDMTBoxcar: table upload failed");
        gpu_utils::check_gpu_call(cudaEventRecord(slot->copied, stream),
                                  "FDMTBoxcar: event record failed");
        slot->copy_pending = true;
        slot->id           = tables->id;
        return raw(slot->device);
    }
    throw std::logic_error("FDMTBoxcar (" DMT_GPU_NAME "): no free table slot");
}

void FDMTBoxcarCudaEngine::commit_block_noise(cudaStream_t stream) {
    if (!m_noise_ring.enabled()) {
        return;
    }
    m_prev_block_tables = m_block_tables;
    m_noise_ring.commit(m_position, m_kill_runs);
    try {
        BlockTables bt;
        const SizeType n   = table_floats();
        const auto entries = m_noise_ring.entries();
        const SizeType off = entries.size() > 2 ? entries.size() - 2 : 0;
        bt.count           = static_cast<int>(entries.size() - off);
        bt.support         = raw(m_support_d);
        for (int e = 0; e < bt.count; ++e) {
            const auto& r     = entries[off + e];
            bt.first[e]       = r.first_sample;
            bt.transition[e]  = r.transition;
            const bool packed = m_config.input_nbits != 32;
            const auto ithr   = [&](const float* t) -> const uint64_t* {
                return packed && t != nullptr
                           ? reinterpret_cast<const uint64_t*>(t + (2 * n))
                           : nullptr;
            };
            const float* st = slot_of(r.steady.get(), stream);
            bt.thr[e][0]    = st;
            bt.inv[e][0]    = st != nullptr ? st + n : nullptr;
            bt.ithr[e][0]   = ithr(st);
            if (r.transition) {
                const float* tr = slot_of(r.transition_tables.get(), stream);
                bt.thr[e][1]    = tr;
                bt.inv[e][1]    = tr != nullptr ? tr + n : nullptr;
                bt.ithr[e][1]   = ithr(tr);
            }
        }
        m_block_tables = bt;
    } catch (...) {
        undo_commit();
        throw;
    }
}

void FDMTBoxcarCudaEngine::undo_commit() noexcept {
    if (!m_noise_ring.undo_commit()) {
        return;
    }
    m_block_tables = m_prev_block_tables;
}

void FDMTBoxcarCudaEngine::release_slots(cudaStream_t stream) {
    if (!m_noise_ring.enabled()) {
        return;
    }
    for (auto& slot : m_slots) {
        if (slot->id != 0) {
            gpu_utils::check_gpu_call(cudaEventRecord(slot->released, stream),
                                      "FDMTBoxcar: event record failed");
            slot->release_pending = true;
        }
    }
}

void FDMTBoxcarCudaEngine::validate_packed(SizeType size) const {
    const SizeType nbits = m_driver->packed_float_search()
                               ? m_driver->search_nbits()
                               : m_config.input_nbits;
    if (nbits == 32 || size != m_beams * m_plan.get_nchans() *
                                   bit_pack_utils::packed_row_bytes(
                                       m_plan.get_nsamps(), nbits)) {
        throw std::invalid_argument(
            "FDMTBoxcar: packed input size or bit depth mismatch");
    }
    if (m_position > UINT64_MAX - m_plan.get_nsamps()) {
        throw std::overflow_error("FDMTBoxcar: stream sample index overflow");
    }
}

void FDMTBoxcarCudaEngine::validate_input(SizeType size) const {
    if (size != m_beams * m_plan.get_nchans() * m_plan.get_nsamps()) {
        throw std::invalid_argument("FDMTBoxcar: wrong waterfall size");
    }
    if (m_position > UINT64_MAX - m_plan.get_nsamps()) {
        throw std::overflow_error("FDMTBoxcar: stream sample index overflow");
    }
}

void FDMTBoxcarCudaEngine::begin_result(SizeType samples, Stream queue) {
    const gpu_utils::ScopedDevice dev(m_device);
    const auto stream = static_cast<cudaStream_t>(queue.native);
    gpu_utils::check_gpu_call(
        cudaMemsetAsync(raw(m_counts_d), 0, sizeof(CandidateCounts), stream));
    gpu_utils::check_gpu_call(
        cudaMemsetAsync(raw(m_slots_d), 0, sizeof(uint64_t), stream));
    gpu_utils::check_gpu_call(cudaMemsetAsync(
        raw(m_per_dm_d), 0, m_per_dm_d.size() * sizeof(uint64_t), stream));
    if (m_per_dm_wide_d.size() > 0) {
        gpu_utils::check_gpu_call(
            cudaMemsetAsync(raw(m_per_dm_wide_d), 0,
                            m_per_dm_wide_d.size() * sizeof(uint64_t), stream));
    }
    if (m_row_detected_d.size() > 0) {
        gpu_utils::check_gpu_call(cudaMemsetAsync(
            raw(m_row_detected_d), 0,
            m_row_detected_d.size() * sizeof(uint64_t), stream));
    }
    gpu_utils::check_gpu_call(cudaMemsetAsync(
        raw(m_plane_counts_d), 0,
        m_plane_counts_d.size() * sizeof(CandidateCounts), stream));
    if (m_plane_slots_d.size() > 0) {
        gpu_utils::check_gpu_call(
            cudaMemsetAsync(raw(m_plane_slots_d), 0,
                            m_plane_slots_d.size() * sizeof(uint64_t), stream));
    }
    m_result_begin   = m_position;
    m_result_samples = samples;
}

CandidateDeviceResultView FDMTBoxcarCudaEngine::device_view() {
    const Device device{kGPUBackend, m_device};
    return {DeviceSpan<const RawCandidate>(raw(m_candidates_d),
                                           m_candidates_d.size(), device),
            DeviceSpan<const CandidateCounts>(raw(m_counts_d), 1, device),
            m_result_begin, m_result_samples,
            DeviceSpan<const CandidateCounts>(raw(m_plane_counts_d),
                                              m_plane_counts_d.size(), device)};
}

} // namespace dmt::algorithms::detail::fdmt_boxcar_cuda

namespace dmt::algorithms::detail {

std::unique_ptr<FDMTBoxcarEngine>
make_fdmt_boxcar_gpu(const plans::FDMTPlan& plan,
                     const BoxcarConfig& config,
                     const std::vector<plans::BoxcarPlanePlan>& planes,
                     const FDMTEngineConfig& cfg,
                     std::unique_ptr<BoxcarDriver> driver,
                     std::vector<std::pair<SizeType, SizeType>> kill_runs) {
    return std::make_unique<fdmt_boxcar_cuda::FDMTBoxcarCudaEngine>(
        plan, resolve_screen_mode(config, true), planes, cfg, std::move(driver),
        std::move(kill_runs));
}

} // namespace dmt::algorithms::detail
