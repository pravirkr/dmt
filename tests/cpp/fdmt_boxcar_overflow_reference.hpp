#pragma once

// OverflowPolicy::kKeepBrightest reference: the result of one call from the
// full candidate set of an unlimited run (kDropNew without caps), shared by
// the CPU and GPU overflow tests.

#include <algorithm>
#include <cstdint>
#include <map>
#include <span>
#include <tuple>
#include <vector>

#include "fdmt_boxcar_reference.hpp"

namespace boxcar_test {

using Calls = std::vector<std::vector<RawCandidate>>;

// One row of the search: (beam, subband, DM).
inline auto row_key(const RawCandidate& c) {
    return std::make_tuple(c.beam_idx, c.subband_level, c.subband_idx,
                           c.flags & kCandidateFlagStaggered, c.dm_idx);
}

// The kKeepBrightest result of one call from its full candidate set.
inline std::vector<RawCandidate>
keep_brightest(const std::vector<RawCandidate>& all,
               SizeType per_row,
               SizeType global,
               CandidateCounts& counts) {
    std::map<decltype(row_key(all.front())), std::vector<RawCandidate>> rows;
    for (const auto& c : all) {
        rows[row_key(c)].push_back(c);
    }
    std::vector<RawCandidate> kept;
    counts                = {};
    counts.total_detected = all.size();
    for (auto& [key, v] : rows) {
        std::ranges::sort(v, brighter);
        const SizeType n = std::min<SizeType>(v.size(), per_row);
        counts.dropped_per_dm += v.size() - n;
        kept.insert(kept.end(), v.begin(), v.begin() + static_cast<long>(n));
    }
    std::ranges::sort(kept, brighter);
    if (kept.size() > global) {
        counts.dropped_global = kept.size() - global;
        kept.resize(global);
    }
    counts.emitted_count = kept.size();
    return kept;
}

// Soft-floor width-split selection on one group of candidates.
inline std::vector<RawCandidate>
select_by_width(const std::vector<RawCandidate>& v,
                SizeType max_boxcar,
                SizeType cap,
                uint64_t& dropped) {
    if (v.size() <= cap) {
        return v;
    }
    if (cap < 2) {
        auto sorted = v;
        std::ranges::sort(sorted, brighter);
        dropped += sorted.size() - cap;
        sorted.resize(cap);
        return sorted;
    }
    const auto limit = static_cast<uint64_t>(max_boxcar);
    std::vector<RawCandidate> narrow;
    std::vector<RawCandidate> wide;
    for (const auto& c : v) {
        const auto w = static_cast<uint64_t>(c.width);
        if (w * w <= limit) {
            narrow.push_back(c);
        } else {
            wide.push_back(c);
        }
    }
    std::ranges::sort(narrow, brighter);
    std::ranges::sort(wide, brighter);
    const SizeType avail_n = std::min<SizeType>(narrow.size(), cap);
    const SizeType avail_w = std::min<SizeType>(wide.size(), cap);
    const SizeType floor_n = (cap + 1) / 2;
    const SizeType keep_n = std::min(avail_n, std::max(floor_n, cap - avail_w));
    const SizeType keep_w = std::min(avail_w, cap - keep_n);
    dropped += (narrow.size() - keep_n) + (wide.size() - keep_w);
    std::vector<RawCandidate> out;
    out.reserve(keep_n + keep_w);
    out.insert(out.end(), narrow.begin(),
               narrow.begin() + static_cast<long>(keep_n));
    out.insert(out.end(), wide.begin(),
               wide.begin() + static_cast<long>(keep_w));
    return out;
}

// The kKeepBrightestByWidth result of one call from its full candidate set
// (Step-1 per-row split + Step-2 per-plane or global split).
inline std::vector<RawCandidate>
keep_brightest_by_width(const std::vector<RawCandidate>& all,
                        SizeType max_boxcar,
                        SizeType per_row,
                        SizeType global,
                        CandidateCounts& counts,
                        SizeType per_plane = 0) {
    std::map<decltype(row_key(all.front())), std::vector<RawCandidate>> rows;
    for (const auto& c : all) {
        rows[row_key(c)].push_back(c);
    }
    std::vector<RawCandidate> kept;
    counts                = {};
    counts.total_detected = all.size();
    for (auto& [key, v] : rows) {
        auto row_kept =
            select_by_width(v, max_boxcar, per_row, counts.dropped_per_dm);
        kept.insert(kept.end(), row_kept.begin(), row_kept.end());
    }
    if (per_plane > 0) {
        const auto pkey = [](const RawCandidate& c) {
            return std::make_tuple(c.subband_level, c.subband_idx,
                                   c.flags & kCandidateFlagStaggered);
        };
        std::map<decltype(pkey(all.front())), std::vector<RawCandidate>> planes;
        for (const auto& c : kept) {
            planes[pkey(c)].push_back(c);
        }
        std::vector<RawCandidate> plane_kept;
        for (auto& [key, pv] : planes) {
            auto pk = select_by_width(pv, max_boxcar, per_plane,
                                      counts.dropped_global);
            plane_kept.insert(plane_kept.end(), pk.begin(), pk.end());
        }
        kept = std::move(plane_kept);
    } else {
        kept = select_by_width(kept, max_boxcar, global, counts.dropped_global);
    }
    counts.emitted_count = kept.size();
    return kept;
}

// Appends one call's candidates, and its counters if `counts` is given.
inline void take_call(const CandidateResultView& r,
                      Calls& calls,
                      std::vector<CandidateCounts>* counts) {
    calls.emplace_back(r.candidates.begin(), r.candidates.end());
    if (counts != nullptr) {
        counts->push_back(static_cast<const CandidateCounts&>(r));
    }
}

// Every call's candidates (execute per block, then flush).
template <typename Search, typename Block>
Calls run_calls(Search& search,
                const std::vector<Block>& blocks,
                std::vector<CandidateCounts>* counts = nullptr) {
    Calls calls;
    for (const auto& block : blocks) {
        take_call(search.execute(std::span(block)), calls, counts);
    }
    take_call(search.flush(), calls, counts);
    return calls;
}

// As run_calls() with a per-call kill mask for each block.
inline Calls run_calls_masked(algorithms::FDMTBoxcar& search,
                              const std::vector<std::vector<float>>& blocks,
                              const std::vector<std::vector<uint8_t>>& masks,
                              std::vector<CandidateCounts>* counts = nullptr) {
    Calls calls;
    for (SizeType k = 0; k < blocks.size(); ++k) {
        take_call(search.execute(std::span(blocks[k]),
                                 std::span<const uint8_t>(masks[k])),
                  calls, counts);
    }
    take_call(search.flush(), calls, counts);
    return calls;
}

inline void check_same_counts(const CandidateCounts& got,
                              const CandidateCounts& want) {
    CHECK(got.total_detected == want.total_detected);
    CHECK(got.emitted_count == want.emitted_count);
    CHECK(got.dropped_per_dm == want.dropped_per_dm);
    CHECK(got.dropped_global == want.dropped_global);
}

// Call by call, bit-exact.
inline void compare_calls(const Calls& actual, const Calls& expected) {
    REQUIRE(actual.size() == expected.size());
    for (SizeType i = 0; i < actual.size(); ++i) {
        INFO("call " << i);
        compare_exact(actual[i], expected[i]);
    }
}

} // namespace boxcar_test
