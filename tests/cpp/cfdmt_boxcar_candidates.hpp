#pragma once

// Candidate lists of the CohFDMT boxcar searches, compared as sets.

#include <algorithm>
#include <span>
#include <tuple>
#include <vector>

#include "dmt/common/candidate.hpp"

namespace dmt::test::cfdmt_boxcar {

// A sorted copy, by (dm_idx, peak_sample, filter_idx, snr): the order of a
// result is unspecified, and the next call overwrites its candidates.
inline std::vector<RawCandidate> sorted(std::span<const RawCandidate> in) {
    std::vector<RawCandidate> c(in.begin(), in.end());
    std::ranges::sort(c, {}, [](const RawCandidate& x) {
        return std::tuple(x.dm_idx, x.peak_sample, x.filter_idx, x.snr);
    });
    return c;
}

// The same candidates in any order: row, DM, peak, width index and S/N equal.
inline bool same_candidates(std::span<const RawCandidate> a,
                            std::span<const RawCandidate> b) {
    return std::ranges::equal(
        sorted(a), sorted(b), [](const auto& x, const auto& y) {
            return x.dm_idx == y.dm_idx && x.dm == y.dm &&
                   x.peak_sample == y.peak_sample &&
                   x.filter_idx == y.filter_idx && x.snr == y.snr;
        });
}

} // namespace dmt::test::cfdmt_boxcar
