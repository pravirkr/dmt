#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <tuple>
#include <vector>

#include "dmt/common/candidate.hpp"
#include "dmt/common/types.hpp"

namespace dmt::test::beam_state_cases {

inline std::vector<float> make_noise(SizeType n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

/// Rewrites the trailing checksum of an edited checkpoint, so that a test
/// reaches the check behind it.
inline void reseal(std::vector<std::byte>& blob) {
    std::uint64_t h       = 0xcbf29ce484222325ULL;
    const SizeType body   = blob.size() - sizeof(h);
    const auto word_bytes = static_cast<SizeType>(sizeof(std::uint64_t));
    for (SizeType off = 0; off < body; off += word_bytes) {
        std::uint64_t w = 0;
        std::memcpy(&w, blob.data() + off, std::min(word_bytes, body - off));
        h = (h ^ w) * 0x100000001b3ULL;
        h ^= h >> 32U;
    }
    std::memcpy(blob.data() + body, &h, sizeof(h));
}

template <typename T>
inline std::vector<T>
slice_beam(const std::vector<T>& all, SizeType beam, SizeType beam_elems) {
    return {all.begin() + static_cast<std::ptrdiff_t>(beam * beam_elems),
            all.begin() + static_cast<std::ptrdiff_t>((beam + 1) * beam_elems)};
}

inline bool same_candidates(std::span<const RawCandidate> a_in,
                            std::span<const RawCandidate> b_in,
                            bool sort_first = false) {
    if (a_in.size() != b_in.size()) {
        return false;
    }
    auto equal_pair = [](const RawCandidate& x, const RawCandidate& y) {
        return x.peak_sample == y.peak_sample &&
               x.begin_sample == y.begin_sample &&
               x.end_sample == y.end_sample && x.dm_idx == y.dm_idx &&
               x.filter_idx == y.filter_idx && x.width == y.width &&
               x.beam_idx == y.beam_idx && x.subband_level == y.subband_level &&
               x.subband_idx == y.subband_idx && x.flags == y.flags &&
               std::memcmp(&x.snr, &y.snr, sizeof(float)) == 0;
    };
    if (!sort_first) {
        for (SizeType i = 0; i < a_in.size(); ++i) {
            if (!equal_pair(a_in[i], b_in[i])) {
                return false;
            }
        }
        return true;
    }
    std::vector<RawCandidate> a(a_in.begin(), a_in.end());
    std::vector<RawCandidate> b(b_in.begin(), b_in.end());
    auto cmp = [](const RawCandidate& x, const RawCandidate& y) {
        return std::tie(x.beam_idx, x.subband_level, x.subband_idx, x.dm_idx,
                        x.filter_idx, x.peak_sample, x.begin_sample,
                        x.end_sample, x.flags) <
               std::tie(y.beam_idx, y.subband_level, y.subband_idx, y.dm_idx,
                        y.filter_idx, y.peak_sample, y.begin_sample,
                        y.end_sample, y.flags);
    };
    std::sort(a.begin(), a.end(), cmp);
    std::sort(b.begin(), b.end(), cmp);
    for (SizeType i = 0; i < a.size(); ++i) {
        if (!equal_pair(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

} // namespace dmt::test::beam_state_cases
