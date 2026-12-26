#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/fdmt.hpp"
#include "dmt/algorithms/fdmt_boxcar.hpp"
#include "dmt/common/beam_state.hpp"
#include "dmt/common/candidate.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "test_helpers.hpp"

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

/// The time-major calls of check_time_major_batch() on host memory.
struct HostTimeMajorCalls {
    template <typename Out, typename Engine, typename... State>
    static std::vector<Out> one(Engine& eng,
                                const std::vector<uint8_t>& in,
                                SizeType arg,
                                SizeType elems,
                                State&... state) {
        std::vector<Out> out(elems);
        eng.execute_time_major(std::span<const uint8_t>(in), arg, out,
                               state...);
        return out;
    }
    template <typename Out, typename Engine>
    static std::vector<Out> batch(Engine& eng,
                                  const std::vector<uint8_t>& in,
                                  SizeType arg,
                                  SizeType elems,
                                  std::span<BeamState* const> states) {
        std::vector<Out> out(elems);
        eng.execute_batch_time_major(std::span<const uint8_t>(in), arg, out,
                                     states);
        return out;
    }
};

/// execute_batch_time_major() on three states equals execute_time_major() on
/// three engines, over two blocks and after a checkpoint. `arg` is the call's
/// nsamps (DDMT family) or nbits (FDMTFFT); out_elems(eng, state) the outputs
/// per beam of the next call.
template <typename Out, typename Calls, typename MakeEngine, typename OutElems>
void check_time_major_batch(const MakeEngine& make_eng,
                            const OutElems& out_elems,
                            SizeType nchans,
                            SizeType nsamps,
                            SizeType nbits,
                            SizeType arg) {
    constexpr SizeType kBeams = 3;
    auto shared               = make_eng();
    auto states               = shared.create_beam_states(kBeams);
    std::vector<decltype(make_eng())> solos;
    std::vector<BeamState*> ptrs;
    for (SizeType b = 0; b < kBeams; ++b) {
        solos.push_back(make_eng());
        ptrs.push_back(&states[b]);
    }
    const auto block = [&](uint32_t seed) {
        return random_packed(nsamps, nchans, nbits, seed).packed;
    };
    for (uint32_t blk = 0; blk < 2; ++blk) {
        std::vector<std::vector<uint8_t>> per_beam;
        std::vector<uint8_t> flat;
        for (SizeType b = 0; b < kBeams; ++b) {
            per_beam.push_back(
                block(8500 + (blk * 10) + static_cast<uint32_t>(b)));
            flat.insert(flat.end(), per_beam[b].begin(), per_beam[b].end());
        }
        const SizeType n = out_elems(shared, states[0]);
        const auto got =
            Calls::template batch<Out>(shared, flat, arg, kBeams * n, ptrs);
        for (SizeType b = 0; b < kBeams; ++b) {
            INFO("block " << blk << " beam " << b);
            REQUIRE(slice_beam(got, b, n) ==
                    Calls::template one<Out>(solos[b], per_beam[b], arg, n));
        }
    }
    const auto blob  = states[2].save();
    auto fresh       = make_eng();
    auto st2         = fresh.load_beam_state(blob);
    const auto next  = block(8599);
    const SizeType n = out_elems(fresh, st2);
    REQUIRE(Calls::template one<Out>(fresh, next, arg, n, st2) ==
            Calls::template one<Out>(solos[2], next, arg, n));
}

/// Three beams swapped through one engine on the skewed path (the smallest
/// budget that builds) equal three engines of their own: a float batch, a
/// packed block in another beam order, a checkpoint loaded into a new engine,
/// and a short tail.
inline void check_skewed_fdmt(const Exec& exec) {
    constexpr SizeType kChans = 128;
    constexpr SizeType kSamps = 1024;
    constexpr SizeType kTail  = 173;
    const plans::FDMTPlan plan(700.0F, 1500.0F, kChans, kSamps, 1.0e-4F, 512, 0,
                               1, "valid");
    const auto est =
        algorithms::FDMT::estimate_minimum_memory(plan, true, exec);
    INFO(est.selected_path);
    REQUIRE(est.selected_path.find("skewed") != std::string::npos);
    const auto make = [&] {
        return algorithms::FDMT(plan, true, exec, 1, algorithms::kFDMTAutoFuse,
                                true, 0, est.max_memory_bytes);
    };
    const SizeType dsz = plan.get_dmt_size();
    const SizeType wsz = kChans * kSamps;
    // Codes 0..7: every sum is exact in float.
    const auto codes = [&](uint32_t seed) {
        auto v = random_packed(kChans, kSamps, 8, seed).packed;
        for (auto& x : v) {
            x &= 7U;
        }
        return v;
    };

    auto shared = make();
    auto states = shared.create_beam_states(3);
    std::vector<algorithms::FDMT> solos;
    for (int b = 0; b < 3; ++b) {
        solos.push_back(make());
    }
    std::vector<float> got(dsz);
    std::vector<float> want(dsz);

    std::vector<float> batch;
    for (uint32_t b = 0; b < 3; ++b) {
        const auto c = codes(7100 + b);
        batch.insert(batch.end(), c.begin(), c.end());
    }
    std::vector<float> all(3 * dsz);
    std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
    shared.execute_batch(batch, all, ptrs);
    for (SizeType b = 0; b < 3; ++b) {
        solos[b].execute(slice_beam(batch, b, wsz), want);
        REQUIRE(slice_beam(all, b, dsz) == want);
    }
    for (const SizeType b : {SizeType{2}, SizeType{0}, SizeType{1}}) {
        const auto c = codes(7110 + static_cast<uint32_t>(b));
        shared.execute(std::span<const uint8_t>(c), 8, got, states[b]);
        solos[b].execute(std::span<const uint8_t>(c), 8, want);
        REQUIRE(got == want);
    }
    auto fresh = make();
    states[1]  = fresh.load_beam_state(states[1].save());
    for (SizeType b = 0; b < 3; ++b) {
        auto& eng    = b == 1 ? fresh : shared;
        const auto c = codes(7120 + static_cast<uint32_t>(b));
        const std::vector<float> wf(c.begin(), c.end());
        eng.execute(wf, got, states[b]);
        solos[b].execute(wf, want);
        REQUIRE(got == want);
        const auto t = codes(7130 + static_cast<uint32_t>(b));
        eng.execute_tail(std::span<const uint8_t>(t), 8, kTail, got, states[b]);
        solos[b].execute_tail(std::span<const uint8_t>(t), 8, kTail, want);
        for (SizeType r = 0; r < dsz / kSamps; ++r) {
            REQUIRE(std::equal(
                want.begin() + static_cast<std::ptrdiff_t>(r * kSamps),
                want.begin() +
                    static_cast<std::ptrdiff_t>((r * kSamps) + kTail),
                got.begin() + static_cast<std::ptrdiff_t>(r * kSamps)));
        }
        REQUIRE(states[b].ended());
    }
}

/// The same for a subband FDMTBoxcar search with a search latency (the
/// skewed CPU path; the windowed top on a GPU), ending in drain(tail).
inline void check_skewed_boxcar(const Exec& exec) {
    constexpr SizeType kChans = 64;
    constexpr SizeType kSamps = 1024;
    constexpr SizeType kTail  = 173;
    const plans::FDMTPlan plan(1100.0F, 1500.0F, kChans, kSamps, 0.001F, 1200,
                               0, 1, "valid", 1);
    BoxcarConfig cfg;
    cfg.max_boxcar       = 16;
    cfg.detect_thresh    = 5.0F;
    cfg.max_candidates   = SizeType{1} << 20;
    cfg.max_cands_per_dm = 0;
    const auto est =
        algorithms::FDMTBoxcar::estimate_minimum_memory(plan, cfg, true, exec);
    INFO(est.selected_path);
    REQUIRE(est.selected_path.find("skewed") != std::string::npos);
    REQUIRE(est.search_latency > 0);
    const auto make = [&] {
        return algorithms::FDMTBoxcar(plan, cfg, true, exec, 1,
                                      algorithms::kFDMTAutoFuse, 0,
                                      est.max_memory_bytes);
    };
    const auto block = [&](uint32_t seed) {
        auto wf = make_noise(kChans * kSamps, seed);
        algorithms::add_frb_track(wf, plan, 5 + (seed % 10), 3.0F, 100, 4);
        return wf;
    };
    const auto same = [&](std::span<const RawCandidate> a,
                          std::span<const RawCandidate> b) {
        return same_candidates(a, b, exec.backend != Backend::kCPU);
    };

    auto shared = make();
    auto states = shared.create_beam_states(3);
    std::vector<algorithms::FDMTBoxcar> solos;
    for (int b = 0; b < 3; ++b) {
        solos.push_back(make());
    }
    SizeType found = 0;
    std::vector<float> batch;
    for (uint32_t b = 0; b < 3; ++b) {
        const auto wf = block(7200 + b);
        batch.insert(batch.end(), wf.begin(), wf.end());
    }
    std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
    shared.execute_batch(batch, ptrs);
    for (SizeType b = 0; b < 3; ++b) {
        const auto want =
            solos[b].execute(slice_beam(batch, b, kChans * kSamps));
        REQUIRE(same(states[b].result()->candidates, want.candidates));
        found += want.candidates.size();
    }
    for (const SizeType b : {SizeType{2}, SizeType{0}, SizeType{1}}) {
        const auto wf   = block(7210 + static_cast<uint32_t>(b));
        const auto got  = shared.execute(wf, states[b]);
        const auto want = solos[b].execute(wf);
        REQUIRE(same(got.candidates, want.candidates));
        found += want.candidates.size();
    }
    auto fresh = make();
    states[1]  = fresh.load_beam_state(states[1].save());
    for (SizeType b = 0; b < 3; ++b) {
        auto& eng     = b == 1 ? fresh : shared;
        const auto wf = block(7220 + static_cast<uint32_t>(b));
        {
            const auto got  = eng.execute(wf, states[b]);
            const auto want = solos[b].execute(wf);
            REQUIRE(same(got.candidates, want.candidates));
            found += want.candidates.size();
        }
        const auto tail = block(7230 + static_cast<uint32_t>(b));
        const auto got  = eng.drain(tail, kTail, states[b]);
        const auto want = solos[b].drain(tail, kTail);
        REQUIRE(same(got.candidates, want.candidates));
        found += want.candidates.size();
        REQUIRE(states[b].ended());
    }
    REQUIRE(found > 20);
}

} // namespace dmt::test::beam_state_cases
