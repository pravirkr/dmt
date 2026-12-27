#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "dmt/dmt.hpp"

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

/// Candidates in emitted order on the CPU, sorted first on a GPU, where the
/// order within a call is free.
inline bool same_candidates(const Exec& exec,
                            std::span<const RawCandidate> a,
                            std::span<const RawCandidate> b) {
    return same_candidates(a, b, exec.backend != Backend::kCPU);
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
        return same_candidates(exec, a, b);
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

/// `nbeams` random packed blocks: one per beam (seeds seed, seed + 1, ...) and
/// the same end to end.
inline std::pair<std::vector<std::vector<uint8_t>>, std::vector<uint8_t>>
pack_batches(SizeType nbeams,
             SizeType nchans,
             SizeType nsamps,
             SizeType nbits,
             uint32_t seed) {
    std::vector<std::vector<uint8_t>> per_beam(nbeams);
    std::vector<uint8_t> flat;
    for (SizeType b = 0; b < nbeams; ++b) {
        per_beam[b] = random_packed(nchans, nsamps, nbits, seed + b).packed;
        flat.insert(flat.end(), per_beam[b].begin(), per_beam[b].end());
    }
    return std::pair{std::move(per_beam), std::move(flat)};
}

/// 4-bit SDMT and 16-bit DDMT: a packed batch over three beam states, and a
/// checkpoint loaded into a new engine, equal three engines of their own.
inline void check_packed_ddmt(const Exec& exec, uint32_t seed) {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;
    constexpr SizeType kBeams  = 3;
    auto run_ddmt_packed       = [&](auto make_eng, SizeType nbits) {
        const plans::DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F,
                                   4.0F, 0.0F, nbits);
        const SizeType ndm = plan.get_dm_arr().size();
        auto shared        = make_eng(plan);
        auto states        = shared.create_beam_states(kBeams);
        std::vector<decltype(make_eng(plan))> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.push_back(make_eng(plan));
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        for (uint32_t blk = 0; blk < 2; ++blk) {
            auto [per_beam, flat] = pack_batches(kBeams, kNchans, kNsamps,
                                                 nbits, seed + (blk * 10));
            const SizeType nout = shared.get_output_nsamps(states[0], kNsamps);
            std::vector<int32_t> got(kBeams * ndm * nout, 0);
            shared.execute_batch(std::span<const uint8_t>(flat), kNsamps, got,
                                 ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                std::vector<int32_t> ref(ndm * nout, 0);
                solos[b].execute(std::span<const uint8_t>(per_beam[b]), kNsamps,
                                 ref);
                REQUIRE(slice_beam(got, b, ndm * nout) == ref);
            }
        }
        const auto blob = states[1].save();
        auto fresh      = make_eng(plan);
        auto st1        = fresh.load_beam_state(blob);
        auto next = random_packed(kNchans, kNsamps, nbits, seed + 99).packed;
        const SizeType nout = fresh.get_output_nsamps(st1, kNsamps);
        std::vector<int32_t> got(ndm * nout, 0), ref(ndm * nout, 0);
        fresh.execute(std::span<const uint8_t>(next), kNsamps, got, st1);
        solos[1].execute(std::span<const uint8_t>(next), kNsamps, ref);
        REQUIRE(got == ref);
    };
    run_ddmt_packed(
        [&](const plans::DDMTPlan& p) { return algorithms::SDMT(p, exec, 1); },
        4);
    run_ddmt_packed(
        [&](const plans::DDMTPlan& p) { return algorithms::DDMT(p, exec, 1); },
        16);
}

/// The same for 4-bit FDMT and 4- and 16-bit FDMTFFT. `after_reload(plan,
/// fresh, state, solo)` then continues the reloaded stream.
template <typename AfterReload>
void check_packed_fdmt(const Exec& exec,
                       uint32_t seed,
                       const AfterReload& after_reload) {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;
    constexpr SizeType kBeams  = 3;
    const plans::FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0,
                               1, "valid");
    const SizeType dsz   = plan.get_dmt_size();
    auto run_fdmt_packed = [&](auto make_eng, SizeType nbits) {
        auto shared = make_eng();
        auto states = shared.create_beam_states(kBeams);
        std::vector<decltype(make_eng())> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.push_back(make_eng());
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        for (uint32_t blk = 0; blk < 2; ++blk) {
            auto [per_beam, flat] = pack_batches(kBeams, kNchans, kNsamps,
                                                 nbits, seed + (blk * 10));
            std::vector<float> got(kBeams * dsz, 0.0F);
            shared.execute_batch(std::span<const uint8_t>(flat), nbits, got,
                                 ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                std::vector<float> ref(dsz, 0.0F);
                solos[b].execute(std::span<const uint8_t>(per_beam[b]), nbits,
                                 ref);
                REQUIRE(slice_beam(got, b, dsz) == ref);
            }
        }
        const auto blob = states[2].save();
        auto fresh      = make_eng();
        auto st2        = fresh.load_beam_state(blob);
        auto next = random_packed(kNchans, kNsamps, nbits, seed + 99).packed;
        std::vector<float> got(dsz, 0.0F), ref(dsz, 0.0F);
        fresh.execute(std::span<const uint8_t>(next), nbits, got, st2);
        solos[2].execute(std::span<const uint8_t>(next), nbits, ref);
        REQUIRE(got == ref);
        after_reload(plan, fresh, st2, solos[2]);
    };
    run_fdmt_packed([&] { return algorithms::FDMT(plan, true, exec, 1); }, 4);
    run_fdmt_packed(
        [&] { return algorithms::FDMTFFT(plan, true, exec, 1, true); }, 4);
    run_fdmt_packed(
        [&] { return algorithms::FDMTFFT(plan, true, exec, 1, true); }, 16);
}

/// The same for 4-bit DDMTFFT.
inline void check_packed_ddmt_fft(const Exec& exec, uint32_t seed) {
    constexpr SizeType kNsamps = 256;
    constexpr SizeType kBeams  = 3;
    const plans::DDMTPlan plan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F, 0.0F,
                               4);
    const SizeType ndm = plan.get_dm_arr().size();
    algorithms::DDMTFFT shared(plan, exec, 1);
    auto states = shared.create_beam_states(kBeams);
    std::vector<algorithms::DDMTFFT> solos;
    for (SizeType b = 0; b < kBeams; ++b) {
        solos.emplace_back(plan, exec, 1);
    }
    std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
    for (uint32_t blk = 0; blk < 2; ++blk) {
        auto [per_beam, flat] =
            pack_batches(kBeams, 16, kNsamps, 4, seed + (blk * 10));
        const SizeType nout = shared.get_output_nsamps(states[0], kNsamps);
        std::vector<float> got(kBeams * ndm * nout, 0.0F);
        shared.execute_batch(std::span<const uint8_t>(flat), kNsamps, got,
                             ptrs);
        for (SizeType b = 0; b < kBeams; ++b) {
            std::vector<float> ref(ndm * nout, 0.0F);
            solos[b].execute(std::span<const uint8_t>(per_beam[b]), kNsamps,
                             ref);
            REQUIRE(slice_beam(got, b, ndm * nout) == ref);
        }
    }
    const auto blob = states[0].save();
    algorithms::DDMTFFT fresh(plan, exec, 1);
    auto st0            = fresh.load_beam_state(blob);
    auto next           = random_packed(16, kNsamps, 4, seed + 99).packed;
    const SizeType nout = fresh.get_output_nsamps(st0, kNsamps);
    std::vector<float> got(ndm * nout, 0.0F), ref(ndm * nout, 0.0F);
    fresh.execute(std::span<const uint8_t>(next), kNsamps, got, st0);
    solos[0].execute(std::span<const uint8_t>(next), kNsamps, ref);
    REQUIRE(got == ref);
}

/// The same for the candidates of a 4-bit FDMTFFTBoxcar search, ending in a
/// drain.
inline void check_packed_fdmt_fft_boxcar(const Exec& exec, uint32_t seed) {
    constexpr SizeType kBeams = 3;
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 16, 512, 1e-3F, 32, 0, 1,
                               "valid");
    BoxcarConfig cfg{};
    cfg.max_boxcar    = 16;
    cfg.detect_thresh = 5.0F;
    cfg.input_nbits   = 4;
    cfg.input_mean    = 7.0F;
    cfg.noise_sigma   = 2.0F;
    algorithms::FDMTFFTBoxcar shared(plan, cfg, true, exec, 1, true);
    auto states = shared.create_beam_states(kBeams);
    std::vector<algorithms::FDMTFFTBoxcar> solos;
    for (SizeType b = 0; b < kBeams; ++b) {
        solos.emplace_back(plan, cfg, true, exec, 1, true);
    }
    std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
    auto make_burst_packed = [&](uint32_t noise_seed, SizeType dm) {
        auto wf = make_noise(16 * 512, noise_seed);
        for (float& v : wf) {
            v *= cfg.noise_sigma;
        }
        algorithms::add_frb_track(wf, plan, dm, 3.0F * cfg.noise_sigma, 180, 4);
        std::vector<uint32_t> codes(wf.size());
        for (SizeType i = 0; i < wf.size(); ++i) {
            codes[i] = static_cast<uint32_t>(
                std::clamp(std::round(cfg.input_mean + wf[i]), 0.0F, 15.0F));
        }
        return pack_rows(codes, 16, 512, 4);
    };
    for (uint32_t blk = 0; blk < 2; ++blk) {
        std::vector<std::vector<uint8_t>> per_beam(kBeams);
        std::vector<uint8_t> flat;
        for (SizeType b = 0; b < kBeams; ++b) {
            per_beam[b] = make_burst_packed(seed + (blk * 10) + b, 4 + (b * 4));
            flat.insert(flat.end(), per_beam[b].begin(), per_beam[b].end());
        }
        shared.execute_batch(std::span<const uint8_t>(flat), ptrs);
        for (SizeType b = 0; b < kBeams; ++b) {
            const auto ref =
                solos[b].execute(std::span<const uint8_t>(per_beam[b]));
            REQUIRE(!ref.candidates.empty());
            REQUIRE(same_candidates(exec, states[b].result()->candidates,
                                    ref.candidates));
        }
    }
    const auto blob = states[1].save();
    algorithms::FDMTFFTBoxcar fresh(plan, cfg, true, exec, 1, true);
    auto st1       = fresh.load_beam_state(blob);
    const auto nxt = make_burst_packed(seed + 99, 8);
    const auto g1  = fresh.execute(std::span<const uint8_t>(nxt), st1);
    const auto r1  = solos[1].execute(std::span<const uint8_t>(nxt));
    REQUIRE(same_candidates(exec, g1.candidates, r1.candidates));
    REQUIRE(same_candidates(exec, fresh.drain(st1).candidates,
                            solos[1].drain().candidates));
}

/// check_time_major_batch() for DDMT, SDMT, DDMTFFT and FDMTFFT.
template <typename Calls> void check_time_major_batches(const Exec& exec) {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;
    const plans::DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F,
                               0.0F, 8);
    const plans::DDMTPlan plan4(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F, 0.0F,
                                4);
    const plans::FDMTPlan fplan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64,
                                0, 1, "valid");
    const auto ddmt_elems = [&](const auto& eng, const BeamState& st) {
        return eng.get_plan().get_dm_arr().size() *
               eng.get_output_nsamps(st, kNsamps);
    };
    check_time_major_batch<int32_t, Calls>(
        [&] { return algorithms::DDMT(plan, exec, 1); }, ddmt_elems, kNchans,
        kNsamps, 8, kNsamps);
    check_time_major_batch<int32_t, Calls>(
        [&] { return algorithms::SDMT(plan, exec, 1); }, ddmt_elems, kNchans,
        kNsamps, 8, kNsamps);
    check_time_major_batch<float, Calls>(
        [&] { return algorithms::DDMTFFT(plan4, exec, 1); }, ddmt_elems, 16,
        kNsamps, 4, kNsamps);
    for (const SizeType nbits : {SizeType{4}, SizeType{16}}) {
        check_time_major_batch<float, Calls>(
            [&] { return algorithms::FDMTFFT(fplan, true, exec, 1, true); },
            [&](const auto&, const auto&) { return fplan.get_dmt_size(); },
            kNchans, kNsamps, nbits, nbits);
    }
}

/// check_packed_fdmt_fft_boxcar() for float FDMTBoxcar input and two subband
/// levels.
inline void check_subband_boxcar(const Exec& exec, uint32_t seed) {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kBeams  = 3;
    const plans::FDMTPlan plan(1200.0F, 1500.0F, kNchans, 512, 1e-3F, 64, 0, 1,
                               "valid", 2);
    BoxcarConfig cfg{};
    cfg.max_boxcar    = 16;
    cfg.detect_thresh = 5.5F;
    algorithms::FDMTBoxcar shared(plan, cfg, true, exec, 1);
    auto states = shared.create_beam_states(kBeams);
    std::vector<algorithms::FDMTBoxcar> solos;
    for (SizeType b = 0; b < kBeams; ++b) {
        solos.emplace_back(plan, cfg, true, exec, 1);
    }
    std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
    for (uint32_t blk = 0; blk < 2; ++blk) {
        auto wf = make_noise(kBeams * kNchans * 512, seed + blk);
        for (SizeType b = 0; b < kBeams; ++b) {
            auto sl = slice_beam(wf, b, kNchans * 512);
            algorithms::add_frb_track(sl, plan, 6 + (b * 5), 3.0F, 160, 4);
            std::copy(sl.begin(), sl.end(),
                      wf.begin() +
                          static_cast<std::ptrdiff_t>(b * kNchans * 512));
        }
        shared.execute_batch(wf, ptrs);
        for (SizeType b = 0; b < kBeams; ++b) {
            const auto ref = solos[b].execute(slice_beam(wf, b, kNchans * 512));
            REQUIRE(!ref.candidates.empty());
            REQUIRE(same_candidates(exec, states[b].result()->candidates,
                                    ref.candidates));
        }
    }
    const auto blob = states[1].save();
    algorithms::FDMTBoxcar fresh(plan, cfg, true, exec, 1);
    auto st1       = fresh.load_beam_state(blob);
    const auto nxt = make_noise(kNchans * 512, seed + 99);
    const auto g1  = fresh.execute(nxt, st1);
    const auto r1  = solos[1].execute(nxt);
    REQUIRE(same_candidates(exec, g1.candidates, r1.candidates));
    REQUIRE(same_candidates(exec, fresh.drain(st1).candidates,
                            solos[1].drain().candidates));
}

/// A packed FDMTBoxcar search whose second block brings a kill mask, with a
/// pulse across the block edge: a batch over three states of each storage
/// equals engines of their own. At 8 bits also a masked state saved
/// mid-pulse and loaded into a new engine.
inline void check_mask_change(const Exec& exec,
                              uint32_t seed,
                              std::initializer_list<BeamStorage> storages) {
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 32, 512, 1e-3F, 64, 0, 1,
                               "valid");
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 512;
    constexpr SizeType kBeams  = 3;

    for (const SizeType nbits : {SizeType{4}, SizeType{8}}) {
        const float mean  = (nbits == 4) ? 7.0F : 100.0F;
        const float sigma = (nbits == 4) ? 2.0F : 8.0F;
        const auto top    = static_cast<float>(max_sample_value(nbits));

        BoxcarConfig cfg{};
        cfg.max_boxcar     = 16;
        cfg.wtsp           = 1.5F;
        cfg.detect_thresh  = 5.0F;
        cfg.input_nbits    = nbits;
        cfg.input_mean     = mean;
        cfg.noise_sigma    = sigma;
        cfg.per_call_masks = false;

        std::vector<std::vector<uint8_t>> b0_beams(kBeams), b1_beams(kBeams);
        std::vector<uint8_t> b0_all, b1_all;
        for (SizeType b = 0; b < kBeams; ++b) {
            auto n0 = make_noise(kNchans * kNsamps, seed + b);
            auto n1 = make_noise(kNchans * kNsamps, seed + 100 + b);
            for (float& v : n0) {
                v *= sigma;
            }
            for (float& v : n1) {
                v *= sigma;
            }
            for (SizeType c = 0; c < kNchans; ++c) {
                for (SizeType t = 508; t < kNsamps; ++t) {
                    n0[(c * kNsamps) + t] += 2.5F * sigma;
                }
                for (SizeType t = 0; t < 2; ++t) {
                    n1[(c * kNsamps) + t] += 1.5F * sigma;
                }
            }
            auto quant = [&](const std::vector<float>& f) {
                std::vector<uint32_t> codes(f.size());
                for (SizeType i = 0; i < f.size(); ++i) {
                    codes[i] = static_cast<uint32_t>(
                        std::clamp(std::round(mean + f[i]), 0.0F, top));
                }
                return pack_rows(codes, kNchans, kNsamps, nbits);
            };
            b0_beams[b] = quant(n0);
            b1_beams[b] = quant(n1);
            b0_all.insert(b0_all.end(), b0_beams[b].begin(), b0_beams[b].end());
            b1_all.insert(b1_all.end(), b1_beams[b].begin(), b1_beams[b].end());
        }
        std::vector<uint8_t> masks(kBeams * kNchans, 1);
        for (SizeType b = 0; b < kBeams; ++b) {
            masks[(b * kNchans) + b] = 0;
        }

        std::vector<std::vector<RawCandidate>> ref_all(kBeams);
        for (SizeType b = 0; b < kBeams; ++b) {
            algorithms::FDMTBoxcar solo(plan, cfg, true, exec, 1);
            // A result view lasts until the next call: copy each one.
            const auto keep = [&](const CandidateResultView& r) {
                ref_all[b].insert(ref_all[b].end(), r.candidates.begin(),
                                  r.candidates.end());
            };
            keep(solo.execute(std::span<const uint8_t>(b0_beams[b])));
            keep(solo.execute(std::span<const uint8_t>(b1_beams[b]),
                              std::span<const uint8_t>(
                                  masks.data() + (b * kNchans), kNchans)));
            keep(solo.drain());
        }

        for (const BeamStorage storage : storages) {
            algorithms::FDMTBoxcar shared(plan, cfg, true, exec, 1);
            auto states = shared.create_beam_states(kBeams, storage);
            std::vector<BeamState*> ptrs;
            for (auto& s : states) {
                ptrs.push_back(&s);
            }
            std::vector<std::vector<RawCandidate>> got_all(kBeams);
            shared.execute_batch(std::span<const uint8_t>(b0_all), ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                const auto& c = states[b].result()->candidates;
                got_all[b].insert(got_all[b].end(), c.begin(), c.end());
            }
            shared.execute_batch(std::span<const uint8_t>(b1_all), ptrs, masks);
            for (SizeType b = 0; b < kBeams; ++b) {
                const auto& c = states[b].result()->candidates;
                got_all[b].insert(got_all[b].end(), c.begin(), c.end());
                auto rd = shared.drain(states[b]);
                got_all[b].insert(got_all[b].end(), rd.candidates.begin(),
                                  rd.candidates.end());
                REQUIRE(!ref_all[b].empty());
                REQUIRE(same_candidates(exec, got_all[b], ref_all[b]));
            }

            // Save masked packed state mid-pulse, load into fresh engine
            if (nbits == 8) {
                std::vector<uint8_t> half_mask(kNchans, 1);
                for (SizeType c = kNchans / 2; c < kNchans; ++c) {
                    half_mask[c] = 0;
                }
                algorithms::FDMTBoxcar eng_ref(plan, cfg, true, exec, 1);
                auto st_ref = eng_ref.create_beam_state(storage);
                std::vector<RawCandidate> ref_r;
                auto app = [](std::vector<RawCandidate>& dst,
                              CandidateResultView v) {
                    dst.insert(dst.end(), v.candidates.begin(),
                               v.candidates.end());
                };
                app(ref_r,
                    eng_ref.execute(std::span<const uint8_t>(b0_beams[0]),
                                    st_ref, half_mask));
                app(ref_r,
                    eng_ref.execute(std::span<const uint8_t>(b1_beams[0]),
                                    st_ref, half_mask));
                app(ref_r, eng_ref.drain(st_ref));

                algorithms::FDMTBoxcar eng_a(plan, cfg, true, exec, 1);
                auto st_a = eng_a.create_beam_state(storage);
                std::vector<RawCandidate> got_r;
                app(got_r, eng_a.execute(std::span<const uint8_t>(b0_beams[0]),
                                         st_a, half_mask));
                const auto blob = st_a.save();

                algorithms::FDMTBoxcar eng_b(plan, cfg, true, exec, 1);
                auto st_b = eng_b.load_beam_state(blob, storage);
                app(got_r, eng_b.execute(std::span<const uint8_t>(b1_beams[0]),
                                         st_b, half_mask));
                app(got_r, eng_b.drain(st_b));
                REQUIRE(!ref_r.empty());
                REQUIRE(same_candidates(exec, got_r, ref_r));
            }
        }
    }
}

/// A block of wide samples, then one of narrow zeros: the second output, which
/// still holds history of the first block, is within the integer tree's
/// rounding of a float reference.
inline void check_mixed_width_narrowing(const Exec& exec) {
    const SizeType nchans = 32;
    const SizeType nsamps = 256;
    const float bound     = (0.5F * static_cast<float>(nchans)) + 1.0F;
    for (const float chan_dm : {0.0F, 20.0F}) {
        const plans::FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 1e-3F, 64,
                                   0, 1, "valid", 0, chan_dm);
        const SizeType dsz = plan.get_dmt_size();
        for (const SizeType fuse : {SizeType{0}, algorithms::kFDMTAutoFuse}) {
            for (const bool int_tree : {true, false}) {
                DYNAMIC_SECTION("chan_dm=" << chan_dm << " fuse=" << fuse
                                           << " int_tree=" << int_tree) {
                    algorithms::FDMT eng(plan, true, exec, 1, fuse, int_tree);
                    algorithms::FDMT ref(plan, true, exec, 1, 0, false);
                    std::vector<float> got(dsz), want(dsz);
                    const auto check_bound = [&]() {
                        for (SizeType i = 0; i < dsz; ++i) {
                            INFO("i=" << i << " got=" << got[i]
                                      << " want=" << want[i]);
                            REQUIRE(std::abs(got[i] - want[i]) <= bound);
                        }
                    };
                    const std::vector<float> wf_f0(nchans * nsamps, 0.0F);
                    const std::vector<uint8_t> wf_u8_0(nchans * nsamps, 0);

                    // 1. 8-bit 200, then 1-bit 0
                    eng.reset_history();
                    ref.reset_history();
                    const std::vector<uint8_t> wf_u8_200(nchans * nsamps, 200);
                    const std::vector<float> wf_f_200(nchans * nsamps, 200.0F);
                    const std::vector<uint8_t> wf_u1_0(
                        nchans * packed_row_bytes(nsamps, 1), 0);
                    eng.execute(std::span<const uint8_t>(wf_u8_200), 8, got);
                    ref.execute(wf_f_200, want);
                    eng.execute(std::span<const uint8_t>(wf_u1_0), 1, got);
                    ref.execute(wf_f0, want);
                    check_bound();

                    // 2. float 5000, then 8-bit 0
                    eng.reset_history();
                    ref.reset_history();
                    const std::vector<float> wf_f_5000(nchans * nsamps,
                                                       5000.0F);
                    eng.execute(wf_f_5000, got);
                    ref.execute(wf_f_5000, want);
                    eng.execute(std::span<const uint8_t>(wf_u8_0), 8, got);
                    ref.execute(wf_f0, want);
                    check_bound();

                    // 3. 16-bit 60000, then 8-bit 0
                    eng.reset_history();
                    ref.reset_history();
                    std::vector<uint8_t> wf_u16_60k(
                        nchans * packed_row_bytes(nsamps, 16), 0);
                    for (SizeType i = 0; i < nchans * nsamps; ++i) {
                        const uint16_t v  = 60000U;
                        wf_u16_60k[2 * i] = static_cast<uint8_t>(v & 0xFFU);
                        wf_u16_60k[(2 * i) + 1] = static_cast<uint8_t>(v >> 8U);
                    }
                    const std::vector<float> wf_f_60k(nchans * nsamps,
                                                      60000.0F);
                    eng.execute(std::span<const uint8_t>(wf_u16_60k), 16, got);
                    ref.execute(wf_f_60k, want);
                    eng.execute(std::span<const uint8_t>(wf_u8_0), 8, got);
                    ref.execute(wf_f0, want);
                    check_bound();

                    // 4. float -1000, then 8-bit 0
                    eng.reset_history();
                    ref.reset_history();
                    const std::vector<float> wf_f_neg(nchans * nsamps,
                                                      -1000.0F);
                    eng.execute(wf_f_neg, got);
                    ref.execute(wf_f_neg, want);
                    eng.execute(std::span<const uint8_t>(wf_u8_0), 8, got);
                    ref.execute(wf_f0, want);
                    check_bound();
                }
            }
        }
    }
}

/// The sample width of the history belongs to the beam state: it survives
/// another beam's call and a checkpoint. A checkpoint with a header word of
/// `width_words` set to 2^40 is rejected.
inline void check_width_record(const Exec& exec,
                               BeamStorage storage,
                               std::initializer_list<SizeType> width_words) {
    const SizeType nchans = 32;
    const SizeType nsamps = 256;
    const plans::FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 1e-3F, 64, 0,
                               1, "valid");
    const SizeType dsz = plan.get_dmt_size();
    const float bound  = (0.5F * static_cast<float>(nchans)) + 1.0F;
    const std::vector<uint8_t> wf_u8_200(nchans * nsamps, 200);
    const std::vector<float> wf_f_200(nchans * nsamps, 200.0F);
    const std::vector<uint8_t> wf_u1_0(nchans * packed_row_bytes(nsamps, 1), 0);
    const std::vector<uint8_t> wf_u1_1(nchans * packed_row_bytes(nsamps, 1),
                                       0xFFU);
    const std::vector<float> wf_f_1000(nchans * nsamps, 1000.0F);
    const std::vector<uint8_t> wf_u8_0(nchans * nsamps, 0);
    const std::vector<float> wf_f_0(nchans * nsamps, 0.0F);

    for (const SizeType fuse : {SizeType{0}, algorithms::kFDMTAutoFuse}) {
        DYNAMIC_SECTION("fuse=" << fuse) {
            algorithms::FDMT shared(plan, true, exec, 1, fuse, true);
            algorithms::FDMT solo_a(plan, true, exec, 1, fuse, true);
            algorithms::FDMT ref_f(plan, true, exec, 1, 0, false);

            // Case 1: Beam A 8-bit 200 -> Beam B 1-bit -> Beam A 1-bit 0
            auto st_a = shared.create_beam_state(storage);
            auto st_b = shared.create_beam_state(storage);
            std::vector<float> out_a(dsz), out_b(dsz), out_solo(dsz),
                out_ref(dsz);
            shared.execute(std::span<const uint8_t>(wf_u8_200), 8, out_a, st_a);
            solo_a.execute(std::span<const uint8_t>(wf_u8_200), 8, out_solo);
            ref_f.execute(wf_f_200, out_ref);
            shared.execute(std::span<const uint8_t>(wf_u1_1), 1, out_b, st_b);
            const auto blob_a = st_a.save();

            shared.execute(std::span<const uint8_t>(wf_u1_0), 1, out_a, st_a);
            solo_a.execute(std::span<const uint8_t>(wf_u1_0), 1, out_solo);
            ref_f.execute(wf_f_0, out_ref);
            REQUIRE_THAT(out_a, Catch::Matchers::Equals(out_solo));
            for (SizeType i = 0; i < dsz; ++i) {
                REQUIRE(std::abs(out_a[i] - out_ref[i]) <= bound);
            }

            // Reload into fresh engine and finish second block
            algorithms::FDMT fresh(plan, true, exec, 1, fuse, true);
            auto st_reloaded = fresh.load_beam_state(blob_a, storage);
            std::vector<float> out_reloaded(dsz);
            fresh.execute(std::span<const uint8_t>(wf_u1_0), 1, out_reloaded,
                          st_reloaded);
            REQUIRE_THAT(out_reloaded, Catch::Matchers::Equals(out_solo));

            for (const SizeType word : width_words) {
                INFO("header word " << word);
                auto bad_blob        = blob_a;
                const uint64_t bogus = uint64_t{1} << 40U;
                std::memcpy(bad_blob.data() + 64 + (word * sizeof(uint64_t)),
                            &bogus, sizeof(bogus));
                reseal(bad_blob);
                REQUIRE_THROWS_AS(fresh.load_beam_state(bad_blob, storage),
                                  std::invalid_argument);
            }

            // Case 2: Beam A float 1000 -> Beam B 1-bit -> Beam A 8-bit 0
            shared.reset_history(st_a);
            solo_a.reset_history();
            ref_f.reset_history();
            shared.execute(wf_f_1000, out_a, st_a);
            solo_a.execute(wf_f_1000, out_solo);
            ref_f.execute(wf_f_1000, out_ref);
            shared.execute(std::span<const uint8_t>(wf_u1_1), 1, out_b, st_b);
            const auto blob_f = st_a.save();

            shared.execute(std::span<const uint8_t>(wf_u8_0), 8, out_a, st_a);
            solo_a.execute(std::span<const uint8_t>(wf_u8_0), 8, out_solo);
            ref_f.execute(wf_f_0, out_ref);
            REQUIRE_THAT(out_a, Catch::Matchers::Equals(out_solo));
            for (SizeType i = 0; i < dsz; ++i) {
                REQUIRE(std::abs(out_a[i] - out_ref[i]) <= bound);
            }

            auto st_rf = fresh.load_beam_state(blob_f, storage);
            fresh.execute(std::span<const uint8_t>(wf_u8_0), 8, out_reloaded,
                          st_rf);
            REQUIRE_THAT(out_reloaded, Catch::Matchers::Equals(out_solo));
        }
    }

    // FDMTBoxcar save/load after two blocks must not throw (word clash guard)
    BoxcarConfig bcfg{};
    bcfg.max_boxcar    = 8;
    bcfg.detect_thresh = 6.0F;
    bcfg.input_nbits   = 8;
    bcfg.input_mean    = 128.0F;
    bcfg.noise_sigma   = 16.0F;
    algorithms::FDMTBoxcar bc(plan, bcfg, true, exec, 1);
    auto b_st = bc.create_beam_state(storage);
    (void)bc.execute(std::span<const uint8_t>(wf_u8_200), b_st);
    (void)bc.execute(std::span<const uint8_t>(wf_u8_0), b_st);
    const auto bc_blob = b_st.save();
    algorithms::FDMTBoxcar bc2(plan, bcfg, true, exec, 1);
    REQUIRE_NOTHROW(bc2.load_beam_state(bc_blob, storage));
}

/// The stepper of a four-beam FDMT at its estimated budget stays within it,
/// or reports that it cannot.
inline void check_multibeam_stepper_budget(const Exec& exec, uint32_t seed) {
    const plans::FDMTPlan plan(1000.0F, 1500.0F, 64, 1024, 1e-3F, 64, 0, 1,
                               "valid");
    const auto est = algorithms::FDMT::estimate_memory(
        plan, true, exec, 4, algorithms::kFDMTAutoFuse, true, 1024);
    const SizeType budget = est.usage.total();
    algorithms::FDMT eng(plan, true, exec, 4, algorithms::kFDMTAutoFuse, true,
                         1024, budget);
    auto wf = make_noise(4 * 64 * 1024, seed);
    std::vector<float> dmt(4 * plan.get_dmt_size(), 0.0F);
    bool threw = false;
    try {
        eng.reset(wf, dmt);
        eng.finalize();
    } catch (const MemoryBudgetError&) {
        threw = true;
    }
    REQUIRE((threw || eng.get_memory_usage().total() <= budget));
}

/// CohFDMT and CohFDMTBoxcar with an explicit block_nsamps and an automatic
/// nbin build at their estimated minimum memory.
inline void check_coherent_minimum_memory(const Exec& exec) {
    CohFDMTConfig cfg{};
    cfg.f_center     = 1350.0F;
    cfg.bw_sub       = 2.9296875F;
    cfg.nsub         = 16;
    cfg.t_p          = 4.0F / (2.9296875e6F);
    cfg.dm_min       = 500.0F;
    cfg.dm_max       = 510.0F;
    cfg.block_nsamps = SizeType{1} << 20;
    cfg.nbin         = 0;
    const auto min_c = algorithms::CohFDMT::estimate_minimum_memory(cfg, exec);
    auto c2          = cfg;
    c2.max_memory_bytes = min_c.total();
    REQUIRE_NOTHROW(algorithms::CohFDMT(c2, exec));

    CohFDMTBoxcarConfig bcfg{};
    bcfg.cfdmt                = cfg;
    bcfg.boxcar.max_boxcar    = 32;
    bcfg.boxcar.detect_thresh = 6.0F;
    const auto min_b =
        algorithms::CohFDMTBoxcar::estimate_minimum_memory(bcfg, exec);
    auto b2                   = bcfg;
    b2.cfdmt.max_memory_bytes = min_b.budgeted();
    REQUIRE_NOTHROW(algorithms::CohFDMTBoxcar(b2, exec));
}

} // namespace dmt::test::beam_state_cases
