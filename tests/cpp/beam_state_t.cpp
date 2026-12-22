#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/dmt.hpp"

#include "test_helpers.hpp"

namespace {

using dmt::Backend;
using dmt::BeamState;
using dmt::BeamStorage;
using dmt::BoxcarConfig;
using dmt::BoxcarScreenMode;
using dmt::Exec;
using dmt::OverflowPolicy;
using dmt::RawCandidate;
using dmt::SizeType;
using dmt::algorithms::DDMT;
using dmt::algorithms::DDMTFFT;
using dmt::algorithms::FDMT;
using dmt::algorithms::FDMTBoxcar;
using dmt::algorithms::FDMTFFT;
using dmt::algorithms::FDMTFFTBoxcar;
using dmt::algorithms::SDMT;
using dmt::plans::DDMTPlan;
using dmt::plans::FDMTPlan;

std::vector<float> make_noise(SizeType n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

bool same_candidates(std::span<const RawCandidate> a,
                     std::span<const RawCandidate> b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (SizeType i = 0; i < a.size(); ++i) {
        if (a[i].peak_sample != b[i].peak_sample ||
            a[i].begin_sample != b[i].begin_sample ||
            a[i].end_sample != b[i].end_sample || a[i].dm_idx != b[i].dm_idx ||
            a[i].filter_idx != b[i].filter_idx || a[i].width != b[i].width ||
            a[i].beam_idx != b[i].beam_idx ||
            a[i].subband_level != b[i].subband_level ||
            a[i].subband_idx != b[i].subband_idx || a[i].flags != b[i].flags ||
            std::memcmp(&a[i].snr, &b[i].snr, sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

std::vector<float>
slice_beam(const std::vector<float>& all, SizeType beam, SizeType beam_elems) {
    return {all.begin() + static_cast<std::ptrdiff_t>(beam * beam_elems),
            all.begin() + static_cast<std::ptrdiff_t>((beam + 1) * beam_elems)};
}

} // namespace

TEST_CASE("BeamState DDMT and SDMT CPU exact parity and interleaving",
          "[beam_state][ddmt][sdmt]") {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 128;
    constexpr SizeType kBeams  = 4;
    const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F);
    const SizeType ndm = plan.get_container().dm_arr.size();

    auto run_engine = [&](auto make_eng) {
        auto shared = make_eng(1);
        REQUIRE(shared.beam_state_bytes() > 0);
        auto states = shared.create_beam_states(kBeams);
        REQUIRE(states.size() == kBeams);

        std::vector<decltype(make_eng(1))> solos;
        solos.reserve(kBeams);
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.push_back(make_eng(1));
        }

        // Block 0: full execute_batch [0, 1, 2, 3].
        const auto wf0 = make_noise(kBeams * kNchans * kNsamps, 101);
        std::vector<BeamState*> ptrs0{&states[0], &states[1], &states[2],
                                      &states[3]};
        const SizeType nout0 = shared.get_output_nsamps(states[0], kNsamps);
        std::vector<float> batch_out0(kBeams * ndm * nout0, 0.0F);
        shared.execute_batch(wf0, batch_out0, ptrs0);
        for (SizeType b = 0; b < kBeams; ++b) {
            const auto solo_in = slice_beam(wf0, b, kNchans * kNsamps);
            std::vector<float> solo_out(ndm * nout0, 0.0F);
            solos[b].execute(solo_in, solo_out);
            const auto got = slice_beam(batch_out0, b, ndm * nout0);
            REQUIRE(got == solo_out);
            REQUIRE(states[b].stream_position() == kNsamps);
        }

        // Mid-stream save/load checkpoint of beam 2 into a fresh engine.
        const auto saved2 = states[2].save();
        REQUIRE(saved2.size() == states[2].serialized_bytes());
        auto reloaded2 = shared.load_beam_state(saved2);
        REQUIRE(reloaded2.stream_position() == kNsamps);

        // Block 1: interleaved subsets [2(reloaded), 0] then single-beam [3],
        // [1].
        const auto wf1 = make_noise(kBeams * kNchans * kNsamps, 202);
        std::vector<float> sub_in;
        const auto in2 = slice_beam(wf1, 2, kNchans * kNsamps);
        const auto in0 = slice_beam(wf1, 0, kNchans * kNsamps);
        sub_in.insert(sub_in.end(), in2.begin(), in2.end());
        sub_in.insert(sub_in.end(), in0.begin(), in0.end());
        const SizeType nout1 = shared.get_output_nsamps(reloaded2, kNsamps);
        std::vector<float> sub_out(2 * ndm * nout1, 0.0F);
        std::vector<BeamState*> ptrs_sub{&reloaded2, &states[0]};
        shared.execute_batch(sub_in, sub_out, ptrs_sub);

        for (auto [slot, b] :
             std::vector<std::pair<SizeType, SizeType>>{{0, 2}, {1, 0}}) {
            const auto solo_in = slice_beam(wf1, b, kNchans * kNsamps);
            std::vector<float> solo_out(ndm * nout1, 0.0F);
            solos[b].execute(solo_in, solo_out);
            REQUIRE(slice_beam(sub_out, slot, ndm * nout1) == solo_out);
        }

        // Single-beam execute on beams 3 and 1.
        for (const SizeType b : {SizeType{3}, SizeType{1}}) {
            const auto in_b = slice_beam(wf1, b, kNchans * kNsamps);
            std::vector<float> got(ndm * nout1, 0.0F);
            std::vector<float> ref(ndm * nout1, 0.0F);
            shared.execute(in_b, got, states[b]);
            solos[b].execute(in_b, ref);
            REQUIRE(got == ref);
        }

        // Reset beam 1 only and verify cold restart matches a fresh solo.
        shared.reset_history(states[1]);
        REQUIRE(states[1].stream_position() == 0);
        auto fresh1           = make_eng(1);
        const auto in1_cold   = make_noise(kNchans * kNsamps, 303);
        const SizeType nout_c = shared.get_output_nsamps(states[1], kNsamps);
        std::vector<float> got_c(ndm * nout_c, 0.0F);
        std::vector<float> ref_c(ndm * nout_c, 0.0F);
        shared.execute(in1_cold, got_c, states[1]);
        fresh1.execute(in1_cold, ref_c);
        REQUIRE(got_c == ref_c);
    };

    run_engine([&](SizeType nb) { return DDMT(plan, Exec::cpu(1), nb); });
    run_engine([&](SizeType nb) { return SDMT(plan, Exec::cpu(1), nb); });
}

TEST_CASE("BeamState DDMTFFT CPU exact parity", "[beam_state][ddmt_fft]") {
    constexpr SizeType kNchans = 16;
    constexpr SizeType kNsamps = 256;
    constexpr SizeType kBeams  = 3;
    const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 20.0F, 2.0F);
    const SizeType ndm = plan.get_container().dm_arr.size();

    DDMTFFT shared(plan, Exec::cpu(1), 1);
    auto states = shared.create_beam_states(kBeams);
    std::vector<DDMTFFT> solos;
    for (SizeType b = 0; b < kBeams; ++b) {
        solos.emplace_back(plan, Exec::cpu(1), 1);
    }

    for (uint32_t blk = 0; blk < 3; ++blk) {
        const auto wf = make_noise(kBeams * kNchans * kNsamps, 400 + blk);
        std::vector<BeamState*> ptrs{&states[2], &states[0], &states[1]};
        std::vector<float> perm_in;
        for (const SizeType b : {SizeType{2}, SizeType{0}, SizeType{1}}) {
            const auto sl = slice_beam(wf, b, kNchans * kNsamps);
            perm_in.insert(perm_in.end(), sl.begin(), sl.end());
        }
        const SizeType nout = shared.get_output_nsamps(*ptrs[0], kNsamps);
        std::vector<float> batch_out(kBeams * ndm * nout, 0.0F);
        shared.execute_batch(perm_in, batch_out, ptrs);

        const SizeType order[3] = {2, 0, 1};
        for (SizeType slot = 0; slot < kBeams; ++slot) {
            const SizeType b = order[slot];
            std::vector<float> ref(ndm * nout, 0.0F);
            solos[b].execute(slice_beam(wf, b, kNchans * kNsamps), ref);
            REQUIRE(slice_beam(batch_out, slot, ndm * nout) == ref);
        }
    }

    // Round-trip save/load into a new DDMTFFT engine.
    const auto bytes = states[1].save();
    DDMTFFT eng2(plan, Exec::cpu(1), 1);
    auto st1_copy       = eng2.load_beam_state(bytes);
    const auto wf_next  = make_noise(kNchans * kNsamps, 499);
    const SizeType nout = eng2.get_output_nsamps(st1_copy, kNsamps);
    std::vector<float> got(ndm * nout, 0.0F);
    std::vector<float> ref(ndm * nout, 0.0F);
    eng2.execute(wf_next, got, st1_copy);
    solos[1].execute(wf_next, ref);
    REQUIRE(got == ref);
}

TEST_CASE("BeamState FDMT and FDMTFFT CPU parity, tail and save/load",
          "[beam_state][fdmt][fdmt_fft]") {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;
    constexpr SizeType kBeams  = 3;
    const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                        "valid");
    const SizeType dmt_sz = plan.get_dmt_size();

    auto test_engine = [&](auto make_eng) {
        auto shared = make_eng();
        REQUIRE(shared.beam_state_bytes() > 0);
        auto states = shared.create_beam_states(kBeams);
        std::vector<decltype(make_eng())> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.push_back(make_eng());
        }

        for (uint32_t blk = 0; blk < 2; ++blk) {
            const auto wf = make_noise(kBeams * kNchans * kNsamps, 500 + blk);
            std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
            std::vector<float> batch_out(kBeams * dmt_sz, 0.0F);
            shared.execute_batch(wf, batch_out, ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                std::vector<float> ref(dmt_sz, 0.0F);
                solos[b].execute(slice_beam(wf, b, kNchans * kNsamps), ref);
                REQUIRE(slice_beam(batch_out, b, dmt_sz) == ref);
            }
        }

        // Save beam 0, restore into fresh engine, run execute_tail on beam 0.
        const auto saved0 = states[0].save();
        auto eng2         = make_eng();
        auto st0          = eng2.load_beam_state(saved0);
        const auto tail   = make_noise(kNchans * kNsamps, 599);
        std::vector<float> got_t(dmt_sz, 0.0F);
        std::vector<float> ref_t(dmt_sz, 0.0F);
        eng2.execute_tail(tail, 77, got_t, st0);
        solos[0].execute_tail(tail, 77, ref_t);
        REQUIRE(got_t == ref_t);
        REQUIRE(st0.ended());
        REQUIRE_THROWS_AS(eng2.execute(tail, got_t, st0), std::logic_error);

        // Beam 1 on `shared` is unaffected and still runs cleanly.
        const auto wf2 = make_noise(kNchans * kNsamps, 600);
        std::vector<float> got1(dmt_sz, 0.0F);
        std::vector<float> ref1(dmt_sz, 0.0F);
        shared.execute(wf2, got1, states[1]);
        solos[1].execute(wf2, ref1);
        REQUIRE(got1 == ref1);

        // Reset ended state st0 and verify it accepts calls again.
        eng2.reset_history(st0);
        REQUIRE_FALSE(st0.ended());
        REQUIRE_NOTHROW(eng2.execute(wf2, got_t, st0));
    };

    test_engine([&] { return FDMT(plan, true, Exec::cpu(1), 1); });
    test_engine([&] { return FDMTFFT(plan, true, Exec::cpu(1), 1, true); });
}

TEST_CASE("BeamState FDMTBoxcar CPU parity with per-call kill masks and drain",
          "[beam_state][fdmt_boxcar]") {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 512;
    constexpr SizeType kBeams  = 3;
    const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                        "valid");
    BoxcarConfig cfg{};
    cfg.max_boxcar     = 16;
    cfg.wtsp           = 1.5F;
    cfg.detect_thresh  = 5.5F;
    cfg.per_call_masks = true;

    FDMTBoxcar shared(plan, cfg, true, Exec::cpu(1), 1);
    auto states = shared.create_beam_states(kBeams);
    std::vector<FDMTBoxcar> solos;
    for (SizeType b = 0; b < kBeams; ++b) {
        solos.emplace_back(plan, cfg, true, Exec::cpu(1), 1);
    }

    // Inject distinct pulses per beam and apply distinct per-beam kill masks!
    for (uint32_t blk = 0; blk < 2; ++blk) {
        auto wf = make_noise(kBeams * kNchans * kNsamps, 700 + blk);
        std::vector<uint8_t> masks(kBeams * kNchans, 1);
        for (SizeType b = 0; b < kBeams; ++b) {
            auto sl = slice_beam(wf, b, kNchans * kNsamps);
            dmt::algorithms::add_frb_track(sl, plan, 5 + (b * 7), 2.5F,
                                           150 + static_cast<int>(b * 30), 4);
            std::copy(sl.begin(), sl.end(),
                      wf.begin() +
                          static_cast<std::ptrdiff_t>(b * kNchans * kNsamps));
            // Distinct killed channels per beam & block.
            masks[(b * kNchans) + ((blk * 3 + b * 2) % kNchans)]     = 0;
            masks[(b * kNchans) + ((blk * 5 + b * 4 + 1) % kNchans)] = 0;
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        shared.execute_batch(wf, ptrs, masks);
        for (SizeType b = 0; b < kBeams; ++b) {
            const auto solo_in = slice_beam(wf, b, kNchans * kNsamps);
            const std::span<const uint8_t> mb(masks.data() + (b * kNchans),
                                              kNchans);
            const auto ref = solos[b].execute(solo_in, mb);
            REQUIRE(states[b].result() != nullptr);
            REQUIRE(same_candidates(states[b].result()->candidates,
                                    ref.candidates));
            REQUIRE(states[b].candidate_frontier() ==
                    solos[b].get_candidate_frontier());
        }
    }

    // Save/load beam 1 (including its per-call mask history!) into a fresh
    // engine, then drain with a short tail and compare to solo[1].
    const auto saved1 = states[1].save();
    FDMTBoxcar eng2(plan, cfg, true, Exec::cpu(1), 1);
    auto st1_reloaded = eng2.load_beam_state(saved1);

    auto tail = make_noise(kNchans * kNsamps, 799);
    dmt::algorithms::add_frb_track(tail, plan, 12, 2.5F, 80, 4);
    std::vector<uint8_t> tail_mask(kNchans, 1);
    tail_mask[7] = 0;

    const auto got_drain = eng2.drain(tail, 200, st1_reloaded, tail_mask);
    const auto ref_drain = solos[1].drain(tail, 200, tail_mask);
    REQUIRE(same_candidates(got_drain.candidates, ref_drain.candidates));
    REQUIRE(st1_reloaded.ended());
    REQUIRE_THROWS_AS(eng2.execute(tail, st1_reloaded), std::logic_error);

    // Also flush & drain beam 0 on `shared` to make sure draining didn't poison
    // shared engine's search_stop.
    const auto got0_f = shared.flush(states[0]);
    const auto ref0_f = solos[0].flush();
    REQUIRE(same_candidates(got0_f.candidates, ref0_f.candidates));
    const auto got0_d = shared.drain(states[0]);
    const auto ref0_d = solos[0].drain();
    REQUIRE(same_candidates(got0_d.candidates, ref0_d.candidates));
}

TEST_CASE("BeamState FDMTFFTBoxcar CPU parity, flush and drain",
          "[beam_state][fdmt_fft_boxcar]") {
    constexpr SizeType kNchans = 16;
    constexpr SizeType kNsamps = 512;
    constexpr SizeType kBeams  = 3;
    const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 32, 0, 1,
                        "valid");
    BoxcarConfig cfg{};
    cfg.max_boxcar    = 16;
    cfg.detect_thresh = 5.5F;

    FDMTFFTBoxcar shared(plan, cfg, true, Exec::cpu(1), 1, true);
    auto states = shared.create_beam_states(kBeams);
    std::vector<FDMTFFTBoxcar> solos;
    for (SizeType b = 0; b < kBeams; ++b) {
        solos.emplace_back(plan, cfg, true, Exec::cpu(1), 1, true);
    }

    for (uint32_t blk = 0; blk < 2; ++blk) {
        auto wf = make_noise(kBeams * kNchans * kNsamps, 800 + blk);
        for (SizeType b = 0; b < kBeams; ++b) {
            auto sl = slice_beam(wf, b, kNchans * kNsamps);
            dmt::algorithms::add_frb_track(sl, plan, 4 + (b * 5), 3.0F,
                                           180 + static_cast<int>(b * 20), 4);
            std::copy(sl.begin(), sl.end(),
                      wf.begin() +
                          static_cast<std::ptrdiff_t>(b * kNchans * kNsamps));
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        shared.execute_batch(wf, ptrs);
        for (SizeType b = 0; b < kBeams; ++b) {
            const auto ref =
                solos[b].execute(slice_beam(wf, b, kNchans * kNsamps));
            REQUIRE(states[b].result() != nullptr);
            REQUIRE(same_candidates(states[b].result()->candidates,
                                    ref.candidates));
        }
    }

    const auto tail = make_noise(kNchans * kNsamps, 899);
    for (SizeType b = 0; b < kBeams; ++b) {
        const auto got = shared.drain(tail, 150, states[b]);
        const auto ref = solos[b].drain(tail, 150);
        REQUIRE(same_candidates(got.candidates, ref.candidates));
        REQUIRE(states[b].ended());
    }
}

TEST_CASE("BeamState validation guards, mode latch and error rejection",
          "[beam_state]") {
    const FDMTPlan plan1(1200.0F, 1500.0F, 16, 128, 1e-3F, 32, 0, 1, "valid");
    const FDMTPlan plan2(1200.0F, 1500.0F, 16, 128, 1e-3F, 48, 0, 1, "valid");

    // nbeams > 1 rejects BeamState factory.
    FDMT multi(plan1, true, Exec::cpu(1), 2);
    REQUIRE_THROWS_AS(multi.create_beam_state(), std::invalid_argument);

    FDMT eng1(plan1, true, Exec::cpu(1), 1);
    FDMT eng2(plan2, true, Exec::cpu(1), 1);

    // kDevice rejected on CPU backend.
    REQUIRE_THROWS_AS(eng1.create_beam_state(BeamStorage::kDevice),
                      std::invalid_argument);

    auto st1      = eng1.create_beam_state();
    auto st2      = eng2.create_beam_state();
    const auto wf = make_noise(16 * 128, 901);
    std::vector<float> out(plan1.get_dmt_size(), 0.0F);
    std::vector<float> out2(2 * plan1.get_dmt_size(), 0.0F);
    const auto wf2 = make_noise(2 * 16 * 128, 902);

    // Foreign state rejected.
    REQUIRE_THROWS_AS(eng1.execute(wf, out, st2), std::invalid_argument);

    // Duplicate state in batch rejected.
    std::vector<BeamState*> dup{&st1, &st1};
    REQUIRE_THROWS_AS(eng1.execute_batch(wf2, out2, dup),
                      std::invalid_argument);

    // Null state pointer rejected.
    std::vector<BeamState*> with_null{&st1, nullptr};
    REQUIRE_THROWS_AS(eng1.execute_batch(wf2, out2, with_null),
                      std::invalid_argument);

    // Empty/moved-from state rejected.
    BeamState empty;
    REQUIRE_FALSE(static_cast<bool>(empty));
    REQUIRE_THROWS_AS(eng1.execute(wf, out, empty), std::invalid_argument);

    // Mode latch: external -> legacy throws until reset_history().
    eng1.execute(wf, out, st1);
    REQUIRE_THROWS_AS(eng1.execute(wf, out), std::logic_error);
    eng1.reset_history();
    REQUIRE_NOTHROW(eng1.execute(wf, out));
    // Legacy -> external throws until reset_history().
    REQUIRE_THROWS_AS(eng1.execute(wf, out, st1), std::logic_error);
    eng1.reset_history();
    REQUIRE_NOTHROW(eng1.execute(wf, out, st1));

    // Fresh and reset states report payload_bytes and candidate_frontier == 0.
    REQUIRE(st1.payload_bytes() == eng1.beam_state_bytes());
    REQUIRE(st1.candidate_frontier() == 0);
    eng1.reset_history(st1);
    REQUIRE(st1.candidate_frontier() == 0);

    // Corrupted checkpoint magic rejected.
    auto bad = st1.save();
    bad[0]   = std::byte{0xFF};
    REQUIRE_THROWS_AS(eng1.load_beam_state(bad), std::invalid_argument);

    // Truncated checkpoint rejected.
    const auto good = st1.save();
    std::vector<std::byte> trunc(good.begin(), good.begin() + 32);
    REQUIRE_THROWS_AS(eng1.load_beam_state(trunc), std::invalid_argument);

    // Unknown header flags rejected (offset 40 = flags field).
    auto bad_flags       = good;
    std::uint64_t f_bits = 0x2ULL;
    std::memcpy(bad_flags.data() + 40, &f_bits, sizeof(f_bits));
    REQUIRE_THROWS_AS(eng1.load_beam_state(bad_flags), std::invalid_argument);

    // 64-bit aux_bytes overflow wrap on truncated buffer must throw cleanly
    // without reading out of bounds (B1).
    if (st1.payload_bytes() > 8) {
        constexpr SizeType kMinBytes = 64 + (24 * sizeof(std::uint64_t));
        std::vector<std::byte> wrapped(
            good.begin(),
            good.begin() + static_cast<std::ptrdiff_t>(kMinBytes + 1));
        const std::uint64_t wrap_aux =
            static_cast<std::uint64_t>(0) -
            static_cast<std::uint64_t>(st1.payload_bytes()) + 1ULL;
        std::memcpy(wrapped.data() + 48, &wrap_aux, sizeof(wrap_aux));
        REQUIRE_THROWS_AS(eng1.load_beam_state(wrapped), std::invalid_argument);
    }
}

TEST_CASE("Multibeam and boxcar scorer regressions (M1, M2, B48, B52)",
          "[beam_state][fdmt_boxcar][regression]") {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 512;
    const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                        "valid");

    SECTION("M2: NaN/Inf with use_trapezoid=true produces identical zero false "
            "alarms across kKadane, kPrefix, kNone") {
        auto wf                = make_noise(kNchans * kNsamps, 1001);
        wf[3 * kNsamps + 120]  = std::numeric_limits<float>::quiet_NaN();
        wf[10 * kNsamps + 260] = std::numeric_limits<float>::infinity();
        wf[20 * kNsamps + 300] = -std::numeric_limits<float>::infinity();

        auto run_mode = [&](BoxcarScreenMode mode) {
            BoxcarConfig cfg{};
            cfg.max_boxcar    = 32;
            cfg.wtsp          = 1.5F;
            cfg.detect_thresh = 6.0F;
            cfg.use_trapezoid = true;
            cfg.screen_mode   = mode;
            FDMTBoxcar box(plan, cfg, true, Exec::cpu(1), 1);
            const auto r1 = box.execute(wf);
            std::vector<RawCandidate> out(r1.candidates.begin(),
                                          r1.candidates.end());
            const auto r2 = box.drain();
            out.insert(out.end(), r2.candidates.begin(), r2.candidates.end());
            return out;
        };
        const auto c_none   = run_mode(BoxcarScreenMode::kNone);
        const auto c_prefix = run_mode(BoxcarScreenMode::kPrefix);
        const auto c_kadane = run_mode(BoxcarScreenMode::kKadane);
        REQUIRE(same_candidates(c_prefix, c_none));
        REQUIRE(same_candidates(c_kadane, c_none));
    }

    SECTION("B48 cold-prefix skip_cold_prefix=false kKadane == kPrefix == "
            "kNone") {
        auto wf = make_noise(kNchans * kNsamps, 1002);
        dmt::algorithms::add_frb_track(wf, plan, 10, 3.0F, 15, 4);
        auto run_mode = [&](BoxcarScreenMode mode) {
            BoxcarConfig cfg{};
            cfg.max_boxcar       = 32;
            cfg.detect_thresh    = 5.5F;
            cfg.skip_cold_prefix = false;
            cfg.screen_mode      = mode;
            FDMTBoxcar box(plan, cfg, true, Exec::cpu(1), 1);
            const auto r = box.execute(wf);
            return std::vector<RawCandidate>(r.candidates.begin(),
                                             r.candidates.end());
        };
        const auto c_none   = run_mode(BoxcarScreenMode::kNone);
        const auto c_prefix = run_mode(BoxcarScreenMode::kPrefix);
        const auto c_kadane = run_mode(BoxcarScreenMode::kKadane);
        REQUIRE(!c_none.empty());
        REQUIRE(same_candidates(c_prefix, c_none));
        REQUIRE(same_candidates(c_kadane, c_none));
    }

    SECTION("FDMTBoxcar nbeams=4 kKeepBrightestByWidth + drain(tail)") {
        constexpr SizeType kB = 4;
        BoxcarConfig cfg{};
        cfg.max_boxcar       = 32;
        cfg.detect_thresh    = 4.5F;
        cfg.overflow_policy  = OverflowPolicy::kKeepBrightestByWidth;
        cfg.max_cands_per_dm = 8;
        cfg.max_candidates   = 64;
        FDMTBoxcar multi(plan, cfg, true, Exec::cpu(2), kB);
        auto wf = make_noise(kB * kNchans * kNsamps, 1003);
        for (SizeType b = 0; b < kB; ++b) {
            auto sl = slice_beam(wf, b, kNchans * kNsamps);
            dmt::algorithms::add_frb_track(sl, plan, 8 + (b * 5), 4.0F, 120, 4);
            std::copy(sl.begin(), sl.end(),
                      wf.begin() +
                          static_cast<std::ptrdiff_t>(b * kNchans * kNsamps));
        }
        const auto r1 = multi.execute(wf);
        REQUIRE(r1.candidates.size() <= cfg.max_candidates);
        for (const auto& c : r1.candidates) {
            REQUIRE(c.beam_idx < kB);
        }
        const auto r2 = multi.drain(wf, 128);
        REQUIRE(r2.candidates.size() <= cfg.max_candidates);
        for (const auto& c : r2.candidates) {
            REQUIRE(c.beam_idx < kB);
        }
    }

    SECTION("B52: CPU skewed-window FDMT multibeam nbeams=3 parity vs solo") {
        // Construct a plan whose tree history exceeds a tight budget so CPU
        // selects the skewed-window path, and verify nbeams=3 matches 3 solos.
        const FDMTPlan big_plan(700.0F, 1500.0F, 128, 1024, 1e-4F, 512, 0, 1,
                                "valid");
        const auto min_est =
            FDMT::estimate_minimum_memory(big_plan, true, Exec::cpu(2), 3);
        const auto min_est1 =
            FDMT::estimate_minimum_memory(big_plan, true, Exec::cpu(1), 1);
        FDMT multi(big_plan, true, Exec::cpu(2), 3,
                   dmt::algorithms::kFDMTAutoFuse, false, 0,
                   min_est.max_memory_bytes);
        REQUIRE(multi.selected_path().find("skewed") != std::string::npos);
        std::vector<FDMT> solos;
        for (SizeType b = 0; b < 3; ++b) {
            solos.emplace_back(big_plan, true, Exec::cpu(1), 1,
                               dmt::algorithms::kFDMTAutoFuse, false, 0,
                               min_est1.max_memory_bytes);
        }
        REQUIRE(solos[0].selected_path() == multi.selected_path());
        const SizeType dmt_sz = big_plan.get_dmt_size();
        for (uint32_t blk = 0; blk < 2; ++blk) {
            const auto wf = make_noise(3 * 128 * 1024, 1100 + blk);
            std::vector<float> got(3 * dmt_sz, 0.0F);
            multi.execute(wf, got);
            for (SizeType b = 0; b < 3; ++b) {
                std::vector<float> ref(dmt_sz, 0.0F);
                solos[b].execute(slice_beam(wf, b, 128 * 1024), ref);
                REQUIRE(slice_beam(got, b, dmt_sz) == ref);
            }
        }
    }
}

TEST_CASE("Pre-merge review regressions (CPU: P0-1..3, P1-2/7/9/10, "
          "P2-1/3/8/12/13, P3-1)",
          "[beam_state][regression][cpu]") {
    namespace test = dmt::test;

    SECTION("Version macros match build_info()") {
        STATIC_REQUIRE(DMT_VERSION_MAJOR >= 0);
        STATIC_REQUIRE(DMT_VERSION_MINOR >= 0);
        STATIC_REQUIRE(DMT_VERSION_PATCH >= 0);
        REQUIRE(dmt::build_info().version == DMT_VERSION_STRING);
    }

    SECTION("P0-1 & P0-2: CPU FDMTBoxcar packed 4/8-bit BeamState "
            "unmasked->masked and reload") {
        const FDMTPlan plan(1200.0F, 1500.0F, 32, 512, 1e-3F, 64, 0, 1,
                            "valid");
        constexpr SizeType kNchans = 32;
        constexpr SizeType kNsamps = 512;
        constexpr SizeType kBeams  = 3;

        for (const SizeType nbits : {SizeType{4}, SizeType{8}}) {
            const float mean  = (nbits == 4) ? 7.0F : 100.0F;
            const float sigma = (nbits == 4) ? 2.0F : 8.0F;
            const auto top = static_cast<float>(test::max_sample_value(nbits));

            BoxcarConfig cfg{};
            cfg.max_boxcar     = 16;
            cfg.wtsp           = 1.5F;
            cfg.detect_thresh  = 5.0F;
            cfg.input_nbits    = nbits;
            cfg.input_mean     = mean;
            cfg.noise_sigma    = sigma;
            cfg.per_call_masks = false;

            std::vector<std::vector<uint8_t>> b0_beams(kBeams),
                b1_beams(kBeams);
            std::vector<uint8_t> b0_all, b1_all;
            for (SizeType b = 0; b < kBeams; ++b) {
                auto n0 = make_noise(kNchans * kNsamps, 6000 + b);
                auto n1 = make_noise(kNchans * kNsamps, 6100 + b);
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
                    return test::pack_rows(codes, kNchans, kNsamps, nbits);
                };
                b0_beams[b] = quant(n0);
                b1_beams[b] = quant(n1);
                b0_all.insert(b0_all.end(), b0_beams[b].begin(),
                              b0_beams[b].end());
                b1_all.insert(b1_all.end(), b1_beams[b].begin(),
                              b1_beams[b].end());
            }
            std::vector<uint8_t> masks(kBeams * kNchans, 1);
            for (SizeType b = 0; b < kBeams; ++b) {
                masks[(b * kNchans) + b] = 0;
            }

            std::vector<std::vector<RawCandidate>> ref_all(kBeams);
            for (SizeType b = 0; b < kBeams; ++b) {
                FDMTBoxcar solo(plan, cfg, true, Exec::cpu(1), 1);
                auto r0 = solo.execute(std::span<const uint8_t>(b0_beams[b]));
                auto r1 =
                    solo.execute(std::span<const uint8_t>(b1_beams[b]),
                                 std::span<const uint8_t>(
                                     masks.data() + (b * kNchans), kNchans));
                auto rd = solo.drain();
                ref_all[b].insert(ref_all[b].end(), r0.candidates.begin(),
                                  r0.candidates.end());
                ref_all[b].insert(ref_all[b].end(), r1.candidates.begin(),
                                  r1.candidates.end());
                ref_all[b].insert(ref_all[b].end(), rd.candidates.begin(),
                                  rd.candidates.end());
            }

            FDMTBoxcar shared(plan, cfg, true, Exec::cpu(1), 1);
            auto states = shared.create_beam_states(kBeams, BeamStorage::kHost);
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
                REQUIRE(same_candidates(got_all[b], ref_all[b]));
            }

            // P0-2: save masked packed state mid-pulse, load into fresh engine
            if (nbits == 8) {
                std::vector<uint8_t> half_mask(kNchans, 1);
                for (SizeType c = kNchans / 2; c < kNchans; ++c) {
                    half_mask[c] = 0;
                }
                FDMTBoxcar eng_ref(plan, cfg, true, Exec::cpu(1), 1);
                auto st_ref = eng_ref.create_beam_state(BeamStorage::kHost);
                std::vector<RawCandidate> ref_r;
                auto app = [](std::vector<RawCandidate>& dst,
                              dmt::CandidateResultView v) {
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

                FDMTBoxcar eng_a(plan, cfg, true, Exec::cpu(1), 1);
                auto st_a = eng_a.create_beam_state(BeamStorage::kHost);
                std::vector<RawCandidate> got_r;
                app(got_r, eng_a.execute(std::span<const uint8_t>(b0_beams[0]),
                                         st_a, half_mask));
                const auto blob = st_a.save();

                FDMTBoxcar eng_b(plan, cfg, true, Exec::cpu(1), 1);
                auto st_b = eng_b.load_beam_state(blob, BeamStorage::kHost);
                app(got_r, eng_b.execute(std::span<const uint8_t>(b1_beams[0]),
                                         st_b, half_mask));
                app(got_r, eng_b.drain(st_b));
                REQUIRE(same_candidates(got_r, ref_r));
            }
        }
    }

    SECTION("P0-3: CPU FDMT int_tree narrowing float->8bit and 8bit->1bit") {
        const FDMTPlan plan(1000.0F, 1500.0F, 32, 256, 1e-3F, 64, 0, 1,
                            "valid");
        const SizeType dsz = plan.get_dmt_size();
        for (const SizeType fuse :
             {SizeType{0}, dmt::algorithms::kFDMTAutoFuse}) {
            FDMT eng_int(plan, true, Exec::cpu(1), 1, fuse, true);
            FDMT eng_flt(plan, true, Exec::cpu(1), 1, fuse, false);
            std::vector<float> o_int(dsz), o_flt(dsz);

            std::vector<float> wf_f(32 * 256, 1000.0F);
            std::vector<uint8_t> wf_u8(32 * 256, 0);
            eng_int.execute(wf_f, o_int);
            eng_flt.execute(wf_f, o_flt);
            eng_int.execute(std::span<const uint8_t>(wf_u8), 8, o_int);
            eng_flt.execute(std::span<const uint8_t>(wf_u8), 8, o_flt);
            for (SizeType i = 0; i < dsz; ++i) {
                REQUIRE(std::abs(o_int[i] - o_flt[i]) <= 16.0F);
            }

            eng_int.reset_history();
            eng_flt.reset_history();
            std::vector<uint8_t> wf_u8_hi(32 * 256, 200);
            std::vector<uint8_t> wf_u1(32 * test::packed_row_bytes(256, 1), 0);
            eng_int.execute(std::span<const uint8_t>(wf_u8_hi), 8, o_int);
            eng_flt.execute(std::span<const uint8_t>(wf_u8_hi), 8, o_flt);
            eng_int.execute(std::span<const uint8_t>(wf_u1), 1, o_int);
            eng_flt.execute(std::span<const uint8_t>(wf_u1), 1, o_flt);
            for (SizeType i = 0; i < dsz; ++i) {
                REQUIRE(std::abs(o_int[i] - o_flt[i]) <= 16.0F);
            }
        }
    }

    SECTION("P1-2 & P2-1: layout_id config discrimination and scalar bounds") {
        const FDMTPlan plan(1200.0F, 1500.0F, 32, 256, 1e-3F, 32, 0, 1,
                            "valid");
        BoxcarConfig base_cfg{};
        base_cfg.max_boxcar    = 16;
        base_cfg.detect_thresh = 6.0F;
        FDMTBoxcar base_box(plan, base_cfg, true, Exec::cpu(1), 1);
        const auto base_blob = base_box.create_beam_state().save();

        // Differing detect_thresh / use_trapezoid / ctor mask / nsamps must
        // reject.
        {
            auto c          = base_cfg;
            c.detect_thresh = 7.0F;
            FDMTBoxcar other(plan, c, true, Exec::cpu(1), 1);
            REQUIRE_THROWS_AS(other.load_beam_state(base_blob),
                              std::invalid_argument);
        }
        {
            auto c          = base_cfg;
            c.use_trapezoid = !base_cfg.use_trapezoid;
            FDMTBoxcar other(plan, c, true, Exec::cpu(1), 1);
            REQUIRE_THROWS_AS(other.load_beam_state(base_blob),
                              std::invalid_argument);
        }
        {
            std::vector<uint8_t> kill(32, 1);
            kill[5] = 0;
            FDMTBoxcar other(plan, base_cfg, true, Exec::cpu(1), 1,
                             dmt::algorithms::kFDMTAutoFuse, 0,
                             dmt::algorithms::kFDMTDefaultMaxMemory, kill);
            REQUIRE_THROWS_AS(other.load_beam_state(base_blob),
                              std::invalid_argument);
        }
        {
            const FDMTPlan plan_long(1200.0F, 1500.0F, 32, 512, 1e-3F, 32, 0, 1,
                                     "valid");
            FDMTBoxcar other(plan_long, base_cfg, true, Exec::cpu(1), 1);
            REQUIRE_THROWS_AS(other.load_beam_state(base_blob),
                              std::invalid_argument);
        }

        // FDMTFFTBoxcar ctor mask & detect_thresh
        {
            FDMTFFTBoxcar base_fft(plan, base_cfg, true, Exec::cpu(1), 1);
            const auto fft_blob = base_fft.create_beam_state().save();
            auto c              = base_cfg;
            c.detect_thresh     = 7.5F;
            FDMTFFTBoxcar other(plan, c, true, Exec::cpu(1), 1);
            REQUIRE_THROWS_AS(other.load_beam_state(fft_blob),
                              std::invalid_argument);
        }

        // P2-1: Corrupted scalar words (2^40) rejected on load_beam_state().
        constexpr uint64_t kHuge = uint64_t{1} << 40;
        const DDMTPlan dplan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F);
        {
            DDMT eng(dplan, Exec::cpu(1), 1);
            auto blob = eng.create_beam_state().save();
            std::memcpy(blob.data() + 64, &kHuge, sizeof(kHuge)); // words[0]
            REQUIRE_THROWS_AS(eng.load_beam_state(blob), std::invalid_argument);
        }
        {
            DDMTFFT eng(dplan, Exec::cpu(1), 1);
            auto blob = eng.create_beam_state().save();
            std::memcpy(blob.data() + 64, &kHuge, sizeof(kHuge)); // words[0]
            REQUIRE_THROWS_AS(eng.load_beam_state(blob), std::invalid_argument);
            auto blob2 = eng.create_beam_state().save();
            std::memcpy(blob2.data() + 72, &kHuge, sizeof(kHuge)); // words[1]
            REQUIRE_THROWS_AS(eng.load_beam_state(blob2),
                              std::invalid_argument);
        }
        {
            FDMTFFT eng(plan, true, Exec::cpu(1), 1);
            auto blob = eng.create_beam_state().save();
            std::memcpy(blob.data() + 64, &kHuge, sizeof(kHuge)); // words[0]
            REQUIRE_THROWS_AS(eng.load_beam_state(blob), std::invalid_argument);
        }
        {
            // Skewed CPU FDMT words[3] (saved_elem)
            const FDMTPlan splan(700.0F, 1500.0F, 64, 512, 1e-4F, 256, 0, 1,
                                 "valid");
            const auto min_e =
                FDMT::estimate_minimum_memory(splan, true, Exec::cpu(1), 1);
            FDMT eng(splan, true, Exec::cpu(1), 1,
                     dmt::algorithms::kFDMTAutoFuse, false, 0,
                     min_e.max_memory_bytes);
            if (eng.selected_path().find("skewed") != std::string::npos) {
                auto blob = eng.create_beam_state().save();
                std::memcpy(blob.data() + 64 + (3 * 8), &kHuge, sizeof(kHuge));
                REQUIRE_THROWS_AS(eng.load_beam_state(blob),
                                  std::invalid_argument);
            }
        }
    }

    SECTION("P2-3: Mode latch validation order, save_history(), and "
            "load_history()") {
        const DDMTPlan dplan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 4.0F);
        const DDMTPlan dplan2(1200.0F, 1500.0F, 16, 1e-3F, 24.0F, 4.0F);
        const FDMTPlan fplan(1200.0F, 1500.0F, 16, 128, 1e-3F, 16, 0, 1,
                             "valid");
        const FDMTPlan fplan2(1200.0F, 1500.0F, 16, 128, 1e-3F, 20, 0, 1,
                              "valid");

        // DDMT
        {
            DDMT eng(dplan, Exec::cpu(1), 1);
            DDMT other(dplan2, Exec::cpu(1), 1);
            auto foreign = other.create_beam_state();
            auto wf      = make_noise(16 * 128, 2301);
            std::vector<float> out(dplan.get_dm_arr().size() *
                                   eng.get_output_nsamps(128));
            REQUIRE_THROWS_AS(eng.execute(wf, out, foreign),
                              std::invalid_argument);
            // Rejected BeamState call did NOT latch the engine: plain execute
            // works!
            REQUIRE_NOTHROW(eng.execute(wf, out));
            std::vector<float> hist(eng.history_state_size());
            eng.save_history(hist);

            eng.reset_history();
            auto st = eng.create_beam_state();
            std::vector<float> out_st(dplan.get_dm_arr().size() *
                                      eng.get_output_nsamps(st, 128));
            eng.execute(wf, out_st, st);
            REQUIRE_THROWS_AS(eng.save_history(hist), std::logic_error);

            // load_history after BeamState resets external latch and enables
            // legacy
            eng.load_history(hist);
            std::vector<float> out_l(dplan.get_dm_arr().size() *
                                     eng.get_output_nsamps(128));
            REQUIRE_NOTHROW(eng.execute(wf, out_l));
            REQUIRE_THROWS_AS(eng.execute(wf, out_st, st), std::logic_error);
        }

        // FDMT
        {
            FDMT eng(fplan, true, Exec::cpu(1), 1);
            FDMT other(fplan2, true, Exec::cpu(1), 1);
            auto foreign = other.create_beam_state();
            auto wf      = make_noise(16 * 128, 2302);
            std::vector<float> out(fplan.get_dmt_size());
            REQUIRE_THROWS_AS(eng.execute(wf, out, foreign),
                              std::invalid_argument);
            REQUIRE_NOTHROW(eng.execute(wf, out));
            std::vector<float> hist(eng.history_state_size());
            eng.save_history(hist);

            eng.reset_history();
            auto st = eng.create_beam_state();
            eng.execute(wf, out, st);
            REQUIRE_THROWS_AS(eng.save_history(hist), std::logic_error);
            eng.load_history(hist);
            REQUIRE_NOTHROW(eng.execute(wf, out));
            REQUIRE_THROWS_AS(eng.execute(wf, out, st), std::logic_error);
        }

        // FDMTFFT + P2-8 reserved header words[6..9]
        {
            FDMTFFT eng(fplan, true, Exec::cpu(1), 1);
            FDMTFFT other(fplan2, true, Exec::cpu(1), 1);
            auto foreign = other.create_beam_state();
            auto wf      = make_noise(16 * 128, 2303);
            std::vector<float> out(fplan.get_dmt_size());
            REQUIRE_THROWS_AS(eng.execute(wf, out, foreign),
                              std::invalid_argument);
            REQUIRE_NOTHROW(eng.execute(wf, out));
            std::vector<float> hist(eng.history_state_size());
            eng.save_history(hist);
            for (SizeType k = 6; k <= 9; ++k) {
                REQUIRE(hist[k] == 0.0F);
            }
            auto bad_hist = hist;
            bad_hist[6]   = 1.0F;
            REQUIRE_THROWS_AS(eng.load_history(bad_hist),
                              std::invalid_argument);

            eng.reset_history();
            auto st = eng.create_beam_state();
            eng.execute(wf, out, st);
            REQUIRE_THROWS_AS(eng.save_history(hist), std::logic_error);
            eng.load_history(hist);
            REQUIRE_NOTHROW(eng.execute(wf, out));
            REQUIRE_THROWS_AS(eng.execute(wf, out, st), std::logic_error);
        }

        // P3-1: null BeamState* throws invalid_argument without dereferencing
        {
            DDMT eng(dplan, Exec::cpu(1), 1);
            DDMTFFT f_eng(dplan, Exec::cpu(1), 1);
            auto wf = make_noise(16 * 128, 2304);
            std::vector<float> out(16 * 128, 0.0F);
            BeamState* null_p = nullptr;
            std::span<BeamState* const> bad(&null_p, 1);
            REQUIRE_THROWS_AS(eng.execute_batch(wf, out, bad),
                              std::invalid_argument);
            REQUIRE_THROWS_AS(f_eng.execute_batch(wf, out, bad),
                              std::invalid_argument);
        }
    }

    SECTION("P1-7, P1-9, P1-10, P2-12, P2-13: minimum memory and selected_path "
            "contracts") {
        // P1-7: CPU FDMT multi-beam stepper at estimate_memory().usage.total()
        {
            const FDMTPlan plan(1000.0F, 1500.0F, 64, 1024, 1e-3F, 64, 0, 1,
                                "valid");
            const auto est = FDMT::estimate_memory(
                plan, true, Exec::cpu(1), 4, dmt::algorithms::kFDMTAutoFuse,
                true, 1024);
            const SizeType budget = est.usage.total();
            FDMT eng(plan, true, Exec::cpu(1), 4,
                     dmt::algorithms::kFDMTAutoFuse, true, 1024, budget);
            auto wf = make_noise(4 * 64 * 1024, 1701);
            std::vector<float> dmt(4 * plan.get_dmt_size(), 0.0F);
            bool threw = false;
            try {
                eng.reset(wf, dmt);
                eng.finalize();
            } catch (const dmt::MemoryBudgetError&) {
                threw = true;
            }
            REQUIRE((threw || eng.get_memory_usage().total() <= budget));
        }

        // P1-9: CPU DDMTFFT 8-bit at estimate_minimum_memory()
        {
            const DDMTPlan plan(1000.0F, 1500.0F, 64, 1e-3F, 60.0F, 4.0F, 0.0F,
                                8);
            const SizeType nsamps = 2048;
            const auto min_e =
                DDMTFFT::estimate_minimum_memory(plan, nsamps, Exec::cpu(1));
            dmt::algorithms::DDMTFFTOptions opts{};
            opts.max_memory_bytes = min_e.usage.total();
            DDMTFFT eng(plan, Exec::cpu(1), 1, opts);
            auto pw = test::random_packed(64, nsamps, 8, 1901).packed;
            const SizeType ndm = plan.get_dm_arr().size();
            std::vector<float> o(ndm * eng.get_output_nsamps(nsamps));
            REQUIRE_NOTHROW(
                eng.execute(std::span<const uint8_t>(pw), nsamps, o));
            o.resize(ndm * eng.get_output_nsamps(nsamps));
            REQUIRE_NOTHROW(eng.execute_time_major(std::span<const uint8_t>(pw),
                                                   nsamps, o));
            o.resize(ndm * eng.get_output_nsamps(nsamps));
            REQUIRE_NOTHROW(
                eng.execute(std::span<const uint8_t>(pw), nsamps, o));
        }

        // P1-10: CPU CohFDMT & CohFDMTBoxcar explicit block_nsamps + auto nbin
        {
            dmt::CohFDMTConfig cfg{};
            cfg.f_center     = 1350.0F;
            cfg.bw_sub       = 2.9296875F;
            cfg.nsub         = 16;
            cfg.t_p          = 4.0F / (2.9296875e6F);
            cfg.dm_min       = 500.0F;
            cfg.dm_max       = 510.0F;
            cfg.block_nsamps = SizeType{1} << 20;
            cfg.nbin         = 0;
            const auto min_c =
                dmt::algorithms::CohFDMT::estimate_minimum_memory(cfg,
                                                                  Exec::cpu(1));
            auto c2             = cfg;
            c2.max_memory_bytes = min_c.total();
            REQUIRE_NOTHROW(dmt::algorithms::CohFDMT(c2, Exec::cpu(1)));

            dmt::CohFDMTBoxcarConfig bcfg{};
            bcfg.cfdmt                = cfg;
            bcfg.boxcar.max_boxcar    = 32;
            bcfg.boxcar.detect_thresh = 6.0F;
            const auto min_b =
                dmt::algorithms::CohFDMTBoxcar::estimate_minimum_memory(
                    bcfg, Exec::cpu(1));
            auto b2                   = bcfg;
            b2.cfdmt.max_memory_bytes = min_b.budgeted();
            REQUIRE_NOTHROW(dmt::algorithms::CohFDMTBoxcar(b2, Exec::cpu(1)));
        }

        // P2-12 & P2-13: DDMT/SDMT estimate_minimum_memory + selected_path
        {
            const DDMTPlan plan(1200.0F, 1500.0F, 32, 1e-3F, 30.0F, 3.0F);
            const auto dmin =
                DDMT::estimate_minimum_memory(plan, 512, Exec::cpu(1));
            const auto smin =
                SDMT::estimate_minimum_memory(plan, 512, Exec::cpu(1));
            REQUIRE(!dmin.selected_path.empty());
            REQUIRE(!smin.selected_path.empty());
            DDMT d_eng(plan, Exec::cpu(1), 1, dmin.usage.total());
            SDMT s_eng(plan, Exec::cpu(1), 1, smin.usage.total());
            REQUIRE(d_eng.selected_path() == dmin.selected_path);
            REQUIRE(s_eng.selected_path() == smin.selected_path);
            REQUIRE_THROWS_AS(
                DDMT(plan, Exec::cpu(1), 1, dmin.usage.total() - 1),
                dmt::MemoryBudgetError);
            REQUIRE_THROWS_AS(
                SDMT(plan, Exec::cpu(1), 1, smin.usage.total() - 1),
                dmt::MemoryBudgetError);

            const FDMTPlan fplan(1200.0F, 1500.0F, 32, 256, 1e-3F, 32, 0, 1,
                                 "valid");
            BoxcarConfig bcfg{};
            bcfg.max_boxcar = 16;
            const auto b_est =
                FDMTBoxcar::estimate_memory(fplan, bcfg, true, Exec::cpu(1));
            FDMTBoxcar b_eng(fplan, bcfg, true, Exec::cpu(1));
            REQUIRE(!b_est.selected_path.empty());
            REQUIRE(b_est.selected_path == b_eng.selected_path());
        }
    }
}
