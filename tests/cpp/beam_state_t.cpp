#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "dmt/dmt.hpp"

#include "beam_state_cases.hpp"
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

using dmt::test::beam_state_cases::make_noise;
using dmt::test::beam_state_cases::reseal;
using dmt::test::beam_state_cases::same_candidates;
using dmt::test::beam_state_cases::slice_beam;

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

    SECTION("save() into a caller's buffer") {
        const auto want  = st1.save();
        const SizeType n = st1.serialized_bytes();
        REQUIRE(want.size() == n);
        constexpr std::byte kFill{0xA5};
        std::vector<std::byte> buf(n + 32, kFill);
        CHECK(st1.save(std::span(buf).first(n)) == n);
        CHECK(std::equal(want.begin(), want.end(), buf.begin()));
        std::ranges::fill(buf, kFill);
        CHECK(st1.save(std::span(buf)) == n);
        CHECK(std::equal(want.begin(), want.end(), buf.begin()));
        CHECK(std::all_of(buf.begin() + static_cast<std::ptrdiff_t>(n),
                          buf.end(), [](std::byte b) { return b == kFill; }));
        CHECK_THROWS_AS(st1.save(std::span(buf).first(n - 1)),
                        std::invalid_argument);
        CHECK_THROWS_AS(empty.save(std::span(buf)), std::invalid_argument);
    }

    SECTION("wrong-dtype FDMTBoxcar BeamState call fails before mode latch") {
        BoxcarConfig bcfg{};
        bcfg.max_boxcar    = 8;
        bcfg.detect_thresh = 6.0F;
        bcfg.input_nbits   = 32;
        FDMTBoxcar bc(plan1, bcfg, true, Exec::cpu(1), 1);
        auto bst = bc.create_beam_state();
        std::vector<uint8_t> bogus_packed(16 * 128, 0);
        REQUIRE_THROWS_AS(
            bc.execute(std::span<const uint8_t>(bogus_packed), bst),
            std::invalid_argument);
        // Mode latch must remain unset so a legacy call still succeeds.
        REQUIRE_NOTHROW(bc.execute(std::span<const float>(wf)));
        bc.reset_history();
        REQUIRE_THROWS_AS(
            bc.drain(std::span<const uint8_t>(bogus_packed), 64, bst),
            std::invalid_argument);
        REQUIRE_NOTHROW(bc.execute(std::span<const float>(wf)));
    }

    SECTION("FDMTBoxcar execute_batch noise-model budget error does not "
            "advance beam 0") {
        const FDMTPlan bplan(1000.0F, 1500.0F, 32, 256, 1e-3F, 64, 0, 1,
                             "valid");
        BoxcarConfig bcfg{};
        bcfg.max_boxcar     = 8;
        bcfg.detect_thresh  = 6.0F;
        bcfg.per_call_masks = false;
        FDMTBoxcar eng_a(bplan, bcfg, true, Exec::cpu(1), 1,
                         dmt::algorithms::kFDMTAutoFuse, 0, 0);
        const SizeType exact_budget = eng_a.get_memory_usage().budgeted();
        const SizeType chunk        = eng_a.get_chunk_nsamps();
        const SizeType fuse         = eng_a.get_fuse_levels();
        FDMTBoxcar eng_b(bplan, bcfg, true, Exec::cpu(1), 1, fuse, chunk,
                         exact_budget);

        auto sa0 = eng_a.create_beam_state();
        auto sb0 = eng_b.create_beam_state();
        REQUIRE(sa0.layout_id() == sb0.layout_id());

        const auto wf1 = make_noise(32 * 256, 911);
        std::vector<uint8_t> km(32, 1);
        km[0] = 0;
        (void)eng_a.execute(std::span<const float>(wf1), sa0, km);
        const auto blob = sa0.save();

        auto sb1 = eng_b.load_beam_state(blob);
        std::vector<float> wf2(2 * 32 * 256, 0.0F);
        std::vector<BeamState*> batch{&sb0, &sb1};
        REQUIRE_THROWS_AS(
            eng_b.execute_batch(std::span<const float>(wf2), batch),
            dmt::MemoryBudgetError);
        REQUIRE(sb0.stream_position() == 0);
    }

    SECTION("FDMTBoxcar per-state cached noise tables stay within budgeted()") {
        const FDMTPlan bplan(1000.0F, 1500.0F, 32, 256, 1e-3F, 64, 0, 1,
                             "valid");
        BoxcarConfig bcfg_decl{};
        bcfg_decl.max_boxcar     = 8;
        bcfg_decl.detect_thresh  = 6.0F;
        bcfg_decl.per_call_masks = true;
        const auto est_decl =
            FDMTBoxcar::estimate_memory(bplan, bcfg_decl, true, Exec::cpu(1), 1,
                                        dmt::algorithms::kFDMTAutoFuse, 0, 0);
        const SizeType tight_budget = est_decl.usage.budgeted();

        BoxcarConfig bcfg{};
        bcfg.max_boxcar     = 8;
        bcfg.detect_thresh  = 6.0F;
        bcfg.per_call_masks = false;
        FDMTBoxcar eng(bplan, bcfg, true, Exec::cpu(1), 1,
                       dmt::algorithms::kFDMTAutoFuse, est_decl.chunk_nsamps,
                       tight_budget);
        auto states    = eng.create_beam_states(6);
        const auto wf1 = make_noise(32 * 256, 922);
        for (SizeType k = 0; k < 6; ++k) {
            std::vector<uint8_t> km(32, 1);
            km[k] = 0;
            (void)eng.execute(std::span<const float>(wf1), states[k], km);
        }
        REQUIRE(eng.get_memory_usage().budgeted() <= tight_budget);
    }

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
    reseal(bad_flags);
    REQUIRE_THROWS_AS(eng1.load_beam_state(bad_flags), std::invalid_argument);

    // 64-bit aux_bytes overflow wrap on truncated buffer must throw cleanly
    // without reading out of bounds (B1).
    if (st1.payload_bytes() > 8) {
        constexpr SizeType kMinBytes = 64 + (25 * sizeof(std::uint64_t));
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

TEST_CASE("A rejected call leaves the engine free for either call mode",
          "[beam_state]") {
    constexpr SizeType kNchans = 16;
    constexpr SizeType kNsamps = 256;
    const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 32, 0, 1,
                        "valid");
    const DDMTPlan dplan(1200.0F, 1500.0F, kNchans, 1e-3F, 20.0F, 2.0F);
    const auto wf = make_noise(kNchans * kNsamps, 951);
    const std::vector<uint8_t> bytes(kNchans * kNsamps, 1);

    // `bad` must throw std::invalid_argument, then `good` (a BeamState call)
    // must work; a plain call that succeeds still locks BeamState calls out.
    const auto check = [&](auto& eng, const auto& bad, const auto& good,
                           const auto& plain) {
        auto state = eng.create_beam_state();
        REQUIRE_THROWS_AS(bad(eng), std::invalid_argument);
        CHECK_NOTHROW(good(eng, state));
        eng.reset_history();
        REQUIRE_NOTHROW(plain(eng));
        CHECK_THROWS_AS(good(eng, state), std::logic_error);
    };

    SECTION("DDMT, SDMT and DDMTFFT") {
        const auto run = [&](auto eng) {
            const SizeType ndm = dplan.get_dm_arr().size();
            check(
                eng,
                [&](auto& e) {
                    std::vector<float> out(1);
                    e.execute(wf, out);
                },
                [&](auto& e, BeamState& st) {
                    std::vector<float> out(ndm *
                                           e.get_output_nsamps(st, kNsamps));
                    e.execute(wf, out, st);
                },
                [&](auto& e) {
                    std::vector<float> out(ndm * e.get_output_nsamps(kNsamps));
                    e.execute(wf, out);
                });
        };
        run(DDMT(dplan, Exec::cpu(1), 1));
        run(SDMT(dplan, Exec::cpu(1), 1));
        run(DDMTFFT(dplan, Exec::cpu(1), 1));
    }

    SECTION("FDMT and FDMTFFT") {
        std::vector<float> out(plan.get_dmt_size());
        const auto run = [&](auto eng) {
            check(
                eng, [&](auto& e) { e.execute_tail(wf, 0, out); },
                [&](auto& e, BeamState& st) { e.execute(wf, out, st); },
                [&](auto& e) { e.execute(wf, out); });
        };
        run(FDMT(plan, true, Exec::cpu(1), 1));
        run(FDMTFFT(plan, true, Exec::cpu(1), 1, true));
    }

    SECTION("FDMTBoxcar and FDMTFFTBoxcar") {
        BoxcarConfig cfg{};
        cfg.max_boxcar    = 8;
        cfg.detect_thresh = 6.0F;
        const auto run    = [&](auto eng) {
            const std::span<const float> in(wf);
            check(
                eng,
                [&](auto& e) {
                    (void)e.execute(std::span<const uint8_t>(bytes));
                },
                [&](auto& e, BeamState& st) { (void)e.execute(in, st); },
                [&](auto& e) { (void)e.execute(in); });
        };
        run(FDMTBoxcar(plan, cfg, true, Exec::cpu(1), 1));
        run(FDMTFFTBoxcar(plan, cfg, true, Exec::cpu(1), 1, true));
    }
}

TEST_CASE("DDMTFFT checks the plan's bit depth before a BeamState call",
          "[beam_state][ddmt_fft]") {
    constexpr SizeType kNchans = 16;
    constexpr SizeType kNsamps = 256;
    using Catch::Matchers::ContainsSubstring;
    const auto wf = make_noise(kNchans * kNsamps, 952);

    SECTION("packed call on a float plan") {
        const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 20.0F, 2.0F);
        DDMTFFT eng(plan, Exec::cpu(1), 1);
        auto state = eng.create_beam_state();
        std::vector<float> out(plan.get_dm_arr().size() *
                               eng.get_output_nsamps(state, kNsamps));
        // As many bytes as the float block has, so the size check passes.
        const std::vector<uint8_t> packed(wf.size() * sizeof(float), 0);
        const std::span<const uint8_t> in(packed);
        CHECK_THROWS_WITH(eng.execute(in, kNsamps, out, state),
                          ContainsSubstring("nbits"));
        CHECK_THROWS_WITH(eng.execute_time_major(in, kNsamps, out, state),
                          ContainsSubstring("nbits"));
        CHECK_NOTHROW(eng.execute(wf, out));
    }
    SECTION("float call on a packed plan") {
        const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 20.0F, 2.0F, 0.0F,
                            8);
        DDMTFFT eng(plan, Exec::cpu(1), 1);
        auto state = eng.create_beam_state();
        std::vector<float> out(plan.get_dm_arr().size() *
                               eng.get_output_nsamps(state, kNsamps));
        CHECK_THROWS_WITH(eng.execute(wf, out, state),
                          ContainsSubstring("nbits"));
        const std::vector<uint8_t> packed(kNchans * kNsamps, 1);
        CHECK_NOTHROW(
            eng.execute(std::span<const uint8_t>(packed), kNsamps, out));
    }
}

TEST_CASE("BeamState checkpoints reject damaged data",
          "[beam_state][fdmt_boxcar]") {
    constexpr SizeType kNchans = 128;
    constexpr SizeType kNsamps = 1024;
    const FDMTPlan plan(700.0F, 1500.0F, kNchans, kNsamps, 1e-4F, 512, 0, 1,
                        "valid", 2);
    BoxcarConfig cfg{};
    cfg.max_boxcar     = 8;
    cfg.detect_thresh  = 6.0F;
    cfg.per_call_masks = true;
    // A subband search on the skewed path has a search latency, so its mask
    // history keeps more than one block.
    const auto least =
        FDMTBoxcar::estimate_minimum_memory(plan, cfg, true, Exec::cpu(1), 1);
    FDMTBoxcar eng(plan, cfg, true, Exec::cpu(1), 1,
                   dmt::algorithms::kFDMTAutoFuse, 0, least.max_memory_bytes);
    REQUIRE(eng.get_search_latency() > 0);
    auto state = eng.create_beam_state();
    for (uint32_t blk = 0; blk < 3; ++blk) {
        std::vector<uint8_t> mask(kNchans, 1);
        mask[blk]     = 0;
        const auto wf = make_noise(kNchans * kNsamps, 40 + blk);
        (void)eng.execute(std::span<const float>(wf), state, mask);
    }
    const auto good = state.save();
    REQUIRE(good.size() == state.serialized_bytes());
    REQUIRE_NOTHROW(eng.load_beam_state(good));
    const auto rejects = [&](const std::vector<std::byte>& blob) {
        REQUIRE_THROWS_AS(eng.load_beam_state(blob), std::invalid_argument);
    };

    // One flipped bit: scalars, payload, mask history.
    const SizeType stride = (good.size() / 512) | 1;
    for (SizeType i = 64; i < good.size(); i += stride) {
        auto bad = good;
        bad[i] ^= std::byte{0x10};
        rejects(bad);
    }
    // Sign bits of two neighbouring words.
    auto signs = good;
    signs[64 + 192 + 7] ^= std::byte{0x80};
    signs[64 + 192 + 15] ^= std::byte{0x80};
    rejects(signs);

    // Mask history that a valid checksum covers but no engine writes. It is
    // the last aux_bytes (header word at 48) before the checksum: a 24-byte
    // header (entry count at 16), then masks, then 24-byte entries that begin
    // with their first sample.
    constexpr SizeType kEntry = 24;
    std::uint64_t aux_bytes   = 0;
    std::memcpy(&aux_bytes, good.data() + 48, sizeof(aux_bytes));
    REQUIRE(aux_bytes > 0);
    const SizeType aux_end = good.size() - sizeof(std::uint64_t);
    const SizeType count_at =
        aux_end - static_cast<SizeType>(aux_bytes) + (4 * sizeof(uint32_t));
    std::uint32_t count = 0;
    std::memcpy(&count, good.data() + count_at, sizeof(count));
    REQUIRE(count >= 2);

    auto unordered = good;
    reseal(unordered);
    REQUIRE(unordered == good);
    const std::uint64_t late = 1ULL << 40U;
    std::memcpy(unordered.data() + aux_end - (2 * kEntry), &late, sizeof(late));
    reseal(unordered);
    rejects(unordered);

    auto oversized            = good;
    constexpr SizeType kExtra = 64;
    const std::vector<std::byte> last(
        good.begin() + static_cast<std::ptrdiff_t>(aux_end - kEntry),
        good.begin() + static_cast<std::ptrdiff_t>(aux_end));
    for (SizeType k = 0; k < kExtra; ++k) {
        oversized.insert(oversized.begin() +
                             static_cast<std::ptrdiff_t>(aux_end),
                         last.begin(), last.end());
    }
    count += static_cast<std::uint32_t>(kExtra);
    aux_bytes += kExtra * kEntry;
    std::memcpy(oversized.data() + count_at, &count, sizeof(count));
    std::memcpy(oversized.data() + 48, &aux_bytes, sizeof(aux_bytes));
    reseal(oversized);
    rejects(oversized);
}

TEST_CASE("Multibeam and boxcar scorer regressions",
          "[beam_state][fdmt_boxcar][regression]") {
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 512;
    const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                        "valid");

    SECTION("NaN/Inf with use_trapezoid=true produces identical zero false "
            "alarms across kKadane, kPrefix, kNone") {
        auto wf = make_noise(kNchans * kNsamps, 1001);
        dmt::test::set_float_bits(wf[(3 * kNsamps) + 120], 0x7FC00000U);
        dmt::test::set_float_bits(wf[(10 * kNsamps) + 260], 0x7F800000U);
        dmt::test::set_float_bits(wf[(20 * kNsamps) + 300], 0xFF800000U);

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
        REQUIRE(c_none.empty());
        REQUIRE(same_candidates(c_prefix, c_none));
        REQUIRE(same_candidates(c_kadane, c_none));
    }

    SECTION("Cold-prefix skip_cold_prefix=false kKadane == kPrefix == "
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
        FDMTBoxcar multi(plan, cfg, true, Exec::cpu(1), kB);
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
        std::vector<bool> saw_burst(kB, false);
        for (const auto& c : r1.candidates) {
            REQUIRE(c.beam_idx < kB);
            const SizeType target_dm = 8 + (c.beam_idx * 5);
            if (std::abs(static_cast<int>(c.dm_idx) -
                         static_cast<int>(target_dm)) <= 2) {
                saw_burst[c.beam_idx] = true;
            }
        }
        const auto r2 = multi.drain(wf, 128);
        REQUIRE(r2.candidates.size() <= cfg.max_candidates);
        for (const auto& c : r2.candidates) {
            REQUIRE(c.beam_idx < kB);
            const SizeType target_dm = 8 + (c.beam_idx * 5);
            if (std::abs(static_cast<int>(c.dm_idx) -
                         static_cast<int>(target_dm)) <= 2) {
                saw_burst[c.beam_idx] = true;
            }
        }
        for (SizeType b = 0; b < kB; ++b) {
            INFO("beam=" << b);
            REQUIRE(saw_burst[b]);
        }
    }

    SECTION("CPU skewed-window FDMT multibeam nbeams=3 parity vs solo") {
        // Construct a plan whose tree history exceeds a tight budget so CPU
        // selects the skewed-window path, and verify nbeams=3 matches 3 solos.
        // Keep 2 threads here: this is the only case that reaches the coarse
        // beam split.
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

TEST_CASE("BeamState packed inputs, time-major DDMT, and subband FDMTBoxcar "
          "CPU parity",
          "[beam_state][packed][cpu]") {
    namespace test             = dmt::test;
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;
    constexpr SizeType kBeams  = 3;

    auto pack_batches = [](SizeType nbeams, SizeType nchans, SizeType nsamps,
                           SizeType nbits, uint32_t seed) {
        std::vector<std::vector<uint8_t>> per_beam(nbeams);
        std::vector<uint8_t> flat;
        for (SizeType b = 0; b < nbeams; ++b) {
            per_beam[b] =
                test::random_packed(nchans, nsamps, nbits, seed + b).packed;
            flat.insert(flat.end(), per_beam[b].begin(), per_beam[b].end());
        }
        return std::pair{std::move(per_beam), std::move(flat)};
    };

    SECTION("4-bit SDMT and 16-bit DDMT packed BeamState parity") {
        auto run_ddmt_packed = [&](auto make_eng, SizeType nbits) {
            const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F,
                                0.0F, nbits);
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
                                                     nbits, 8100 + (blk * 10));
                const SizeType nout =
                    shared.get_output_nsamps(states[0], kNsamps);
                std::vector<int32_t> got(kBeams * ndm * nout, 0);
                shared.execute_batch(std::span<const uint8_t>(flat), kNsamps,
                                     got, ptrs);
                for (SizeType b = 0; b < kBeams; ++b) {
                    std::vector<int32_t> ref(ndm * nout, 0);
                    solos[b].execute(std::span<const uint8_t>(per_beam[b]),
                                     kNsamps, ref);
                    REQUIRE(slice_beam(got, b, ndm * nout) == ref);
                }
            }
            const auto blob = states[1].save();
            auto fresh      = make_eng(plan);
            auto st1        = fresh.load_beam_state(blob);
            auto next =
                test::random_packed(kNchans, kNsamps, nbits, 8199).packed;
            const SizeType nout = fresh.get_output_nsamps(st1, kNsamps);
            std::vector<int32_t> got(ndm * nout, 0), ref(ndm * nout, 0);
            fresh.execute(std::span<const uint8_t>(next), kNsamps, got, st1);
            solos[1].execute(std::span<const uint8_t>(next), kNsamps, ref);
            REQUIRE(got == ref);
        };
        run_ddmt_packed(
            [](const DDMTPlan& p) { return SDMT(p, Exec::cpu(1), 1); }, 4);
        run_ddmt_packed(
            [](const DDMTPlan& p) { return DDMT(p, Exec::cpu(1), 1); }, 16);
    }

    SECTION("4-bit FDMT, 4-bit FDMTFFT, and 16-bit FDMTFFT packed BeamState") {
        const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                            "valid");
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
                                                     nbits, 8200 + (blk * 10));
                std::vector<float> got(kBeams * dsz, 0.0F);
                shared.execute_batch(std::span<const uint8_t>(flat), nbits, got,
                                     ptrs);
                for (SizeType b = 0; b < kBeams; ++b) {
                    std::vector<float> ref(dsz, 0.0F);
                    solos[b].execute(std::span<const uint8_t>(per_beam[b]),
                                     nbits, ref);
                    REQUIRE(slice_beam(got, b, dsz) == ref);
                }
            }
            const auto blob = states[2].save();
            auto fresh      = make_eng();
            auto st2        = fresh.load_beam_state(blob);
            auto next =
                test::random_packed(kNchans, kNsamps, nbits, 8299).packed;
            std::vector<float> got(dsz, 0.0F), ref(dsz, 0.0F);
            fresh.execute(std::span<const uint8_t>(next), nbits, got, st2);
            solos[2].execute(std::span<const uint8_t>(next), nbits, ref);
            REQUIRE(got == ref);
        };
        run_fdmt_packed([&] { return FDMT(plan, true, Exec::cpu(1), 1); }, 4);
        run_fdmt_packed(
            [&] { return FDMTFFT(plan, true, Exec::cpu(1), 1, true); }, 4);
        run_fdmt_packed(
            [&] { return FDMTFFT(plan, true, Exec::cpu(1), 1, true); }, 16);
    }

    SECTION("4-bit DDMTFFT packed BeamState parity") {
        const DDMTPlan plan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F, 0.0F, 4);
        const SizeType ndm = plan.get_dm_arr().size();
        DDMTFFT shared(plan, Exec::cpu(1), 1);
        auto states = shared.create_beam_states(kBeams);
        std::vector<DDMTFFT> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.emplace_back(plan, Exec::cpu(1), 1);
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        for (uint32_t blk = 0; blk < 2; ++blk) {
            auto [per_beam, flat] =
                pack_batches(kBeams, 16, kNsamps, 4, 8300 + (blk * 10));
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
        DDMTFFT fresh(plan, Exec::cpu(1), 1);
        auto st0            = fresh.load_beam_state(blob);
        auto next           = test::random_packed(16, kNsamps, 4, 8399).packed;
        const SizeType nout = fresh.get_output_nsamps(st0, kNsamps);
        std::vector<float> got(ndm * nout, 0.0F), ref(ndm * nout, 0.0F);
        fresh.execute(std::span<const uint8_t>(next), kNsamps, got, st0);
        solos[0].execute(std::span<const uint8_t>(next), kNsamps, ref);
        REQUIRE(got == ref);
    }

    SECTION("4-bit FDMTFFTBoxcar packed BeamState parity") {
        const FDMTPlan plan(1200.0F, 1500.0F, 16, 512, 1e-3F, 32, 0, 1,
                            "valid");
        BoxcarConfig cfg{};
        cfg.max_boxcar    = 16;
        cfg.detect_thresh = 5.0F;
        cfg.input_nbits   = 4;
        cfg.input_mean    = 7.0F;
        cfg.noise_sigma   = 2.0F;
        FDMTFFTBoxcar shared(plan, cfg, true, Exec::cpu(1), 1, true);
        auto states = shared.create_beam_states(kBeams);
        std::vector<FDMTFFTBoxcar> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.emplace_back(plan, cfg, true, Exec::cpu(1), 1, true);
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        auto make_burst_packed = [&](uint32_t seed, SizeType dm) {
            auto wf = make_noise(16 * 512, seed);
            for (float& v : wf) {
                v *= cfg.noise_sigma;
            }
            dmt::algorithms::add_frb_track(wf, plan, dm, 3.0F * cfg.noise_sigma,
                                           180, 4);
            std::vector<uint32_t> codes(wf.size());
            for (SizeType i = 0; i < wf.size(); ++i) {
                codes[i] = static_cast<uint32_t>(std::clamp(
                    std::round(cfg.input_mean + wf[i]), 0.0F, 15.0F));
            }
            return test::pack_rows(codes, 16, 512, 4);
        };
        for (uint32_t blk = 0; blk < 2; ++blk) {
            std::vector<std::vector<uint8_t>> per_beam(kBeams);
            std::vector<uint8_t> flat;
            for (SizeType b = 0; b < kBeams; ++b) {
                per_beam[b] =
                    make_burst_packed(8400 + (blk * 10) + b, 4 + (b * 4));
                flat.insert(flat.end(), per_beam[b].begin(), per_beam[b].end());
            }
            shared.execute_batch(std::span<const uint8_t>(flat), ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                const auto ref =
                    solos[b].execute(std::span<const uint8_t>(per_beam[b]));
                REQUIRE(!ref.candidates.empty());
                REQUIRE(same_candidates(states[b].result()->candidates,
                                        ref.candidates));
            }
        }
        const auto blob = states[1].save();
        FDMTFFTBoxcar fresh(plan, cfg, true, Exec::cpu(1), 1, true);
        auto st1       = fresh.load_beam_state(blob);
        const auto nxt = make_burst_packed(8499, 8);
        const auto g1  = fresh.execute(std::span<const uint8_t>(nxt), st1);
        const auto r1  = solos[1].execute(std::span<const uint8_t>(nxt));
        REQUIRE(same_candidates(g1.candidates, r1.candidates));
        REQUIRE(same_candidates(fresh.drain(st1).candidates,
                                solos[1].drain().candidates));
    }

    SECTION("Time-major batches match per-beam calls") {
        const auto run = [&]<typename Calls>() {
            const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F,
                                0.0F, 8);
            const DDMTPlan plan4(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F, 0.0F,
                                 4);
            const FDMTPlan fplan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64,
                                 0, 1, "valid");
            const auto ddmt_elems = [&](const auto& eng, const BeamState& st) {
                return eng.get_plan().get_dm_arr().size() *
                       eng.get_output_nsamps(st, kNsamps);
            };
            using test::beam_state_cases::check_time_major_batch;
            check_time_major_batch<int32_t, Calls>(
                [&] { return DDMT(plan, Exec::cpu(1), 1); }, ddmt_elems,
                kNchans, kNsamps, 8, kNsamps);
            check_time_major_batch<int32_t, Calls>(
                [&] { return SDMT(plan, Exec::cpu(1), 1); }, ddmt_elems,
                kNchans, kNsamps, 8, kNsamps);
            check_time_major_batch<float, Calls>(
                [&] { return DDMTFFT(plan4, Exec::cpu(1), 1); }, ddmt_elems, 16,
                kNsamps, 4, kNsamps);
            for (const SizeType nbits : {SizeType{4}, SizeType{16}}) {
                check_time_major_batch<float, Calls>(
                    [&] { return FDMTFFT(fplan, true, Exec::cpu(1), 1, true); },
                    [&](const auto&, const auto&) {
                        return fplan.get_dmt_size();
                    },
                    kNchans, kNsamps, nbits, nbits);
            }
        };
        run.template operator()<test::beam_state_cases::HostTimeMajorCalls>();
    }

    SECTION("FDMTBoxcar subband_depth=2 BeamState parity and save/load") {
        const FDMTPlan plan(1200.0F, 1500.0F, kNchans, 512, 1e-3F, 64, 0, 1,
                            "valid", 2);
        BoxcarConfig cfg{};
        cfg.max_boxcar    = 16;
        cfg.detect_thresh = 5.5F;
        FDMTBoxcar shared(plan, cfg, true, Exec::cpu(1), 1);
        auto states = shared.create_beam_states(kBeams);
        std::vector<FDMTBoxcar> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.emplace_back(plan, cfg, true, Exec::cpu(1), 1);
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        for (uint32_t blk = 0; blk < 2; ++blk) {
            auto wf = make_noise(kBeams * kNchans * 512, 8600 + blk);
            for (SizeType b = 0; b < kBeams; ++b) {
                auto sl = slice_beam(wf, b, kNchans * 512);
                dmt::algorithms::add_frb_track(sl, plan, 6 + (b * 5), 3.0F, 160,
                                               4);
                std::copy(sl.begin(), sl.end(),
                          wf.begin() +
                              static_cast<std::ptrdiff_t>(b * kNchans * 512));
            }
            shared.execute_batch(wf, ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                const auto ref =
                    solos[b].execute(slice_beam(wf, b, kNchans * 512));
                REQUIRE(!ref.candidates.empty());
                REQUIRE(same_candidates(states[b].result()->candidates,
                                        ref.candidates));
            }
        }
        const auto blob = states[1].save();
        FDMTBoxcar fresh(plan, cfg, true, Exec::cpu(1), 1);
        auto st1       = fresh.load_beam_state(blob);
        const auto nxt = make_noise(kNchans * 512, 8699);
        const auto g1  = fresh.execute(nxt, st1);
        const auto r1  = solos[1].execute(nxt);
        REQUIRE(same_candidates(g1.candidates, r1.candidates));
        REQUIRE(same_candidates(fresh.drain(st1).candidates,
                                solos[1].drain().candidates));
    }
}

TEST_CASE("BeamState skewed-path CPU parity", "[beam_state][cpu]") {
    SECTION("FDMT") {
        dmt::test::beam_state_cases::check_skewed_fdmt(Exec::cpu(1));
    }
    SECTION("FDMTBoxcar") {
        dmt::test::beam_state_cases::check_skewed_boxcar(Exec::cpu(1));
    }
}

TEST_CASE("BeamState and streaming regressions (CPU)",
          "[beam_state][regression][cpu]") {
    namespace test = dmt::test;

    SECTION("Version macros match build_info()") {
        STATIC_REQUIRE(DMT_VERSION_MAJOR >= 0);
        STATIC_REQUIRE(DMT_VERSION_MINOR >= 0);
        STATIC_REQUIRE(DMT_VERSION_PATCH >= 0);
        REQUIRE(dmt::build_info().version == DMT_VERSION_STRING);
    }

    SECTION("CPU FDMTBoxcar packed 4/8-bit BeamState unmasked->masked and "
            "reload") {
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
                // A result view lasts until the next call: copy each one.
                const auto keep = [&](const dmt::CandidateResultView& r) {
                    ref_all[b].insert(ref_all[b].end(), r.candidates.begin(),
                                      r.candidates.end());
                };
                keep(solo.execute(std::span<const uint8_t>(b0_beams[b])));
                keep(solo.execute(std::span<const uint8_t>(b1_beams[b]),
                                  std::span<const uint8_t>(
                                      masks.data() + (b * kNchans), kNchans)));
                keep(solo.drain());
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
                REQUIRE(!ref_all[b].empty());
                REQUIRE(same_candidates(got_all[b], ref_all[b]));
            }

            // Save masked packed state mid-pulse, load into fresh engine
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
                REQUIRE(!ref_r.empty());
                REQUIRE(same_candidates(got_r, ref_r));
            }
        }
    }

    SECTION("CPU FDMT mixed-width narrowing matches float reference") {
        const SizeType nchans = 32;
        const SizeType nsamps = 256;
        const float bound     = (0.5F * static_cast<float>(nchans)) + 1.0F;
        for (const float chan_dm : {0.0F, 20.0F}) {
            const FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 1e-3F, 64, 0,
                                1, "valid", 0, chan_dm);
            const SizeType dsz = plan.get_dmt_size();
            for (const SizeType fuse :
                 {SizeType{0}, dmt::algorithms::kFDMTAutoFuse}) {
                for (const bool int_tree : {true, false}) {
                    DYNAMIC_SECTION("chan_dm=" << chan_dm << " fuse=" << fuse
                                               << " int_tree=" << int_tree) {
                        FDMT eng(plan, true, Exec::cpu(1), 1, fuse, int_tree);
                        FDMT ref(plan, true, Exec::cpu(1), 1, 0, false);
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
                        const std::vector<uint8_t> wf_u8_200(nchans * nsamps,
                                                             200);
                        const std::vector<float> wf_f_200(nchans * nsamps,
                                                          200.0F);
                        const std::vector<uint8_t> wf_u1_0(
                            nchans * test::packed_row_bytes(nsamps, 1), 0);
                        eng.execute(std::span<const uint8_t>(wf_u8_200), 8,
                                    got);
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
                            nchans * test::packed_row_bytes(nsamps, 16), 0);
                        for (SizeType i = 0; i < nchans * nsamps; ++i) {
                            const uint16_t v  = 60000U;
                            wf_u16_60k[2 * i] = static_cast<uint8_t>(v & 0xFFU);
                            wf_u16_60k[(2 * i) + 1] =
                                static_cast<uint8_t>(v >> 8U);
                        }
                        const std::vector<float> wf_f_60k(nchans * nsamps,
                                                          60000.0F);
                        eng.execute(std::span<const uint8_t>(wf_u16_60k), 16,
                                    got);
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

    SECTION("CPU FDMT BeamState preserves width record across beams and "
            "save/load") {
        const SizeType nchans = 32;
        const SizeType nsamps = 256;
        const FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 1e-3F, 64, 0, 1,
                            "valid");
        const SizeType dsz = plan.get_dmt_size();
        const float bound  = (0.5F * static_cast<float>(nchans)) + 1.0F;
        const std::vector<uint8_t> wf_u8_200(nchans * nsamps, 200);
        const std::vector<float> wf_f_200(nchans * nsamps, 200.0F);
        const std::vector<uint8_t> wf_u1_0(
            nchans * test::packed_row_bytes(nsamps, 1), 0);
        const std::vector<uint8_t> wf_u1_1(
            nchans * test::packed_row_bytes(nsamps, 1), 0xFFU);
        const std::vector<float> wf_f_1000(nchans * nsamps, 1000.0F);
        const std::vector<uint8_t> wf_u8_0(nchans * nsamps, 0);
        const std::vector<float> wf_f_0(nchans * nsamps, 0.0F);

        for (const SizeType fuse :
             {SizeType{0}, dmt::algorithms::kFDMTAutoFuse}) {
            DYNAMIC_SECTION("fuse=" << fuse) {
                FDMT shared(plan, true, Exec::cpu(1), 1, fuse, true);
                FDMT solo_a(plan, true, Exec::cpu(1), 1, fuse, true);
                FDMT ref_f(plan, true, Exec::cpu(1), 1, 0, false);

                // Case 1: Beam A 8-bit 200 -> Beam B 1-bit -> Beam A 1-bit 0
                auto st_a = shared.create_beam_state(BeamStorage::kHost);
                auto st_b = shared.create_beam_state(BeamStorage::kHost);
                std::vector<float> out_a(dsz), out_b(dsz), out_solo(dsz),
                    out_ref(dsz);
                shared.execute(std::span<const uint8_t>(wf_u8_200), 8, out_a,
                               st_a);
                solo_a.execute(std::span<const uint8_t>(wf_u8_200), 8,
                               out_solo);
                ref_f.execute(wf_f_200, out_ref);
                shared.execute(std::span<const uint8_t>(wf_u1_1), 1, out_b,
                               st_b);
                const auto blob_a = st_a.save();

                shared.execute(std::span<const uint8_t>(wf_u1_0), 1, out_a,
                               st_a);
                solo_a.execute(std::span<const uint8_t>(wf_u1_0), 1, out_solo);
                ref_f.execute(wf_f_0, out_ref);
                REQUIRE_THAT(out_a, Catch::Matchers::Equals(out_solo));
                for (SizeType i = 0; i < dsz; ++i) {
                    REQUIRE(std::abs(out_a[i] - out_ref[i]) <= bound);
                }

                // Reload into fresh engine and finish second block
                FDMT fresh(plan, true, Exec::cpu(1), 1, fuse, true);
                auto st_reloaded =
                    fresh.load_beam_state(blob_a, BeamStorage::kHost);
                std::vector<float> out_reloaded(dsz);
                fresh.execute(std::span<const uint8_t>(wf_u1_0), 1,
                              out_reloaded, st_reloaded);
                REQUIRE_THAT(out_reloaded, Catch::Matchers::Equals(out_solo));

                // Corrupted width word 13 (2^40) must throw invalid_argument
                auto bad_blob        = blob_a;
                const uint64_t bogus = uint64_t{1} << 40U;
                std::memcpy(bad_blob.data() + 64 + (13 * sizeof(uint64_t)),
                            &bogus, sizeof(bogus));
                reseal(bad_blob);
                REQUIRE_THROWS_AS(
                    fresh.load_beam_state(bad_blob, BeamStorage::kHost),
                    std::invalid_argument);

                // Case 2: Beam A float 1000 -> Beam B 1-bit -> Beam A 8-bit 0
                shared.reset_history(st_a);
                solo_a.reset_history();
                ref_f.reset_history();
                shared.execute(wf_f_1000, out_a, st_a);
                solo_a.execute(wf_f_1000, out_solo);
                ref_f.execute(wf_f_1000, out_ref);
                shared.execute(std::span<const uint8_t>(wf_u1_1), 1, out_b,
                               st_b);
                const auto blob_f = st_a.save();

                shared.execute(std::span<const uint8_t>(wf_u8_0), 8, out_a,
                               st_a);
                solo_a.execute(std::span<const uint8_t>(wf_u8_0), 8, out_solo);
                ref_f.execute(wf_f_0, out_ref);
                REQUIRE_THAT(out_a, Catch::Matchers::Equals(out_solo));
                for (SizeType i = 0; i < dsz; ++i) {
                    REQUIRE(std::abs(out_a[i] - out_ref[i]) <= bound);
                }

                auto st_rf = fresh.load_beam_state(blob_f, BeamStorage::kHost);
                fresh.execute(std::span<const uint8_t>(wf_u8_0), 8,
                              out_reloaded, st_rf);
                REQUIRE_THAT(out_reloaded, Catch::Matchers::Equals(out_solo));
            }
        }

        // FDMTBoxcar save/load after two blocks must not throw (word clash
        // guard)
        BoxcarConfig bcfg{};
        bcfg.max_boxcar    = 8;
        bcfg.detect_thresh = 6.0F;
        bcfg.input_nbits   = 8;
        bcfg.input_mean    = 128.0F;
        bcfg.noise_sigma   = 16.0F;
        FDMTBoxcar bc(plan, bcfg, true, Exec::cpu(1), 1);
        auto b_st = bc.create_beam_state(BeamStorage::kHost);
        (void)bc.execute(std::span<const uint8_t>(wf_u8_200), b_st);
        (void)bc.execute(std::span<const uint8_t>(wf_u8_0), b_st);
        const auto bc_blob = b_st.save();
        FDMTBoxcar bc2(plan, bcfg, true, Exec::cpu(1), 1);
        REQUIRE_NOTHROW(bc2.load_beam_state(bc_blob, BeamStorage::kHost));
    }

    SECTION("layout_id config discrimination and scalar bounds") {
        const FDMTPlan plan(1200.0F, 1500.0F, 32, 256, 1e-3F, 32, 0, 1,
                            "valid");
        const FDMTPlan plan_long(1200.0F, 1500.0F, 32, 512, 1e-3F, 32, 0, 1,
                                 "valid");
        const FDMTPlan plan_dm(1200.0F, 1500.0F, 32, 256, 1e-3F, 40, 0, 1,
                               "valid");
        BoxcarConfig base_cfg{};
        base_cfg.max_boxcar    = 16;
        base_cfg.wtsp          = 1.5F;
        base_cfg.detect_thresh = 6.0F;
        base_cfg.noise_sigma   = 1.0F;
        base_cfg.input_mean    = 0.0F;

        std::vector<uint8_t> kill(32, 1);
        kill[5] = 0;

        auto check_one_field_table = [&](auto make_eng) {
            auto base      = make_eng(plan, base_cfg, {});
            const auto blb = base.create_beam_state().save();

            auto reject_cfg = [&](const char* field, auto mutate) {
                INFO("field=" << field);
                auto c = base_cfg;
                mutate(c);
                auto other = make_eng(plan, c, {});
                REQUIRE_THROWS_AS(other.load_beam_state(blb),
                                  std::invalid_argument);
            };
            reject_cfg("detect_thresh",
                       [](BoxcarConfig& c) { c.detect_thresh = 7.0F; });
            reject_cfg("noise_sigma",
                       [](BoxcarConfig& c) { c.noise_sigma = 2.0F; });
            {
                INFO("field=input_mean");
                auto cp        = base_cfg;
                cp.input_nbits = 8;
                cp.input_mean  = 100.0F;
                cp.noise_sigma = 8.0F;
                auto base_p    = make_eng(plan, cp, {});
                const auto pbl = base_p.create_beam_state().save();
                cp.input_mean  = 101.0F;
                auto other_p   = make_eng(plan, cp, {});
                REQUIRE_THROWS_AS(other_p.load_beam_state(pbl),
                                  std::invalid_argument);
            }
            reject_cfg("max_boxcar",
                       [](BoxcarConfig& c) { c.max_boxcar = 32; });
            reject_cfg("wtsp", [](BoxcarConfig& c) { c.wtsp = 2.0F; });
            reject_cfg("use_trapezoid", [](BoxcarConfig& c) {
                c.use_trapezoid = !c.use_trapezoid;
            });
            reject_cfg("skip_cold_prefix", [](BoxcarConfig& c) {
                c.skip_cold_prefix = !c.skip_cold_prefix;
            });
            {
                INFO("field=kill_mask");
                auto other = make_eng(plan, base_cfg, kill);
                REQUIRE_THROWS_AS(other.load_beam_state(blb),
                                  std::invalid_argument);
            }
            {
                INFO("field=dm_grid");
                auto other = make_eng(plan_dm, base_cfg, {});
                REQUIRE_THROWS_AS(other.load_beam_state(blb),
                                  std::invalid_argument);
            }
            {
                INFO("field=nsamps");
                auto other = make_eng(plan_long, base_cfg, {});
                REQUIRE_THROWS_AS(other.load_beam_state(blb),
                                  std::invalid_argument);
            }
        };

        check_one_field_table([](const FDMTPlan& p, const BoxcarConfig& c,
                                 std::span<const uint8_t> km) {
            return FDMTBoxcar(p, c, true, Exec::cpu(1), 1,
                              dmt::algorithms::kFDMTAutoFuse, 0,
                              dmt::algorithms::kFDMTDefaultMaxMemory, km);
        });
        check_one_field_table([](const FDMTPlan& p, const BoxcarConfig& c,
                                 std::span<const uint8_t> km) {
            return FDMTFFTBoxcar(p, c, true, Exec::cpu(1), 1, true,
                                 dmt::algorithms::kFDMTDefaultMaxMemory, km);
        });

        // Corrupted scalar words (2^40) rejected on load_beam_state().
        constexpr uint64_t kHuge = uint64_t{1} << 40;
        const DDMTPlan dplan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F);
        {
            DDMT eng(dplan, Exec::cpu(1), 1);
            auto blob = eng.create_beam_state().save();
            std::memcpy(blob.data() + 64, &kHuge, sizeof(kHuge)); // words[0]
            reseal(blob);
            REQUIRE_THROWS_AS(eng.load_beam_state(blob), std::invalid_argument);
        }
        {
            DDMTFFT eng(dplan, Exec::cpu(1), 1);
            auto blob = eng.create_beam_state().save();
            std::memcpy(blob.data() + 64, &kHuge, sizeof(kHuge)); // words[0]
            reseal(blob);
            REQUIRE_THROWS_AS(eng.load_beam_state(blob), std::invalid_argument);
            auto blob2 = eng.create_beam_state().save();
            std::memcpy(blob2.data() + 72, &kHuge, sizeof(kHuge)); // words[1]
            reseal(blob2);
            REQUIRE_THROWS_AS(eng.load_beam_state(blob2),
                              std::invalid_argument);
        }
        {
            FDMTFFT eng(plan, true, Exec::cpu(1), 1);
            auto blob = eng.create_beam_state().save();
            std::memcpy(blob.data() + 64, &kHuge, sizeof(kHuge)); // words[0]
            reseal(blob);
            REQUIRE_THROWS_AS(eng.load_beam_state(blob), std::invalid_argument);
        }
        {
            // Skewed CPU FDMT words[3] (saved_elem)
            const FDMTPlan splan(700.0F, 1500.0F, 128, 1024, 1e-4F, 512, 0, 1,
                                 "valid");
            const auto min_e =
                FDMT::estimate_minimum_memory(splan, true, Exec::cpu(1), 1);
            FDMT eng(splan, true, Exec::cpu(1), 1,
                     dmt::algorithms::kFDMTAutoFuse, false, 0,
                     min_e.max_memory_bytes);
            REQUIRE(eng.selected_path().find("skewed") != std::string::npos);
            auto blob = eng.create_beam_state().save();
            std::memcpy(blob.data() + 64 + (3 * 8), &kHuge, sizeof(kHuge));
            reseal(blob);
            REQUIRE_THROWS_AS(eng.load_beam_state(blob), std::invalid_argument);
        }
    }

    SECTION("Mode latch validation order, save_history(), and "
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

        // FDMTFFT reserved header words[6..9]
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

        // Null BeamState* throws invalid_argument without dereferencing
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

    SECTION("Minimum memory and selected_path contracts") {
        // CPU FDMT multi-beam stepper at estimate_memory().usage.total()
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

        // CPU DDMTFFT 8-bit at estimate_minimum_memory()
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

        // CPU CohFDMT & CohFDMTBoxcar explicit block_nsamps + auto nbin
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

        // DDMT/SDMT estimate_minimum_memory + selected_path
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
