// FDMTBoxcar and FDMTFFTBoxcar overflow policy
// (OverflowPolicy::kKeepBrightest): keeps each row's max_cands_per_dm brightest
// candidates of a call, then the call's max_candidates brightest of those.
// Checked against the full candidate set of an unlimited run, call by call, on
// CPU and (when built) GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <catch2/matchers/catch_matchers_string.hpp>

#include "fdmt_boxcar_overflow_reference.hpp"
#include "test_helpers.hpp"

using namespace boxcar_test;

namespace {

using Pairs = std::vector<std::pair<SizeType, SizeType>>; // (q, K)

template <typename Run>
SizeType check_keep(Run run, const BoxcarConfig& base, const Pairs& pairs) {
    auto open             = base;
    open.max_candidates   = SizeType{1} << 20;
    open.max_cands_per_dm = 0;
    const Calls all       = run(open, nullptr);
    SizeType total        = 0;
    for (const auto& c : all) {
        total += c.size();
    }
    for (const auto& [q, k] : pairs) {
        auto cfg             = base;
        cfg.overflow_policy  = OverflowPolicy::kKeepBrightest;
        cfg.max_cands_per_dm = q;
        cfg.max_candidates   = k;
        std::vector<CandidateCounts> counts;
        const Calls kept = run(cfg, &counts);
        REQUIRE(kept.size() == all.size());
        for (SizeType i = 0; i < all.size(); ++i) {
            INFO("q " << q << " K " << k << " call " << i);
            CandidateCounts want;
            require_same(kept[i], keep_brightest(all[i], q, k, want));
            CHECK(counts[i].total_detected == want.total_detected);
            CHECK(counts[i].emitted_count == want.emitted_count);
            CHECK(counts[i].dropped_per_dm == want.dropped_per_dm);
            CHECK(counts[i].dropped_global == want.dropped_global);
        }
    }
    return total;
}

template <typename Run>
SizeType
check_keep_by_width(Run run, const BoxcarConfig& base, const Pairs& pairs) {
    auto open             = base;
    open.max_candidates   = SizeType{1} << 20;
    open.max_cands_per_dm = 0;
    const Calls all       = run(open, nullptr);
    SizeType total        = 0;
    for (const auto& c : all) {
        total += c.size();
    }
    for (const auto& [q, k] : pairs) {
        auto cfg             = base;
        cfg.overflow_policy  = OverflowPolicy::kKeepBrightestByWidth;
        cfg.max_cands_per_dm = q;
        cfg.max_candidates   = k;
        std::vector<CandidateCounts> counts;
        const Calls kept = run(cfg, &counts);
        REQUIRE(kept.size() == all.size());
        for (SizeType i = 0; i < all.size(); ++i) {
            INFO("by-width q " << q << " K " << k << " call " << i);
            CandidateCounts want;
            require_same(kept[i], keep_brightest_by_width(
                                      all[i], cfg.max_boxcar, q, k, want));
            CHECK(counts[i].total_detected == want.total_detected);
            CHECK(counts[i].emitted_count == want.emitted_count);
            CHECK(counts[i].dropped_per_dm == want.dropped_per_dm);
            CHECK(counts[i].dropped_global == want.dropped_global);
        }
    }
    return total;
}

std::vector<std::vector<uint8_t>> to_codes(
    const std::vector<std::vector<float>>& input, float scale, float mean) {
    std::vector<std::vector<uint8_t>> out;
    for (const auto& b : input) {
        std::vector<uint8_t> codes(b.size());
        for (SizeType i = 0; i < b.size(); ++i) {
            codes[i] = static_cast<uint8_t>(
                std::clamp(std::lround((b[i] * scale) + mean), 0L, 255L));
        }
        out.push_back(std::move(codes));
    }
    return out;
}

void check_overflow_core(Exec exec, bool is_gpu) {
    const Pairs pairs     = {{3, 1U << 20}, {3, 150}, {1, 40}, {50, 300}};
    const SizeType nsamps = is_gpu ? 2048 : 512;
    for (const SizeType depth : {SizeType{0}, SizeType{1}}) {
        const plans::FDMTPlan plan(700, 1200, 16, nsamps, 0.001F,
                                   std::vector<IndexType>{0, 3, 9, 20, 41},
                                   "valid", depth);
        const auto input = waterfalls(plan, 2, 3);
        const auto codes = to_codes(input, 16.0F, 64.0F);
        const std::vector<SizeType> chunks =
            is_gpu ? std::vector<SizeType>{64, 512, plan.get_nsamps()}
                   : std::vector<SizeType>{0};
        for (const bool packed : {false, true}) {
            for (const auto mode :
                 {PeakFindingMode::kContiguousPeakPerWidth,
                  PeakFindingMode::kContiguousPeakAcrossWidths,
                  PeakFindingMode::kAllAboveThreshold}) {
                for (const SizeType chunk : chunks) {
                    DYNAMIC_SECTION("depth "
                                    << depth << " packed " << packed << " mode "
                                    << static_cast<int>(mode) << " chunk "
                                    << chunk) {
                        BoxcarConfig cfg;
                        cfg.max_boxcar    = 9;
                        cfg.wtsp          = 1.5F;
                        cfg.detect_thresh = 2.0F;
                        cfg.peak_mode     = mode;
                        if (packed) {
                            cfg.input_nbits = 8;
                            cfg.input_mean  = 64.0F;
                            cfg.noise_sigma = 16.0F;
                        }
                        const auto run = [&](const BoxcarConfig& c,
                                             std::vector<CandidateCounts>* n) {
                            FDMTBoxcar s(plan, c, true, exec, 2,
                                         algorithms::kFDMTAutoFuse, chunk);
                            return packed ? run_calls(s, codes, n)
                                          : run_calls(s, input, n);
                        };
                        CHECK(check_keep(run, cfg, pairs) > 400);
                        if (is_gpu && packed) {
                            auto keep = cfg;
                            keep.overflow_policy =
                                OverflowPolicy::kKeepBrightest;
                            keep.max_cands_per_dm = 3;
                            keep.max_candidates   = 150;
                            FDMTBoxcar cpu(plan, keep, true, Exec::cpu(), 2);
                            const auto expected = run_calls(cpu, codes);
                            const auto actual   = run(keep, nullptr);
                            for (SizeType i = 0; i < actual.size(); ++i) {
                                require_same(actual[i], expected[i]);
                            }
                        }
                    }
                }
            }
        }
    }
}

void check_fft_overflow(Exec exec) {
    const plans::FDMTPlan plan(700, 1200, 16, 512, 0.001F,
                               std::vector<IndexType>{0, 3, 9, 20, 41});
    const auto input = waterfalls(plan, 1, 3);
    BoxcarConfig cfg;
    cfg.max_boxcar    = 9;
    cfg.wtsp          = 1.5F;
    cfg.detect_thresh = 2.0F;
    cfg.peak_mode     = PeakFindingMode::kAllAboveThreshold;
    const auto run    = [&](const BoxcarConfig& c,
                            std::vector<CandidateCounts>* n) {
        algorithms::FDMTFFTBoxcar s(plan, c, true, exec);
        return run_calls(s, input, n);
    };
    CHECK(check_keep(run, cfg, {{4, 60}, {2, 10}}) > 400);
    CHECK(check_keep_by_width(run, cfg, {{4, 60}, {2, 10}}) > 400);
}

} // namespace

TEST_CASE("FDMTBoxcar kKeepBrightest keeps the brightest of each call (CPU)",
          "[boxcar][overflow][cpu]") {
    check_overflow_core(Exec::cpu(), false);
}

TEST_CASE("FDMTBoxcar kKeepBrightest finds a late pulse after an early storm",
          "[boxcar][overflow][cpu]") {
    const plans::FDMTPlan plan(1200, 1500, 64, 4096, 0.001F, 63, 0, 1, "valid",
                               1);
    std::mt19937 gen(5);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    std::vector<float> block(plan.get_nchans() * plan.get_nsamps());
    for (SizeType c = 0; c < plan.get_nchans(); ++c) {
        for (SizeType t = 0; t < plan.get_nsamps(); ++t) {
            float v = noise(gen);
            if (t >= 100 && t < 1100) {
                v += 1.5F;
            }
            if (t >= 3500 && t < 3503) {
                v += 12.0F;
            }
            block[(c * plan.get_nsamps()) + t] = v;
        }
    }
    BoxcarConfig cfg;
    cfg.max_boxcar       = 16;
    cfg.detect_thresh    = 6.0F;
    cfg.peak_mode        = PeakFindingMode::kAllAboveThreshold;
    cfg.max_cands_per_dm = 8;
    cfg.max_candidates   = 400;
    const auto pulse     = [](const std::vector<RawCandidate>& v) {
        return std::ranges::any_of(v, [](const RawCandidate& c) {
            return c.peak_sample >= 3500 && c.peak_sample < 3520;
        });
    };
    FDMTBoxcar first(plan, cfg, true, Exec::cpu());
    const auto dropped = first.execute(std::span<const float>(block));
    REQUIRE(dropped.overflowed());
    CHECK_FALSE(pulse({dropped.candidates.begin(), dropped.candidates.end()}));

    cfg.overflow_policy = OverflowPolicy::kKeepBrightest;
    FDMTBoxcar bright(plan, cfg, true, Exec::cpu());
    const auto kept = bright.execute(std::span<const float>(block));
    REQUIRE(kept.overflowed());
    const std::vector<RawCandidate> v(kept.candidates.begin(),
                                      kept.candidates.end());
    CHECK(v.size() == cfg.max_candidates);
    REQUIRE(pulse(v));
    const auto best = std::ranges::min_element(v, brighter);
    CHECK(best->peak_sample >= 3500);
    CHECK(best->peak_sample < 3520);
    CHECK(kept.total_detected == dropped.total_detected);
    CHECK(kept.total_detected ==
          kept.emitted_count + kept.dropped_per_dm + kept.dropped_global);
}

TEST_CASE("FDMTBoxcar kKeepBrightest: validation and memory",
          "[boxcar][overflow][cpu]") {
    const plans::FDMTPlan plan(700, 1200, 16, 512, 0.001F, 41);
    BoxcarConfig cfg;
    cfg.max_boxcar       = 9;
    cfg.overflow_policy  = OverflowPolicy::kKeepBrightest;
    cfg.max_cands_per_dm = 0;
    CHECK_THROWS_AS(FDMTBoxcar(plan, cfg), std::invalid_argument);
    cfg.max_cands_per_dm = 16;
    const FDMTBoxcar kept(plan, cfg);
    cfg.overflow_policy = OverflowPolicy::kDropNew;
    const FDMTBoxcar plain(plan, cfg);
    const SizeType rows = plain.get_search_plans().front().dm_grid.size();
    CHECK(kept.get_memory_usage().candidates ==
          plain.get_memory_usage().candidates +
              (rows * 16 * sizeof(RawCandidate)));
    cfg.overflow_policy  = OverflowPolicy::kKeepBrightest;
    cfg.max_cands_per_dm = 4096;
    CHECK_THROWS_AS(FDMTBoxcar(plan, cfg), std::invalid_argument);
    cfg.overflow_policy   = OverflowPolicy::kDropNew;
    cfg.max_cands_per_dm  = 1024;
    const SizeType store  = rows * 1024 * sizeof(RawCandidate);
    const SizeType budget = plain.get_memory_usage().budgeted() + (store / 2);
    CHECK_NOTHROW(FDMTBoxcar(plan, cfg, true, Exec{}, 1,
                             algorithms::kFDMTAutoFuse, 0, budget));
    cfg.overflow_policy = OverflowPolicy::kKeepBrightest;
    CHECK_THROWS_AS(FDMTBoxcar(plan, cfg, true, Exec{}, 1,
                               algorithms::kFDMTAutoFuse, 0, budget),
                    std::invalid_argument);
}

TEST_CASE("drain() keeps the call's quotas over its whole tail (CPU)",
          "[boxcar][overflow][cpu]") {
    // FDMTFFTBoxcar with fractional delays drains its 64-sample latency in
    // four 16-sample padding steps and flush(): one call, whose quotas hold
    // over the union of the steps.
    const plans::FDMTPlan plan(700, 1200, 8, 16, 0.001F,
                               std::vector<IndexType>{0, 3, 9, 20});
    const auto input = waterfalls(plan, 1, 6);
    BoxcarConfig base;
    base.max_boxcar    = 8;
    base.wtsp          = 1.0F;
    base.detect_thresh = 1.0F;
    base.peak_mode     = PeakFindingMode::kAllAboveThreshold;
    const auto drain   = [&](const BoxcarConfig& c, CandidateCounts& counts) {
        algorithms::FDMTFFTBoxcar s(plan, c, true, Exec::cpu(), 1, true);
        REQUIRE(s.get_output_latency() > 3 * plan.get_nsamps());
        for (const auto& block : input) {
            static_cast<void>(s.execute(block));
        }
        const auto tail  = s.drain();
        counts           = tail;
        SizeType emitted = 0;
        for (const auto& p : tail.plane_counts) {
            CHECK(p.emitted_count + p.dropped_global + p.dropped_per_dm ==
                  p.total_detected);
            emitted += p.emitted_count;
        }
        CHECK(emitted == tail.emitted_count);
        CHECK(tail.candidates.size() == tail.emitted_count);
        CHECK(tail.emitted_count + tail.dropped_global + tail.dropped_per_dm ==
              tail.total_detected);
        return std::vector<RawCandidate>(tail.candidates.begin(),
                                         tail.candidates.end());
    };
    auto open             = base;
    open.max_candidates   = SizeType{1} << 20;
    open.max_cands_per_dm = 0;
    CandidateCounts all_counts;
    const auto all = drain(open, all_counts);
    REQUIRE(all.size() > 60);
    REQUIRE_FALSE(all_counts.overflowed());

    SECTION("kDropNew max_candidates") {
        auto cfg           = open;
        cfg.max_candidates = 25;
        CandidateCounts counts;
        const auto got = drain(cfg, counts);
        CHECK(got.size() == 25);
        CHECK(counts.total_detected == all.size());
        CHECK(counts.dropped_global == all.size() - 25);
    }
    SECTION("kDropNew max_candidates_per_plane") {
        auto cfg                     = open;
        cfg.max_candidates           = 40;
        cfg.max_candidates_per_plane = 15;
        CandidateCounts counts;
        CHECK(drain(cfg, counts).size() == 15);
    }
    SECTION("kKeepBrightest: the brightest of the whole tail") {
        auto cfg             = base;
        cfg.overflow_policy  = OverflowPolicy::kKeepBrightest;
        cfg.max_cands_per_dm = 1024; // above any row's count here
        cfg.max_candidates   = 20;
        CandidateCounts counts;
        const auto got = drain(cfg, counts);
        CandidateCounts want;
        require_same(got, keep_brightest(all, 1024, 20, want));
        CHECK(counts.total_detected == want.total_detected);
        CHECK(counts.emitted_count == want.emitted_count);
        CHECK(counts.dropped_global == want.dropped_global);
    }
    SECTION("kKeepBrightest max_cands_per_dm") {
        auto cfg             = base;
        cfg.overflow_policy  = OverflowPolicy::kKeepBrightest;
        cfg.max_cands_per_dm = 2;
        cfg.max_candidates   = 1000;
        CandidateCounts counts;
        const auto got = drain(cfg, counts);
        std::map<uint32_t, SizeType> per_row;
        for (const auto& c : got) {
            CHECK(++per_row[c.dm_idx] <= 2);
        }
    }
    SECTION("kKeepBrightestByWidth: Step-1 and Step-2 over whole tail") {
        for (const SizeType per_plane : {SizeType{0}, SizeType{12}}) {
            auto cfg             = base;
            cfg.overflow_policy  = OverflowPolicy::kKeepBrightestByWidth;
            cfg.max_cands_per_dm = 6;
            cfg.max_candidates   = 16;
            cfg.max_candidates_per_plane = per_plane;
            CandidateCounts counts;
            const auto got = drain(cfg, counts);
            CandidateCounts want;
            require_same(got, keep_brightest_by_width(
                                  all, cfg.max_boxcar, cfg.max_cands_per_dm,
                                  cfg.max_candidates, want, per_plane));
            CHECK(counts.total_detected == want.total_detected);
            CHECK(counts.emitted_count == want.emitted_count);
            CHECK(counts.dropped_per_dm + counts.dropped_global ==
                  want.dropped_per_dm + want.dropped_global);
        }
    }
}

TEST_CASE("FDMTFFTBoxcar kKeepBrightest keeps the brightest of each call (CPU)",
          "[boxcar][overflow][cpu]") {
    check_fft_overflow(Exec::cpu());
}

namespace {

void check_by_width_core(Exec exec, bool is_gpu) {
    const Pairs pairs     = {{1, 40}, {3, 150}, {6, 1U << 20}, {16, 200}};
    const SizeType nsamps = is_gpu ? 2048 : 512;
    for (const SizeType depth : {SizeType{0}, SizeType{1}}) {
        const plans::FDMTPlan plan(700, 1200, 16, nsamps, 0.001F,
                                   std::vector<IndexType>{0, 3, 9, 20, 41},
                                   "valid", depth);
        const auto input = waterfalls(plan, 2, 3);
        const auto codes = to_codes(input, 16.0F, 64.0F);
        for (const bool packed : {false, true}) {
            for (const auto mode :
                 {PeakFindingMode::kContiguousPeakPerWidth,
                  PeakFindingMode::kContiguousPeakAcrossWidths,
                  PeakFindingMode::kAllAboveThreshold}) {
                DYNAMIC_SECTION("by-width depth " << depth << " packed "
                                                  << packed << " mode "
                                                  << static_cast<int>(mode)) {
                    BoxcarConfig cfg;
                    cfg.max_boxcar    = 16;
                    cfg.wtsp          = 2.0F;
                    cfg.detect_thresh = 2.0F;
                    cfg.peak_mode     = mode;
                    if (packed) {
                        cfg.input_nbits = 8;
                        cfg.input_mean  = 64.0F;
                        cfg.noise_sigma = 16.0F;
                    }
                    const auto run = [&](const BoxcarConfig& c,
                                         std::vector<CandidateCounts>* n) {
                        FDMTBoxcar s(plan, c, true, exec, 2);
                        return packed ? run_calls(s, codes, n)
                                      : run_calls(s, input, n);
                    };
                    CHECK(check_keep_by_width(run, cfg, pairs) > 400);
                    if (is_gpu) {
                        auto keep = cfg;
                        keep.overflow_policy =
                            OverflowPolicy::kKeepBrightestByWidth;
                        keep.max_cands_per_dm = 6;
                        keep.max_candidates   = 150;
                        FDMTBoxcar cpu(plan, keep, true, Exec::cpu(), 2);
                        const auto expected = packed ? run_calls(cpu, codes)
                                                     : run_calls(cpu, input);
                        const auto actual   = run(keep, nullptr);
                        REQUIRE(actual.size() == expected.size());
                        for (SizeType i = 0; i < actual.size(); ++i) {
                            require_same(actual[i], expected[i]);
                        }
                    }
                }
            }
        }
    }
}

void check_by_width_red_noise_protection(Exec exec) {
    // One narrow pulse (w = 4, ~12 sigma) plus 24 wide red-noise bumps
    // (w = 256, ~35 sigma) on DM 0 with max_boxcar = 512, max_cands_per_dm
    // = 16. Under kKeepBrightest, the 24 wide bumps evict the narrow pulse.
    // Under kKeepBrightestByWidth (split at w^2 <= 512 -> narrow w <= 16),
    // the narrow pulse survives alongside the brightest wide bumps.
    constexpr SizeType kChans = 8;
    constexpr SizeType kSamps = 16384;
    const plans::FDMTPlan plan(1000, 1200, kChans, kSamps, 0.001F,
                               std::vector<IndexType>{0, 1}, "valid", 0);
    std::vector<float> wf(kChans * kSamps, 0.0F);
    const auto add_pulse = [&](SizeType t0, SizeType width, float target_snr) {
        const float amp =
            target_snr / std::sqrt(static_cast<float>(kChans * width));
        for (SizeType c = 0; c < kChans; ++c) {
            for (SizeType t = t0; t < t0 + width; ++t) {
                wf[(c * kSamps) + t] += amp;
            }
        }
    };
    constexpr SizeType kNarrowT0 = 700;
    add_pulse(kNarrowT0, 4, 12.0F);
    for (SizeType i = 0; i < 24; ++i) {
        add_pulse(1200 + (i * 600), 256, 35.0F + static_cast<float>(i) * 0.5F);
    }

    BoxcarConfig base;
    base.max_boxcar       = 512;
    base.wtsp             = 2.0F;
    base.detect_thresh    = 6.0F;
    base.max_cands_per_dm = 16;
    base.max_candidates   = 4096;
    base.peak_mode        = PeakFindingMode::kContiguousPeakPerWidth;

    const auto has_narrow_pulse = [&](const std::vector<RawCandidate>& cands) {
        for (const auto& c : cands) {
            if (c.dm_idx == 0 && c.width <= 16 && c.peak_sample >= kNarrowT0 &&
                c.peak_sample <= kNarrowT0 + 8 && c.snr > 10.0F) {
                return true;
            }
        }
        return false;
    };

    auto plain            = base;
    plain.overflow_policy = OverflowPolicy::kKeepBrightest;
    FDMTBoxcar s_plain(plan, plain, true, exec);
    const auto r_plain = s_plain.execute(std::span<const float>(wf));
    std::vector<RawCandidate> plain_cands(r_plain.candidates.begin(),
                                          r_plain.candidates.end());
    CHECK_FALSE(has_narrow_pulse(plain_cands));

    auto split            = base;
    split.overflow_policy = OverflowPolicy::kKeepBrightestByWidth;
    FDMTBoxcar s_split(plan, split, true, exec);
    const auto r_split = s_split.execute(std::span<const float>(wf));
    std::vector<RawCandidate> split_cands(r_split.candidates.begin(),
                                          r_split.candidates.end());
    CHECK(has_narrow_pulse(split_cands));
    SizeType dm0_count = 0;
    for (const auto& c : split_cands) {
        if (c.dm_idx == 0) {
            ++dm0_count;
        }
    }
    CHECK(dm0_count == 16);
}

void check_by_width_soft_floor_lends_unused_slots(Exec exec) {
    // 20 single-sample spikes (narrow) and zero wide bursts with q = 16:
    // soft floor must lend all 8 unused wide slots to narrow, keeping all 16.
    constexpr SizeType kChans = 8;
    constexpr SizeType kSamps = 4096;
    const plans::FDMTPlan plan(1000, 1200, kChans, kSamps, 0.001F,
                               std::vector<IndexType>{0, 1}, "valid", 0);
    std::vector<float> wf(kChans * kSamps, 0.0F);
    const float amp = 20.0F / std::sqrt(static_cast<float>(kChans));
    for (SizeType i = 0; i < 20; ++i) {
        const SizeType t = 600 + (i * 150);
        for (SizeType c = 0; c < kChans; ++c) {
            wf[(c * kSamps) + t] = amp;
        }
    }
    BoxcarConfig cfg;
    cfg.max_boxcar       = 64;
    cfg.wtsp             = 2.0F;
    cfg.detect_thresh    = 8.0F;
    cfg.max_cands_per_dm = 16;
    cfg.max_candidates   = 1024;
    cfg.peak_mode        = PeakFindingMode::kContiguousPeakAcrossWidths;
    cfg.overflow_policy  = OverflowPolicy::kKeepBrightestByWidth;

    FDMTBoxcar s(plan, cfg, true, exec);
    const auto res     = s.execute(std::span<const float>(wf));
    SizeType dm0_count = 0;
    for (const auto& c : res.candidates) {
        if (c.dm_idx == 0) {
            ++dm0_count;
            CHECK(c.width * c.width <= cfg.max_boxcar);
        }
    }
    CHECK(dm0_count == 16);
}

void check_by_width_step2_global_and_plane(Exec exec, bool is_gpu) {
    // Step-2 global cap: 32 DM rows x q = 4 = 128 > max_candidates = 16.
    // A slow wide red-noise flood fills every row with bright wide hits, while
    // one narrow pulse (width 2) sits at a lower S/N. Under kKeepBrightest,
    // global selection evicts the narrow pulse; under kKeepBrightestByWidth,
    // Step-2 soft-floor split preserves it.
    constexpr SizeType kChans = 16;
    constexpr SizeType kSamps = 8192;
    std::vector<IndexType> dts(32);
    for (SizeType i = 0; i < dts.size(); ++i) {
        dts[i] = static_cast<IndexType>(i * 2);
    }
    const plans::FDMTPlan plan(1000, 1200, kChans, kSamps, 0.001F, dts, "valid",
                               0);
    std::vector<float> wf(kChans * kSamps, 0.0F);
    const float wide_amp = 30.0F / std::sqrt(static_cast<float>(kChans * 256));
    for (SizeType i = 0; i < 6; ++i) {
        const SizeType t0 = 1000 + (i * 1100);
        for (SizeType c = 0; c < kChans; ++c) {
            for (SizeType t = t0; t < t0 + 256; ++t) {
                wf[(c * kSamps) + t] += wide_amp;
            }
        }
    }
    constexpr SizeType kNarrowT0 = 700;
    const float narrow_amp = 10.0F / std::sqrt(static_cast<float>(kChans * 2));
    for (SizeType c = 0; c < kChans; ++c) {
        wf[(c * kSamps) + kNarrowT0] += narrow_amp;
        wf[(c * kSamps) + kNarrowT0 + 1] += narrow_amp;
    }

    BoxcarConfig base;
    base.max_boxcar       = 512;
    base.wtsp             = 2.0F;
    base.detect_thresh    = 6.0F;
    base.max_cands_per_dm = 4;
    base.max_candidates   = 16; // tight global cap (< 32 * 4 = 128)
    base.peak_mode        = PeakFindingMode::kContiguousPeakPerWidth;

    const auto has_narrow = [&](std::span<const RawCandidate> cands) {
        return std::ranges::any_of(cands, [](const RawCandidate& c) {
            return c.width <= 16 && c.peak_sample >= kNarrowT0 &&
                   c.peak_sample <= kNarrowT0 + 4 && c.snr > 8.0F;
        });
    };

    auto open             = base;
    open.max_candidates   = SizeType{1} << 20;
    open.max_cands_per_dm = 0;
    FDMTBoxcar s_open(plan, open, true, exec);
    const auto r_open = s_open.execute(std::span<const float>(wf));
    const std::vector<RawCandidate> all(r_open.candidates.begin(),
                                        r_open.candidates.end());

    auto plain            = base;
    plain.overflow_policy = OverflowPolicy::kKeepBrightest;
    FDMTBoxcar s_plain(plan, plain, true, exec);
    const auto r_plain = s_plain.execute(std::span<const float>(wf));
    CHECK_FALSE(has_narrow(r_plain.candidates));

    auto split            = base;
    split.overflow_policy = OverflowPolicy::kKeepBrightestByWidth;
    FDMTBoxcar s_split(plan, split, true, exec);
    const auto r_split = s_split.execute(std::span<const float>(wf));
    CHECK(r_split.candidates.size() == 16);
    CHECK(has_narrow(r_split.candidates));

    CandidateCounts want_counts;
    const auto want =
        keep_brightest_by_width(all, split.max_boxcar, split.max_cands_per_dm,
                                split.max_candidates, want_counts);
    require_same({r_split.candidates.begin(), r_split.candidates.end()}, want);
    CHECK(r_split.total_detected == want_counts.total_detected);
    CHECK(r_split.emitted_count == want_counts.emitted_count);
    CHECK(r_split.dropped_per_dm == want_counts.dropped_per_dm);
    CHECK(r_split.dropped_global == want_counts.dropped_global);

    // Multi-plane Step-2 per-plane split (subband_depth = 2 -> 11 planes).
    const plans::FDMTPlan sub_plan(700, 1200, 16, 1024, 0.001F,
                                   std::vector<IndexType>{0, 3, 9, 20, 41},
                                   "valid", 2);
    const auto sub_in = waterfalls(sub_plan, 2, 2);
    BoxcarConfig pcfg;
    pcfg.max_boxcar        = 32;
    pcfg.wtsp              = 2.0F;
    pcfg.detect_thresh     = 2.0F;
    auto popen             = pcfg;
    popen.max_candidates   = SizeType{1} << 20;
    popen.max_cands_per_dm = 0;
    FDMTBoxcar sp_open(sub_plan, popen, true, exec, 2);
    const auto p_all = run_calls(sp_open, sub_in);

    pcfg.overflow_policy          = OverflowPolicy::kKeepBrightestByWidth;
    pcfg.max_cands_per_dm         = 4;
    pcfg.max_candidates_per_plane = 6;
    pcfg.max_candidates           = 128;
    FDMTBoxcar sp_got(sub_plan, pcfg, true, exec, 2);
    std::vector<CandidateCounts> p_counts;
    const auto got = run_calls(sp_got, sub_in, &p_counts);
    REQUIRE(got.size() == p_all.size());
    for (SizeType i = 0; i < p_all.size(); ++i) {
        CandidateCounts pwant;
        require_same(got[i], keep_brightest_by_width(
                                 p_all[i], pcfg.max_boxcar,
                                 pcfg.max_cands_per_dm, pcfg.max_candidates,
                                 pwant, pcfg.max_candidates_per_plane));
        CHECK(p_counts[i].total_detected == pwant.total_detected);
        CHECK(p_counts[i].emitted_count == pwant.emitted_count);
        CHECK(p_counts[i].dropped_per_dm == pwant.dropped_per_dm);
        CHECK(p_counts[i].dropped_global == pwant.dropped_global);
    }
    if (is_gpu) {
        FDMTBoxcar sp_cpu(sub_plan, pcfg, true, Exec::cpu(), 2);
        const auto cpu_got = run_calls(sp_cpu, sub_in);
        for (SizeType i = 0; i < got.size(); ++i) {
            require_same(got[i], cpu_got[i]);
        }
    }

    // Wide boxcar (max_boxcar = 6000 -> GPU kGlobalRing) with
    // kKeepBrightestByWidth.
    const plans::FDMTPlan wide_plan(700, 1200, 16, 8192, 0.001F,
                                    std::vector<IndexType>{0, 3, 9, 20});
    const auto wide_in = waterfalls(wide_plan, 1, 2);
    BoxcarConfig wcfg;
    wcfg.max_boxcar     = 6000;
    wcfg.wtsp           = 2.0F;
    wcfg.detect_thresh  = 2.0F;
    const auto run_wide = [&](const BoxcarConfig& c,
                              std::vector<CandidateCounts>* n) {
        FDMTBoxcar s(wide_plan, c, true, exec);
        return run_calls(s, wide_in, n);
    };
    CHECK(check_keep_by_width(run_wide, wcfg, {{4, 24}}) > 100);
}

void check_candidate_flags(Exec exec) {
    // Subband depth 1 (staggered subband), use_trapezoid = true (widths 1, 2
    // have no trapezoid edge, widths >= 3 have trapezoid bit), and per-call
    // kill masks switching between blocks (transition zone sets bit 1).
    const plans::FDMTPlan plan(700, 1200, 8, 256, 0.001F,
                               std::vector<IndexType>{0, 2, 5}, "valid", 1);
    const auto input = waterfalls(plan, 1, 3);
    const std::vector<uint8_t> mask_all(8, 1);
    const std::vector<uint8_t> mask_half{1, 1, 1, 1, 0, 0, 1, 1};
    const std::vector<std::vector<uint8_t>> masks{mask_all, mask_half,
                                                  mask_half};

    for (const auto policy :
         {OverflowPolicy::kDropNew, OverflowPolicy::kKeepBrightest}) {
        for (const auto mode : {PeakFindingMode::kContiguousPeakPerWidth,
                                PeakFindingMode::kContiguousPeakAcrossWidths,
                                PeakFindingMode::kAllAboveThreshold}) {
            DYNAMIC_SECTION("flags policy " << static_cast<int>(policy)
                                            << " mode "
                                            << static_cast<int>(mode)) {
                BoxcarConfig cfg;
                cfg.max_boxcar      = 8;
                cfg.wtsp            = 2.0F;
                cfg.detect_thresh   = 1.5F;
                cfg.use_trapezoid   = true;
                cfg.peak_mode       = mode;
                cfg.overflow_policy = policy;
                cfg.max_cands_per_dm =
                    policy == OverflowPolicy::kKeepBrightest ? 1024 : 0;
                cfg.max_candidates = SizeType{1} << 20;
                cfg.per_call_masks = true;

                FDMTBoxcar search(plan, cfg, true, exec);
                const auto calls = run_calls_masked(search, input, masks);
                std::vector<RawCandidate> all;
                for (const auto& c : calls) {
                    all.insert(all.end(), c.begin(), c.end());
                }
                const auto ref =
                    masked_reference(plan, cfg, true, input, {}, masks);
                compare(all, ref.candidates);

                SizeType n_stag    = 0;
                SizeType n_trap    = 0;
                SizeType n_no_trap = 0;
                SizeType n_tr      = 0;
                SizeType n_steady  = 0;
                for (const auto& c : all) {
                    if ((c.flags & kCandidateFlagStaggered) != 0) {
                        ++n_stag;
                    }
                    if (c.width >= 3) {
                        CHECK((c.flags & kCandidateFlagTrapezoid) != 0);
                        ++n_trap;
                    } else {
                        CHECK((c.flags & kCandidateFlagTrapezoid) == 0);
                        ++n_no_trap;
                    }
                    if ((c.flags & kCandidateFlagMaskTransition) != 0) {
                        ++n_tr;
                    } else {
                        ++n_steady;
                    }
                }
                CHECK(n_stag > 0);
                CHECK(n_trap > 0);
                CHECK(n_no_trap > 0);
                CHECK(n_tr > 0);
                CHECK(n_steady > 0);
            }
        }
    }
}

void check_chan_dm_drain_and_flush_guard(Exec exec) {
    // chan_dm != 0 plan: pulse arriving inside the final [end - lag, end)
    // samples must be recovered at full S/N by drain(), and frontier must
    // advance to `end`. flush() after drain() must throw std::logic_error.
    constexpr SizeType kChans  = 32;
    constexpr SizeType kNsamps = 512;
    constexpr SizeType kBlocks = 8;
    constexpr SizeType kTotal  = kBlocks * kNsamps;
    const plans::FDMTPlan plan(
        1000, 1400, kChans, kNsamps, 0.001F,
        std::vector<float>{1480.0F, 1490.0F, 1500.0F, 1510.0F, 1520.0F},
        "valid", 0, 1500.0F);
    const uint64_t lag = plan.get_level0_causal_delay();
    REQUIRE(lag >= 8);

    const SizeType t_pulse = kTotal - static_cast<SizeType>(lag / 2);
    const float dm_pulse   = 1500.0F;
    const auto make_blocks = [&] {
        std::vector<float> full(kChans * kTotal, 0.0F);
        const double df   = static_cast<double>(plan.get_df());
        const double fmin = static_cast<double>(plan.get_f_min());
        const double ts   = static_cast<double>(plan.get_tsamp());
        for (SizeType c = 0; c < kChans; ++c) {
            const double fc = fmin + ((static_cast<double>(c) + 0.5) * df);
            const double dt = kDispConst * dm_pulse *
                              ((1.0 / (fmin * fmin)) - (1.0 / (fc * fc))) / ts;
            const auto t    = static_cast<int64_t>(t_pulse) -
                              static_cast<int64_t>(std::llround(dt));
            if (t >= 0 && t + 1 < static_cast<int64_t>(kTotal)) {
                full[(c * kTotal) + static_cast<SizeType>(t)]     = 20.0F;
                full[(c * kTotal) + static_cast<SizeType>(t) + 1] = 20.0F;
            }
        }
        std::vector<std::vector<float>> blocks(
            kBlocks, std::vector<float>(kChans * kNsamps, 0.0F));
        for (SizeType b = 0; b < kBlocks; ++b) {
            for (SizeType c = 0; c < kChans; ++c) {
                std::copy_n(full.data() + (c * kTotal) + (b * kNsamps), kNsamps,
                            blocks[b].data() + (c * kNsamps));
            }
        }
        return blocks;
    };
    const auto blocks = make_blocks();

    BoxcarConfig cfg;
    cfg.max_boxcar       = 16;
    cfg.wtsp             = 2.0F;
    cfg.detect_thresh    = 8.0F;
    cfg.max_cands_per_dm = 0;

    // 1. FDMTBoxcar
    {
        FDMTBoxcar search(plan, cfg, true, exec);
        std::vector<RawCandidate> cands;
        for (const auto& blk : blocks) {
            const auto r = search.execute(std::span<const float>(blk));
            cands.insert(cands.end(), r.candidates.begin(), r.candidates.end());
        }
        const auto dr = search.drain();
        cands.insert(cands.end(), dr.candidates.begin(), dr.candidates.end());
        CHECK(search.get_searched_nsamps() == kTotal + lag);
        CHECK(search.get_candidate_frontier() == kTotal);
        CHECK(dr.input_sample_begin == kTotal);
        const auto best = std::ranges::max_element(
            cands, {}, [](const RawCandidate& c) { return c.snr; });
        REQUIRE(best != cands.end());
        CHECK(best->snr > 80.0F);
        CHECK(best->peak_sample >= t_pulse - 2);
        CHECK(best->peak_sample <= t_pulse + 3);
        // flush() after drain() must throw std::logic_error.
        CHECK_THROWS_AS(search.flush(), std::logic_error);
        if (exec.backend != Backend::kCPU) {
            CHECK_THROWS_AS(search.flush_device(), std::logic_error);
        }
        search.reset_history();
        CHECK(search.get_searched_nsamps() == 0);
        CHECK(search.get_candidate_frontier() == 0);
    }
    // 2. FDMTFFTBoxcar
    {
        algorithms::FDMTFFTBoxcar search(plan, cfg, true, exec);
        std::vector<RawCandidate> cands;
        for (const auto& blk : blocks) {
            const auto r = search.execute(std::span<const float>(blk));
            cands.insert(cands.end(), r.candidates.begin(), r.candidates.end());
        }
        const auto dr = search.drain();
        cands.insert(cands.end(), dr.candidates.begin(), dr.candidates.end());
        CHECK(search.get_searched_nsamps() == kTotal + lag);
        CHECK(search.get_candidate_frontier() == kTotal);
        const auto best = std::ranges::max_element(
            cands, {}, [](const RawCandidate& c) { return c.snr; });
        REQUIRE(best != cands.end());
        CHECK(best->snr > 80.0F);
        CHECK(best->peak_sample >= t_pulse - 2);
        CHECK(best->peak_sample <= t_pulse + 3);
        CHECK_THROWS_AS(search.flush(), std::logic_error);
        if (exec.backend != Backend::kCPU) {
            CHECK_THROWS_AS(search.flush_device(), std::logic_error);
        }
    }
}

} // namespace

TEST_CASE("FDMTBoxcar kKeepBrightestByWidth matches oracle and protects narrow "
          "pulses (CPU)",
          "[boxcar][overflow][cpu]") {
    check_by_width_core(Exec::cpu(), false);
    check_by_width_red_noise_protection(Exec::cpu());
    check_by_width_soft_floor_lends_unused_slots(Exec::cpu());
    check_by_width_step2_global_and_plane(Exec::cpu(), false);

    // Validation message names kKeepBrightestByWidth accurately &
    // estimate_memory exactness.
    const plans::FDMTPlan plan(700, 1200, 16, 512, 0.001F,
                               std::vector<IndexType>{0, 3, 9}, "valid", 0);
    BoxcarConfig cfg;
    cfg.max_boxcar       = 64;
    cfg.overflow_policy  = OverflowPolicy::kKeepBrightestByWidth;
    cfg.max_cands_per_dm = 0;
    CHECK_THROWS_WITH(
        FDMTBoxcar(plan, cfg, true, Exec::cpu()),
        Catch::Matchers::ContainsSubstring("kKeepBrightestByWidth"));
    cfg.max_cands_per_dm = 1025;
    CHECK_THROWS_WITH(
        FDMTBoxcar(plan, cfg, true, Exec::cpu()),
        Catch::Matchers::ContainsSubstring("kKeepBrightestByWidth"));
    cfg.max_cands_per_dm = 16;
    const auto est = FDMTBoxcar::estimate_memory(plan, cfg, true, Exec::cpu());
    FDMTBoxcar built(plan, cfg, true, Exec::cpu());
    CHECK(est.usage.total() == built.get_memory_usage().total());
}

TEST_CASE("RawCandidate::flags tracks staggered, trapezoid and mask-transition "
          "(CPU)",
          "[boxcar][flags][cpu]") {
    check_candidate_flags(Exec::cpu());
}

TEST_CASE(
    "chan_dm drain recovers final causal-lag pulse and guards flush (CPU)",
    "[boxcar][drain][cpu]") {
    check_chan_dm_drain_and_flush_guard(Exec::cpu());
}

TEST_CASE("CPU kKadane matches kPrefix bit-identically in linear time on "
          "always-triggered chunks",
          "[boxcar][kadane][cpu]") {
    constexpr SizeType kChans = 16;
    constexpr SizeType kSamps = 65536;
    const plans::FDMTPlan plan(1000, 1200, kChans, kSamps, 0.001F,
                               std::vector<IndexType>{0, 1, 2, 3, 4}, "valid",
                               0);
    // Constant +1 step triggers every 256-sample tile on every DM row.
    std::vector<float> wf(kChans * kSamps, 1.0F);

    BoxcarConfig base;
    base.max_boxcar       = 4096;
    base.wtsp             = 2.0F;
    base.detect_thresh    = 6.0F;
    base.max_cands_per_dm = 0;
    base.max_candidates   = 1U << 20;

    auto cfg_prefix        = base;
    cfg_prefix.screen_mode = BoxcarScreenMode::kPrefix;
    auto cfg_kadane        = base;
    cfg_kadane.screen_mode = BoxcarScreenMode::kKadane;

    FDMTBoxcar s_prefix(plan, cfg_prefix, true, Exec::cpu(), 1,
                        algorithms::kFDMTAutoFuse, kSamps);
    FDMTBoxcar s_kadane(plan, cfg_kadane, true, Exec::cpu(), 1,
                        algorithms::kFDMTAutoFuse, kSamps);

    const auto t0 = std::chrono::steady_clock::now();
    const auto rp = s_prefix.execute(std::span<const float>(wf));
    const auto fp = s_prefix.flush();
    const auto t1 = std::chrono::steady_clock::now();
    const auto rk = s_kadane.execute(std::span<const float>(wf));
    const auto fk = s_kadane.flush();
    const auto t2 = std::chrono::steady_clock::now();

    std::vector<RawCandidate> cp(rp.candidates.begin(), rp.candidates.end());
    cp.insert(cp.end(), fp.candidates.begin(), fp.candidates.end());
    std::vector<RawCandidate> ck(rk.candidates.begin(), rk.candidates.end());
    ck.insert(ck.end(), fk.candidates.begin(), fk.candidates.end());
    REQUIRE_FALSE(cp.empty());
    compare_exact(ck, cp);

    // Quadratic regression was >4x at chunk=65536; linear O(N) stays well
    // below 3x (generous margin for noisy CI hosts).
    const double ms_prefix =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_kadane =
        std::chrono::duration<double, std::milli>(t2 - t1).count();
    INFO("prefix " << ms_prefix << " ms, kadane " << ms_kadane << " ms");
    CHECK(ms_kadane < std::max(ms_prefix * 3.0, 20.0));
}

TEST_CASE("Packed uint64 prefix overflow check scales with max_boxcar",
          "[boxcar][overflow][cpu]") {
    // 16-bit input, 4096 channels, steep low-frequency band (dt0_max > 8192,
    // leaf ~ 65536), max_boxcar = 2^20: worst-case prefix sum exceeds
    // UINT64_MAX (missed by the old hardcoded / 8192 check).
    const plans::FDMTPlan plan(100, 1000, 4096, 256, 0.001F,
                               std::vector<IndexType>{0, 3000000}, "valid", 0);
    BoxcarConfig cfg;
    cfg.max_boxcar    = SizeType{1} << 20;
    cfg.wtsp          = 2.0F;
    cfg.input_nbits   = 16;
    cfg.input_mean    = 32767.5F;
    cfg.noise_sigma   = 1000.0F;
    cfg.use_trapezoid = true;
    CHECK_THROWS_WITH(FDMTBoxcar(plan, cfg, true, Exec::cpu()),
                      Catch::Matchers::ContainsSubstring("overflow uint64"));
}

#ifdef DMT_ENABLE_GPU
TEST_CASE("FDMTBoxcar kKeepBrightest keeps the brightest of each call (GPU)",
          "[gpu][boxcar][overflow]") {
    const Exec gpu = test::gpu_exec();
    check_overflow_core(gpu, true);
}

TEST_CASE("GPU FDMTBoxcar kKeepBrightest: screen, masks, wide and 16-bit",
          "[gpu][boxcar][overflow]") {
    const Exec gpu = test::gpu_exec();
    SECTION("width screen") {
        const plans::FDMTPlan plan(700, 1200, 16, 4096, 0.001F,
                                   std::vector<IndexType>{0, 3, 9, 20, 41});
        const auto input = waterfalls(plan, 1, 3);
        BoxcarConfig cfg;
        cfg.max_boxcar    = 24;
        cfg.wtsp          = 1.0F;
        cfg.detect_thresh = 2.5F;
        const auto run    = [&](const BoxcarConfig& c,
                                std::vector<CandidateCounts>* n) {
            FDMTBoxcar s(plan, c, true, gpu);
            return run_calls(s, input, n);
        };
        CHECK(check_keep(run, cfg, {{4, 200}, {2, 60}}) > 400);
    }
    SECTION("per-call kill masks and wide boxcar (max_boxcar 6000)") {
        const plans::FDMTPlan plan(700, 1200, 32, 8192, 0.001F,
                                   std::vector<IndexType>{0, 3, 9, 20, 41});
        const auto input = waterfalls(plan, 1, 3);
        std::vector<std::vector<uint8_t>> masks;
        std::mt19937 gen(19);
        std::bernoulli_distribution kill(0.25);
        for (SizeType k = 0; k < input.size(); ++k) {
            std::vector<uint8_t> m(plan.get_nchans());
            for (auto& v : m) {
                v = kill(gen) ? 0 : 1;
            }
            masks.push_back(std::move(m));
        }
        BoxcarConfig cfg;
        cfg.max_boxcar    = 6000;
        cfg.wtsp          = 2.0F;
        cfg.detect_thresh = 2.0F;
        const auto run    = [&](const BoxcarConfig& c,
                                std::vector<CandidateCounts>* n) {
            FDMTBoxcar s(plan, c, true, gpu);
            return run_calls_masked(s, input, masks, n);
        };
        CHECK(check_keep(run, cfg, {{3, 100}, {1, 30}}) > 400);
    }
    SECTION("16-bit packed input (uint64 carry)") {
        const plans::FDMTPlan plan(700, 1200, 64, 2048, 0.001F,
                                   std::vector<IndexType>{0, 5, 17});
        std::mt19937 gen(4);
        std::uniform_int_distribution<int> dist(0, 65535);
        std::vector<std::vector<uint8_t>> blocks;
        for (int k = 0; k < 3; ++k) {
            std::vector<uint8_t> b(plan.get_nchans() * plan.get_nsamps() * 2);
            for (SizeType i = 0; i < b.size(); i += 2) {
                const auto v = static_cast<uint16_t>(dist(gen));
                b[i]         = static_cast<uint8_t>(v & 0xFF);
                b[i + 1]     = static_cast<uint8_t>(v >> 8);
            }
            blocks.push_back(std::move(b));
        }
        BoxcarConfig cfg;
        cfg.max_boxcar    = 1100;
        cfg.wtsp          = 2.0F;
        cfg.detect_thresh = 2.0F;
        cfg.input_nbits   = 16;
        cfg.input_mean    = 32767.5F;
        cfg.noise_sigma   = 18918.0F;
        const auto run    = [&](const BoxcarConfig& c,
                                std::vector<CandidateCounts>* n) {
            FDMTBoxcar s(plan, c, true, gpu, 1, algorithms::kFDMTAutoFuse, 512);
            return run_calls(s, blocks, n);
        };
        CHECK(check_keep(run, cfg, {{3, 60}, {1, 20}}) > 100);
    }
    SECTION("16-bit packed input beyond 2^32 (uint64 carry)") {
        // The plan above fits uint32_t (32-bit carry); this one's 16-bit
        // sums exceed 2^32 (smeared delays to 16384; dmt_internal_tests
        // checks int_search_fits_u32 is false for it), so the search runs
        // its uint64_t carry.
        const plans::FDMTPlan plan(700, 1200, 8, 1024, 0.001F,
                                   std::vector<IndexType>{0, 32, 16384});
        std::mt19937 gen(5);
        std::uniform_int_distribution<int> dist(0, 65535);
        std::vector<std::vector<uint8_t>> blocks;
        for (int k = 0; k < 3; ++k) {
            std::vector<uint8_t> b(plan.get_nchans() * plan.get_nsamps() * 2);
            for (SizeType i = 0; i < b.size(); i += 2) {
                const auto v = static_cast<uint16_t>(dist(gen));
                b[i]         = static_cast<uint8_t>(v & 0xFF);
                b[i + 1]     = static_cast<uint8_t>(v >> 8);
            }
            blocks.push_back(std::move(b));
        }
        BoxcarConfig cfg;
        cfg.max_boxcar    = 64;
        cfg.wtsp          = 2.0F;
        cfg.detect_thresh = 2.0F;
        cfg.input_nbits   = 16;
        cfg.input_mean    = 32767.5F;
        cfg.noise_sigma   = 18918.0F;
        const auto run    = [&](const BoxcarConfig& c,
                                std::vector<CandidateCounts>* n) {
            FDMTBoxcar s(plan, c, true, gpu);
            return run_calls(s, blocks, n);
        };
        CHECK(check_keep(run, cfg, {{3, 60}, {1, 20}}) > 100);
    }
}

TEST_CASE("GPU FDMTBoxcar kKeepBrightest cuts ties across beams and rows",
          "[gpu][boxcar][overflow]") {
    const Exec gpu = test::gpu_exec();
    const plans::FDMTPlan plan(700, 1200, 16, 1024, 0.001F,
                               std::vector<IndexType>{0, 3, 9}, "valid", 1);
    std::vector<uint8_t> block(2 * plan.get_nchans() * plan.get_nsamps(), 60);
    for (SizeType b = 0; b < 2; ++b) {
        for (SizeType c = 0; c < plan.get_nchans(); ++c) {
            for (SizeType t = 300; t < 500; ++t) {
                block[((b * plan.get_nchans() + c) * plan.get_nsamps()) + t] =
                    90;
            }
        }
    }
    const std::vector<std::vector<uint8_t>> blocks(2, block);
    BoxcarConfig cfg;
    cfg.max_boxcar    = 8;
    cfg.wtsp          = 2.0F;
    cfg.detect_thresh = 3.0F;
    cfg.input_nbits   = 8;
    cfg.input_mean    = 60.0F;
    cfg.noise_sigma   = 4.0F;
    cfg.peak_mode     = PeakFindingMode::kAllAboveThreshold;
    const auto run    = [&](const BoxcarConfig& c,
                            std::vector<CandidateCounts>* n) {
        FDMTBoxcar s(plan, c, true, gpu, 2);
        return run_calls(s, blocks, n);
    };
    const Pairs pairs = {{40, 77}, {40, 501}, {7, 13}, {300, 1999}};
    CHECK(check_keep(run, cfg, pairs) > 2000);
    for (const auto& [q, k] : pairs) {
        auto keep             = cfg;
        keep.overflow_policy  = OverflowPolicy::kKeepBrightest;
        keep.max_cands_per_dm = q;
        keep.max_candidates   = k;
        FDMTBoxcar cpu(plan, keep, true, Exec::cpu(), 2);
        const auto expected = run_calls(cpu, blocks);
        const auto actual   = run(keep, nullptr);
        for (SizeType i = 0; i < actual.size(); ++i) {
            require_same(actual[i], expected[i]);
        }
    }
}

TEST_CASE("FDMTFFTBoxcar kKeepBrightest keeps the brightest of each call (GPU)",
          "[gpu][boxcar][overflow]") {
    check_fft_overflow(test::gpu_exec());
}

TEST_CASE("FDMTBoxcar kKeepBrightestByWidth matches oracle and protects narrow "
          "pulses (GPU)",
          "[gpu][boxcar][overflow]") {
    const Exec gpu = test::gpu_exec();
    check_by_width_core(gpu, true);
    check_by_width_red_noise_protection(gpu);
    check_by_width_soft_floor_lends_unused_slots(gpu);
    check_by_width_step2_global_and_plane(gpu, true);

    // estimate_memory exactness and Kadane + plane-share parity on GPU.
    const plans::FDMTPlan plan(700, 1200, 16, 1024, 0.001F,
                               std::vector<IndexType>{0, 3, 9}, "valid", 1);
    BoxcarConfig cfg;
    cfg.max_boxcar               = 64;
    cfg.wtsp                     = 2.0F;
    cfg.detect_thresh            = 2.5F;
    cfg.max_cands_per_dm         = 8;
    cfg.max_candidates           = 128;
    cfg.max_candidates_per_plane = 32;
    cfg.overflow_policy          = OverflowPolicy::kKeepBrightestByWidth;
    cfg.screen_mode              = BoxcarScreenMode::kKadane;
    const auto est = FDMTBoxcar::estimate_memory(plan, cfg, true, gpu);
    FDMTBoxcar gpu_s(plan, cfg, true, gpu);
    CHECK(est.usage.total() == gpu_s.get_memory_usage().total());

    const auto input = waterfalls(plan, 1, 2);
    FDMTBoxcar cpu_s(plan, cfg, true, Exec::cpu());
    const auto expected = run_calls(cpu_s, input);
    const auto actual   = run_calls(gpu_s, input);
    REQUIRE(actual.size() == expected.size());
    for (SizeType i = 0; i < actual.size(); ++i) {
        require_same(actual[i], expected[i]);
    }
}

TEST_CASE("RawCandidate::flags tracks staggered, trapezoid and mask-transition "
          "(GPU)",
          "[gpu][boxcar][flags]") {
    check_candidate_flags(test::gpu_exec());
}

TEST_CASE(
    "chan_dm drain recovers final causal-lag pulse and guards flush (GPU)",
    "[gpu][boxcar][drain]") {
    check_chan_dm_drain_and_flush_guard(test::gpu_exec());
}
#endif
