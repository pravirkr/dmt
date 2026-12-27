#pragma once

// DDMTFFT checks run on the CPU and the GPU engine.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"

namespace dmt::ddmt_fft_cases {

using algorithms::DDMTFFT;
using algorithms::DDMTFFTMethod;
using algorithms::DDMTFFTOptions;

/// The geometry cache drops its least recently used entry only.
inline void check_lru_cache(const Exec& exec) {
    const SizeType nchans = 32;
    const auto dms        = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, 40.0F, 0.001F, 0.001F, 1100.0F, 1500.0F, nchans, 1.1F);
    const plans::DDMTPlan plan(1100.0F, 1500.0F, nchans, 0.001F, dms);
    DDMTFFT eng(plan, exec);
    const auto run = [&](SizeType n) {
        const std::vector<float> wf(nchans * n, 1.0F);
        std::vector<float> out(dms.size() * eng.get_output_nsamps(n));
        eng.execute(wf, out);
        return out;
    };
    // Five distinct block lengths producing five distinct FFT lengths.
    const std::array<SizeType, 5> lens{256, 320, 384, 512, 640};
    run(lens[0]);
    run(lens[0]);
    const auto after_one = eng.get_memory_usage();
    for (const SizeType n : lens) {
        run(n);
    }
    const auto after_five = eng.get_memory_usage();
    const bool cpu        = exec.backend == Backend::kCPU;
    if (!cpu) {
        CHECK(after_five.transform > after_one.transform);
    }
    // Four entries stay: re-running lens[1..3] keeps the memory and the
    // outputs. Only the GPU counts tables of a cached geometry in the
    // transform bytes, so only there a cache cleared as a whole shows.
    for (const SizeType n : {lens[1], lens[2], lens[3]}) {
        const auto out = run(n);
        CHECK(eng.get_memory_usage().transform == after_five.transform);
        if (cpu) {
            CHECK(eng.get_memory_usage().total() == after_five.total());
        }
        float max_err = 0.0F;
        for (const float v : out) {
            max_err =
                std::max(max_err, std::abs(v - static_cast<float>(nchans)));
        }
        CHECK(max_err < 5e-3F);
    }
}

/// All channels killed, the validated 64-byte history header, and a sweep of
/// memory budgets.
inline void check_killed_history_and_budget(const Exec& exec) {
    // All channels killed (m_nact == 0): zero output, valid history round-trip.
    {
        const std::vector<uint8_t> kill(16, 0);
        const plans::DDMTPlan plan(1100.0F, 1500.0F, 16, 0.001F, 20.0F, 2.0F,
                                   0.0F, 32, kill);
        DDMTFFT eng(plan, exec);
        const SizeType ns = 512;
        const std::vector<float> wf(16 * ns, 3.0F);
        std::vector<float> out(
            plan.get_dm_arr().size() * eng.get_output_nsamps(ns), 1.0F);
        CHECK_NOTHROW(eng.execute(wf, out));
        for (const float v : out) {
            CHECK(v == 0.0F);
        }
        std::vector<float> hist(eng.history_state_size());
        CHECK_NOTHROW(eng.save_history(hist));
        CHECK_NOTHROW(eng.load_history(hist));
    }

    // All channels killed on a uniform grid: brute force, DMs as requested.
    {
        const std::vector<uint8_t> kill(16, 0);
        const plans::DDMTPlan plan(1100.0F, 1500.0F, 16, 0.001F, 40.0F, 0.1F,
                                   0.0F, 32, kill);
        const auto dms = plan.get_dm_arr();
        REQUIRE(dms.size() >= 400);
        const DDMTFFT eng(plan, exec);
        CHECK(eng.get_options().method == DDMTFFTMethod::kBrute);
        CHECK(eng.method_used() == "brute");
        CHECK(eng.get_dm_grid_final() ==
              std::vector<double>(dms.begin(), dms.end()));
    }

    // Validated 64B header: cold save, partial save, bad-hash rejection,
    // killed-channel zeroing.
    for (const SizeType killed : {SizeType{3}, SizeType{5}}) {
        CAPTURE(killed);
        std::vector<uint8_t> kill(16, 1);
        kill[killed] = 0;
        const plans::DDMTPlan plan(1100.0F, 1500.0F, 16, 0.001F, 40.0F, 1.0F,
                                   0.0F, 32, kill);
        DDMTFFT eng(plan, exec);
        std::vector<float> cold_h(eng.history_state_size());
        CHECK_NOTHROW(eng.save_history(cold_h));
        std::vector<float> bad_h = cold_h;
        bad_h[0] += 1.0F; // corrupt magic/header
        CHECK_THROWS_AS(eng.load_history(bad_h), std::invalid_argument);
        // Feed a partial block (< max_delay) and round-trip into a fresh
        // engine.
        const SizeType ns = 32;
        const std::vector<float> wf(16 * ns, 2.5F);
        std::vector<float> out(plan.get_dm_arr().size() *
                               eng.get_output_nsamps(ns));
        eng.execute(wf, out);
        std::vector<float> part_h(eng.history_state_size());
        eng.save_history(part_h);
        // The killed channel must be zeroed in the saved payload.
        const SizeType ctx = eng.get_max_delay() + eng.get_options().guard;
        for (SizeType i = 0; i < ctx; ++i) {
            CHECK(part_h[16 + (killed * ctx) + i] == 0.0F);
        }
        DDMTFFT eng2(plan, exec);
        CHECK_NOTHROW(eng2.load_history(part_h));
        const SizeType ns2 = 512;
        const std::vector<float> wf2(16 * ns2, 1.25F);
        std::vector<float> o1(plan.get_dm_arr().size() *
                              eng.get_output_nsamps(ns2));
        std::vector<float> o2(plan.get_dm_arr().size() *
                              eng2.get_output_nsamps(ns2));
        eng.execute(wf2, o1);
        eng2.execute(wf2, o2);
        CHECK(o1 == o2);
    }

    // Hole-free budget sweeps; min - 1 throws MemoryBudgetError.
    {
        const plans::DDMTPlan plan(1200.0F, 1500.0F, 256, 0.001F, 60.0F, 0.25F,
                                   0.0F);
        const auto total_at = [&](SizeType budget) {
            DDMTFFTOptions o{};
            o.max_memory_bytes = budget; // 0: unlimited
            return DDMTFFT::estimate_memory(plan, 1024, exec, 1, o)
                .usage.total();
        };
        const SizeType lo =
            DDMTFFT::estimate_minimum_memory(plan, 1024, exec).usage.total();
        const SizeType hi = total_at(0);
        if (exec.backend == Backend::kCPU) {
            REQUIRE(lo < hi);
        } else {
            REQUIRE(lo <= hi);
        }
        CHECK_THROWS_AS(total_at(lo - 1), MemoryBudgetError);
        for (const SizeType steps : {SizeType{14}, SizeType{19}}) {
            for (SizeType i = 0; i <= steps; ++i) {
                const SizeType b = lo + (((hi - lo) * i) / steps);
                CHECK(total_at(b) <= b);
            }
        }
    }
}

} // namespace dmt::ddmt_fft_cases
