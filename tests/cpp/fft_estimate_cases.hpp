#pragma once

// FDMTFFT::estimate_memory(), max_memory_bytes and execute_tail() cases
// shared by the CPU and GPU tests.

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "dmt/algorithms/fdmt_fft.hpp"

#include "test_random.hpp"

namespace dmt::fft_estimate {

using algorithms::FDMTFFT;
using algorithms::FDMTMemoryEstimate;

struct Case {
    std::string mode;
    SizeType beams;
    bool frac;
};

/// Modes, beams and integer / fractional delays.
inline std::vector<Case> cases() {
    std::vector<Case> out;
    for (const char* mode : {"valid", "full", "roll"}) {
        for (const SizeType beams : {1, 2}) {
            for (const bool frac : {true, false}) {
                out.push_back({mode, beams, frac});
            }
        }
    }
    return out;
}

inline void check(const FDMTMemoryEstimate& e, const FDMTFFT& f) {
    const auto got = f.get_memory_usage();
    CHECK(e.usage.plan == got.plan);
    CHECK(e.usage.state == got.state);
    CHECK(e.usage.history == got.history);
    CHECK(e.usage.workspace == got.workspace);
    CHECK(e.usage.output == got.output);
    CHECK(e.chunk_nsamps > 0);
}

/// Every overload and case on `exec` equals the built instance.
inline void check_all(const Exec& exec) {
    constexpr float kFMin  = 1000.0F;
    constexpr float kFMax  = 1500.0F;
    constexpr float kTsamp = 0.001F;
    for (const auto& c : cases()) {
        INFO(c.mode << " beams " << c.beams << " frac " << c.frac);
        const auto e =
            FDMTFFT::estimate_memory(kFMin, kFMax, 64, 1024, kTsamp, 80, 0, 1,
                                     true, c.mode, exec, c.beams, c.frac);
        const FDMTFFT f(kFMin, kFMax, 64, 1024, kTsamp, 80, 0, 1, true, c.mode,
                        exec, c.beams, c.frac);
        check(e, f);
        CHECK((e.host_staging == 0) == (exec.backend == Backend::kCPU));
    }
    std::vector<uint8_t> kill(64, 1);
    kill[5] = 0;
    const std::vector<IndexType> dt_grid{0, 3, 9, 20, 41, 80};
    check(FDMTFFT::estimate_memory(kFMin, kFMax, 64, 1024, kTsamp, dt_grid,
                                   true, "valid", exec, 1, true, kill),
          FDMTFFT(kFMin, kFMax, 64, 1024, kTsamp, dt_grid, true, "valid", exec,
                  1, true, kill));
    const std::vector<float> dm_grid{0.0F, 10.0F, 25.0F, 50.0F};
    check(
        FDMTFFT::estimate_memory(kFMin, kFMax, 64, 1024, kTsamp, dm_grid, false,
                                 "valid", exec),
        FDMTFFT(kFMin, kFMax, 64, 1024, kTsamp, dm_grid, false, "valid", exec));
    const plans::FDMTPlan plan(kFMin, kFMax, 64, 1024, kTsamp, 80, 0, 1,
                               "valid", 1);
    check(FDMTFFT::estimate_memory(plan, true, exec, 2),
          FDMTFFT(plan, true, exec, 2));
}

/// max_memory_bytes: the default budget changes nothing here, a tighter one
/// shortens the segments (estimate == instance, under the budget), and one
/// below the shortest segment, or any for an over-budget "roll", throws.
inline void check_budget(const Exec& exec) {
    constexpr float kFMin     = 1000.0F;
    constexpr float kFMax     = 1500.0F;
    constexpr float kTsamp    = 0.001F;
    constexpr SizeType kNs    = 4096;
    constexpr SizeType kNoCap = std::numeric_limits<SizeType>::max();
    const auto estimate = [&](const char* mode, bool frac, SizeType budget) {
        return FDMTFFT::estimate_memory(kFMin, kFMax, 64, kNs, kTsamp, 80, 0, 1,
                                        true, mode, exec, 1, frac, {}, budget);
    };
    for (const char* mode : {"valid", "full"}) {
        for (const bool frac : {true, false}) {
            INFO(mode << " frac " << frac);
            const auto e0 =
                FDMTFFT::estimate_memory(kFMin, kFMax, 64, kNs, kTsamp, 80, 0,
                                         1, true, mode, exec, 1, frac);
            const auto open  = estimate(mode, frac, kNoCap);
            const auto zero0 = estimate(mode, frac, 0);
            CHECK(e0.usage.total() == open.usage.total());
            CHECK(e0.chunk_nsamps == open.chunk_nsamps);
            CHECK(zero0.usage.total() == open.usage.total());
            CHECK(zero0.chunk_nsamps == open.chunk_nsamps);
            const SizeType budget = e0.usage.total() - 1;
            const auto e1         = estimate(mode, frac, budget);
            CHECK(e1.usage.total() <= budget);
            CHECK(e1.chunk_nsamps < e0.chunk_nsamps);
            check(e1, FDMTFFT(kFMin, kFMax, 64, kNs, kTsamp, 80, 0, 1, true,
                              mode, exec, 1, frac, {}, budget));
            const SizeType tiny = e0.usage.history + e0.usage.plan;
            CHECK_THROWS_AS(estimate(mode, frac, tiny), MemoryBudgetError);
            try {
                FDMTFFT(kFMin, kFMax, 64, kNs, kTsamp, 80, 0, 1, true, mode,
                        exec, 1, frac, {}, tiny);
                FAIL("expected MemoryBudgetError");
            } catch (const MemoryBudgetError& err) {
                CHECK(err.budget_bytes() == tiny);
                CHECK(err.required_bytes() > tiny);
                CHECK_THAT(err.what(), Catch::Matchers::ContainsSubstring(
                                           "over max_memory_bytes"));
            }
        }
    }
    const auto roll = estimate("roll", true, kNoCap);
    CHECK_THROWS_AS(estimate("roll", true, roll.usage.total() - 1),
                    MemoryBudgetError);
    CHECK_THROWS_WITH(estimate("roll", true, roll.usage.total() - 1),
                      Catch::Matchers::ContainsSubstring("mode 'roll'"));

    // Plan with >256 DM rows and a budget that shorter segments alone satisfy
    // must not introduce dm_batch= on CPU (shortens segments first).
    if (exec.backend == Backend::kCPU) {
        const plans::FDMTPlan wide_plan(1000.0F, 1500.0F, 256, 8192, 0.001F,
                                        400, 0, 1, "valid");
        REQUIRE(wide_plan.get_dmt_ndms() > 256);
        const auto e_unlim = FDMTFFT::estimate_memory(wide_plan, true, exec, 1,
                                                      true, {}, kNoCap);
        const SizeType mid_budget = e_unlim.usage.total() - (SizeType{1} << 20);
        const auto e_mid = FDMTFFT::estimate_memory(wide_plan, true, exec, 1,
                                                    true, {}, mid_budget);
        CHECK(e_mid.usage.total() <= mid_budget);
        CHECK(e_mid.chunk_nsamps < e_unlim.chunk_nsamps);
        CHECK(e_mid.selected_path.find("dm_batch=") == std::string::npos);
    }
}

/// execute_tail(): the padding reads as zero whatever it holds (the result
/// equals execute() of the zero-padded block, bitwise), and the stream ends
/// until reset_history() or load_history().
inline void check_tail(const Exec& exec) {
    constexpr SizeType kNch   = 64;
    constexpr SizeType kNs    = 1024;
    constexpr SizeType kBeams = 2;
    constexpr SizeType kTail  = 300;
    const plans::FDMTPlan plan(1100.0F, 1500.0F, kNch, kNs, 0.001F, 48);
    for (const bool frac : {true, false}) {
        INFO("frac " << frac);
        FDMTFFT a(plan, true, exec, kBeams, frac);
        FDMTFFT b(plan, true, exec, kBeams, frac);
        const auto n = kBeams * plan.get_dmt_size();
        std::vector<float> ra(n);
        std::vector<float> rb(n);
        const auto head = test_random::normal<float>(kBeams * kNch * kNs, 3);
        a.execute(head, ra);
        b.execute(head, rb);
        auto tail        = test_random::normal<float>(kBeams * kNch * kNs, 4);
        auto zero_padded = tail;
        for (SizeType row = 0; row < kBeams * kNch; ++row) {
            for (SizeType t = kTail; t < kNs; ++t) {
                tail[(row * kNs) + t]        = 1.0E4F; // garbage padding
                zero_padded[(row * kNs) + t] = 0.0F;
            }
        }
        a.execute_tail(std::span<const float>(tail), kTail, ra);
        b.execute(zero_padded, rb);
        CHECK(ra == rb);

        CHECK_THROWS_AS(a.execute(head, ra), std::logic_error);
        CHECK_THROWS_AS(a.execute_tail(std::span<const float>(tail), kTail, ra),
                        std::logic_error);
        CHECK_THROWS_AS(a.reset(head, ra), std::logic_error);
        std::vector<float> hist(a.history_state_size());
        CHECK_THROWS_AS(a.save_history(hist), std::logic_error);
        b.save_history(hist);
        a.load_history(hist); // resumes b's stream
        a.execute(head, ra);
        b.execute(head, rb);
        CHECK(ra == rb);
        a.reset_history();
        CHECK_NOTHROW(a.execute(head, ra));

        // Packed: codes past n_tail read as zero too.
        constexpr SizeType kBits = 8;
        FDMTFFT c(plan, true, exec, kBeams, frac);
        FDMTFFT d(plan, true, exec, kBeams, frac);
        std::vector<uint8_t> packed(kBeams * kNch * kNs);
        for (SizeType i = 0; i < packed.size(); ++i) {
            packed[i] = static_cast<uint8_t>((i * 37U) % 251U);
        }
        auto packed_zero = packed;
        for (SizeType row = 0; row < kBeams * kNch; ++row) {
            for (SizeType t = kTail; t < kNs; ++t) {
                packed_zero[(row * kNs) + t] = 0;
            }
        }
        c.execute_tail(std::span<const uint8_t>(packed), kBits, kTail, ra);
        d.execute(std::span<const uint8_t>(packed_zero), kBits, rb);
        CHECK(ra == rb);
    }
    {
        // A budget that forces overlap-save segments, and a tail that ends
        // inside one: the same equality.
        const plans::FDMTPlan long_plan(1100.0F, 1500.0F, kNch, 4096, 0.001F,
                                        48);
        const auto e0         = FDMTFFT::estimate_memory(long_plan, true, exec);
        const SizeType budget = e0.usage.total() - 1;
        const auto e1 = FDMTFFT::estimate_memory(long_plan, true, exec, 1, true,
                                                 {}, budget);
        REQUIRE(e1.chunk_nsamps * 2 < 4096);
        const SizeType n_tail = e1.chunk_nsamps + 77;
        FDMTFFT a(long_plan, true, exec, 1, true, {}, budget);
        FDMTFFT b(long_plan, true, exec, 1, true, {}, budget);
        std::vector<float> ra(long_plan.get_dmt_size());
        std::vector<float> rb(long_plan.get_dmt_size());
        const auto head = test_random::normal<float>(kNch * 4096, 5);
        a.execute(head, ra);
        b.execute(head, rb);
        auto tail        = test_random::normal<float>(kNch * 4096, 6);
        auto zero_padded = tail;
        for (SizeType c = 0; c < kNch; ++c) {
            for (SizeType t = n_tail; t < 4096; ++t) {
                tail[(c * 4096) + t]        = 7.0E3F;
                zero_padded[(c * 4096) + t] = 0.0F;
            }
        }
        a.execute_tail(std::span<const float>(tail), n_tail, ra);
        b.execute(zero_padded, rb);
        CHECK(ra == rb);
    }
    FDMTFFT f(plan, true, exec, kBeams);
    std::vector<float> out(kBeams * plan.get_dmt_size());
    const std::vector<float> block(kBeams * kNch * kNs, 0.0F);
    CHECK_THROWS_AS(f.execute_tail(std::span<const float>(block), 0, out),
                    std::invalid_argument);
    CHECK_THROWS_AS(f.execute_tail(std::span<const float>(block), kNs + 1, out),
                    std::invalid_argument);
    CHECK_NOTHROW(f.execute_tail(std::span<const float>(block), kNs, out));
    const plans::FDMTPlan full(1100.0F, 1500.0F, kNch, kNs, 0.001F, 48, 0, 1,
                               "full");
    FDMTFFT g(full, true, exec, kBeams);
    std::vector<float> out_full(kBeams * full.get_dmt_size());
    CHECK_THROWS_AS(g.execute_tail(std::span<const float>(block), 10, out_full),
                    std::invalid_argument);
}

} // namespace dmt::fft_estimate
