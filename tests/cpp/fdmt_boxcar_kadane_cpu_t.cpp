#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/fdmt_boxcar.hpp"
#include "dmt/algorithms/fdmt_fft_boxcar.hpp"
#include "dmt/common/candidate.hpp"
#include "dmt/common/plans.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/fdmt_int_tree.hpp"

#include "fdmt_boxcar_reference.hpp"
#include "test_helpers.hpp"

namespace {

using namespace dmt; // NOLINT(google-build-using-namespace)
using algorithms::FDMTBoxcar;
using algorithms::FDMTFFTBoxcar;

struct StreamRun {
    std::vector<RawCandidate> candidates;
    CandidateCounts counts{};
};

void append_view(StreamRun& run, const CandidateResultView& view) {
    REQUIRE(view.candidates.size() == view.emitted_count);
    run.counts.emitted_count += view.emitted_count;
    run.counts.total_detected += view.total_detected;
    run.counts.dropped_global += view.dropped_global;
    run.counts.dropped_per_dm += view.dropped_per_dm;
    run.candidates.insert(run.candidates.end(), view.candidates.begin(),
                          view.candidates.end());
}

void require_bit_exact(StreamRun actual, StreamRun expected) {
    CHECK(actual.counts.total_detected == expected.counts.total_detected);
    CHECK(actual.counts.emitted_count == expected.counts.emitted_count);
    CHECK(actual.counts.dropped_global == expected.counts.dropped_global);
    CHECK(actual.counts.dropped_per_dm == expected.counts.dropped_per_dm);
    boxcar_test::compare_exact(std::move(actual.candidates),
                               std::move(expected.candidates));
}

float next_gaussian(std::mt19937& rng) noexcept {
    constexpr double kInv2Pow32 = 1.0 / 4294967296.0;
    const double u1 = (static_cast<double>(rng()) + 0.5) * kInv2Pow32;
    const double u2 = (static_cast<double>(rng()) + 0.5) * kInv2Pow32;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(2.0 * std::numbers::pi * u2));
}

std::vector<std::vector<float>> make_float_blocks(const plans::FDMTPlan& plan,
                                                  SizeType beams,
                                                  SizeType blocks,
                                                  uint32_t seed) {
    std::mt19937 rng(seed);
    const SizeType nchans = plan.get_nchans();
    const SizeType nsamps = plan.get_nsamps();
    std::vector<std::vector<float>> out(
        blocks, std::vector<float>(beams * nchans * nsamps));
    for (SizeType k = 0; k < blocks; ++k) {
        for (float& x : out[k]) {
            x = next_gaussian(rng);
        }
        for (SizeType b = 0; b < beams; ++b) {
            for (SizeType c = 0; c < nchans; ++c) {
                for (SizeType t = 0; t < nsamps; ++t) {
                    const bool near_edge =
                        (t < 4) || (t + 5 >= nsamps) ||
                        (nsamps > 40 && t >= nsamps / 2 && t < nsamps / 2 + 7);
                    if (near_edge && ((c + b + k) % 2 == 0)) {
                        out[k][((b * nchans + c) * nsamps) + t] +=
                            (b == 0 ? 2.4F : 1.9F);
                    }
                }
            }
        }
    }
    return out;
}

std::vector<std::vector<uint8_t>>
make_packed_blocks(const plans::FDMTPlan& plan,
                   SizeType beams,
                   SizeType blocks,
                   SizeType nbits,
                   uint32_t seed) {
    std::mt19937 rng(seed);
    const uint32_t max_code   = (1U << nbits) - 1U;
    const SizeType nchans     = plan.get_nchans();
    const SizeType nsamps     = plan.get_nsamps();
    const SizeType row_bytes  = bit_pack_utils::packed_row_bytes(nsamps, nbits);
    const SizeType total_rows = beams * nchans;
    std::vector<std::vector<uint8_t>> packed(
        blocks, std::vector<uint8_t>(total_rows * row_bytes, 0U));
    for (SizeType k = 0; k < blocks; ++k) {
        for (SizeType r = 0; r < total_rows; ++r) {
            for (SizeType t = 0; t < nsamps; ++t) {
                uint32_t code = rng() & max_code;
                if ((t + 4 >= nsamps || t < 3) && ((r + k) % 3 == 0)) {
                    code = max_code;
                }
                if (nbits == 8) {
                    packed[k][(r * row_bytes) + t] = static_cast<uint8_t>(code);
                } else {
                    packed[k][(r * row_bytes) + (2 * t)] =
                        static_cast<uint8_t>(code & 0xFFU);
                    packed[k][(r * row_bytes) + (2 * t) + 1] =
                        static_cast<uint8_t>(code >> 8U);
                }
            }
        }
    }
    return packed;
}

BoxcarConfig
make_cfg(SizeType max_boxcar, float wtsp, float thresh, bool trap = false) {
    BoxcarConfig cfg;
    cfg.max_boxcar       = max_boxcar;
    cfg.wtsp             = wtsp;
    cfg.detect_thresh    = thresh;
    cfg.peak_mode        = PeakFindingMode::kContiguousPeakAcrossWidths;
    cfg.use_trapezoid    = trap;
    cfg.max_candidates   = 500000;
    cfg.max_cands_per_dm = 0;
    return cfg;
}

StreamRun run_float(const plans::FDMTPlan& plan,
                    BoxcarConfig cfg,
                    BoxcarScreenMode screen,
                    const std::vector<std::vector<float>>& blocks,
                    SizeType beams,
                    const std::vector<uint8_t>& ctor_mask              = {},
                    const std::vector<std::vector<uint8_t>>& call_mask = {}) {
    cfg.screen_mode = screen;
    FDMTBoxcar search(plan, cfg, true, Exec::cpu(), beams, 0, 0,
                      algorithms::kFDMTDefaultMaxMemory, ctor_mask);
    StreamRun run;
    for (SizeType k = 0; k < blocks.size(); ++k) {
        if (!call_mask.empty() && !call_mask[k].empty()) {
            append_view(run,
                        search.execute(std::span<const float>(blocks[k]),
                                       std::span<const uint8_t>(call_mask[k])));
        } else {
            append_view(run, search.execute(blocks[k]));
        }
    }
    append_view(run, search.drain());
    return run;
}

StreamRun run_packed(const plans::FDMTPlan& plan,
                     BoxcarConfig cfg,
                     BoxcarScreenMode screen,
                     const std::vector<std::vector<uint8_t>>& blocks,
                     SizeType beams) {
    cfg.screen_mode = screen;
    FDMTBoxcar search(plan, cfg, true, Exec::cpu(), beams);
    StreamRun run;
    for (const auto& block : blocks) {
        append_view(run, search.execute(std::span<const uint8_t>(block)));
    }
    append_view(run, search.drain());
    return run;
}

} // namespace

TEST_CASE("FDMTBoxcar CPU screen modes match bit-for-bit",
          "[boxcar][kadane][cpu]") {
    const plans::FDMTPlan plan(700.0F, 1200.0F, 16, 400, 0.001F,
                               std::vector<IndexType>{-32, -7, 0, 11, 63},
                               "valid", 2);

    SECTION("float streaming (rectangular, trapezoid, and wide boxcar)") {
        const auto blocks = make_float_blocks(plan, 2, 3, 101);
        for (const auto& [max_w, wtsp, trap, pm] :
             std::array<std::tuple<SizeType, float, bool, PeakFindingMode>, 4>{
                 {{64, 1.0F, false,
                   PeakFindingMode::kContiguousPeakAcrossWidths},
                  {64, 1.0F, false, PeakFindingMode::kContiguousPeakPerWidth},
                  {64, 1.25F, true,
                   PeakFindingMode::kContiguousPeakAcrossWidths},
                  {600, 1.25F, false,
                   PeakFindingMode::kContiguousPeakAcrossWidths}}}) {
            auto cfg      = make_cfg(max_w, wtsp, 3.0F, trap);
            cfg.peak_mode = pm;
            const auto ref =
                run_float(plan, cfg, BoxcarScreenMode::kPrefix, blocks, 2);
            REQUIRE(ref.counts.total_detected > 0);
            for (const auto screen :
                 {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
                require_bit_exact(run_float(plan, cfg, screen, blocks, 2), ref);
            }
        }
    }

    SECTION("packed 8-bit and 16-bit streaming") {
        for (const SizeType nbits : {SizeType{8}, SizeType{16}}) {
            const uint32_t max_code = (1U << nbits) - 1U;
            auto cfg                = make_cfg(64, 1.0F, 3.0F);
            cfg.input_nbits         = nbits;
            cfg.input_mean          = static_cast<float>(max_code) * 0.5F;
            cfg.noise_sigma         = std::sqrt(static_cast<float>(max_code) *
                                                (max_code + 2.0F) / 12.0F);
            const auto blocks =
                make_packed_blocks(plan, 1, 3, nbits, 200 + nbits);
            const auto ref =
                run_packed(plan, cfg, BoxcarScreenMode::kPrefix, blocks, 1);
            REQUIRE(ref.counts.total_detected > 0);
            for (const auto screen :
                 {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
                require_bit_exact(run_packed(plan, cfg, screen, blocks, 1),
                                  ref);
            }
        }
    }

    SECTION("16-bit wide boxcar (!has_int32 centered-float gate fallback)") {
        const plans::FDMTPlan wide_plan(700.0F, 1200.0F, 16, 256, 0.001F, 48);
        const float maxf  = 65535.0F;
        auto cfg          = make_cfg(600, 2.0F, 2.7F, true);
        cfg.input_nbits   = 16;
        cfg.input_mean    = maxf * 0.5F;
        cfg.noise_sigma   = std::sqrt(maxf * (maxf + 2.0F) / 12.0F);
        const auto blocks = make_packed_blocks(wide_plan, 1, 4, 16, 616U);
        const auto ref =
            run_packed(wide_plan, cfg, BoxcarScreenMode::kPrefix, blocks, 1);
        REQUIRE(ref.counts.total_detected > 0);
        for (const auto screen :
             {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
            require_bit_exact(run_packed(wide_plan, cfg, screen, blocks, 1),
                              ref);
        }
    }

    SECTION("16-bit smearing plan exceeding uint32 (!m_carry32 uint64 carry)") {
        const plans::FDMTPlan u64_plan(700.0F, 1200.0F, 8, 128, 0.001F,
                                       std::vector<IndexType>{0, 32, 16384},
                                       "valid", 1);
        REQUIRE_FALSE(
            algorithms::detail::int_search_fits_u32(u64_plan, true, 16));
        // The GPU kKeepBrightest uint64-carry plan of
        // fdmt_boxcar_overflow_t.cpp does not fit uint32_t either.
        const plans::FDMTPlan overflow_plan(
            700.0F, 1200.0F, 8, 1024, 0.001F,
            std::vector<IndexType>{0, 32, 16384});
        REQUIRE_FALSE(
            algorithms::detail::int_search_fits_u32(overflow_plan, true, 16));
        const float maxf  = 65535.0F;
        auto cfg          = make_cfg(32, 1.5F, 2.65F, true);
        cfg.input_nbits   = 16;
        cfg.input_mean    = maxf * 0.5F;
        cfg.noise_sigma   = std::sqrt(maxf * (maxf + 2.0F) / 12.0F);
        const auto blocks = make_packed_blocks(u64_plan, 1, 4, 16, 632U);
        const auto ref =
            run_packed(u64_plan, cfg, BoxcarScreenMode::kPrefix, blocks, 1);
        REQUIRE(ref.counts.total_detected > 0);
        for (const auto screen :
             {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
            require_bit_exact(run_packed(u64_plan, cfg, screen, blocks, 1),
                              ref);
        }
    }

    SECTION("constructor and per-call kill masks") {
        const auto blocks = make_float_blocks(plan, 1, 4, 303);
        const std::vector<uint8_t> ctor_mask{1, 1, 0, 1, 1, 1, 1, 0,
                                             1, 1, 1, 1, 0, 1, 1, 1};
        const std::vector<std::vector<uint8_t>> masks = {
            {},
            {1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1},
            std::vector<uint8_t>(16, 0),
            {1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1},
        };
        const auto cfg = make_cfg(64, 1.25F, 2.8F, true);
        const auto ref = run_float(plan, cfg, BoxcarScreenMode::kPrefix, blocks,
                                   1, ctor_mask, masks);
        REQUIRE(ref.counts.total_detected > 0);
        for (const auto screen :
             {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
            require_bit_exact(
                run_float(plan, cfg, screen, blocks, 1, ctor_mask, masks), ref);
        }
    }

    SECTION("kKeepBrightest overflow policy") {
        const auto blocks    = make_float_blocks(plan, 1, 3, 404);
        auto cfg             = make_cfg(64, 1.0F, 2.5F);
        cfg.overflow_policy  = OverflowPolicy::kKeepBrightest;
        cfg.max_candidates   = 32;
        cfg.max_cands_per_dm = 4;
        const auto ref =
            run_float(plan, cfg, BoxcarScreenMode::kPrefix, blocks, 1);
        REQUIRE(ref.counts.dropped_global + ref.counts.dropped_per_dm > 0);
        for (const auto screen :
             {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
            require_bit_exact(run_float(plan, cfg, screen, blocks, 1), ref);
        }
    }

    SECTION("FDMTFFTBoxcar") {
        const plans::FDMTPlan fft_plan(700.0F, 1200.0F, 8, 512, 0.001F,
                                       std::vector<IndexType>{0, 5, 19, 43});
        const auto blocks  = make_float_blocks(fft_plan, 1, 3, 505);
        const auto run_fft = [&](BoxcarScreenMode screen) {
            auto cfg        = make_cfg(48, 1.25F, 2.8F);
            cfg.screen_mode = screen;
            FDMTFFTBoxcar search(fft_plan, cfg, true, Exec::cpu(), 1, true);
            StreamRun run;
            for (const auto& block : blocks) {
                append_view(run, search.execute(block));
            }
            append_view(run, search.flush());
            return run;
        };
        const auto ref = run_fft(BoxcarScreenMode::kPrefix);
        REQUIRE(ref.counts.total_detected > 0);
        for (const auto screen :
             {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
            require_bit_exact(run_fft(screen), ref);
        }
    }
}

namespace {

std::vector<std::vector<uint8_t>>
make_random_packed(const plans::FDMTPlan& plan,
                   SizeType beams,
                   SizeType blocks,
                   SizeType nbits,
                   uint32_t seed) {
    std::mt19937 rng(seed);
    const SizeType bytes =
        beams * plan.get_nchans() *
        bit_pack_utils::packed_row_bytes(plan.get_nsamps(), nbits);
    std::vector<std::vector<uint8_t>> out(blocks, std::vector<uint8_t>(bytes));
    for (auto& block : out) {
        for (auto& byte : block) {
            byte = static_cast<uint8_t>(rng() & 0xFFU);
        }
    }
    return out;
}

// Packed search with an explicit fusion depth and chunk, blocks then drain.
StreamRun run_packed_fused(const plans::FDMTPlan& plan,
                           const BoxcarConfig& cfg,
                           const std::vector<std::vector<uint8_t>>& blocks,
                           SizeType beams,
                           SizeType fuse,
                           SizeType chunk,
                           SizeType* fuse_out = nullptr) {
    FDMTBoxcar search(plan, cfg, true, Exec::cpu(2), beams, fuse, chunk);
    if (fuse_out != nullptr) {
        *fuse_out = search.get_fuse_levels();
    }
    // These cases exercise the tree path, not the skewed window.
    REQUIRE(search.summary().find("skewed") == std::string::npos);
    StreamRun run;
    for (const auto& block : blocks) {
        append_view(run, search.execute(std::span<const uint8_t>(block)));
    }
    append_view(run, search.drain());
    return run;
}

BoxcarConfig packed_cfg(SizeType nbits, float thresh) {
    BoxcarConfig cfg    = make_cfg(32, 1.5F, thresh);
    cfg.input_nbits     = nbits;
    const double levels = std::ldexp(1.0, static_cast<int>(nbits));
    cfg.input_mean      = static_cast<float>((levels - 1.0) / 2.0);
    cfg.noise_sigma =
        static_cast<float>(std::sqrt(((levels * levels) - 1.0) / 12.0));
    return cfg;
}

} // namespace

TEST_CASE("FDMTBoxcar CPU fused integer search equals the unfused search",
          "[fdmt_boxcar][packed][fusion][cpu]") {
    // Tree path (explicit chunk; two beams never take the skewed window):
    // delays up to 900 samples exceed the 512-sample fusion tile, and 2000
    // samples in chunks of 1024 leave a partial tile.
    const plans::FDMTPlan plan(1200.0F, 1600.0F, 64, 2000, 0.001F, 900);
    for (const SizeType nbits : {1, 2, 4, 8, 16}) {
        for (const SizeType beams : {1, 2}) {
            DYNAMIC_SECTION("nbits=" << nbits << " beams=" << beams) {
                const auto cfg    = packed_cfg(nbits, 4.5F);
                const auto blocks = make_random_packed(plan, beams, 3, nbits,
                                                       700U + nbits + beams);
                SizeType fuse     = 0;
                const auto fused =
                    run_packed_fused(plan, cfg, blocks, beams,
                                     algorithms::kFDMTAutoFuse, 1024, &fuse);
                REQUIRE(fuse > 0);
                REQUIRE_FALSE(fused.candidates.empty());
                require_bit_exact(
                    fused, run_packed_fused(plan, cfg, blocks, beams, 0, 1024));
            }
        }
    }
    SECTION("saturated input reaches the 16-bit level bounds") {
        // Nearly every sample at the largest code: the fused tiles' uint16_t
        // levels then hold their exact bounds, which a level one past the
        // narrow ones would wrap.
        for (const SizeType nbits : {1, 2, 4, 8, 16}) {
            DYNAMIC_SECTION("nbits=" << nbits) {
                auto blocks =
                    make_random_packed(plan, 1, 3, nbits, 800U + nbits);
                for (auto& block : blocks) {
                    for (auto& byte : block) {
                        byte = (byte < 8U) ? uint8_t{0} : uint8_t{0xFF};
                    }
                }
                const auto cfg = packed_cfg(nbits, 4.5F);
                SizeType fuse  = 0;
                const auto fused =
                    run_packed_fused(plan, cfg, blocks, 1,
                                     algorithms::kFDMTAutoFuse, 1024, &fuse);
                REQUIRE(fuse > 0);
                REQUIRE_FALSE(fused.candidates.empty());
                require_bit_exact(
                    fused, run_packed_fused(plan, cfg, blocks, 1, 0, 1024));
            }
        }
    }
    SECTION("chan_dm plan") {
        // Level-0 boxes from the plan's (lag, s) table, random and nearly
        // saturated codes.
        const plans::FDMTPlan cd(1100.0F, 1714.0F, 64, 2000, 455.6e-6F, 600, 0,
                                 1, "valid", 0, 150.0);
        for (const SizeType nbits : {2, 8}) {
            for (const bool saturated : {false, true}) {
                DYNAMIC_SECTION("nbits=" << nbits
                                         << " saturated=" << saturated) {
                    auto blocks =
                        make_random_packed(cd, 1, 3, nbits, 900U + nbits);
                    if (saturated) {
                        for (auto& block : blocks) {
                            for (auto& byte : block) {
                                byte = (byte < 8U) ? uint8_t{0} : uint8_t{0xFF};
                            }
                        }
                    }
                    const auto cfg   = packed_cfg(nbits, 4.5F);
                    SizeType fuse    = 0;
                    const auto fused = run_packed_fused(
                        cd, cfg, blocks, 1, algorithms::kFDMTAutoFuse, 1024,
                        &fuse);
                    REQUIRE(fuse > 0);
                    REQUIRE_FALSE(fused.candidates.empty());
                    require_bit_exact(
                        fused, run_packed_fused(cd, cfg, blocks, 1, 0, 1024));
                }
            }
        }
    }
    SECTION("subband search, fusion at its cap") {
        const plans::FDMTPlan sub(1200.0F, 1600.0F, 64, 2000, 0.001F, 900, 0, 1,
                                  "valid", 1);
        const auto cfg    = packed_cfg(4, 4.5F);
        const auto blocks = make_random_packed(sub, 1, 3, 4, 731U);
        SizeType fuse     = 0;
        const auto fused  = run_packed_fused(sub, cfg, blocks, 1,
                                             sub.get_niters(), 1024, &fuse);
        // The engine's cap (below the searched subbands) or the plan's.
        CHECK(fuse == std::min(sub.get_niters() - sub.get_subband_depth(),
                               sub.get_max_fuse_levels()));
        REQUIRE(fuse > 0);
        require_bit_exact(fused,
                          run_packed_fused(sub, cfg, blocks, 1, 0, 1024));
    }
    SECTION("subband depth 2, two beams") {
        const plans::FDMTPlan sub(1200.0F, 1600.0F, 64, 2000, 0.001F, 900, 0, 1,
                                  "valid", 2);
        for (const SizeType nbits : {2, 8}) {
            const auto cfg    = packed_cfg(nbits, 4.5F);
            const auto blocks = make_random_packed(sub, 2, 3, nbits, 741U);
            SizeType fuse     = 0;
            const auto fused  = run_packed_fused(
                sub, cfg, blocks, 2, algorithms::kFDMTAutoFuse, 1024, &fuse);
            REQUIRE(fuse > 0);
            REQUIRE_FALSE(fused.candidates.empty());
            require_bit_exact(fused,
                              run_packed_fused(sub, cfg, blocks, 2, 0, 1024));
        }
    }
    SECTION("uint64 search state") {
        const plans::FDMTPlan u64_plan(700.0F, 1200.0F, 8, 1000, 0.001F,
                                       std::vector<IndexType>{0, 32, 16384},
                                       "valid", 1);
        REQUIRE_FALSE(
            algorithms::detail::int_search_fits_u32(u64_plan, true, 16));
        const auto cfg    = packed_cfg(16, 2.5F);
        const auto blocks = make_random_packed(u64_plan, 1, 20, 16, 733U);
        SizeType fuse     = 0;
        // Explicit depth: the automatic one stays 0 here (16384-sample
        // rings exceed the tile budget).
        const auto fused =
            run_packed_fused(u64_plan, cfg, blocks, 1, 2, 0, &fuse);
        REQUIRE(fuse > 0);
        REQUIRE_FALSE(fused.candidates.empty());
        require_bit_exact(fused,
                          run_packed_fused(u64_plan, cfg, blocks, 1, 0, 0));
    }
}

TEST_CASE("FDMTBoxcar Kadane float gate recovers after NaN in last tile",
          "[fdmt_boxcar][kadane][cpu]") {
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 16, 256, 0.001F, 16, 0, 1,
                               "valid", 0);
    auto cfg        = make_cfg(8, 1.0F, 5.0F);
    cfg.noise_sigma = 1.0F;

    SECTION("NaN in last tile before sample carry recovers in next block") {
        std::vector<std::vector<float>> blocks(
            2, std::vector<float>(plan.get_nchans() * plan.get_nsamps(), 0.0F));
        // Sample 220 lies in the last 64-sample gate tile [192, 256) and
        // outside the 7-sample prefix lookback carry [249, 256).
        for (SizeType c = 0; c < plan.get_nchans(); ++c) {
            test::set_float_bits(blocks[0][(c * plan.get_nsamps()) + 220],
                                 0x7FC00000U);
            blocks[1][(c * plan.get_nsamps()) + 120] = 6.0F;
        }
        const auto rk =
            run_float(plan, cfg, BoxcarScreenMode::kKadane, blocks, 1);
        const auto rp =
            run_float(plan, cfg, BoxcarScreenMode::kPrefix, blocks, 1);
        REQUIRE_FALSE(rk.candidates.empty());
        require_bit_exact(rk, rp);
    }

    SECTION("NaN in last sample carry recovers after carry clears") {
        std::vector<std::vector<float>> blocks(
            3, std::vector<float>(plan.get_nchans() * plan.get_nsamps(), 0.0F));
        for (SizeType c = 0; c < plan.get_nchans(); ++c) {
            test::set_float_bits(blocks[0][(c * plan.get_nsamps()) + 254],
                                 0x7FC00000U);
            blocks[2][(c * plan.get_nsamps()) + 120] = 6.0F;
        }
        const auto rk =
            run_float(plan, cfg, BoxcarScreenMode::kKadane, blocks, 1);
        const auto rp =
            run_float(plan, cfg, BoxcarScreenMode::kPrefix, blocks, 1);
        REQUIRE_FALSE(rk.candidates.empty());
        require_bit_exact(rk, rp);
    }
}
