#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>

#include "dmt/algorithms/fdmt.hpp"
#include "dmt/algorithms/fdmt_boxcar.hpp"
#include "dmt/common/plans.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/boxcar.hpp"
#include "dmt/boxcar_noise.hpp"
#include "dmt/fdmt_history.hpp"
#include "dmt/fdmt_skew.hpp"

#include "boxcar_driver_hook.hpp"
#include "fdmt_boxcar_overflow_reference.hpp"
#include "fdmt_boxcar_reference.hpp"
#include "test_helpers.hpp"
#include "test_random.hpp"

// Skewed-window streaming FDMT prototype (lib/dmt/fdmt_skew.hpp): on the
// benchmark presets' geometry it must reproduce the streaming tree engine
// bit for bit across consecutive blocks, for float input holding integers
// and for packed 8-bit input, at any chunk length and switch level.

namespace dmt {

using algorithms::FDMT;
using algorithms::kFDMTAutoFuse;
using algorithms::detail::FDMTSkewCpu;

namespace {

struct Preset {
    std::string name;
    float f_min;
    float f_max;
    float tsamp;
    SizeType nchans;
    float levin_tol;
};

// bench/suite/suite_common.hpp presets.
const Preset kCryopafLband{"cryopaf_lband", 1100.0F, 1714.0F,
                           455.6e-6F,       1152,    1.1F};
const Preset kMeerkatLband{"meerkat_lband", 856.0F, 1712.0F,
                           612.48e-6F,      4096,   1.1F};

plans::FDMTPlan make_plan(const Preset& p,
                          SizeType nsamps,
                          float dm_max,
                          SizeType subband_depth = 0) {
    const auto grid = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, dm_max, p.tsamp, p.tsamp, p.f_min, p.f_max, p.nchans,
        p.levin_tol);
    return {p.f_min, p.f_max, p.nchans, nsamps,
            p.tsamp, grid,    "valid",  subband_depth};
}

// 8-bit filterbank values as floats, and the same values packed.
struct Block {
    std::vector<float> values;
    std::vector<uint8_t> packed;
};

Block random_block(SizeType nchans, SizeType nsamps, unsigned seed) {
    Block b{.values = std::vector<float>(nchans * nsamps),
            .packed = dmt::test_random::uniform_int<uint8_t>(nchans * nsamps,
                                                             seed, 0, 255)};
    for (SizeType i = 0; i < b.values.size(); ++i) {
        b.values[i] = static_cast<float>(b.packed[i]);
    }
    return b;
}

std::vector<float> run_tree(FDMT& fdmt, const Block& b, bool packed) {
    std::vector<float> dmt(fdmt.get_plan().get_dmt_size(), -9.0F);
    if (packed) {
        fdmt.execute(std::span<const uint8_t>(b.packed), 8, dmt);
    } else {
        fdmt.execute(b.values, dmt);
    }
    return dmt;
}

std::vector<float> run_skew(FDMTSkewCpu& skew,
                            const plans::FDMTPlan& plan,
                            const Block& b,
                            bool packed) {
    std::vector<float> dmt(plan.get_dmt_size(), -9.0F);
    if (packed) {
        skew.execute(std::span<const uint8_t>(b.packed), 8, dmt);
    } else {
        skew.execute(b.values, dmt);
    }
    return dmt;
}

// Non-integer float input (double running sums): within float rounding.
void require_streams_close(const plans::FDMTPlan& plan,
                           SizeType nblocks,
                           SizeType leaf = 0) {
    FDMT tree(plan, true, Exec::cpu(), 1, kFDMTAutoFuse, true, 1024);
    FDMTSkewCpu skew(plan, true, 1, 1024, 4, 32, 0, false, true, 0, leaf);
    for (unsigned blk = 0; blk < nblocks; ++blk) {
        const auto wf = dmt::test_random::uniform_real<float>(
            plan.get_nchans() * plan.get_nsamps(), 7 + blk, -1.0F, 1.0F);
        std::vector<float> expected(plan.get_dmt_size(), -9.0F);
        std::vector<float> actual(plan.get_dmt_size(), -9.0F);
        tree.execute(wf, expected);
        skew.execute(wf, actual);
        // Each channel's box is summed in a different order (float shifted
        // adds against a double running sum): a few 1e-7 of its own
        // magnitude per channel, summed over nchans channels.
        float scale = 0.0F;
        for (const auto v : expected) {
            scale = std::max(scale, std::abs(v));
        }
        const double tol = (1e-5 * static_cast<double>(scale)) + 1e-4;
        double worst     = 0.0;
        for (SizeType i = 0; i < expected.size(); ++i) {
            worst = std::max(worst, std::abs(static_cast<double>(actual[i]) -
                                             static_cast<double>(expected[i])) /
                                        tol);
        }
        INFO("block " << blk << " worst |skew - tree| / tol = " << worst
                      << " (scale " << scale << ")");
        REQUIRE(worst <= 1.0);
        REQUIRE(scale > 0.0F);
    }
}

// Streams `nblocks` blocks through both engines and requires equality.
void require_streams_equal(const plans::FDMTPlan& plan,
                           bool smear,
                           bool packed,
                           SizeType level,
                           SizeType chunk_tree,
                           SizeType chunk_skew,
                           SizeType nblocks,
                           SizeType leaf = 0) {
    FDMT tree(plan, smear, Exec::cpu(), 1, kFDMTAutoFuse, true, chunk_tree);
    FDMTSkewCpu skew(plan, smear, 1, chunk_skew, level, packed ? 8 : 32, 0,
                     false, true, 0, leaf);
    if (leaf != 0) {
        REQUIRE(skew.get_leaf_level() == leaf);
        REQUIRE(skew.get_fuse_level() > leaf);
    }
    for (unsigned blk = 0; blk < nblocks; ++blk) {
        const auto b =
            random_block(plan.get_nchans(), plan.get_nsamps(), 100 + blk);
        const auto expected = run_tree(tree, b, packed);
        const auto actual   = run_skew(skew, plan, b, packed);
        INFO("block " << blk << " level " << level << " chunk " << chunk_skew
                      << " packed " << packed << " smear " << smear);
        // The tree wrote every sample (the fill is gone) and the sum is
        // the band's: a filterbank mean of 127.5 over nchans channels.
        REQUIRE(
            std::ranges::none_of(expected, [](float v) { return v == -9.0F; }));
        REQUIRE(expected.back() > 0.0F);
        REQUIRE_THAT(actual, Catch::Matchers::Equals(expected));
    }
}

// Streams `nblocks` blocks through execute_search of both make_fdmt_cpu
// (unskewed tree) and FDMTSkewCpu, requiring identical root samples.
void require_search_equal(const plans::FDMTPlan& plan,
                          bool smear,
                          bool packed,
                          bool search_u32,
                          SizeType chunk,
                          SizeType nblocks,
                          SizeType leaf = 0) {
    using algorithms::detail::boxcar_integer_sample;
    using algorithms::detail::boxcar_ring0;
    using algorithms::detail::boxcar_sample;
    using algorithms::detail::BoxcarRow;
    using algorithms::detail::FDMTEngineConfig;
    using algorithms::detail::FDMTSearchInput;
    using algorithms::detail::FDMTSearchSink;
    using algorithms::detail::make_boxcar_plans;
    using algorithms::detail::make_boxcar_rows;
    using algorithms::detail::make_fdmt_cpu;

    const BoxcarConfig cfg{.max_boxcar    = 16,
                           .wtsp          = 1.5F,
                           .detect_thresh = 6.0F,
                           .noise_sigma   = packed ? 12.0F : 1.0F,
                           .peak_mode =
                               PeakFindingMode::kContiguousPeakPerWidth,
                           .max_candidates   = 4096,
                           .max_cands_per_dm = 256,
                           .skip_cold_prefix = true,
                           .input_nbits = packed ? SizeType{8} : SizeType{32},
                           .input_mean  = packed ? 127.0F : 0.0F};
    const auto planes = make_boxcar_plans(plan, cfg, smear);
    const auto rows   = make_boxcar_rows(plan, planes);
    const FDMTEngineConfig ecfg{
        .use_box_smearing    = smear,
        .mode                = FDMTMode::kValid,
        .nbeams              = 1,
        .fuse_levels         = kFDMTAutoFuse,
        .int_tree            = false,
        .exec                = Exec::cpu(),
        .chunk_nsamps        = chunk,
        .max_fuse_levels     = plan.get_niters() - 1,
        .search_upper_levels = false,
        .search_nbits        = packed ? SizeType{8} : SizeType{32},
    };
    auto tree = make_fdmt_cpu(plan, ecfg);
    FDMTSkewCpu skew(plan, smear, 1, chunk, 4, packed ? 8 : 32, 0, packed,
                     search_u32, 0, leaf);

    struct Collector final : FDMTSearchSink {
        const std::vector<BoxcarRow>& rows;
        SizeType root;
        SizeType nsamps;
        bool packed;
        std::vector<double> out;
        Collector(const std::vector<BoxcarRow>& r,
                  SizeType rt,
                  SizeType ns,
                  bool pk)
            : rows(r),
              root(rt),
              nsamps(ns),
              packed(pk),
              out(r.size() * ns) {}
        void consume(SizeType level, const FDMTSearchInput& in) override {
            if (level != root) {
                return;
            }
            const SizeType t_base =
                static_cast<SizeType>(in.sample_begin % nsamps);
            for (SizeType d = 0; d < rows.size(); ++d) {
                const auto& row      = rows[d];
                const SizeType ring0 = boxcar_ring0(in, row);
                for (SizeType t = 0; t < in.nsamps; ++t) {
                    out[(d * nsamps) + t_base + t] =
                        packed ? static_cast<double>(boxcar_integer_sample(
                                     in, row, 0, t, true, ring0))
                               : static_cast<double>(
                                     boxcar_sample(in, row, 0, t, true, ring0));
                }
            }
        }
    };

    for (unsigned blk = 0; blk < nblocks; ++blk) {
        const auto b =
            random_block(plan.get_nchans(), plan.get_nsamps(), 300 + blk);
        Collector expected(rows, plan.get_niters(), plan.get_nsamps(), packed);
        Collector actual(rows, plan.get_niters(), plan.get_nsamps(), packed);
        if (packed) {
            tree->execute_search(b.packed, 8, expected);
            skew.execute_search(b.packed, 8, actual);
        } else {
            tree->execute_search(b.values, expected);
            skew.execute_search(b.values, actual);
        }
        REQUIRE_THAT(actual.out, Catch::Matchers::Equals(expected.out));
    }
}

} // namespace

TEST_CASE("FDMT skewed-window streaming is bit-exact with the tree engine",
          "[fdmt_cpu][cpu][skew]") {
    // Preset band, channel count and sampling with the DM range cut so the
    // case runs in seconds; the pruned piecewise Levin grid keeps the tree
    // structure of the full search. Delays span several chunks. The
    // MeerKAT geometry (4096 channels, four times the work) runs the two
    // basic streams; the variants below them do not depend on it.
    struct Case {
        const Preset* preset;
        float dm_max;
        SizeType nsamps;
    };
    const std::vector<Case> cases = {{&kCryopafLband, 250.0F, 4096},
                                     {&kMeerkatLband, 160.0F, 4096}};
    for (const auto& c : cases) {
        const auto plan = make_plan(*c.preset, c.nsamps, c.dm_max);
        DYNAMIC_SECTION(c.preset->name << " dt_max " << plan.get_dt_max()
                                       << " trials " << plan.get_dmt_ndms()) {
            REQUIRE(plan.get_dt_max() > 1024);
            const bool variants = c.preset == &kCryopafLband;
            SECTION("float input holding integers, smear, chunk 1024") {
                require_streams_equal(plan, true, false, 4, 1024, 1024, 3);
            }
            SECTION("packed 8-bit input, smear") {
                require_streams_equal(plan, true, true, 4, 1024, 1024, 3);
            }
            if (!variants) {
                continue; // MeerKAT: the two streams above only
            }
            SECTION("no box smearing, float and packed") {
                require_streams_equal(plan, false, false, 4, 1024, 1024, 2);
                require_streams_equal(plan, false, true, 4, 1024, 1024, 2);
            }
            SECTION("skew chunk 4096 vs tree chunk 1024, level 3 and 5") {
                require_streams_equal(plan, true, false, 3, 1024, 4096, 2);
                require_streams_equal(plan, true, true, 5, 2048, 4096, 2);
            }
            SECTION("uneven chunk") {
                require_streams_equal(plan, true, false, 4, 1024, 1000, 2);
            }
            SECTION("leaf levels 1 and 2 below fusion from level 4") {
                // The budget-chosen leaf levels (FDMTCpuEngine).
                require_streams_equal(plan, true, false, 4, 1024, 4096, 2, 1);
                require_streams_equal(plan, true, true, 4, 1024, 2048, 2, 2);
                require_streams_equal(plan, true, true, 4, 1024, 1024, 2, 1);
                require_search_equal(plan, true, true, true, 1024, 2, 1);
                require_search_equal(plan, true, false, true, 1024, 2, 2);
            }
            SECTION("non-integer float input agrees within rounding") {
                require_streams_close(plan, 2);
                require_streams_close(plan, 2, 1);
            }
            SECTION("execute_search float and packed integer (u32 and u64)") {
                require_search_equal(plan, true, false, true, 1024, 2);
                require_search_equal(plan, true, true, true, 1024, 2);
                require_search_equal(plan, true, true, false, 1024, 2);
            }
        }
    }
}

namespace {

// make_fdmt_cpu engine on the skewed-window path or the tree.
std::unique_ptr<algorithms::detail::FDMTEngine>
make_cpu_engine(const plans::FDMTPlan& plan, bool skew, SizeType chunk) {
    algorithms::detail::FDMTEngineConfig cfg{};
    cfg.exec         = Exec::cpu();
    cfg.chunk_nsamps = chunk;
    cfg.path         = skew ? algorithms::detail::FDMTPath::kSkewed
                            : algorithms::detail::FDMTPath::kTree;
    auto e           = algorithms::detail::make_fdmt_cpu(plan, cfg);
    REQUIRE(e->path() == cfg.path);
    return e;
}

std::vector<float> run_engine(algorithms::detail::FDMTEngine& e,
                              const plans::FDMTPlan& plan,
                              const Block& b,
                              bool packed) {
    std::vector<float> dmt(plan.get_dmt_size(), -9.0F);
    if (packed) {
        e.execute(std::span<const uint8_t>(b.packed), 8, dmt);
    } else {
        e.execute(b.values, dmt);
    }
    return dmt;
}

std::vector<float> random_floats(SizeType n, unsigned seed, float offset) {
    return dmt::test_random::uniform_real<float>(n, seed, offset - 1.0F,
                                                 offset + 1.0F);
}

void require_close(const std::vector<float>& actual,
                   const std::vector<float>& expected) {
    float scale = 0.0F;
    for (const auto v : expected) {
        scale = std::max(scale, std::abs(v));
    }
    const double tol = (1e-5 * static_cast<double>(scale)) + 1e-4;
    double worst     = 0.0;
    for (SizeType i = 0; i < expected.size(); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(actual[i]) -
                                         static_cast<double>(expected[i])) /
                                    tol);
    }
    INFO("worst |skew - tree| / tol = " << worst << " (scale " << scale << ")");
    REQUIRE(worst <= 1.0);
}

} // namespace

TEST_CASE("FDMT engine skewed path: wiring, history and input types",
          "[fdmt_cpu][cpu][skew]") {
    const auto plan    = make_plan(kCryopafLband, 4096, 250.0F);
    const SizeType nch = plan.get_nchans();
    const SizeType ns  = plan.get_nsamps();
    const auto blk     = [&](unsigned s) { return random_block(nch, ns, s); };
    REQUIRE(plan.get_dt_max() > 1024);

    SECTION("the engine path is bit-exact with the tree, float and packed") {
        for (const bool packed : {false, true}) {
            auto skew = make_cpu_engine(plan, true, 1024);
            auto tree = make_cpu_engine(plan, false, 1024);
            for (unsigned i = 0; i < 3; ++i) {
                const auto b = blk(10 + i);
                REQUIRE_THAT(run_engine(*skew, plan, b, packed),
                             Catch::Matchers::Equals(
                                 run_engine(*tree, plan, b, packed)));
            }
        }
    }

    SECTION("save/load resumes a stream exactly; layout is checked") {
        auto a = make_cpu_engine(plan, true, 1024);
        // The float size before any input (the ring is allocated lazily) and
        // once float input has arrived.
        const SizeType hsize = a->history_state_size();
        REQUIRE(hsize > 0);
        for (const bool packed : {false, true}) {
            a->reset_history();
            run_engine(*a, plan, blk(20), packed);
            run_engine(*a, plan, blk(21), packed);
            REQUIRE(a->history_state_size() == hsize);
            std::vector<float> hist(hsize);
            a->save_history(hist);
            const auto ref = run_engine(*a, plan, blk(22), packed);
            // A fresh instance, and the same instance after another stream.
            auto c = make_cpu_engine(plan, true, 1024);
            c->load_history(hist);
            REQUIRE_THAT(run_engine(*c, plan, blk(22), packed),
                         Catch::Matchers::Equals(ref));
            a->reset_history();
            run_engine(*a, plan, blk(99), !packed);
            a->load_history(hist);
            REQUIRE_THAT(run_engine(*a, plan, blk(22), packed),
                         Catch::Matchers::Equals(ref));
            // Round trip: save after load gives the same buffer back on an
            // instance whose ring holds float input (a). The fresh c took
            // the saved 8-bit samples into a packed ring (compact layout)
            // and kept it unless it then ran a float block.
            std::vector<float> again(hsize);
            a->load_history(hist);
            a->save_history(again);
            REQUIRE_THAT(again, Catch::Matchers::Equals(hist));
            REQUIRE((c->history_state_size() < hsize) == packed);
        }
        // A different skewed layout (chunk) or a non-skewed buffer throws.
        auto other = make_cpu_engine(plan, true, 2048);
        std::vector<float> hist(hsize);
        a->save_history(hist);
        if (other->history_state_size() == hsize) {
            REQUIRE_THROWS_AS(other->load_history(hist), std::invalid_argument);
        }
        std::vector<float> junk(hsize, 0.5F);
        REQUIRE_THROWS_AS(a->load_history(junk), std::invalid_argument);
        auto nan_hdr = hist;
        test::set_float_bits(nan_hdr[6], 0x7FC00000U); // quiet NaN
        REQUIRE_THROWS_AS(a->load_history(nan_hdr), std::invalid_argument);
        auto inf_hdr = hist;
        test::set_float_bits(inf_hdr[6], 0x7F800000U); // +infinity
        REQUIRE_THROWS_AS(a->load_history(inf_hdr), std::invalid_argument);
    }

    SECTION("the saved layout is pinned; a tree history is rejected") {
        // The size and header of a saved skewed history are part of the
        // format: buffers saved by an earlier build must keep loading.
        auto a               = make_cpu_engine(plan, true, 1024);
        auto same            = make_cpu_engine(plan, true, 1024);
        const SizeType hsize = a->history_state_size();
        REQUIRE(hsize > 0);
        CHECK(hsize == same->history_state_size());
        run_engine(*a, plan, blk(30), false);
        REQUIRE(a->history_state_size() == hsize);
        std::vector<float> hist(hsize);
        a->save_history(hist);
        CHECK(hist[0] ==
              static_cast<float>(algorithms::detail::kFDMTSkewHistMagic));
        CHECK(hist[1] == 1.0F);                               // version
        CHECK(hist[14] == static_cast<float>(sizeof(float))); // float ring
        // The same buffer marked as a plain-tree ("TR") history.
        auto tree_marked = hist;
        tree_marked[0] =
            static_cast<float>(algorithms::detail::kFDMTTreeHistMagic);
        REQUIRE_THROWS_AS(a->load_history(tree_marked), std::invalid_argument);
        // The rejected load left the stream as it was.
        auto b = make_cpu_engine(plan, true, 1024);
        b->load_history(hist);
        REQUIRE_THAT(
            run_engine(*a, plan, blk(31), false),
            Catch::Matchers::Equals(run_engine(*b, plan, blk(31), false)));
        // A real plain-tree history of the same plan does not load either.
        auto tree = make_cpu_engine(plan, false, 1024);
        run_engine(*tree, plan, blk(30), false);
        std::vector<float> tree_hist(tree->history_state_size());
        tree->save_history(tree_hist);
        CHECK(tree_hist[0] ==
              static_cast<float>(algorithms::detail::kFDMTTreeHistMagic));
        REQUIRE_THROWS_AS(a->load_history(tree_hist), std::invalid_argument);
    }

    SECTION("packed streams save a compact history; either layout loads") {
        // 8-bit: three samples per 24-bit float word; 16-bit: three in two.
        const auto pack16 = [&](unsigned seed) {
            const auto vals = dmt::test_random::uniform_int<uint32_t>(
                nch * ns, seed, 0, 65535);
            std::vector<uint8_t> bytes(2 * nch * ns);
            for (SizeType i = 0; i < nch * ns; ++i) {
                const auto v     = vals[i];
                bytes[2 * i]     = static_cast<uint8_t>(v & 0xFFU);
                bytes[2 * i + 1] = static_cast<uint8_t>(v >> 8);
            }
            return bytes;
        };
        for (const SizeType nbits : {SizeType{8}, SizeType{16}}) {
            CAPTURE(nbits);
            const auto run = [&](algorithms::detail::FDMTEngine& e,
                                 unsigned seed) {
                std::vector<float> dmt(plan.get_dmt_size(), -9.0F);
                if (nbits == 8) {
                    e.execute(std::span<const uint8_t>(blk(seed).packed), 8,
                              dmt);
                } else {
                    const auto bytes = pack16(seed);
                    e.execute(std::span<const uint8_t>(bytes), 16, dmt);
                }
                return dmt;
            };
            auto a                = make_cpu_engine(plan, true, 1024);
            const SizeType hfloat = a->history_state_size();
            run(*a, 60);
            run(*a, 61);
            const SizeType hsize = a->history_state_size();
            // N ring samples: N float words, ceil(N / 3) * nbits / 8 packed.
            const SizeType saved = hfloat - hsize;
            REQUIRE(hsize < hfloat);
            REQUIRE(saved > (nbits == 8 ? hfloat / 2 : hfloat / 4));
            std::vector<float> hist(hsize);
            a->save_history(hist);
            for (SizeType i = 16; i < 1024; ++i) { // packed ring words
                REQUIRE(hist[i] == std::floor(hist[i]));
                REQUIRE(hist[i] < 16777216.0F);
            }
            const auto ref = run(*a, 62);
            // A fresh instance (float-built, ring not yet allocated).
            auto c = make_cpu_engine(plan, true, 1024);
            c->load_history(hist);
            REQUIRE(c->history_state_size() == hsize);
            REQUIRE_THAT(run(*c, 62), Catch::Matchers::Equals(ref));
            // Round trip.
            c->load_history(hist);
            std::vector<float> again(hsize);
            c->save_history(again);
            REQUIRE_THAT(again, Catch::Matchers::Equals(hist));
            // An instance whose ring already holds float input keeps its
            // float layout and decodes the packed ring into it.
            auto f = make_cpu_engine(plan, true, 1024);
            run_engine(*f, plan, blk(63), false);
            REQUIRE(f->history_state_size() == hfloat);
            f->load_history(hist);
            REQUIRE(f->history_state_size() == hfloat);
            REQUIRE_THAT(run(*f, 62), Catch::Matchers::Equals(ref));
            // ... and its float-layout save loads back into a packed ring.
            f->load_history(hist);
            std::vector<float> fhist(hfloat);
            f->save_history(fhist);
            auto g = make_cpu_engine(plan, true, 1024);
            g->load_history(fhist);
            REQUIRE(g->history_state_size() == hsize);
            REQUIRE_THAT(run(*g, 62), Catch::Matchers::Equals(ref));
            // Altered words and wrong sizes throw, leaving the stream alone.
            for (const float bad : {0.5F, 16777216.0F, -1.0F}) {
                auto broken = hist;
                broken[17]  = bad;
                REQUIRE_THROWS_AS(c->load_history(broken),
                                  std::invalid_argument);
            }
            std::vector<float> shorter(hist.begin(), hist.end() - 1);
            REQUIRE_THROWS_AS(c->load_history(shorter), std::invalid_argument);
            if (nbits == 8) {
                // A packed-built (8-bit) engine is compact from the start.
                FDMTSkewCpu p8(plan, true, 4, 1024, 4, 8);
                REQUIRE(p8.history_state_size() < hfloat);
            }
        }
    }

    SECTION("switching input type keeps the stream (matches the tree)") {
        // float (integers) -> packed -> float -> packed, and the reverse.
        // Rows straddling a switch mix the two box-mean conventions in the
        // tree (its stored rows keep the previous block's) but take the
        // current block's in the skewed engine (recomputed from samples):
        // they differ by the packed rounding, at most half an LSB per
        // channel, and only within dt_max samples of the switch. Every
        // later sample is bit-identical, so no history was lost.
        const auto t_edge  = static_cast<SizeType>(plan.get_dt_max()) + 1;
        const double bound = 0.5 * static_cast<double>(nch);
        for (const bool first_packed : {false, true}) {
            auto skew = make_cpu_engine(plan, true, 1024);
            auto tree = make_cpu_engine(plan, false, 1024);
            for (unsigned i = 0; i < 4; ++i) {
                const bool packed = first_packed == (i % 2 == 0);
                const auto b      = blk(30 + i);
                const auto xs     = run_engine(*skew, plan, b, packed);
                const auto xt     = run_engine(*tree, plan, b, packed);
                SizeType late     = 0;
                double worst      = 0.0;
                for (SizeType q = 0; q < xs.size(); ++q) {
                    const double d = std::abs(static_cast<double>(xs[q]) -
                                              static_cast<double>(xt[q]));
                    late += (q % ns >= t_edge && d != 0.0) ? 1 : 0;
                    worst = std::max(worst, d);
                }
                INFO("block " << i << " packed " << packed << " worst " << worst
                              << " bound " << bound);
                REQUIRE(late == 0);
                REQUIRE(worst <= (i == 0 ? 0.0 : bound));
            }
        }
    }

    SECTION("integer blocks after non-integer history stay within rounding") {
        // An integer block (here zeros: a dropped-data gap) must not take
        // the integer running sums while non-integer samples are in reach.
        auto skew = make_cpu_engine(plan, true, 1024);
        auto tree = make_cpu_engine(plan, false, 1024);
        std::vector<float> a(plan.get_dmt_size());
        std::vector<float> b(plan.get_dmt_size());
        const auto nonint = random_floats(nch * ns, 5, 3.0F);
        const std::vector<float> zeros(nch * ns, 0.0F);
        const auto ints = blk(40).values;
        for (const auto* wf : {&nonint, &zeros, &ints, &ints}) {
            skew->execute(*wf, a);
            tree->execute(*wf, b);
            require_close(a, b);
        }
    }

    SECTION("float->packed transition with negative/fractional/large history") {
        auto skew = make_cpu_engine(plan, true, 1024);
        auto tree = make_cpu_engine(plan, false, 1024);
        std::vector<float> a(plan.get_dmt_size());
        std::vector<float> b(plan.get_dmt_size());
        // Block 0: float with negative integers, fractional floats, and > 65535
        std::vector<float> fblk(nch * ns);
        for (SizeType i = 0; i < fblk.size(); ++i) {
            if (i % 3 == 0) {
                fblk[i] = -7.0F;
            } else if (i % 3 == 1) {
                fblk[i] = 3.25F;
            } else {
                fblk[i] = 70000.0F;
            }
        }
        skew->execute(fblk, a);
        tree->execute(fblk, b);
        require_close(a, b);

        // Block 1: packed 8-bit block while float history is still in reach.
        const auto pblk = blk(77);
        const auto xs   = run_engine(*skew, plan, pblk, /*packed=*/true);
        // Reference: tree running equivalent float values of pblk.
        std::vector<float> ref(plan.get_dmt_size());
        tree->execute(pblk.values, ref);
        // Must stay close (no uint32 wraparound ~4.29e9!).
        const double bound = 0.5 * static_cast<double>(nch) + 1.0;
        double worst       = 0.0;
        for (SizeType q = 0; q < xs.size(); ++q) {
            REQUIRE(utils::is_finite_bits(xs[q]));
            worst = std::max(worst, std::abs(static_cast<double>(xs[q]) -
                                             static_cast<double>(ref[q])));
        }
        CHECK(worst <= bound);
    }

    SECTION("load_history rejects NaN/Inf in packed ring words") {
        FDMTSkewCpu e(plan, true, 4, 1024, 4, 8);
        const auto pblk = blk(55);
        std::vector<float> out(plan.get_dmt_size());
        e.execute(pblk.packed, 8, out);
        std::vector<float> hist(e.history_state_size());
        e.save_history(hist);
        const float nan_f = std::bit_cast<float>(0x7FC00000U);
        const float inf_f = std::bit_cast<float>(0x7F800000U);
        auto bad_nan      = hist;
        bad_nan.back()    = nan_f;
        // Corrupt a packed ring word (right after the header).
        bad_nan[algorithms::detail::kFDMTHistHeader] = nan_f;
        CHECK_THROWS_AS(e.load_history(bad_nan), std::invalid_argument);
        auto bad_inf                                 = hist;
        bad_inf[algorithms::detail::kFDMTHistHeader] = inf_f;
        CHECK_THROWS_AS(e.load_history(bad_inf), std::invalid_argument);
    }

    SECTION("a packed-only skew engine rejects float input") {
        // Ring widening (packed -> float) happens only on float-capable
        // instances (nbits 32, as the engine builds them for transforms);
        // an instance built for packed input refuses float blocks rather
        // than widening its ring under 4-byte running-sum stripes.
        FDMTSkewCpu skew(plan, true, 1, 1024, 4, 8);
        const auto b0 = blk(50);
        std::vector<float> a(plan.get_dmt_size());
        skew.execute(std::span<const uint8_t>(b0.packed), 8, a);
        REQUIRE_THROWS_AS(skew.execute(b0.values, a), std::invalid_argument);
    }
}

namespace {

struct SearchRun {
    std::vector<RawCandidate> candidates;
    std::string path;
    uint64_t latency{0};
    uint64_t searched{0};
    algorithms::FDMTBoxcarMemoryUsage usage_before{};
    algorithms::FDMTBoxcarMemoryUsage usage_after{};
};

struct SearchBlock {
    std::vector<float> values;
    std::vector<uint8_t> packed;
};

SearchBlock search_block(SizeType n, unsigned seed) {
    SearchBlock b{.values = std::vector<float>(n),
                  .packed = test_random::uniform_int<uint8_t>(n, seed, 0, 255)};
    for (SizeType i = 0; i < n; ++i) {
        b.values[i] = static_cast<float>(b.packed[i]) - 128.0F;
    }
    return b;
}

BoxcarConfig search_config(bool packed, float wtsp = 1.5F) {
    return BoxcarConfig{.max_boxcar    = 24,
                        .wtsp          = wtsp,
                        .detect_thresh = 4.2F,
                        .noise_sigma   = 73.9F,
                        .peak_mode = PeakFindingMode::kContiguousPeakPerWidth,
                        .max_candidates   = 1U << 20,
                        .max_cands_per_dm = 0,
                        .skip_cold_prefix = true,
                        .input_nbits      = packed ? SizeType{8} : SizeType{32},
                        .input_mean       = packed ? 127.5F : 0.0F};
}

auto cand_key(const RawCandidate& c) {
    return std::tuple(c.subband_level, c.subband_idx, c.dm_idx, c.filter_idx,
                      c.begin_sample, c.end_sample, c.peak_sample);
}

void require_same_before(std::vector<RawCandidate> actual,
                         std::vector<RawCandidate> expected,
                         uint64_t cutoff,
                         float snr_rtol = 0.0F) {
    const auto keep = [&](std::vector<RawCandidate>& v) {
        std::erase_if(v, [&](const RawCandidate& c) {
            return c.end_sample + 1 >= cutoff;
        });
        std::ranges::sort(v, {}, cand_key);
    };
    keep(actual);
    keep(expected);
    REQUIRE(expected.size() > 100);
    REQUIRE(actual.size() == expected.size());
    SizeType sub  = 0;
    SizeType stag = 0;
    for (const auto& e : expected) {
        sub += e.subband_level > 0 ? 1 : 0;
        stag += (e.flags & kCandidateFlagStaggered) != 0 ? 1 : 0;
    }
    const auto same = [&](const RawCandidate& a, const RawCandidate& e) {
        return cand_key(a) == cand_key(e) && a.flags == e.flags &&
               (snr_rtol == 0.0F
                    ? a.snr == e.snr
                    : Catch::Matchers::WithinRel(e.snr, snr_rtol).match(a.snr));
    };
    for (SizeType i = 0; i < actual.size(); ++i) {
        const auto& a = actual[i];
        const auto& e = expected[i];
        if (same(a, e)) {
            continue;
        }
        INFO("candidate " << i << " level " << e.subband_level << " band "
                          << e.subband_idx << " dm " << e.dm_idx << " filter "
                          << e.filter_idx << " [" << e.begin_sample << ", "
                          << e.end_sample << "] snr " << e.snr);
        REQUIRE(cand_key(a) == cand_key(e));
        REQUIRE(a.flags == e.flags);
        if (snr_rtol == 0.0F) {
            REQUIRE(a.snr == e.snr);
        } else {
            REQUIRE_THAT(a.snr, Catch::Matchers::WithinRel(e.snr, snr_rtol));
        }
    }
    REQUIRE(sub > 0);
    REQUIRE(stag > 0);
    REQUIRE(sub < actual.size());
}

/// Runs public FDMTBoxcar over `nblocks` blocks, using
/// estimate_minimum_memory() when `skew` is true (so the skewed/windowed path
/// is chosen) and default budget when `skew` is false (so the tree path is
/// chosen). `bad_call_at` (with `masks`): before that block (nblocks: before
/// flush() or drain()), a call with a different mask fails: rejected before the
/// engine commits it (a short waterfall), or with `after_commit`, thrown by
/// the transform after the commit (test::BoxcarDriverHook). `row_lags`
/// (host float input): each searched row's lag on the skewed path (0:
/// unlagged), in plane order.
SearchRun
run_boxcar_stream(const plans::FDMTPlan& plan,
                  Exec exec,
                  bool skew,
                  bool packed,
                  SizeType nblocks,
                  SizeType chunk                                   = 1024,
                  bool drain                                       = false,
                  const std::vector<std::vector<uint8_t>>* masks   = nullptr,
                  float wtsp                                       = 1.5F,
                  const BoxcarConfig* box_in                       = nullptr,
                  std::vector<std::vector<RawCandidate>>* per_call = nullptr,
                  bool manual_zero_drain                           = false,
                  SizeType bad_call_at                             = SIZE_MAX,
                  bool after_commit                                = false,
                  std::vector<uint64_t>* row_lags                  = nullptr) {
    BoxcarConfig box =
        box_in != nullptr ? *box_in : search_config(packed, wtsp);
    if (masks != nullptr) {
        box.per_call_masks = true;
    }
    std::optional<test::BoxcarDriverHook> hook;
    std::vector<std::vector<uint64_t>> lags;
    std::vector<plans::BoxcarPlanePlan> planes;
    if (after_commit || row_lags != nullptr) {
        hook.emplace();
    }
    if (row_lags != nullptr) {
        planes = algorithms::detail::make_boxcar_plans(plan, box, true);
        hook->level_rows.assign(plan.get_niters() + 1, 0);
        for (const auto& p : planes) {
            hook->level_rows[p.level] += p.dm_grid.size();
        }
        hook->lags = &lags;
    }
    SizeType budget     = algorithms::kFDMTDefaultMaxMemory;
    SizeType used_chunk = chunk;
    std::string path_str;
    if (skew) {
        const auto min = algorithms::FDMTBoxcar::estimate_minimum_memory(
            plan, box, true, exec, 1, kFDMTAutoFuse, used_chunk);
        budget   = min.max_memory_bytes;
        path_str = min.selected_path;
    }
    algorithms::FDMTBoxcar search(plan, box, true, exec, 1, kFDMTAutoFuse,
                                  used_chunk, budget);
    SearchRun run;
    run.path          = std::move(path_str);
    run.latency       = search.get_search_latency();
    const SizeType n  = plan.get_nchans() * plan.get_nsamps();
    uint64_t frontier = 0;
    const auto add    = [&](const CandidateResultView& r) {
        if (per_call != nullptr) {
            per_call->emplace_back(r.candidates.begin(), r.candidates.end());
        } else {
            REQUIRE_FALSE(r.overflowed());
        }
        for (const auto& c : r.candidates) {
            REQUIRE(c.begin_sample >= frontier);
        }
        run.candidates.insert(run.candidates.end(), r.candidates.begin(),
                              r.candidates.end());
        const uint64_t next = search.get_candidate_frontier();
        REQUIRE(next >= frontier);
        frontier = next;
    };
    const auto bad_call = [&] {
        std::vector<uint8_t> bad_mask(plan.get_nchans(), 1);
        for (SizeType c = 0; c < bad_mask.size() / 2; ++c) {
            bad_mask[c] = 0;
        }
        if (after_commit) {
            const auto bad = search_block(n, 7777);
            hook->armed    = true;
            REQUIRE_THROWS_AS(
                search.execute(std::span<const float>(bad.values),
                               std::span<const uint8_t>(bad_mask)),
                std::runtime_error);
            REQUIRE_FALSE(hook->armed);
            return;
        }
        const std::vector<float> bad_wf(n - 1, 0.0F);
        REQUIRE_THROWS_AS(search.execute(std::span<const float>(bad_wf),
                                         std::span<const uint8_t>(bad_mask)),
                          std::invalid_argument);
    };
    for (SizeType b = 0; b < nblocks; ++b) {
        const auto blk = search_block(n, 900 + static_cast<unsigned>(b));
        if (masks != nullptr && b == bad_call_at) {
            bad_call();
        }
        if (masks != nullptr) {
            add(search.execute(std::span<const float>(blk.values),
                               std::span<const uint8_t>((*masks)[b])));
        } else if (packed) {
            add(search.execute(std::span<const uint8_t>(blk.packed)));
        } else {
            add(search.execute(std::span<const float>(blk.values)));
        }
    }
    if (masks != nullptr && bad_call_at == nblocks && nblocks > 0) {
        bad_call();
    }
    if (row_lags != nullptr) {
        row_lags->clear();
        for (SizeType l = 0; l < hook->level_rows.size(); ++l) {
            for (SizeType r = 0; r < hook->level_rows[l]; ++r) {
                row_lags->push_back(
                    l < lags.size() && !lags[l].empty() ? lags[l][r] : 0);
            }
        }
    }
    run.usage_before = search.get_memory_usage();
    if (drain && manual_zero_drain && run.latency > 0) {
        const uint64_t end = nblocks * plan.get_nsamps();
        const SizeType pad = static_cast<SizeType>(
            (run.latency + plan.get_nsamps() - 1) / plan.get_nsamps());
        const auto last_mask   = masks != nullptr && nblocks > 0
                                     ? std::span<const uint8_t>(masks->back())
                                     : std::span<const uint8_t>{};
        const auto add_clamped = [&](const CandidateResultView& r) {
            REQUIRE_FALSE(r.overflowed());
            for (const auto& c : r.candidates) {
                if (c.end_sample < end) {
                    run.candidates.push_back(c);
                }
            }
        };
        if (packed) {
            const std::vector<uint8_t> zeros(n, 0);
            for (SizeType p = 0; p < pad; ++p) {
                add_clamped(search.execute(std::span<const uint8_t>(zeros)));
            }
        } else {
            const std::vector<float> zeros(n, 0.0F);
            for (SizeType p = 0; p < pad; ++p) {
                add_clamped(
                    search.execute(std::span<const float>(zeros), last_mask));
            }
        }
        add_clamped(search.flush());
        run.searched = end;
    } else if (drain) {
        add(search.drain());
        run.searched = search.get_searched_nsamps();
    } else {
        add(search.flush());
        run.searched = search.get_searched_nsamps();
    }
    run.usage_after = search.get_memory_usage();
    return run;
}

// Kill masks changing every block (a fifth to two fifths of the channels,
// one block without a mask), for the per-call mask tests.
std::vector<std::vector<uint8_t>> changing_masks(SizeType nchans,
                                                 SizeType blocks) {
    std::vector<std::vector<uint8_t>> masks;
    for (SizeType b = 0; b < blocks; ++b) {
        if (b == 2) {
            masks.emplace_back();
            continue;
        }
        std::mt19937 gen(500 + static_cast<unsigned>(b));
        std::bernoulli_distribution kill(0.2 + (0.05 * static_cast<double>(b)));
        std::vector<uint8_t> m(nchans);
        for (auto& v : m) {
            v = kill(gen) ? 0 : 1;
        }
        masks.push_back(std::move(m));
    }
    return masks;
}

// drain() through the engine's zero blocks (no input block read, staged
// or allocated) against manually feeding host zero blocks through execute():
// the same candidates, bit for bit, and no memory added.
void check_zero_drain(const plans::FDMTPlan& plan,
                      Exec exec,
                      bool packed,
                      const std::vector<std::vector<uint8_t>>* masks) {
    const SizeType blocks = masks != nullptr ? masks->size() : 3;
    const auto fresh =
        run_boxcar_stream(plan, exec, true, packed, blocks, 0, true, masks);
    const auto ref =
        run_boxcar_stream(plan, exec, true, packed, blocks, 0, true, masks,
                          1.5F, nullptr, nullptr, /*manual_zero_drain=*/true);
    REQUIRE(fresh.latency > 0);
    REQUIRE(fresh.searched == blocks * plan.get_nsamps());
    REQUIRE(ref.searched == fresh.searched);
    require_same_before(fresh.candidates, ref.candidates, UINT64_MAX);
    CHECK(fresh.usage_after.total() == fresh.usage_before.total());
    CHECK(fresh.usage_after.staging == fresh.usage_before.staging);
}

} // namespace

TEST_CASE("FDMTBoxcar skewed path: subband search matches the tree",
          "[fdmt_cpu][cpu][skew][boxcar]") {
    for (const SizeType depth : {SizeType{1}, SizeType{3}, SizeType{5}}) {
        const auto plan = make_plan(kCryopafLband, 2048, 250.0F, depth);
        for (const bool packed : {false, true}) {
            DYNAMIC_SECTION("depth " << depth << " packed " << packed) {
                constexpr SizeType kBlocks = 3;
                const auto skew = run_boxcar_stream(plan, Exec::cpu(), true,
                                                    packed, kBlocks, 0);
                const auto tree = run_boxcar_stream(plan, Exec::cpu(), false,
                                                    packed, kBlocks, 1024);
                REQUIRE(skew.latency > 0);
                REQUIRE(tree.latency == 0);
                const uint64_t cutoff =
                    (kBlocks * plan.get_nsamps()) -
                    static_cast<uint64_t>(plan.get_dt_max()) - 64;
                require_same_before(skew.candidates, tree.candidates, cutoff);
            }
        }
    }
}

TEST_CASE("FDMTBoxcar skewed path: drain() searches the lagged tail",
          "[fdmt_cpu][cpu][skew][boxcar]") {
    constexpr SizeType kBlocks = 3;
    for (const SizeType depth : {SizeType{1}, SizeType{3}}) {
        const auto plan  = make_plan(kCryopafLband, 4096, 250.0F, depth);
        const uint64_t n = kBlocks * plan.get_nsamps();
        for (const bool packed : {false, true}) {
            DYNAMIC_SECTION("depth " << depth << " packed " << packed) {
                const auto skew = run_boxcar_stream(plan, Exec::cpu(), true,
                                                    packed, kBlocks, 0, true);
                const auto tree = run_boxcar_stream(
                    plan, Exec::cpu(), false, packed, kBlocks, 1024, true);
                REQUIRE(skew.latency > 0);
                REQUIRE(tree.latency == 0);
                REQUIRE(skew.searched == n);
                REQUIRE(tree.searched == n);
                for (const auto& c : skew.candidates) {
                    REQUIRE(c.end_sample < n);
                }
                require_same_before(skew.candidates, tree.candidates,
                                    UINT64_MAX);
                const auto flushed = run_boxcar_stream(
                    plan, Exec::cpu(), true, packed, kBlocks, 0, false);
                REQUIRE(flushed.searched == n - skew.latency);
                REQUIRE(flushed.candidates.size() < skew.candidates.size());
            }
        }
    }
}

TEST_CASE("FDMTBoxcar skewed path: drain() pads without an input block",
          "[fdmt_cpu][cpu][skew][boxcar][drain]") {
    for (const SizeType depth : {SizeType{1}, SizeType{3}}) {
        const auto plan  = make_plan(kCryopafLband, 2048, 250.0F, depth);
        const auto masks = changing_masks(plan.get_nchans(), 4);
        for (const bool packed : {false, true}) {
            for (const bool masked : {false, true}) {
                if (packed && masked) {
                    continue; // per-call masks need float input
                }
                DYNAMIC_SECTION("depth " << depth << " packed " << packed
                                         << " masked " << masked) {
                    check_zero_drain(plan, Exec::cpu(), packed,
                                     masked ? &masks : nullptr);
                }
            }
        }
    }
}

TEST_CASE("FDMTBoxcar skewed path: per-call masks match the tree",
          "[fdmt_cpu][cpu][skew][boxcar][mask]") {
    constexpr SizeType kBlocks = 4;
    for (const SizeType depth : {SizeType{1}, SizeType{3}}) {
        DYNAMIC_SECTION("depth " << depth) {
            const auto plan  = make_plan(kCryopafLband, 2048, 250.0F, depth);
            const auto masks = changing_masks(plan.get_nchans(), kBlocks);
            const auto skew  = run_boxcar_stream(plan, Exec::cpu(), true, false,
                                                 kBlocks, 0, true, &masks);
            const auto tree = run_boxcar_stream(plan, Exec::cpu(), false, false,
                                                kBlocks, 1024, true, &masks);
            REQUIRE(skew.latency > 0);
            REQUIRE(tree.latency == 0);
            require_same_before(skew.candidates, tree.candidates, UINT64_MAX);
            const auto plain = run_boxcar_stream(
                plan, Exec::cpu(), false, false, kBlocks, 1024, true, nullptr);
            REQUIRE(plain.candidates.size() != tree.candidates.size());
        }
    }
}

TEST_CASE("FDMTBoxcar skewed path: per-call masks on short blocks use the "
          "catch-all",
          "[fdmt_cpu][cpu][skew][boxcar][mask]") {
    // 128-sample blocks evict ring entries from the second call on; longer
    // blocks add no path and their reference is costly (DM 600 is what
    // makes this geometry take the skewed path).
    const std::vector<std::pair<SizeType, SizeType>> cases{{1, 128}, {3, 128}};
    for (const auto& [depth, ns] : cases) {
        DYNAMIC_SECTION("depth " << depth << " block " << ns) {
            const auto plan   = make_plan(kCryopafLband, ns, 600.0F, depth);
            const SizeType nb = 2048 / ns;
            const SizeType nc = plan.get_nchans();
            std::vector<std::vector<uint8_t>> masks;
            for (SizeType b = 0; b < nb; ++b) {
                std::vector<uint8_t> m(nc, 1);
                const auto kill = [&](double lo, double hi) {
                    for (auto c = static_cast<SizeType>(lo * nc);
                         c < static_cast<SizeType>(hi * nc); ++c) {
                        m[c] = 0;
                    }
                };
                if (b < nb / 2) {
                    kill(0.0, 0.3);
                    if (b % 5 == 0) {
                        kill(0.5, 0.6);
                    }
                } else {
                    kill(0.7, 1.0);
                    if (b % 3 == 0) {
                        kill(0.0, 0.1);
                    }
                }
                masks.push_back(std::move(m));
            }
            auto box          = search_config(false);
            box.detect_thresh = 3.5F;
            box.screen_mode   = BoxcarScreenMode::kAuto;
            std::vector<uint64_t> lags;
            const auto kadane = run_boxcar_stream(
                plan, Exec::cpu(), true, false, nb, 64, true, &masks, 1.5F,
                &box, nullptr, false, SIZE_MAX, false, &lags);
            REQUIRE(kadane.latency > ns);
            REQUIRE(kadane.searched == nb * ns);
            REQUIRE(
                std::ranges::any_of(lags, [](uint64_t l) { return l > 0; }));
            // The engine's ring: entries blocks of the largest reach need,
            // of the 1 + ceil(latency / ns) these need. Blocks this short
            // evict entries, so the catch-all stands for them.
            auto box_masked           = box;
            box_masked.per_call_masks = true;
            const auto planes =
                algorithms::detail::make_boxcar_plans(plan, box_masked, true);
            const algorithms::detail::BoxcarNoiseModel model(plan, box_masked,
                                                             true, 1);
            const uint64_t reach =
                model.max_support() + planes.front().widths.back() - 1;
            const SizeType needed =
                1 + static_cast<SizeType>((kadane.latency + ns - 1) / ns);
            const SizeType ring =
                1 + static_cast<SizeType>((kadane.latency + reach - 1) / reach);
            REQUIRE(needed > ring);
            std::vector<std::vector<float>> input;
            for (SizeType b = 0; b < nb; ++b) {
                input.push_back(
                    search_block(nc * ns, 900 + static_cast<unsigned>(b))
                        .values);
            }
            const auto expected = boxcar_test::masked_reference(
                plan, box_masked, true, input, {}, masks, lags, ring, needed);
            require_same_before(kadane.candidates, expected.candidates,
                                UINT64_MAX);
            // A call failing after its commit (the catch-all replaced the
            // front entry), mid-stream or right before drain(), leaves the
            // stream unchanged.
            for (const SizeType fail_at : {nb / 2 + 1, nb}) {
                const auto failed = run_boxcar_stream(
                    plan, Exec::cpu(), true, false, nb, 64, true, &masks, 1.5F,
                    &box, nullptr, false, fail_at, true);
                require_same_before(failed.candidates, kadane.candidates,
                                    UINT64_MAX, 0.0F);
            }

            auto box_prefix        = box;
            box_prefix.screen_mode = BoxcarScreenMode::kPrefix;
            const auto prefix =
                run_boxcar_stream(plan, Exec::cpu(), true, false, nb, 64, true,
                                  &masks, 1.5F, &box_prefix);
            REQUIRE(prefix.latency == kadane.latency);
            require_same_before(kadane.candidates, prefix.candidates,
                                UINT64_MAX);

            auto box_none        = box;
            box_none.screen_mode = BoxcarScreenMode::kNone;
            const auto none =
                run_boxcar_stream(plan, Exec::cpu(), true, false, nb, 64, true,
                                  &masks, 1.5F, &box_none);
            REQUIRE(none.latency == kadane.latency);
            require_same_before(kadane.candidates, none.candidates, UINT64_MAX);
        }
    }
}

TEST_CASE("BlockNoiseRing drop() restores ring and catch-all after a failed "
          "commit",
          "[fdmt_cpu][cpu][skew][boxcar][mask]") {
    using algorithms::detail::BlockNoise;
    using algorithms::detail::BlockNoiseRing;
    using algorithms::detail::NoiseTables;
    // Small ring (ring_needed=4 > ring_size=2) so eviction engages the
    // catch-all slot; dropping an open commit must restore the evicted entry,
    // the front entry's original tables, and the previous catch-all state.
    BlockNoiseRing ring;
    const std::vector<std::pair<SizeType, SizeType>> empty_runs;
    ring.enable(4, 2, empty_runs);
    REQUIRE(ring.entries().size() == 1);
    REQUIRE(ring.catch_all_begin(200, 100) == 0);
    REQUIRE(ring.catch_all_begin(400, 100) == 100);

    auto make_tab = [](uint64_t id) {
        auto t = std::make_shared<NoiseTables>();
        t->id  = id;
        return t;
    };
    auto t0  = make_tab(10);
    auto t1  = make_tab(11);
    auto t2  = make_tab(12);
    auto tc0 = make_tab(20);
    auto tc1 = make_tab(21);
    auto tc2 = make_tab(22);

    auto mk = [](std::shared_ptr<const NoiseTables> steady,
                 std::shared_ptr<const NoiseTables> catch_all = nullptr) {
        BlockNoise e;
        e.steady = std::move(steady);
        if (catch_all != nullptr) {
            e.has_catch_all = true;
            e.catch_all     = std::move(catch_all);
        }
        return e;
    };

    // Call 0 fills the ring to capacity 2 without eviction.
    ring.push(mk(t0, tc0));
    ring.commit(0, empty_runs);
    ring.finish_commit();
    REQUIRE(ring.entries().size() == 2);
    REQUIRE(ring.entries()[0].steady == nullptr);
    REQUIRE(ring.entries()[1].steady == t0);

    // Call 1 evicts entry 0 and overwrites front (t0) with tc1, then fails and
    // drops: ring must return to [init(null), t0].
    ring.push(mk(t1, tc1));
    ring.commit(100, empty_runs);
    REQUIRE(ring.entries().size() == 2);
    REQUIRE(ring.entries()[0].steady == tc1);
    REQUIRE(ring.entries()[0].transition_tables == tc1);
    REQUIRE(ring.entries()[0].transition);
    REQUIRE(ring.entries()[1].steady == t1);
    REQUIRE(ring.references_table(t0->id));

    REQUIRE(ring.drop());
    REQUIRE(ring.entries().size() == 2);
    REQUIRE(ring.entries()[0].steady == nullptr);
    REQUIRE(ring.entries()[1].first_sample == 0);
    REQUIRE(ring.entries()[1].steady == t0);
    REQUIRE(ring.entries()[1].transition_tables == nullptr);
    REQUIRE_FALSE(ring.entries()[1].transition);

    // Commit call 1 for real, then fail+drop call 2 which evicts tc1 and
    // overwrites t1 with tc2.
    ring.push(mk(t1, tc1));
    ring.commit(100, empty_runs);
    ring.finish_commit();
    REQUIRE(ring.entries()[0].steady == tc1);
    REQUIRE(ring.entries()[1].steady == t1);

    ring.push(mk(t2, tc2));
    ring.commit(200, empty_runs);
    REQUIRE(ring.entries()[0].steady == tc2);
    REQUIRE(ring.entries()[1].steady == t2);
    REQUIRE(ring.references_table(tc1->id));
    REQUIRE(ring.references_table(t1->id));

    REQUIRE(ring.drop());
    REQUIRE(ring.entries().size() == 2);
    REQUIRE(ring.entries()[0].first_sample == 0);
    REQUIRE(ring.entries()[0].steady == tc1);
    REQUIRE(ring.entries()[1].first_sample == 100);
    REQUIRE(ring.entries()[1].steady == t1);
    REQUIRE(ring.entries()[1].transition_tables == nullptr);
    REQUIRE_FALSE(ring.entries()[1].transition);
}

TEST_CASE("FDMTBoxcar skewed path: a rejected or failed masked call leaves the "
          "stream unchanged",
          "[fdmt_cpu][cpu][skew][boxcar][mask]") {
    // The ring keeps two blocks' tables on the skewed path. A call rejected
    // before its commit, or failing after it (the transform throws), must
    // not leave its entry behind (it would displace the previous block's
    // tables for lagged rows).
    constexpr SizeType kBlocks = 4;
    const auto plan            = make_plan(kCryopafLband, 2048, 250.0F, 1);
    const auto masks           = changing_masks(plan.get_nchans(), kBlocks);
    const auto clean = run_boxcar_stream(plan, Exec::cpu(), true, false,
                                         kBlocks, 0, true, &masks);
    REQUIRE(clean.latency > 0);
    for (const bool after_commit : {false, true}) {
        for (const SizeType fail_at : {SizeType{1}, SizeType{3}}) {
            DYNAMIC_SECTION("fail before block " << fail_at << " after commit "
                                                 << after_commit) {
                const auto failed = run_boxcar_stream(
                    plan, Exec::cpu(), true, false, kBlocks, 0, true, &masks,
                    1.5F, nullptr, nullptr, false, fail_at, after_commit);
                require_same_before(failed.candidates, clean.candidates,
                                    UINT64_MAX, 0.0F);
            }
        }
    }
}

TEST_CASE("FDMTBoxcar skewed path: per-call masks with the width screen",
          "[fdmt_cpu][cpu][skew][boxcar][mask]") {
    // Every width up to 24 turns the width screen on, and 4096-sample
    // chunks give each row call several scoring tiles. A lagged row then
    // has consecutive tiles that each mix the tables of several blocks;
    // the screen must take each tile's own minimum thresholds. (At depth 3
    // a 4096-sample chunk takes the tree at any budget, so that depth runs
    // the minimum budget's own chunk.)
    constexpr SizeType kBlocks = 4;
    constexpr float kWtsp      = 1.0F;
    for (const SizeType depth : {SizeType{1}, SizeType{3}}) {
        DYNAMIC_SECTION("depth " << depth) {
            const auto plan = make_plan(kCryopafLband, 8192, 150.0F, depth);
            REQUIRE_FALSE(
                algorithms::detail::boxcar_screen_groups(
                    plans::generate_box_width_trials(24, kWtsp), false)
                    .empty());
            const auto masks     = changing_masks(plan.get_nchans(), kBlocks);
            const SizeType chunk = depth == 1 ? 4096 : 0;
            const auto skew =
                run_boxcar_stream(plan, Exec::cpu(), true, false, kBlocks,
                                  chunk, true, &masks, kWtsp);
            const auto tree =
                run_boxcar_stream(plan, Exec::cpu(), false, false, kBlocks,
                                  4096, true, &masks, kWtsp);
            REQUIRE(skew.path.find("skewed") != std::string::npos);
            REQUIRE(skew.latency > 0);
            REQUIRE(tree.latency == 0);
            require_same_before(skew.candidates, tree.candidates, UINT64_MAX);
        }
    }
}

TEST_CASE("FDMT skewed-window: full presets", "[.skew_preset]") {
    for (const Preset* p : {&kCryopafLband, &kMeerkatLband}) {
        const auto plan = make_plan(*p, 32768, 2000.0F);
        DYNAMIC_SECTION(p->name) {
            require_streams_equal(plan, true, false, 4, 4096, 4096, 2);
            require_streams_equal(plan, true, true, 4, 4096, 4096, 2);
        }
    }
}

} // namespace dmt

#ifdef DMT_ENABLE_GPU
namespace dmt {

// Subband search on the GPU windowed top (fdmt_cuda.cu
// configure_windowed_top) against the CPU tree path, via the public
// FDMTBoxcar API.
TEST_CASE("FDMTBoxcar (gpu) windowed top: subband search matches CPU tree",
          "[fdmt_cuda][cuda][gpu][skew][boxcar]") {
    for (const SizeType depth : {SizeType{1}, SizeType{3}, SizeType{5}}) {
        const auto plan = make_plan(kCryopafLband, 4096, 1000.0F, depth);
        for (const bool packed : {false, true}) {
            DYNAMIC_SECTION("depth " << depth << " packed " << packed) {
                constexpr SizeType kBlocks = 4;
                const auto gpu = run_boxcar_stream(plan, test::gpu_exec(), true,
                                                   packed, kBlocks, 0);
                const auto cpu = run_boxcar_stream(plan, Exec::cpu(), false,
                                                   packed, kBlocks, 1024);
                INFO("gpu path: " << gpu.path);
                REQUIRE(gpu.latency > 0);
                REQUIRE(cpu.latency == 0);
                const uint64_t cutoff =
                    (kBlocks * plan.get_nsamps()) -
                    static_cast<uint64_t>(plan.get_dt_max()) - 64;
                require_same_before(gpu.candidates, cpu.candidates, cutoff,
                                    packed ? 0.0F : 2e-5F);
            }
        }
    }
}

TEST_CASE("FDMTBoxcar (gpu) windowed top: per-call masks match the CPU tree",
          "[fdmt_cuda][cuda][gpu][skew][boxcar][mask]") {
    constexpr SizeType kBlocks = 4;
    for (const SizeType depth : {SizeType{1}, SizeType{3}}) {
        DYNAMIC_SECTION("depth " << depth) {
            const auto plan  = make_plan(kCryopafLband, 8192, 1000.0F, depth);
            const auto masks = changing_masks(plan.get_nchans(), kBlocks);
            const auto gpu = run_boxcar_stream(plan, test::gpu_exec(), true,
                                               false, kBlocks, 0, true, &masks);
            const auto cpu = run_boxcar_stream(plan, Exec::cpu(), false, false,
                                               kBlocks, 1024, true, &masks);
            INFO("gpu path: " << gpu.path);
            REQUIRE(gpu.latency > 0);
            REQUIRE(cpu.latency == 0);
            require_same_before(gpu.candidates, cpu.candidates, UINT64_MAX,
                                2e-5F);
        }
    }
}

TEST_CASE("FDMTBoxcar (gpu) windowed top: a rejected or failed masked call "
          "leaves the stream unchanged",
          "[fdmt_cuda][cuda][gpu][skew][boxcar][mask]") {
    // After the commit, the engine's run_search() restores the previous
    // block tables (undo_commit) before FDMTBoxcar drops the entry.
    constexpr SizeType kBlocks = 5;
    const auto plan            = make_plan(kCryopafLband, 4096, 1000.0F, 1);
    const auto masks           = changing_masks(plan.get_nchans(), kBlocks);
    const auto clean = run_boxcar_stream(plan, test::gpu_exec(), true, false,
                                         kBlocks, 0, true, &masks);
    REQUIRE(clean.latency > 0);
    for (const bool after_commit : {false, true}) {
        for (const SizeType fail_at : {SizeType{1}, SizeType{3}, kBlocks}) {
            DYNAMIC_SECTION("fail before block " << fail_at << " after commit "
                                                 << after_commit) {
                const auto failed =
                    run_boxcar_stream(plan, test::gpu_exec(), true, false,
                                      kBlocks, 0, true, &masks, 1.5F, nullptr,
                                      nullptr, false, fail_at, after_commit);
                require_same_before(failed.candidates, clean.candidates,
                                    UINT64_MAX, 0.0F);
            }
        }
    }
}

TEST_CASE("FDMTBoxcar (gpu) windowed top: kKeepBrightest keeps the "
          "brightest of each call",
          "[fdmt_cuda][cuda][gpu][skew][boxcar][overflow]") {
    constexpr SizeType kBlocks = 4;
    const auto plan            = make_plan(kCryopafLband, 4096, 1000.0F, 1);
    const auto open            = search_config(false);
    std::vector<std::vector<RawCandidate>> all;
    const auto clean =
        run_boxcar_stream(plan, test::gpu_exec(), true, false, kBlocks, 0,
                          false, nullptr, 1.5F, &open, &all);
    REQUIRE(clean.latency > 0);
    for (const auto& [q, k] :
         {std::pair<SizeType, SizeType>{2, 500}, {1, 100}}) {
        auto cfg             = open;
        cfg.overflow_policy  = OverflowPolicy::kKeepBrightest;
        cfg.max_cands_per_dm = q;
        cfg.max_candidates   = k;
        std::vector<std::vector<RawCandidate>> kept;
        (void)run_boxcar_stream(plan, test::gpu_exec(), true, false, kBlocks, 0,
                                false, nullptr, 1.5F, &cfg, &kept);
        REQUIRE(kept.size() == all.size());
        SizeType dropped = 0;
        for (SizeType i = 0; i < all.size(); ++i) {
            CandidateCounts want;
            boxcar_test::require_same(
                kept[i], boxcar_test::keep_brightest(all[i], q, k, want));
            dropped += want.dropped_per_dm + want.dropped_global;
        }
        CHECK(dropped > 0);
    }
}

TEST_CASE("FDMTBoxcar (gpu) windowed top: per-call masks with the width "
          "screen",
          "[fdmt_cuda][cuda][gpu][skew][boxcar][mask]") {
    constexpr SizeType kBlocks = 4;
    constexpr float kWtsp      = 1.0F;
    for (const SizeType depth : {SizeType{1}, SizeType{3}}) {
        DYNAMIC_SECTION("depth " << depth) {
            const auto plan  = make_plan(kCryopafLband, 8192, 1500.0F, depth);
            const auto masks = changing_masks(plan.get_nchans(), kBlocks);
            const auto gpu =
                run_boxcar_stream(plan, test::gpu_exec(), true, false, kBlocks,
                                  0, true, &masks, kWtsp);
            const auto cpu =
                run_boxcar_stream(plan, Exec::cpu(), false, false, kBlocks,
                                  4096, true, &masks, kWtsp);
            INFO("gpu path: " << gpu.path);
            REQUIRE(gpu.latency > 0);
            REQUIRE(cpu.latency == 0);
            require_same_before(gpu.candidates, cpu.candidates, UINT64_MAX,
                                2e-5F);
        }
    }
}

TEST_CASE("FDMTBoxcar (gpu) windowed top: drain() searches the lagged tail",
          "[fdmt_cuda][cuda][gpu][skew][boxcar]") {
    constexpr SizeType kBlocks = 3;
    const auto plan            = make_plan(kCryopafLband, 4096, 1000.0F, 3);
    const uint64_t n           = kBlocks * plan.get_nsamps();
    for (const bool packed : {false, true}) {
        DYNAMIC_SECTION("packed " << packed) {
            const auto gpu = run_boxcar_stream(plan, test::gpu_exec(), true,
                                               packed, kBlocks, 0, true);
            const auto cpu = run_boxcar_stream(plan, Exec::cpu(), false, packed,
                                               kBlocks, 1024, true);
            INFO("gpu path: " << gpu.path);
            REQUIRE(gpu.latency > 0);
            REQUIRE(cpu.latency == 0);
            REQUIRE(gpu.searched == n);
            for (const auto& c : gpu.candidates) {
                REQUIRE(c.end_sample < n);
            }
            require_same_before(gpu.candidates, cpu.candidates, UINT64_MAX,
                                packed ? 0.0F : 2e-5F);
        }
    }
}

TEST_CASE("FDMTBoxcar (gpu) windowed top: drain() pads without an input "
          "block",
          "[fdmt_cuda][cuda][gpu][skew][boxcar][drain]") {
    for (const SizeType depth : {SizeType{1}, SizeType{3}}) {
        const auto plan  = make_plan(kCryopafLband, 4096, 1000.0F, depth);
        const auto masks = changing_masks(plan.get_nchans(), 4);
        for (const bool packed : {false, true}) {
            for (const bool masked : {false, true}) {
                if (packed && masked) {
                    continue; // per-call masks need float input
                }
                DYNAMIC_SECTION("depth " << depth << " packed " << packed
                                         << " masked " << masked) {
                    check_zero_drain(plan, test::gpu_exec(), packed,
                                     masked ? &masks : nullptr);
                }
            }
        }
    }
}

} // namespace dmt
#endif

namespace dmt {

TEST_CASE("FDMT memory budget picks the path and rejects what cannot fit",
          "[fdmt_cpu][cpu][skew][budget]") {
    // A large DM range on a long block: the tree history is large next to
    // the skewed engine's ring and windows.
    const auto plan = make_plan(kCryopafLband, 4096, 1000.0F);
    FDMT tree(plan, true, Exec::cpu());
    REQUIRE(tree.get_memory_usage().total() > 0);
    const SizeType tree_bytes = tree.get_memory_usage().total();
    auto forced               = make_cpu_engine(plan, true, 1024);
    const SizeType skew_bytes = forced->get_memory_usage().total();
    INFO("tree " << tree_bytes << " B, skew (chunk 1024) " << skew_bytes
                 << " B");
    REQUIRE(skew_bytes < tree_bytes);

    SECTION("a budget below the tree path takes the skewed path") {
        const SizeType budget = (tree_bytes + skew_bytes) / 2;
        FDMT fdmt(plan, true, Exec::cpu(), 1, kFDMTAutoFuse, true, 0, budget);
        CHECK(fdmt.get_memory_usage().total() <= budget);
        CHECK(fdmt.get_chunk_nsamps() < plan.get_nsamps());
        // Same output as the tree, bit for bit (integer-valued input).
        const auto b = random_block(plan.get_nchans(), plan.get_nsamps(), 3);
        REQUIRE_THAT(run_tree(fdmt, b, false),
                     Catch::Matchers::Equals(run_tree(tree, b, false)));
    }
    SECTION("nothing fits: FDMT and FDMTBoxcar throw") {
        REQUIRE_THROWS_AS(FDMT(plan, true, Exec::cpu(), 1, kFDMTAutoFuse, true,
                               0, SizeType{1} << 20),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(
            algorithms::FDMTBoxcar(plan, BoxcarConfig{.max_boxcar = 64}, true,
                                   Exec::cpu(), 1, kFDMTAutoFuse, 0,
                                   SizeType{1} << 20),
            std::invalid_argument);
    }
}

#ifdef DMT_ENABLE_GPU
TEST_CASE("FDMT GPU memory budget rejects what cannot fit",
          "[fdmt_cuda][cuda][gpu][skew][budget]") {
    const auto plan = make_plan(kCryopafLband, 4096, 1000.0F);
    REQUIRE_THROWS_AS(FDMT(plan, true, test::gpu_exec(), 1, kFDMTAutoFuse, true,
                           0, SizeType{1} << 20),
                      std::invalid_argument);
}
#endif

TEST_CASE("Packed FDMTBoxcar takes the skewed path first only from the "
          "4-byte tree chunk",
          "[fdmt_cpu][cpu][skew][boxcar]") {
    // A skewed chunk (at most 4096) goes before the tree only when it is no
    // shorter than the automatic chunk of a tree with 4-byte state; the
    // uint64_t search state of 16-bit input halves its own tree chunk but
    // takes the tree there too. An over-budget tree falls back to skewed.
    const auto estimate = [](const plans::FDMTPlan& plan, SizeType bits,
                             SizeType budget =
                                 algorithms::kFDMTDefaultMaxMemory) {
        BoxcarConfig cfg;
        cfg.max_boxcar  = 64;
        cfg.input_nbits = bits;
        cfg.input_mean =
            bits == 32 ? 0.0F : static_cast<float>((1U << bits) - 1) * 0.5F;
        return algorithms::FDMTBoxcar::estimate_memory(
            plan, cfg, true, Exec::cpu(8), 1, algorithms::kFDMTAutoFuse, 0,
            budget);
    };
    SECTION("tree chunk 8192: every width takes the tree") {
        const auto plan = make_plan(kMeerkatLband, 16384, 2000.0F);
        const auto flt  = estimate(plan, 32);
        REQUIRE(flt.selected_path.find("skewed") == std::string::npos);
        REQUIRE(flt.chunk_nsamps == 8192);
        for (const SizeType bits : {1, 8, 16}) {
            INFO(bits << "-bit");
            const auto est = estimate(plan, bits);
            CHECK(est.selected_path.find("skewed") == std::string::npos);
            CHECK(est.chunk_nsamps == (bits == 16 ? 4096 : 8192));
        }
        // A budget below the tree keeps the skewed path as the fallback.
        const auto tree = estimate(plan, 8);
        const auto skew = estimate(plan, 8, tree.usage.budgeted() - 1);
        CHECK(skew.selected_path.find("skewed") != std::string::npos);
    }
    SECTION("tree chunk 4096: packed input takes skewed 4096 first") {
        const auto plan = make_plan(kMeerkatLband, 16384, 8000.0F);
        const auto flt  = estimate(plan, 32);
        REQUIRE(flt.selected_path.find("skewed") == std::string::npos);
        REQUIRE(flt.chunk_nsamps == 4096);
        for (const SizeType bits : {1, 8, 16}) {
            INFO(bits << "-bit");
            const auto est = estimate(plan, bits);
            CHECK(est.selected_path.find("skewed") != std::string::npos);
            CHECK(est.chunk_nsamps == 4096);
        }
    }
}

TEST_CASE("fdmt_coarse_beams selects the coarse beam split",
          "[fdmt_cpu][cpu][skew]") {
    using algorithms::detail::fdmt_coarse_beams;
    REQUIRE(fdmt_coarse_beams(9, 8) == 8);
    REQUIRE(fdmt_coarse_beams(12, 8) == 12);
    REQUIRE(fdmt_coarse_beams(16, 8) == 16);
    REQUIRE(fdmt_coarse_beams(8, 1) == 0);
}

} // namespace dmt
