#include "lib/internal/kadane_monoid.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/common/boxcar_plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/kadane_plan.hpp"
#include "lib/internal/kadane_simd.hpp"

#include "kadane_test_tables.hpp"

namespace dmt {
namespace {

using kadane::clamp_kadane_i32;
using kadane::compute_bucket_cut_hd_f32;
using kadane::kadane_apply;
using kadane::kadane_combine;
using kadane::KadaneGatePlan;
using kadane::KadaneSegF32;
using kadane::KadaneSegI64;
using kadane::kKadaneInt32Cap;
using kadane::LagWindow;
using kadane::make_kadane_seg_f32;
using kadane::make_kadane_seg_i64;
using kadane::ScalarBackend;
using kadane::trapezoid_edge_width;
using kadane_test::make_synthetic_tables;

constexpr SizeType kItems = 4;
constexpr SizeType kWarp  = 32;

/// Last element of the power-of-2 inclusive scan of N ordered segments.
template <class Seg, SizeType N> Seg tree_scan(std::array<Seg, N> acc) {
    for (SizeType offset = 1; offset < N; offset *= 2) {
        std::array<Seg, N> next = acc;
        for (SizeType lane = offset; lane < N; ++lane) {
            next[lane] = kadane_combine(acc[lane - offset], acc[lane]);
        }
        acc = next;
    }
    return acc[N - 1];
}

/// Exact host emulation of the GPU block/warp two-level tropical reduction used
/// in `kernel_fdmt_boxcar_kadane` (`BlockThreads in {64, 128, 256}`, `kItems =
/// 4`, intra-warp `shfl_up` power-of-2 tree + warp-0 `warp_totals` reduction)
/// over a tile of `n` samples, where `make_seg(i, valid)` is the segment of
/// sample i.
template <SizeType BlockThreads, class MakeSeg>
auto emulate_gpu_block_scan(SizeType n,
                            uint64_t start,
                            uint64_t warmup,
                            bool skip_cold,
                            const MakeSeg& make_seg) {
    using Seg = decltype(make_seg(SizeType{0}, false));
    std::array<Seg, BlockThreads / kWarp> warp_totals{};
    for (SizeType w = 0; w < warp_totals.size(); ++w) {
        std::array<Seg, kWarp> lanes{};
        for (SizeType lane = 0; lane < kWarp; ++lane) {
            for (SizeType j = 0; j < kItems; ++j) {
                const SizeType local = (((w * kWarp) + lane) * kItems) + j;
                const bool valid =
                    local < n && (!skip_cold || (start + local) >= warmup);
                lanes[lane] =
                    kadane_combine(lanes[lane], make_seg(local, valid));
            }
        }
        warp_totals[w] = tree_scan(lanes);
    }
    return tree_scan(warp_totals);
}

template <class Seg> void check_seg_equal(const Seg& a, const Seg& b) {
    CHECK(a.sum == b.sum);
    CHECK(a.pfx == b.pfx);
    CHECK(a.sfx == b.sfx);
    CHECK(a.best == b.best);
}

/// Checks that `cuts` are bit for bit those of compute_bucket_cut_hd_f32(), the
/// formula the GPU kernel uses, for `thr` and the bias of `row`: a cut that is
/// too low is lossless but triggers too often.
void check_cut_parity(const KadaneGatePlan& plan,
                      SizeType row,
                      const std::vector<uint32_t>& widths,
                      bool use_trap,
                      const std::vector<float>& thr,
                      const std::vector<float>& cuts) {
    for (SizeType k = 0; k < plan.num_buckets; ++k) {
        const float cut = compute_bucket_cut_hd_f32(
            plan.buckets[k], widths.data(), widths.size(), use_trap,
            plan.row_bias(k, row), [&](SizeType f) { return thr[f]; });
        CHECK(std::bit_cast<uint32_t>(cuts[k]) == std::bit_cast<uint32_t>(cut));
    }
}

/// Checks KadaneGatePlan::recompute_row_cuts() on every row of `tbl`: the
/// plan's own thresholds give the plan's cuts, thresholds scaled by random
/// factors in [scale_lo, scale_hi) give lossless cuts, a severe drop clamps
/// every cut to +0, and a dead row never triggers.
void check_recomputed_cuts(const std::vector<uint32_t>& widths,
                           bool use_trap,
                           const kadane_test::SyntheticPlaneTables& tbl,
                           const KadaneGatePlan& plan,
                           std::mt19937& rng,
                           float scale_lo,
                           float scale_hi) {
    const SizeType nf = widths.size();
    std::uniform_real_distribution<float> scale_dist(scale_lo, scale_hi);
    std::vector<float> cuts(plan.num_buckets);
    const auto recompute = [&](SizeType r, std::span<const float> thr) {
        std::ranges::fill(cuts, -1.0F);
        plan.recompute_row_cuts(r, thr, cuts);
    };
    for (SizeType r = 0; r < tbl.n_rows; ++r) {
        INFO("w_max " << widths.back() << " trapezoid " << use_trap << " row "
                      << r);
        const auto row_thr =
            std::span<const float>(tbl.raw_thresh).subspan(r * nf, nf);
        recompute(r, row_thr);
        for (SizeType k = 0; k < plan.num_buckets; ++k) {
            CHECK(std::bit_cast<uint32_t>(cuts[k]) ==
                  std::bit_cast<uint32_t>(plan.row_cut(k, r)));
        }
        if (plan.disabled_row[r] != 0U) {
            for (const float cut : cuts) {
                CHECK(cut == std::numeric_limits<float>::max());
            }
            continue;
        }

        std::vector<float> thr(row_thr.begin(), row_thr.end());
        for (float& v : thr) {
            v *= scale_dist(rng);
        }
        recompute(r, thr);
        kadane_test::check_cut_bounds(plan, r, widths, use_trap, thr, cuts,
                                      true);
        check_cut_parity(plan, r, widths, use_trap, thr, cuts);

        for (SizeType f = 0; f < nf; ++f) {
            thr[f] = row_thr[f] * 0.15F;
        }
        recompute(r, thr);
        for (const float cut : cuts) {
            CHECK(std::bit_cast<uint32_t>(cut) == 0U);
        }
    }
}

} // namespace

TEST_CASE("KadaneSegF32 and KadaneSegI64 satisfy tropical monoid laws",
          "[kadane_monoid][kadane][monoid][boxcar][cpu]") {
    std::mt19937 rng(42U);
    std::normal_distribution<float> dist_f(0.0F, 4.0F);
    std::uniform_int_distribution<uint32_t> dist_u(0U, 4095U);

    const KadaneSegF32 id_f{};
    const KadaneSegI64 id_i{};

    for (int trial = 0; trial < 200; ++trial) {
        const float bias   = 1.25F;
        const int32_t ib   = 2100;
        const uint8_t shft = 1U;

        auto rand_seg_f = [&] {
            KadaneSegF32 s = id_f;
            for (int i = 0; i < 7; ++i) {
                s = kadane_combine(
                    s, make_kadane_seg_f32(dist_f(rng), bias, (i != 3)));
            }
            return s;
        };
        auto rand_seg_i = [&] {
            KadaneSegI64 s = id_i;
            for (int i = 0; i < 7; ++i) {
                s = kadane_combine(
                    s, make_kadane_seg_i64(dist_u(rng), shft, ib, (i != 2)));
            }
            return s;
        };

        const auto a_f = rand_seg_f();
        const auto b_f = rand_seg_f();
        const auto c_f = rand_seg_f();

        // Exact identity laws
        const auto lid_f = kadane_combine(id_f, a_f);
        const auto rid_f = kadane_combine(a_f, id_f);
        check_seg_equal(lid_f, a_f);
        check_seg_equal(rid_f, a_f);

        // Floating-point associativity within IEEE-754 rounding tolerance
        const auto lhs_f = kadane_combine(kadane_combine(a_f, b_f), c_f);
        const auto rhs_f = kadane_combine(a_f, kadane_combine(b_f, c_f));
        CHECK(std::abs(lhs_f.sum - rhs_f.sum) <= 1.0e-5F);
        CHECK(std::abs(lhs_f.pfx - rhs_f.pfx) <= 1.0e-5F);
        CHECK(std::abs(lhs_f.sfx - rhs_f.sfx) <= 1.0e-5F);
        CHECK(std::abs(lhs_f.best - rhs_f.best) <= 1.0e-5F);

        // Action homomorphic law: apply(apply(c0, A).c_out, B) == apply(c0, AB)
        const float c0_f  = std::max(0.0F, dist_f(rng));
        const auto ab_f   = kadane_combine(a_f, b_f);
        const auto step_a = kadane_apply(c0_f, a_f);
        const auto step_b = kadane_apply(step_a.c_out, b_f);
        const auto direct = kadane_apply(c0_f, ab_f);
        CHECK(std::abs(step_b.c_out - direct.c_out) <= 1.0e-5F);
        CHECK(std::abs(std::max(step_a.tile_max, step_b.tile_max) -
                       direct.tile_max) <= 1.0e-5F);

        // Exact bit-for-bit integer monoid laws
        const auto a_i   = rand_seg_i();
        const auto b_i   = rand_seg_i();
        const auto c_i   = rand_seg_i();
        const auto lid_i = kadane_combine(id_i, a_i);
        const auto rid_i = kadane_combine(a_i, id_i);
        check_seg_equal(lid_i, a_i);
        check_seg_equal(rid_i, a_i);

        const auto lhs_i = kadane_combine(kadane_combine(a_i, b_i), c_i);
        const auto rhs_i = kadane_combine(a_i, kadane_combine(b_i, c_i));
        check_seg_equal(lhs_i, rhs_i);

        const auto c0_i     = static_cast<int32_t>(dist_u(rng));
        const auto ab_i     = kadane_combine(a_i, b_i);
        const auto step_a_i = kadane_apply(c0_i, a_i);
        const auto step_b_i = kadane_apply(step_a_i.c_out, b_i);
        const auto direct_i = kadane_apply(c0_i, ab_i);
        CHECK(step_b_i.c_out == direct_i.c_out);
        CHECK(std::max(step_a_i.tile_max, step_b_i.tile_max) ==
              direct_i.tile_max);
    }
}

TEST_CASE("GPU block/warp KadaneSegF32 tree scan matches the sequential "
          "gate across 64/128/256 threads, cold-prefix, pulses, and LagWindow",
          "[kadane_monoid][kadane][monoid][boxcar][cpu]") {
    const std::vector<uint32_t> widths = {1,   2,   4,   8,    16,   32,  64,
                                          128, 256, 512, 1024, 2048, 4096};
    const std::vector<std::pair<SizeType, SizeType>> specs = {{1, 16}, {3, 32}};

    for (const bool use_trap : {false, true}) {
        const auto tbl =
            make_synthetic_tables(widths, use_trap, 5.5F, 1.0F, specs);
        const auto plan = kadane::KadaneGatePlan(widths, use_trap, specs.size(),
                                                 tbl.raw_thresh);
        REQUIRE(plan.num_buckets >= 1);

        std::mt19937 rng(use_trap ? 1337U : 2026U);
        std::normal_distribution<float> gauss(0.0F, 4.0F);
        constexpr SizeType kStreamLen = 4300;
        std::vector<float> stream(kStreamLen);
        for (float& v : stream) {
            v = gauss(rng);
        }
        // Inject a narrow bright pulse and a wide pulse spanning tiles.
        stream[610] = 65.0F;
        for (SizeType i = 2100; i < 2420; ++i) {
            stream[i] += 6.0F;
        }

        auto run_emulated_stream = [&]<SizeType BlockThreads>(uint64_t warmup) {
            constexpr SizeType kBlockTile = BlockThreads * kItems;
            for (SizeType r = 0; r < specs.size(); ++r) {
                std::array<float, kadane::kMaxGateBuckets> gpu_c{};
                std::array<float, kadane::kMaxGateBuckets> seq_c{};
                std::array<LagWindow<float>, kadane::kMaxGateBuckets> gpu_lag{};
                std::array<LagWindow<float>, kadane::kMaxGateBuckets> seq_lag{};

                // Seed non-zero initial carry before warmup to verify cold
                // tile-start carry reset parity.
                if (warmup > 0) {
                    gpu_c.fill(25.0F);
                    seq_c.fill(25.0F);
                }

                for (SizeType t0 = 0; t0 < kStreamLen; t0 += kBlockTile) {
                    const SizeType n = std::min(kBlockTile, kStreamLen - t0);
                    const uint64_t start = t0;
                    const std::span<const float> tile(stream.data() + t0, n);

                    // Sequential reference
                    // (`ScalarBackend::scan_gate_tile_f32`)
                    const float* row_ptr = tile.data();
                    const SizeType fv =
                        warmup > start
                            ? std::min<SizeType>(
                                  n, static_cast<SizeType>(warmup - start))
                            : SizeType{0};
                    std::array<float, kadane::kMaxGateBuckets> lag_in{};
                    std::array<float, kadane::kMaxGateBuckets> seq_m{};
                    bool any_lag = false;
                    for (SizeType k = 0; k < plan.num_buckets; ++k) {
                        const uint32_t mlag = plan.buckets[k].max_edge_lag;
                        if (mlag > 0U) {
                            any_lag = true;
                            const uint64_t w_beg =
                                start > mlag ? start - mlag : 0ULL;
                            lag_in[k] = seq_lag[k].query_and_prune(w_beg);
                        }
                    }
                    const uint32_t seq_hit_mask =
                        kadane_test::scan_plan_f32<ScalarBackend>(
                            plan, r, 1, n, &row_ptr, seq_c.data(), 1,
                            fv > 0 ? &fv : nullptr,
                            any_lag ? lag_in.data() : nullptr, 1, seq_m.data(),
                            1);
                    const bool seq_hit = (seq_hit_mask & 1U) != 0U;
                    for (SizeType k = 0; k < plan.num_buckets; ++k) {
                        if (plan.buckets[k].max_edge_lag > 0U) {
                            seq_lag[k].push(start + n, seq_m[k]);
                        }
                    }

                    // Emulated GPU block/warp tropical scan
                    bool gpu_hit = false;
                    for (SizeType k = 0; k < plan.num_buckets; ++k) {
                        const float b   = plan.row_bias(k, r);
                        const float cut = plan.row_cut(k, r);
                        const auto seg  = emulate_gpu_block_scan<BlockThreads>(
                            n, start, warmup, warmup > 0,
                            [&](SizeType i, bool valid) {
                                return make_kadane_seg_f32(
                                    valid ? tile[i] : 0.0F, b, valid);
                            });
                        const float c_in =
                            (warmup > 0 && start < warmup) ? 0.0F : gpu_c[k];
                        const auto res      = kadane_apply(c_in, seg);
                        gpu_c[k]            = res.c_out;
                        float eff_m         = res.tile_max;
                        const uint32_t mlag = plan.buckets[k].max_edge_lag;
                        if (mlag > 0U) {
                            const uint64_t w_beg =
                                start > mlag ? start - mlag : 0ULL;
                            const float lmax =
                                gpu_lag[k].query_and_prune(w_beg);
                            eff_m = std::max(eff_m, lmax);
                            gpu_lag[k].push(start + n, res.tile_max);
                        }
                        if (eff_m >= cut) {
                            gpu_hit = true;
                        }
                        // Outgoing carry matches sequential reference within
                        // tight N-sample rounding bound; never under-reports
                        // hits.
                        const float tol =
                            static_cast<float>(n) * 4.0e-5F + 1.0e-5F;
                        CHECK(std::abs(gpu_c[k] - seq_c[k]) <= tol);
                        CHECK(res.tile_max + tol >= seq_m[k]);
                    }
                    if (seq_hit) {
                        CHECK(gpu_hit);
                    }
                }
            }
        };

        for (const uint64_t wu :
             {uint64_t{0}, uint64_t{256}, uint64_t{605}, uint64_t{5000}}) {
            run_emulated_stream.template operator()<64>(wu);
            run_emulated_stream.template operator()<128>(wu);
            run_emulated_stream.template operator()<256>(wu);
        }
    }
}

TEST_CASE("GPU block/warp KadaneSegI64 tree scan is bit-exact and "
          "saturation-safe vs the int32 gate",
          "[kadane_monoid][kadane][monoid][boxcar][cpu]") {
    const std::vector<uint32_t> widths = {1,  2,   4,   8,   16,  32,
                                          64, 128, 256, 512, 1024};
    const std::vector<std::pair<SizeType, SizeType>> specs = {{1, 8}, {2, 16}};

    for (const bool use_trap : {false, true}) {
        const auto tbl = make_synthetic_tables(widths, use_trap, 5.0F, 15.0F,
                                               specs, true, 128.0, 0);
        const uint64_t max_samp = 255ULL * 32ULL;
        const auto plan         = kadane::KadaneGatePlan(
            widths, use_trap, specs.size(), tbl.raw_thresh, tbl.int_mean,
            tbl.int_thresh, true, max_samp);
        REQUIRE(plan.has_int32);

        std::mt19937 rng(use_trap ? 9001U : 7777U);
        constexpr SizeType kStreamLen = 3333;
        std::vector<uint32_t> stream(kStreamLen);
        for (SizeType r = 0; r < specs.size(); ++r) {
            const auto [leaf_len, n_chans] = specs[r];
            const double mean_u =
                128.0 * static_cast<double>(leaf_len * n_chans);
            std::normal_distribution<double> ndist(mean_u, 45.0);
            for (uint32_t& u : stream) {
                const double v = std::clamp(std::round(ndist(rng)), 0.0,
                                            static_cast<double>(max_samp));
                u              = static_cast<uint32_t>(v);
            }
            for (SizeType i = 1100; i < 1180; ++i) {
                stream[i] = static_cast<uint32_t>(max_samp);
            }

            auto check_threads = [&]<SizeType BlockThreads>(uint64_t warmup) {
                constexpr SizeType kBlockTile = BlockThreads * kItems;
                std::array<int32_t, kadane::kMaxGateBuckets> gpu_c{};
                std::array<int32_t, kadane::kMaxGateBuckets> seq_c{};
                std::array<LagWindow<int32_t>, kadane::kMaxGateBuckets>
                    gpu_lag{};
                std::array<LagWindow<int32_t>, kadane::kMaxGateBuckets>
                    seq_lag{};

                for (SizeType t0 = 0; t0 < kStreamLen; t0 += kBlockTile) {
                    const SizeType n = std::min(kBlockTile, kStreamLen - t0);
                    const uint64_t start = t0;
                    const std::span<const uint32_t> tile(stream.data() + t0, n);
                    const uint32_t* row_ptr = tile.data();
                    const SizeType fv =
                        warmup > start
                            ? std::min<SizeType>(
                                  n, static_cast<SizeType>(warmup - start))
                            : SizeType{0};

                    std::array<int32_t, kadane::kMaxGateBuckets> lag_in{};
                    std::array<int32_t, kadane::kMaxGateBuckets> seq_m{};
                    bool any_lag = false;
                    for (SizeType k = 0; k < plan.num_buckets; ++k) {
                        const uint32_t mlag = plan.buckets[k].max_edge_lag;
                        if (mlag > 0U) {
                            any_lag = true;
                            const uint64_t w_beg =
                                start > mlag ? start - mlag : 0ULL;
                            lag_in[k] = seq_lag[k].query_and_prune(w_beg);
                        }
                    }

                    const uint32_t seq_mask =
                        kadane_test::scan_plan_i32<ScalarBackend>(
                            plan, r, 1, n, &row_ptr, seq_c.data(), 1,
                            fv > 0 ? &fv : nullptr,
                            any_lag ? lag_in.data() : nullptr, 1, seq_m.data(),
                            1);
                    const bool seq_hit = (seq_mask & 1U) != 0U;
                    for (SizeType k = 0; k < plan.num_buckets; ++k) {
                        if (plan.buckets[k].max_edge_lag > 0U) {
                            seq_lag[k].push(start + n, seq_m[k]);
                        }
                    }

                    bool gpu_hit = false;
                    for (SizeType k = 0; k < plan.num_buckets; ++k) {
                        const int32_t ib = plan.row_ibias(k, r);
                        const int32_t ic = plan.row_icut(k, r);
                        const auto seg   = emulate_gpu_block_scan<BlockThreads>(
                            n, start, warmup, warmup > 0,
                            [&](SizeType i, bool valid) {
                                return make_kadane_seg_i64(valid ? tile[i] : 0U,
                                                           plan.int_shift, ib,
                                                           valid);
                            });
                        const int32_t c_in   = (warmup > 0 && start < warmup)
                                                   ? int32_t{0}
                                                   : gpu_c[k];
                        const auto res       = kadane_apply(c_in, seg);
                        gpu_c[k]             = clamp_kadane_i32(res.c_out);
                        const int32_t tile_m = clamp_kadane_i32(res.tile_max);
                        int32_t eff_m        = tile_m;
                        const uint32_t mlag  = plan.buckets[k].max_edge_lag;
                        if (mlag > 0U) {
                            const uint64_t w_beg =
                                start > mlag ? start - mlag : 0ULL;
                            const int32_t lmax =
                                gpu_lag[k].query_and_prune(w_beg);
                            eff_m = std::max(eff_m, lmax);
                            gpu_lag[k].push(start + n, tile_m);
                        }
                        if (eff_m >= ic) {
                            gpu_hit = true;
                        }
                        // Whenever no intra-tile kKadaneInt32Cap clamping
                        // occurred, int64_t monoid is bit-exact with seq.
                        if (res.tile_max < kKadaneInt32Cap) {
                            CHECK(gpu_c[k] == seq_c[k]);
                            CHECK(tile_m >= seq_m[k]);
                        }
                    }
                    CHECK(gpu_hit == seq_hit);
                }
            };

            for (const uint64_t wu :
                 {uint64_t{0}, uint64_t{199}, uint64_t{1120}}) {
                check_threads.template operator()<64>(wu);
                check_threads.template operator()<128>(wu);
                check_threads.template operator()<256>(wu);
            }
        }
    }
}

TEST_CASE("KadaneSegI64 handles extreme kKadaneInt32Cap saturation without "
          "overflow across 1024 samples",
          "[kadane_monoid][kadane][monoid][boxcar][cpu]") {
    constexpr SizeType kBlockThreads = 256;
    constexpr SizeType kTileLen      = 1024;
    // Construct extreme valid shifted samples near INT32_MAX / 2 that would
    // overflow signed 32-bit addition ~500x over a 1024-sample tile without
    // int64_t intra-tile segments.
    std::vector<uint32_t> extreme(kTileLen, uint32_t{1U << 29});
    const uint8_t int_shift = 1U;
    const int32_t ibias     = 1000;
    const int32_t icut      = kKadaneInt32Cap / 2;

    const auto seg = emulate_gpu_block_scan<kBlockThreads>(
        kTileLen, 0, 0, false, [&](SizeType i, bool valid) {
            return make_kadane_seg_i64(valid ? extreme[i] : 0U, int_shift,
                                       ibias, valid);
        });
    const auto applied  = kadane_apply(kKadaneInt32Cap, seg);
    const int32_t c_out = clamp_kadane_i32(applied.c_out);
    const int32_t m_out = clamp_kadane_i32(applied.tile_max);

    CHECK(applied.tile_max > static_cast<int64_t>(kKadaneInt32Cap) * 500LL);
    CHECK(c_out == kKadaneInt32Cap);
    CHECK(m_out == kKadaneInt32Cap);
    CHECK(m_out >= icut);
}

TEST_CASE("Shared DMT_HD LagWindow is chunk-size-invariant across small and "
          "large tiles",
          "[kadane_monoid][kadane][monoid][boxcar][cpu]") {
    constexpr SizeType kTotal  = 2048;
    constexpr uint32_t kMaxLag = 512;
    std::mt19937 rng(5150U);
    std::uniform_real_distribution<float> dist(0.0F, 100.0F);
    std::vector<float> sample_peaks(kTotal);
    for (float& v : sample_peaks) {
        v = dist(rng);
    }

    for (const SizeType chunk : {SizeType{17}, SizeType{64}, SizeType{256},
                                 SizeType{512}, SizeType{1024}}) {
        LagWindow<float> win{};
        for (SizeType t0 = 0; t0 < kTotal; t0 += chunk) {
            const SizeType n = std::min(chunk, kTotal - t0);
            // Reference upper envelope of prior tile maxima whose tile_start >=
            // t0 - kMaxLag: LagWindow conservatively bounds any sample peak in
            // [t0 - kMaxLag, t0).
            float exact_needed = 0.0F;
            const SizeType lo =
                t0 > kMaxLag ? (t0 - static_cast<SizeType>(kMaxLag)) : 0;
            for (SizeType s = lo; s < t0; ++s) {
                exact_needed = std::max(exact_needed, sample_peaks[s]);
            }
            const float got = win.query_and_prune(lo);
            CHECK(got >= exact_needed);

            float tile_max = 0.0F;
            for (SizeType s = t0; s < t0 + n; ++s) {
                tile_max = std::max(tile_max, sample_peaks[s]);
            }
            win.push(t0 + n, tile_max);
        }
    }
}

TEST_CASE("KadaneGatePlan::recompute_row_cuts is lossless for changed "
          "thresholds, dead rows and banks up to 2^20",
          "[kadane_monoid][kadane][monoid][boxcar][cpu]") {
    for (const bool use_trap : {false, true}) {
        const std::vector<uint32_t> widths = {1,  2,  3,  5,   8,   13,  21,
                                              34, 55, 89, 144, 233, 377, 610};
        const std::vector<std::pair<SizeType, SizeType>> specs = {
            {1, 32}, {4, 64}, {2, 0}};
        const auto tbl =
            make_synthetic_tables(widths, use_trap, 6.0F, 1.25F, specs);
        const KadaneGatePlan plan(widths, use_trap, specs.size(),
                                  tbl.raw_thresh);
        std::mt19937 rng(use_trap ? 314U : 271U);
        check_recomputed_cuts(widths, use_trap, tbl, plan, rng, 0.65F, 1.35F);
    }

    for (const SizeType max_boxcar : {SizeType{16384}, SizeType{1048576}}) {
        for (const float wtsp : {2.0F, 1.5F}) {
            const auto widths =
                plans::generate_box_width_trials(max_boxcar, wtsp);
            REQUIRE(widths.back() == max_boxcar);
            const std::vector<std::pair<SizeType, SizeType>> specs = {
                {1, 1}, {8, 64}, {64, 256}, {4, 0}};
            for (const bool use_trap : {false, true}) {
                const auto tbl =
                    make_synthetic_tables(widths, use_trap, 6.0F, 1.0F, specs);
                const KadaneGatePlan plan(widths, use_trap, specs.size(),
                                          tbl.raw_thresh);
                REQUIRE(plan.num_buckets == 3);
                CHECK(plan.buckets[2].w_hi == max_boxcar);
                std::mt19937 rng(static_cast<uint32_t>(max_boxcar) ^
                                 (use_trap ? 0xA5A5U : 0x5A5AU));
                check_recomputed_cuts(widths, use_trap, tbl, plan, rng, 0.55F,
                                      1.45F);
            }
        }
    }

    // The largest bank: 4096 widths ending at 2^20, thresholds down by 9%.
    std::vector<uint32_t> widths(4096);
    std::vector<float> thr(4096);
    std::vector<float> lower_thr(4096);
    for (SizeType i = 0; i < 4096; ++i) {
        widths[i]    = i < 4095 ? static_cast<uint32_t>(i + 1) : 1048576U;
        thr[i]       = 6.0F * std::sqrt(static_cast<float>(widths[i]));
        lower_thr[i] = thr[i] * 0.91F;
    }
    const KadaneGatePlan plan(widths, true, 1, thr);
    std::vector<float> cuts(plan.num_buckets, -1.0F);
    plan.recompute_row_cuts(0, thr, cuts);
    for (SizeType k = 0; k < plan.num_buckets; ++k) {
        CHECK(std::bit_cast<uint32_t>(cuts[k]) ==
              std::bit_cast<uint32_t>(plan.row_cut(k, 0)));
    }
    plan.recompute_row_cuts(0, lower_thr, cuts);
    kadane_test::check_cut_bounds(plan, 0, widths, true, lower_thr, cuts);
    check_cut_parity(plan, 0, widths, true, lower_thr, cuts);
}

TEST_CASE("LagWindow bounds an edge lag of more than kCap tiles",
          "[kadane_monoid][kadane][monoid][boxcar][cpu]") {
    // LagWindow conservative upper-bound soundness when max_edge_lag spans
    // >> kCap (16) tiles (64 tiles for max_boxcar = 16384 @ tile = 64, and
    // 1024 tiles for max_boxcar = 1048576 @ tile = 256).
    struct LagCase {
        uint32_t max_boxcar;
        uint32_t tile_len;
    };
    for (const auto lc : {LagCase{16384U, 64U}, LagCase{1048576U, 256U}}) {
        const uint32_t max_lag   = trapezoid_edge_width(lc.max_boxcar);
        const SizeType win_tiles = max_lag / lc.tile_len;
        REQUIRE(win_tiles > LagWindow<float>::kCap);

        LagWindow<float> win_f{};
        LagWindow<int32_t> win_i{};
        // Feed one tile maximum at a time: each window query bounds the exact
        // maximum over the tiles that end inside the lag.
        const auto check_history = [&](const std::vector<float>& hist_f,
                                       const std::vector<int32_t>& hist_i) {
            for (SizeType ti = 0; ti < hist_f.size(); ++ti) {
                const uint64_t t0 = static_cast<uint64_t>(ti) * lc.tile_len;
                const uint64_t w_beg =
                    t0 > max_lag ? (t0 - max_lag) : uint64_t{0};
                float exact_f   = 0.0F;
                int32_t exact_i = 0;
                const SizeType j_lo =
                    ti > win_tiles ? (ti - win_tiles) : SizeType{0};
                for (SizeType j = j_lo; j < ti; ++j) {
                    if (static_cast<uint64_t>(j + 1) * lc.tile_len > w_beg) {
                        exact_f = std::max(exact_f, hist_f[j]);
                        exact_i = std::max(exact_i, hist_i[j]);
                    }
                }
                CHECK(win_f.query_and_prune(w_beg) >= exact_f);
                CHECK(win_i.query_and_prune(w_beg) >= exact_i);
                win_f.push(t0 + lc.tile_len, hist_f[ti]);
                win_i.push(t0 + lc.tile_len, hist_i[ti]);
            }
        };

        // (a) Strictly decreasing staircase over win_tiles + 48 tiles: forces
        // count == kCap tail-timestamp coalescing on every tile after kCap.
        const SizeType stair_tiles = win_tiles + 48;
        const SizeType quiet_tail  = win_tiles + 4;
        const SizeType total_stair = stair_tiles + quiet_tail;
        std::vector<float> hist_f(total_stair, 0.0F);
        std::vector<int32_t> hist_i(total_stair, 0);

        for (SizeType ti = 0; ti < stair_tiles; ++ti) {
            hist_f[ti] = static_cast<float>(total_stair - ti) * 1.25F;
            hist_i[ti] = static_cast<int32_t>((total_stair - ti) * 10);
        }

        check_history(hist_f, hist_i);
        // After > max_edge_lag quiet samples past the last positive tile,
        // even coalesced entries expire cleanly back to zero.
        const uint64_t final_t0 =
            static_cast<uint64_t>(total_stair) * lc.tile_len;
        CHECK(win_f.query_and_prune(final_t0 - max_lag) == 0.0F);
        CHECK(win_i.query_and_prune(final_t0 - max_lag) == 0);

        // (b) Random + sawtooth bursts across 1500 tiles (>> kCap = 16)
        constexpr SizeType kRandTiles = 1500;
        std::mt19937 rng(lc.max_boxcar + 77U);
        std::uniform_real_distribution<float> fdist(0.0F, 500.0F);
        win_f.reset();
        win_i.reset();
        std::vector<float> rhist_f(kRandTiles, 0.0F);
        std::vector<int32_t> rhist_i(kRandTiles, 0);
        for (SizeType ti = 0; ti < kRandTiles; ++ti) {
            if ((ti % 37) < 28) {
                const float v = fdist(rng) / static_cast<float>(1 + (ti % 23));
                rhist_f[ti]   = v;
                rhist_i[ti]   = static_cast<int32_t>(v * 100.0F) + 1;
            }
        }
        check_history(rhist_f, rhist_i);
    }
}

} // namespace dmt
