#pragma once

// CohFDMT masks, per-polarisation equalisation and block statistics: checks
// shared by the CPU tests (cfdmt_cpu_t.cpp) and the GPU tests
// (cfdmt_cuda_t.cu).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <span>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/utils/simulate.hpp"

#include "cfdmt_behaviour.hpp"

namespace dmt::test::cfdmt {

// Block geometry of the noise-only checks.
inline CohFDMTConfig noise_config() {
    auto cfg         = small_config();
    cfg.block_nsamps = SizeType{1} << 18;
    return cfg;
}

inline std::vector<float> run_masked(const CohFDMT& search,
                                     const std::vector<ComplexType>& v,
                                     float scale,
                                     const CohFDMTMask& mask = {}) {
    const auto& plan = search.get_plan();
    const auto n     = plan.get_block_nsamps();
    const auto bytes =
        utils::pack_baseband(v, plan.get_nsub(), n, plan.get_format(), scale);
    std::vector<float> dmt(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const uint8_t>(bytes), dmt, mask);
    return dmt;
}

struct VarianceRatio {
    double ratio; // mean over rows of measured / predicted variance
    double mean;  // mean over rows of row mean / predicted sigma
    bool finite;  // every output finite
};

// Measured variance of w-sample box sums of every row against the plan's
// grid (rows with a zero grid must be all zero).
inline VarianceRatio variance_ratio(const std::vector<float>& dmt,
                                    SizeType nout,
                                    const std::vector<float>& grid,
                                    SizeType w) {
    VarianceRatio out{0.0, 0.0, true};
    SizeType nrows = 0;
    for (SizeType r = 0; r < grid.size(); ++r) {
        const float* row = dmt.data() + (r * nout);
        for (SizeType t = 0; t < nout; ++t) {
            out.finite = out.finite && finite_bits(row[t]);
        }
        if (grid[r] <= 0.0F) {
            continue;
        }
        std::vector<double> box(nout - w + 1, 0.0);
        double acc = 0.0;
        for (SizeType t = 0; t < nout; ++t) {
            acc += row[t];
            if (t >= w) {
                acc -= row[t - w];
            }
            if (t + 1 >= w) {
                box[t + 1 - w] = acc;
            }
        }
        const double m = std::accumulate(box.begin(), box.end(), 0.0) /
                         static_cast<double>(box.size());
        double var     = 0.0;
        for (const double x : box) {
            var += (x - m) * (x - m);
        }
        var /= static_cast<double>(box.size() - 1);
        out.ratio += var / static_cast<double>(grid[r]);
        out.mean += m / std::sqrt(static_cast<double>(grid[r]));
        ++nrows;
    }
    if (nrows > 0) {
        out.ratio /= static_cast<double>(nrows);
        out.mean /= static_cast<double>(nrows);
    }
    return out;
}

inline void check_variance(const CohFDMT& search,
                           const std::vector<float>& dmt,
                           std::span<const uint8_t> live,
                           double tol1,
                           double tol16) {
    const auto& plan = search.get_plan();
    for (const SizeType w : {SizeType{1}, SizeType{16}}) {
        const auto r =
            variance_ratio(dmt, plan.get_output_nsamps(),
                           plan.get_effective_variance_grid(w, live), w);
        INFO("w=" << w << " measured / predicted variance " << r.ratio
                  << ", row mean / sigma " << r.mean);
        CHECK(r.finite);
        CHECK(r.ratio == Catch::Approx(1.0).epsilon(w == 1 ? tol1 : tol16));
        CHECK(std::abs(r.mean) < 0.05);
    }
}

// CohFDMT normalised noise matches the variance grid.
inline void check_noise_statistics(const Exec& exec) {
    const auto cfg = noise_config();
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    const auto v =
        utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                 plan.get_block_nsamps(), {}, 16.0F, 7, 1);
    // check_variance() skips rows without a variance: here every row has one.
    for (const SizeType w : {SizeType{1}, SizeType{16}}) {
        CHECK(std::ranges::min(plan.get_effective_variance_grid(w)) > 0.0F);
    }
    // One noise realisation: w = 1 agrees within 0.3%. The w = 16 boxcars are
    // strongly correlated (and so are neighbouring rows), so one block
    // scatters by about +-2% over seeds (0.98-1.02, mean 0.99, with box sums
    // and box means alike).
    check_variance(search, run_masked(search, v, 1.0F), {}, 0.01, 0.03);
}

// Peak S/N of row `row` (w = 1).
inline double peak_snr(const CohFDMT& search,
                       const std::vector<float>& dmt,
                       std::span<const uint8_t> live) {
    const auto& plan = search.get_plan();
    const auto nout  = plan.get_output_nsamps();
    const auto grid  = plan.get_effective_variance_grid(1, live);
    double best      = 0.0;
    for (SizeType r = 0; r < grid.size(); ++r) {
        if (grid[r] <= 0.0F) {
            continue;
        }
        const float* row = dmt.data() + (r * nout);
        const float mx   = *std::max_element(row, row + nout);
        best = std::max(best, static_cast<double>(mx) /
                                  std::sqrt(static_cast<double>(grid[r])));
    }
    return best;
}

// 1. A quarter of the channels killed: the output noise matches the grid of
// the live channels.
inline void check_kill_quarter(const Exec& exec) {
    const auto cfg = noise_config();
    const CohFDMTPlan plan0(cfg);
    std::vector<uint8_t> kill(plan0.get_nchans(), 1);
    for (SizeType c = 1; c < kill.size(); c += 4) {
        kill[c] = 0;
    }
    const CohFDMT search(cfg, exec, kill);
    const auto n = search.get_block_nsamps();
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            n, {}, 16.0F, 7, 1);
    const auto dmt = run_masked(search, v, 1.0F);
    const auto st  = search.get_block_stats();
    CHECK(st.live == kill);
    CHECK(st.nlive == kill.size() - (kill.size() / 4));
    check_variance(search, dmt, st.live, 0.01, 0.03);
}

// 2. Y at 0.7 of X: unit variance after equalisation, and an unpolarised
// pulse (same gain as the noise in Y) keeps the S/N of equal polarisations
// (the raw sum would give 0.946 of it).
inline void check_pol_equalisation(const Exec& exec) {
    const auto cfg = noise_config();
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    const auto n     = plan.get_block_nsamps();
    auto noise = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, n,
                                          {}, 16.0F, 11, 1);
    const auto nout = plan.get_output_nsamps();
    const auto pulse =
        pulse_stream(plan, n, 10.5, 0.5 * static_cast<double>(nout));
    // Fluence: S/N ~ 40 in equal polarisations.
    const double scale_pulse = 0.1;
    auto equal               = noise;
    for (SizeType i = 0; i < equal.size(); ++i) {
        equal[i] += pulse[i] * static_cast<float>(scale_pulse);
    }
    auto unequal       = equal;
    const SizeType per = cfg.nsub * n;
    for (SizeType i = per; i < 2 * per; ++i) {
        unequal[i] *= 0.7F;
    }
    // Unit variance (noise only, Y at 0.7).
    {
        auto y07 = noise;
        for (SizeType i = per; i < 2 * per; ++i) {
            y07[i] *= 0.7F;
        }
        const auto dmt = run_masked(search, y07, 1.0F);
        check_variance(search, dmt, {}, 0.01, 0.03);
    }
    const double snr_equal =
        peak_snr(search, run_masked(search, equal, 1.0F), {});
    const double snr_unequal =
        peak_snr(search, run_masked(search, unequal, 1.0F), {});
    INFO("S/N equal pols " << snr_equal << ", Y at 0.7 " << snr_unequal);
    CHECK(snr_equal > 20.0);
    CHECK(snr_unequal == Catch::Approx(snr_equal).epsilon(0.01));
}

// 3. All-zero subbands and an all-zero block: finite output, dead channels
// out of the noise model and the live count.
inline void check_dead_channels(const Exec& exec) {
    const auto cfg = noise_config();
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    const auto n     = plan.get_block_nsamps();
    const auto n_p   = plan.get_n_p();
    auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, n, {},
                                      16.0F, 13, 1);
    // Subbands 3 and 9 silent in both polarisations.
    for (const SizeType s : {SizeType{3}, SizeType{9}}) {
        for (SizeType p = 0; p < 2; ++p) {
            std::fill_n(v.begin() + static_cast<std::ptrdiff_t>(
                                        ((p * cfg.nsub) + s) * n),
                        n, ComplexType{});
        }
    }
    const auto dmt = run_masked(search, v, 1.0F);
    const auto st  = search.get_block_stats();
    CHECK(st.nlive == plan.get_nchans() - (2 * n_p));
    for (SizeType c = 0; c < plan.get_nchans(); ++c) {
        const bool dead = c / n_p == 3 || c / n_p == 9;
        CHECK(st.live[c] == (dead ? 0 : 1));
    }
    check_variance(search, dmt, st.live, 0.01, 0.03);

    const std::vector<ComplexType> zero(v.size());
    const auto dz = run_masked(search, zero, 1.0F);
    const auto sz = search.get_block_stats();
    CHECK(sz.nlive == 0);
    CHECK(std::ranges::all_of(dz, [](float x) { return x == 0.0F; }));
    const auto grid = plan.get_effective_variance_grid(1, sz.live);
    CHECK(std::ranges::all_of(grid, [](float x) { return x == 0.0F; }));
}

// 4. A per-call mask equals the same constructor mask, bit for bit.
inline void check_call_mask_matches_ctor(const Exec& exec) {
    const auto cfg = small_config();
    const CohFDMTPlan plan(cfg);
    std::vector<uint8_t> kill(plan.get_nchans(), 1);
    for (const SizeType c : {0, 5, 6, 7, 30, 63}) {
        kill[c] = 0;
    }
    const CohFDMT with_ctor(cfg, exec, kill);
    const CohFDMT plain(cfg, exec);
    const auto n = plan.get_block_nsamps();
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            n, {}, 16.0F, 17, 1);
    const auto a = run_masked(with_ctor, v, 1.0F);
    const auto b =
        run_masked(plain, v, 1.0F, CohFDMTMask{.channel = kill, .notch = {}});
    CHECK(a == b);
    CHECK(with_ctor.get_block_stats().live == plain.get_block_stats().live);
    // ANDed: a per-call mask cannot revive a constructor-killed channel.
    const std::vector<uint8_t> all(plan.get_nchans(), 1);
    const auto c = run_masked(with_ctor, v, 1.0F,
                              CohFDMTMask{.channel = all, .notch = {}});
    CHECK(a == c);
    const std::vector<uint8_t> short_mask(plan.get_nchans() - 1, 1);
    CHECK_THROWS_AS(run_masked(plain, v, 1.0F,
                               CohFDMTMask{.channel = short_mask, .notch = {}}),
                    std::invalid_argument);
    CHECK_THROWS_AS(CohFDMT(cfg, exec, short_mask), std::invalid_argument);
}

// 5. Correlated polarisations (a common term in X and Y, correlation 0.5):
// unit variance with the cross term.
inline void check_correlated_pols(const Exec& exec) {
    const auto cfg = noise_config();
    const CohFDMT search(cfg, exec);
    const auto n = search.get_block_nsamps();
    auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, n, {},
                                      12.0F, 19, 1);
    const auto common = utils::simulate_baseband(cfg.f_center, cfg.bw_sub,
                                                 cfg.nsub, n, {}, 12.0F, 23, 1);
    const SizeType per = cfg.nsub * n;
    for (SizeType i = 0; i < per; ++i) {
        v[i] += common[i];
        v[per + i] += common[i];
    }
    const auto dmt = run_masked(search, v, 1.0F);
    check_variance(search, dmt, {}, 0.02, 0.03);
}

// 6. Notch: a strong tone inside one fine channel (n_p 4), notched over 8%
// of the channel: noise matches the grid, the other channels' statistics
// are those of tone-free data, and an impulse loses no more S/N than the
// notched bandwidth.
inline void check_notch(const Exec& exec) {
    const auto cfg = noise_config();
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    REQUIRE(plan.get_n_p() == 4);
    const auto n      = plan.get_block_nsamps();
    const auto nbin   = plan.get_nbin();
    const auto nchans = plan.get_nchans();
    const auto nout   = plan.get_output_nsamps();
    // Tone in subband 5, fine channel 2 (offsets [0, bw/4) from the
    // subband centre), on a bin of the long FFT so it leaks nowhere else.
    const SizeType isub = 5;
    const SizeType k    = nbin / 8;
    const double bw     = cfg.bw_sub;
    const double f_tone =
        plan.get_f_min() + ((static_cast<double>(isub) + 0.5) * bw) +
        (static_cast<double>(k) * bw / static_cast<double>(nbin));
    const SizeType ctone = (isub * 4) + 2;
    const double half    = 0.04 * bw / 4.0; // 8% of a channel
    const std::array<FreqRange, 1> notch{{{f_tone - half, f_tone + half}}};
    const CohFDMTMask mask{.channel = {}, .notch = notch};

    const auto noise = utils::simulate_baseband(cfg.f_center, cfg.bw_sub,
                                                cfg.nsub, n, {}, 16.0F, 29, 1);
    auto toned       = noise;
    for (SizeType p = 0; p < 2; ++p) {
        auto* x = toned.data() + (((p * cfg.nsub) + isub) * n);
        for (SizeType t = 0; t < n; ++t) {
            const double ph = 2.0 * std::numbers::pi *
                              static_cast<double>((k * t) % nbin) /
                              static_cast<double>(nbin);
            x[t] += ComplexType(static_cast<float>(30.0 * std::cos(ph)),
                                static_cast<float>(30.0 * std::sin(ph)));
        }
    }
    // Tone-free reference statistics.
    static_cast<void>(run_masked(search, noise, 1.0F));
    const auto ref = search.get_block_stats();
    // The tone notched: noise against the grid (which ignores the notch).
    const auto dmt = run_masked(search, toned, 1.0F, mask);
    const auto st  = search.get_block_stats();
    CHECK(st.live[ctone] == 1);
    check_variance(search, dmt, st.live, 0.02, 0.03);
    double worst = 0.0;
    for (SizeType c = 0; c < nchans; ++c) {
        if (c == ctone) {
            continue;
        }
        for (SizeType p = 0; p < 2; ++p) {
            worst = std::max(worst, std::abs((st.channel_power[(2 * c) + p] /
                                              ref.channel_power[(2 * c) + p]) -
                                             1.0));
        }
    }
    INFO("worst relative change of another channel's power " << worst);
    CHECK(worst < 0.01);
    // Unnotched, the tone channel is far above the noise.
    static_cast<void>(run_masked(search, toned, 1.0F));
    CHECK(search.get_block_stats().channel_power[2 * ctone] >
          3.0F * ref.channel_power[2 * ctone]);

    // An impulse with and without the tone + notch.
    const auto pulse =
        pulse_stream(plan, n, 10.5, 0.5 * static_cast<double>(nout));
    auto clean = noise;
    auto dirty = toned;
    for (SizeType i = 0; i < clean.size(); ++i) {
        clean[i] += pulse[i] * 0.1F;
        dirty[i] += pulse[i] * 0.1F;
    }
    const double snr_clean =
        peak_snr(search, run_masked(search, clean, 1.0F), {});
    const auto dn = run_masked(search, dirty, 1.0F, mask);
    const double snr_notch =
        peak_snr(search, dn, search.get_block_stats().live);
    // Notched share of the band.
    const double q = (2.0 * half) / (bw * static_cast<double>(cfg.nsub));
    INFO("S/N clean " << snr_clean << ", notched " << snr_notch
                      << ", notched band fraction " << q);
    CHECK(snr_clean > 20.0);
    CHECK(snr_notch >= snr_clean * (1.0 - q) * 0.995);
}

// 6b. Notch under descending subbands and lower sideband: the same sky with
// the same notch ranges in MHz (one on a tone, one across a subband edge)
// gives the default format's output and statistics bit for bit.
inline void check_notch_sideband_and_order(const Exec& exec) {
    const auto cfg = noise_config();
    const CohFDMT ref_search(cfg, exec);
    const auto& plan    = ref_search.get_plan();
    const auto n        = plan.get_block_nsamps();
    const auto nbin     = plan.get_nbin();
    const SizeType isub = 5;
    const SizeType k    = nbin / 8;
    const double bw     = cfg.bw_sub;
    const double f_tone =
        plan.get_f_min() + ((static_cast<double>(isub) + 0.5) * bw) +
        (static_cast<double>(k) * bw / static_cast<double>(nbin));
    const double f_edge = plan.get_f_min() + (2.0 * bw);
    const double half   = 0.04 * bw / 4.0;
    const std::array<FreqRange, 2> notch{
        {{f_tone - half, f_tone + half}, {f_edge - half, f_edge + half}}};
    const CohFDMTMask mask{.channel = {}, .notch = notch};

    auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, n, {},
                                      16.0F, 31, 1);
    for (SizeType p = 0; p < 2; ++p) {
        auto* x = v.data() + (((p * cfg.nsub) + isub) * n);
        for (SizeType t = 0; t < n; ++t) {
            const double ph = 2.0 * std::numbers::pi *
                              static_cast<double>((k * t) % nbin) /
                              static_cast<double>(nbin);
            x[t] += ComplexType(static_cast<float>(30.0 * std::cos(ph)),
                                static_cast<float>(30.0 * std::sin(ph)));
        }
    }
    const auto want      = run_masked(ref_search, v, 1.0F, mask);
    const auto want_st   = ref_search.get_block_stats();
    const auto want_none = run_masked(ref_search, v, 1.0F);

    for (const auto& [descending, lsb] :
         {std::pair{true, false}, std::pair{false, true},
          std::pair{true, true}}) {
        CAPTURE(descending, lsb);
        auto mcfg                  = cfg;
        mcfg.format.descending     = descending;
        mcfg.format.lower_sideband = lsb;
        const CohFDMT search(mcfg, exec);
        const auto got = run_masked(search, v, 1.0F, mask);
        const auto st  = search.get_block_stats();
        CHECK(count_differences(got, want) == 0);
        CHECK(st.live == want_st.live);
        CHECK(st.channel_power == want_st.channel_power);
        // The notch has an effect in this format too.
        CHECK(count_differences(run_masked(search, v, 1.0F), want_none) == 0);
        CHECK(count_differences(want_none, want) > 0);
    }
}

// Raw-sample statistics equal a direct count of the packed bytes (8-bit:
// exact), with clipping.
inline void check_block_stats_counts(const Exec& exec) {
    const auto cfg = small_config();
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    const auto n     = plan.get_block_nsamps();
    const auto nsub  = plan.get_nsub();
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, nsub, n,
                                            {}, 50.0F, 31, 1);
    // sigma 50: a few percent of elements at -128 or 127.
    const auto bytes =
        utils::pack_baseband(v, nsub, n, plan.get_format(), 1.0F);
    std::vector<float> dmt(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const uint8_t>(bytes), dmt);
    const auto st = search.get_block_stats();
    REQUIRE(st.clip_count.size() == nsub * 2);
    // FTPRI: [sub][t][pol][re, im], int8.
    uint64_t total = 0;
    for (SizeType s = 0; s < nsub; ++s) {
        for (SizeType p = 0; p < 2; ++p) {
            uint64_t clips = 0;
            double re      = 0.0;
            double im      = 0.0;
            double pw      = 0.0;
            for (SizeType t = 0; t < n; ++t) {
                const auto* e = bytes.data() + (((s * n) + t) * 4) + (2 * p);
                const auto a  = static_cast<double>(static_cast<int8_t>(e[0]));
                const auto b  = static_cast<double>(static_cast<int8_t>(e[1]));
                clips += static_cast<uint64_t>(a == -128.0 || a == 127.0) +
                         static_cast<uint64_t>(b == -128.0 || b == 127.0);
                re += a;
                im += b;
                pw += (a * a) + (b * b);
            }
            const auto nd = static_cast<double>(n);
            CHECK(st.clip_count[(2 * s) + p] == clips);
            CHECK(st.dc_mean[(2 * s) + p].real() ==
                  Catch::Approx(re / nd).margin(1.0E-6));
            CHECK(st.dc_mean[(2 * s) + p].imag() ==
                  Catch::Approx(im / nd).margin(1.0E-6));
            CHECK(st.power[(2 * s) + p] ==
                  Catch::Approx(pw / nd).epsilon(1.0E-6));
            total += clips;
        }
    }
    CHECK(total > 0);
}

// Partially-notched channels whose surviving filter power drops below
// min_notch_bw_frac are auto-killed (live[c] == 0), while setting
// min_notch_bw_frac = 0 keeps them live.
inline void check_notch_sliver_autokill(const Exec& exec) {
    auto bad              = small_config();
    bad.min_notch_bw_frac = -0.1F;
    CHECK_THROWS_AS(CohFDMT(bad, exec), std::invalid_argument);
    bad.min_notch_bw_frac = 1.1F;
    CHECK_THROWS_AS(CohFDMT(bad, exec), std::invalid_argument);

    auto cfg              = small_config();
    cfg.min_notch_bw_frac = 0.5F;
    const CohFDMT strict(cfg, exec);
    auto relaxed_cfg              = cfg;
    relaxed_cfg.min_notch_bw_frac = 0.0F;
    const CohFDMT relaxed(relaxed_cfg, exec);

    const auto& plan = strict.get_plan();
    const auto n     = plan.get_block_nsamps();
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            n, {}, 12.0F, 73, 1);
    const auto freqs  = plan.get_channel_frequencies();
    const double bw_c = static_cast<double>(plan.get_bw_chan());
    const SizeType c  = plan.get_nchans() / 3;
    // Notch 80% of channel c's bandwidth -> surviving power < 0.5.
    const std::array<FreqRange, 1> wide_notch{
        {{freqs[c] - (0.4 * bw_c), freqs[c] + (0.4 * bw_c)}}};
    const CohFDMTMask mask{.channel = {}, .notch = wide_notch};

    static_cast<void>(run_masked(strict, v, 1.0F, mask));
    static_cast<void>(run_masked(relaxed, v, 1.0F, mask));
    const auto st_strict  = strict.get_block_stats();
    const auto st_relaxed = relaxed.get_block_stats();
    CHECK(st_strict.live[c] == 0);
    CHECK(st_strict.nlive == plan.get_nchans() - 1);
    CHECK(st_relaxed.live[c] == 1);
    CHECK(st_relaxed.nlive == plan.get_nchans());
}

// remove_dc zeros baseband DC bin 0 (landing in the middle channel for odd n_p)
// before channel power statistics while leaving raw dc_mean intact.
inline void check_remove_dc(const Exec& exec) {
    auto cfg      = small_config();
    cfg.t_p       = static_cast<float>(3.0 / (cfg.bw_sub * 1.0E6)); // n_p = 3
    cfg.remove_dc = false;
    const CohFDMT keep_dc(cfg, exec);
    auto dc_cfg      = cfg;
    dc_cfg.remove_dc = true;
    const CohFDMT strip_dc(dc_cfg, exec);
    const auto& plan = keep_dc.get_plan();
    REQUIRE(plan.get_n_p() == 3);
    const auto n = plan.get_block_nsamps();
    auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, n, {},
                                      6.0F, 91, 1);
    const ComplexType dc_offset{30.0F, -20.0F};
    for (auto& s : v) {
        s += dc_offset;
    }
    static_cast<void>(run_masked(keep_dc, v, 1.0F));
    static_cast<void>(run_masked(strip_dc, v, 1.0F));
    const auto st_keep  = keep_dc.get_block_stats();
    const auto st_strip = strip_dc.get_block_stats();
    // Raw dc_mean still reports the injected DC offset on both engines.
    CHECK(st_strip.dc_mean[0].real() == Catch::Approx(30.0F).margin(2.0F));
    CHECK(st_strip.dc_mean[0].imag() == Catch::Approx(-20.0F).margin(2.0F));
    // Centre channel of subband 0 (c = 1 for n_p = 3) carries the DC spike
    // unless remove_dc is set; neighbouring channels match closely.
    CHECK(st_keep.channel_power[2 * 1] > 10.0F * st_strip.channel_power[2 * 1]);
    CHECK(st_strip.channel_power[2 * 1] ==
          Catch::Approx(st_strip.channel_power[2 * 0]).epsilon(0.15));
}

// get_block_stats() before the first execute() returns clean zeros; invalid
// calls after a valid execute() preserve previous stats and engine state.
inline void check_pre_execute_stats_and_validation(const Exec& exec) {
    const auto cfg = small_config();
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    const auto st0   = search.get_block_stats();
    CHECK(st0.nlive == 0);
    REQUIRE(st0.live.size() == plan.get_nchans());
    CHECK(std::ranges::all_of(st0.live, [](uint8_t x) { return x == 0; }));
    REQUIRE(st0.channel_power.size() == plan.get_nchans() * 2);
    CHECK(std::ranges::all_of(st0.channel_power,
                              [](float x) { return x == 0.0F; }));
    CHECK(
        std::ranges::all_of(st0.clip_count, [](uint64_t x) { return x == 0; }));
    CHECK(std::ranges::all_of(st0.power, [](float x) { return x == 0.0F; }));

    const auto n = plan.get_block_nsamps();
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            n, {}, 10.0F, 17, 1);
    const auto bytes =
        utils::pack_baseband(v, cfg.nsub, n, plan.get_format(), 1.0F);
    std::vector<float> dmt(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const uint8_t>(bytes), dmt);
    const auto st1 = search.get_block_stats();
    REQUIRE(st1.nlive == plan.get_nchans());

    // Invalid notch and wrong group size must throw without corrupting state.
    const std::array<FreqRange, 1> bad_notch{{{1500.0, 1400.0}}};
    CHECK_THROWS_AS(
        search.execute<uint8_t>(std::span<const uint8_t>(bytes), dmt,
                                CohFDMTMask{.channel = {}, .notch = bad_notch}),
        std::invalid_argument);
    const std::vector<uint8_t> short_bytes(bytes.size() - 1, 0);
    CHECK_THROWS_AS(
        search.execute<uint8_t>(std::span<const uint8_t>(short_bytes), dmt),
        std::invalid_argument);
    const auto st_after_err = search.get_block_stats();
    CHECK(st_after_err.live == st1.live);
    CHECK(st_after_err.channel_power == st1.channel_power);

    // Subsequent valid call matches the first call bit-for-bit.
    std::vector<float> dmt2(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const uint8_t>(bytes), dmt2);
    CHECK(dmt2 == dmt);
}

// CohFDMT::estimate_plan() matches CohFDMT without allocating, and
// CohFDMTPlan::get_tsamp() preserves full double precision.
inline void check_estimate_plan_and_tsamp(const Exec& exec) {
    const auto cfg = small_config();
    const auto est = CohFDMT::estimate_plan(cfg, exec);
    const CohFDMT eng(cfg, exec);
    CHECK(est.plan.get_block_nsamps() == eng.get_plan().get_block_nsamps());
    CHECK(est.plan.get_stride_nsamps() == eng.get_plan().get_stride_nsamps());
    CHECK(est.memory.total() == eng.get_memory_usage().total());
    static_assert(std::is_same_v<decltype(est.plan.get_tsamp()), double>);
    CHECK(est.plan.get_tsamp() ==
          static_cast<double>(est.plan.get_n_p()) * est.plan.get_tbin());

    auto tight             = cfg;
    tight.block_nsamps     = est.plan.get_block_nsamps();
    tight.max_memory_bytes = est.memory.total() - 1;
    CHECK_THROWS_AS(CohFDMT::estimate_plan(tight, exec), MemoryBudgetError);
    auto impossible             = cfg;
    impossible.max_memory_bytes = 1;
    CHECK_THROWS_AS(CohFDMT::estimate_plan(impossible, exec),
                    MemoryBudgetError);
}

} // namespace dmt::test::cfdmt
