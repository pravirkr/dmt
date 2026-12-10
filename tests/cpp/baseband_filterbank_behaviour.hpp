#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "dmt/algorithms/baseband_filterbank.hpp"
#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/utils/simulate.hpp"

#include "test_helpers.hpp"

namespace dmt::test::filterbank {

using algorithms::BasebandFilterbank;

/// Direct double-precision edge-aligned midpoint-Hann STFT + detect + tscrunch
/// reference on upper-sideband ascending complex voltages of shape
/// `(2, nsub, block_nsamps)`.
inline std::vector<float>
reference_filterbank(std::span<const ComplexType> voltages,
                     const BasebandFilterbankConfig& cfg) {
    const SizeType nsub = cfg.nsub;
    const SizeType ns   = cfg.block_nsamps;
    const SizeType n_v  = cfg.n_v;
    const SizeType hop  = std::max<SizeType>(1, n_v / 2);
    const SizeType nf   = ((ns - n_v) / hop) + 1;
    const SizeType tsc  = cfg.tscrunch == 0 ? nf : cfg.tscrunch;
    const SizeType nout = nf / tsc;
    const SizeType nch  = nsub * n_v;
    const SizeType npol = cfg.per_pol ? 2 : 1;

    std::vector<double> w_raw(n_v);
    double sum_w2 = 0.0;
    for (SizeType i = 0; i < n_v; ++i) {
        const double w = 0.5 * (1.0 - std::cos(2.0 * std::numbers::pi *
                                               (static_cast<double>(i) + 0.5) /
                                               static_cast<double>(n_v)));
        w_raw[i]       = w;
        sum_w2 += w * w;
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(n_v) * sum_w2);
    std::vector<double> hann(n_v);
    for (SizeType i = 0; i < n_v; ++i) {
        hann[i] = w_raw[i] * scale;
    }

    std::vector<float> out(npol * nout * nch, 0.0F);
    const SizeType plane = nout * nch;
    const double inv_tsc = 1.0 / static_cast<double>(tsc);

    for (SizeType s = 0; s < nsub; ++s) {
        const ComplexType* p0 = voltages.data() + (s * ns);
        const ComplexType* p1 = voltages.data() + ((nsub + s) * ns);
        for (SizeType t = 0; t < nout; ++t) {
            std::vector<double> acc0(n_v, 0.0);
            std::vector<double> acc1(n_v, 0.0);
            for (SizeType f = t * tsc; f < (t + 1) * tsc; ++f) {
                const SizeType s0 = f * hop;
                for (SizeType u = 0; u < n_v; ++u) {
                    // Edge-aligned channel u is centred at frequency offset
                    // (u + 0.5 - n_v / 2) * df from subband DC.
                    const double freq_bin = (static_cast<double>(u) + 0.5) -
                                            (0.5 * static_cast<double>(n_v));
                    std::complex<double> x0{0.0, 0.0};
                    std::complex<double> x1{0.0, 0.0};
                    for (SizeType i = 0; i < n_v; ++i) {
                        const double ang = -2.0 * std::numbers::pi * freq_bin *
                                           static_cast<double>(i) /
                                           static_cast<double>(n_v);
                        const std::complex<double> e(std::cos(ang),
                                                     std::sin(ang));
                        const auto v0 = std::complex<double>(p0[s0 + i].real(),
                                                             p0[s0 + i].imag());
                        const auto v1 = std::complex<double>(p1[s0 + i].real(),
                                                             p1[s0 + i].imag());
                        x0 += hann[i] * v0 * e;
                        x1 += hann[i] * v1 * e;
                    }
                    acc0[u] += std::norm(x0);
                    acc1[u] += std::norm(x1);
                }
            }
            const SizeType pos = (t * nch) + (s * n_v);
            for (SizeType u = 0; u < n_v; ++u) {
                if (cfg.per_pol) {
                    out[pos + u] = static_cast<float>(acc0[u] * inv_tsc);
                    out[plane + pos + u] =
                        static_cast<float>(acc1[u] * inv_tsc);
                } else {
                    out[pos + u] =
                        static_cast<float>((acc0[u] + acc1[u]) * inv_tsc);
                }
            }
        }
    }
    return out;
}

inline void require_close(std::span<const float> got,
                          std::span<const float> want,
                          double rel = 1.0E-5) {
    REQUIRE(got.size() == want.size());
    double scale = 0.0;
    for (const float x : want) {
        scale = std::max(scale, static_cast<double>(std::abs(x)));
    }
    scale        = std::max(scale, 1.0);
    double worst = 0.0;
    for (SizeType i = 0; i < want.size(); ++i) {
        worst =
            std::max(worst, std::abs(static_cast<double>(got[i] - want[i])));
    }
    INFO("max |got - want| / scale = " << worst / scale);
    CHECK(worst <= rel * scale);
}

inline BasebandFilterbankConfig small_config() {
    return {.f_center       = 1400.0F,
            .bw_sub         = 4.0F,
            .nsub           = 4,
            .block_nsamps   = 256,
            .n_v            = 16,
            .tscrunch       = 3,
            .per_pol        = false,
            .format         = BasebandFormat{},
            .subband_groups = {}};
}

inline void run_shared_behaviour(Exec exec) {
    SECTION("geometry, frequency grid and memory estimate") {
        const auto cfg = small_config();
        const auto est = BasebandFilterbank::estimate_memory(cfg, exec);
        const BasebandFilterbank fb(cfg, exec);
        const auto mem = fb.get_memory_usage();

        CHECK(fb.backend() == exec.backend);
        CHECK(fb.get_f_min() == Catch::Approx(1392.0F));
        CHECK(fb.get_f_max() == Catch::Approx(1408.0F));
        CHECK(fb.get_bw() == Catch::Approx(16.0F));
        CHECK(fb.get_f0() == Catch::Approx(1392.125));
        CHECK(fb.get_df() == Catch::Approx(0.25));
        CHECK(fb.get_nsub() == 4);
        CHECK(fb.get_n_v() == 16);
        CHECK(fb.get_nchans() == 64);
        CHECK(fb.get_npol() == 1);
        CHECK(fb.get_hop_nsamps() == 8);
        CHECK(fb.get_nframes() == 31);
        CHECK(fb.get_tscrunch() == 3);
        CHECK(fb.get_output_nsamps() == 10);
        CHECK(fb.get_stride_nsamps() == 240);
        CHECK(fb.get_output_size() == 640);
        CHECK(fb.get_tbin() == Catch::Approx(2.5E-7));
        CHECK(fb.get_tsamp() == Catch::Approx(3.0 * 8.0 * 2.5E-7));
        CHECK(fb.get_output_time_offset() ==
              Catch::Approx(0.5 * ((2.0 * 8.0) + 15.0) * 2.5E-7));

        const auto freqs = fb.get_channel_frequencies();
        REQUIRE(freqs.size() == 64);
        for (SizeType c = 0; c < freqs.size(); ++c) {
            CHECK(freqs[c] ==
                  Catch::Approx(1392.0 +
                                ((static_cast<double>(c) + 0.5) * 0.25)));
        }
        // Channel frequencies match CohFDMTPlan identically when n_v == n_p.
        const plans::CohFDMTPlan cplan(CohFDMTConfig{
            .f_center = cfg.f_center,
            .bw_sub   = cfg.bw_sub,
            .nsub     = cfg.nsub,
            .t_p      = static_cast<float>(cfg.n_v) / (cfg.bw_sub * 1.0E6F),
            .dm_min   = 0.0F,
            .dm_max   = 1.0F});
        REQUIRE(cplan.get_n_p() == cfg.n_v);
        CHECK(freqs == cplan.get_channel_frequencies());

        CHECK(est.workspace == mem.workspace);
        CHECK(est.output == mem.output);
        CHECK(est.total() == mem.total());
        CHECK(est.host_staging == mem.host_staging);
        CHECK(est.host_pinned == mem.host_pinned);
        CHECK(mem.output == fb.get_output_size() * sizeof(float));
        CHECK_FALSE(fb.summary().empty());
    }

    SECTION("exact agreement with direct Hann DFT reference (float32)") {
        for (const SizeType n_v : {SizeType{1}, SizeType{2}, SizeType{3},
                                   SizeType{5}, SizeType{12}, SizeType{15}}) {
            for (const bool per_pol : {false, true}) {
                auto cfg         = small_config();
                cfg.per_pol      = per_pol;
                cfg.format.nbits = 32;
                cfg.format.order = "FTPRI";
                cfg.n_v          = n_v;
                cfg.block_nsamps = 123; // not a multiple of hop
                cfg.tscrunch     = 4;

                const auto v =
                    utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                             cfg.block_nsamps, {}, 3.0F, 19, 1);
                const auto raw_bytes = utils::pack_baseband(
                    v, cfg.nsub, cfg.block_nsamps, cfg.format, 1.0F);
                std::vector<ComplexType> cpx(raw_bytes.size() /
                                             sizeof(ComplexType));
                std::memcpy(cpx.data(), raw_bytes.data(), raw_bytes.size());

                const BasebandFilterbank fb(cfg, exec);
                std::vector<float> got(fb.get_output_size());
                fb.execute<ComplexType>(cpx, got);

                const auto want = reference_filterbank(v, cfg);
                require_close(got, want, 1.0E-5);
            }
        }
    }

    SECTION("tone channel placement across all sideband and ordering combos") {
        constexpr SizeType kNsub    = 4;
        constexpr SizeType kNsamps  = 256;
        constexpr SizeType kTargetS = 2; // ascending subband 2
        constexpr double kAmp       = 40.0;

        // Test both even (n_v=32, half-bin shifted) and odd (n_v=15) grids,
        // including edge channel u=0 (verifies no Nyquist wrap-around).
        for (const SizeType kNv : {SizeType{32}, SizeType{15}}) {
            for (const SizeType kTargetU :
                 {SizeType{0}, (kNv / 2) + SizeType{5}}) {
                const SizeType kTargetC = (kTargetS * kNv) + kTargetU;
                const double freq_bin = (static_cast<double>(kTargetU) + 0.5) -
                                        (0.5 * static_cast<double>(kNv));

                std::vector<ComplexType> v(2 * kNsub * kNsamps,
                                           ComplexType{0.0F, 0.0F});
                for (SizeType n = 0; n < kNsamps; ++n) {
                    const double ang = 2.0 * std::numbers::pi * freq_bin *
                                       static_cast<double>(n) /
                                       static_cast<double>(kNv);
                    // Put tone in pol 0 only to also verify per_pol isolation.
                    v[(kTargetS * kNsamps) + n] = {
                        static_cast<float>(kAmp * std::cos(ang)),
                        static_cast<float>(kAmp * std::sin(ang))};
                }

                for (const bool desc : {false, true}) {
                    for (const bool lsb : {false, true}) {
                        BasebandFilterbankConfig cfg{
                            .f_center     = 1400.0F,
                            .bw_sub       = 4.0F,
                            .nsub         = kNsub,
                            .block_nsamps = kNsamps,
                            .n_v          = kNv,
                            .tscrunch     = 0,
                            .per_pol      = true,
                            .format = BasebandFormat{.order          = "FTPRI",
                                                     .nbits          = 32,
                                                     .descending     = desc,
                                                     .lower_sideband = lsb},
                            .subband_groups = {}};
                        const auto raw_bytes = utils::pack_baseband(
                            v, kNsub, kNsamps, cfg.format, 1.0F);
                        std::vector<ComplexType> cpx(raw_bytes.size() /
                                                     sizeof(ComplexType));
                        std::memcpy(cpx.data(), raw_bytes.data(),
                                    raw_bytes.size());

                        const BasebandFilterbank fb(cfg, exec);
                        REQUIRE(fb.get_output_nsamps() == 1);
                        std::vector<float> got(fb.get_output_size());
                        fb.execute<ComplexType>(cpx, got);

                        const SizeType nchans = fb.get_nchans();
                        // Exact Hann response on bin kTargetC: 2/3 |A|^2 in
                        // peak bin, 1/6 |A|^2 in +/-1 neighbours (wrapping
                        // within the subband at u = 0), 0 elsewhere.
                        const double p_total = kAmp * kAmp;
                        CHECK(got[kTargetC] ==
                              Catch::Approx((2.0 / 3.0) * p_total)
                                  .epsilon(1.0E-4));
                        if (kTargetU > 0) {
                            CHECK(got[kTargetC - 1] ==
                                  Catch::Approx((1.0 / 6.0) * p_total)
                                      .epsilon(1.0E-4));
                            CHECK(got[kTargetC + 1] ==
                                  Catch::Approx((1.0 / 6.0) * p_total)
                                      .epsilon(1.0E-4));
                        } else {
                            // Edge channel u=0 peaks purely at u=0 (2/3), not
                            // split 50/50 between u=0 and u=n_v-1.
                            CHECK(got[kTargetC + 1] ==
                                  Catch::Approx((1.0 / 6.0) * p_total)
                                      .epsilon(1.0E-4));
                        }
                        double sum_pol0 = 0.0;
                        double sum_pol1 = 0.0;
                        for (SizeType c = 0; c < nchans; ++c) {
                            sum_pol0 += got[c];
                            sum_pol1 += got[nchans + c];
                        }
                        CHECK(sum_pol0 ==
                              Catch::Approx(p_total).epsilon(1.0E-4));
                        CHECK(sum_pol1 == Catch::Approx(0.0).margin(1.0E-6));
                    }
                }
            }
        }
    }

    SECTION("tone channel matches CohFDMT channel power (even and odd n_p)") {
        constexpr SizeType kNsub    = 2;
        constexpr SizeType kTargetS = 1;
        for (const SizeType kNp : {SizeType{16}, SizeType{5}}) {
            const SizeType kTargetU = kNp / 3;
            const SizeType kTargetC = (kTargetS * kNp) + kTargetU;
            const double bw_sub     = 4.0;
            const CohFDMTConfig ccfg{
                .f_center  = 1400.0F,
                .bw_sub    = static_cast<float>(bw_sub),
                .nsub      = kNsub,
                .t_p       = static_cast<float>(kNp) /
                             static_cast<float>(bw_sub * 1.0E6),
                .dm_min    = 0.0F,
                .dm_max    = 1.0F,
                .normalize = true,
                .format    = BasebandFormat{.order = "FTPRI", .nbits = 32}};
            const algorithms::CohFDMT coh(ccfg, exec);
            const auto& plan = coh.get_plan();
            REQUIRE(plan.get_n_p() == kNp);
            const SizeType nsamps = plan.get_block_nsamps();

            const BasebandFilterbankConfig fcfg{.f_center     = ccfg.f_center,
                                                .bw_sub       = ccfg.bw_sub,
                                                .nsub         = kNsub,
                                                .block_nsamps = nsamps,
                                                .n_v          = kNp,
                                                .tscrunch     = 0,
                                                .per_pol      = false,
                                                .format       = ccfg.format};
            const BasebandFilterbank fb(fcfg, exec);
            CHECK(fb.get_channel_frequencies() ==
                  plan.get_channel_frequencies());

            // Inject tone at exact sky centre of channel kTargetC.
            const double f_sub_ctr =
                plan.get_f_min() +
                ((static_cast<double>(kTargetS) + 0.5) * bw_sub);
            const double f_tone = plan.get_channel_frequencies()[kTargetC];
            const double df_rel = (f_tone - f_sub_ctr) / bw_sub;
            std::vector<ComplexType> v(2 * kNsub * nsamps,
                                       ComplexType{0.0F, 0.0F});
            for (SizeType n = 0; n < nsamps; ++n) {
                const double ang =
                    2.0 * std::numbers::pi * df_rel * static_cast<double>(n);
                const ComplexType val{static_cast<float>(10.0 * std::cos(ang)),
                                      static_cast<float>(10.0 * std::sin(ang))};
                v[(kTargetS * nsamps) + n]           = val;
                v[((kNsub + kTargetS) * nsamps) + n] = val;
            }
            const auto raw_bytes =
                utils::pack_baseband(v, kNsub, nsamps, ccfg.format, 1.0F);
            std::vector<ComplexType> cpx(raw_bytes.size() /
                                         sizeof(ComplexType));
            std::memcpy(cpx.data(), raw_bytes.data(), raw_bytes.size());

            std::vector<float> fb_out(fb.get_output_size());
            fb.execute<ComplexType>(cpx, fb_out);
            const auto fb_peak = static_cast<SizeType>(
                std::max_element(fb_out.begin(), fb_out.end()) -
                fb_out.begin());

            std::vector<float> coh_out(plan.get_dmt_size());
            coh.execute<ComplexType>(cpx, coh_out);
            const auto stats  = coh.get_block_stats();
            SizeType coh_peak = 0;
            float best_pow    = -1.0F;
            for (SizeType c = 0; c < plan.get_nchans(); ++c) {
                const float p = stats.channel_power[2 * c] +
                                stats.channel_power[(2 * c) + 1];
                if (p > best_pow) {
                    best_pow = p;
                    coh_peak = c;
                }
            }
            CHECK(fb_peak == kTargetC);
            CHECK(coh_peak == kTargetC);
        }
    }

    SECTION(
        "Parseval and COLA total energy conservation for interior impulse") {
        constexpr SizeType kNsub   = 2;
        constexpr SizeType kNv     = 32;
        constexpr SizeType kNsamps = 256;
        constexpr SizeType kTsc    = 2;
        constexpr double kAmp      = 12.0;

        // Place an impulse at every position across one hop well inside the
        // interior: each position's recovered energy lies in [2/3, 4/3] E and
        // the mean over a hop equals E identically.
        BasebandFilterbankConfig cfg{
            .f_center       = 1400.0F,
            .bw_sub         = 4.0F,
            .nsub           = kNsub,
            .block_nsamps   = kNsamps,
            .n_v            = kNv,
            .tscrunch       = kTsc,
            .per_pol        = false,
            .format         = BasebandFormat{.order = "FTPRI", .nbits = 32},
            .subband_groups = {}};
        const BasebandFilterbank fb(cfg, exec);
        const SizeType hop = fb.get_hop_nsamps();
        const double e_ref = kAmp * kAmp;
        double mean_energy = 0.0;
        std::vector<float> got(fb.get_output_size());
        for (SizeType off = 0; off < hop; ++off) {
            std::vector<ComplexType> v(2 * kNsub * kNsamps,
                                       ComplexType{0.0F, 0.0F});
            v[(1 * kNsamps) + 96 + off] = {static_cast<float>(kAmp), 0.0F};
            const auto raw_bytes =
                utils::pack_baseband(v, kNsub, kNsamps, cfg.format, 1.0F);
            std::vector<ComplexType> cpx(raw_bytes.size() /
                                         sizeof(ComplexType));
            std::memcpy(cpx.data(), raw_bytes.data(), raw_bytes.size());
            fb.execute<ComplexType>(cpx, got);
            double energy = 0.0;
            for (const float x : got) {
                energy += static_cast<double>(x);
            }
            energy *= static_cast<double>(fb.get_tscrunch() * hop);
            CHECK(energy >= (2.0 / 3.0) * e_ref * (1.0 - 1.0E-4));
            CHECK(energy <= (4.0 / 3.0) * e_ref * (1.0 + 1.0E-4));
            mean_energy += energy;
        }
        mean_energy /= static_cast<double>(hop);
        CHECK(mean_energy == Catch::Approx(e_ref).epsilon(1.0E-4));
    }

    SECTION("formats (8/4/2-bit, unsigned, TFPRI/PRITF) and subband_groups") {
        constexpr SizeType kNsub   = 6;
        constexpr SizeType kNv     = 16;
        constexpr SizeType kNsamps = 160;
        const auto v = utils::simulate_baseband(1400.0F, 4.0F, kNsub, kNsamps,
                                                {}, 6.0F, 101, 1);

        const std::array<BasebandFormat, 5> formats = {{
            {.order      = "FTPRI",
             .nbits      = 8,
             .is_signed  = true,
             .descending = true},
            {.order = "TFPRI", .nbits = 8, .is_signed = false},
            {.order          = "PRITF",
             .nbits          = 8,
             .is_signed      = true,
             .lower_sideband = true},
            {.order     = "FTPRI",
             .nbits     = 4,
             .is_signed = true,
             .msb_first = true},
            {.order = "FTPRI", .nbits = 2, .msb_first = false},
        }};

        for (const auto& fmt : formats) {
            // Single group vs multi-group [2, 4] must match identically.
            BasebandFilterbankConfig cfg1{.f_center       = 1400.0F,
                                          .bw_sub         = 4.0F,
                                          .nsub           = kNsub,
                                          .block_nsamps   = kNsamps,
                                          .n_v            = kNv,
                                          .tscrunch       = 3,
                                          .per_pol        = false,
                                          .format         = fmt,
                                          .subband_groups = {}};
            auto cfg2           = cfg1;
            cfg2.subband_groups = {2, 4};

            const auto raw_all =
                utils::pack_baseband(v, kNsub, kNsamps, fmt, 1.0F);
            const auto raw_g0 =
                utils::pack_baseband(v, kNsub, kNsamps, fmt, 1.0F, 0, 2);
            const auto raw_g1 =
                utils::pack_baseband(v, kNsub, kNsamps, fmt, 1.0F, 2, 4);

            const BasebandFilterbank fb1(cfg1, exec);
            const BasebandFilterbank fb2(cfg2, exec);
            std::vector<float> out1(fb1.get_output_size());
            std::vector<float> out2(fb2.get_output_size());
            fb1.execute<uint8_t>(raw_all, out1);
            const std::array<std::span<const uint8_t>, 2> groups = {raw_g0,
                                                                    raw_g1};
            fb2.execute<uint8_t>(groups, out2);
            require_close(out1, out2, 1.0E-6);

            // Non-zero finite power.
            double sum = 0.0;
            for (const float x : out1) {
                CHECK(x >= 0.0F);
                sum += x;
            }
            CHECK(sum > 0.0);
        }
    }

    SECTION("tiling continuity across consecutive blocks with stride_nsamps") {
        constexpr SizeType kNsub  = 2;
        constexpr SizeType kNv    = 16;
        constexpr SizeType kTsc   = 3;
        constexpr SizeType kBlock = 128; // nframes=15, nout=5, stride=120
        constexpr SizeType kTotal = kBlock + 120; // 248 raw samples

        const auto v = utils::simulate_baseband(1400.0F, 4.0F, kNsub, kTotal,
                                                {}, 5.0F, 77, 1);
        BasebandFilterbankConfig cfg_one{.f_center       = 1400.0F,
                                         .bw_sub         = 4.0F,
                                         .nsub           = kNsub,
                                         .block_nsamps   = kTotal,
                                         .n_v            = kNv,
                                         .tscrunch       = kTsc,
                                         .format         = BasebandFormat{},
                                         .subband_groups = {}};
        auto cfg_blk         = cfg_one;
        cfg_blk.block_nsamps = kBlock;

        const BasebandFilterbank fb_one(cfg_one, exec);
        const BasebandFilterbank fb_blk(cfg_blk, exec);
        REQUIRE(fb_blk.get_stride_nsamps() == 120);
        REQUIRE(fb_blk.get_output_nsamps() == 5);
        REQUIRE(fb_one.get_output_nsamps() == 10);

        const auto raw_all =
            utils::pack_baseband(v, kNsub, kTotal, cfg_one.format, 1.0F);
        const auto raw_b0 = utils::pack_baseband(
            v, kNsub, kTotal, cfg_blk.format, 1.0F, 0, 0, 0, kBlock);
        const auto raw_b1 =
            utils::pack_baseband(v, kNsub, kTotal, cfg_blk.format, 1.0F, 0, 0,
                                 fb_blk.get_stride_nsamps(), kBlock);

        std::vector<float> out_all(fb_one.get_output_size());
        std::vector<float> out_b0(fb_blk.get_output_size());
        std::vector<float> out_b1(fb_blk.get_output_size());
        fb_one.execute<uint8_t>(raw_all, out_all);
        fb_blk.execute<uint8_t>(raw_b0, out_b0);
        fb_blk.execute<uint8_t>(raw_b1, out_b1);

        std::vector<float> stitched;
        stitched.insert(stitched.end(), out_b0.begin(), out_b0.end());
        stitched.insert(stitched.end(), out_b1.begin(), out_b1.end());
        require_close(stitched, out_all, 1.0E-6);
    }

    SECTION("invalid configurations and buffers are rejected") {
        auto bad = small_config();
        bad.nsub = 0;
        CHECK_THROWS_AS(BasebandFilterbank(bad, exec), std::invalid_argument);

        bad        = small_config();
        bad.bw_sub = 0.0F;
        CHECK_THROWS_AS(BasebandFilterbank(bad, exec), std::invalid_argument);

        bad     = small_config();
        bad.n_v = 0; // < 1
        CHECK_THROWS_AS(BasebandFilterbank(bad, exec), std::invalid_argument);

        bad     = small_config();
        bad.n_v = 4097; // > 4096
        CHECK_THROWS_AS(BasebandFilterbank(bad, exec), std::invalid_argument);

        bad              = small_config();
        bad.block_nsamps = bad.n_v - 1;
        CHECK_THROWS_AS(BasebandFilterbank(bad, exec), std::invalid_argument);

        bad          = small_config();
        bad.tscrunch = 100; // > nframes
        CHECK_THROWS_AS(BasebandFilterbank(bad, exec), std::invalid_argument);

        bad                = small_config();
        bad.subband_groups = {2, 3}; // sums to 5 != 4
        CHECK_THROWS_AS(BasebandFilterbank(bad, exec), std::invalid_argument);

        const BasebandFilterbank fb(small_config(), exec);
        std::vector<uint8_t> short_in(fb.get_input_size() - 1, 0);
        std::vector<float> out(fb.get_output_size(), 0.0F);
        CHECK_THROWS_AS(fb.execute<uint8_t>(short_in, out),
                        std::invalid_argument);

        std::vector<uint8_t> good_in(fb.get_input_size(), 0);
        std::vector<float> short_out(fb.get_output_size() - 1, 0.0F);
        CHECK_THROWS_AS(fb.execute<uint8_t>(good_in, short_out),
                        std::invalid_argument);

        std::vector<ComplexType> wrong_type(fb.get_input_size() / 8);
        CHECK_THROWS_AS(fb.execute<ComplexType>(wrong_type, out),
                        std::invalid_argument);
        CHECK_THROWS_AS(fb.get_input_size(1), std::out_of_range);
    }
}

} // namespace dmt::test::filterbank
