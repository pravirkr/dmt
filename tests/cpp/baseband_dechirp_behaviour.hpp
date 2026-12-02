#pragma once

// Shared C++ public-API behaviour tests for BasebandDechirp (run on CPU and
// GPU).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/baseband_dechirp.hpp"
#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"
#include "dmt/utils/simulate.hpp"

namespace dmt::test::dechirp {

inline void require_close(std::span<const ComplexType> got,
                          std::span<const ComplexType> ref,
                          double rel_tol = 1.0E-5,
                          double abs_tol = 1.0E-4) {
    REQUIRE(got.size() == ref.size());
    double max_ref = 0.0;
    for (const auto& v : ref) {
        max_ref = std::max(max_ref, static_cast<double>(std::abs(v)));
    }
    const double scale = std::max(1.0, max_ref);
    double worst       = 0.0;
    for (SizeType i = 0; i < got.size(); ++i) {
        const double diff = static_cast<double>(std::abs(got[i] - ref[i]));
        worst             = std::max(worst, diff);
    }
    const double bound = (rel_tol * scale) + abs_tol;
    INFO("worst |got - ref| = " << worst << ", bound = " << bound
                                << ", max_ref = " << max_ref);
    CHECK(worst <= bound);
}

// Pack a subband-skewed subset of simulated voltages `(2, nsub, total)` into
// `format` for one single group or multiple groups.
inline std::vector<std::vector<uint8_t>>
pack_skewed_groups(const std::vector<ComplexType>& voltages,
                   SizeType nsub,
                   SizeType total_nsamps,
                   SizeType start_sample,
                   SizeType block_nsamps,
                   std::span<const SizeType> offsets_input_order,
                   const BasebandFormat& format,
                   const std::vector<SizeType>& groups_cfg) {
    REQUIRE(offsets_input_order.size() == nsub);
    // Extract each subband (ascending index s) into a contiguous block
    // (2, nsub, block_nsamps) for pack_baseband.
    std::vector<ComplexType> block(2 * nsub * block_nsamps);
    for (SizeType s = 0; s < nsub; ++s) {
        const SizeType m   = format.descending ? (nsub - 1 - s) : s;
        const SizeType off = start_sample + offsets_input_order[m];
        REQUIRE(off + block_nsamps <= total_nsamps);
        for (SizeType p = 0; p < 2; ++p) {
            const ComplexType* src =
                voltages.data() + (((p * nsub) + s) * total_nsamps) + off;
            ComplexType* dst = block.data() + (((p * nsub) + s) * block_nsamps);
            std::copy_n(src, block_nsamps, dst);
        }
    }
    const std::vector<SizeType> groups =
        groups_cfg.empty() ? std::vector<SizeType>{nsub} : groups_cfg;
    std::vector<std::vector<uint8_t>> out;
    out.reserve(groups.size());
    SizeType sub_off = 0;
    for (const SizeType cnt : groups) {
        out.push_back(utils::pack_baseband(block, nsub, block_nsamps, format,
                                           1.0F, sub_off, cnt));
        sub_off += cnt;
    }
    return out;
}

inline void run_shared_behaviour(Exec exec) {
    SECTION("two-stage BasebandDechirp + CohFDMT matches single-stage to "
            "better than -60 dB") {
        constexpr float kFCenter = 800.0F;
        constexpr float kBwSub   = 2.9296875F;
        constexpr SizeType kNsub = 8;
        constexpr float kDmRef   = 50.0F;
        constexpr float kDeltaDm = 2.0F;
        constexpr SizeType kNp   = 8;
        const double tbin        = 1.0 / (static_cast<double>(kBwSub) * 1.0E6);
        const auto tp            = static_cast<float>(kNp * tbin);
        const double f_min =
            static_cast<double>(kFCenter) -
            (0.5 * static_cast<double>(kNsub) * static_cast<double>(kBwSub));

        const CohFDMTConfig cfg2{
            .f_center  = kFCenter,
            .bw_sub    = kBwSub,
            .nsub      = kNsub,
            .t_p       = tp,
            .dm_min    = 0.0F,
            .dm_max    = kDeltaDm,
            .normalize = false,
            .format    = algorithms::BasebandDechirp::get_output_format()};
        const algorithms::CohFDMT coh2(cfg2, exec);
        const auto& p2 = coh2.get_plan();

        const CohFDMTConfig cfg1{
            .f_center     = kFCenter,
            .bw_sub       = kBwSub,
            .nsub         = kNsub,
            .t_p          = tp,
            .dm_min       = kDmRef,
            .dm_max       = kDmRef + kDeltaDm,
            .normalize    = false,
            .skewed_input = true,
            .format       = BasebandFormat{.order = "FTPRI", .nbits = 32}};
        const algorithms::CohFDMT coh1(cfg1, exec);
        const auto& p1 = coh1.get_plan();

        const SizeType dc_block =
            algorithms::BasebandDechirp::required_block_nsamps(
                kFCenter, kBwSub, kNsub, kDmRef, p2.get_block_nsamps());

        // Check both ascending complex64 and descending+LSB+grouped int8.
        const std::array<std::pair<BasebandFormat, std::vector<SizeType>>, 2>
            cases = {{
                {BasebandFormat{.order = "FTPRI", .nbits = 32}, {}},
                {BasebandFormat{.order          = "FTPRI",
                                .nbits          = 8,
                                .is_signed      = true,
                                .descending     = true,
                                .lower_sideband = true},
                 {3, 5}},
            }};

        for (const auto& [fmt, groups_cfg] : cases) {
            const BasebandDechirpConfig dc_cfg{.f_center       = kFCenter,
                                               .bw_sub         = kBwSub,
                                               .nsub           = kNsub,
                                               .dm_ref         = kDmRef,
                                               .block_nsamps   = dc_block,
                                               .format         = fmt,
                                               .subband_groups = groups_cfg};
            const algorithms::BasebandDechirp dc(dc_cfg, exec);
            REQUIRE(dc.get_output_nsamps() == p2.get_block_nsamps());
            REQUIRE(dc.get_stride_nsamps() == dc.get_output_nsamps());
            CHECK_FALSE(dc.summary().empty());

            // Memory estimate matches instance right after construction.
            const auto est =
                algorithms::BasebandDechirp::estimate_memory(dc_cfg, exec);
            const auto mem = dc.get_memory_usage();
            CHECK(est.workspace == mem.workspace);
            CHECK(est.output == mem.output);
            CHECK(est.host_staging == mem.host_staging);
            CHECK(est.total() == mem.total());

            const auto& dc_offs       = dc.get_subband_read_offsets();
            const auto& p1_offs       = p1.get_subband_read_offsets();
            const SizeType max_dc_off = *std::ranges::max_element(dc_offs);
            const SizeType max_p1_off = *std::ranges::max_element(p1_offs);

            // Align p1 to the exact same f_min output time grid as dc + coh2.
            const double t_off1 = p1.get_output_time_offset();
            const double t_off2 =
                dc.get_output_time_offset() + p2.get_output_time_offset();
            const auto p1_start_signed = std::llround((t_off2 - t_off1) / tbin);
            SizeType p1_start          = 0;
            SizeType shift_out         = 0;
            if (p1_start_signed < 0) {
                shift_out = static_cast<SizeType>(
                    std::ceil((t_off1 - t_off2) / p1.get_tsamp()));
                p1_start = static_cast<SizeType>(std::llround(
                    ((t_off2 +
                      (static_cast<double>(shift_out) * p1.get_tsamp())) -
                     t_off1) /
                    tbin));
            } else {
                p1_start = static_cast<SizeType>(p1_start_signed);
            }

            const SizeType total_nsamps =
                std::max(max_dc_off + dc.get_block_nsamps(),
                         p1_start + max_p1_off + p1.get_block_nsamps()) +
                4096;

            const double dm_pulse = static_cast<double>(kDmRef) +
                                    (0.5 * static_cast<double>(kDeltaDm));
            const double t_fmin =
                t_off2 + (static_cast<double>(p2.get_output_nsamps() / 2) *
                          p2.get_tsamp());
            const utils::BasebandPulse pulse{
                .dm        = dm_pulse,
                .t_arrival = t_fmin - (kDispConst * dm_pulse / (f_min * f_min)),
                .fluence   = 2.0E6,
                .width     = 0.0};
            auto voltages =
                utils::simulate_baseband(kFCenter, kBwSub, kNsub, total_nsamps,
                                         std::span(&pulse, 1), 1.0F, 42, 1);

            // When testing int8 input, quantise voltages first so both single-
            // stage and two-stage see the exact same int8-quantised samples.
            if (fmt.nbits == 8) {
                for (auto& z : voltages) {
                    const float re =
                        std::clamp(std::nearbyint(z.real()), -128.0F, 127.0F);
                    const float im =
                        std::clamp(std::nearbyint(z.imag()), -128.0F, 127.0F);
                    z = {re, im};
                }
            }

            // Stage 1: BasebandDechirp on skewed input.
            const auto dc_groups = pack_skewed_groups(
                voltages, kNsub, total_nsamps, 0, dc.get_block_nsamps(),
                dc_offs, fmt, groups_cfg);
            std::vector<ComplexType> dc_out(dc.get_output_size());
            if (fmt.nbits == 32) {
                std::vector<ComplexType> cpx(dc_groups[0].size() /
                                             sizeof(ComplexType));
                std::memcpy(cpx.data(), dc_groups[0].data(),
                            dc_groups[0].size());
                dc.execute<ComplexType>(cpx, dc_out);
            } else {
                std::vector<std::span<const uint8_t>> spans;
                spans.reserve(dc_groups.size());
                for (const auto& b : dc_groups) {
                    spans.emplace_back(b);
                }
                dc.execute<uint8_t>(spans, dc_out);
            }

            // Stage 2: CohFDMT(0, DeltaDM) on complex64 FTPRI output of
            // stage 1.
            std::vector<float> out2(p2.get_dmt_size());
            coh2.execute<ComplexType>(dc_out, out2);

            // Single-stage CohFDMT(dm_ref, dm_ref + DeltaDM).
            const auto p1_groups = pack_skewed_groups(
                voltages, kNsub, total_nsamps, p1_start, p1.get_block_nsamps(),
                p1_offs, cfg1.format, {});
            std::vector<ComplexType> in1(p1_groups[0].size() /
                                         sizeof(ComplexType));
            std::memcpy(in1.data(), p1_groups[0].data(), p1_groups[0].size());
            std::vector<float> out1(p1.get_dmt_size());
            coh1.execute<ComplexType>(in1, out1);

            REQUIRE(p1.get_ndm() == p2.get_ndm());
            const SizeType ndm  = p1.get_ndm();
            const SizeType nt1  = p1.get_output_nsamps();
            const SizeType nt2  = p2.get_output_nsamps();
            const SizeType ncmp = std::min(nt1, nt2 - shift_out);
            REQUIRE(ncmp > 100);

            double diff_e = 0.0;
            double ref_e  = 0.0;
            float peak1   = -1.0F;
            float peak2   = -1.0F;
            SizeType idx1 = 0;
            SizeType idx2 = 0;
            for (SizeType r = 0; r < ndm; ++r) {
                for (SizeType t = 0; t < ncmp; ++t) {
                    const float v1 = out1[(r * nt1) + t];
                    const float v2 = out2[(r * nt2) + shift_out + t];
                    const double d = static_cast<double>(v2) - v1;
                    diff_e += d * d;
                    ref_e += static_cast<double>(v1) * v1;
                    if (v1 > peak1) {
                        peak1 = v1;
                        idx1  = (r * ncmp) + t;
                    }
                    if (v2 > peak2) {
                        peak2 = v2;
                        idx2  = (r * ncmp) + t;
                    }
                }
            }
            const double rel_energy = diff_e / ref_e;
            const double rel_db =
                10.0 * std::log10(std::max(rel_energy, 1e-30));
            INFO("nbits=" << fmt.nbits << " rel_residual_energy=" << rel_energy
                          << " (" << rel_db << " dB)");
            CHECK(rel_energy < 1.0E-6); // < -60 dB
            CHECK(idx1 == idx2);
        }
    }

    SECTION("noise variance is unchanged by phase-only dechirp") {
        constexpr float kFCenter = 800.0F;
        constexpr float kBwSub   = 2.9296875F;
        constexpr SizeType kNsub = 4;
        constexpr float kDmRef   = 40.0F;
        constexpr float kSigma   = 10.0F;

        const BasebandDechirpConfig cfg{
            .f_center = kFCenter,
            .bw_sub   = kBwSub,
            .nsub     = kNsub,
            .dm_ref   = kDmRef,
            .format   = BasebandFormat{.order = "FTPRI", .nbits = 32}};
        const algorithms::BasebandDechirp dc(cfg, exec);
        const auto voltages = utils::simulate_baseband(
            kFCenter, kBwSub, kNsub, dc.get_block_nsamps(), {}, kSigma, 77, 1);

        const auto bytes = utils::pack_baseband(
            voltages, kNsub, dc.get_block_nsamps(), cfg.format, 1.0F);
        std::vector<ComplexType> in(bytes.size() / sizeof(ComplexType));
        std::memcpy(in.data(), bytes.data(), bytes.size());

        std::vector<ComplexType> out(dc.get_output_size());
        dc.execute<ComplexType>(in, out);

        double in_pow  = 0.0;
        double out_pow = 0.0;
        for (const auto& z : in) {
            in_pow += static_cast<double>(std::norm(z));
        }
        for (const auto& z : out) {
            out_pow += static_cast<double>(std::norm(z));
        }
        const double mean_in  = in_pow / static_cast<double>(in.size());
        const double mean_out = out_pow / static_cast<double>(out.size());
        const double ratio    = mean_out / mean_in;
        INFO("noise power ratio out/in = " << ratio);
        CHECK(std::abs(ratio - 1.0) < 0.02);
    }

    SECTION("impulse straddling a stage-1 block boundary tiles seamlessly") {
        constexpr float kFCenter = 800.0F;
        constexpr float kBwSub   = 2.9296875F;
        constexpr SizeType kNsub = 4;
        constexpr float kDmRef   = 30.0F;
        const double tbin        = 1.0 / (static_cast<double>(kBwSub) * 1.0E6);
        const double f_min =
            static_cast<double>(kFCenter) -
            (0.5 * static_cast<double>(kNsub) * static_cast<double>(kBwSub));

        const BasebandFormat fmt{.order = "FTPRI", .nbits = 32};
        // Short blocks of one FFT block tile exactly, with the automatic nbin
        // and with an explicit non-power-of-two nbin (3/4 of it).
        const algorithms::BasebandDechirp probe(
            BasebandDechirpConfig{.f_center = kFCenter,
                                  .bw_sub   = kBwSub,
                                  .nsub     = kNsub,
                                  .dm_ref   = kDmRef,
                                  .format   = fmt},
            exec);
        const SizeType nbin_x = (3 * probe.get_nbin()) / 4;
        REQUIRE(nbin_x > 2 * probe.get_noverlap());
        for (const SizeType nbin : {SizeType{0}, nbin_x}) {
            CAPTURE(nbin);
            // Short stage-1 blocks: tile two consecutive blocks.
            const BasebandDechirpConfig cfg_short{.f_center = kFCenter,
                                                  .bw_sub   = kBwSub,
                                                  .nsub     = kNsub,
                                                  .dm_ref   = kDmRef,
                                                  .nbin     = nbin,
                                                  .format   = fmt};
            const algorithms::BasebandDechirp dc_short(cfg_short, exec);
            if (nbin != 0) {
                REQUIRE(dc_short.get_nbin() == nbin_x);
            }
            const SizeType step = dc_short.get_output_nsamps();
            REQUIRE(dc_short.get_stride_nsamps() == step);

            // One long block covering the exact same 2 * step valid samples.
            const BasebandDechirpConfig cfg_long{
                .f_center     = kFCenter,
                .bw_sub       = kBwSub,
                .nsub         = kNsub,
                .dm_ref       = kDmRef,
                .block_nsamps = dc_short.get_block_nsamps() + step,
                .nbin         = nbin,
                .format       = fmt};
            const algorithms::BasebandDechirp dc_long(cfg_long, exec);
            REQUIRE(dc_long.get_output_nsamps() == 2 * step);

            const auto& offs       = dc_short.get_subband_read_offsets();
            const SizeType max_off = *std::ranges::max_element(offs);
            const SizeType total = max_off + dc_long.get_block_nsamps() + 1024;

            // Place a dispersed impulse right on the boundary between block 0
            // and block 1 (dechirped output sample == step).
            const double t_boundary = dc_short.get_output_time_offset() +
                                      (static_cast<double>(step) * tbin);
            const utils::BasebandPulse pulse{
                .dm = kDmRef,
                .t_arrival =
                    t_boundary - (kDispConst * kDmRef / (f_min * f_min)),
                .fluence = 1.0E6,
                .width   = 0.0};
            const auto voltages =
                utils::simulate_baseband(kFCenter, kBwSub, kNsub, total,
                                         std::span(&pulse, 1), 0.5F, 13, 1);

            auto run_block = [&](const algorithms::BasebandDechirp& eng,
                                 SizeType start) {
                const auto g = pack_skewed_groups(
                    voltages, kNsub, total, start, eng.get_block_nsamps(),
                    eng.get_subband_read_offsets(), fmt, {});
                std::vector<ComplexType> in(g[0].size() / sizeof(ComplexType));
                std::memcpy(in.data(), g[0].data(), g[0].size());
                std::vector<ComplexType> out(eng.get_output_size());
                eng.execute<ComplexType>(in, out);
                return out;
            };

            const auto out_b0   = run_block(dc_short, 0);
            const auto out_b1   = run_block(dc_short, step);
            const auto out_long = run_block(dc_long, 0);

            // Stitch b0 + b1 per subband and compare to out_long.
            std::vector<ComplexType> stitched(out_long.size());
            for (SizeType s = 0; s < kNsub; ++s) {
                std::copy_n(out_b0.data() + (s * step * 2), step * 2,
                            stitched.data() + (s * 2 * step * 2));
                std::copy_n(out_b1.data() + (s * step * 2), step * 2,
                            stitched.data() + (((s * 2 * step) + step) * 2));
            }
            require_close(stitched, out_long, 1.0E-5, 1.0E-4);

            // Also check the boundary impulse itself is sharply localised at
            // sample `step` in every subband!
            for (SizeType s = 0; s < kNsub; ++s) {
                float max_p      = -1.0F;
                SizeType best_t  = 0;
                const auto* base = stitched.data() + (s * 2 * step * 2);
                for (SizeType t = 0; t < 2 * step; ++t) {
                    const float p =
                        std::norm(base[2 * t]) + std::norm(base[(2 * t) + 1]);
                    if (p > max_p) {
                        max_p  = p;
                        best_t = t;
                    }
                }
                CHECK(best_t >= step - 1);
                CHECK(best_t <= step + 1);
            }
        }
    }

    SECTION("dm_ref = 0 is an identity transform") {
        const BasebandDechirpConfig cfg{
            .f_center     = 1400.0F,
            .bw_sub       = 4.0F,
            .nsub         = 4,
            .dm_ref       = 0.0F,
            .block_nsamps = 1024,
            .format       = BasebandFormat{.order = "FTPRI", .nbits = 32}};
        const algorithms::BasebandDechirp dc(cfg, exec);
        CHECK(dc.get_noverlap() == 0);
        CHECK(dc.get_output_nsamps() == 1024);
        CHECK(dc.get_output_time_offset() == 0.0);
        for (const SizeType off : dc.get_subband_read_offsets()) {
            CHECK(off == 0);
        }
        const auto v =
            utils::simulate_baseband(1400.0F, 4.0F, 4, 1024, {}, 3.0F, 5, 1);
        const auto bytes = utils::pack_baseband(v, 4, 1024, cfg.format, 1.0F);
        std::vector<ComplexType> in(bytes.size() / sizeof(ComplexType));
        std::memcpy(in.data(), bytes.data(), bytes.size());
        std::vector<ComplexType> out(dc.get_output_size());
        dc.execute<ComplexType>(in, out);
        require_close(out, in, 1.0E-5, 1.0E-5);
    }

    SECTION("GBT 820 MHz two-stage plans stay on fused kernel with <= 1 GiB "
            "spectrum at n_p = 8 and 4 (dDM = 5)") {
        constexpr float kFCenter = 801.46484375F;
        constexpr float kBwSub   = 2.9296875F;
        constexpr SizeType kNsub = 96;
        constexpr float kDmRef   = 500.0F;
        const double tbin        = 1.0 / (static_cast<double>(kBwSub) * 1.0E6);
        constexpr SizeType kGiB  = SizeType{1} << 30;

        for (const SizeType np : {SizeType{8}, SizeType{4}}) {
            const CohFDMTConfig c2{
                .f_center = kFCenter,
                .bw_sub   = kBwSub,
                .nsub     = kNsub,
                .t_p      = static_cast<float>(np * tbin),
                .dm_min   = 0.0F,
                .dm_max   = 5.0F,
                .format   = algorithms::BasebandDechirp::get_output_format()};
            const plans::CohFDMTPlan p2(c2);
            CHECK(p2.get_mbin() <= 4096); // fused GPU kernel
            CHECK(p2.get_memory_estimate().spectrum <= kGiB);

            const SizeType req_blk =
                algorithms::BasebandDechirp::required_block_nsamps(
                    kFCenter, kBwSub, kNsub, kDmRef, p2.get_block_nsamps());
            const BasebandDechirpConfig dcfg{.f_center     = kFCenter,
                                             .bw_sub       = kBwSub,
                                             .nsub         = kNsub,
                                             .dm_ref       = kDmRef,
                                             .block_nsamps = req_blk};
            const auto est =
                algorithms::BasebandDechirp::estimate_memory(dcfg, exec);
            CHECK(est.workspace < (SizeType{256} << 20));
        }
    }

    SECTION("invalid configurations and buffers are refused") {
        BasebandDechirpConfig bad{
            .f_center = 1400.0F, .bw_sub = 4.0F, .nsub = 0, .dm_ref = 10.0F};
        CHECK_THROWS_AS(algorithms::BasebandDechirp(bad, exec),
                        std::invalid_argument);

        bad.nsub   = 4;
        bad.dm_ref = -1.0F;
        CHECK_THROWS_AS(algorithms::BasebandDechirp(bad, exec),
                        std::invalid_argument);

        bad.dm_ref       = 50.0F;
        bad.block_nsamps = 10; // <= 2 * noverlap
        CHECK_THROWS_AS(algorithms::BasebandDechirp(bad, exec),
                        std::invalid_argument);

        bad.block_nsamps = 0;
        bad.nbin         = 16; // <= 2 * noverlap
        CHECK_THROWS_AS(algorithms::BasebandDechirp(bad, exec),
                        std::invalid_argument);

        const BasebandDechirpConfig ok{
            .f_center = 1400.0F,
            .bw_sub   = 4.0F,
            .nsub     = 4,
            .dm_ref   = 10.0F,
            .format   = BasebandFormat{.order = "FTPRI", .nbits = 8}};
        const algorithms::BasebandDechirp dc(ok, exec);
        std::vector<ComplexType> out(dc.get_output_size());
        std::vector<ComplexType> wrong_in(dc.get_input_size() /
                                          sizeof(ComplexType));
        CHECK_THROWS_AS(dc.execute<ComplexType>(wrong_in, out),
                        std::invalid_argument);

        std::vector<uint8_t> short_in(dc.get_input_size() - 1);
        CHECK_THROWS_AS(dc.execute<uint8_t>(short_in, out),
                        std::invalid_argument);
        std::vector<uint8_t> long_in(dc.get_input_size() + 1);
        CHECK_THROWS_AS(dc.execute<uint8_t>(long_in, out),
                        std::invalid_argument);

        std::vector<uint8_t> good_in(dc.get_input_size(), 0);
        std::vector<ComplexType> short_out(dc.get_output_size() - 1);
        CHECK_THROWS_AS(dc.execute<uint8_t>(good_in, short_out),
                        std::invalid_argument);
    }
}

} // namespace dmt::test::dechirp
