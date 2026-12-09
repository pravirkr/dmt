#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "dmt/common/plans.hpp"
#include "dmt/utils/simulate.hpp"

#include "dmt/baseband_dechirp_common.hpp"
#include "dmt/cfdmt_common.hpp"
#include "dmt/engines.hpp"

#include "cfdmt_behaviour.hpp"

// Internal CohFDMT plans with a search lead-in (CohFDMTPlanAccess).

namespace dmt {
namespace {

using plans::CohFDMTPlan;
using Access = plans::detail::CohFDMTPlanAccess;

// Raw samples per FFT block step (lc n_p).
SizeType fft_step(const CohFDMTPlan& p) {
    return (p.get_mbin() - (2 * (p.get_noverlap() / p.get_n_p()))) *
           p.get_n_p();
}

SizeType ceil_div(SizeType a, SizeType b) { return (a + b - 1) / b; }

// One block of the dense engine at raw sample t_begin of v.
std::vector<float> run_block(algorithms::detail::CohFDMTEngine& engine,
                             const CohFDMTPlan& plan,
                             const std::vector<ComplexType>& v,
                             SizeType nsamps_total,
                             SizeType t_begin) {
    const auto bytes = utils::pack_baseband(v, plan.get_nsub(), nsamps_total,
                                            plan.get_format(), 1.0F, 0, 0,
                                            t_begin, plan.get_block_nsamps());
    const std::span<const uint8_t> group(bytes);
    std::vector<float> dmt(plan.get_dmt_size());
    engine.execute(std::span(&group, 1), dmt, {}, {});
    return dmt;
}

} // namespace

TEST_CASE("CohFDMTPlan lead-in keeps the automatic stride",
          "[cfdmt][cpu][lead]") {
    const auto cfg   = test::cfdmt::small_config();
    const auto plain = CohFDMTPlan(cfg);
    SECTION("no lead-in is the public plan") {
        const auto p = Access::make(cfg, 0);
        CHECK(Access::lead_nsamps(p) == 0);
        CHECK(p.get_lead_in_nsamps() == 0);
        CHECK(plain.get_lead_in_nsamps() == 0);
        CHECK(p.get_block_nsamps() == plain.get_block_nsamps());
        CHECK(p.get_stride_nsamps() == plain.get_stride_nsamps());
        CHECK(p.get_output_nsamps() == plain.get_output_nsamps());
        CHECK(p.get_fdmt_nsamps() == plain.get_fdmt_nsamps());
        CHECK(p.summary() == plain.summary());
    }
    for (const SizeType lead : {SizeType{127}, SizeType{1023}}) {
        CAPTURE(lead);
        const auto p     = Access::make(cfg, lead);
        const auto extra = ceil_div(lead, fft_step(p) / p.get_n_p());
        CHECK(Access::lead_nsamps(p) == lead);
        CHECK(p.get_lead_in_nsamps() == lead);
        CHECK(p.get_nbin() == plain.get_nbin());
        CHECK(p.get_nfft() == plain.get_nfft() + extra);
        CHECK(p.get_block_nsamps() ==
              plain.get_block_nsamps() + (extra * fft_step(p)));
        CHECK(p.get_stride_nsamps() == plain.get_stride_nsamps());
        CHECK(p.get_output_nsamps() ==
              (p.get_stride_nsamps() / p.get_n_p()) + lead);
        CHECK(p.get_fdmt_nsamps() == plain.get_fdmt_nsamps() + lead);
        CHECK(p.get_dmt_size() == p.get_ndm() * p.get_output_nsamps());
        CHECK(p.get_output_time_offset() == plain.get_output_time_offset());
        CHECK_THAT(p.summary(), Catch::Matchers::ContainsSubstring("Lead-in"));
    }
}

TEST_CASE("CohFDMTPlan lead-in of an explicit block gives up stride",
          "[cfdmt][cpu][lead]") {
    auto cfg         = test::cfdmt::small_config();
    cfg.block_nsamps = SizeType{1} << 18U;
    const CohFDMTPlan plain(cfg);
    const SizeType lead = 1023;
    const auto p        = Access::make(cfg, lead);
    const auto lc       = fft_step(p) / p.get_n_p();
    CHECK(p.get_block_nsamps() == plain.get_block_nsamps());
    CHECK(p.get_output_nsamps() ==
          (p.get_stride_nsamps() / p.get_n_p()) + lead);
    CHECK(p.get_stride_nsamps() < plain.get_stride_nsamps());
    // The core loses ceil(lead / lc) FFT steps, or one fewer.
    const auto lost =
        (plain.get_stride_nsamps() - p.get_stride_nsamps()) / fft_step(p);
    CHECK(lost >= lead / lc);
    CHECK(lost <= ceil_div(lead, lc));
    // A block that holds the sweep but not the lead-in is refused.
    auto short_cfg = cfg;
    short_cfg.block_nsamps =
        plain.get_block_nsamps() - plain.get_stride_nsamps() + fft_step(plain);
    REQUIRE_NOTHROW(CohFDMTPlan(short_cfg));
    CHECK_THROWS_AS(Access::make(short_cfg, lead), std::invalid_argument);
}

TEST_CASE("CohFDMTPlan lead-in stays within the memory budget",
          "[cfdmt][cpu][lead]") {
    // GBT 820 MHz, n_p 32, DM 500-520 skewed: a budget the plain automatic
    // block just fits.
    const CohFDMTConfig base{.f_center     = 801.46484375F,
                             .bw_sub       = 2.9296875F,
                             .nsub         = 96,
                             .t_p          = 32.0F / 2.9296875E6F,
                             .dm_min       = 500.0F,
                             .dm_max       = 520.0F,
                             .skewed_input = true,
                             .format       = BasebandFormat{.order = "FTPRI"}};
    const CohFDMTPlan plain(base);
    const SizeType lead = 1023;
    // The floor off: the budget, not min_useful_fraction, sets the block.
    auto cfg                = base;
    cfg.min_useful_fraction = 0.0F;
    const auto free         = Access::make(cfg, lead);
    REQUIRE(free.get_memory_estimate().total() >
            plain.get_memory_estimate().total());
    cfg.max_memory_bytes = plain.get_memory_estimate().total();
    const auto p         = Access::make(cfg, lead);
    CHECK(p.get_memory_estimate().total() <= cfg.max_memory_bytes);
    CHECK(p.get_stride_nsamps() < free.get_stride_nsamps());
    CHECK(p.get_output_nsamps() ==
          (p.get_stride_nsamps() / p.get_n_p()) + lead);
    // A budget below the shortest block throws instead of looping.
    cfg.max_memory_bytes = plain.get_memory_estimate().spectrum / 64;
    CHECK_THROWS_AS(Access::make(cfg, lead), std::invalid_argument);
}

TEST_CASE("CohFDMT lead-in repeats the previous block's last samples",
          "[cfdmt][cpu][lead]") {
    // Without normalisation every output sample depends on its own input
    // only, so the lead-in plan's core equals the plain plan's block and
    // its lead-in equals the previous block's last samples.
    auto cfg            = test::cfdmt::small_config();
    cfg.normalize       = false;
    const SizeType lead = 255;
    const CohFDMTPlan plain(cfg);
    const auto p = Access::make(cfg, lead);
    algorithms::detail::CohFDMTEngineConfig ecfg;
    ecfg.exec        = Exec::cpu();
    auto e_plain     = algorithms::detail::make_cfdmt_cpu(plain, ecfg);
    auto e_lead      = algorithms::detail::make_cfdmt_cpu(p, ecfg);
    const auto core  = p.get_stride_nsamps() / p.get_n_p();
    const auto nout  = p.get_output_nsamps();
    const auto ndm   = p.get_ndm();
    const auto total = p.get_block_nsamps() + p.get_stride_nsamps();
    const auto v  = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                             total, {}, 8.0F, 11, 1);
    const auto b0 = run_block(*e_lead, p, v, total, 0);
    const auto b1 = run_block(*e_lead, p, v, total, p.get_stride_nsamps());
    const auto d0 = run_block(*e_plain, plain, v, total, 0);
    double scale  = 0.0;
    for (const float x : b0) {
        scale = std::max(scale, static_cast<double>(std::abs(x)));
    }
    REQUIRE(scale > 0.0);
    double core_err = 0.0;
    double lead_err = 0.0;
    for (SizeType r = 0; r < ndm; ++r) {
        for (SizeType j = 0; j < core; ++j) {
            core_err = std::max(core_err,
                                std::abs(static_cast<double>(
                                    b0[(r * nout) + j] - d0[(r * core) + j])));
        }
        for (SizeType j = 0; j < lead; ++j) {
            lead_err = std::max(
                lead_err, std::abs(static_cast<double>(
                              b1[(r * nout) + j] - b0[(r * nout) + core + j])));
        }
    }
    INFO("core " << core_err / scale << ", lead-in " << lead_err / scale);
    CHECK(core_err / scale < 1.0E-5);
    CHECK(lead_err / scale < 1.0E-5);
}

TEST_CASE("CohFDMT engine steps equal execute", "[cfdmt][cpu][step]") {
    auto cfg         = test::cfdmt::small_config();
    cfg.skewed_input = true;
    const auto p     = Access::make(cfg, 63);
    algorithms::detail::CohFDMTEngineConfig ecfg;
    ecfg.exec        = Exec::cpu();
    auto engine      = algorithms::detail::make_cfdmt_cpu(p, ecfg);
    const auto total = p.get_block_nsamps() + 4096;
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            total, {}, 8.0F, 5, 1);
    CHECK_THROWS_AS(static_cast<void>(engine->trial(0)), std::logic_error);
    const auto dense = run_block(*engine, p, v, total, 0);
    const auto bytes =
        utils::pack_baseband(v, p.get_nsub(), total, p.get_format(), 1.0F, 0, 0,
                             0, p.get_block_nsamps());
    const std::span<const uint8_t> group(bytes);
    engine->prepare(std::span(&group, 1), {}, {});
    const auto nfine = p.get_ndm_fine();
    const auto nout  = p.get_output_nsamps();
    const auto nf    = p.get_fdmt_nsamps();
    const auto& offs = p.get_row_offsets();
    bool equal       = true;
    // Any trial order: each trial depends on the prepared block only.
    for (SizeType k = p.get_ndm_coh(); k-- > 0;) {
        const auto rows = engine->trial(k);
        REQUIRE(rows.size() == nfine * nf);
        for (SizeType r = 0; r < nfine; ++r) {
            equal = equal &&
                    std::equal(rows.begin() + static_cast<std::ptrdiff_t>(
                                                  (r * nf) + offs[r]),
                               rows.begin() + static_cast<std::ptrdiff_t>(
                                                  (r * nf) + offs[r] + nout),
                               dense.begin() + static_cast<std::ptrdiff_t>(
                                                   ((k * nfine) + r) * nout));
        }
    }
    CHECK(equal);
    CHECK_THROWS_AS(static_cast<void>(engine->trial(p.get_ndm_coh())),
                    std::out_of_range);
}

TEST_CASE("CohFDMT double-precision notch bins, delay ramps and dechirp top",
          "[cfdmt][cpu][plan]") {
    // CB-03: f_min in double avoids 32-bin float32 truncation error at 1400
    // MHz, bw_sub = 0.1 MHz, nsub = 64, nbin = 65536.
    const CohFDMTConfig cfg{.f_center     = 1400.0F,
                            .bw_sub       = 0.1F,
                            .nsub         = 64,
                            .t_p          = 20.0E-6F,
                            .dm_min       = 0.0F,
                            .dm_max       = 0.1F,
                            .block_nsamps = 1U << 18U,
                            .nbin         = 65536};
    const plans::CohFDMTPlan plan(cfg);
    const double bw_sub   = static_cast<double>(cfg.bw_sub);
    const double f_min    = static_cast<double>(cfg.f_center) -
                            (0.5 * bw_sub * static_cast<double>(cfg.nsub));
    const double df       = bw_sub / static_cast<double>(plan.get_nbin());
    const double f_target = f_min + (1000.0 * df);
    const std::array<FreqRange, 1> r{{{f_target, f_target}}};
    const auto ivs = cfdmt::make_notch_intervals(plan, r);
    REQUIRE(ivs.size() == 1);
    const uint64_t expected_unshifted =
        (1000ULL + (plan.get_nbin() / 2)) % plan.get_nbin();
    CHECK(ivs[0].isub == 0);
    CHECK(ivs[0].lo == expected_unshifted);
    CHECK(ivs[0].hi == expected_unshifted + 1);

    // CB-09 (CohFDMT): skewed_input with n_p = 1 and ncoh = 1 computes exact
    // subband skew from read_offsets (no half-integer nearbyint bias).
    const double f_min_sk = 1400.0 - (0.5 * 4.0 * 4.0);
    const double f_c1_sk  = f_min_sk + (1.5 * 4.0);
    const double tbin_sk  = 1.0 / (4.0 * 1.0E6);
    const double d_per_dm =
        kDispConst *
        ((1.0 / (f_min_sk * f_min_sk)) - (1.0 / (f_c1_sk * f_c1_sk))) / tbin_sk;
    // Pick dm so channel 1 has delay ~5.5 samples (half-integer) and odd d[1].
    const auto dm_sk = static_cast<float>(5.5 / d_per_dm);
    const CohFDMTConfig skew_cfg{.f_center     = 1400.0F,
                                 .bw_sub       = 4.0F,
                                 .nsub         = 4,
                                 .t_p          = 0.25E-6F,
                                 .dm_min       = dm_sk,
                                 .dm_max       = dm_sk,
                                 .skewed_input = true};
    const plans::CohFDMTPlan sp(skew_cfg);
    REQUIRE(sp.get_n_p() == 1);
    REQUIRE(sp.get_ndm_coh() == 1);
    const auto ramps = cfdmt::make_delay_ramps(sp);
    REQUIRE(ramps.size() == sp.get_nchans());
    for (const uint64_t rp : ramps) {
        const double turn = static_cast<double>(cfdmt::turn_of(rp));
        CHECK(std::abs(turn) <=
              (0.5 / static_cast<double>(sp.get_mbin())) + 1.0E-7);
    }

    // CB-09 (BasebandDechirp): top subband read_offset is always 0 even when
    // d_top_d is an exact half-integer (N + 0.5).
    const double f_min_dc = 1400.0 - (0.5 * 4.0 * 4.0);
    const double f_top_c  = f_min_dc + (3.5 * 4.0);
    const double tbin_dc  = 1.0 / (4.0 * 1.0E6);
    const double delay_per_dm =
        kDispConst *
        ((1.0 / (f_min_dc * f_min_dc)) - (1.0 / (f_top_c * f_top_c))) / tbin_dc;
    const auto dm_half = static_cast<float>(100.5 / delay_per_dm);
    const BasebandDechirpConfig dcfg{
        .f_center = 1400.0F, .bw_sub = 4.0F, .nsub = 4, .dm_ref = dm_half};
    const auto geom = algorithms::detail::make_dechirp_geometry(dcfg);
    CHECK(geom.read_offsets.back() == 0);
    CHECK(std::abs(geom.r_sub.back()) <= 0.5 + 1.0E-9);
}

} // namespace dmt
