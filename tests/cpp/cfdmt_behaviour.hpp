#pragma once

// CohFDMT behaviour checks shared by the CPU tests (cfdmt_cpu_t.cpp) and the
// GPU tests (cfdmt_cuda_t.cu): each check_*() runs one scenario on the
// backend given by its Exec, so every backend passes the same suite.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/utils/simulate.hpp"

#include "test_helpers.hpp"

namespace dmt::test::cfdmt {

using algorithms::CohFDMT;
using plans::CohFDMTPlan;

// Low-frequency, multi-subband config: several coarse trials over a 1
// pc/cc range, small enough for sub-second tests (16 subbands x 1 MHz at
// 392-408 MHz, t_p = 4 us -> 64 channels, 5 coarse trials).
inline CohFDMTConfig small_config() {
    return {.f_center = 400.0F,
            .bw_sub   = 1.0F,
            .nsub     = 16,
            .t_p      = 4.0E-6F,
            .dm_min   = 10.0F,
            .dm_max   = 11.0F,
            .format   = BasebandFormat{.order = "FTPRI"}};
}

inline double disp(double dm, double f) { return kDispConst * dm / (f * f); }

// Largest |v| over the stream: quantisation scale that maps it to ~100.
inline float scale_for(const std::vector<ComplexType>& v) {
    float peak = 0.0F;
    for (const auto& x : v) {
        peak = std::max({peak, std::abs(x.real()), std::abs(x.imag())});
    }
    return peak > 0.0F ? 100.0F / peak : 1.0F;
}

inline std::vector<float> run(const CohFDMT& search,
                              const std::vector<ComplexType>& v,
                              SizeType nsamps_total,
                              SizeType t_begin,
                              float scale) {
    const auto& plan = search.get_plan();
    const auto bytes = utils::pack_baseband(v, plan.get_nsub(), nsamps_total,
                                            plan.get_format(), scale, 0, 0,
                                            t_begin, plan.get_block_nsamps());
    std::vector<float> dmt(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const uint8_t>(bytes), dmt);
    return dmt;
}

struct Peak {
    SizeType row;
    SizeType t;
    float value;
};

inline Peak find_peak(const std::vector<float>& dmt, SizeType nout) {
    const auto it = std::ranges::max_element(dmt);
    const auto i  = static_cast<SizeType>(std::distance(dmt.begin(), it));
    return {i / nout, i % nout, *it};
}

// Detected energy of a noise-free stream (normalize = false units): each
// channel keeps mean(|H|^2) / n_p of its subband's energy.
inline double detected_energy(const CohFDMTPlan& plan,
                              const std::vector<ComplexType>& v,
                              float scale) {
    const auto& taper = plan.get_channel_taper();
    double w2         = 0.0;
    for (const float w : taper) {
        w2 += static_cast<double>(w) * static_cast<double>(w);
    }
    w2 /= static_cast<double>(taper.size());
    double e = 0.0;
    for (const auto& x : v) {
        e += std::norm(std::complex<double>(std::round(x.real() * scale),
                                            std::round(x.imag() * scale)));
    }
    return w2 * e / static_cast<double>(plan.get_n_p());
}

// Stream holding one pulse whose arrival time at f_ref lands on output
// sample j0 of the block starting at raw sample s0.
inline std::vector<ComplexType> pulse_stream(const CohFDMTPlan& plan,
                                             SizeType nsamps_total,
                                             double dm,
                                             double j0,
                                             SizeType s0 = 0) {
    const double t_ref = (static_cast<double>(s0) * plan.get_tbin()) +
                         plan.get_output_time_offset() +
                         (j0 * static_cast<double>(plan.get_tsamp()));
    const utils::BasebandPulse pulse{.dm = dm,
                                     .t_arrival =
                                         t_ref - disp(dm, plan.get_f_ref()),
                                     .fluence = 1.0E6};
    return utils::simulate_baseband(plan.get_f_center(), plan.get_bw_sub(),
                                    plan.get_nsub(), nsamps_total,
                                    std::span(&pulse, 1), 0.0F, 42, 1);
}

inline SizeType nearest_row(const CohFDMTPlan& plan, double dm) {
    const auto& grid = plan.get_dm_grid_final();
    SizeType best    = 0;
    for (SizeType i = 1; i < grid.size(); ++i) {
        if (std::abs(grid[i] - dm) < std::abs(grid[best] - dm)) {
            best = i;
        }
    }
    return best;
}

// Mean box-mean weight of the channels of CohFDMT row `row` (its fine FDMT
// row runs with box smearing, see fdmt_box_weights.hpp): the row's response,
// per unit of detected energy, to a pulse spread evenly over the channels
// and inside every channel's level-0 box.
inline double row_box_gain(const CohFDMTPlan& plan, SizeType row) {
    const auto& fplan   = plan.get_fdmt_plan();
    const auto nchans   = fplan.get_nchans();
    const auto fine     = row % fplan.get_dmt_ndms();
    const auto smearing = fplan.get_smearing_grid_final();
    double gain         = 0.0;
    for (SizeType c = 0; c < nchans; ++c) {
        const auto len =
            static_cast<SizeType>(std::lround(smearing[(fine * nchans) + c])) +
            1;
        gain += test::box_mean_weight(fplan, len);
    }
    return gain / static_cast<double>(nchans);
}

// CohFDMT recovers an injected dispersed impulse.
inline void check_impulse_recovery(const Exec& exec) {
    auto cfg      = small_config();
    cfg.normalize = false;
    const CohFDMT search(cfg, exec);
    const auto& plan  = search.get_plan();
    const auto nout   = plan.get_output_nsamps();
    const auto n      = plan.get_block_nsamps();
    const auto& coh   = plan.get_dm_grid_coh();
    const double half = plan.get_dm_step_coh() / 2.0;

    struct Case {
        double dm;
        double j0;
        double min_frac; // of the detected energy in the peak sample
    };
    const auto third = std::floor(static_cast<double>(nout) / 3.0);
    const auto mid   = std::floor(static_cast<double>(nout) / 2.0);
    // The peak sample's share depends on where the channels' arrivals fall
    // between samples: times refer to f_min while channels are sampled at
    // their centres, so an f_min arrival on the grid (j0 integer) leaves
    // them at a DM-dependent sub-sample phase. Across phases the share
    // ranges about 0.5-0.85; 0.6 holds for these.
    const std::array<Case, 6> cases{
        Case{coh[2], mid, 0.6},                          // trial centre
        Case{coh[1] + (0.98 * half), 40.0, 0.6},         // window edge
        Case{coh[0] - (0.98 * half), 3.0, 0.6},          // dm_min edge
        Case{coh.back() + (0.98 * half),                 // dm_max edge,
             static_cast<double>(nout) - 4.0, 0.6},      // block end
        Case{coh[3] - (0.5 * half), third, 0.6},         // negative dt
        Case{coh[2] + (0.3 * half), third + 0.5, 0.45}}; // between samples
    for (const auto& cs : cases) {
        CAPTURE(cs.dm, cs.j0);
        const auto v    = pulse_stream(plan, n, cs.dm, cs.j0);
        const float sc  = scale_for(v);
        const auto dmt  = run(search, v, n, 0, sc);
        const auto peak = find_peak(dmt, nout);
        const auto want = nearest_row(plan, cs.dm);
        // Detected energy, as the row weights it (box means).
        const double e_all = detected_energy(plan, v, sc);
        const double e     = e_all * row_box_gain(plan, want);
        const double fine_step =
            plan.get_dm_grid_final()[1] - plan.get_dm_grid_final()[0];
        CAPTURE(peak.row, want, peak.t, peak.value / e);
        CHECK(std::abs(plan.get_dm_grid_final()[peak.row] - cs.dm) <=
              1.5 * fine_step);
        CHECK(std::abs(static_cast<double>(peak.t) - cs.j0) <= 1.0);
        CHECK(peak.value >= cs.min_frac * e);
        CHECK(peak.value <= 1.05 * e_all); // box weights are <= 1
    }
}

// Peak-sample share of the detected energy (as check_impulse_recovery) for
// impulses at 8 arrival phases between output samples and 4 DMs spread over
// three coarse windows: {mean, worst}.
inline std::pair<double, double> phase_ramp_recovery(const Exec& exec) {
    auto cfg      = small_config();
    cfg.normalize = false;
    const CohFDMT search(cfg, exec);
    const auto& plan  = search.get_plan();
    const auto nout   = plan.get_output_nsamps();
    const auto n      = plan.get_block_nsamps();
    const auto& coh   = plan.get_dm_grid_coh();
    const double half = plan.get_dm_step_coh() / 2.0;
    const auto mid    = std::floor(static_cast<double>(nout) / 2.0);
    const std::array<double, 4> dms{
        coh[1] - (0.6 * half), coh[2] - (0.2 * half), coh[2] + (0.2 * half),
        coh[3] + (0.6 * half)};
    double sum   = 0.0;
    double worst = 1.0E30;
    for (const double dm : dms) {
        for (SizeType p = 0; p < 8; ++p) {
            const double j0 = mid + (static_cast<double>(p) / 8.0);
            CAPTURE(dm, j0);
            const auto v      = pulse_stream(plan, n, dm, j0);
            const float sc    = scale_for(v);
            const auto dmt    = run(search, v, n, 0, sc);
            const auto peak   = find_peak(dmt, nout);
            const double e    = detected_energy(plan, v, sc) *
                                row_box_gain(plan, nearest_row(plan, dm));
            const double frac = static_cast<double>(peak.value) / e;
            sum += frac;
            worst = std::min(worst, frac);
        }
    }
    return {sum / 32.0, worst};
}

// The fractional-delay ramp raises recovery (CPU and GPU without it: mean
// 0.6502, worst 0.5290; with it: 0.7181, 0.5944). Each bound sits halfway
// between, so a missing ramp fails, as does a ramp of the wrong sign
// (0.5129, 0.4067).
inline void check_phase_ramp(const Exec& exec) {
    const auto [mean, worst] = phase_ramp_recovery(exec);
    CAPTURE(mean, worst);
    CHECK(mean >= 0.684);
    CHECK(worst >= 0.562);
}

// One block of noise (sigma 5 counts after scaling) with a pulse at output
// sample nout / 4 (with `pulse`, else the pulse only sets the noise level);
// `zero_from` zeroes every sample from there on.
inline std::vector<ComplexType>
tail_stream(const CohFDMTPlan& plan, SizeType zero_from, bool pulse = true) {
    const auto n    = plan.get_block_nsamps();
    const auto nsub = plan.get_nsub();
    auto v          = pulse_stream(
        plan, n, plan.get_dm_grid_coh()[2],
        std::floor(static_cast<double>(plan.get_output_nsamps()) / 4.0));
    const float sigma = 0.05F * (100.0F / scale_for(v));
    const auto noise  = utils::simulate_baseband(
        plan.get_f_center(), plan.get_bw_sub(), nsub, n, {}, sigma, 7, 1);
    for (SizeType i = 0; i < v.size(); ++i) {
        v[i] = pulse ? v[i] + noise[i] : noise[i];
    }
    for (SizeType ps = 0; ps < 2 * nsub; ++ps) {
        std::fill(v.begin() + static_cast<std::ptrdiff_t>((ps * n) + zero_from),
                  v.begin() + static_cast<std::ptrdiff_t>((ps + 1) * n),
                  ComplexType{});
    }
    return v;
}

inline std::vector<uint8_t> pack_block(const CohFDMTPlan& plan,
                                       const std::vector<ComplexType>& v,
                                       float scale) {
    const auto n = plan.get_block_nsamps();
    return utils::pack_baseband(v, plan.get_nsub(), n, plan.get_format(), scale,
                                0, 0, 0, n);
}

// execute_tail(): the last, short block of a stream is searched as if
// zero-padded, its leading outputs match the block with the stream
// continuing, and n_valid is range-checked.
inline void check_tail(const Exec& exec) {
    auto cfg      = small_config();
    cfg.normalize = false;
    const CohFDMT search(cfg, exec);
    const auto& plan   = search.get_plan();
    const auto n       = plan.get_block_nsamps();
    const auto nout    = plan.get_output_nsamps();
    const auto ndm     = plan.get_ndm();
    const auto n_valid = (n / 2) + 37;
    const auto full_v  = tail_stream(plan, n);
    const float sc     = scale_for(full_v);
    const auto full    = pack_block(plan, full_v, sc);
    const auto padded  = pack_block(plan, tail_stream(plan, n_valid), sc);
    std::vector<float> tail(search.get_dmt_size());
    std::vector<float> want(search.get_dmt_size());
    std::vector<float> cont(search.get_dmt_size());
    const auto n_out = search.execute_tail<uint8_t>(
        std::span<const uint8_t>(full), n_valid, tail);
    search.execute<uint8_t>(std::span<const uint8_t>(padded), want);
    search.execute<uint8_t>(std::span<const uint8_t>(full), cont);
    CAPTURE(n, nout, n_valid, n_out);
    // Past n_valid the input bytes are ignored and searched as zeros.
    CHECK(tail == want);
    // The leading n_out outputs do not depend on the missing samples (up to
    // the coherent filter's leakage); the output after them does.
    REQUIRE(n_out > 0);
    REQUIRE(n_out < nout);
    double worst = 0.0;
    double next  = 0.0;
    double peak  = 0.0;
    for (SizeType r = 0; r < ndm; ++r) {
        for (SizeType j = 0; j <= n_out; ++j) {
            const auto i   = (r * nout) + j;
            const double d = std::abs(static_cast<double>(tail[i]) - cont[i]);
            if (j < n_out) {
                worst = std::max(worst, d);
            } else {
                next = std::max(next, d);
            }
            peak = std::max(peak, std::abs(static_cast<double>(cont[i])));
        }
    }
    CAPTURE(worst / peak, next / peak);
    CHECK(worst <= 2.0E-3 * peak);
    // A whole block is an ordinary execute().
    CHECK(search.execute_tail<uint8_t>(std::span<const uint8_t>(full), n,
                                       tail) == nout);
    CHECK(tail == cont);
    CHECK_THROWS_AS(
        search.execute_tail<uint8_t>(std::span<const uint8_t>(full), 0, tail),
        std::invalid_argument);
    CHECK_THROWS_AS(search.execute_tail<uint8_t>(std::span<const uint8_t>(full),
                                                 n + 1, tail),
                    std::invalid_argument);
}

// execute_tail() with normalize: the channel powers and raw statistics
// cover the data only, so they match the whole block's.
inline void check_tail_statistics(const Exec& exec) {
    const auto cfg = small_config();
    const CohFDMT search(cfg, exec);
    const auto& plan   = search.get_plan();
    const auto n       = plan.get_block_nsamps();
    const auto n_valid = (n / 2) + 37;
    const auto v       = tail_stream(plan, n, false);
    const auto bytes   = pack_block(plan, v, scale_for(tail_stream(plan, n)));
    std::vector<float> out(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const uint8_t>(bytes), out);
    const auto whole = search.get_block_stats();
    search.execute_tail<uint8_t>(std::span<const uint8_t>(bytes), n_valid, out);
    const auto tail = search.get_block_stats();
    REQUIRE(tail.nlive == whole.nlive);
    double worst_ch = 0.0;
    for (SizeType i = 0; i < whole.channel_power.size(); ++i) {
        worst_ch = std::max(
            worst_ch,
            std::abs((tail.channel_power[i] / whole.channel_power[i]) - 1.0));
    }
    double worst_raw = 0.0;
    for (SizeType i = 0; i < whole.power.size(); ++i) {
        worst_raw = std::max(worst_raw,
                             std::abs((tail.power[i] / whole.power[i]) - 1.0));
    }
    CAPTURE(worst_ch, worst_raw);
    CHECK(worst_ch < 0.1);
    CHECK(worst_raw < 0.05);
    for (SizeType i = 0; i < whole.clip_count.size(); ++i) {
        CHECK(tail.clip_count[i] <= whole.clip_count[i]);
    }
}

// execute_tail() with skewed input: subband s holds n_valid - offset_s
// samples, so a whole block takes block_nsamps plus the largest offset.
inline void check_tail_skewed(const Exec& exec) {
    auto cfg         = small_config();
    cfg.skewed_input = true;
    cfg.normalize    = false;
    const CohFDMT search(cfg, exec);
    const auto& plan   = search.get_plan();
    const auto n       = plan.get_block_nsamps();
    const auto nout    = plan.get_output_nsamps();
    const auto& off    = plan.get_subband_read_offsets();
    const auto max_off = *std::ranges::max_element(off);
    REQUIRE(max_off > 0);
    const auto v     = tail_stream(plan, n);
    const auto bytes = pack_block(plan, v, scale_for(v));
    std::vector<float> want(search.get_dmt_size());
    std::vector<float> tail(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const uint8_t>(bytes), want);
    CHECK(search.execute_tail<uint8_t>(std::span<const uint8_t>(bytes),
                                       n + max_off, tail) == nout);
    CHECK(tail == want);
    const auto n_p = plan.get_n_p();
    CHECK(search.execute_tail<uint8_t>(std::span<const uint8_t>(bytes), n,
                                       tail) ==
          nout - std::min(nout, (max_off + n_p - 1) / n_p));
    CHECK_THROWS_AS(search.execute_tail<uint8_t>(
                        std::span<const uint8_t>(bytes), n + max_off + 1, tail),
                    std::invalid_argument);

    // A short tail: subband s is searched as zeros from n_valid - off[s] on
    // (the input bytes past it are ignored), and the leading outputs match
    // the block with the stream continuing.
    const auto n_valid = max_off + (n / 2) + 37;
    REQUIRE(n_valid < n);
    const auto nsub = plan.get_nsub();
    auto padded_v   = v;
    for (SizeType p = 0; p < 2; ++p) {
        for (SizeType s = 0; s < nsub; ++s) {
            const auto from = std::min(n, n_valid - off[s]);
            auto* x         = padded_v.data() + (((p * nsub) + s) * n);
            std::fill(x + from, x + n, ComplexType{});
        }
    }
    const auto padded = pack_block(plan, padded_v, scale_for(v));
    std::vector<float> zeroed(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const uint8_t>(padded), zeroed);
    const auto n_out = search.execute_tail<uint8_t>(
        std::span<const uint8_t>(bytes), n_valid, tail);
    CAPTURE(n, max_off, n_valid, n_out);
    CHECK(n_out == nout - (((n + max_off - n_valid) + n_p - 1) / n_p));
    CHECK(tail == zeroed);
    REQUIRE(n_out > 0);
    double worst = 0.0;
    double peak  = 0.0;
    for (SizeType r = 0; r < plan.get_ndm(); ++r) {
        for (SizeType j = 0; j < nout; ++j) {
            const auto i = (r * nout) + j;
            peak = std::max(peak, std::abs(static_cast<double>(want[i])));
            if (j < n_out) {
                worst = std::max(
                    worst, std::abs(static_cast<double>(tail[i]) - want[i]));
            }
        }
    }
    CAPTURE(worst / peak);
    CHECK(worst <= 2.0E-3 * peak);
}

// Complex float input (BasebandFormat::nbits = 32): int8 samples converted
// to std::complex<float> give the int8 search's output, in several
// layouts; the input type must match nbits, and RI must be innermost.
inline void check_complex_float_input(const Exec& exec) {
    struct Layout {
        const char* order;
        bool descending;
        bool lower_sideband;
    };
    for (const auto& lay :
         {Layout{"FTPRI", false, false}, Layout{"TFPRI", true, true},
          Layout{"PTFRI", false, true}}) {
        CAPTURE(lay.order, lay.descending, lay.lower_sideband);
        auto cfg                  = small_config();
        cfg.format.order          = lay.order;
        cfg.format.descending     = lay.descending;
        cfg.format.lower_sideband = lay.lower_sideband;
        auto fcfg                 = cfg;
        fcfg.format.nbits         = 32;
        const CohFDMT bytes_search(cfg, exec);
        const CohFDMT float_search(fcfg, exec);
        const auto& plan = bytes_search.get_plan();
        const auto v     = tail_stream(plan, plan.get_block_nsamps());
        const auto bytes = pack_block(plan, v, scale_for(v));
        // Same element order: element 2i is re, 2i + 1 im (RI innermost).
        std::vector<std::complex<float>> cf(bytes.size() / 2);
        for (SizeType i = 0; i < cf.size(); ++i) {
            cf[i] = {
                static_cast<float>(static_cast<int8_t>(bytes[2 * i])),
                static_cast<float>(static_cast<int8_t>(bytes[(2 * i) + 1]))};
        }
        REQUIRE(float_search.get_input_size() ==
                cf.size() * sizeof(std::complex<float>));
        std::vector<float> want(bytes_search.get_dmt_size());
        std::vector<float> got(float_search.get_dmt_size());
        bytes_search.execute<uint8_t>(std::span<const uint8_t>(bytes), want);
        float_search.execute<std::complex<float>>(
            std::span<const std::complex<float>>(cf), got);
        double worst = 0.0;
        double peak  = 0.0;
        for (SizeType i = 0; i < want.size(); ++i) {
            worst = std::max(worst, std::abs(static_cast<double>(got[i]) -
                                             static_cast<double>(want[i])));
            peak  = std::max(peak, std::abs(static_cast<double>(want[i])));
        }
        CAPTURE(worst / peak);
        CHECK(worst <= 1.0E-6 * peak);
        // execute_tail() takes it too.
        const auto n_valid = (plan.get_block_nsamps() / 2) + 37;
        CHECK(float_search.execute_tail<std::complex<float>>(
                  std::span<const std::complex<float>>(cf), n_valid, got) ==
              bytes_search.execute_tail<uint8_t>(
                  std::span<const uint8_t>(bytes), n_valid, want));
        // The input type must match nbits.
        CHECK_THROWS_AS(
            float_search.execute<uint8_t>(std::span<const uint8_t>(bytes), got),
            std::invalid_argument);
        CHECK_THROWS_AS(bytes_search.execute<std::complex<float>>(
                            std::span<const std::complex<float>>(cf), want),
                        std::invalid_argument);
    }
    auto bad         = small_config();
    bad.format.order = "FTRIP";
    bad.format.nbits = 32;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
}

// CohFDMT impulse response does not depend on position in the block.
inline void check_position_independence(const Exec& exec) {
    auto cfg      = small_config();
    cfg.normalize = false;
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    const auto nout  = plan.get_output_nsamps();
    const auto n     = plan.get_block_nsamps();
    const auto lc =
        plan.get_mbin() - (2 * plan.get_noverlap() / plan.get_n_p());
    const double dm = plan.get_dm_grid_coh()[2] + 0.1 * plan.get_dm_step_coh();
    std::vector<float> peaks;
    // Shifts by whole FFT blocks keep the pulse's phase relative to the
    // block grid: identical response wherever it sits in the valid window.
    for (const double j0 : {5.0, 5.0 + static_cast<double>(lc),
                            5.0 + static_cast<double>(nout - (2 * lc))}) {
        const auto v   = pulse_stream(plan, n, dm, j0);
        const auto dmt = run(search, v, n, 0, 1000.0F);
        const auto pk  = find_peak(dmt, nout);
        CHECK(static_cast<double>(pk.t) == Catch::Approx(j0).margin(1.0));
        peaks.push_back(pk.value);
    }
    CHECK(peaks[1] == Catch::Approx(peaks[0]).epsilon(0.02));
    CHECK(peaks[2] == Catch::Approx(peaks[0]).epsilon(0.02));
}

// CohFDMT skipback blocks tile one long block.
inline void check_skipback_tiling(const Exec& exec) {
    auto cfg      = small_config();
    cfg.normalize = false;
    const CohFDMT small(cfg, exec);
    const auto& ps       = small.get_plan();
    const SizeType nb    = 3;
    const auto stride    = ps.get_stride_nsamps();
    const auto total     = ps.get_block_nsamps() + ((nb - 1) * stride);
    auto big_cfg         = cfg;
    big_cfg.block_nsamps = total;
    const CohFDMT big(big_cfg, exec);
    const auto& pb = big.get_plan();
    REQUIRE(pb.get_nbin() == ps.get_nbin());
    REQUIRE(pb.get_block_nsamps() == total);
    REQUIRE(pb.get_output_nsamps() == nb * ps.get_output_nsamps());

    // Noise plus a pulse straddling the first block boundary.
    const auto nout = ps.get_output_nsamps();
    const double dm = ps.get_dm_grid_coh()[1];
    const double t_ref =
        ps.get_output_time_offset() +
        (static_cast<double>(nout) * static_cast<double>(ps.get_tsamp()));
    const utils::BasebandPulse pulse{.dm = dm,
                                     .t_arrival =
                                         t_ref - disp(dm, ps.get_f_ref()),
                                     .fluence = 1e5};
    const auto v =
        utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, total,
                                 std::span(&pulse, 1), 8.0F, 3, 1);
    const auto whole = run(big, v, total, 0, 1.0F);
    const auto ndm   = ps.get_ndm();
    std::vector<float> tiled(ndm * nb * nout);
    for (SizeType b = 0; b < nb; ++b) {
        const auto part = run(small, v, total, b * stride, 1.0F);
        for (SizeType r = 0; r < ndm; ++r) {
            std::copy_n(part.begin() + static_cast<std::ptrdiff_t>(r * nout),
                        nout,
                        tiled.begin() + static_cast<std::ptrdiff_t>(
                                            (r * nb * nout) + (b * nout)));
        }
    }
    double max_rel = 0.0;
    double scale   = 0.0;
    for (const float x : whole) {
        scale = std::max(scale, static_cast<double>(std::abs(x)));
    }
    for (SizeType i = 0; i < whole.size(); ++i) {
        max_rel = std::max(max_rel,
                           std::abs(static_cast<double>(whole[i] - tiled[i])) /
                               scale);
    }
    INFO("max |whole - tiled| / max|whole| = " << max_rel);
    CHECK(max_rel < 1.0E-5);
    // The boundary pulse: its DM row, at the first sample of block 1.
    const auto pk = find_peak(tiled, nb * nout);
    CAPTURE(pk.row, pk.t, pk.value);
    CHECK(std::abs(static_cast<double>(pk.row) -
                   static_cast<double>(nearest_row(ps, dm))) <= 1.0);
    CHECK(std::abs(static_cast<double>(pk.t) - static_cast<double>(nout)) <=
          1.0);

    // Stateless: a block gives bit-identical output on a fresh engine and
    // after other blocks (no state leaks between calls or coarse trials).
    const CohFDMT fresh(cfg, exec);
    const auto first = run(fresh, v, total, stride, 1.0F);
    static_cast<void>(run(fresh, v, total, 0, 1.0F));
    const auto again = run(fresh, v, total, stride, 1.0F);
    CHECK(again == first);
}

// CohFDMT normalised noise matches the variance grid.
inline void check_noise_statistics(const Exec& exec) {
    auto cfg         = small_config();
    cfg.block_nsamps = 1 << 18;
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    const auto nout  = plan.get_output_nsamps();
    const auto n     = plan.get_block_nsamps();
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            n, {}, 16.0F, 7, 1);
    const auto dmt = run(search, v, n, 0, 1.0F);
    const auto ndm = plan.get_ndm();
    for (const SizeType w : {SizeType{1}, SizeType{16}}) {
        const auto grid = plan.get_effective_variance_grid(w);
        double ratio    = 0.0;
        double mean_sum = 0.0;
        for (SizeType r = 0; r < ndm; ++r) {
            const float* row = dmt.data() + (r * nout);
            // Boxcar of w samples.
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
            ratio += var / static_cast<double>(grid[r]);
            mean_sum += m / std::sqrt(static_cast<double>(grid[r]));
        }
        ratio /= static_cast<double>(ndm);
        INFO("w=" << w << " mean(measured / predicted variance) = " << ratio
                  << ", mean(row mean / sigma) = "
                  << mean_sum / static_cast<double>(ndm));
        // One noise realisation: w = 1 agrees within 0.3%. The w = 16
        // boxcars are strongly correlated (and so are neighbouring rows), so
        // one block scatters by about +-2% over seeds (0.98-1.02, mean 0.99,
        // with box sums and box means alike).
        CHECK(ratio == Catch::Approx(1.0).epsilon(w == 1 ? 0.01 : 0.03));
        CHECK(std::abs(mean_sum / static_cast<double>(ndm)) < 0.05);
    }
}

// CohFDMT output is independent of layout, encoding and grouping.
inline void check_layout_independence(const Exec& exec) {
    auto cfg = small_config();
    const CohFDMTPlan plan(cfg);
    const auto n    = plan.get_block_nsamps();
    const double dm = plan.get_dm_grid_coh()[1];
    const auto v    = pulse_stream(plan, n, dm, 100.0);
    auto noisy = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, n,
                                          {}, 5.0F, 9, 1);
    const float sc = scale_for(v) * 0.5F;
    for (SizeType i = 0; i < v.size(); ++i) {
        noisy[i] += v[i] * sc;
    }
    const auto reference = [&] {
        const CohFDMT s(cfg, exec);
        return run(s, noisy, n, 0, 1.0F);
    }();
    SECTION("orders PRITF and TFPRI, offset-binary uint8") {
        for (const auto* order : {"PRITF", "TFPRI"}) {
            for (const bool is_signed : {true, false}) {
                auto c             = cfg;
                c.format.order     = order;
                c.format.is_signed = is_signed;
                const CohFDMT s(c, exec);
                CAPTURE(order, is_signed);
                CHECK(run(s, noisy, n, 0, 1.0F) == reference);
            }
        }
    }
    SECTION("two subband groups") {
        auto c           = cfg;
        c.subband_groups = {6, 10};
        const CohFDMT s(c, exec);
        const auto g0 =
            utils::pack_baseband(noisy, cfg.nsub, n, cfg.format, 1.0F, 0, 6);
        const auto g1 =
            utils::pack_baseband(noisy, cfg.nsub, n, cfg.format, 1.0F, 6, 10);
        const std::array<std::span<const uint8_t>, 2> groups{
            std::span<const uint8_t>(g0), std::span<const uint8_t>(g1)};
        std::vector<float> out(s.get_dmt_size());
        s.execute<uint8_t>(std::span<const std::span<const uint8_t>>(groups),
                           out);
        CHECK(out == reference);
    }
    SECTION("three subband groups") {
        auto c           = cfg;
        c.subband_groups = {3, 8, 5};
        const CohFDMT s(c, exec);
        std::vector<std::vector<uint8_t>> bytes;
        SizeType begin = 0;
        for (const SizeType g : c.subband_groups) {
            bytes.push_back(utils::pack_baseband(noisy, cfg.nsub, n, cfg.format,
                                                 1.0F, begin, g));
            begin += g;
        }
        const std::array<std::span<const uint8_t>, 3> groups{
            std::span<const uint8_t>(bytes[0]),
            std::span<const uint8_t>(bytes[1]),
            std::span<const uint8_t>(bytes[2])};
        std::vector<float> out(s.get_dmt_size());
        s.execute<uint8_t>(std::span<const std::span<const uint8_t>>(groups),
                           out);
        CHECK(out == reference);
    }
    SECTION("a second engine gives the same result") {
        const CohFDMT s(cfg, exec);
        CHECK(run(s, noisy, n, 0, 1.0F) == reference);
    }
    SECTION("char and int8_t views of the same bytes") {
        // ByteDataType: char (std::ifstream::read / mmap buffers), int8_t
        // and uint8_t all link; the format decides the decoding.
        static_assert(ByteDataType<char> && ByteDataType<int8_t> &&
                      ByteDataType<uint8_t>);
        static_assert(!ByteDataType<bool> && !ByteDataType<int16_t> &&
                      !ByteDataType<char8_t> && !ByteDataType<int32_t>);
        const CohFDMT s(cfg, exec);
        const auto bytes = utils::pack_baseband(noisy, cfg.nsub, n, cfg.format,
                                                1.0F, 0, 0, 0, n);
        std::vector<char> as_char(bytes.size());
        std::vector<int8_t> as_int8(bytes.size());
        std::memcpy(as_char.data(), bytes.data(), bytes.size());
        std::memcpy(as_int8.data(), bytes.data(), bytes.size());
        std::vector<float> out(s.get_dmt_size());
        s.execute<char>(std::span<const char>(as_char), out);
        CHECK(out == reference);
        std::ranges::fill(out, 0.0F);
        s.execute<int8_t>(std::span<const int8_t>(as_int8), out);
        CHECK(out == reference);
    }
}

// Elements that differ (a count, not the planes: they are millions long).
inline SizeType count_differences(const std::vector<float>& a,
                                  const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    SizeType n = 0;
    for (SizeType i = 0; i < a.size(); ++i) {
        n += a[i] != b[i] ? 1 : 0;
    }
    return n;
}

// Descending subbands and lower sideband (e.g. GUPPI CHAN_BW < 0) are read
// as recorded: the same sky gives the same search, bit for bit (the
// unpackers undo the order and the conjugation exactly), with any grouping.
inline void check_sideband_and_order(const Exec& exec) {
    const auto cfg = small_config();
    const CohFDMTPlan plan(cfg);
    const auto nsub = cfg.nsub;
    const auto n    = plan.get_block_nsamps();
    const double dm = plan.get_dm_grid_coh()[1];
    const auto v    = pulse_stream(plan, n, dm, 100.0);
    auto sky = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, nsub, n, {},
                                        5.0F, 9, 1);
    const float sc = scale_for(v) * 0.5F;
    for (SizeType i = 0; i < v.size(); ++i) {
        sky[i] += v[i] * sc;
    }
    const auto reference = [&] {
        const CohFDMT s(cfg, exec);
        return run(s, sky, n, 0, 1.0F);
    }();
    // The ascending, upper-sideband search finds the pulse.
    const auto pk = find_peak(reference, plan.get_output_nsamps());
    CHECK(pk.row == nearest_row(plan, dm));
    CHECK(std::abs(static_cast<double>(pk.t) - 100.0) <= 2.0);
    for (const auto& [descending, lsb] :
         {std::pair{true, false}, std::pair{false, true},
          std::pair{true, true}}) {
        CAPTURE(descending, lsb);
        // As the backend records it, built without pack_baseband's flags:
        // subbands from the top down and/or conjugate voltages.
        std::vector<ComplexType> recorded(sky.size());
        for (SizeType p = 0; p < 2; ++p) {
            for (SizeType s = 0; s < nsub; ++s) {
                const SizeType src = descending ? nsub - 1 - s : s;
                for (SizeType t = 0; t < n; ++t) {
                    const auto x = sky[(((p * nsub) + src) * n) + t];
                    recorded[(((p * nsub) + s) * n) + t] =
                        lsb ? std::conj(x) : x;
                }
            }
        }
        const auto bytes = utils::pack_baseband(recorded, nsub, n, cfg.format,
                                                1.0F, 0, 0, 0, n);
        auto c           = cfg;
        c.format.descending     = descending;
        c.format.lower_sideband = lsb;
        CHECK(utils::pack_baseband(sky, nsub, n, c.format, 1.0F, 0, 0, 0, n) ==
              bytes);
        const CohFDMT s(c, exec);
        std::vector<float> out(s.get_dmt_size());
        s.execute<uint8_t>(std::span<const uint8_t>(bytes), out);
        CHECK(count_differences(out, reference) == 0);
        // Two groups in the input's order (the first holds the top six
        // subbands when descending).
        c.subband_groups = {6, 10};
        const CohFDMT grouped(c, exec);
        const auto g0 =
            utils::pack_baseband(sky, nsub, n, c.format, 1.0F, 0, 6, 0, n);
        const auto g1 =
            utils::pack_baseband(sky, nsub, n, c.format, 1.0F, 6, 10, 0, n);
        const std::array<std::span<const uint8_t>, 2> groups{
            std::span<const uint8_t>(g0), std::span<const uint8_t>(g1)};
        std::ranges::fill(out, 0.0F);
        grouped.execute<uint8_t>(
            std::span<const std::span<const uint8_t>>(groups), out);
        CHECK(count_differences(out, reference) == 0);
    }
}

// CohFDMT 4-bit input and dt_step recover the pulse.
inline void check_4bit_dt_step(const Exec& exec) {
    auto cfg         = small_config();
    cfg.normalize    = false;
    cfg.format.nbits = 4;
    cfg.dt_step      = 4;
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    CHECK(plan.get_ndm_fine() == (2 * plan.get_fine_dt_max() / 4) + 1);
    const auto nout = plan.get_output_nsamps();
    const auto n    = plan.get_block_nsamps();
    const double dm =
        plan.get_dm_grid_coh()[2] + (0.3 * plan.get_dm_step_coh());
    const auto v   = pulse_stream(plan, n, dm, 200.0);
    const float sc = scale_for(v) * 0.07F; // peak ~7 counts
    const auto dmt = run(search, v, n, 0, sc);
    const auto pk  = find_peak(dmt, nout);
    const double fine_step =
        plan.get_dm_grid_final()[1] - plan.get_dm_grid_final()[0];
    CHECK(std::abs(plan.get_dm_grid_final()[pk.row] - dm) <= fine_step);
    CHECK(std::abs(static_cast<double>(pk.t) - 200.0) <= 2.0);
}

// CohFDMT execute validates buffers.
inline void check_validation(const Exec& exec) {
    const CohFDMT search(small_config(), exec);
    std::vector<uint8_t> in(search.get_input_size());
    std::vector<float> out(search.get_dmt_size());
    std::vector<float> small_out(search.get_dmt_size() - 1);
    std::vector<uint8_t> small_in(search.get_input_size() - 4);
    CHECK_THROWS_AS(
        search.execute<uint8_t>(std::span<const uint8_t>(in), small_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        search.execute<uint8_t>(std::span<const uint8_t>(small_in), out),
        std::invalid_argument);
    CHECK_NOTHROW(search.execute<uint8_t>(std::span<const uint8_t>(in), out));
    CHECK(search.get_memory_usage().total() > 0);
    CHECK(search.get_buffer_size() == search.get_dmt_size());
}

// The trimmed filter margin (filter_leakage 1e-4, the default) reproduces
// a 1e-6 margin: same channel FFT length, outputs compared at equal
// arrival times (the overlaps differ by whole output samples).
inline void check_filter_leakage(const Exec& exec) {
    auto tight           = small_config();
    tight.filter_leakage = 1.0E-6F;
    const CohFDMTPlan pt(tight);
    auto loose = small_config();
    loose.nbin = pt.get_nbin();
    const CohFDMTPlan pl(loose);
    REQUIRE(pl.get_noverlap() < pt.get_noverlap());
    const auto n_p   = pt.get_n_p();
    const auto shift = (pt.get_noverlap() - pl.get_noverlap()) / n_p;
    const auto total = std::max(pt.get_block_nsamps(), pl.get_block_nsamps());
    const double dm  = pt.get_dm_grid_coh()[1];
    const utils::BasebandPulse pulse{
        .dm        = dm,
        .t_arrival = pt.get_output_time_offset() +
                     (60.0 * static_cast<double>(pt.get_tsamp())) -
                     disp(dm, pt.get_f_ref()),
        .fluence   = 1.0E5};
    const auto v =
        utils::simulate_baseband(tight.f_center, tight.bw_sub, tight.nsub,
                                 total, std::span(&pulse, 1), 8.0F, 11, 1);
    const CohFDMT st(tight, exec);
    const CohFDMT sl(loose, exec);
    const auto ot = run(st, v, total, 0, 1.0F);
    const auto ol = run(sl, v, total, 0, 1.0F);
    // Tight sample j is loose sample j + shift.
    const auto nt = pt.get_output_nsamps();
    const auto nl = pl.get_output_nsamps();
    REQUIRE(pt.get_ndm() == pl.get_ndm());
    double worst = 0.0;
    double peak  = 0.0;
    for (SizeType r = 0; r < pt.get_ndm(); ++r) {
        for (SizeType j = 0; j < nt && j + shift < nl; ++j) {
            const double a = ot[(r * nt) + j];
            const double b = ol[(r * nl) + j + shift];
            worst          = std::max(worst, std::abs(a - b));
            peak           = std::max(peak, std::abs(a));
        }
    }
    INFO("noverlap " << pt.get_noverlap() << " -> " << pl.get_noverlap()
                     << ", max |diff| / max = " << worst / peak);
    CHECK(worst <= 2.0E-3 * peak);
}

// Recovers one pulse at (dm, j0): peak within ~1 fine row and 1 sample.
inline void check_recovers(const CohFDMT& search,
                           double dm,
                           double j0,
                           float noise,
                           float peak_counts) {
    const auto& plan = search.get_plan();
    const auto n     = plan.get_block_nsamps();
    auto v           = pulse_stream(plan, n, dm, j0);
    const float sc   = scale_for(v) * peak_counts / 100.0F;
    if (noise > 0.0F) {
        // Noise in quantised counts, added before the scale.
        const auto w =
            utils::simulate_baseband(plan.get_f_center(), plan.get_bw_sub(),
                                     plan.get_nsub(), n, {}, noise / sc, 5, 1);
        for (SizeType i = 0; i < v.size(); ++i) {
            v[i] += w[i];
        }
    }
    const auto dmt  = run(search, v, n, 0, sc);
    const auto pk   = find_peak(dmt, plan.get_output_nsamps());
    const auto& dms = plan.get_dm_grid_final();
    const double fine_step =
        plan.get_ndm_fine() > 1 ? std::abs(dms[1] - dms[0]) : 0.0;
    CAPTURE(dm, j0, pk.row, pk.t, dms[pk.row], fine_step);
    CHECK(std::abs(dms[pk.row] - dm) <= (1.5 * fine_step) + 1.0E-6);
    CHECK(std::abs(static_cast<double>(pk.t) - j0) <= 1.0);
}

// One channel per subband (n_p = 1) and a manual channel FFT length of 1026
// (2 mod 4): odd (subband, FFT block) tasks would start their forward
// transform off the FFT alignment without padded spectrum rows.
inline void check_np1_odd_fft_length(const Exec& exec) {
    const CohFDMTConfig cfg{.f_center  = 1400.0F,
                            .bw_sub    = 1.0F,
                            .nsub      = 16,
                            .t_p       = 1.0E-6F,
                            .dm_min    = 1.0F,
                            .dm_max    = 2.0F,
                            .nbin      = 1026,
                            .normalize = false,
                            .format    = BasebandFormat{.order = "FTPRI"}};
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    REQUIRE(plan.get_n_p() == 1);
    REQUIRE(plan.get_nbin() == 1026);
    REQUIRE(plan.get_nfft() > 1); // odd tasks exist
    const double dm =
        plan.get_dm_grid_coh()[0] + (0.2 * plan.get_dm_step_coh());
    check_recovers(search, dm, 100.0, 0.0F, 100.0F);
}

// dm_min == dm_max > 0: one coarse trial at that DM and the residual rows
// dt = -1, 0, +1 around it (the fine window has a minimum of one step).
inline void check_single_dm(const Exec& exec) {
    auto cfg      = small_config();
    cfg.dm_min    = 10.5F;
    cfg.dm_max    = 10.5F;
    cfg.normalize = false;
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    REQUIRE(plan.get_ndm_coh() == 1);
    CHECK(plan.get_dm_grid_coh()[0] == 10.5F);
    CHECK(plan.get_ndm_fine() == 3);
    REQUIRE(plan.get_ndm() == 3);
    const auto& dms = plan.get_dm_grid_final();
    CHECK(dms[0] < 10.5F);
    CHECK(dms[1] == 10.5F);
    CHECK(dms[2] > 10.5F);
    const auto nout = plan.get_output_nsamps();
    const auto n    = plan.get_block_nsamps();
    const auto v    = pulse_stream(plan, n, 10.5, 50.0);
    const auto dmt  = run(search, v, n, 0, scale_for(v));
    const auto pk   = find_peak(dmt, nout);
    CHECK(pk.row == 1);
    CHECK(std::abs(static_cast<double>(pk.t) - 50.0) <= 1.0);
}

// 2-bit input (four levels) with noise recovers the pulse.
inline void check_2bit(const Exec& exec) {
    auto cfg         = small_config();
    cfg.format.nbits = 2;
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    const double dm =
        plan.get_dm_grid_coh()[1] + (0.25 * plan.get_dm_step_coh());
    check_recovers(search, dm, 150.0, 1.0F, 3.0F);
}

// A tighter and a looser smear_tol change the coarse grid as asked and
// still recover the pulse.
inline void check_smear_tol(const Exec& exec) {
    const CohFDMTPlan base(small_config());
    for (const float tol : {0.5F, 2.0F}) {
        CAPTURE(tol);
        auto cfg      = small_config();
        cfg.smear_tol = tol;
        cfg.normalize = false;
        const CohFDMT search(cfg, exec);
        const auto& plan = search.get_plan();
        CHECK(plan.get_intra_channel_smear() <= tol);
        if (tol < 1.0F) {
            CHECK(plan.get_ndm_coh() > base.get_ndm_coh());
        } else {
            CHECK(plan.get_ndm_coh() < base.get_ndm_coh());
        }
        const auto& coh = plan.get_dm_grid_coh();
        const double dm = coh[coh.size() / 2] + (0.4 * plan.get_dm_step_coh());
        check_recovers(search, dm, 120.0, 0.0F, 100.0F);
    }
}

// --- Skewed input (CohFDMTConfig::skewed_input) ---

// Skewed search with one subband per group: input group i holds subband i
// (input order) read from p + get_subband_read_offsets()[i].
inline std::vector<float> run_skewed(const CohFDMT& search,
                                     const std::vector<ComplexType>& v,
                                     SizeType nsamps_total,
                                     SizeType p,
                                     float scale) {
    const auto& plan = search.get_plan();
    const auto& off  = plan.get_subband_read_offsets();
    const auto nsub  = plan.get_nsub();
    REQUIRE(plan.get_subband_groups() == std::vector<SizeType>(nsub, 1));
    std::vector<std::vector<uint8_t>> bytes;
    bytes.reserve(nsub);
    for (SizeType i = 0; i < nsub; ++i) {
        bytes.push_back(utils::pack_baseband(
            v, nsub, nsamps_total, plan.get_format(), scale, i, 1, p + off[i],
            plan.get_block_nsamps()));
    }
    const std::vector<std::span<const uint8_t>> groups(bytes.begin(),
                                                       bytes.end());
    std::vector<float> dmt(search.get_dmt_size());
    search.execute<uint8_t>(std::span<const std::span<const uint8_t>>(groups),
                            dmt);
    return dmt;
}

// Bound on max |skewed - unskewed| / max |unskewed| at equal arrival times.
// The offsets move every subband's FFT block grid by a different amount, so
// the channel filter's truncation at the FFT block edges (filter_leakage)
// differs between the two runs: measured 4.9e-5 here on CPU and GPU, while
// the same unskewed engine on a grid shifted by 37 samples gives 2.0e-5.
inline constexpr double kSkewTol = 1.0E-4;

// Skewed and unskewed searches give the same output at the same arrival
// times: noise plus a pulse, unnormalised, every row and sample of the
// skewed block against one long unskewed block. With dm_min = 0 the
// offsets are 0 and the two are bit for bit equal.
inline void check_skewed_equivalence(const Exec& exec,
                                     SizeType dt_step,
                                     bool descending,
                                     float dm_min) {
    CAPTURE(dt_step, descending, dm_min);
    auto cfg              = small_config();
    cfg.dm_min            = dm_min;
    cfg.dm_max            = dm_min + 1.0F;
    cfg.normalize         = false;
    cfg.dt_step           = dt_step;
    cfg.format.descending = descending;
    cfg.subband_groups    = std::vector<SizeType>(cfg.nsub, 1);
    auto skew_cfg         = cfg;
    skew_cfg.skewed_input = true;
    const CohFDMT skewed(skew_cfg, exec);
    const auto& ps = skewed.get_plan();
    const CohFDMTPlan pu0(cfg);
    REQUIRE(ps.get_ndm_coh() > 1);
    REQUIRE(ps.get_dm_grid_final() == pu0.get_dm_grid_final());
    const auto n_p  = ps.get_n_p();
    const auto& off = ps.get_subband_read_offsets();
    // Earliest-read subband: the top of the band.
    CHECK(off[descending ? 0 : cfg.nsub - 1] == 0);
    for (SizeType i = 0; i < cfg.nsub; ++i) {
        CHECK(off[i] % n_p == 0);
        if (dm_min == 0.0F) {
            CHECK(off[i] == 0);
        }
    }

    // Skewed block read at p; its output sample 0 is unskewed sample joff.
    const auto diff = std::llround(
        (ps.get_output_time_offset() - pu0.get_output_time_offset()) /
        ps.get_tbin());
    REQUIRE(diff % static_cast<long long>(n_p) == 0);
    const auto p    = static_cast<SizeType>(std::max(0LL, -diff));
    const auto joff = static_cast<SizeType>((static_cast<long long>(p) + diff) /
                                            static_cast<long long>(n_p));
    const auto nout = ps.get_output_nsamps();
    const auto nb =
        (joff + nout + pu0.get_output_nsamps() - 1) / pu0.get_output_nsamps();
    auto big_cfg           = cfg;
    big_cfg.subband_groups = {}; // one input buffer (grouping is invisible)
    big_cfg.block_nsamps =
        pu0.get_block_nsamps() + ((nb - 1) * pu0.get_stride_nsamps());
    const CohFDMT unskewed(big_cfg, exec);
    const auto& pu = unskewed.get_plan();
    REQUIRE(pu.get_output_nsamps() >= joff + nout);
    const auto max_off = *std::ranges::max_element(off);
    const auto total =
        std::max(pu.get_block_nsamps(), p + max_off + ps.get_block_nsamps());

    const SizeType mid = nout / 2;
    const double dm    = ps.get_dm_grid_coh()[1];
    const double t_ref =
        (static_cast<double>(p) * ps.get_tbin()) + ps.get_output_time_offset() +
        (static_cast<double>(mid) * static_cast<double>(ps.get_tsamp()));
    const utils::BasebandPulse pulse{.dm = dm,
                                     .t_arrival =
                                         t_ref - disp(dm, ps.get_f_ref()),
                                     .fluence = 1e5};
    const auto v =
        utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, total,
                                 std::span(&pulse, 1), 8.0F, 3, 1);
    const auto got  = run_skewed(skewed, v, total, p, 1.0F);
    const auto want = run(unskewed, v, total, 0, 1.0F);
    const auto ndm  = ps.get_ndm();
    const auto nu   = pu.get_output_nsamps();
    double worst    = 0.0;
    double peak     = 0.0;
    bool equal      = true;
    for (SizeType r = 0; r < ndm; ++r) {
        for (SizeType j = 0; j < nout; ++j) {
            const float a = got[(r * nout) + j];
            const float b = want[(r * nu) + joff + j];
            equal         = equal && a == b;
            worst = std::max(worst, std::abs(static_cast<double>(a - b)));
            peak  = std::max(peak, std::abs(static_cast<double>(b)));
        }
    }
    INFO("joff " << joff << " p " << p
                 << " max |skewed - unskewed| / max = " << worst / peak);
    if (dm_min == 0.0F) {
        CHECK(equal);
    } else {
        CHECK(worst <= kSkewTol * peak);
    }
    // The pulse: its DM row, at the middle of the skewed block.
    const auto pk = find_peak(got, nout);
    CAPTURE(pk.row, pk.t);
    CHECK(std::abs(static_cast<double>(pk.row) -
                   static_cast<double>(nearest_row(ps, dm))) <= 1.0);
    CHECK(std::abs(static_cast<double>(pk.t) - static_cast<double>(mid)) <=
          1.0);
}

// High DM with skewed reads: 12 subbands of 2.9296875 MHz at 700 MHz, DM
// 500-505, n_p = 8. The unskewed block would hold the 0.43 s band sweep;
// skewed, the block covers the sweep of 5 pc/cc and the impulse is found at
// its DM and time.
inline void check_skewed_high_dm(const Exec& exec) {
    const CohFDMTConfig cfg{.f_center       = 700.0F,
                            .bw_sub         = 2.9296875F,
                            .nsub           = 12,
                            .t_p            = 8.0F / 2.9296875E6F,
                            .dm_min         = 500.0F,
                            .dm_max         = 505.0F,
                            .skewed_input   = true,
                            .format         = BasebandFormat{.order = "FTPRI"},
                            .subband_groups = std::vector<SizeType>(12, 1)};
    const CohFDMT search(cfg, exec);
    const auto& plan = search.get_plan();
    REQUIRE(plan.get_n_p() == 8);
    const auto& off  = plan.get_subband_read_offsets();
    const auto total = *std::ranges::max_element(off) + plan.get_block_nsamps();
    const auto nout  = plan.get_output_nsamps();
    CHECK(static_cast<double>(plan.get_stride_nsamps()) >=
          0.25 * static_cast<double>(plan.get_block_nsamps()));
    for (const double dm : {502.3, 500.05, 504.9}) {
        const double j0 = std::floor(static_cast<double>(nout) / 3.0) + 0.25;
        CAPTURE(dm, j0);
        const auto v           = pulse_stream(plan, total, dm, j0);
        const float sc         = scale_for(v);
        const auto dmt         = run_skewed(search, v, total, 0, sc);
        const auto pk          = find_peak(dmt, nout);
        const auto& dms        = plan.get_dm_grid_final();
        const double fine_step = std::abs(dms[1] - dms[0]);
        CAPTURE(pk.row, pk.t, dms[pk.row], fine_step);
        CHECK(std::abs(dms[pk.row] - dm) <= 1.5 * fine_step);
        CHECK(std::abs(static_cast<double>(pk.t) - j0) <= 1.0);
    }
}

// The automatic block meets min_useful_fraction, and max_memory_bytes
// bounds it: the plan shortens the block to fit, throws naming the bytes
// the floor needs when it cannot, and the engine throws when its own
// memory exceeds the budget.
inline void check_useful_floor_and_budget(const Exec& exec) {
    auto cfg = small_config();
    const CohFDMTPlan free_plan(cfg);
    CHECK(static_cast<double>(free_plan.get_stride_nsamps()) >=
          0.25 * static_cast<double>(free_plan.get_block_nsamps()));

    // A budget between the shortest block and the automatic one: the plan
    // shortens the block, and the engine fits.
    auto tight             = cfg;
    tight.max_memory_bytes = (free_plan.get_memory_estimate().total() / 10) * 7;
    tight.min_useful_fraction = 0.0F;
    const CohFDMTPlan short_plan(tight);
    CHECK(short_plan.get_block_nsamps() < free_plan.get_block_nsamps());
    CHECK(short_plan.get_memory_estimate().total() <= tight.max_memory_bytes);

    // The floor cannot be met within a budget below its block: throws with
    // the bytes it needs.
    auto floor_cfg                = cfg;
    floor_cfg.min_useful_fraction = 0.9F;
    const CohFDMTPlan floor_plan(floor_cfg);
    CHECK(static_cast<double>(floor_plan.get_stride_nsamps()) >=
          0.9 * static_cast<double>(floor_plan.get_block_nsamps()));
    floor_cfg.max_memory_bytes = free_plan.get_memory_estimate().total();
    try {
        const CohFDMTPlan p(floor_cfg);
        FAIL("expected std::invalid_argument");
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        CAPTURE(msg);
        CHECK(msg.find("min_useful_fraction") != std::string::npos);
        CHECK(msg.find("GiB") != std::string::npos);
        CHECK(msg.find("block_nsamps=" +
                       std::to_string(floor_plan.get_block_nsamps())) !=
              std::string::npos);
    }
    // An explicit block keeps its length under the floor.
    auto fixed             = floor_cfg;
    fixed.max_memory_bytes = 0;
    fixed.block_nsamps     = free_plan.get_block_nsamps();
    CHECK(CohFDMTPlan(fixed).get_block_nsamps() == fixed.block_nsamps);

    // The engine's own memory over the budget: the constructor and the
    // estimate throw.
    const auto usage      = CohFDMT::estimate_memory(cfg, exec);
    auto over             = cfg;
    over.block_nsamps     = free_plan.get_block_nsamps();
    over.max_memory_bytes = usage.total() - 1;
    CHECK_THROWS_AS(CohFDMT(over, exec), std::invalid_argument);
    CHECK_THROWS_AS(CohFDMT::estimate_memory(over, exec),
                    std::invalid_argument);
    over.max_memory_bytes = usage.total();
    CHECK(CohFDMT::estimate_memory(over, exec).total() == usage.total());

    // An automatic block (block_nsamps = 0) with max_memory_bytes just below
    // the default engine's memory shrinks to fit rather than throwing.
    auto auto_tight             = cfg;
    auto_tight.block_nsamps     = 0;
    auto_tight.max_memory_bytes = usage.total() - 1;
    const auto shrunk_est       = CohFDMT::estimate_memory(auto_tight, exec);
    const CohFDMT shrunk(auto_tight, exec);
    CHECK(shrunk.get_memory_usage().total() == shrunk_est.total());
    CHECK(shrunk.get_memory_usage().total() <= auto_tight.max_memory_bytes);
    CHECK(shrunk.get_block_nsamps() < free_plan.get_block_nsamps());
    CHECK(shrunk.get_plan().get_config().max_memory_bytes ==
          auto_tight.max_memory_bytes);

    // When the budget is below the engine's memory at the min_useful_fraction
    // floor, both constructor and estimate throw naming the floor.
    auto engine_floor                = cfg;
    engine_floor.min_useful_fraction = 0.9F;
    const auto ef_usage = CohFDMT::estimate_memory(engine_floor, exec);
    engine_floor.max_memory_bytes = ef_usage.total() - 1;
    try {
        const CohFDMT s(engine_floor, exec);
        FAIL("expected std::invalid_argument");
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        CAPTURE(msg);
        CHECK(msg.find("min_useful_fraction") != std::string::npos);
        CHECK(msg.find("GiB") != std::string::npos);
    }
    CHECK_THROWS_AS(CohFDMT::estimate_memory(engine_floor, exec),
                    std::invalid_argument);
}

} // namespace dmt::test::cfdmt
