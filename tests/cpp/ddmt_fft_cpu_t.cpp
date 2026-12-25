#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/common/plans.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/dm_utils.hpp"
#include "dmt/fft.hpp"
#include "dmt/nufft.hpp"

#include "ddmt_fft_estimate_cases.hpp"
#include "test_helpers.hpp"
#include "test_random.hpp"

namespace dmt {

using algorithms::DDMT;
using algorithms::DDMTFFT;
using algorithms::DDMTFFTMethod;
using algorithms::DDMTFFTOptions;

namespace {

constexpr float kFlo   = 1200.0F;
constexpr float kFhi   = 1600.0F;
constexpr float kTs    = 1.0E-3F;
constexpr SizeType kNc = 16;

std::vector<float> random_block(SizeType rows, SizeType nsamps, unsigned seed) {
    return dmt::test_random::normal<float>(rows * nsamps, seed);
}

double rel_max_err(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double diff = 0.0;
    double ref  = 0.0;
    for (SizeType i = 0; i < a.size(); ++i) {
        diff = std::max(diff, static_cast<double>(std::abs(a[i] - b[i])));
        ref  = std::max(ref, static_cast<double>(std::abs(b[i])));
    }
    return ref > 0.0 ? diff / ref : diff;
}

DDMTFFTOptions opts(DDMTFFTMethod m, SizeType guard = 16, double tol = 1e-6) {
    return DDMTFFTOptions{.method = m, .tolerance = tol, .guard = guard};
}

// Exact lag (samples) of channel c's centre behind the bottom band edge
// f_min for trial dm.
double lag_of(double dm, SizeType c, SizeType nchans) {
    const double df = (static_cast<double>(kFhi) - kFlo) / nchans;
    const double f  = kFlo + (df * (static_cast<double>(c) + 0.5));
    const double fr = kFlo;
    const double k  = kDispConst / kTs;
    return dm * k * ((1.0 / (fr * fr)) - (1.0 / (f * f)));
}

// Exact delay (samples) of trial dm in channel c, as DDMTFFT defines it:
// the plan's time offset minus the channel's lag behind f_min.
double tau_of(double dm, SizeType c, SizeType nchans, SizeType offset) {
    return static_cast<double>(offset) - lag_of(dm, c, nchans);
}

// Double-precision single-transform reference of one cold-start call: the
// combined row is [guard zeros | block], one length-N transform with N the
// engine's choice for a call that fits one transform.
std::vector<float> reference_single(const std::vector<float>& wf,
                                    SizeType nchans,
                                    SizeType nsamps,
                                    std::span<const float> dms,
                                    const DDMTFFT& eng) {
    const auto guard = eng.get_options().guard;
    const auto ctx   = eng.get_max_delay() + guard;
    const auto total = guard + nsamps;
    REQUIRE(total > ctx);
    const auto n_out = total - ctx;
    const auto n     = utils::next_fft_size(n_out + ctx);
    const auto nb    = (n / 2) + 1;
    using C          = std::complex<double>;
    std::vector<C> tw(n);
    for (SizeType m = 0; m < n; ++m) {
        const double a = -2.0 * std::numbers::pi * static_cast<double>(m) /
                         static_cast<double>(n);
        tw[m]          = C(std::cos(a), std::sin(a));
    }
    // X_c(k) = sum_t row(t) W^(t k)
    std::vector<C> spec(nchans * nb);
    for (SizeType c = 0; c < nchans; ++c) {
        for (SizeType k = 0; k < nb; ++k) {
            C acc{};
            for (SizeType t = 0; t < std::min(n, total); ++t) {
                const double v =
                    t < guard ? 0.0 : wf[(c * nsamps) + (t - guard)];
                acc += v * tw[(t * k) % n];
            }
            spec[(c * nb) + k] = acc;
        }
    }
    std::vector<float> out(dms.size() * n_out);
    std::vector<C> y(nb);
    for (SizeType d = 0; d < dms.size(); ++d) {
        std::fill(y.begin(), y.end(), C{});
        for (SizeType c = 0; c < nchans; ++c) {
            const double tau =
                tau_of(dms[d], c, nchans, eng.get_plan().get_time_offset());
            for (SizeType k = 0; k < nb; ++k) {
                const double ph = 2.0 * std::numbers::pi * tau *
                                  static_cast<double>(k) /
                                  static_cast<double>(n);
                y[k] += spec[(c * nb) + k] * C(std::cos(ph), std::sin(ph));
            }
        }
        // C2R: DC and Nyquist imaginary parts ignored.
        for (SizeType o = 0; o < n_out; ++o) {
            const auto t = guard + o;
            double v     = y[0].real();
            for (SizeType k = 1; k < nb; ++k) {
                const C e      = std::conj(tw[(t * k) % n]); // W^(-t k)
                const bool nyq = (2 * k == n);
                v += (nyq ? 1.0 : 2.0) *
                     (nyq ? (y[k].real() * e.real()) : (y[k] * e).real());
            }
            out[(d * n_out) + o] = static_cast<float>(v / n);
        }
    }
    return out;
}

} // namespace

TEST_CASE("DDMTFFT options, delays and streaming sizes",
          "[ddmt_fft_cpu][cpu]") {
    DDMTFFT lin(kFlo, kFhi, kNc, kTs, 40.0F, 0.5F, 0.0F, Exec::cpu(1));
    CHECK(lin.get_options().method == DDMTFFTMethod::kNUFFT);
    CHECK(lin.get_options().guard == 64);
    const auto offset =
        static_cast<SizeType>(std::ceil(lag_of(40.0, kNc - 1, kNc)));
    CHECK(lin.get_plan().get_time_offset() == offset);
    CHECK(lin.get_plan().get_f_ref() == kFlo);
    CHECK(lin.get_max_delay() == offset + 64);
    const auto d = lin.get_max_delay();
    CHECK(lin.get_output_nsamps(d + 10) == 10);
    CHECK(lin.get_output_nsamps(d) == 0);
    CHECK(lin.history_state_size() == 16 + (kNc * (d + 64)));
    const auto sug = lin.get_suggested_nsamps();
    CHECK(sug >= 4 * (d + 64));
    CHECK(utils::next_fft_size(sug + d + 64) == sug + d + 64);

    const std::vector<float> uneven = {0.0F, 1.0F, 3.0F, 7.0F};
    DDMTFFT ex(kFlo, kFhi, kNc, kTs, uneven, Exec::cpu(1));
    CHECK(ex.get_options().method == DDMTFFTMethod::kBrute);
    CHECK_THROWS_AS(DDMTFFT(kFlo, kFhi, kNc, kTs, uneven, Exec::cpu(1), 32, {},
                            1, opts(DDMTFFTMethod::kNUFFT)),
                    std::invalid_argument);
    CHECK_THROWS_AS(DDMTFFT(kFlo, kFhi, kNc, kTs, uneven, Exec::cpu(1), 32, {},
                            1, DDMTFFTOptions{.tolerance = 1.0}),
                    std::invalid_argument);
    // Non-finite input is rejected in every build type (Release uses
    // -ffast-math, which may fold NaN comparisons away).
    const std::vector<float> with_nan = {0.0F, std::nanf(""), 2.0F};
    CHECK_THROWS_AS(DDMTFFT(kFlo, kFhi, kNc, kTs, with_nan, Exec::cpu(1)),
                    std::invalid_argument);
    CHECK_THROWS_AS(DDMTFFT(kFlo, kFhi, kNc, kTs, uneven, Exec::cpu(1), 32, {},
                            1, DDMTFFTOptions{.tolerance = std::nan("")}),
                    std::invalid_argument);
    CHECK(algorithms::parse_ddmt_fft_method("nufft") == DDMTFFTMethod::kNUFFT);
    CHECK(algorithms::to_string(DDMTFFTMethod::kBrute) == "brute");
    CHECK_THROWS_AS(algorithms::parse_ddmt_fft_method("x"),
                    std::invalid_argument);

    // Wrong input size / cold save_history succeeds and restores cold state
    std::vector<float> wf(kNc * 100, 0.0F);
    std::vector<float> bad(3);
    CHECK_THROWS_AS(ex.execute(wf, bad), std::invalid_argument);
    std::vector<float> hist(ex.history_state_size());
    CHECK_NOTHROW(ex.save_history(hist));
    CHECK_NOTHROW(ex.load_history(hist));
    std::vector<float> zeros(ex.history_state_size(), 0.0F);
    CHECK_THROWS_AS(ex.load_history(zeros), std::invalid_argument);
}

TEST_CASE("DDMTFFT matches a double-precision reference",
          "[ddmt_fft_cpu][cpu]") {
    const SizeType nsamps = 300;
    const auto method = GENERATE(DDMTFFTMethod::kBrute, DDMTFFTMethod::kNUFFT);
    CAPTURE(algorithms::to_string(method));
    std::vector<float> dms;
    for (int i = 0; i < 40; ++i) {
        dms.push_back(0.37F * static_cast<float>(i)); // uniform, fractional
    }
    DDMTFFT eng(kFlo, kFhi, kNc, kTs, dms, Exec::cpu(), 32, {}, 1,
                opts(method, 16));
    auto wf          = random_block(kNc, nsamps, 11);
    const auto n_out = eng.get_output_nsamps(nsamps);
    std::vector<float> got(dms.size() * n_out);
    eng.execute(wf, got);
    const auto ref = reference_single(wf, kNc, nsamps, dms, eng);
    CHECK(rel_max_err(got, ref) < 1e-5);
}

TEST_CASE("DDMTFFT NUFFT tolerance and non-uniform brute force",
          "[ddmt_fft_cpu][cpu]") {
    const SizeType nsamps = 2000;
    auto wf               = random_block(kNc, nsamps, 3);
    DDMTFFT brute(kFlo, kFhi, kNc, kTs, 60.0F, 0.25F, 1.0F, Exec::cpu(), 32, {},
                  1, opts(DDMTFFTMethod::kBrute));
    const auto n_out = brute.get_output_nsamps(nsamps);
    const auto ndm   = brute.get_plan().get_dm_arr().size();
    std::vector<float> ref(ndm * n_out);
    brute.execute(wf, ref);
    for (const double tol : {1e-3, 1e-6}) {
        DDMTFFT nu(kFlo, kFhi, kNc, kTs, 60.0F, 0.25F, 1.0F, Exec::cpu(), 32,
                   {}, 1, opts(DDMTFFTMethod::kNUFFT, 16, tol));
        std::vector<float> got(ndm * n_out);
        nu.execute(wf, got);
        CAPTURE(tol);
        CHECK(rel_max_err(got, ref) < 10 * tol + 2e-6);
    }
    // A non-uniform (Levin) grid runs brute force and matches the reference.
    const plans::LevinConfig lev{
        .dm_start = 0.0F, .dm_end = 30.0F, .pulse_width = 2e-3F, .tol = 1.2F};
    DDMTFFT lv(kFlo, kFhi, kNc, kTs, lev, Exec::cpu(), 32, {}, 1,
               opts(DDMTFFTMethod::kAuto, 16));
    CHECK(lv.get_options().method == DDMTFFTMethod::kBrute);
    const auto lv_dms = lv.get_plan().get_dm_arr();
    std::vector<float> lv_out(lv_dms.size() * lv.get_output_nsamps(300));
    auto wf2 = random_block(kNc, 300, 5);
    lv.execute(wf2, lv_out);
    const auto lv_ref = reference_single(wf2, kNc, 300, lv_dms, lv);
    CHECK(rel_max_err(lv_out, lv_ref) < 1e-5);
}

TEST_CASE("Piecewise-uniform Levin grid", "[ddmt_fft_cpu][cpu]") {
    // L-band-like set-up whose Levin step grows 20x over the range.
    const float dm_end = 2000.0F;
    const float ts     = 6.4e-5F;
    const float width  = 1e-4F;
    const SizeType nc  = 1024;
    const auto levin   = utils::generate_levin_dm_grid(0.0F, dm_end, ts, width,
                                                       kFlo, kFhi, nc, 1.2F);
    const auto pw      = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, dm_end, ts, width, kFlo, kFhi, nc, 1.2F);
    REQUIRE(pw.size() >= levin.size());
    CHECK(pw.size() < 2 * levin.size());
    CHECK(pw.front() == levin.front());
    CHECK(pw.back() >= dm_end);
    CHECK(std::ranges::is_sorted(pw));
    // Never coarser than Levin: every step <= the Levin step at its start.
    for (SizeType i = 0; i + 1 < pw.size(); ++i) {
        const auto it = std::ranges::upper_bound(levin, pw[i]);
        if (it == levin.end() || it == levin.begin()) {
            continue;
        }
        const auto j = static_cast<SizeType>(it - levin.begin()) - 1;
        CHECK(pw[i + 1] - pw[i] <= (levin[j + 1] - levin[j]) * 1.0001F);
    }
    // DDMTFFT finds the uniform runs (one NUFFT each).
    const plans::LevinConfig cfg{.dm_start          = 0.0F,
                                 .dm_end            = dm_end,
                                 .pulse_width       = width,
                                 .tol               = 1.2F,
                                 .piecewise_uniform = true};
    DDMTFFT eng(kFlo, kFhi, nc, ts, cfg, Exec::cpu());
    CHECK(eng.get_plan().get_dm_arr().size() == pw.size());
    CHECK(eng.method_used() == "piecewise_nufft");
    const plans::LevinConfig plain{
        .dm_start = 0.0F, .dm_end = dm_end, .pulse_width = width, .tol = 1.2F};
    CHECK(plans::DDMTPlan(kFlo, kFhi, nc, ts, plain).get_dm_arr().size() ==
          levin.size());
}

TEST_CASE("DDMTFFT piecewise NUFFT matches brute force",
          "[ddmt_fft_cpu][cpu]") {
    // Two uniform runs (40 and 64 trials) around a few scattered trials,
    // which go to brute force.
    std::vector<float> dms;
    for (int i = 0; i < 40; ++i) {
        dms.push_back(0.5F * static_cast<float>(i));
    }
    for (const float v : {20.3F, 21.7F, 23.0F}) {
        dms.push_back(v);
    }
    for (int i = 0; i < 64; ++i) {
        dms.push_back(24.0F + (0.75F * static_cast<float>(i)));
    }
    const SizeType nsamps = 1500;
    auto wf               = random_block(kNc, nsamps, 17);
    DDMTFFT brute(kFlo, kFhi, kNc, kTs, dms, Exec::cpu(), 32, {}, 1,
                  opts(DDMTFFTMethod::kBrute));
    DDMTFFT mixed(kFlo, kFhi, kNc, kTs, dms, Exec::cpu(), 32, {}, 1,
                  opts(DDMTFFTMethod::kAuto));
    CHECK(brute.method_used() == "brute");
    CHECK(mixed.method_used() == "piecewise_nufft");
    CHECK(mixed.get_options().method == DDMTFFTMethod::kNUFFT);
    const auto n_out = brute.get_output_nsamps(nsamps);
    std::vector<float> ref(dms.size() * n_out);
    std::vector<float> got(dms.size() * n_out);
    brute.execute(wf, ref);
    mixed.execute(wf, got);
    CHECK(rel_max_err(got, ref) < 1e-5);
    // Second (warm) call too.
    auto wf2 = random_block(kNc, nsamps, 18);
    std::vector<float> ref2(dms.size() * brute.get_output_nsamps(nsamps));
    std::vector<float> got2(ref2.size());
    brute.execute(wf2, ref2);
    mixed.execute(wf2, got2);
    CHECK(rel_max_err(got2, ref2) < 1e-5);
    // A linear grid is one run.
    DDMTFFT lin(kFlo, kFhi, kNc, kTs, 40.0F, 0.5F, 0.0F, Exec::cpu(1));
    CHECK(lin.method_used() == "nufft");
}

TEST_CASE("DDMTFFT streaming converges to one long call as the guard grows",
          "[ddmt_fft_cpu][cpu]") {
    const SizeType nblk = 4;
    const SizeType blk  = 1500;
    auto wf             = random_block(kNc, nblk * blk, 21);
    double err_prev     = 1e9;
    for (const SizeType guard : {8, 64, 512}) {
        DDMTFFT one(kFlo, kFhi, kNc, kTs, 30.0F, 1.0F, 0.0F, Exec::cpu(), 32,
                    {}, 1, opts(DDMTFFTMethod::kBrute, guard));
        DDMTFFT str(kFlo, kFhi, kNc, kTs, 30.0F, 1.0F, 0.0F, Exec::cpu(), 32,
                    {}, 1, opts(DDMTFFTMethod::kBrute, guard));
        const auto ndm = one.get_plan().get_dm_arr().size();
        const auto n1  = one.get_output_nsamps(nblk * blk);
        std::vector<float> full(ndm * n1);
        one.execute(wf, full);

        std::vector<float> joined(ndm * n1, 0.0F);
        SizeType o = 0;
        for (SizeType b = 0; b < nblk; ++b) {
            std::vector<float> part(kNc * blk);
            for (SizeType c = 0; c < kNc; ++c) {
                std::copy_n(
                    wf.begin() + static_cast<std::ptrdiff_t>((c * nblk * blk) +
                                                             (b * blk)),
                    blk, part.begin() + static_cast<std::ptrdiff_t>(c * blk));
            }
            const auto nb = str.get_output_nsamps(blk);
            std::vector<float> out(ndm * nb);
            str.execute(part, out);
            for (SizeType d = 0; d < ndm; ++d) {
                std::copy_n(
                    out.begin() + static_cast<std::ptrdiff_t>(d * nb), nb,
                    joined.begin() + static_cast<std::ptrdiff_t>((d * n1) + o));
            }
            o += nb;
        }
        REQUIRE(o == n1);
        const double err = rel_max_err(joined, full);
        CAPTURE(guard, err);
        CHECK(err < err_prev);
        err_prev = err;
    }
    CHECK(err_prev < 0.02);
}

TEST_CASE("DDMTFFT packed, time-major, kill mask, beams and history",
          "[ddmt_fft_cpu][cpu]") {
    const SizeType nsamps = 800;
    const auto method = GENERATE(DDMTFFTMethod::kBrute, DDMTFFTMethod::kNUFFT);
    CAPTURE(algorithms::to_string(method));
    const auto packed =
        dmt::test_random::uniform_int<uint8_t>(kNc * nsamps, 9, 0, 255);
    std::vector<float> asfloat(packed.begin(), packed.end());

    SECTION("packed == float") {
        DDMTFFT p8(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), 8, {},
                   1, opts(method));
        DDMTFFT pf(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), 32, {},
                   1, opts(method));
        const auto n =
            p8.get_plan().get_dm_arr().size() * p8.get_output_nsamps(nsamps);
        std::vector<float> a(n);
        std::vector<float> b(n);
        p8.execute(packed, nsamps, a);
        pf.execute(asfloat, b);
        test::require_exact(a, b);

        // time-major (nsamps, nchans) of the same data
        std::vector<uint8_t> tm(nsamps * kNc);
        for (SizeType c = 0; c < kNc; ++c) {
            for (SizeType s = 0; s < nsamps; ++s) {
                tm[(s * kNc) + c] = packed[(c * nsamps) + s];
            }
        }
        DDMTFFT t8(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), 8, {},
                   1, opts(method));
        std::vector<float> c(n);
        t8.execute_time_major(tm, nsamps, c);
        test::require_exact(c, a);
        CHECK_THROWS_AS(pf.execute(packed, nsamps, a), std::invalid_argument);
        CHECK_THROWS_AS(p8.execute(asfloat, b), std::invalid_argument);
    }

    SECTION("kill mask == zeroed channels") {
        std::vector<uint8_t> mask(kNc, 1);
        mask[3]  = 0;
        mask[10] = 0;
        DDMTFFT masked(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), 32,
                       mask, 1, opts(method));
        DDMTFFT plain(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), 32,
                      {}, 1, opts(method));
        auto zeroed = asfloat;
        for (const SizeType c : {3U, 10U}) {
            std::fill_n(zeroed.begin() +
                            static_cast<std::ptrdiff_t>(c * nsamps),
                        nsamps, 0.0F);
        }
        const auto n = masked.get_plan().get_dm_arr().size() *
                       masked.get_output_nsamps(nsamps);
        std::vector<float> a(n);
        std::vector<float> b(n);
        masked.execute(asfloat, a);
        plain.execute(zeroed, b);
        CHECK(rel_max_err(a, b) < 1e-5);
    }

    SECTION("beams == independent engines") {
        const SizeType nbeams = 3;
        DDMTFFT multi(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), 32,
                      {}, nbeams, opts(method));
        const auto ndm  = multi.get_plan().get_dm_arr().size();
        const auto nout = multi.get_output_nsamps(nsamps);
        auto wf         = random_block(nbeams * kNc, nsamps, 77);
        std::vector<float> all(nbeams * ndm * nout);
        multi.execute(wf, all);
        for (SizeType b = 0; b < nbeams; ++b) {
            DDMTFFT single(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F,
                           Exec::cpu(1), 32, {}, 1, opts(method));
            std::vector<float> one(ndm * nout);
            single.execute(std::span<const float>(wf).subspan(b * kNc * nsamps,
                                                              kNc * nsamps),
                           one);
            test::require_exact(
                std::vector<float>(
                    all.begin() + static_cast<std::ptrdiff_t>(b * ndm * nout),
                    all.begin() +
                        static_cast<std::ptrdiff_t>((b + 1) * ndm * nout)),
                one);
        }
    }

    SECTION("save/load history resumes the stream") {
        DDMTFFT a(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(1), 32, {},
                  1, opts(method));
        DDMTFFT b(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), 32, {},
                  1, opts(method));
        const auto ndm = a.get_plan().get_dm_arr().size();
        for (unsigned blk = 0; blk < 2; ++blk) {
            auto wf = random_block(kNc, nsamps, 100 + blk);
            std::vector<float> o(ndm * a.get_output_nsamps(nsamps));
            a.execute(wf, o);
        }
        std::vector<float> hist(a.history_state_size());
        a.save_history(hist);
        b.load_history(hist);
        auto wf = random_block(kNc, nsamps, 102);
        CHECK(a.get_output_nsamps(nsamps) == nsamps);
        std::vector<float> oa(ndm * nsamps);
        std::vector<float> ob(ndm * nsamps);
        a.execute(wf, oa);
        b.execute(wf, ob);
        test::require_exact(oa, ob);
        a.reset_history();
        CHECK(a.get_output_nsamps(nsamps) == nsamps - a.get_max_delay());
    }
}

// A pulse dispersed with exact (fractional) delays: DDMTFFT's phase-ramp
// shifts realign it, DDMT's rounded delays smear it by up to half a sample
// per channel.
TEST_CASE("DDMTFFT packed low-bit streams match float", "[ddmt_fft_cpu][cpu]") {
    // Odd block sizes put every sub-byte sample offset at a block start.
    const SizeType nbits = GENERATE(1, 2, 4, 8, 16);
    CAPTURE(nbits);
    const std::vector<SizeType> blocks = {301, 157, 211};
    DDMTFFT pk(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), nbits, {},
               1, opts(DDMTFFTMethod::kAuto));
    DDMTFFT fl(kFlo, kFhi, kNc, kTs, 20.0F, 0.5F, 0.0F, Exec::cpu(), 32, {}, 1,
               opts(DDMTFFTMethod::kAuto));
    const auto vmax = static_cast<int>(bit_pack_utils::max_sample_value(nbits));
    uint64_t seed   = 21;
    const auto ndm  = pk.get_plan().get_dm_arr().size();
    for (const auto ns : blocks) {
        const auto rb = bit_pack_utils::packed_row_bytes(ns, nbits);
        std::vector<uint8_t> packed(kNc * rb, 0);
        std::vector<float> asfloat(kNc * ns);
        const auto vals =
            dmt::test_random::uniform_int<uint32_t>(kNc * ns, seed++, 0, vmax);
        for (SizeType c = 0; c < kNc; ++c) {
            for (SizeType t = 0; t < ns; ++t) {
                const auto v          = vals[(c * ns) + t];
                asfloat[(c * ns) + t] = static_cast<float>(v);
                uint8_t* row          = packed.data() + (c * rb);
                switch (nbits) {
                case 1:
                    bit_pack_utils::write_packed_sample<1>(row, t, v);
                    break;
                case 2:
                    bit_pack_utils::write_packed_sample<2>(row, t, v);
                    break;
                case 4:
                    bit_pack_utils::write_packed_sample<4>(row, t, v);
                    break;
                case 8:
                    bit_pack_utils::write_packed_sample<8>(row, t, v);
                    break;
                default:
                    bit_pack_utils::write_packed_sample<16>(row, t, v);
                    break;
                }
            }
        }
        const auto n = ndm * pk.get_output_nsamps(ns);
        std::vector<float> a(n);
        std::vector<float> b(n);
        pk.execute(packed, ns, a);
        fl.execute(asfloat, b);
        test::require_exact(a, b);
    }
}

TEST_CASE("DDMTFFT recovers fractional-delay pulses better than DDMT",
          "[ddmt_fft_cpu][cpu]") {
    const SizeType nchans = 64;
    const SizeType nsamps = 1024;
    const double dm_true  = 17.3;
    const double t0       = 300.3;
    const double width    = 1.0; // samples (Gaussian sigma; ~band-limited)
    // f_min arrival at t_ref; channel c arrives its lag earlier.
    const double t_ref = t0 + lag_of(dm_true, nchans - 1, nchans);
    std::vector<float> wf(nchans * nsamps, 0.0F);
    for (SizeType c = 0; c < nchans; ++c) {
        const double tc = t_ref - lag_of(dm_true, c, nchans);
        for (SizeType t = 0; t < nsamps; ++t) {
            const double z       = (static_cast<double>(t) - tc) / width;
            wf[(c * nsamps) + t] = static_cast<float>(std::exp(-0.5 * z * z));
        }
    }
    const std::vector<float> dms = {static_cast<float>(dm_true)};
    DDMTFFT fdd(kFlo, kFhi, nchans, kTs, dms, Exec::cpu(), 32, {}, 1,
                opts(DDMTFFTMethod::kBrute, 32));
    DDMT ddmt(kFlo, kFhi, nchans, kTs, dms, Exec::cpu());
    std::vector<float> a(fdd.get_output_nsamps(nsamps));
    std::vector<float> b(ddmt.get_output_nsamps(nsamps));
    fdd.execute(wf, a);
    ddmt.execute(wf, b);
    const float pa = *std::ranges::max_element(a);
    const float pb = *std::ranges::max_element(b);
    // Ideal: every channel adds its sampled Gaussian peak at the same time.
    const double ideal = static_cast<double>(nchans) *
                         std::exp(-0.5 * std::pow(0.3 / width, 2.0));
    CAPTURE(pa, pb, ideal);
    CHECK(pa > pb);
    CHECK(pa > 0.97 * ideal);
    // Both engines put the peak at f_min arrival minus the shared offset.
    const auto offset = static_cast<double>(fdd.get_plan().get_time_offset());
    CHECK(offset == static_cast<double>(ddmt.get_plan().get_time_offset()));
    const auto peak_a = std::ranges::max_element(a) - a.begin();
    const auto peak_b = std::ranges::max_element(b) - b.begin();
    CHECK(std::abs(static_cast<double>(peak_a) - (t_ref - offset)) <= 0.5);
    CHECK(std::abs(static_cast<double>(peak_b) - (t_ref - offset)) <= 1.0);
}

TEST_CASE("DDMTFFT honours the plan's reference frequency",
          "[ddmt_fft_cpu][cpu]") {
    const SizeType nchans = 64;
    const SizeType nsamps = 2048;
    const double dm_true  = 17.3;
    const double s_ref    = 900.4; // f_ref arrival, samples
    const double df       = (static_cast<double>(kFhi) - kFlo) / nchans;
    const double k        = kDispConst / kTs;
    for (const float f_ref : {kFlo, kFhi}) {
        CAPTURE(f_ref);
        const double fr      = f_ref;
        const double inv_ref = 1.0 / (fr * fr);
        std::vector<float> wf(nchans * nsamps, 0.0F);
        for (SizeType c = 0; c < nchans; ++c) {
            const double f = kFlo + (df * (static_cast<double>(c) + 0.5));
            const double tc =
                s_ref + (dm_true * k * ((1.0 / (f * f)) - inv_ref));
            for (SizeType t = 0; t < nsamps; ++t) {
                const double z = static_cast<double>(t) - tc;
                wf[(c * nsamps) + t] =
                    static_cast<float>(std::exp(-0.5 * z * z));
            }
        }
        const std::vector<float> dms = {static_cast<float>(dm_true)};
        DDMTFFT fdd(kFlo, kFhi, nchans, kTs, dms, Exec::cpu(), 32, {}, 1,
                    opts(DDMTFFTMethod::kBrute, 32), f_ref);
        CHECK(fdd.get_plan().get_f_ref() == f_ref);
        std::vector<float> a(fdd.get_output_nsamps(nsamps));
        fdd.execute(wf, a);
        const auto offset =
            static_cast<double>(fdd.get_plan().get_time_offset());
        const auto peak = std::ranges::max_element(a) - a.begin();
        CHECK(std::abs(static_cast<double>(peak) - (s_ref - offset)) <= 0.5);
        CHECK(*std::ranges::max_element(a) >
              0.97 * nchans * std::exp(-0.5 * 0.4 * 0.4));
    }
}

TEST_CASE("NUFFT type 1 matches the direct sum", "[ddmt_fft_cpu][cpu]") {
    const SizeType m  = GENERATE(1, 7, 64, 513);
    const double tol  = GENERATE(1e-3, 1e-6);
    const SizeType np = 300;
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> ux(-3.0, 3.0);
    std::normal_distribution<float> ua(0.0F, 1.0F);
    std::vector<double> x(np);
    std::vector<ComplexType> a(np);
    double l1 = 0.0;
    for (SizeType j = 0; j < np; ++j) {
        x[j] = ux(rng);
        a[j] = ComplexType(ua(rng), ua(rng));
        l1 += std::abs(std::complex<double>(a[j]));
    }
    nufft::Type1Plan plan(m, tol);
    std::vector<ComplexType> f(m);
    utils::FFTVector<ComplexType> scratch;
    // Locate and centre the points as the engine does.
    std::vector<std::int32_t> l0(np);
    std::vector<float> u(np);
    std::vector<float> ar(np);
    std::vector<float> ai(np);
    for (SizeType j = 0; j < np; ++j) {
        nufft::locate(x[j], plan.locator(), l0[j], u[j]);
        const double ph =
            2.0 * std::numbers::pi * static_cast<double>(plan.half()) * x[j];
        const auto centred = std::complex<double>(a[j]) *
                             std::complex<double>(std::cos(ph), std::sin(ph));
        ar[j]              = static_cast<float>(centred.real());
        ai[j]              = static_cast<float>(centred.imag());
    }
    plan.execute_points(l0, u, ar, ai, f, scratch);
    double worst = 0.0;
    for (SizeType d = 0; d < m; ++d) {
        std::complex<double> ref{};
        for (SizeType j = 0; j < np; ++j) {
            const double ph =
                2.0 * std::numbers::pi * static_cast<double>(d) * x[j];
            ref += std::complex<double>(a[j]) *
                   std::complex<double>(std::cos(ph), std::sin(ph));
        }
        worst =
            std::max(worst, std::abs(std::complex<double>(f[d]) - ref) / l1);
    }
    CAPTURE(m, tol, worst);
    CHECK(worst < 3 * tol + 1e-6);
}

TEST_CASE("DDMTFFT estimate_memory equals a warm stream (cpu)",
          "[ddmt_fft_cpu][cpu][budget]") {
    for (const auto& c : ddmt_fft_estimate::cases()) {
        ddmt_fft_estimate::check_host(c, Exec::cpu());
    }
    ddmt_fft_estimate::check_call_lengths(Exec::cpu());
    // The estimate allocates nothing: a history of over 2 TB (2^30 beams) is
    // sized, never allocated (an allocation would throw). Estimate only, as
    // ASan aborts on allocations that large instead of throwing.
    const auto big = ddmt_fft_estimate::many_beams(SizeType{1} << 30);
    const auto e   = DDMTFFT::estimate_memory(big.plan, big.nsamps, Exec::cpu(),
                                              big.nbeams, big.options);
    CHECK(e.usage.history > (SizeType{1} << 41));
    CHECK(e.time_major_staging == 0);
    CHECK(e.host_staging == 0);
}

TEST_CASE("DDMTFFT geometry cache evicts one LRU entry (cpu)",
          "[ddmt_fft_cpu][cpu]") {
    const SizeType nchans = 32;
    const auto dms        = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, 40.0F, 0.001F, 0.001F, 1100.0F, 1500.0F, nchans, 1.1F);
    const plans::DDMTPlan plan(1100.0F, 1500.0F, nchans, 0.001F, dms);
    DDMTFFT eng(plan, Exec::cpu());
    const SizeType ndm = dms.size();
    // Five distinct block lengths producing five distinct FFT lengths.
    const std::array<SizeType, 5> lens{256, 320, 384, 512, 640};
    for (int k = 0; k < 2; ++k) {
        const SizeType n = lens[0];
        const std::vector<float> wf(nchans * n, 1.0F);
        std::vector<float> out(ndm * eng.get_output_nsamps(n));
        eng.execute(wf, out);
    }
    for (const SizeType n : lens) {
        const std::vector<float> wf(nchans * n, 1.0F);
        std::vector<float> out(ndm * eng.get_output_nsamps(n));
        eng.execute(wf, out);
    }
    const auto after_five = eng.get_memory_usage();
    // Re-running the three recently used lengths keeps them cached (no growth)
    // and produces accurate outputs.
    for (const SizeType n : {lens[1], lens[2], lens[3]}) {
        const std::vector<float> wf(nchans * n, 1.0F);
        std::vector<float> out(ndm * eng.get_output_nsamps(n));
        eng.execute(wf, out);
        CHECK(eng.get_memory_usage().transform == after_five.transform);
        CHECK(eng.get_memory_usage().total() == after_five.total());
        float max_err = 0.0F;
        for (const float v : out) {
            max_err =
                std::max(max_err, std::abs(v - static_cast<float>(nchans)));
        }
        CHECK(max_err < 5e-3F);
    }
}

TEST_CASE("DDMTFFT does not collapse fine high-DM non-uniform grids or mutate "
          "brute DMs",
          "[ddmt_fft_cpu][cpu]") {
    // Alternating steps 0.001 / 0.002 at DM=1000 (FD-05): float32 ULP at 1000
    // is ~1.19e-4, so 8*eps*1000 = 9.54e-4 previously swallowed the
    // alternation.
    std::vector<float> dms;
    double cur = 1000.0;
    for (SizeType i = 0; i < 64; ++i) {
        dms.push_back(static_cast<float>(cur));
        cur += (i % 2 == 0) ? 0.001 : 0.002;
    }
    const plans::DDMTPlan plan(1100.0F, 1500.0F, 16, 0.001F, dms);
    const DDMTFFT auto_eng(plan, Exec::cpu());
    CHECK(auto_eng.method_used() == "brute");
    const auto final_auto = auto_eng.get_dm_grid_final();
    REQUIRE(final_auto.size() == dms.size());
    for (SizeType i = 0; i < dms.size(); ++i) {
        CHECK(final_auto[i] == static_cast<double>(dms[i]));
    }

    // Explicit kBrute on a uniform grid also preserves exact requested DMs.
    const plans::DDMTPlan uplan(1100.0F, 1500.0F, 16, 0.001F, 10.0F, 0.1F,
                                0.0F);
    const DDMTFFT brute_eng(uplan, Exec::cpu(), 1,
                            algorithms::DDMTFFTOptions{
                                .method = algorithms::DDMTFFTMethod::kBrute});
    CHECK(brute_eng.method_used() == "brute");
    const auto final_brute = brute_eng.get_dm_grid_final();
    const auto& req        = uplan.get_dm_arr();
    REQUIRE(final_brute.size() == req.size());
    for (SizeType i = 0; i < req.size(); ++i) {
        CHECK(final_brute[i] == static_cast<double>(req[i]));
    }

    // NUFFT exposes the snapped uniform arithmetic progression.
    const DDMTFFT nufft_eng(uplan, Exec::cpu(), 1,
                            algorithms::DDMTFFTOptions{
                                .method = algorithms::DDMTFFTMethod::kNUFFT});
    CHECK(nufft_eng.method_used() == "nufft");
    const auto final_nufft = nufft_eng.get_dm_grid_final();
    REQUIRE(final_nufft.size() == req.size());
    const double step = (final_nufft.back() - final_nufft.front()) /
                        static_cast<double>(final_nufft.size() - 1);
    for (SizeType i = 0; i < final_nufft.size(); ++i) {
        CHECK(final_nufft[i] == Catch::Approx(final_nufft.front() +
                                              (step * static_cast<double>(i)))
                                    .margin(1e-12));
    }
}

TEST_CASE("DDMTFFT DelayModel offset never goes negative when guard == 0",
          "[ddmt_fft_cpu][cpu]") {
    // f_ref = f_min makes top-channel delays negative; guard == 0 exercises
    // the exact double-precision offset bound (FD-10).
    const plans::DDMTPlan plan(704.0F, 4032.0F, 333, 64e-6F, 50.0F, 5.0F, 0.0F,
                               32, {}, /*f_ref=*/704.0F);
    DDMTFFT eng(plan, Exec::cpu(), 1, algorithms::DDMTFFTOptions{.guard = 0});
    const SizeType ns = eng.get_max_delay() + 64;
    const std::vector<float> wf(333 * ns, 1.0F);
    std::vector<float> out(plan.get_dm_arr().size() *
                           eng.get_output_nsamps(ns));
    CHECK_NOTHROW(eng.execute(wf, out));
    for (const float v : out) {
        // Cold-start 0->1 step with guard == 0 has tiny Gibbs ringing (~0.02),
        // but must not wrap circularly.
        CHECK(v == Catch::Approx(333.0F).margin(0.1F));
    }
    // Second block is warm: still zero circular wrap at guard == 0.
    std::vector<float> out2(plan.get_dm_arr().size() *
                            eng.get_output_nsamps(ns));
    CHECK_NOTHROW(eng.execute(wf, out2));
    for (const float v : out2) {
        CHECK(v == Catch::Approx(333.0F).margin(0.1F));
    }
}

TEST_CASE("DDMTFFT DelayModel backward scan keeps longest valid uniform prefix",
          "[ddmt_fft_cpu][cpu]") {
    // Non-monotonic endpoint-line tolerance jitter: j=8 fails at i=5 and
    // j=4 fails at i=2, while j=7 (count=8) fits all 8 points within 1e-3*step.
    // Binary search discards [5..7] after failing at mid=4 (returning count=2),
    // whereas the backward scan finds the true longest valid prefix (count=8).
    const std::vector<float> dms{0.0F,    1.0F,    2.0014F, 3.0006F, 4.0004F,
                                 5.0004F, 6.0014F, 7.0016F, 8.0028F};
    const plans::DDMTPlan plan(1100.0F, 1500.0F, 16, 0.001F, dms);
    const algorithms::ddmt_fft::DelayModel model(plan, 16);
    REQUIRE(!model.runs.empty());
    CHECK(model.runs.front().begin == 0);
    CHECK(model.runs.front().count == 8);
}

TEST_CASE("next_fft_size is monotone, idempotent and promotes near 5-smooth",
          "[ddmt_fft_cpu][cpu]") {
    SizeType prev = 0;
    for (SizeType n = 1; n <= 4096; ++n) {
        const SizeType m = utils::next_fft_size(n);
        REQUIRE(m >= n);
        REQUIRE(m >= prev);
        REQUIRE(utils::next_fft_size(m) == m);
        prev = m;
    }
    CHECK(utils::next_fft_size(47040) == 48000);
    CHECK(utils::next_fft_size(54880) == 55296);
    CHECK(utils::next_fft_size(286720) == 288000);
    CHECK(utils::next_fft_size(55296) == 55296);
    CHECK(utils::next_fft_size(80000) == 80000);
}

TEST_CASE("DDMTFFT all-killed channels, 64B history validation and budget "
          "sweep (cpu)",
          "[ddmt_fft_cpu][cpu][budget]") {
    // All channels killed (m_nact == 0): zero output, valid history round-trip.
    {
        const std::vector<uint8_t> kill(16, 0);
        const plans::DDMTPlan plan(1100.0F, 1500.0F, 16, 0.001F, 20.0F, 2.0F,
                                   0.0F, 32, kill);
        DDMTFFT eng(plan, Exec::cpu());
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
        const DDMTFFT eng(plan, Exec::cpu());
        CHECK(eng.get_options().method == DDMTFFTMethod::kBrute);
        CHECK(eng.method_used() == "brute");
        CHECK(eng.get_dm_grid_final() ==
              std::vector<double>(dms.begin(), dms.end()));
    }

    // Validated 64B header: cold save, partial save, bad-hash rejection,
    // killed-channel zeroing.
    {
        std::vector<uint8_t> kill(16, 1);
        kill[3] = 0;
        const plans::DDMTPlan plan(1100.0F, 1500.0F, 16, 0.001F, 40.0F, 1.0F,
                                   0.0F, 32, kill);
        DDMTFFT eng(plan, Exec::cpu());
        std::vector<float> cold_h(eng.history_state_size());
        CHECK_NOTHROW(eng.save_history(cold_h));
        std::vector<float> bad_h = cold_h;
        bad_h[0] += 1.0F; // corrupt magic/header
        CHECK_THROWS_AS(eng.load_history(bad_h), std::invalid_argument);
        // Feed a partial block (< max_delay) and round-trip into a fresh
        // engine.
        const SizeType ns = 32;
        std::vector<float> wf(16 * ns, 2.5F);
        std::vector<float> out(plan.get_dm_arr().size() *
                               eng.get_output_nsamps(ns));
        eng.execute(wf, out);
        std::vector<float> part_h(eng.history_state_size());
        eng.save_history(part_h);
        // Killed channel 3 must be zeroed in saved payload.
        const SizeType ctx = eng.get_max_delay() + eng.get_options().guard;
        for (SizeType i = 0; i < ctx; ++i) {
            CHECK(part_h[16 + (3 * ctx) + i] == 0.0F);
        }
        DDMTFFT eng2(plan, Exec::cpu());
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

    // Hole-free budget sweep, min - 1 throws MemoryBudgetError, and channel
    // slab accuracy matches unconstrained transform.
    {
        const plans::DDMTPlan plan(1200.0F, 1500.0F, 256, 0.001F, 60.0F, 0.25F,
                                   0.0F);
        const SizeType ns = 1024;
        const auto emin =
            DDMTFFT::estimate_minimum_memory(plan, ns, Exec::cpu(1));
        algorithms::DDMTFFTOptions unlim_opts{};
        unlim_opts.max_memory_bytes = 0;
        const auto eunlim =
            DDMTFFT::estimate_memory(plan, ns, Exec::cpu(1), 1, unlim_opts);
        REQUIRE(emin.usage.total() < eunlim.usage.total());
        algorithms::DDMTFFTOptions below_opts{};
        below_opts.max_memory_bytes = emin.usage.total() - 1;
        CHECK_THROWS_AS(
            DDMTFFT::estimate_memory(plan, ns, Exec::cpu(1), 1, below_opts),
            MemoryBudgetError);
        for (SizeType i = 0; i < 20; ++i) {
            const SizeType b =
                emin.usage.total() +
                (((eunlim.usage.total() - emin.usage.total()) * i) / 19);
            algorithms::DDMTFFTOptions bo{};
            bo.max_memory_bytes = b;
            const auto eb =
                DDMTFFT::estimate_memory(plan, ns, Exec::cpu(1), 1, bo);
            CHECK(eb.usage.total() <= b);
        }
        algorithms::DDMTFFTOptions mid_opts{};
        mid_opts.max_memory_bytes = (eunlim.usage.total() * 55) / 100;
        DDMTFFT eng_u(plan, Exec::cpu(1), 1, unlim_opts);
        DDMTFFT eng_m(plan, Exec::cpu(1), 1, mid_opts);
        std::vector<float> wf(256 * ns);
        for (SizeType i = 0; i < wf.size(); ++i) {
            wf[i] = static_cast<float>((i * 17) % 23) * 0.1F - 1.0F;
        }
        std::vector<float> ou(plan.get_dm_arr().size() *
                              eng_u.get_output_nsamps(ns));
        std::vector<float> om(plan.get_dm_arr().size() *
                              eng_m.get_output_nsamps(ns));
        eng_u.execute(wf, ou);
        eng_m.execute(wf, om);
        float max_err = 0.0F;
        float max_ref = 0.0F;
        for (SizeType i = 0; i < ou.size(); ++i) {
            max_err = std::max(max_err, std::abs(ou[i] - om[i]));
            max_ref = std::max(max_ref, std::abs(ou[i]));
        }
        CHECK(max_err / (max_ref + 1e-12F) < 1e-5F);
    }
}

} // namespace dmt
