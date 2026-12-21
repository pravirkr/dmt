#include "dmt/dm_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>

namespace dmt::utils {

float cff(float f_start, float f_end, float f_min, float f_max) {
    const auto g = [](float f) {
        return std::pow(static_cast<double>(f), kDispCoeff);
    };
    return static_cast<float>((g(f_start) - g(f_end)) / (g(f_min) - g(f_max)));
}

float get_dmconv(float f_min, float f_max, float tsamp) {
    const double dm_conv =
        kDispConst * (std::pow(static_cast<double>(f_min), kDispCoeff) -
                      std::pow(static_cast<double>(f_max), kDispCoeff));
    return static_cast<float>(static_cast<double>(tsamp) / dm_conv);
}

template <typename T>
static SizeType find_nearest_sorted_idx_impl(std::span<const T> arr_sorted,
                                             T val) {
    if (arr_sorted.empty()) {
        throw std::invalid_argument("find_nearest_sorted_idx: array is empty");
    }
    const auto it = std::ranges::lower_bound(arr_sorted, val);
    auto idx = static_cast<SizeType>(std::distance(arr_sorted.begin(), it));

    // Handle case where val is larger than all elements
    if (it == arr_sorted.end()) {
        return arr_sorted.size() - 1;
    }
    // Check if previous element is closer
    if (it != arr_sorted.begin()) {
        const auto val_prev    = *(it - 1);
        const auto val_curr    = *it;
        const bool prev_closer = (val >= val_prev) && (val <= val_curr) &&
                                 ((val - val_prev) <= (val_curr - val));
        if (prev_closer) {
            --idx;
        }
    }
    return idx;
}

SizeType find_nearest_sorted_idx(std::span<const SizeType> arr_sorted,
                                 SizeType val) {
    return find_nearest_sorted_idx_impl(arr_sorted, val);
}

SizeType find_nearest_sorted_idx(std::span<const IndexType> arr_sorted,
                                 IndexType val) {
    return find_nearest_sorted_idx_impl(arr_sorted, val);
}

namespace {

// Validated band of channel centres f_min + (c + 1/2) df, c < nchans, and
// reference frequency (finite and positive).
void check_band(
    SizeType nchans, float f_min, double df, float tsamp, double f_ref) {
    if (nchans == 0) {
        throw std::invalid_argument("nchans must be greater than 0");
    }
    if (!is_finite_bits(tsamp) || !(tsamp > 0.0F)) {
        throw std::invalid_argument("tsamp must be greater than 0");
    }
    if (!is_finite_bits(f_min) || !is_finite_bits(df) || !(f_min > 0.0F) ||
        !(df > 0.0)) {
        throw std::invalid_argument(
            "Frequencies must be positive and ascending (f_min > 0, df > 0)");
    }
    if (!is_finite_bits(f_ref) || !(f_ref > 0.0)) {
        throw std::invalid_argument(
            fmt::format("f_ref={} MHz must be finite and positive", f_ref));
    }
}

// Delay of channel c's centre behind f_ref, samples per pc cm^-3:
// K (f_c^-2 - f_ref^-2) / tsamp, in double. Negative for channels above
// f_ref.
double
delay_rate(SizeType c, float f_min, double df, float tsamp, double f_ref) {
    const double f =
        static_cast<double>(f_min) + (df * (static_cast<double>(c) + 0.5));
    const double inv_ref = 1.0 / (f_ref * f_ref);
    return kDispConst / static_cast<double>(tsamp) *
           ((1.0 / (f * f)) - inv_ref);
}

void check_dms(std::span<const float> dm_arr) {
    for (const float dm : dm_arr) {
        if (!is_finite_bits(dm) || !(dm >= 0.0F)) {
            throw std::invalid_argument(
                fmt::format("DDMT: DM trial {} must be finite and >= 0", dm));
        }
    }
}

void check_size(double samples, double dm) {
    if (!is_finite_bits(samples) || !(samples >= 0.0) ||
        samples >= std::ldexp(1.0, std::numeric_limits<SizeType>::digits)) {
        throw std::invalid_argument(fmt::format(
            "DDMT: dispersion delay {} samples is not a representable "
            "non-negative size (dm={})",
            samples, dm));
    }
}

} // namespace

SizeType generate_delay_offset(std::span<const float> dm_arr,
                               SizeType nchans,
                               float f_min,
                               double df,
                               float tsamp,
                               double f_ref) {
    check_band(nchans, f_min, df, tsamp, f_ref);
    check_dms(dm_arr);
    if (dm_arr.empty()) {
        return 0;
    }
    const auto [lo, hi] = std::ranges::minmax(dm_arr);
    // The most negative delay: channels above f_ref at the largest DM (the
    // top channel's rate is the smallest), else none.
    const double rate = delay_rate(nchans - 1, f_min, df, tsamp, f_ref);
    const double most_negative = rate < 0.0 ? static_cast<double>(hi) * rate
                                            : static_cast<double>(lo) * rate;
    const double offset        = std::ceil(std::max(0.0, -most_negative));
    check_size(offset, hi);
    return static_cast<SizeType>(offset);
}

std::vector<SizeType> generate_delay_table(std::span<const float> dm_arr,
                                           SizeType nchans,
                                           float f_min,
                                           double df,
                                           float tsamp,
                                           double f_ref) {
    const auto offset =
        generate_delay_offset(dm_arr, nchans, f_min, df, tsamp, f_ref);
    const auto ndm = dm_arr.size();
    std::vector<double> rate(nchans);
    for (SizeType c = 0; c < nchans; ++c) {
        rate[c] = delay_rate(c, f_min, df, tsamp, f_ref);
    }
    std::vector<SizeType> delay_table(nchans * ndm);
    for (SizeType idm = 0; idm < ndm; ++idm) {
        const auto dm = static_cast<double>(dm_arr[idm]);
        for (SizeType c = 0; c < nchans; ++c) {
            // A channel's sample for f_ref arrival time t is t + delay; the
            // table holds offset + delay, >= 0 because offset is the
            // ceiling of the most negative delay.
            const double total =
                static_cast<double>(offset) + std::nearbyint(dm * rate[c]);
            check_size(total, dm);
            delay_table[(idm * nchans) + c] = static_cast<SizeType>(total);
        }
    }
    return delay_table;
}

std::vector<float> generate_fractional_delay_table(
    SizeType nchans, float f_min, double df, float tsamp, double f_ref) {
    check_band(nchans, f_min, df, tsamp, f_ref);
    std::vector<float> frac_delays(nchans);
    for (SizeType c = 0; c < nchans; ++c) {
        frac_delays[c] =
            static_cast<float>(delay_rate(c, f_min, df, tsamp, f_ref));
    }
    return frac_delays;
}

std::vector<double> generate_delay_rates(
    SizeType nchans, float f_min, double df, float tsamp, double f_ref) {
    check_band(nchans, f_min, df, tsamp, f_ref);
    std::vector<double> rates(nchans);
    for (SizeType c = 0; c < nchans; ++c) {
        rates[c] = delay_rate(c, f_min, df, tsamp, f_ref);
    }
    return rates;
}

SizeType compute_delay_checked(double dm, double rate, SizeType offset) {
    const double rel   = std::nearbyint(dm * rate);
    const double total = static_cast<double>(offset) + rel;
    check_size(total, dm);
    return static_cast<SizeType>(total);
}

std::vector<float> generate_levin_dm_grid(float dm_start,
                                          float dm_end,
                                          float tsamp,
                                          float pulse_width,
                                          float f_min,
                                          float f_max,
                                          SizeType nchans,
                                          float tol) {
    if (!is_finite_bits(dm_start) || !is_finite_bits(dm_end) ||
        !is_finite_bits(tsamp) || !is_finite_bits(pulse_width) ||
        !is_finite_bits(f_min) || !is_finite_bits(f_max) ||
        !is_finite_bits(tol)) {
        throw std::invalid_argument("Levin DM grid parameters must be finite");
    }
    if (dm_start < 0.0F || dm_end < dm_start) {
        throw std::invalid_argument(fmt::format(
            "Invalid DM range[{}, {}]: require 0 <= dm_start <= dm_end",
            dm_start, dm_end));
    }
    if (tsamp <= 0.0F || pulse_width < 0.0F) {
        throw std::invalid_argument(
            fmt::format("Invalid tsamp[{}] or pulse_width[{}]: require tsamp > "
                        "0 and pulse_width >= 0",
                        tsamp, pulse_width));
    }
    if (f_min <= 0.0F || f_max <= f_min) {
        throw std::invalid_argument(fmt::format(
            "Invalid f_min[{}], f_max[{}]: require 0 < f_min < f_max", f_min,
            f_max));
    }
    if (nchans == 0) {
        throw std::invalid_argument(
            fmt::format("Invalid nchans[{}]: require nchans > 0", nchans));
    }
    if (tol <= 1.0F) {
        throw std::invalid_argument(
            fmt::format("Invalid tol[{}]: require tol > 1.0", tol));
    }

    if (dm_start == dm_end) {
        return {dm_start};
    }

    const double dt_us = static_cast<double>(tsamp) * 1.0e6;
    const double ti_us = static_cast<double>(pulse_width) * 1.0e6;
    const double df_mhz =
        static_cast<double>(f_max - f_min) / static_cast<double>(nchans);
    const double f_center_ghz =
        (static_cast<double>(f_min + f_max) * 0.5) * 1.0e-3;
    const auto tol_d  = static_cast<double>(tol);
    const double tol2 = tol_d * tol_d;

    const double a =
        8.3 * df_mhz / (f_center_ghz * f_center_ghz * f_center_ghz);
    const double a2        = a * a;
    const double b2        = a2 * (static_cast<double>(nchans * nchans) / 16.0);
    const double c         = ((dt_us * dt_us) + (ti_us * ti_us)) * (tol2 - 1.0);
    const double denom_inv = 1.0 / (a2 + b2);

    constexpr SizeType kMaxLevinTrials = 10'000'000;
    std::vector<float> dm_table;
    dm_table.push_back(dm_start);
    while (dm_table.back() < dm_end) {
        if (dm_table.size() >= kMaxLevinTrials) {
            throw std::runtime_error(
                "generate_levin_dm_grid: trial count exceeds safety cap");
        }
        const auto prev    = static_cast<double>(dm_table.back());
        const double prev2 = prev * prev;
        const double k     = c + (tol2 * a2 * prev2);
        const double disc  = (-a2 * b2 * prev2) + ((a2 + b2) * k);
        if (disc <= 0.0) {
            throw std::runtime_error(fmt::format(
                "Numerical collapse in generate_levin_dm_grid at DM={}", prev));
        }
        const double next_dm = ((b2 * prev) + std::sqrt(disc)) * denom_inv;
        if (!is_finite_bits(next_dm) || !(next_dm > prev)) {
            throw std::runtime_error(fmt::format(
                "Zero step size encountered in generate_levin_dm_grid at DM={}",
                prev));
        }
        float next_f = static_cast<float>(next_dm);
        if (!(next_f > dm_table.back())) {
            // Sub-ULP float32 step: advance by 1 ULP so the float32 grid
            // stays strictly ascending and terminates.
            next_f = std::nextafter(dm_table.back(),
                                    std::numeric_limits<float>::max());
        }
        if (!is_finite_bits(next_f) || !(next_f > dm_table.back())) {
            throw std::runtime_error(fmt::format(
                "Zero step size encountered in generate_levin_dm_grid at DM={}",
                prev));
        }
        dm_table.push_back(next_f);
    }
    return dm_table;
}

std::vector<float> generate_levin_dm_grid_piecewise(float dm_start,
                                                    float dm_end,
                                                    float tsamp,
                                                    float pulse_width,
                                                    float f_min,
                                                    float f_max,
                                                    SizeType nchans,
                                                    float tol,
                                                    SizeType min_run) {
    auto levin = generate_levin_dm_grid(dm_start, dm_end, tsamp, pulse_width,
                                        f_min, f_max, nchans, tol);
    if (levin.size() < 2) {
        return levin;
    }
    min_run = std::max<SizeType>(min_run, 1);
    // Local Levin step at trial i (non-decreasing in practice; the minimum
    // over a segment is used, so no segment is ever coarser than Levin).
    const auto n  = levin.size();
    const auto st = [&](SizeType i) {
        return static_cast<double>(levin[i + 1]) -
               static_cast<double>(levin[i]);
    };
    const double end = static_cast<double>(levin.back());
    std::vector<float> out;
    double a   = static_cast<double>(levin.front());
    SizeType i = 0; // Levin index with levin[i] <= a
    while (a < end) {
        while (i + 2 < n && static_cast<double>(levin[i + 1]) <= a) {
            ++i;
        }
        // Segment: from a while the Levin step stays below twice its value
        // at a (DDplan-style doublings), at that smallest step.
        double step = st(i);
        SizeType j  = i;
        while (j + 2 < n && st(j + 1) < 2.0 * st(i)) {
            ++j;
            step = std::min(step, st(j));
        }
        const double b = std::min(end, static_cast<double>(levin[j + 1]));
        const auto bf  = static_cast<float>(b);
        const double min_step = static_cast<double>(std::nextafter(
                                    bf, std::numeric_limits<float>::max())) -
                                static_cast<double>(bf);
        step                  = std::max(step, min_step);
        auto count = static_cast<SizeType>(std::ceil((b - a) / step));
        if (count < min_run) {
            // Too short for the NUFFT: refine it (never coarser), floored at
            // a representable float32 step so consecutive trials stay distinct.
            const double refined = (b - a) / static_cast<double>(min_run);
            if (refined >= min_step) {
                step  = refined;
                count = min_run;
            } else {
                step  = std::max(step, min_step);
                count = static_cast<SizeType>(std::ceil((b - a) / step));
            }
        }
        count = std::max<SizeType>(count, 1);
        while (a + (step * static_cast<double>(count)) < b) {
            ++count;
        }
        constexpr SizeType kMaxPiecewiseTrials = 10'000'000;
        if (out.size() + count > kMaxPiecewiseTrials) {
            throw std::runtime_error(
                "generate_levin_dm_grid_piecewise: trial count exceeds safety "
                "cap");
        }
        for (SizeType q = 0; q < count; ++q) {
            const auto v =
                static_cast<float>(a + (step * static_cast<double>(q)));
            if (out.empty() || v > out.back()) {
                out.push_back(v);
            }
        }
        a += step * static_cast<double>(count);
    }
    // The last point closes the final run (exactly one more step).
    const auto last = static_cast<float>(a);
    if (out.empty() || last > out.back()) {
        out.push_back(last);
    }
    return out;
}

SizeType next_fft_size(SizeType n) {
    // Even lengths only: R2C/C2R of an odd length loses the Nyquist bin
    // symmetry FFTW/cuFFT exploit. Find the smallest 2 * (7-smooth) >= n;
    // when >= 64, promote to the smallest 8 * (5-smooth) within 3% length
    // overhead (avoids slow radix-7 stages on cuFFT, FFTW and rocFFT while
    // staying strictly monotone and idempotent).
    const SizeType half = std::max<SizeType>(1, (n + 1) / 2);
    SizeType n7         = 0;
    for (SizeType m = half;; ++m) {
        if (is_smooth7(m)) {
            n7 = 2 * m;
            break;
        }
    }
    if (n7 < 64) {
        return n7;
    }
    const auto is_smooth5 = [](SizeType v) noexcept {
        for (const SizeType p : {SizeType{2}, SizeType{3}, SizeType{5}}) {
            while (v % p == 0) {
                v /= p;
            }
        }
        return v == 1;
    };
    const SizeType max_n5 = n7 + ((n7 * 3) / 100);
    const SizeType e0     = (n7 + 7) / 8;
    const SizeType e1     = max_n5 / 8;
    for (SizeType e = e0; e <= e1; ++e) {
        if (is_smooth5(e)) {
            return 8 * e;
        }
    }
    return n7;
}

} // namespace dmt::utils
