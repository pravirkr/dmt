#include "dmt/utils/simulate.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <numbers>
#include <random>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>

#include "dmt/common/types.hpp"

#include "lib/internal/baseband_layout.hpp"
#include "lib/internal/dm_utils.hpp"
#include "lib/internal/fft.hpp"

namespace dmt::utils {
std::tuple<std::vector<float>, SizeType> generate_pure_frb(SizeType nchans,
                                                           SizeType nsamps,
                                                           float f_min,
                                                           float f_max,
                                                           float dt,
                                                           float pulse_toa,
                                                           float amplitude) {
    if (!is_finite_bits(f_min) || !is_finite_bits(f_max) ||
        !is_finite_bits(dt) || !is_finite_bits(pulse_toa) ||
        !is_finite_bits(amplitude)) {
        throw std::invalid_argument(
            "generate_pure_frb: f_min, f_max, dt, pulse_toa, and amplitude "
            "must be finite");
    }
    if (!(f_min > 0.0F) || !(f_max > f_min)) {
        throw std::invalid_argument(
            "generate_pure_frb: require 0 < f_min < f_max");
    }
    if (dt < 0.0F) {
        throw std::invalid_argument("generate_pure_frb: require dt >= 0");
    }
    if (nchans == 0 || nsamps == 0) {
        return std::make_tuple(std::vector<float>{}, SizeType{0});
    }
    std::vector<float> arr(nchans * nsamps, 0.0F);
    SizeType nsamps_dispersed = 0;

    // Sweep times in double: float32 loses ~1e-4 of a sample on long blocks,
    // which moves the edge fractions of every channel.
    const double fmin  = f_min;
    const double fmax  = f_max;
    const double toa   = pulse_toa;
    const double total = dt;
    const double amp   = amplitude;
    const double foff  = (fmax - fmin) / static_cast<double>(nchans);
    const double norm  = (1.0 / (fmin * fmin)) - (1.0 / (fmax * fmax));
    // Fraction of the full-band delay between frequencies a < b.
    const auto frac = [&](double a, double b) {
        return ((1.0 / (a * a)) - (1.0 / (b * b))) / norm;
    };
    const auto fn = static_cast<double>(nsamps);

    for (SizeType ichan = 0; ichan < nchans; ++ichan) {
        const double f_lo = fmin + (static_cast<double>(ichan) * foff);
        const double f_hi = f_lo + foff;
        // The channel's sweep covers [tend, tstart]: tstart at its bottom
        // edge, tend at its top edge (earlier).
        const double tstart = toa - (total * frac(fmin, f_lo));
        const double dt_sub = total * frac(f_lo, f_hi);
        const double tend   = tstart - dt_sub;
        // floor, not truncation toward zero: a sweep ending in (-1, 0) lies
        // before sample 0 and must not spill into it. Bounds are checked in
        // double before integer conversion so extreme finite pulse_toa / dt
        // never overflow IndexType / SizeType.
        const double s_d = std::floor(tstart);
        const double e_d = std::floor(tend);
        if (s_d < 0.0 || e_d >= fn) {
            continue;
        }
        float* row = arr.data() + (ichan * nsamps);
        if (e_d == s_d) {
            // Within one sample: all of the channel's fluence lands there.
            row[static_cast<SizeType>(s_d)] = amplitude;
            nsamps_dispersed += 1;
            continue;
        }
        const double per_sample = amp / dt_sub;
        const SizeType first =
            e_d > 0.0 ? static_cast<SizeType>(e_d) : SizeType{0};
        const SizeType last =
            s_d < fn - 1.0 ? static_cast<SizeType>(s_d) : (nsamps - 1);
        for (SizeType i = first; i <= last; ++i) {
            double v        = per_sample;
            const auto idbl = static_cast<double>(i);
            if (idbl == e_d) {
                v *= 1.0 - (tend - e_d);
            }
            if (idbl == s_d) {
                v *= tstart - s_d;
            }
            row[i] = static_cast<float>(v);
        }
        nsamps_dispersed += last - first + 1;
    }
    return {arr, nsamps_dispersed};
}

std::vector<ComplexType>
simulate_baseband(float f_center,
                  float bw_sub,
                  SizeType nsub,
                  SizeType nsamps,
                  std::span<const BasebandPulse> pulses,
                  float noise_sigma,
                  uint64_t seed,
                  int nthreads) {
    if (!is_finite_bits(f_center) || !is_finite_bits(bw_sub) ||
        !is_finite_bits(noise_sigma) || noise_sigma < 0.0F) {
        throw std::invalid_argument(
            "simulate_baseband: f_center, bw_sub and noise_sigma must be "
            "finite, noise_sigma >= 0");
    }
    // A negative dm or t_arrival is valid.
    if (!std::ranges::all_of(pulses, [](const BasebandPulse& p) {
            return is_finite_bits(p.dm) && is_finite_bits(p.t_arrival) &&
                   is_finite_bits(p.fluence) && is_finite_bits(p.width) &&
                   p.fluence >= 0.0 && p.width >= 0.0;
        })) {
        throw std::invalid_argument(
            "simulate_baseband: pulse values must be finite, fluence and "
            "width >= 0");
    }
    if (nsub == 0 || nsamps == 0 || bw_sub <= 0.0F) {
        throw std::invalid_argument(
            "simulate_baseband: need nsub > 0, nsamps > 0, bw_sub > 0");
    }
    const double bw = static_cast<double>(bw_sub) * static_cast<double>(nsub);
    const double f_min = static_cast<double>(f_center) - (bw / 2.0);
    if (f_min <= 0.0) {
        throw std::invalid_argument("simulate_baseband: band below 0 MHz");
    }
    const SizeType nrows = 2 * nsub;
    std::vector<ComplexType> v(nrows * nsamps, ComplexType{0.0F, 0.0F});
    if (!pulses.empty()) {
        const auto n        = static_cast<double>(nsamps);
        const double k_disp = kDispConst;
        // Precompute each pulse's spectral normalisation so Parseval yields
        // sum_t |x[t]|^2 = n * sum_k |X[k]|^2 = fluence per pol and subband.
        std::vector<double> pulse_scale(pulses.size(), 0.0);
        for (SizeType ip = 0; ip < pulses.size(); ++ip) {
            const auto& p = pulses[ip];
            if (p.width > 0.0) {
                const double w_coeff = -2.0 * std::numbers::pi *
                                       std::numbers::pi * p.width * p.width;
                double sum_env2      = 0.0;
                for (SizeType k = 0; k < nsamps; ++k) {
                    const double kk = (k < (nsamps + 1) / 2)
                                          ? static_cast<double>(k)
                                          : static_cast<double>(k) - n;
                    const double f_hz =
                        kk * static_cast<double>(bw_sub) * 1.0E6 / n;
                    const double env = std::exp(w_coeff * f_hz * f_hz);
                    sum_env2 += env * env;
                }
                pulse_scale[ip] = std::sqrt(p.fluence / (n * sum_env2));
            } else {
                pulse_scale[ip] = std::sqrt(p.fluence) / n;
            }
        }
        // Deterministic pulse spectrum is identical across both polarisations:
        // transform pol 0 once and copy to pol 1 before adding independent
        // noise.
#pragma omp parallel for num_threads(std::max(1, nthreads)) schedule(static)
        for (SizeType isub = 0; isub < nsub; ++isub) {
            const double f_sub = f_min + ((static_cast<double>(isub) + 0.5) *
                                          static_cast<double>(bw_sub));
            ComplexType* x     = v.data() + (isub * nsamps);
            for (SizeType k = 0; k < nsamps; ++k) {
                const double kk   = (k < (nsamps + 1) / 2)
                                        ? static_cast<double>(k)
                                        : static_cast<double>(k) - n;
                const double f_bb = kk * static_cast<double>(bw_sub) / n; // MHz
                const double f_rf = f_sub + f_bb;
                std::complex<double> acc{0.0, 0.0};
                for (SizeType ip = 0; ip < pulses.size(); ++ip) {
                    const auto& p = pulses[ip];
                    // Delay t_arrival at every frequency plus the dispersion
                    // delay K DM / f^2: phase (turns) -f t + 1e6 K DM / f.
                    // The carrier term f_sub * t is a constant per subband.
                    double turns = (-f_bb * 1.0E6 * p.t_arrival) +
                                   (1.0E6 * k_disp * p.dm / f_rf);
                    turns -= std::floor(turns);
                    const double env =
                        p.width > 0.0
                            ? std::exp(-2.0 * std::numbers::pi *
                                       std::numbers::pi * p.width * p.width *
                                       (f_bb * 1.0E6) * (f_bb * 1.0E6))
                            : 1.0;
                    const double amp = pulse_scale[ip] * env;
                    const double ang = 2.0 * std::numbers::pi * turns;
                    acc += amp *
                           std::complex<double>(std::cos(ang), std::sin(ang));
                }
                x[k] = {static_cast<float>(acc.real()),
                        static_cast<float>(acc.imag())};
            }
        }
        // Unnormalised inverse transform: sum_t |x|^2 = n * sum_k |X|^2.
        FFTWManager inv(FFTKind::kC2CBackward, nsamps, nsub,
                        std::max(1, nthreads));
        inv.execute(std::span<ComplexType>(v.data(), nsub * nsamps));
        std::copy_n(v.data(), nsub * nsamps, v.data() + (nsub * nsamps));
    }
    if (noise_sigma > 0.0F) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> gauss(0.0F, noise_sigma);
        for (auto& x : v) {
            const float re = gauss(rng);
            const float im = gauss(rng);
            x += ComplexType{re, im};
        }
    }
    return v;
}

std::vector<uint8_t> pack_baseband(std::span<const ComplexType> voltages,
                                   SizeType nsub,
                                   SizeType nsamps,
                                   const BasebandFormat& format,
                                   float scale,
                                   SizeType sub_begin,
                                   SizeType sub_count,
                                   SizeType t_begin,
                                   SizeType t_count) {
    validate_baseband_format(format);
    if (!is_finite_bits(scale)) {
        throw std::invalid_argument("pack_baseband: scale must be finite");
    }
    if (voltages.size() != 2 * nsub * nsamps) {
        throw std::invalid_argument(
            fmt::format("pack_baseband: expected {} voltages, got {}",
                        2 * nsub * nsamps, voltages.size()));
    }
    if (sub_begin > nsub || t_begin > nsamps) {
        throw std::invalid_argument("pack_baseband: range out of bounds");
    }
    if (sub_count == 0) {
        sub_count = nsub - sub_begin;
    }
    if (t_count == 0) {
        t_count = nsamps - t_begin;
    }
    if (sub_count > nsub - sub_begin || t_count > nsamps - t_begin) {
        throw std::invalid_argument("pack_baseband: range out of bounds");
    }
    const auto st = baseband_strides(format, t_count, sub_count);
    if (format.nbits == 32) {
        // float32 elements: v * scale, unquantised.
        std::vector<uint8_t> out(SizeType{16} * t_count * sub_count);
        const float im_sign = format.lower_sideband ? -1.0F : 1.0F;
        for (SizeType p = 0; p < 2; ++p) {
            for (SizeType s = 0; s < sub_count; ++s) {
                const SizeType sub = format.descending
                                         ? nsub - 1 - (sub_begin + s)
                                         : sub_begin + s;
                const ComplexType* x =
                    voltages.data() + (((p * nsub) + sub) * nsamps) + t_begin;
                for (SizeType t = 0; t < t_count; ++t) {
                    const SizeType e =
                        (p * st.pol) + (s * st.freq) + (t * st.time);
                    const float re = x[t].real() * scale;
                    const float im = im_sign * x[t].imag() * scale;
                    std::memcpy(out.data() + (4 * e), &re, sizeof(float));
                    std::memcpy(out.data() + (4 * (e + st.ri)), &im,
                                sizeof(float));
                }
            }
        }
        return out;
    }
    const auto nbits = static_cast<unsigned>(format.nbits);
    const auto per   = 8U / nbits;
    const auto mask  = (1U << nbits) - 1U;
    const auto nelem = SizeType{4} * t_count * sub_count;
    std::vector<uint8_t> out((nelem * nbits) / 8, 0);
    const auto code_of = [&](float x) -> unsigned {
        const float q = x * scale;
        if (nbits == 2) {
            unsigned best = 0;
            for (unsigned c = 1; c < 4; ++c) {
                if (std::abs(q - format.levels_2bit[c]) <
                    std::abs(q - format.levels_2bit[best])) {
                    best = c;
                }
            }
            return best;
        }
        const int half = 1 << (nbits - 1U);
        // Clipped before the conversion: a large sample overflows an int.
        const float clipped = std::clamp(q, static_cast<float>(-half),
                                         static_cast<float>(half - 1));
        const int vi =
            is_finite_bits(x) ? static_cast<int>(std::lround(clipped)) : 0;
        return format.is_signed ? static_cast<unsigned>(vi) & mask
                                : static_cast<unsigned>(vi + half);
    };
    // Lower sideband: the conjugate voltages; descending: subband s of the
    // input's order is ascending subband nsub - 1 - s.
    const float im_sign = format.lower_sideband ? -1.0F : 1.0F;
    for (SizeType p = 0; p < 2; ++p) {
        for (SizeType s = 0; s < sub_count; ++s) {
            const SizeType sub =
                format.descending ? nsub - 1 - (sub_begin + s) : sub_begin + s;
            const ComplexType* x =
                voltages.data() + (((p * nsub) + sub) * nsamps) + t_begin;
            for (SizeType t = 0; t < t_count; ++t) {
                const SizeType e = (p * st.pol) + (s * st.freq) + (t * st.time);
                for (SizeType ri = 0; ri < 2; ++ri) {
                    const SizeType ei = e + (ri * st.ri);
                    const unsigned code =
                        code_of(ri == 0 ? x[t].real() : im_sign * x[t].imag());
                    const auto k = static_cast<unsigned>(ei % per);
                    const unsigned shift =
                        format.msb_first ? 8U - (nbits * (k + 1U)) : nbits * k;
                    out[ei / per] = static_cast<uint8_t>(
                        out[ei / per] | ((code & mask) << shift));
                }
            }
        }
    }
    return out;
}

} // namespace dmt::utils
