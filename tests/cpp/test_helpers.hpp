#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>

#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "test_random.hpp"

#ifdef DMT_ENABLE_GPU
#ifdef DMT_ENABLE_HIP
#include <hip/hip_runtime_api.h>
#else
#include <cuda_runtime_api.h>
#endif
#endif

namespace dmt::test {

/// Stores the float with bit pattern @p bits in @p x through memcpy. Tests
/// build NaN and infinity this way: the test sources compile with
/// -ffast-math, where a NaN or infinity literal is undefined behaviour and
/// clang may fold it to another value (-Wnan-infinity-disabled).
inline void set_float_bits(float& x, std::uint32_t bits) noexcept {
    static_assert(sizeof(x) == sizeof(bits));
    const volatile std::uint32_t vbits = bits;
    const std::uint32_t raw            = vbits;
    std::memcpy(&x, &raw, sizeof(x));
}

/// set_float_bits() for a double.
inline void set_double_bits(double& x, std::uint64_t bits) noexcept {
    static_assert(sizeof(x) == sizeof(bits));
    const volatile std::uint64_t vbits = bits;
    const std::uint64_t raw            = vbits;
    std::memcpy(&x, &raw, sizeof(x));
}

/// Finite by exponent bits, read through a volatile: -ffast-math folds
/// std::isfinite.
[[nodiscard]] inline bool finite_bits(float x) noexcept {
    std::uint32_t raw = 0;
    std::memcpy(&raw, &x, sizeof(raw));
    const volatile std::uint32_t bits = raw;
    return (bits & 0x7F800000U) != 0x7F800000U;
}

// Default observation parameters reused across FDMT-family tests.
inline constexpr float kFMin          = 1000.0F;
inline constexpr float kFMax          = 1500.0F;
inline constexpr SizeType kNchans     = 32;
inline constexpr SizeType kNsamps     = 256;
inline constexpr float kTsamp         = 0.001F;
inline constexpr IndexType kDtMax     = 32;
inline constexpr double kParityMargin = 1.0E-4;

inline std::vector<float> sequential_waterfall(SizeType nchans,
                                               SizeType nsamps,
                                               SizeType modulus = 17,
                                               SizeType offset  = 1) {
    std::vector<float> waterfall(nchans * nsamps);
    for (SizeType i = 0; i < waterfall.size(); ++i) {
        waterfall[i] = static_cast<float>((i % modulus) + offset);
    }
    return waterfall;
}

/// Bytes per packed row of `nsamps` unsigned `nbits`-wide samples.
inline constexpr SizeType packed_row_bytes(SizeType nsamps,
                                           SizeType nbits) noexcept {
    return ((nsamps * nbits) + 7) / 8;
}

/// Largest unsigned value representable in `nbits` bits (1, 2, 4, 8, or 16).
inline constexpr uint32_t max_sample_value(SizeType nbits) noexcept {
    return (nbits == 16) ? 65535U : ((1U << nbits) - 1U);
}

/// Packs `rows` rows of `n` unsigned `nbits`-wide samples LSB-first (1, 2, 4,
/// 8, or little-endian 16 bits).
inline std::vector<uint8_t> pack_rows(std::span<const uint32_t> vals,
                                      SizeType rows,
                                      SizeType n,
                                      SizeType nbits) {
    const auto rb = packed_row_bytes(n, nbits);
    std::vector<uint8_t> out(rows * rb, 0);
    for (SizeType r = 0; r < rows; ++r) {
        uint8_t* row = out.data() + (r * rb);
        for (SizeType i = 0; i < n; ++i) {
            const uint32_t v = vals[(r * n) + i];
            if (nbits == 8) {
                row[i] = static_cast<uint8_t>(v);
            } else if (nbits == 16) {
                row[2 * i]       = static_cast<uint8_t>(v & 0xFFU);
                row[(2 * i) + 1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
            } else {
                const auto bit = i * nbits;
                row[bit / 8] |= static_cast<uint8_t>(v << (bit % 8));
            }
        }
    }
    return out;
}

/// Random `nbits`-wide unsigned samples as both float values and packed rows.
struct PackedWaterfall {
    std::vector<float> values;
    std::vector<uint8_t> packed;
};

inline PackedWaterfall
random_packed(SizeType nrows, SizeType nsamps, SizeType nbits, unsigned seed) {
    const auto vals = dmt::test_random::uniform_int<uint32_t>(
        nrows * nsamps, seed, 0, max_sample_value(nbits));
    PackedWaterfall out{
        .values = std::vector<float>(vals.begin(), vals.end()),
        .packed = pack_rows(vals, nrows, nsamps, nbits),
    };
    return out;
}

/// Effective level-0 weight of a box of `box_len` samples with box smearing:
/// the box-mean weight round(2^b / L) * 2^-b.
inline double box_mean_weight(const plans::FDMTPlan& plan, SizeType box_len) {
    const auto weights = plan.get_box_weights();
    REQUIRE(box_len >= 1);
    REQUIRE(box_len <= weights.size());
    return std::ldexp(static_cast<double>(weights[box_len - 1]),
                      -static_cast<int>(plan.get_box_fraction_bits()));
}

/// FDMT output of a unit impulse placed inside every channel's level-0 box of
/// trial `dm_idx` (add_frb_track): sum_c weight(L_c) with box smearing, or
/// nchans without.
inline double frb_track_gain(const plans::FDMTPlan& plan,
                             SizeType dm_idx,
                             bool use_box_smearing) {
    const auto nchans = plan.get_nchans();
    if (!use_box_smearing) {
        return static_cast<double>(nchans);
    }
    const auto smearing = plan.get_smearing_grid_final();
    double gain         = 0.0;
    for (SizeType c = 0; c < nchans; ++c) {
        const auto len = static_cast<SizeType>(smearing[(dm_idx * nchans) + c]);
        gain += box_mean_weight(plan, len + 1);
    }
    return gain;
}

/// Fractional bits f(L) of the rounded box mean for packed input: smallest f
/// with 3 * 4^f >= 50 * L.
inline constexpr SizeType box_mean_bits(SizeType box_len) noexcept {
    SizeType bits = 0;
    while ((SizeType{3} << (2 * bits)) < 50 * box_len) {
        ++bits;
    }
    return bits;
}

/// Largest |packed - float| of every trial with box smearing: packed input
/// rounds each channel's box mean to f(L_c) fractional bits (at most
/// 2^-(f + 1) each); float input does not.
inline std::vector<double> packed_rounding_bound(const plans::FDMTPlan& plan) {
    const auto nchans   = plan.get_nchans();
    const auto smearing = plan.get_smearing_grid_final();
    std::vector<double> bound(plan.get_dmt_ndms(), 0.0);
    for (SizeType i = 0; i < bound.size(); ++i) {
        for (SizeType c = 0; c < nchans; ++c) {
            const auto len =
                static_cast<SizeType>(smearing[(i * nchans) + c]) + 1;
            bound[i] +=
                std::ldexp(1.0, -static_cast<int>(box_mean_bits(len)) - 1);
        }
    }
    return bound;
}

/// Packed-input output `actual` vs float-input output `expected` of the same
/// values with box smearing: the leading dmt_size values of each of `nbeams`
/// beams (dmt_size apart) agree within packed_rounding_bound() (plus float
/// round-off).
inline void require_packed_near(const std::vector<float>& actual,
                                const std::vector<float>& expected,
                                const plans::FDMTPlan& plan,
                                SizeType nbeams) {
    const auto stride = plan.get_dmt_size();
    const auto ndms   = plan.get_dmt_ndms();
    const auto nsamps = plan.get_dmt_nsamps();
    REQUIRE(actual.size() >= nbeams * stride);
    REQUIRE(expected.size() >= nbeams * stride);
    const auto bound = packed_rounding_bound(plan);
    double worst     = 0.0; // fraction of the bound used
    for (SizeType b = 0; b < nbeams; ++b) {
        for (SizeType i = 0; i < ndms; ++i) {
            for (SizeType t = 0; t < nsamps; ++t) {
                const auto k     = (b * stride) + (i * nsamps) + t;
                const double e   = expected[k];
                const double d   = std::abs(static_cast<double>(actual[k]) - e);
                const double tol = bound[i] + (1e-6 * std::abs(e)) + 1e-6;
                worst            = std::max(worst, d / tol);
            }
        }
    }
    INFO("worst |packed - float| / bound = " << worst);
    REQUIRE(worst <= 1.0);
}

inline std::vector<float> prefix(const std::vector<float>& values, SizeType n) {
    REQUIRE(values.size() >= n);
    return {values.begin(), values.begin() + static_cast<std::ptrdiff_t>(n)};
}

inline void require_exact(const std::vector<float>& actual,
                          const std::vector<float>& expected) {
    REQUIRE_THAT(actual, Catch::Matchers::Equals(expected));
}

inline void require_exact(const std::vector<float>& actual,
                          const std::vector<float>& expected,
                          SizeType n) {
    REQUIRE_THAT(prefix(actual, n),
                 Catch::Matchers::Equals(prefix(expected, n)));
}

inline void require_approx(const std::vector<float>& actual,
                           const std::vector<float>& expected,
                           double margin = kParityMargin) {
    REQUIRE_THAT(actual, Catch::Matchers::Approx(expected).margin(margin));
}

inline void require_approx(const std::vector<float>& actual,
                           const std::vector<float>& expected,
                           SizeType n,
                           double margin = kParityMargin) {
    REQUIRE_THAT(prefix(actual, n),
                 Catch::Matchers::Approx(prefix(expected, n)).margin(margin));
}

/// max |a - b| over max |b| (the plain difference when b is all zero); huge
/// if any value is not finite.
[[nodiscard]] inline double max_rel(std::span<const float> a,
                                    std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double diff = 0.0;
    double ref  = 0.0;
    for (SizeType i = 0; i < a.size(); ++i) {
        if (!finite_bits(a[i]) || !finite_bits(b[i])) {
            return std::numeric_limits<double>::max();
        }
        diff = std::max(diff, static_cast<double>(std::abs(a[i] - b[i])));
        ref  = std::max(ref, static_cast<double>(std::abs(b[i])));
    }
    return ref > 0.0 ? diff / ref : diff;
}

/// |got - ref| <= rel * max(min_scale, max |ref|) + abs_tol everywhere, for
/// float or complex values. A value that is not finite fails.
template <typename T>
void require_close(std::span<const T> got,
                   std::span<const T> ref,
                   double rel,
                   double abs_tol   = 0.0,
                   double min_scale = 1.0) {
    REQUIRE(got.size() == ref.size());
    const auto finite = [](const T& v) {
        if constexpr (std::is_same_v<T, float>) {
            return finite_bits(v);
        } else {
            return finite_bits(v.real()) && finite_bits(v.imag());
        }
    };
    double scale = min_scale;
    double worst = 0.0;
    for (SizeType i = 0; i < ref.size(); ++i) {
        if (!finite(got[i]) || !finite(ref[i])) {
            worst = std::numeric_limits<double>::max();
            break;
        }
        scale = std::max(scale, static_cast<double>(std::abs(ref[i])));
        worst = std::max(worst, static_cast<double>(std::abs(got[i] - ref[i])));
    }
    const double bound = (rel * scale) + abs_tol;
    INFO("max |got - ref| = " << worst << ", bound = " << bound
                              << ", scale = " << scale);
    CHECK(worst <= bound);
}

/// Packed complex64 bytes as complex values.
[[nodiscard]] inline std::vector<ComplexType>
as_complex(std::span<const uint8_t> bytes) {
    REQUIRE(bytes.size() % sizeof(ComplexType) == 0);
    std::vector<ComplexType> out(bytes.size() / sizeof(ComplexType));
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

/// Samples [t0, t0 + n) of each channel of `whole` (nchans x total), as a
/// (nchans, nsamps) block padded with `pad`.
template <typename T>
std::vector<T> slice_block(const std::vector<T>& whole,
                           SizeType nchans,
                           SizeType total,
                           SizeType t0,
                           SizeType n,
                           SizeType nsamps,
                           T pad) {
    std::vector<T> block(nchans * nsamps, pad);
    for (SizeType c = 0; c < nchans; ++c) {
        for (SizeType t = 0; t < n; ++t) {
            block[(c * nsamps) + t] = whole[(c * total) + t0 + t];
        }
    }
    return block;
}

/// Beams of channel-major samples (beam, chan, t) as time-major ones
/// (beam, t, chan).
template <typename T>
[[nodiscard]] std::vector<T> to_time_major(const std::vector<T>& values,
                                           SizeType nbeams,
                                           SizeType nchans,
                                           SizeType nsamps) {
    REQUIRE(values.size() == nbeams * nchans * nsamps);
    std::vector<T> out(values.size());
    for (SizeType b = 0; b < nbeams; ++b) {
        for (SizeType c = 0; c < nchans; ++c) {
            for (SizeType t = 0; t < nsamps; ++t) {
                out[(((b * nsamps) + t) * nchans) + c] =
                    values[(((b * nchans) + c) * nsamps) + t];
            }
        }
    }
    return out;
}

/// `n` trial DMs `step` apart, from 0.
[[nodiscard]] inline std::vector<float> linear_dms(SizeType n, float step) {
    std::vector<float> dms(n);
    for (SizeType i = 0; i < n; ++i) {
        dms[i] = step * static_cast<float>(i);
    }
    return dms;
}

/// One call of an FDMT engine on float input, or on `nbits`-wide packed
/// input: the output of every beam, in a buffer of exactly that size filled
/// with -777 before the call.
template <typename Engine>
[[nodiscard]] std::vector<float> run_fdmt(Engine& engine,
                                          const std::vector<float>& wf) {
    std::vector<float> dmt(
        engine.get_nbeams() * engine.get_plan().get_dmt_size(), -777.0F);
    engine.execute(std::span<const float>(wf), std::span<float>(dmt));
    return dmt;
}

template <typename Engine>
[[nodiscard]] std::vector<float>
run_fdmt(Engine& engine, const std::vector<uint8_t>& wf, SizeType nbits) {
    std::vector<float> dmt(
        engine.get_nbeams() * engine.get_plan().get_dmt_size(), -777.0F);
    engine.execute(std::span<const uint8_t>(wf), nbits, std::span<float>(dmt));
    return dmt;
}

/// DMT_REQUIRE_GPU is set (to anything but "" or "0"): GPU tests must run,
/// a missing GPU backend or device is a failure, not a skip.
inline bool gpu_required() {
    const char* env =
        std::getenv("DMT_REQUIRE_GPU"); // NOLINT(concurrency-mt-unsafe)
    return env != nullptr && std::string_view(env) != "" &&
           std::string_view(env) != "0";
}

#ifdef DMT_ENABLE_GPU
/// Whether a GPU device is present. With DMT_REQUIRE_GPU set (to anything
/// but "" or "0"), a missing device fails the calling test instead of
/// letting it skip: GPU runners set it so that a broken driver or an
/// invisible device cannot pass CI as "skipped".
inline bool gpu_device_available() {
    int count = 0;
#ifdef DMT_ENABLE_HIP
    const auto err  = hipGetDeviceCount(&count);
    const bool ok   = err == hipSuccess && count > 0;
    const auto* msg = hipGetErrorString(err);
#else
    const auto err  = cudaGetDeviceCount(&count);
    const bool ok   = err == cudaSuccess && count > 0;
    const auto* msg = cudaGetErrorString(err);
#endif
    if (!ok && gpu_required()) {
        throw std::runtime_error(
            std::string(
                "DMT_REQUIRE_GPU is set but no GPU device is usable: ") +
            msg);
    }
    return ok;
}

/// The GPU backend of this build (CUDA or HIP), on device `device`. Without a
/// usable device it skips the calling test (DMT_REQUIRE_GPU: fails it), so
/// call it in the test body: not in a throw assertion, a worker thread or a
/// namespace-scope initialiser.
inline Exec gpu_exec(int device = 0) {
    if (!gpu_device_available()) {
        SKIP("no GPU device");
    }
#ifdef DMT_ENABLE_HIP
    return Exec::hip(device);
#else
    return Exec::cuda(device);
#endif
}
#endif

} // namespace dmt::test

/// One check on every backend of the build: TEST_CASE(title) tagged [cpu],
/// which runs `call` (a function or a lambda taking an Exec) with
/// Exec::cpu(), and in a GPU build TEST_CASE(title " (gpu)") tagged [gpu],
/// which runs it with gpu_exec().
#define DMT_CPU_TEST_(title, tags, ...)                                        \
    TEST_CASE(title, "[cpu]" tags) { (__VA_ARGS__)(::dmt::Exec::cpu()); }
#ifdef DMT_ENABLE_GPU
#define DMT_BACKEND_TEST(title, tags, ...)                                     \
    DMT_CPU_TEST_(title, tags, __VA_ARGS__)                                    \
    TEST_CASE(title " (gpu)", "[gpu]" tags) {                                  \
        (__VA_ARGS__)(::dmt::test::gpu_exec());                                \
    }
#else
#define DMT_BACKEND_TEST(title, tags, ...)                                     \
    DMT_CPU_TEST_(title, tags, __VA_ARGS__)
#endif
