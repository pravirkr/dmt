#pragma once

/**
 * @file types.hpp
 * @brief Common type definitions and astrophysical dispersion constants.
 */

#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace dmt {

// Basic Type Definitions
using SizeType    = std::size_t;    // Common size type
using IndexType   = std::ptrdiff_t; // Common index type (for signed indexing)
using ComplexType = std::complex<float>;

// Constants for dispersion calculations, in s MHz^2 cm^3 / pc. All are double:
// convert explicitly where a float is needed.
// Every dmt engine uses kDispConst = kDispConstMT (TEMPO2). When matching
// PRESTO / DSPSR / PSRCHIVE ephemerides (which use kDispConstSI), convert via
// DM_dmt = DM_SI * (kDispConstSI / kDispConstMT).
inline constexpr double kDispCoeff = -2.0;
inline constexpr double kDispConstLK =
    4.1488080e3; // L&K Handbook of Pulsar Astronomy
inline constexpr double kDispConstMT =
    1.0 / 2.41e-4; // TEMPO2, Manchester&Taylor (1972)
inline constexpr double kDispConstSI = 4.1488064e3; // SI value, Kulkarni (2020)
inline constexpr double kDispConst   = kDispConstMT;

/**
 * @brief Dispersion delay in seconds of `f_lo_mhz` behind `f_hi_mhz`.
 *
 * Uses the library's constant (1 / 2.41e-4 s MHz^2 cm^3 / pc, the TEMPO2
 * convention of kDispConst), in double precision, as Python's
 * `dmtlib.dispersion_delay`. `f_hi_mhz` = +infinity gives the delay from
 * infinite frequency. FDMTPlan frequencies are channel edges: a candidate's
 * f_low_mhz / f_high_mhz are its subband's lower and upper edges.
 */
[[nodiscard]] constexpr double
dispersion_delay(double dm, double f_lo_mhz, double f_hi_mhz) noexcept {
    // An infinite f_hi_mhz is recognised by its bits: under -ffast-math
    // (-ffinite-math-only) arithmetic on an infinity is undefined.
    constexpr uint64_t kAbs = 0x7FFFFFFFFFFFFFFFULL;
    constexpr uint64_t kInf = 0x7FF0000000000000ULL;
    const double inv_hi     = (std::bit_cast<uint64_t>(f_hi_mhz) & kAbs) == kInf
                                  ? 0.0
                                  : 1.0 / (f_hi_mhz * f_hi_mhz);
    return kDispConst * dm * ((1.0 / (f_lo_mhz * f_lo_mhz)) - inv_hi);
}

template <typename T>
concept IntegralDataType = std::is_integral_v<T>;

/// One-byte integer types: char, signed char (int8_t) and unsigned char
/// (uint8_t), the raw bytes CohFDMT::execute() reads. bool, char8_t and
/// cv-qualified types are excluded.
template <typename T>
concept ByteDataType = std::is_integral_v<T> && sizeof(T) == 1 &&
                       std::is_same_v<T, std::remove_cv_t<T>> &&
                       !std::is_same_v<T, bool> && !std::is_same_v<T, char8_t>;

/**
 * @brief FDMT mode for the FDMT tree.
 */
enum class FDMTMode : uint8_t { kFull = 0, kValid = 1, kRoll = 2 };

/**
 * @brief Thrown when a configuration requires more memory than its
 * `max_memory_bytes` budget allows.
 *
 * Derives from `std::invalid_argument`, so callers catching
 * `std::invalid_argument` continue to catch it; callers that want to
 * distinguish an over-budget error from an invalid configuration can catch
 * `MemoryBudgetError` and inspect required_bytes() and budget_bytes().
 */
class MemoryBudgetError : public std::invalid_argument {
public:
    MemoryBudgetError(const std::string& message,
                      SizeType required_bytes,
                      SizeType budget_bytes)
        : std::invalid_argument(message),
          m_required_bytes(required_bytes),
          m_budget_bytes(budget_bytes) {}

    /// @brief Budgeted bytes the rejected configuration requires.
    [[nodiscard]] SizeType required_bytes() const noexcept {
        return m_required_bytes;
    }
    /// @brief The caller's `max_memory_bytes` budget that was exceeded.
    [[nodiscard]] SizeType budget_bytes() const noexcept {
        return m_budget_bytes;
    }

private:
    SizeType m_required_bytes;
    SizeType m_budget_bytes;
};

} // namespace dmt
