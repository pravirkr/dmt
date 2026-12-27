#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/common/types.hpp"

#include "lib/internal/fdmt_variance.hpp"
#include "lib/internal/kadane_plan.hpp"
#include "lib/internal/kadane_simd.hpp"

#include "test_helpers.hpp"

namespace dmt::kadane_test {

struct SyntheticPlaneTables {
    std::vector<uint32_t> widths;
    std::vector<float> raw_thresh;
    std::vector<float> inv_sigma;
    std::vector<double> int_mean;
    std::vector<uint64_t> int_thresh;
    SizeType n_rows     = 0;
    double integer_unit = 1.0;
};

/// Build exact analytical row tables matching `make_boxcar_plans()` for rows
/// with specified `(leaf_len, n_active_chans)`.
inline SyntheticPlaneTables
make_synthetic_tables(std::span<const uint32_t> widths,
                      bool use_trapezoid,
                      float detect_thresh,
                      float noise_sigma,
                      std::span<const std::pair<SizeType, SizeType>> row_specs,
                      bool packed       = false,
                      double input_mean = 0.0,
                      int scale_bits    = 0) {
    SyntheticPlaneTables out;
    out.widths.assign(widths.begin(), widths.end());
    out.n_rows         = row_specs.size();
    out.integer_unit   = std::ldexp(1.0, -scale_bits);
    const double scale = std::ldexp(1.0, scale_bits);
    const SizeType nf  = widths.size();

    out.raw_thresh.resize(out.n_rows * nf);
    out.inv_sigma.resize(out.n_rows * nf);
    if (packed) {
        out.int_mean.resize(out.n_rows * nf);
        out.int_thresh.resize(out.n_rows * nf);
    }

    for (SizeType r = 0; r < out.n_rows; ++r) {
        const auto [leaf_len, n_chans] = row_specs[r];
        if (n_chans == 0) {
            for (SizeType f = 0; f < nf; ++f) {
                out.inv_sigma[(r * nf) + f] = 0.0F;
                out.raw_thresh[(r * nf) + f] =
                    std::numeric_limits<float>::max();
                if (packed) {
                    out.int_mean[(r * nf) + f]   = 0.0;
                    out.int_thresh[(r * nf) + f] = UINT64_MAX;
                }
            }
            continue;
        }
        const double weight      = 1.0 / static_cast<double>(leaf_len);
        const double mean_weight = static_cast<double>(n_chans) *
                                   static_cast<double>(leaf_len) * weight;
        for (SizeType f = 0; f < nf; ++f) {
            const uint32_t w = widths[f];
            const uint32_t we =
                use_trapezoid ? kadane::trapezoid_edge_width(w) : 0U;
            const double var = static_cast<double>(n_chans) *
                               algorithms::detail::fdmt_trapezoid_variance(
                                   leaf_len, w, we, weight);
            const double sigma =
                static_cast<double>(noise_sigma) * std::sqrt(var);
            out.inv_sigma[(r * nf) + f] = static_cast<float>(1.0 / sigma);
            out.raw_thresh[(r * nf) + f] =
                static_cast<float>(static_cast<double>(detect_thresh) * sigma);
            if (packed) {
                const double fw = we == 0U ? static_cast<double>(w)
                                           : static_cast<double>(2U * (w - we));
                const double mean = input_mean * mean_weight * fw * scale;
                const double cutoff =
                    std::ceil(mean + (static_cast<double>(detect_thresh) *
                                      sigma * scale));
                out.int_mean[(r * nf) + f] = mean;
                out.int_thresh[(r * nf) + f] =
                    static_cast<uint64_t>(std::max(1.0, cutoff));
            }
        }
    }
    return out;
}

/// Whether some width, summed exactly (double for float samples, uint64_t for
/// integer ones), reaches its threshold at a time in [t0, t0 + tile_len).
template <class Stream, class Thresholds>
bool exact_tile_has_hit(const Stream& stream,
                        SizeType t0,
                        SizeType tile_len,
                        std::span<const uint32_t> widths,
                        bool use_trapezoid,
                        const Thresholds& row_thr,
                        SizeType warmup = 0) {
    constexpr bool kFloat =
        std::is_floating_point_v<std::ranges::range_value_t<Stream>>;
    static_assert(
        kFloat ==
        std::is_floating_point_v<std::ranges::range_value_t<Thresholds>>);
    using Sum = std::conditional_t<kFloat, double, uint64_t>;
    std::vector<Sum> prefix(stream.size() + 1, Sum{0});
    for (SizeType i = 0; i < stream.size(); ++i) {
        prefix[i + 1] = prefix[i] + static_cast<Sum>(stream[i]);
    }
    const SizeType t_end = std::min<SizeType>(stream.size(), t0 + tile_len);
    for (SizeType f = 0; f < widths.size(); ++f) {
        const uint32_t w = widths[f];
        const uint32_t we =
            use_trapezoid ? kadane::trapezoid_edge_width(w) : 0U;
        const auto thr = static_cast<Sum>(row_thr[f]);
        for (SizeType t = t0; t < t_end; ++t) {
            if (t + 1 < static_cast<SizeType>(w) || t < warmup + w - 1) {
                continue;
            }
            Sum sum = prefix[t + 1] - prefix[t + 1 - w];
            if (we > 0U) {
                sum += prefix[t + 1 - we] - prefix[t + 1 - w + we];
            }
            if (sum >= thr) {
                return true;
            }
        }
    }
    return false;
}

/// Requires the bias of `row` to be positive and `cuts` (one per bucket) to be
/// lossless for `row_thr`: finite, non-negative and below the exact bound of
/// every width in the bucket. With `may_clamp`, a bucket with a bound <= 0 (its
/// thresholds fell too far below the ones the bias is for) must have cut 0,
/// which always triggers.
inline void check_cut_bounds(const kadane::KadaneGatePlan& plan,
                             SizeType row,
                             std::span<const uint32_t> widths,
                             bool use_trapezoid,
                             std::span<const float> row_thr,
                             std::span<const float> cuts,
                             bool may_clamp = false) {
    for (SizeType k = 0; k < plan.num_buckets; ++k) {
        const float b = plan.row_bias(k, row);
        REQUIRE(test::finite_bits(b));
        REQUIRE(b > 0.0F);
        REQUIRE(test::finite_bits(cuts[k]));
        REQUIRE(cuts[k] >= 0.0F);
        for (uint32_t f = plan.buckets[k].f_lo; f < plan.buckets[k].f_hi; ++f) {
            const uint32_t w = widths[f];
            const uint32_t we =
                use_trapezoid ? kadane::trapezoid_edge_width(w) : 0U;
            const double thr = row_thr[f];
            const double exact_bound =
                we == 0U ? (thr - (static_cast<double>(b) * w))
                         : (0.5 *
                            (thr - (static_cast<double>(b) * (2U * (w - we)))));
            if (may_clamp && exact_bound <= 0.0) {
                REQUIRE(cuts[k] == 0.0F);
            } else {
                REQUIRE(static_cast<double>(cuts[k]) < exact_bound);
            }
        }
    }
}

/// kadane::scan_gate_tile_f32() of rows from `row_offset` on with the tables of
/// `plan`.
template <typename Backend = kadane::NativeBackend>
[[nodiscard]] inline uint32_t
scan_plan_f32(const kadane::KadaneGatePlan& plan,
              SizeType row_offset,
              SizeType n_rows,
              SizeType tile_len,
              const float* const* row_ptrs,
              float* state_c,
              SizeType state_stride,
              const SizeType* first_valid_t = nullptr,
              const float* lag_max_in       = nullptr,
              SizeType lag_stride           = 0,
              float* tile_max_out           = nullptr,
              SizeType max_out_stride       = 0) noexcept {
    if (row_offset >= plan.n_rows || plan.num_buckets == 0) {
        return 0U;
    }
    const SizeType eff_rows = std::min(n_rows, plan.n_rows - row_offset);
    return kadane::scan_gate_tile_f32<Backend>(
        plan.num_buckets, eff_rows, tile_len, row_ptrs,
        plan.bias.data() + row_offset, plan.row_stride,
        plan.cut.data() + row_offset, plan.row_stride, state_c, state_stride,
        first_valid_t, lag_max_in, lag_stride, tile_max_out, max_out_stride);
}

/// scan_plan_f32() for the int32 gate.
template <typename Backend = kadane::NativeBackend>
[[nodiscard]] inline uint32_t
scan_plan_i32(const kadane::KadaneGatePlan& plan,
              SizeType row_offset,
              SizeType n_rows,
              SizeType tile_len,
              const uint32_t* const* row_ptrs,
              int32_t* state_c,
              SizeType state_stride,
              const SizeType* first_valid_t = nullptr,
              const int32_t* lag_max_in     = nullptr,
              SizeType lag_stride           = 0,
              int32_t* tile_max_out         = nullptr,
              SizeType max_out_stride       = 0) noexcept {
    if (!plan.has_int32 || row_offset >= plan.n_rows || plan.num_buckets == 0) {
        return 0U;
    }
    const SizeType eff_rows = std::min(n_rows, plan.n_rows - row_offset);
    return kadane::scan_gate_tile_i32<Backend>(
        plan.num_buckets, eff_rows, tile_len, row_ptrs, plan.int_shift,
        plan.ibias.data() + row_offset, plan.row_stride,
        plan.icut.data() + row_offset, plan.row_stride, state_c, state_stride,
        first_valid_t, lag_max_in, lag_stride, tile_max_out, max_out_stride);
}

} // namespace dmt::kadane_test
