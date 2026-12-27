#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/bit_pack_utils.hpp"
#include "lib/internal/fdmt_box_weights.hpp"
#include "lib/internal/fdmt_chunk.hpp"
#include "lib/internal/fdmt_tree.hpp"

// Narrow-integer FDMT tree state (the `int_tree` constructor parameter),
// shared by the CPU and CUDA backends so both pick identical per-level
// storage types.

namespace dmt::algorithms::detail {

/// Storage type of one FDMT tree level. Ordered by width: a level is never
/// narrower than the level before it.
enum class FDMTLevelType : uint8_t { kU8 = 0, kU16 = 1, kF32 = 2 };

/**
 * @brief Largest value of every tree level (index l), saturated: `leaf(s)`
 * bounds a level-0 box of s + 1 samples, and a merge adds the bounds of its
 * tail and head.
 */
template <typename Leaf>
[[nodiscard]] std::vector<uint64_t> tree_level_max(const plans::FDMTPlan& plan,
                                                   const Leaf& leaf) {
    const auto& pc        = plan.get_container();
    const SizeType niters = plan.get_niters();
    std::vector<uint64_t> prev(pc.state_shape[0].ncoords, 0U);
    for (const auto& grid : pc.grids[0]) {
        for (SizeType i_dt = 0; i_dt < grid.ndt; ++i_dt) {
            prev[grid.coord_offset + i_dt] =
                leaf(level0_box_span(pc, grid, i_dt));
        }
    }
    std::vector<uint64_t> level_max(niters + 1, 0U);
    level_max[0] = prev.empty() ? 0U : *std::ranges::max_element(prev);
    for (SizeType l = 1; l <= niters; ++l) {
        const auto& coords = pc.coordinates[l];
        std::vector<uint64_t> cur(coords.size(), 0U);
        for (SizeType k = 0; k < coords.size(); ++k) {
            cur[k] = prev[coords[k].i_coord_tail];
            if (coords[k].i_coord_head != SIZE_MAX) {
                const uint64_t head = prev[coords[k].i_coord_head];
                cur[k] += std::min(head, std::numeric_limits<uint64_t>::max() -
                                             cur[k]);
            }
        }
        if (!cur.empty()) {
            level_max[l] = *std::ranges::max_element(cur);
        }
        prev.swap(cur);
    }
    return level_max;
}

/**
 * @brief Per-level storage types for packed `nbits` input with int_tree.
 *
 * The exact max value of every coordinate is propagated through the plan's
 * DAG (level 0: with box smearing the rounded box mean of maxval samples in
 * units of 2^-F, see fdmt_box_weights.hpp, else maxval; then bound(tail) +
 * bound(head)), and a level is stored as uint8/uint16 only if its largest
 * bound fits. Integer levels hold exact integers; the int -> float
 * conversion scales by 2^-F, which commutes with float rounding, so the
 * integer path equals the float path (int_tree off, same packed input)
 * bit-for-bit.
 * The root level is always float (it is the output). The engines keep
 * every level below the root in one of two state halves, alternating, so
 * any mix of storage types is laid out safely.
 */
inline std::vector<FDMTLevelType> int_tree_level_types(
    const plans::FDMTPlan& plan, bool use_box_smearing, SizeType nbits) {
    const uint64_t maxval  = bit_pack_utils::max_sample_value(nbits);
    const SizeType scale_f = plan.get_box_mean_bits();
    const auto level_max   = tree_level_max(plan, [&](SizeType s) -> uint64_t {
        return use_box_smearing
                   ? box_round_apply<uint64_t>(maxval * (s + 1),
                                               box_round(s + 1, scale_f))
                   : maxval;
    });
    std::vector<FDMTLevelType> types(level_max.size());
    auto widest = FDMTLevelType::kU8;
    for (SizeType l = 0; l < types.size(); ++l) {
        widest =
            std::max(widest, level_max[l] <= 0xFF     ? FDMTLevelType::kU8
                             : level_max[l] <= 0xFFFF ? FDMTLevelType::kU16
                                                      : FDMTLevelType::kF32);
        types[l] = widest;
    }
    types.back() = FDMTLevelType::kF32;
    return types;
}

/**
 * @brief Exact maximum integer coordinate of every FDMT tree level (index l)
 * for packed `nbits` search (using the plan's exact dyadic level-0 weights
 * `get_box_weights()`), saturating at `UINT64_MAX` if `nbits >= 32` or on
 * `uint64_t` overflow.
 */
[[nodiscard]] inline std::vector<uint64_t> int_search_level_max(
    const plans::FDMTPlan& plan, bool use_box_smearing, SizeType nbits) {
    if (nbits == 0 || nbits >= 32) {
        return std::vector<uint64_t>(plan.get_niters() + 1,
                                     std::numeric_limits<uint64_t>::max());
    }
    const uint64_t maxval = bit_pack_utils::max_sample_value(nbits);
    const auto weights    = plan.get_box_weights();
    return tree_level_max(plan, [&](SizeType s) -> uint64_t {
        return use_box_smearing ? sat_mul(sat_mul(maxval, s + 1), weights[s])
                                : maxval;
    });
}

/**
 * @brief Exact maximum merged integer coordinate across all FDMT tree levels
 * for packed `nbits` search (the largest of int_search_level_max()),
 * saturating at `UINT64_MAX` if `nbits >= 32` or on `uint64_t` overflow.
 */
[[nodiscard]] inline uint64_t max_int_search_sample(const plans::FDMTPlan& plan,
                                                    bool use_box_smearing,
                                                    SizeType nbits) {
    const auto level_max = int_search_level_max(plan, use_box_smearing, nbits);
    return *std::ranges::max_element(level_max);
}

/**
 * @brief True when every tree coordinate of packed `nbits` search (using the
 * plan's exact dyadic level-0 weights `get_box_weights()`) fits in
 * `uint32_t`.
 *
 * No headroom is needed: the bound is the exact maximum, not an estimate.
 * Level 0 holds maxval * L * w(L) for integer weights w (the search keeps the
 * level-0 boxes unrounded on the 2^-B scale), and each coordinate above is
 * the plain sum of its tail and head. Values that exceed a coordinate's own
 * range never live in `uint32_t`: the direct levels' running sums wrap modulo
 * 2^32 and only their differences (a coordinate) are used, and the boxcar
 * search over root rows keeps `uint64_t` prefix sums.
 */
inline bool int_search_fits_u32(const plans::FDMTPlan& plan,
                                bool use_box_smearing,
                                SizeType nbits) {
    return nbits < 32 &&
           max_int_search_sample(plan, use_box_smearing, nbits) <=
               static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
}

} // namespace dmt::algorithms::detail
