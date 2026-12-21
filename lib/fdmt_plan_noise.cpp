#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/fdmt_box_weights.hpp"
#include "dmt/fdmt_variance.hpp"

#include "fdmt_plan_impl.hpp"

// FDMTPlan: the noise model (variance of every row, box weights).

namespace dmt::plans {

float FDMTPlan::Impl::variance_from_smearing_row(
    const float* smearing_row,
    float w,
    std::span<const uint8_t> kill_mask,
    SizeType chan_begin,
    SizeType chan_end) const noexcept {
    // Each channel's level-0 box of L samples carries the box-mean
    // weight round(2^b / L) * 2^-b (see get_box_fraction_bits()).
    // Killed channels read as zero and add nothing.
    const auto bits  = get_box_fraction_bits();
    const double inv = std::ldexp(1.0, -static_cast<int>(bits));
    double total_var = 0.0;
    for (SizeType c = chan_begin; c < chan_end; ++c) {
        if (!is_active(kill_mask, c)) {
            continue;
        }
        const auto box_len = static_cast<SizeType>(smearing_row[c]) + 1;
        const double weight =
            static_cast<double>(algorithms::detail::box_weight(box_len, bits)) *
            inv;
        total_var += algorithms::detail::fdmt_box_variance(box_len, w, weight);
    }
    return static_cast<float>(total_var);
}

std::vector<uint32_t> FDMTPlan::Impl::get_box_weights() const {
    const auto bits    = get_box_fraction_bits();
    const auto box_max = max_box_s() + 1;
    std::vector<uint32_t> weights(box_max);
    for (SizeType len = 1; len <= box_max; ++len) {
        weights[len - 1] = algorithms::detail::box_weight(len, bits);
    }
    return weights;
}

void FDMTPlan::Impl::check_kill_mask(std::span<const uint8_t> kill_mask) const {
    if (!kill_mask.empty() && kill_mask.size() != m_nchans) {
        throw std::invalid_argument(
            fmt::format("FDMTPlan: kill_mask size={} must be 0 or "
                        "nchans={}",
                        kill_mask.size(), m_nchans));
    }
}

SizeType FDMTPlan::Impl::count_active(std::span<const uint8_t> kill_mask,
                                      SizeType begin,
                                      SizeType end) noexcept {
    SizeType n = 0;
    for (SizeType c = begin; c < end; ++c) {
        n += is_active(kill_mask, c) ? 1 : 0;
    }
    return n;
}

float FDMTPlan::Impl::get_effective_variance(
    SizeType dm_idx,
    SizeType boxcar_width,
    bool use_box_smearing,
    std::span<const uint8_t> kill_mask) const {
    if (boxcar_width == 0) {
        throw std::invalid_argument("boxcar_width must be greater than 0");
    }
    const auto ndms = get_dmt_ndms();
    if (dm_idx >= ndms) {
        throw std::out_of_range("dm_idx " + std::to_string(dm_idx) +
                                " out of range [0, " + std::to_string(ndms) +
                                ")");
    }
    check_kill_mask(kill_mask);
    const float w = static_cast<float>(boxcar_width);
    if (!use_box_smearing) {
        return static_cast<float>(count_active(kill_mask, 0, m_nchans)) * w;
    }
    std::vector<float> row(m_nchans, 0.0F);
    if (m_niters > 0) {
        smearing_row(m_niters, dm_idx, row);
    }
    return variance_from_smearing_row(row.data(), w, kill_mask);
}

float FDMTPlan::Impl::get_effective_sigma(
    SizeType dm_idx,
    SizeType boxcar_width,
    bool use_box_smearing,
    std::span<const uint8_t> kill_mask) const {
    return std::sqrt(get_effective_variance(dm_idx, boxcar_width,
                                            use_box_smearing, kill_mask));
}

std::vector<float> FDMTPlan::Impl::get_effective_variance_grid(
    SizeType boxcar_width,
    bool use_box_smearing,
    std::span<const uint8_t> kill_mask) const {
    if (boxcar_width == 0) {
        throw std::invalid_argument("boxcar_width must be greater than 0");
    }
    check_kill_mask(kill_mask);
    const auto ndms = get_dmt_ndms();
    std::vector<float> grid(ndms, 0.0F);
    const auto w = static_cast<float>(boxcar_width);
    if (!use_box_smearing) {
        std::ranges::fill(
            grid, static_cast<float>(count_active(kill_mask, 0, m_nchans)) * w);
        return grid;
    }
    if (m_niters == 0 || m_nchans == 0) {
        const auto active = count_active(kill_mask, 0, m_nchans);
        const auto bits   = get_box_fraction_bits();
        const double inv  = std::ldexp(1.0, -static_cast<int>(bits));
        const double weight =
            static_cast<double>(algorithms::detail::box_weight(1, bits)) * inv;
        const float val = static_cast<float>(
            static_cast<double>(active) *
            algorithms::detail::fdmt_box_variance(1, w, weight));
        std::ranges::fill(grid, val);
        return grid;
    }
    // Bottom-up double DP across the FDMT tree: O(sum ncoords) instead of
    // O(ndms * nchans), matching variance_from_smearing_row() to float32.
    const auto bits   = get_box_fraction_bits();
    const double inv  = std::ldexp(1.0, -static_cast<int>(bits));
    const auto box_w  = get_box_weights();
    const auto& boxes = m_container.level0_boxes;
    const auto& c0    = m_container.coordinates[0];
    std::vector<double> cur(c0.size(), 0.0);
    for (SizeType idx = 0; idx < c0.size(); ++idx) {
        const auto& coord = c0[idx];
        const auto chan   = coord.i_sub;
        if (chan >= m_nchans || !is_active(kill_mask, chan) ||
            coord.i_dt >= m_container.grids[0][chan].dt_grid.size()) {
            continue;
        }
        const auto smear_len =
            boxes.empty() ? static_cast<SizeType>(std::abs(
                                m_container.grids[0][chan].dt_grid[coord.i_dt]))
                          : static_cast<SizeType>(boxes[idx].s);
        const SizeType box_len = smear_len + 1;
        const double weight =
            static_cast<double>(
                box_len <= box_w.size()
                    ? box_w[box_len - 1]
                    : algorithms::detail::box_weight(box_len, bits)) *
            inv;
        cur[idx] = algorithms::detail::fdmt_box_variance(box_len, w, weight);
    }
    std::vector<double> next;
    for (SizeType l = 1; l <= m_niters; ++l) {
        const auto& coords = m_container.coordinates[l];
        next.resize(coords.size());
        for (SizeType idx = 0; idx < coords.size(); ++idx) {
            const auto& c = coords[idx];
            double s      = 0.0;
            if (c.i_coord_tail != SIZE_MAX) {
                s += cur[c.i_coord_tail];
            }
            if (c.i_coord_head != SIZE_MAX) {
                s += cur[c.i_coord_head];
            }
            next[idx] = s;
        }
        cur.swap(next);
    }
    for (SizeType i = 0; i < ndms; ++i) {
        grid[i] = static_cast<float>(cur[i]);
    }
    return grid;
}

std::vector<float> FDMTPlan::Impl::get_effective_sigma_grid(
    SizeType boxcar_width,
    bool use_box_smearing,
    std::span<const uint8_t> kill_mask) const {
    auto grid =
        get_effective_variance_grid(boxcar_width, use_box_smearing, kill_mask);
    for (auto& v : grid) {
        v = std::sqrt(v);
    }
    return grid;
}

std::vector<float> FDMTPlan::Impl::get_subband_variance_grid(
    SizeType level,
    SizeType subband,
    SizeType boxcar_width,
    bool use_box_smearing,
    std::span<const uint8_t> kill_mask) const {
    if (boxcar_width == 0) {
        throw std::invalid_argument("boxcar_width must be greater than 0");
    }
    check_kill_mask(kill_mask);
    if (level > m_niters) {
        throw std::out_of_range(fmt::format(
            "FDMTPlan: level {} out of range [0, {}]", level, m_niters));
    }
    const auto& grids = m_container.grids[level];
    if (subband >= grids.size()) {
        throw std::out_of_range(
            fmt::format("FDMTPlan: subband {} out of range [0, {}) at "
                        "level {}",
                        subband, grids.size(), level));
    }
    const auto& g = grids[subband];
    const auto w  = static_cast<float>(boxcar_width);
    std::vector<float> out(g.ndt, 0.0F);
    if (!use_box_smearing) {
        std::ranges::fill(out, static_cast<float>(count_active(
                                   kill_mask, g.chan_begin, g.chan_end)) *
                                   w);
        return out;
    }
    // Bottom-up double DP through `level`, restricting level-0 active channels
    // to [g.chan_begin, g.chan_end).
    const auto bits   = get_box_fraction_bits();
    const double inv  = std::ldexp(1.0, -static_cast<int>(bits));
    const auto box_w  = get_box_weights();
    const auto& boxes = m_container.level0_boxes;
    const auto& c0    = m_container.coordinates[0];
    std::vector<double> cur(c0.size(), 0.0);
    for (SizeType idx = 0; idx < c0.size(); ++idx) {
        const auto& coord = c0[idx];
        const auto chan   = coord.i_sub;
        if (chan < g.chan_begin || chan >= g.chan_end ||
            !is_active(kill_mask, chan) ||
            coord.i_dt >= m_container.grids[0][chan].dt_grid.size()) {
            continue;
        }
        const auto smear_len =
            boxes.empty() ? static_cast<SizeType>(std::abs(
                                m_container.grids[0][chan].dt_grid[coord.i_dt]))
                          : static_cast<SizeType>(boxes[idx].s);
        const SizeType box_len = smear_len + 1;
        const double weight =
            static_cast<double>(
                box_len <= box_w.size()
                    ? box_w[box_len - 1]
                    : algorithms::detail::box_weight(box_len, bits)) *
            inv;
        cur[idx] = algorithms::detail::fdmt_box_variance(box_len, w, weight);
    }
    std::vector<double> next;
    for (SizeType l = 1; l <= level; ++l) {
        const auto& coords = m_container.coordinates[l];
        next.resize(coords.size());
        for (SizeType idx = 0; idx < coords.size(); ++idx) {
            const auto& c = coords[idx];
            double s      = 0.0;
            if (c.i_coord_tail != SIZE_MAX) {
                s += cur[c.i_coord_tail];
            }
            if (c.i_coord_head != SIZE_MAX) {
                s += cur[c.i_coord_head];
            }
            next[idx] = s;
        }
        cur.swap(next);
    }
    for (SizeType d = 0; d < g.ndt; ++d) {
        out[d] = static_cast<float>(cur[g.coord_offset + d]);
    }
    return out;
}

} // namespace dmt::plans
