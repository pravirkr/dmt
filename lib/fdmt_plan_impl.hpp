#pragma once

// Private: FDMTPlan's implementation. Declared here and defined in
// fdmt_plan.cpp (queries, shapes and the public forwarders),
// fdmt_plan_build.cpp (the tree and its merge plan) and
// fdmt_plan_noise.cpp (the noise model of every row).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/fdmt_box_weights.hpp"
#include "dmt/modes.hpp"

namespace dmt::plans {

class FDMTPlan::Impl {
public:
    Impl(float f_min,
         float f_max,
         SizeType nchans,
         SizeType nsamps,
         float tsamp,
         IndexType dt_max,
         IndexType dt_min,
         SizeType dt_step,
         std::string_view mode,
         SizeType subband_depth,
         double chan_dm             = 0.0,
         float subband_max_snr_loss = 0.0F);

    Impl(float f_min,
         float f_max,
         SizeType nchans,
         SizeType nsamps,
         float tsamp,
         const std::vector<IndexType>& dt_grid,
         std::string_view mode,
         SizeType subband_depth,
         double chan_dm             = 0.0,
         float subband_max_snr_loss = 0.0F);

    Impl(float f_min,
         float f_max,
         SizeType nchans,
         SizeType nsamps,
         float tsamp,
         const std::vector<float>& dm_grid,
         std::string_view mode,
         SizeType subband_depth,
         double chan_dm             = 0.0,
         float subband_max_snr_loss = 0.0F);

    ~Impl()                                = default;
    Impl(Impl&& other) noexcept            = default;
    Impl& operator=(Impl&& other) noexcept = default;
    Impl(const Impl& other)                = default;
    Impl& operator=(const Impl& other)     = default;

    SizeType get_max_fuse_levels() const noexcept {
        return m_subband_depth == 0 ? m_niters : m_niters - m_subband_depth - 1;
    }
    FDMTComplexity get_complexity(bool use_box_smearing = true) const noexcept;
    std::vector<IndexType> get_dt_grid_final() const {
        return m_container.grids[m_niters][0].dt_grid;
    }
    std::vector<float> get_dm_grid_final() const;
    void smearing_row(SizeType level,
                      SizeType coord_idx,
                      std::span<float> out) const noexcept;
    std::vector<float> get_smearing_grid_final() const;

    /**
     * @brief Per-channel input shift that places a synthetic pulse on a DM
     * trial (algorithms::add_frb_track() puts channel c at toffset +
     * trace_dm(dm_idx)[c]).
     *
     * A merge sums tail[k] + head[k - delay], so walking down from the root the
     * head child must hold the pulse `delay` samples earlier and the tail child
     * at the same place; a merge with dt < 0 swaps the two roles, and a copied
     * subband forwards its place. Level 0 subtracts the lag of its box's
     * oldest sample: |dt|, or lag + s on a chan_dm plan.
     */
    std::vector<IndexType> trace_dm(SizeType dm_idx) const;
    /**
     * @brief Variance of a boxcar matched filter of width @p w convolved with
     * one channel's own intra-channel smearing kernel of width L_c =
     * `smearing_row[c] + 1` samples, weighted by the channel's box-mean weight
     * round(2^b / L_c) * 2^-b and summed over channels: sum_c weight_c^2 *
     * V(L_c, w), with V the trapezoid sum of squares of the box (x) boxcar
     * kernel.
     */
    float variance_from_smearing_row(
        const float* smearing_row,
        float w,
        std::span<const uint8_t> kill_mask) const noexcept;
    SizeType max_box_s() const noexcept { return m_container.level0_max_box_s; }
    SizeType get_box_fraction_bits() const noexcept {
        return algorithms::detail::box_fraction_bits(max_box_s());
    }
    SizeType get_box_mean_bits() const noexcept {
        return algorithms::detail::box_mean_bits(max_box_s() + 1);
    }
    std::vector<uint32_t> get_box_weights() const;
    static bool is_active(std::span<const uint8_t> kill_mask,
                          SizeType c) noexcept {
        return kill_mask.empty() || kill_mask[c] != 0;
    }
    void check_noise_args(SizeType boxcar_width,
                          std::span<const uint8_t> kill_mask) const;
    // Active channels in [begin, end).
    static SizeType count_active(std::span<const uint8_t> kill_mask,
                                 SizeType begin,
                                 SizeType end) noexcept;
    float get_effective_variance(SizeType dm_idx,
                                 SizeType boxcar_width,
                                 bool use_box_smearing,
                                 std::span<const uint8_t> kill_mask) const;
    std::vector<float>
    get_effective_variance_grid(SizeType boxcar_width,
                                bool use_box_smearing,
                                std::span<const uint8_t> kill_mask) const;
    std::vector<float>
    get_subband_variance_grid(SizeType level,
                              SizeType subband,
                              SizeType boxcar_width,
                              bool use_box_smearing,
                              std::span<const uint8_t> kill_mask) const;
    SizeType get_dmt_ndms() const noexcept {
        return m_container.state_shape[m_niters].ncoords;
    }
    SizeType get_dmt_nsamps() const noexcept {
        return m_container.state_shape[m_niters].nsamps;
    }
    SizeType get_dmt_size() const noexcept {
        return m_container.state_shape[m_niters].nelements;
    }
    SizeType get_buffer_size() const noexcept {
        return m_container.get_buffer_size();
    }
    SizeType get_history_size() const noexcept {
        // Level 0 reads at most dt0_max samples before a block: the raw
        // input history of every channel.
        return m_nchans * m_container.state_shape[0].dt_max;
    }
    SizeType get_fft_overlap() const noexcept {
        const auto overlap = static_cast<SizeType>(
            std::max(std::abs(m_dt_min), std::abs(m_dt_max)));
        // chan_dm plans: the level-0 boxes reach further back (the causal
        // delay), so the history must cover the whole support.
        return m_container.level0_boxes.empty()
                   ? overlap
                   : std::max(overlap, m_fft_support);
    }
    // Longest delay any root coordinate applies to any input sample, in the
    // Fourier engines' convention: a level-0 node spans shifts [0, |dt|] and
    // a merge adds `delay` to its head, so span = max(tail, delay + head).
    SizeType compute_fft_support() const;
    SizeType compute_fft_size() const;
    SizeType get_fft_n_bins() const noexcept { return (m_fft_size / 2) + 1; }
    SizeType get_max_shift() const noexcept {
        SizeType max_s = m_container.state_shape[0].dt_max;
        for (SizeType i_iter = 1; i_iter <= m_niters; ++i_iter) {
            for (const auto& coord : m_container.coordinates_sum[i_iter]) {
                max_s = std::max(max_s, coord.delay);
            }
        }
        return max_s;
    }

    std::string summary(std::string_view prefix) const;

    // Data members: FDMTPlan's getters read them directly.
    float m_f_min;
    float m_f_max;
    SizeType m_nchans;
    SizeType m_nsamps;
    float m_tsamp;
    IndexType m_dt_max;
    IndexType m_dt_min;
    SizeType m_dt_step;
    FDMTMode m_mode;
    SizeType m_subband_depth{0};
    double m_chan_dm{0.0};
    float m_subband_max_snr_loss{0.0F};
    bool m_is_custom_grid{false};
    std::vector<IndexType> m_dt_grid_target;

    float m_df{};
    SizeType m_niters{};
    FDMTPlanContainer m_container;
    SizeType m_fft_support{};
    SizeType m_fft_size{};

    void validate_band() const;

    void validate_inputs() const;

    /// One subband of the merge tree at one level (see FDMTCoordGrid).
    struct TreeNode {
        SizeType chan_begin;
        SizeType chan_end;
        SizeType tail;
        SizeType head;
        bool staggered;
    };

    /// The merge tree, level 0 (channels) to m_niters (the band). The band
    /// is halved top-down, the lower child taking the extra channel of an
    /// odd count; a single channel above level 0 is copied. Depths
    /// 1..m_subband_depth gain the staggered merges of adjacent subbands of
    /// different parents, after the tree subbands of their level.
    std::vector<std::vector<TreeNode>> build_tree() const;

    float chan_freq(SizeType chan) const noexcept {
        return (m_df * static_cast<float>(chan)) + m_f_min;
    }

    /// Lower edge, split and upper edge (MHz) of a merge or copy node.
    std::array<float, 3> node_freqs(const TreeNode& node,
                                    const std::vector<TreeNode>& prev) const;

    std::vector<std::vector<std::vector<IndexType>>> determine_active_grids(
        const std::vector<std::vector<TreeNode>>& tree) const;

    void configure_plan();

    void
    make_plan_iter0(const std::vector<std::vector<IndexType>>& active_level0);

    /// chan_dm != 0: the level-0 boxes, their sweep order, the causal delay
    /// and the level-0 extent (state_shape[0].dt_max).
    void make_level0_boxes();
    void select_search_rows();

    void make_plan(SizeType i_iter,
                   const std::vector<std::vector<TreeNode>>& tree,
                   const std::vector<std::vector<IndexType>>& active_level);

    std::vector<double> variance_dp(float box_w_f,
                                    std::span<const uint8_t> kill_mask,
                                    SizeType chan_begin,
                                    SizeType chan_end,
                                    SizeType top_level) const;
};

} // namespace dmt::plans
