#pragma once

// Private: the CPU FDMTBoxcar engine (detail::make_fdmt_boxcar_cpu). The class
// is declared here and defined across:
// - fdmt_boxcar_cpu.cpp        (lifecycle, memory, block noise, dispatch)
// - fdmt_boxcar_cpu_prefix.cpp (kPrefix & kNone prefix-sum screen + scorer)
// - fdmt_boxcar_cpu_kadane.cpp (kKadane SIMD bound gate + lazy tile scorer)

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "dmt/boxcar.hpp"
#include "dmt/kadane_monoid.hpp"
#include "dmt/kadane_plan.hpp"
#include "dmt/kadane_simd.hpp"
#include "dmt/planned_vector.hpp"

namespace dmt::algorithms::detail::fdmt_boxcar_cpu {

using kadane::LagWindow;

inline constexpr SizeType kGateTile = 256;

/// Scoring tile: each tile rebuilds its running sums and screen minima over
/// the max_width - 1 lookback samples before it, so wide boxcars take longer
/// tiles (about 4x the lookback, 1024 to 4096 samples) to amortize that.
[[nodiscard]] inline SizeType scoring_tile(SizeType max_width) noexcept {
    SizeType tile = 1024;
    while (tile < 4096 && tile < 4 * max_width) {
        tile *= 2;
    }
    return tile;
}

class FDMTBoxcarCpuEngine final : public FDMTBoxcarEngine {
public:
    FDMTBoxcarCpuEngine(const plans::FDMTPlan& plan,
                        const BoxcarConfig& config,
                        const std::vector<plans::BoxcarPlanePlan>& planes,
                        const FDMTEngineConfig& cfg,
                        std::unique_ptr<BoxcarDriver> driver,
                        std::vector<std::pair<SizeType, SizeType>> kill_runs);

    CandidateResultView execute(std::span<const float> waterfall) override;
    CandidateDeviceResultView execute(DeviceSpan<const float> waterfall,
                                      Stream stream) override;
    CandidateResultView execute(std::span<const uint8_t> waterfall) override;
    CandidateDeviceResultView execute(DeviceSpan<const uint8_t> waterfall,
                                      Stream stream) override;
    using FDMTBoxcarEngine::execute_driven;
    CandidateResultView execute_driven(uint64_t first_sample,
                                       SizeType n,
                                       bool flush_end,
                                       uint64_t emit_from) override;
    CandidateDeviceResultView execute_driven(uint64_t first_sample,
                                             SizeType n,
                                             bool flush_end,
                                             uint64_t emit_from,
                                             Stream stream) override;
    CandidateDeviceResultView flush_device(Stream stream) override;
    CandidateResultView copy_result(Stream stream) override;
    CandidateResultView flush() override;
    [[nodiscard]] bool zero_blocks() const noexcept override;
    CandidateResultView execute_zero() override;
    void set_search_stop(uint64_t stop) noexcept override;
    void set_valid_nsamps(SizeType n_valid) noexcept override;
    [[nodiscard]] uint64_t stream_position() const noexcept override;
    [[nodiscard]] uint64_t search_latency() const noexcept override;
    [[nodiscard]] uint64_t open_begin_min() const noexcept override;
    [[nodiscard]] SizeType block_noise_bytes() const noexcept override;
    void enable_block_noise(
        std::shared_ptr<const std::vector<uint64_t>> support) override;
    void rescore_open_peaks(Stream stream) override;
    void push_block_noise(BlockNoise entry) override;
    void drop_block_noise() noexcept override;
    [[nodiscard]] uint64_t noise_catch_all_begin() const noexcept override;
    void reset_history(Stream stream) override;
    void consume(SizeType level, const FDMTSearchInput& input) override;
    using FDMTBoxcarEngine::allocate;
    void allocate(SizeType extra_budgeted) override;
    [[nodiscard]] FDMTBoxcarMemoryUsage memory_usage() const noexcept override;
    [[nodiscard]] SizeType chunk_nsamps() const noexcept override;
    [[nodiscard]] FDMTPath path() const noexcept override;
    [[nodiscard]] std::string search_path() const override;
    [[nodiscard]] std::string selected_path() const override;
    [[nodiscard]] SizeType direct_levels() const noexcept override;
    [[nodiscard]] SizeType fuse_levels() const noexcept override;
    [[nodiscard]] SizeType beam_state_bytes() const noexcept override;
    [[nodiscard]] BeamScalars default_beam_scalars() const noexcept override;
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override;
    void validate_beam_scalars(const BeamScalars& sc) const override;
    void import_beam_state(const void* src,
                           const BeamScalars& sc,
                           Stream s) override;
    void export_beam_state(void* dst, BeamScalars& sc, Stream s) const override;
    [[nodiscard]] const BlockNoiseRing* noise_ring() const noexcept override {
        return &m_noise_ring;
    }
    void
    restore_noise_ring(std::vector<BlockNoise> entries,
                       bool has_catch_all,
                       std::shared_ptr<const NoiseTables> catch_all) override {
        m_noise_ring.restore(std::move(entries), has_catch_all,
                             std::move(catch_all));
    }

private:
    /// Thresholds and inverse sigmas of a float row's tile: one table
    /// (`thr`, `inv`: the row's entries), or, when `mixed`, a table per
    /// sample and width chosen from the block ring (support: the row's
    /// support with every channel active).
    struct TileTables {
        const float* thr    = nullptr;
        const float* inv    = nullptr;
        bool mixed          = false;
        bool any_transition = false;
        uint64_t support    = 0;
        /// Packed input: integer cutoffs of the row (one table), and the
        /// screen's per-width minimum over the tile's tables (equal to
        /// `ithr` unless `mixed`).
        const uint64_t* ithr        = nullptr;
        const uint64_t* screen_ithr = nullptr;
    };

    /// Under mixed tables: the table of endpoint `sample` for width
    /// `width`, the first sample after it that may use another, and whether
    /// it is a conservative mask-transition table.
    struct SampleTable {
        const NoiseTables* table;
        uint64_t until;
        bool is_transition;
    };

    /// Incremental per-row prefix state within one consume_kadane() chunk.
    struct RowPrefixState {
        SizeType buf_base = 0; ///< chunk sample at prefix[lookback]
        SizeType valid_to =
            0; ///< prefix computed through chunk sample valid_to
        bool initialized = false;
    };

    [[nodiscard]] static const float* table_thr(const NoiseTables* t,
                                                const float* plane_row,
                                                SizeType row,
                                                SizeType filters) noexcept {
        return t == nullptr ? plane_row : t->thresh.data() + (row * filters);
    }
    [[nodiscard]] static const float* table_inv(const NoiseTables* t,
                                                const float* plane_row,
                                                SizeType row,
                                                SizeType filters) noexcept {
        return t == nullptr ? plane_row : t->inv_sigma.data() + (row * filters);
    }
    [[nodiscard]] static const uint64_t* table_ithr(const NoiseTables* t,
                                                    const uint64_t* plane_row,
                                                    SizeType row,
                                                    SizeType filters) noexcept {
        return t == nullptr ? plane_row
                            : t->integer_thresh.data() + (row * filters);
    }

    /// Calls f.operator()<T, C, Noise>() for this engine's row, carry and
    /// noise-ring types (as score()).
    template <typename F> void with_row_types(const F& f) const {
        if (m_config.input_nbits == 32) {
            f.template operator()<float, float, false>();
        } else if (m_noise_ring.enabled()) {
            if (m_carry32) {
                f.template operator()<uint64_t, uint32_t, true>();
            } else {
                f.template operator()<uint64_t, uint64_t, true>();
            }
        } else if (m_carry32) {
            f.template operator()<uint64_t, uint32_t, false>();
        } else {
            f.template operator()<uint64_t, uint64_t, false>();
        }
    }
    /// Runs task(0..ntasks) over rows [row_lo, row_hi): on the calling thread
    /// when the search gave it a scratch slot, statically shared for the rows
    /// of one plane, else in chunks of `chunk`.
    template <typename F>
    void run_row_tasks(SizeType ntasks,
                       SizeType row_lo,
                       SizeType row_hi,
                       bool serial,
                       int chunk,
                       const F& task) const {
        if (serial) {
            for (SizeType t = 0; t < ntasks; ++t) {
                task(t);
            }
        } else if (m_row_plane[row_lo] == m_row_plane[row_hi - 1]) {
#pragma omp parallel for num_threads(m_threads) schedule(static)
            for (SizeType t = 0; t < ntasks; ++t) {
                task(t);
            }
        } else {
#pragma omp parallel for num_threads(m_threads) schedule(dynamic, chunk)
            for (SizeType t = 0; t < ntasks; ++t) {
                task(t);
            }
        }
    }
    /// One block: commits its noise entry, runs `search`, moves the stream
    /// from `first` to first + n and returns the result. A throw restores
    /// the noise ring and the position.
    template <typename Search>
    CandidateResultView run_search(uint64_t first,
                                   SizeType n,
                                   const Search& search,
                                   bool flush_end     = false,
                                   uint64_t emit_from = 0);

    // Core result, noise-ring, and staging helpers (fdmt_boxcar_cpu.cpp)
    void begin_result(SizeType samples);
    [[nodiscard]] CandidateResultView view() const;
    void emit(SizeType row, SizeType beam, const BoxcarPeak& peak);
    [[nodiscard]] RawCandidate
    candidate_of(SizeType row, SizeType beam, const BoxcarPeak& peak) const;
    void keep(SizeType index, const RawCandidate& candidate);
    void finish_result();
    void finish_keep_result();
    void flush_open_peaks();
    const float* tile_tables(const plans::BoxcarPlanePlan& plane,
                             SizeType dm,
                             SizeType row_idx,
                             uint64_t start,
                             SizeType n,
                             SizeType tid,
                             TileTables& tables);
    [[nodiscard]] SampleTable sample_table(uint64_t sample,
                                           SizeType width,
                                           uint64_t support) const noexcept;
    template <typename T>
    std::span<const T> masked(std::span<const T> block, std::vector<T>& buffer);
    void set_keep(const std::vector<std::pair<SizeType, SizeType>>& runs,
                  bool call_fill);
    void update_open_begin();

    // Prefix-sum screen & exact tile scorer (fdmt_boxcar_cpu_prefix.cpp)
    void make_screen_groups(const std::vector<uint32_t>& widths);
    [[nodiscard]] SizeType screen_slots() const noexcept {
        return m_screen_levels + (m_config.input_nbits != 32 ? 1 : 0);
    }
    template <typename T, typename Prefix>
    static void prefix_tile(const FDMTSearchInput& input,
                            const BoxcarRow& row,
                            SizeType beam,
                            bool root,
                            SizeType ring0,
                            SizeType t0,
                            SizeType n,
                            Prefix* out) noexcept;
    /// `Noise` (packed input under per-call masks): per-tile integer
    /// cutoffs and S/N-ranked peaks; false is the unmasked code.
    template <typename T, typename C, bool Noise = false>
    void score(const plans::BoxcarPlanePlan& plane,
               SizeType row_idx,
               SizeType dm,
               SizeType beam,
               const FDMTSearchInput& input);
    [[nodiscard]] bool screen_tile(const plans::BoxcarPlanePlan& plane,
                                   const float* thr_row,
                                   const BoxcarRow& row,
                                   const double* prefix,
                                   SizeType lookback,
                                   uint64_t start,
                                   SizeType n,
                                   bool cold,
                                   const double* group_thresh,
                                   double* range_min) const;
    [[nodiscard]] bool screen_tile_int(const plans::BoxcarPlanePlan& plane,
                                       SizeType dm,
                                       const uint64_t* ithr_row,
                                       const BoxcarRow& row,
                                       const uint64_t* prefix,
                                       SizeType lookback,
                                       uint64_t start,
                                       SizeType n,
                                       bool cold,
                                       const double* group_thresh,
                                       double* range_min) const;
    template <typename T, typename Prefix, bool Noise = false>
    void score_tile(const plans::BoxcarPlanePlan& plane,
                    SizeType dm,
                    const BoxcarRow& row,
                    SizeType beam,
                    const Prefix* prefix,
                    SizeType lookback,
                    uint64_t start,
                    SizeType n,
                    BoxcarPeak* peaks,
                    SizeType row_idx,
                    const TileTables& tables,
                    SizeType tid);

    // Kadane gate & shared row staging (fdmt_boxcar_cpu_kadane.cpp)
    void init_kadane(bool use_box_smearing);
    void populate_row_int_m1();
    static const float* stage_row_f32(const FDMTSearchInput& in,
                                      const BoxcarRow& row,
                                      SizeType beam,
                                      SizeType t0,
                                      SizeType n,
                                      float* dst) noexcept;
    static const uint32_t* stage_row_u32(const FDMTSearchInput& in,
                                         const BoxcarRow& row,
                                         SizeType beam,
                                         SizeType t0,
                                         SizeType n,
                                         uint32_t* dst) noexcept;
    const float* stage_row_int_centered_f32(const FDMTSearchInput& in,
                                            const BoxcarRow& row,
                                            SizeType row_idx,
                                            SizeType beam,
                                            SizeType t0,
                                            SizeType n,
                                            float* dst) const noexcept;
    template <typename T, typename C> C* carry_of(SizeType index) noexcept {
        if constexpr (std::is_same_v<C, uint32_t>) {
            return m_integer_carry32.empty()
                       ? nullptr
                       : m_integer_carry32.data() + (index * m_width);
        } else if constexpr (std::is_integral_v<T>) {
            return m_integer_carry.empty()
                       ? nullptr
                       : m_integer_carry.data() + (index * m_width);
        } else {
            return m_carry.empty() ? nullptr
                                   : m_carry.data() + (index * m_width);
        }
    }
    template <typename T, typename C>
    void save_row_carry(SizeType row_idx,
                        SizeType beam,
                        const FDMTSearchInput& in) noexcept;
    template <typename T, typename C, bool Noise = false>
    void lazy_score_tile(SizeType row_idx,
                         SizeType beam,
                         const FDMTSearchInput& in,
                         SizeType t0,
                         SizeType n,
                         RowPrefixState& st);
    void consume_kadane(SizeType row_lo,
                        SizeType row_hi,
                        SizeType first_beam,
                        SizeType beams,
                        const FDMTSearchInput& input);

    const plans::FDMTPlan& m_plan;
    BoxcarConfig m_config;
    const std::vector<plans::BoxcarPlanePlan>& m_planes;
    std::vector<BoxcarRow> m_rows;
    SizeType m_beams;
    int m_threads;
    SizeType m_width;
    SizeType m_tile;
    SizeType m_filters;
    SizeType m_peak_count;
    std::unique_ptr<BoxcarDriver> m_driver;
    /// Killed channel runs and the staging block they are zeroed in.
    std::vector<std::pair<SizeType, SizeType>> m_kill_runs;
    /// Per channel: 0 live, 1 killed (zero), 2 killed by a per-call mask
    /// only (packed input: reads the code input_mean, m_fill_row).
    std::vector<uint8_t> m_killed;
    std::vector<float> m_masked;
    /// The driver reads rows it keeps itself (no waterfall): per-call
    /// masks need no staging block.
    bool m_rows_kept = false;
    std::vector<uint8_t> m_keep_flags;
    std::vector<std::pair<SizeType, SizeType>> m_keep_runs;
    bool m_keep_fill  = false;
    bool m_keep_valid = false;
    std::vector<uint8_t> m_masked_packed;
    std::vector<uint8_t> m_fill_row;
    std::vector<SizeType> m_offsets;
    /// Row range [first, second) of each level's planes, and each row's plane.
    std::vector<std::pair<SizeType, SizeType>> m_level_rows;
    std::vector<uint32_t> m_row_plane;
    std::vector<float> m_carry;
    std::vector<BoxcarPeak> m_peaks;
    std::vector<uint64_t> m_per_dm;
    /// Per-plane counts: kKeepBrightest's detections per (beam, row), the
    /// first plane of each subband level (boxcar_level_offsets), and the
    /// call's counters per plane.
    std::vector<uint64_t> m_row_detected;
    std::vector<uint32_t> m_level_offsets;
    std::vector<CandidateCounts> m_plane_counts;
    /// max_cands_per_dm, or UINT64_MAX when 0 (no cap).
    uint64_t m_dm_cap = UINT64_MAX;
    void finish_plane_counts();
    /// BoxcarConfig::max_candidates_per_plane (0: off): each plane's
    /// counter and, under kDropNew, the staging buffer of the shares.
    SizeType m_plane_cap = 0;
    std::vector<uint64_t> m_plane_next;
    std::vector<RawCandidate> m_plane_scratch;
    /// kDropNew with plane shares: `candidate` into its plane's share.
    void emit_to_plane(SizeType row, const RawCandidate& candidate);
    /// kKeepBrightest / kKeepBrightestByWidth: per row, a heap of
    /// max_cands_per_dm candidates (or two heaps of max_cands_per_dm when
    /// split by width: narrow in [0, q) counted by m_per_dm, wide in [q, 2q)
    /// counted by m_per_dm_wide); m_keep_q 0 under kDropNew.
    std::vector<RawCandidate> m_keep;
    std::vector<uint64_t> m_per_dm_wide;
    SizeType m_keep_q            = 0;
    SizeType m_keep_stride       = 0;
    uint32_t m_keep_split_filter = 0;
    bool m_keep_open             = false;
    std::vector<RawCandidate> m_candidates;
    std::vector<double> m_prefix;
    std::vector<uint64_t> m_integer_prefix, m_integer_carry;
    std::vector<uint32_t> m_integer_carry32;
    bool m_carry32{false};
    bool m_stateless_scorer{false};
    std::vector<double> m_integer_means, m_integer_scales;
    double m_integer_unit = 1;
    std::vector<float> m_best;
    std::vector<uint32_t> m_best_filter;
    std::vector<BoxcarScreenGroup> m_groups;
    SizeType m_screen_levels = 0;
    std::vector<double> m_range_min;
    std::vector<double> m_group_thresh;
    CandidateCounts m_counts{};
    std::atomic<uint64_t> m_next_slot{0};
    uint64_t m_position       = 0;
    uint64_t m_search_stop    = UINT64_MAX; // drain(): end of stream
    uint64_t m_emit_from      = 0;          // lead-in emission filter
    uint64_t m_result_begin   = 0;
    SizeType m_result_samples = 0;
    uint64_t m_open_begin     = UINT64_MAX; ///< see open_begin_min()
    // Per-call kill masks: off until the first one (then the per-block
    // tables below replace the planes' tables).
    std::shared_ptr<const std::vector<uint64_t>> m_support;
    BlockNoiseRing m_noise_ring;
    std::vector<float> m_screen_thr; ///< per thread: min thresholds of a tile
    std::vector<uint64_t> m_screen_ithr; ///< packed: min integer cutoffs
    SizeType m_prefix_stride = 0;
    kadane::KadaneGatePlan m_kadane_plan;
    bool m_kadane_int32 = false;
    bool m_any_edge_lag = false;
    std::vector<float> m_kadane_fc;
    std::vector<int32_t> m_kadane_ic;
    std::vector<LagWindow<float>> m_lag_f32;
    std::vector<LagWindow<int32_t>> m_lag_i32;
    std::vector<uint8_t> m_open;
    std::vector<double> m_row_int_m1;
    std::vector<float> m_tile_f32;
    std::vector<uint32_t> m_tile_u32;
    SizeType m_hit_stride = 0;
    std::vector<uint32_t> m_hit_masks;
    std::vector<float> m_thread_cuts;
    /// Packed per-call masks: per-thread int32 gate cuts and the float
    /// gate's centred cutoffs of a row.
    std::vector<int32_t> m_thread_icuts;
    std::vector<float> m_screen_eff;
    /// Buffers a deferred construction sized for allocate().
    planned::HostPlan m_deferred;
    bool m_allocated = false;
};

} // namespace dmt::algorithms::detail::fdmt_boxcar_cpu
