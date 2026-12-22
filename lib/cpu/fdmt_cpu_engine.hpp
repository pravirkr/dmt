#pragma once

// Private: the CPU FDMT engine (detail::make_fdmt_cpu). The class is
// declared here and defined in fdmt_cpu.cpp (construction and memory
// planning), fdmt_cpu_execute.cpp (execute(), the search, the tree
// levels and their kernels) and fdmt_cpu_stream.cpp (the stepper and
// the stream history).

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/algorithms/fdmt.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/engines.hpp"
#include "dmt/fdmt_box_weights.hpp"
#include "dmt/fdmt_cpu_mem.hpp"
#include "dmt/fdmt_history.hpp"
#include "dmt/fdmt_int_tree.hpp"
#include "dmt/fdmt_search.hpp"
#include "dmt/fdmt_skew.hpp"
#include "dmt/fdmt_tree.hpp"

namespace dmt::algorithms::detail::fdmt_cpu {

using detail::fdmt_stream_add;
using detail::fdmt_stream_fence;
using detail::FDMTLargeArray;

/**
 * @brief One merge (or copy) of the engine's tree, from the plan's
 * coordinate: element offsets of the output row and of its tail / head
 * child rows within their levels' buffers (re-laid out for the engine's row
 * length when it executes in chunks), row lengths, the merge delay and the
 * valid-mode tree-history slot.
 */
struct FDMTMergeOp {
    SizeType out;
    SizeType tail;
    SizeType head; ///< unused for a copy
    SizeType nsamps;
    SizeType tail_nsamps;
    SizeType delay;
    SizeType hist;
    // Row (coordinate) indices of out / tail / head within their levels, for
    // the fused time tiles, whose scratch rows have their own length.
    SizeType out_row;
    SizeType tail_row;
    SizeType head_row; ///< unused for a copy
};

/// Row lengths of one call: the ops' own, or `active` samples of every row
/// (a valid-mode chunk, where every row has the same length).
struct FDMTRowLengths {
    SizeType active{0};
    [[nodiscard]] SizeType out(const FDMTMergeOp& op) const noexcept {
        return active != 0 ? active : op.nsamps;
    }
    [[nodiscard]] SizeType tail(const FDMTMergeOp& op) const noexcept {
        return active != 0 ? active : op.tail_nsamps;
    }
};

/**
 * @brief Per-thread scratch carved out of one engine-owned buffer allocated
 * at construction (see FDMTCpuEngine::m_workspace), so execute() never
 * allocates. Thread t's slice starts at base + t * stride and holds, at
 * fixed offsets: one unpacked packed-input row (`slice(tid)`, nsamps samples
 * of <= 8 bytes), two running level-0 box rows for mixed-sign dt grids
 * (`slice(tid) + row_bytes`), and the level-fusion ping-pong buffers
 * (`fused_a`/`fused_b`).
 * Every parallel region that uses it runs with exactly `nthreads` threads.
 */
struct FDMTWorkspace {
    std::byte* base{nullptr};
    SizeType stride{0};
    SizeType row_bytes{0};   ///< one row of nsamps samples, <= 8 bytes each
    SizeType fused_bytes{0}; ///< one fusion ping-pong buffer
    int nthreads{1};

    [[nodiscard]] std::byte* slice(SizeType tid) const noexcept {
        return base + (tid * stride);
    }
    [[nodiscard]] std::byte* fused_a(SizeType tid) const noexcept {
        return slice(tid) + (3 * row_bytes);
    }
    [[nodiscard]] std::byte* fused_b(SizeType tid) const noexcept {
        return fused_a(tid) + fused_bytes;
    }
};

/**
 * @brief Level-0 box means (fdmt_box_weights.hpp), indexed by |dt| = s (box
 * length s + 1): the dyadic float weight w(s + 1) for float input, and for
 * packed input the integer rounding recipe on the plan's common scale 2^-F
 * (`unit` = 2^-F).
 */
struct FDMTBoxWeights {
    const float* w_f32{nullptr};
    const detail::FDMTBoxRound* round{nullptr};
    float unit{1.0F};
};

/**
 * @brief One beam's level-0 input: either a float waterfall or a packed
 * low-bit one (LSB-first rows of `row_bytes` bytes, see bit_pack_utils.hpp).
 * Packed rows are unpacked one sub-band at a time into a per-thread scratch
 * row, so a copy of the whole waterfall is never materialized.
 */
struct FDMTInput {
    const float* f32{nullptr};
    const uint8_t* packed{nullptr};
    SizeType nbits{32};
    SizeType row_bytes{0}; ///< packed bytes per channel row of the block
    SizeType row_samps{0}; ///< float samples per channel row of the block
    SizeType t0{0};        ///< first sample of the current chunk (packed:
                           ///< a whole number of bytes into the row)
    const uint8_t* keep{
        nullptr};     ///< optional per-channel flag: 0=zero, 1=read, 2=fill
    float fill{0.0F}; ///< packed fill code when keep[c] == 2

    // Samples [t0, t0 + nsamps) of row `i_sub` as type TS: the float
    // waterfall row itself, or the packed row unpacked into `scratch`
    // (nsamps elements). TS other than float is only requested for packed
    // input.
    template <typename TS>
    [[nodiscard]] const TS* row(SizeType i_sub,
                                SizeType nsamps,
                                TS* __restrict__ scratch) const noexcept {
        if (keep != nullptr) {
            const uint8_t k = keep[i_sub];
            if (k == 0) {
                std::fill_n(scratch, nsamps, TS{0});
                return scratch;
            }
            if (k == 2) {
                std::fill_n(scratch, nsamps, static_cast<TS>(fill));
                return scratch;
            }
        }
        if (packed == nullptr) {
            if constexpr (std::is_same_v<TS, float>) {
                return f32 + (i_sub * row_samps) + t0;
            } else {
                return nullptr;
            }
        }
        bit_pack_utils::unpack_row(packed + (i_sub * row_bytes) +
                                       ((t0 * nbits) / 8),
                                   nbits, nsamps, scratch);
        return scratch;
    }
};

class FDMTCpuEngine final : public detail::FDMTEngine {
public:
    FDMTCpuEngine(const plans::FDMTPlan& plan,
                  const detail::FDMTEngineConfig& cfg,
                  bool skew,
                  SizeType chunk,
                  SizeType skew_leaf = 0);

    ~FDMTCpuEngine() override = default;

    /**
     * (chunk, leaf level) candidates of the skewed-window engine, fastest
     * first. Leaf 0 selects the automatic level (<= 4).
     */
    static std::vector<std::pair<SizeType, SizeType>>
    skew_candidates(SizeType ring_elem);

    /**
     * Shortest skewed chunk that packed (integer search) input takes before
     * the tree path (and only when no shorter than the 4-byte-state tree's
     * automatic chunk). Float keeps the tree first; shorter chunks follow it.
     */
    static constexpr SizeType kSkewFirstMinChunk = 2048;

    FDMTCpuEngine(const FDMTCpuEngine&)            = delete;
    FDMTCpuEngine& operator=(const FDMTCpuEngine&) = delete;
    FDMTCpuEngine(FDMTCpuEngine&&)                 = delete;
    FDMTCpuEngine& operator=(FDMTCpuEngine&&)      = delete;

    void execute(std::span<const float> waterfall,
                 std::span<float> dmt) override;

    void execute(std::span<const uint8_t> waterfall_packed,
                 SizeType nbits,
                 std::span<float> dmt) override;

    void execute_search(std::span<const float> waterfall,
                        detail::FDMTSearchSink& sink) override;

    void execute_search(std::span<const uint8_t> waterfall,
                        SizeType nbits,
                        detail::FDMTSearchSink& sink) override;

    bool set_search_keep(const uint8_t* keep, float fill) override {
        m_search_keep = keep;
        m_search_fill = fill;
        if (m_skew) {
            m_skew->set_search_keep(keep, fill);
        }
        return true;
    }

    template <typename TInt>
    void execute_search_typed(std::span<const uint8_t> waterfall,
                              SizeType nbits,
                              detail::FDMTSearchSink& sink,
                              TInt* history);

    void reset(std::span<const float> waterfall, std::span<float> dmt) override;

    void reset(std::span<const uint8_t> waterfall_packed,
               SizeType nbits,
               std::span<float> dmt) override;

    [[nodiscard]] SizeType get_fuse_levels() const noexcept override {
        return m_fuse_levels;
    }

    [[nodiscard]] SizeType get_chunk_nsamps() const noexcept override {
        return m_chunk;
    }

    [[nodiscard]] uint64_t search_latency() const noexcept override {
        return m_skew ? m_skew->max_emit_lag() : 0;
    }
    /// Only the skewed path has a search latency, hence drain() padding.
    [[nodiscard]] bool search_zero_supported() const noexcept override {
        return m_skew != nullptr;
    }
    void execute_search_zero(detail::FDMTSearchSink& sink) override {
        if (!m_skew) {
            throw std::logic_error(
                "FDMT: zero-block search needs the skewed path");
        }
        m_skew->execute_search_zero(sink);
    }
    void set_valid_nsamps(SizeType n_valid) noexcept override {
        if (m_skew) {
            m_skew->set_valid_nsamps(n_valid);
        }
    }
    [[nodiscard]] detail::FDMTPath path() const noexcept override {
        return m_skew ? detail::FDMTPath::kSkewed : detail::FDMTPath::kTree;
    }
    [[nodiscard]] std::string search_path() const override {
        if (m_skew) {
            return fmt::format(
                "skewed direct 0-{}, fused {}-{}", m_skew->get_leaf_level(),
                m_skew->get_leaf_level(), m_skew->get_fuse_level());
        }
        return {};
    }
    [[nodiscard]] SizeType direct_levels() const noexcept override {
        return m_skew ? m_skew->get_leaf_level() : 0;
    }

    [[nodiscard]] std::string summary() const override;

    [[nodiscard]] FDMTMemoryUsage get_memory_usage() const noexcept override;
    void allocate() override;

    // Automatic fusion budgets (kFDMTAutoFuse): exposed for white-box tests.
    // "full"/"roll" modes: per-thread scratch fits max(kFuseBudgetTotal /
    // nthreads, kFuseBudgetPerThread). "valid" mode: time tiles of
    // kFuseTile samples; the depth's working set, taken at kFuseDepthTile
    // samples, within kFuseTileBudget and >= kFuseGroupsPerThread groups per
    // thread.
    static constexpr SizeType kFuseBudgetTotal     = SizeType{36} << 20;
    static constexpr SizeType kFuseBudgetPerThread = SizeType{8} << 20;
    static constexpr SizeType kFuseTile            = 512;
    static constexpr SizeType kFuseDepthTile       = 256;
    static constexpr SizeType kFuseTileBudget      = SizeType{1792} << 10;
    static constexpr SizeType kFuseGroupsPerThread = 2;

    void advance(SizeType levels, Stream /*stream*/) override;

    void advance_until_remaining(SizeType remaining_levels,
                                 Stream stream) override;

    [[nodiscard]] std::span<const float> view_level_data() const override {
        if (!m_is_initialized) {
            throw std::logic_error(
                "FDMT: Stepper is not initialized. Call reset() first.");
        }
        const auto& shape = m_plan.get_container().state_shape[m_current_level];
        return {current_level_f32(),
                shape.ncoords * m_row_len[m_current_level]};
    }

    [[nodiscard]] FDMTSubbandView
    view_subband(SizeType subband_idx) const override;

    [[nodiscard]] SizeType current_level() const noexcept override {
        return m_current_level;
    }

    [[nodiscard]] SizeType total_levels() const noexcept {
        return m_plan.get_niters() + 1;
    }

    [[nodiscard]] SizeType num_subbands() const override {
        if (!m_is_initialized) {
            throw std::logic_error(
                "FDMT: Stepper is not initialized. Call reset() first.");
        }
        return m_plan.get_container().grids[m_current_level].size();
    }

    [[nodiscard]] bool is_finished() const noexcept override {
        return m_is_initialized && (m_current_level >= total_levels() - 1);
    }

    void finalize(Stream stream) override;

    void reset_history() noexcept override;

    // Off the skewed path: the header (fdmt_history.hpp), then the level-0
    // input history and the tree history; 0 without a history.
    [[nodiscard]] SizeType history_state_size() const noexcept override {
        if (m_skew) {
            return m_skew->history_state_size();
        }
        const SizeType n = m_history.size() + m_tree_history.size();
        return n == 0 ? 0 : detail::kFDMTHistHeader + n;
    }
    /// history_state_size() of the tree path once allocated.
    [[nodiscard]] SizeType planned_history_words() const noexcept {
        const SizeType n = m_planned.history +
                           (m_search_nbits == 32 ? m_planned.tree_history : 0);
        return n == 0 ? 0 : detail::kFDMTHistHeader + n;
    }

    // Layout: the level-0 input history, then the tree history of every
    // beam with each coordinate's slot in FIFO order (oldest sample first),
    // whatever the ring position.
    void save_history(std::span<float> out) const override;

    void load_history(std::span<const float> in) override;

    [[nodiscard]] SizeType beam_state_bytes() const noexcept override;
    [[nodiscard]] SizeType stepper_state_bytes() const noexcept override {
        if (m_skew || m_chunk < m_plan.get_nsamps()) {
            return 0;
        }
        const SizeType need = 2 * m_nbeams * m_half_elems * m_fuse_elem;
        return need > m_planned.state ? need - m_planned.state : SizeType{0};
    }
    [[nodiscard]] detail::BeamScalars
    default_beam_scalars() const noexcept override;
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override;
    void validate_beam_scalars(const detail::BeamScalars& sc) const override;
    void import_beam_state(const void* src,
                           const detail::BeamScalars& sc,
                           Stream s) override;
    void export_beam_state(void* dst,
                           detail::BeamScalars& sc,
                           Stream s) const override;

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return Backend::kCPU;
    }

private:
    // Storage type of one tree level's state (int_tree).
    using Elem = detail::FDMTLevelType;

    // Where one level's state lives: `base` of beam 0, beams `beam_stride`
    // bytes apart.
    struct LevelBuf {
        std::byte* base{nullptr};
        Elem type{Elem::kF32};
        SizeType beam_stride{0};
    };

    // Everything below is sized in the constructor (plan_working_memory())
    // and allocated by allocate() (at construction unless deferred);
    // execute() and the stepper only index it.
    bool m_use_box_smearing;
    bool m_int_tree;
    FDMTMode m_mode;
    SizeType m_nbeams;
    int m_nthreads;
    const plans::FDMTPlan& m_plan; // owned by the FDMT facade
    // Row length of the tree state: blocks run in chunks of m_chunk samples
    // (valid mode; otherwise one chunk of nsamps).
    SizeType m_chunk{0};
    // Per level: row length in the engine's buffers, and the merge / copy
    // ops by coordinate (levels >= 1; see FDMTMergeOp).
    std::vector<SizeType> m_row_len;
    std::vector<std::vector<FDMTMergeOp>> m_ops;
    SizeType m_ops_elems{0};
    // The two state halves: level l < niters lives in half l % 2 (the root
    // is written straight into the caller's dmt buffer). Byte storage holds
    // float, uint8_t and uint16_t levels alike. Zero-filled.
    FDMTLargeArray<std::byte> m_state_internal;
    SizeType m_half_elems{0}; // elements of one beam's level in a half
    // Valid-mode streaming state, always float: the last dt0_max raw input
    // samples of every channel, and each merge's tree-history ring (see
    // offset_add), at stream position m_stream_pos.
    std::vector<float> m_history;
    FDMTLargeArray<float> m_tree_history;
    SizeType m_stream_pos{0};
    SizeType m_search_nbits{32};
    bool m_search_upper{false};
    bool m_search_u32{false};
    /// Fused integer search: levels 0 .. m_search_narrow - 1 (tiles and
    /// stored levels, all below what the boxcar search reads) hold
    /// uint16_t, the exact bound of every coordinate (int_search_level_max)
    /// permitting; the rest TInt. The unfused search keeps TInt throughout.
    SizeType m_search_narrow{0};
    std::unique_ptr<detail::FDMTSkewCpu> m_skew;
    /// Leaf level of the skewed engine (choose_skew; 0: automatic).
    SizeType m_skew_leaf{0};
    /// Plain-tree history layout (fdmt_tree_history_hash), saved in and
    /// checked against the history header.
    uint64_t m_hist_hash{0};
    /// Stream position of the last loaded history (0 after reset_history());
    /// the saved position is this plus m_stream_pos.
    uint64_t m_hist_pos_base{0};
    /// Stream position until which earlier input of each width {1,2,4,8,16,32}
    /// may still be read from valid-mode tree history (P0-3).
    std::array<uint64_t, 6> m_width_until{};
    FDMTLargeArray<uint64_t> m_integer_history;
    FDMTLargeArray<uint32_t> m_integer32_history;

    // Level-0 box means (use_box_smearing; see fdmt_box_weights.hpp): dyadic
    // float weights, the packed-input rounding recipes on the common scale
    // 2^-F, whether a recipe's product needs 64 bits (by nbits), and the
    // value of one integer state unit, 2^-F (1 without box smearing).
    std::vector<float> m_box_w_f32;
    std::vector<detail::FDMTBoxRound> m_box_round;
    std::array<SizeType, 17> m_box_round_bytes{};
    FDMTBoxWeights m_box_weights;
    float m_int_unit{1.0F};

    SizeType m_fuse_levels{0}; // resolved fuse_levels
    // Bytes per element of the fused scratch levels: 4 (float and int_tree
    // levels, uint32_t search state) or 8 (uint64_t search state).
    SizeType m_fuse_elem{sizeof(float)};
    // Valid mode: the fused levels run in time tiles of this many samples
    // (0: one tile per chunk, the whole-chunk fused path).
    SizeType m_fuse_tile{0};
    // Time-tiled fusion: ring position of every fused merge (levels
    // 1..fuse, by slot * op_count + op_index), advanced tile by tile.
    std::vector<std::vector<SizeType>> m_tile_ring_pos;
    // Ping-pong state slots in m_state_internal (1 when serial across beams,
    // m_nthreads when coarse beam-parallel; stepper grows lazily to m_nbeams).
    SizeType m_state_slots{1};
    // Per-level storage types: all float, and per nbits for int_tree.
    std::vector<Elem> m_float_levels;
    std::array<std::vector<Elem>, 17> m_int_levels; // indexed by nbits
    // Per-thread scratch (see FDMTWorkspace) and its layout.
    std::vector<std::byte> m_workspace;
    FDMTWorkspace m_ws;
    // Tree path: the working-buffer sizes planned at construction
    // (get_memory_usage()); allocate() allocates them.
    struct Planned {
        SizeType state{0};        ///< m_state_internal bytes
        SizeType history{0};      ///< m_history floats
        SizeType tree_history{0}; ///< tree-history elements (any type)
        SizeType workspace{0};    ///< m_workspace bytes
    } m_planned;
    bool m_allocated{false};
    SizeType m_max_memory{0};

    // Current block / chunk.
    std::vector<LevelBuf> m_levels;
    FDMTInput m_input{};
    const uint8_t* m_search_keep{nullptr};
    float m_search_fill{0.0F};
    SizeType m_input_beam_stride{0};
    SizeType m_active{0}; // samples of the current chunk (valid mode)
    SizeType m_current_level{0};
    bool m_is_initialized{false};

    template <typename F> static void with_elem(Elem e, F&& f) {
        switch (e) {
        case Elem::kU8:
            f.template operator()<uint8_t>();
            break;
        case Elem::kU16:
            f.template operator()<uint16_t>();
            break;
        case Elem::kF32:
            f.template operator()<float>();
            break;
        }
    }

    template <typename T>
    [[nodiscard]] T* level_ptr(SizeType level, SizeType beam) const noexcept {
        const auto& lb = m_levels[level];
        return reinterpret_cast<T*>(lb.base + (beam * lb.beam_stride));
    }

    [[nodiscard]] const float* current_level_f32() const {
        if (m_levels[m_current_level].type != Elem::kF32) {
            throw std::logic_error(fmt::format(
                "FDMT: level {} is stored as an integer type "
                "(int_tree); construct with int_tree=false to inspect "
                "intermediate levels.",
                m_current_level));
        }
        return level_ptr<const float>(m_current_level, 0);
    }

    // ---------------------------------------------------------------------
    // Inputs and blocks
    // ---------------------------------------------------------------------

    [[nodiscard]] FDMTInput float_input(std::span<const float> waterfall);

    [[nodiscard]] FDMTInput packed_input(std::span<const uint8_t> packed,
                                         SizeType nbits);

    static constexpr SizeType width_slot(SizeType nbits) noexcept {
        switch (nbits) {
        case 1:
            return 0;
        case 2:
            return 1;
        case 4:
            return 2;
        case 8:
            return 3;
        case 16:
            return 4;
        default:
            return 5;
        }
    }

    static constexpr SizeType slot_nbits(SizeType slot) noexcept {
        constexpr SizeType kWidths[6] = {1, 2, 4, 8, 16, 32};
        return kWidths[slot];
    }

    [[nodiscard]] uint64_t wide_reach() const noexcept {
        const auto dmax = static_cast<uint64_t>(std::max<int64_t>(
            std::abs(static_cast<int64_t>(m_plan.get_dt_max())),
            std::abs(static_cast<int64_t>(m_plan.get_dt_min()))));
        const uint64_t sm =
            m_plan.get_nchans() > 0
                ? static_cast<uint64_t>(m_plan.get_history_size() /
                                        m_plan.get_nchans())
                : 0ULL;
        return dmax + sm + 1ULL;
    }

    [[nodiscard]] SizeType effective_nbits(SizeType nbits) const noexcept {
        SizeType eff = nbits;
        if (m_mode == FDMTMode::kValid) {
            const auto pos = static_cast<uint64_t>(m_stream_pos);
            for (SizeType s = 0; s < m_width_until.size(); ++s) {
                if (pos < m_width_until[s]) {
                    eff = std::max(eff, slot_nbits(s));
                }
            }
        }
        return eff;
    }

    void note_input_width(SizeType nbits, uint64_t block_end) noexcept {
        if (m_mode == FDMTMode::kValid) {
            auto& u = m_width_until[width_slot(nbits)];
            u       = std::max(u, block_end + wide_reach());
        }
    }

    [[nodiscard]] const std::vector<Elem>&
    packed_levels(SizeType nbits) const noexcept {
        if (!m_int_tree) {
            return m_float_levels;
        }
        const SizeType eff = effective_nbits(nbits);
        return eff >= 32 ? m_float_levels : m_int_levels[eff];
    }

    void check_dmt_size(std::span<float> dmt) const;

    // In "valid" mode every block must reach the root before the next one
    // starts: levels a stepper run never executed would otherwise skip this
    // block's cross-block history update and silently corrupt the stream.
    void check_previous_block_finished() const;

    /**
     * Assigns each level's buffer for this block: level l < niters in state
     * half l % 2 (so a merge never reads and writes the same half), the root
     * in the caller's dmt buffer at the chunk's first sample. Integer levels
     * use the halves' leading bytes.
     */
    void layout_levels(const std::vector<Elem>& types,
                       std::span<float> dmt,
                       SizeType t0,
                       SizeType state_slots = 0);

    // One chunk [t0, t0 + n) of the block: input view, level layout, length.
    void start_chunk(const FDMTInput& input,
                     const std::vector<Elem>& types,
                     std::span<float> dmt,
                     SizeType t0,
                     SizeType n,
                     SizeType state_slots = 0);

    // execute(): the block's chunks, each from level 0 (fused when
    // fuse_levels > 0) to the root.
    void run_block(const FDMTInput& input,
                   const std::vector<Elem>& types,
                   std::span<float> dmt);

    // reset(): one whole block, level by level (inspectable).
    void start_stepper(const FDMTInput& input,
                       const std::vector<Elem>& types,
                       std::span<float> dmt);

    // After the root of a chunk: the stream moves on.
    void end_chunk() noexcept {
        if (m_mode == FDMTMode::kValid) {
            m_stream_pos += m_active;
        }
    }

    // ---------------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------------

    // Automatic fusion depth (kFDMTAutoFuse): the deepest depth whose two
    // per-thread scratch buffers fit max(kFuseBudgetTotal / nthreads,
    // kFuseBudgetPerThread) -- determined by plan and thread count only.
    // Valid mode fuses in time tiles instead (initialise_fused_tiled): the
    // deepest depth whose mean per-group working set (fused_tile_working_set)
    // over kFuseDepthTile samples fits kFuseTileBudget with at least
    // kFuseGroupsPerThread groups per thread; tile length stays kFuseTile
    // (capped at the chunk). (Constants defined in the public section above.)

    static constexpr SizeType round_up_64(SizeType n) noexcept {
        return ((n + 63) / 64) * 64;
    }

    /// Fuse level requested of the skewed-window engine (0: automatic).
    [[nodiscard]] SizeType skew_fuse_request(SizeType fuse_levels,
                                             SizeType max_fuse_levels) const;

    /// Builds the tables and sizes the working buffers (m_planned, or the
    /// skewed engine's), without allocating them.
    void plan_working_memory(SizeType fuse_levels,
                             SizeType max_fuse_levels,
                             bool skew);

    /**
     * The engine's merge ops, from the plan's coordinates. Levels below the
     * root are re-laid out for rows of m_row_len[l] samples (the chunk
     * length in valid mode; the plan's own rows otherwise); the root keeps
     * the plan's layout, which is the dmt output's.
     */
    void build_merge_ops();

    // Calls f(beam_offset, slot_offset, delay, ring_position) for every
    // tree-history ring of every beam.
    template <typename F> void for_each_ring(F&& f) const;

    // Row lengths of the current chunk's merges.
    [[nodiscard]] FDMTRowLengths row_lengths() const noexcept {
        return {.active = (m_mode == FDMTMode::kValid) ? m_active : 0};
    }

    // ---------------------------------------------------------------------
    // Level 0
    // ---------------------------------------------------------------------

    [[nodiscard]] FDMTInput beam_input(SizeType beam) const noexcept;

    // Beam-major layout: beam b's waterfall/state/history all live in
    // disjoint, per-beam-sized slices of the same flat buffers (the plan's
    // coordinate offsets are beam-agnostic and apply identically within each
    // slice), so the beams run one after the other.
    void initialise();
    void
    initialise_beam(SizeType b, SizeType slot, SizeType tid, int inner_threads);

    // Level-0 rows of channel `c` of beam `beam` into `rows`, plus its
    // valid-mode input history, using thread `tid`'s scratch: the current
    // chunk, or (valid mode, `nsamps` > 0) its `nsamps` samples from
    // `input_b.t0` into rows of `stride` samples (a fused time tile).
    template <typename T>
    void init_channel(const FDMTInput& input_b,
                      T* rows,
                      SizeType c,
                      SizeType beam,
                      SizeType tid,
                      SizeType nsamps = 0,
                      SizeType stride = 0);

    // ---------------------------------------------------------------------
    // Level fusion (fuse_levels)
    // ---------------------------------------------------------------------

    // Coordinate range [begin, end) of level `l` owned by fused group `g`:
    // the level-l sub-bands descending from level-F sub-band g (see
    // fdmt_tree.hpp).
    [[nodiscard]] std::pair<SizeType, SizeType>
    fused_coord_range(SizeType l, SizeType g, SizeType fuse) const noexcept {
        return detail::fdmt_group_coords(m_plan.get_container(), fuse, g, l);
    }

    // Merges level-l coordinates [c_begin, c_end) of one fused group. `in`
    // / `out` hold the group's rows starting at coordinates in_base /
    // out_base (out_base 0 with `to_level`: the level's own buffer); the
    // merge itself is the unmodified offset_add / copy used by fdmt_iter,
    // so fused results are bit-identical.
    template <FDMTMode Mode, typename TIn, typename TOut>
    void fused_merge_group(const TIn* __restrict__ in,
                           SizeType in_base,
                           TOut* __restrict__ out,
                           SizeType out_base,
                           bool to_level,
                           float* __restrict__ hist_b,
                           SizeType l,
                           SizeType c_begin,
                           SizeType c_end) const noexcept;

    template <FDMTMode Mode>
    void fused_merge_dispatch(const std::byte* in,
                              SizeType in_base,
                              std::byte* out,
                              SizeType out_base,
                              bool to_level,
                              float* hist_b,
                              SizeType l,
                              SizeType c_begin,
                              SizeType c_end) const noexcept;

    // Level-0 rows of channels [ch_begin, ch_end) into `buf` (rows from
    // coordinate `base`), plus their valid-mode input history -- exactly
    // the per-sub-band work of initialise(), for one fused group.
    template <typename T0>
    void fused_init_group(const FDMTInput& input_b,
                          T0* __restrict__ buf,
                          SizeType base,
                          SizeType ch_begin,
                          SizeType ch_end,
                          SizeType beam,
                          SizeType tid);

    // Largest per-group scratch level buffer for fusion depth `fuse`
    // (m_fuse_elem bytes/element covers every storage type); two are live
    // per thread.
    // `tile` > 0: rows of `tile` samples (the time-tiled path).
    [[nodiscard]] SizeType
    fused_scratch_bytes(SizeType fuse, SizeType tile = 0) const noexcept;

    // Mean over the level-F groups of the bytes one thread touches while it
    // walks a group in tiles of `tile` samples: its two scratch buffers
    // and the tree-history rings of its fused merges (m_fuse_elem bytes per
    // element).
    [[nodiscard]] double fused_tile_working_set(SizeType fuse,
                                                SizeType tile) const noexcept;

    // Tile length for valid-mode fusion: kFuseTile, capped at the chunk.
    [[nodiscard]] SizeType fuse_tile_for(SizeType fuse) const noexcept;

    // kFDMTAutoFuse (see kFuseBudgetTotal and kFuseTileBudget).
    [[nodiscard]] SizeType auto_fuse_levels() const noexcept;

    /**
     * Fused replacement for initialise() + levels 1..fuse. Level-F sub-band
     * g depends only on the 2^F input channels below it, so each thread
     * builds one such group at a time: level-0 rows into a per-thread
     * scratch buffer, then each merge level ping-pongs between two scratch
     * buffers, and only level F is written to its real state buffer. The
     * group's rows (a few rows per channel) stay cache-resident, removing
     * the main-memory write + read of every intermediate level.
     */
    void initialise_fused(SizeType fuse);
    void initialise_fused_beam(SizeType fuse,
                               SizeType b,
                               SizeType slot,
                               SizeType tid,
                               int inner_threads);

    template <typename TIn, typename TOut>
    void fused_merge_tile(const TIn* __restrict__ in,
                          SizeType in_base,
                          TOut* __restrict__ out,
                          SizeType out_base,
                          bool to_level,
                          float* __restrict__ hist_b,
                          SizeType l,
                          SizeType c_begin,
                          SizeType c_end,
                          SizeType ts,
                          SizeType n,
                          SizeType slot) noexcept;

    // fused_merge_tile for the storage types of levels l - 1 and l.
    void fused_tile_dispatch(const std::byte* in,
                             SizeType in_base,
                             std::byte* out,
                             bool to_level,
                             float* hist_b,
                             SizeType l,
                             SizeType c_begin,
                             SizeType c_end,
                             SizeType ts,
                             SizeType n,
                             SizeType slot) noexcept;

    void initialise_fused_tiled(SizeType fuse);
    void initialise_fused_tiled_beam(SizeType fuse,
                                     SizeType b,
                                     SizeType slot,
                                     SizeType tid,
                                     int inner_threads);

    template <typename TInt>
    void initialise_fused_search_beam(SizeType fuse,
                                      TInt* history,
                                      SizeType b,
                                      SizeType slot,
                                      SizeType tid,
                                      int inner_threads);

    template <typename TIn, typename TOut, typename TInt>
    void fused_merge_tile_search(const TIn* __restrict__ in,
                                 SizeType in_base,
                                 TOut* __restrict__ out,
                                 bool to_level,
                                 TInt* __restrict__ hist_b,
                                 SizeType l,
                                 SizeType c_begin,
                                 SizeType c_end,
                                 SizeType ts,
                                 SizeType n,
                                 SizeType slot) noexcept;

    // ---------------------------------------------------------------------
    // Tree levels
    // ---------------------------------------------------------------------

    template <FDMTMode Mode, typename TIn, typename TOut>
    void execute_iter_typed_beam(SizeType i_iter,
                                 bool regular_only,
                                 SizeType b,
                                 SizeType slot,
                                 int inner_threads);

    void execute_iter_beam(SizeType i_iter,
                           bool regular_only,
                           SizeType b,
                           SizeType slot,
                           int inner_threads);

    void execute_iter(SizeType i_iter, bool regular_only = false);

}; // End FDMTCpuEngine definition

} // namespace dmt::algorithms::detail::fdmt_cpu
