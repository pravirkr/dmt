#pragma once

// Internal: the stateless boxcar search of CohFDMT blocks (CohFDMTBoxcar).
// Each coarse trial's fine FDMT rows are scored by the FDMTBoxcar engine as
// one beam, after a reset, through a driver that hands it the engine's
// output rows in place (crop offsets as row offsets, no lag).

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "dmt/algorithms/cfdmt_boxcar.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/boxcar_plans.hpp"
#include "dmt/common/candidate.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

namespace dmt::algorithms::detail {

class CohFDMTEngine;
class FDMTBoxcarEngine;
class CohFDMTRowsDriver;
struct NoiseTables;

/**
 * Search planes of a CohFDMT plan's fine rows: make_boxcar_plans() on the
 * fine FDMT plan, with no warm-up (every block is searched afresh and its
 * lead-in covers every width) and the noise tables of the CohFDMT output:
 * sigma = noise_sigma * sqrt(get_effective_variance_grid(w, live)[r]).
 * One table set serves every coarse trial (the grid is the same for all).
 */
[[nodiscard]] std::vector<plans::BoxcarPlanePlan>
make_cfdmt_boxcar_planes(const plans::CohFDMTPlan& plan,
                         const BoxcarConfig& config,
                         std::span<const uint8_t> live = {});

/**
 * The scorer's noise tables (thresh, inv_sigma; row-major (row, width), as
 * the plane's LUTs) of the channels `live` (nchans entries), for a block
 * whose effective mask differs from the constructor's. `id` keys the GPU
 * copies: unique per search.
 */
[[nodiscard]] std::shared_ptr<const NoiseTables>
make_cfdmt_noise_tables(const plans::CohFDMTPlan& plan,
                        const BoxcarConfig& config,
                        const plans::BoxcarPlanePlan& plane,
                        std::span<const uint8_t> live,
                        uint64_t id);

/**
 * One block at a time: the CohFDMT engine's front end, then per coarse
 * trial k the trial's fine rows, a scorer reset, a driven search of the
 * block's get_output_nsamps() samples from stream sample `first`, and a
 * flush. When the block's live channels (constructor mask AND per-call
 * mask AND not dead in the data) differ from the constructor's, each
 * trial gets that block's noise tables (BlockNoise without transition);
 * the last kCacheMasks table sets are kept. Candidates get dm_idx = k *
 * ndm_fine + r and that row's DM. With `drop_lead`, candidates whose window
 * ends in the lead-in (before first + lead) are left out: the previous block's
 * core holds them.
 *
 * `plan` is a lead-in plan (plans::detail::CohFDMTPlanAccess) of
 * lead_nsamps >= max_boxcar - 1. CPU, or a GPU (host results; device-input
 * calls run the front end, trials and scorer on the caller's stream).
 */
class CohFDMTBlockSearch {
public:
    /// With `defer`, the buffers are sized (memory_usage()) but allocated
    /// only by allocate(). Non-empty `prebuilt_planes` reuses planes built
    /// for another plan with the same channel FFT geometry (mbin, nchans,
    /// fine FDMT rows, config and kill_mask).
    CohFDMTBlockSearch(plans::CohFDMTPlan plan,
                       const BoxcarConfig& config,
                       Exec exec,
                       std::span<const uint8_t> kill_mask = {},
                       bool defer                         = false,
                       std::vector<plans::BoxcarPlanePlan> prebuilt_planes = {},
                       SizeType work_bytes                                 = 0);
    ~CohFDMTBlockSearch();
    CohFDMTBlockSearch(const CohFDMTBlockSearch&)            = delete;
    CohFDMTBlockSearch& operator=(const CohFDMTBlockSearch&) = delete;
    CohFDMTBlockSearch(CohFDMTBlockSearch&&)                 = delete;
    CohFDMTBlockSearch& operator=(CohFDMTBlockSearch&&)      = delete;

    /// Candidates of one block (valid until the next call). The counters
    /// leave out emitted lead-in candidates; on per-trial overflow, lead-in
    /// candidates dropped inside the scorer remain in dropped_global /
    /// dropped_per_dm and total_detected. input_sample_begin and input_nsamps
    /// give the stream samples the block owns.
    /// `n_valid` > 0: a tail block of which only the first n_valid raw
    /// samples per subband are data (CohFDMT::execute_tail()); only the
    /// outputs they make are searched.
    CandidateResultView search(std::span<const std::span<const uint8_t>> groups,
                               uint64_t first,
                               bool drop_lead,
                               const CohFDMTMask& mask = {},
                               SizeType n_valid        = 0);
    /// The same from device groups (GPU): the front end, trials and scorer
    /// run on `stream`; the input is consumed on return.
    CandidateResultView
    search(std::span<const DeviceSpan<const uint8_t>> groups,
           uint64_t first,
           bool drop_lead,
           Stream stream,
           const CohFDMTMask& mask = {},
           SizeType n_valid        = 0);

    /// Allocates what a deferred construction sized (no-op once done).
    void allocate();
    /// Memory of the instance (as allocated, or once allocate() runs).
    [[nodiscard]] CohFDMTBoxcarMemoryUsage memory_usage() const noexcept;

    [[nodiscard]] const plans::CohFDMTPlan& plan() const noexcept {
        return m_plan;
    }
    [[nodiscard]] std::span<const plans::BoxcarPlanePlan>
    planes() const noexcept {
        return m_planes;
    }
    [[nodiscard]] SizeType lead_nsamps() const noexcept { return m_lead; }
    [[nodiscard]] bool on_gpu() const noexcept { return m_gpu; }
    /// Per-block noise tables are in use (BoxcarConfig::per_call_masks,
    /// or since the first block whose live channels differed).
    [[nodiscard]] bool block_noise() const noexcept { return m_block_noise; }
    /// The last block's live channels.
    [[nodiscard]] std::span<const uint8_t> block_live() const noexcept {
        return m_live;
    }
    /// Table sets kept for recent masks, and computed so far.
    [[nodiscard]] SizeType cached_tables() const noexcept {
        return m_cache.size();
    }
    [[nodiscard]] uint64_t computed_tables() const noexcept {
        return m_next_id - 1;
    }
    /// Bytes of the transform, the scorer and the cached table sets.
    [[nodiscard]] SizeType memory_bytes() const noexcept;

    static constexpr SizeType kCacheMasks = 3;
    [[nodiscard]] CohFDMTBlockStats block_stats() const;

private:
    // Declaration order: the engines keep references to the plan, the
    // config and the planes.
    plans::CohFDMTPlan m_plan;
    BoxcarConfig m_config;
    std::vector<plans::BoxcarPlanePlan> m_planes;
    bool m_gpu;
    SizeType m_lead;
    std::unique_ptr<CohFDMTEngine> m_coh;
    CohFDMTRowsDriver* m_driver = nullptr; // owned by m_scorer
    std::unique_ptr<FDMTBoxcarEngine> m_scorer;
    std::vector<RawCandidate> m_cands;
    std::vector<CandidateCounts> m_batch_counts;
    std::vector<uint32_t> m_batch_offsets;
    std::vector<RawCandidate> m_batch_cands;
    CandidateCounts m_counts;
    CandidateCounts m_plane_counts;
    // Per-block noise: the constructor's live channels, the block's, its
    // tables (null: the planes'), and the tables of recent masks.
    std::vector<uint8_t> m_ctor_live;
    std::vector<uint8_t> m_live;
    bool m_block_noise = false;
    std::shared_ptr<const NoiseTables> m_tables;
    std::vector<
        std::pair<std::vector<uint8_t>, std::shared_ptr<const NoiseTables>>>
        m_cache;
    uint64_t m_next_id          = 1;
    SizeType m_noise_bytes      = 0; // the scorer's block_noise_bytes()
    SizeType m_noise_host_bytes = 0; // and block_noise_host_bytes()
    SizeType m_cap              = 0; // block candidate cap (incl. plane cap)
    SizeType m_cands_cap        = 0; // the candidate store's size
    bool m_allocated            = false;

    void enable_block_noise();
    void choose_tables(Stream stream);

    void collect(const CandidateResultView& view,
                 SizeType k,
                 uint64_t first,
                 uint64_t local_keep);
    CandidateResultView
    trials(uint64_t first, bool drop_lead, SizeType n_valid, Stream stream);
    void cap_candidates();
};

} // namespace dmt::algorithms::detail
