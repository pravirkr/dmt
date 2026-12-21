#include "dmt/cfdmt_boxcar.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/algorithms/cfdmt_boxcar.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"

#include "dmt/boxcar.hpp"
#include "dmt/boxcar_noise.hpp"
#include "dmt/cfdmt_common.hpp"
#include "dmt/engines.hpp"
#include "dmt/fdmt_search.hpp"
#include "dmt/logging.hpp"

namespace dmt::algorithms::detail {

// Hands the scorer one coarse trial's fine rows in place (host rows on the
// CPU, device rows on a GPU): row r of the trial's (ndm_fine, fdmt_nsamps)
// output starts at r * fdmt_nsamps + get_row_offsets()[r], on the
// bottom-channel time reference, no lag. The CohFDMT engine keeps the row
// tables (CohFDMTEngine::search_row_offsets()); row_offset is read only
// with row_lag set, hence the zero lags.
class CohFDMTRowsDriver final : public BoxcarDriver {
public:
    explicit CohFDMTRowsDriver(const plans::CohFDMTPlan& plan)
        : m_level(plan.get_fdmt_plan().get_niters()),
          m_chunk(plan.get_output_nsamps()),
          m_nsamps(m_chunk) {}

    // The engine's row tables, once it has allocated them.
    void set_row_tables(const SizeType* offset, const uint64_t* lag) {
        if (offset == nullptr || lag == nullptr) {
            throw std::logic_error("CohFDMTBoxcar: no search row tables");
        }
        m_offset = offset;
        m_lag    = lag;
    }

    // The next driven search's rows, their first stream sample and the
    // outputs to search (at most get_output_nsamps()).
    void set_rows(const float* rows, uint64_t first, SizeType n) noexcept {
        m_rows   = rows;
        m_first  = first;
        m_nsamps = n;
    }

    void search(std::span<const float> /*unused*/,
                FDMTSearchSink& /*unused*/) override {
        throw std::logic_error("CohFDMTBoxcar: the scorer runs driven only");
    }
    void search(DeviceSpan<const float> /*unused*/,
                FDMTSearchSink& /*unused*/,
                Stream /*unused*/) override {
        throw std::logic_error("CohFDMTBoxcar: the scorer runs driven only");
    }
    void search_driven(FDMTSearchSink& sink, Stream stream) override {
        if (m_rows == nullptr || m_offset == nullptr) {
            throw std::logic_error("CohFDMTBoxcar: no trial rows to search");
        }
        FDMTSearchInput in{};
        in.state             = m_rows;
        in.nsamps            = m_nsamps;
        in.sample_begin      = m_first;
        in.materialized_root = true;
        in.row_offset        = m_offset;
        in.row_lag           = m_lag;
        in.beam_begin        = 0;
        in.beam_count        = 1;
        in.stream            = stream;
        sink.consume(m_level, in);
    }
    void reset(Stream /*unused*/) override {}
    void allocate() override {}
    // The rows are the CohFDMT engine's: nothing to stage.
    bool set_search_keep(const uint8_t* /*keep*/, float /*fill*/) override {
        return true;
    }
    [[nodiscard]] FDMTMemoryUsage memory() const noexcept override {
        return {};
    }
    [[nodiscard]] SizeType chunk_nsamps() const noexcept override {
        return m_chunk;
    }
    [[nodiscard]] SizeType fuse_levels() const noexcept override { return 0; }

private:
    SizeType m_level;
    SizeType m_chunk;  // the plan's outputs per row
    SizeType m_nsamps; // this search's
    const SizeType* m_offset = nullptr;
    const uint64_t* m_lag    = nullptr;
    const float* m_rows      = nullptr;
    uint64_t m_first         = 0;
};

namespace {

// A plane's thresholds and 1/sigma ((d * nwidths) + f) for the live
// channels: sigma = noise_sigma * sqrt(variance grid), var 0 never fires.
void fill_cfdmt_tables(const plans::CohFDMTPlan& plan,
                       const BoxcarConfig& config,
                       const plans::BoxcarPlanePlan& p,
                       std::span<const uint8_t> live,
                       std::span<float> thresh,
                       std::span<float> inv_sigma) {
    const auto nrows = p.coord_indices.size();
    const auto nw    = p.widths.size();
    std::vector<double> vars(nrows * nw);
    plans::detail::CohFDMTPlanAccess::fine_variance_matrix(
        plan, p.widths, p.coord_indices, live, vars);
    const double noise_sigma   = static_cast<double>(config.noise_sigma);
    const double detect_thresh = static_cast<double>(config.detect_thresh);
    const bool norm            = plan.get_config().normalize;
    const auto n_block         = static_cast<double>(plan.get_msamp());
    for (SizeType d = 0; d < nrows; ++d) {
        for (SizeType f = 0; f < nw; ++f) {
            const SizeType i = (d * nw) + f;
            const double scale_block =
                norm ? std::max(0.0, 1.0 - (static_cast<double>(p.widths[f]) /
                                            n_block))
                     : 1.0;
            const double var = vars[i] * scale_block;
            float inv        = 0.0F;
            float th         = std::numeric_limits<float>::max();
            if (var > 0.0) {
                const double sigma = noise_sigma * std::sqrt(var);
                inv                = static_cast<float>(1.0 / sigma);
                th                 = static_cast<float>(detect_thresh * sigma);
                if (!utils::is_finite_bits(inv) || !utils::is_finite_bits(th) ||
                    inv <= 0.0F || th <= 0.0F) {
                    throw std::invalid_argument(
                        "CohFDMTBoxcar: noise threshold or scale leaves "
                        "finite float range");
                }
            }
            inv_sigma[i] = inv;
            thresh[i]    = th;
        }
    }
}

} // namespace

std::vector<plans::BoxcarPlanePlan>
make_cfdmt_boxcar_planes(const plans::CohFDMTPlan& plan,
                         const BoxcarConfig& config,
                         std::span<const uint8_t> live) {
    auto planes = make_boxcar_plans(plan.get_fdmt_plan(), config, true);
    for (auto& p : planes) {
        std::ranges::fill(p.warmup_samples, uint64_t{0});
        fill_cfdmt_tables(plan, config, p, live, p.raw_thresh_lut,
                          p.inv_sigma_lut);
    }
    return planes;
}

std::shared_ptr<const NoiseTables>
make_cfdmt_noise_tables(const plans::CohFDMTPlan& plan,
                        const BoxcarConfig& config,
                        const plans::BoxcarPlanePlan& plane,
                        std::span<const uint8_t> live,
                        uint64_t id) {
    auto t       = std::make_shared<NoiseTables>();
    const auto n = plane.coord_indices.size() * plane.widths.size();
    t->id        = id;
    t->thresh.resize(n);
    t->inv_sigma.resize(n);
    fill_cfdmt_tables(plan, config, plane, live, t->thresh, t->inv_sigma);
    return t;
}

namespace {

[[nodiscard]] bool is_gpu(const Exec& exec) noexcept {
#ifdef DMT_ENABLE_GPU
    return exec.backend == kGPUBackend;
#else
    static_cast<void>(exec);
    return false;
#endif
}

void check_config(const plans::CohFDMTPlan& plan,
                  const BoxcarConfig& config,
                  SizeType lead,
                  Exec exec) {
    if (exec.backend != Backend::kCPU && !is_gpu(exec)) {
        throw std::invalid_argument(
            fmt::format("CohFDMTBoxcar: the {} backend is not available",
                        to_string(exec.backend)));
    }
    if (config.use_trapezoid) {
        throw std::invalid_argument(
            "CohFDMTBoxcar: trapezoid widths are not supported "
            "(BoxcarConfig::use_trapezoid must be false)");
    }
    if (config.input_nbits != 32 || config.input_mean != 0.0F) {
        throw std::invalid_argument(
            "CohFDMTBoxcar: the search reads float rows (BoxcarConfig "
            "input_nbits must be 32 and input_mean 0)");
    }
    if (plan.get_fdmt_plan().get_subband_depth() != 0) {
        throw std::invalid_argument(
            "CohFDMTBoxcar: subband search is not supported");
    }
    if (config.max_boxcar == 0 || lead + 1 < config.max_boxcar) {
        throw std::logic_error(
            "CohFDMTBoxcar: the plan's lead-in is shorter than max_boxcar - 1");
    }
    if (plan.get_config().normalize && config.max_boxcar >= plan.get_msamp()) {
        throw std::invalid_argument(fmt::format(
            "CohFDMTBoxcar: max_boxcar={} must be strictly less than "
            "plan.get_msamp()={} when normalize is true",
            config.max_boxcar, plan.get_msamp()));
    }
}

} // namespace

CohFDMTBlockSearch::CohFDMTBlockSearch(
    plans::CohFDMTPlan plan,
    const BoxcarConfig& config,
    Exec exec,
    std::span<const uint8_t> kill_mask,
    bool defer,
    std::vector<plans::BoxcarPlanePlan> prebuilt_planes,
    SizeType work_bytes)
    : m_plan(std::move(plan)),
      m_config(resolve_screen_mode(config, is_gpu(exec))),
      m_gpu(is_gpu(exec)),
      m_lead(plans::detail::CohFDMTPlanAccess::lead_nsamps(m_plan)) {
    check_config(m_plan, m_config, m_lead, exec);
    if (m_plan.get_ndm() >
        static_cast<SizeType>(std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument(fmt::format(
            "CohFDMTBoxcar: total DM trial count ({}) exceeds uint32_t limit",
            m_plan.get_ndm()));
    }
    if (!kill_mask.empty() && kill_mask.size() != m_plan.get_nchans()) {
        throw std::invalid_argument(fmt::format(
            "CohFDMTBoxcar: kill_mask has {} entries, expected {} (nchans)",
            kill_mask.size(), m_plan.get_nchans()));
    }
    m_planes = prebuilt_planes.empty()
                   ? make_cfdmt_boxcar_planes(m_plan, m_config, kill_mask)
                   : std::move(prebuilt_planes);
    if (m_planes.size() != 1) {
        throw std::logic_error("CohFDMTBoxcar: expected one search plane");
    }
    m_ctor_live.assign(m_plan.get_nchans(), 1);
    for (SizeType c = 0; c < kill_mask.size(); ++c) {
        m_ctor_live[c] = kill_mask[c] != 0 ? 1 : 0;
    }
    m_live = m_ctor_live;
    CohFDMTEngineConfig coh_cfg;
    coh_cfg.exec       = exec;
    coh_cfg.work_bytes = work_bytes;
    coh_cfg.kill_mask =
        std::vector<uint8_t>(kill_mask.begin(), kill_mask.end());
    coh_cfg.stepwise         = true;
    coh_cfg.defer_allocation = true;
#ifdef DMT_ENABLE_GPU
    m_coh = m_gpu ? make_cfdmt_gpu(m_plan, coh_cfg)
                  : make_cfdmt_cpu(m_plan, coh_cfg);
#else
    m_coh = make_cfdmt_cpu(m_plan, coh_cfg);
#endif
    const auto& fp = m_plan.get_fdmt_plan();
    auto driver    = std::make_unique<CohFDMTRowsDriver>(m_plan);
    m_driver       = driver.get();
    FDMTEngineConfig ecfg;
    ecfg.use_box_smearing = true;
    ecfg.mode             = FDMTMode::kValid;
    ecfg.nbeams           = 1;
    ecfg.int_tree         = false;
    ecfg.exec             = exec;
    ecfg.max_fuse_levels  = fp.get_niters() - 1;
    ecfg.search_nbits     = 32;
    ecfg.search_only      = true;
    ecfg.defer_allocation = true;
    ecfg.stateless_scorer = true;
#ifdef DMT_ENABLE_GPU
    if (m_gpu) {
        m_scorer = make_fdmt_boxcar_gpu(fp, m_config, m_planes, ecfg,
                                        std::move(driver));
    } else {
        m_scorer = make_fdmt_boxcar_cpu(fp, m_config, m_planes, ecfg,
                                        std::move(driver));
    }
#else
    m_scorer =
        make_fdmt_boxcar_cpu(fp, m_config, m_planes, ecfg, std::move(driver));
#endif
    // What setting up the per-block tables adds to the scorer (counted
    // from the start: CohFDMTBoxcarMemoryUsage::tables).
    m_noise_bytes      = m_scorer->block_noise_bytes();
    m_noise_host_bytes = m_scorer->block_noise_host_bytes();
    if (m_config.per_call_masks) {
        enable_block_noise();
    }
    m_cap = m_config.max_candidates_per_plane != 0
                ? std::min(m_config.max_candidates,
                           m_config.max_candidates_per_plane)
                : m_config.max_candidates;
    m_cands_cap =
        (detail::is_keep_brightest(m_config.overflow_policy) ? 2 : 1) * m_cap;
    if (!defer) {
        allocate();
    }
}

void CohFDMTBlockSearch::allocate() {
    if (m_allocated) {
        return;
    }
    m_coh->allocate();
    m_driver->set_row_tables(m_coh->search_row_offsets(),
                             m_coh->search_row_lags());
    m_scorer->allocate();
    m_cands.reserve(m_cands_cap);
    m_allocated = true;
}

CohFDMTBoxcarMemoryUsage CohFDMTBlockSearch::memory_usage() const noexcept {
    const auto& p = m_planes.front();
    const SizeType table =
        2 * p.coord_indices.size() * p.widths.size() * sizeof(float);
    // The three kept table sets and their masks, in host memory.
    const SizeType cache = kCacheMasks * (table + m_plan.get_nchans());
    CohFDMTBoxcarMemoryUsage u;
    u.transform               = m_coh->memory_usage();
    u.search                  = m_scorer->memory_usage();
    const SizeType later_host = m_block_noise ? 0 : m_noise_host_bytes;
    u.tables     = (m_block_noise ? 0 : m_noise_bytes) + later_host + cache;
    u.candidates = m_cands_cap * sizeof(RawCandidate);
    u.host = m_gpu ? u.search.host + later_host + cache + u.candidates : 0;
    return u;
}

void CohFDMTBlockSearch::enable_block_noise() {
    // The rows are searched from each block's first sample after a reset,
    // so no table set needs a transition: no row supports.
    m_scorer->enable_block_noise(std::make_shared<const std::vector<uint64_t>>(
        m_planes.front().coord_indices.size(), uint64_t{0}));
    m_block_noise = true;
}

// The prepared block's tables: the planes' for the constructor's live
// channels, else those of its own (cached for the last kCacheMasks).
void CohFDMTBlockSearch::choose_tables(Stream stream) {
    m_coh->block_live(m_live, stream);
    if (m_live == m_ctor_live) {
        m_tables = nullptr;
        return;
    }
    if (!m_block_noise) {
        enable_block_noise();
    }
    for (auto it = m_cache.begin(); it != m_cache.end(); ++it) {
        if (it->first == m_live) {
            auto hit = std::move(*it);
            m_cache.erase(it);
            m_tables = hit.second;
            m_cache.push_back(std::move(hit));
            return;
        }
    }
    m_tables = make_cfdmt_noise_tables(m_plan, m_config, m_planes.front(),
                                       m_live, m_next_id);
    ++m_next_id;
    m_cache.emplace_back(m_live, m_tables);
    if (m_cache.size() > kCacheMasks) {
        m_cache.erase(m_cache.begin());
    }
}

CohFDMTBlockSearch::~CohFDMTBlockSearch() = default;

SizeType CohFDMTBlockSearch::memory_bytes() const noexcept {
    SizeType bytes = m_coh->memory_usage().total() +
                     m_scorer->memory_usage().total() +
                     (m_cands.capacity() * sizeof(RawCandidate));
    for (const auto& [mask, tables] : m_cache) {
        bytes += mask.size() + tables->bytes();
    }
    return bytes;
}

CohFDMTBlockStats CohFDMTBlockSearch::block_stats() const {
    return m_coh->block_stats();
}

// A trial's candidates, as the block's (row k * ndm_fine + r and its DM),
// except those whose window ends in the lead-in. The block keeps at most
// max_candidates, as one execute() of the scorer would: the first ones
// (trial order) or the brightest; the store never holds more than twice
// that.
void CohFDMTBlockSearch::collect(const CandidateResultView& view,
                                 SizeType k,
                                 uint64_t first,
                                 uint64_t local_keep) {
    const auto nfine     = m_plan.get_ndm_fine();
    const auto& dms      = m_plan.get_dm_grid_final();
    const SizeType cap   = m_cap;
    const bool brightest = detail::is_keep_brightest(m_config.overflow_policy);
    uint64_t lead_out    = 0;
    m_counts.emitted_count += view.emitted_count;
    m_counts.total_detected += view.total_detected;
    m_counts.dropped_global += view.dropped_global;
    m_counts.dropped_per_dm += view.dropped_per_dm;
    for (auto c : view.candidates) {
        if (c.peak_sample < local_keep) {
            ++lead_out;
            continue;
        }
        if (!brightest && m_cands.size() == cap) {
            --m_counts.emitted_count;
            ++m_counts.dropped_global;
            continue;
        }
        c.peak_sample += first;
        c.begin_sample += first;
        c.end_sample += first;
        const SizeType row = (k * nfine) + c.dm_idx;
        c.dm_idx           = static_cast<uint32_t>(row);
        c.dm               = dms[row];
        m_cands.push_back(c);
        if (m_cands.size() == 2 * cap) {
            cap_candidates();
        }
    }
    m_counts.emitted_count -= lead_out;
    m_counts.total_detected -= lead_out;
}

// The brightest m_cap of the store (kKeepBrightest / kKeepBrightestByWidth;
// under kDropNew the store never exceeds the cap).
void CohFDMTBlockSearch::cap_candidates() {
    const SizeType cap = m_cap;
    if (m_cands.size() <= cap) {
        return;
    }
    const uint32_t split_filter =
        m_planes.empty() ? 0U
                         : keep_width_split_point(m_config.overflow_policy, cap,
                                                  m_planes.front().widths,
                                                  m_config.max_boxcar);
    const SizeType kept = select_keep_brightest(m_cands.begin(), m_cands.end(),
                                                cap, split_filter);
    const auto excess   = static_cast<uint64_t>(m_cands.size() - kept);
    m_cands.resize(kept);
    m_counts.emitted_count -= excess;
    m_counts.dropped_global += excess;
}

namespace {

void check_first(uint64_t first, SizeType n) {
    if (first > UINT64_MAX - n) {
        throw std::overflow_error("CohFDMTBoxcar: stream sample overflows");
    }
}

} // namespace

CandidateResultView
CohFDMTBlockSearch::search(std::span<const std::span<const uint8_t>> groups,
                           uint64_t first,
                           bool drop_lead,
                           const CohFDMTMask& mask,
                           SizeType n_valid) {
    check_first(first, m_plan.get_output_nsamps());
    const auto valid =
        n_valid == 0 ? std::vector<SizeType>{}
                     : cfdmt::tail_valid(m_plan, n_valid, "CohFDMTBoxcar");
    m_coh->prepare(groups, mask, valid);
    return trials(first, drop_lead, n_valid, {});
}

CandidateResultView
CohFDMTBlockSearch::search(std::span<const DeviceSpan<const uint8_t>> groups,
                           uint64_t first,
                           bool drop_lead,
                           Stream stream,
                           const CohFDMTMask& mask,
                           SizeType n_valid) {
    check_first(first, m_plan.get_output_nsamps());
    const auto valid =
        n_valid == 0 ? std::vector<SizeType>{}
                     : cfdmt::tail_valid(m_plan, n_valid, "CohFDMTBoxcar");
    m_coh->prepare(groups, mask, valid, stream);
    return trials(first, drop_lead, n_valid, stream);
}

// The prepared block's trials, one at a time; a tail block (n_valid > 0)
// searches only the outputs its data make (cfdmt::tail_outputs()).
CandidateResultView CohFDMTBlockSearch::trials(uint64_t first,
                                               bool drop_lead,
                                               SizeType n_valid,
                                               Stream stream) {
    const SizeType n = n_valid == 0 ? m_plan.get_output_nsamps()
                                    : cfdmt::tail_outputs(m_plan, n_valid);
    choose_tables(stream);
    m_cands.clear();
    m_counts                  = {};
    const uint64_t keep_from  = drop_lead ? first + m_lead : first;
    const uint64_t local_keep = drop_lead ? m_lead : 0;
    // Nothing to keep: a tail too short to reach past the lead-in.
    const SizeType ntrials = first + n > keep_from ? m_plan.get_ndm_coh() : 0;
    const auto run_single_trial = [&](SizeType k) {
        const float* rows = m_gpu ? m_coh->trial_device(k, stream).data()
                                  : m_coh->trial(k).data();
        m_driver->set_rows(rows, 0, n);
        m_scorer->reset_history(stream);
        if (m_block_noise) {
            // After the reset: a reset drops a pushed entry.
            BlockNoise entry;
            entry.steady = m_tables;
            m_scorer->push_block_noise(std::move(entry));
        }
        if (m_gpu) {
            static_cast<void>(
                m_scorer->execute_driven(0, n, true, local_keep, stream));
            collect(m_scorer->copy_result(stream), k, first, local_keep);
        } else {
            collect(m_scorer->execute_driven(0, n, true, local_keep), k, first,
                    local_keep);
        }
    };
    const SizeType batch_slots = m_gpu ? m_scorer->result_batch_slots() : 0;
    if (batch_slots > 1 && ntrials > 1) {
        for (SizeType k0 = 0; k0 < ntrials; k0 += batch_slots) {
            const SizeType nb = std::min(batch_slots, ntrials - k0);
            m_scorer->begin_result_batch(nb, stream);
            for (SizeType s = 0; s < nb; ++s) {
                const SizeType k  = k0 + s;
                const float* rows = m_coh->trial_device(k, stream).data();
                m_driver->set_rows(rows, 0, n);
                m_scorer->reset_history(stream);
                if (m_block_noise) {
                    BlockNoise entry;
                    entry.steady = m_tables;
                    m_scorer->push_block_noise(std::move(entry));
                }
                static_cast<void>(
                    m_scorer->execute_driven(0, n, true, local_keep, stream));
                m_scorer->stash_result(s, stream);
            }
            if (m_scorer->drain_result_batch(nb, stream, m_batch_counts,
                                             m_batch_offsets, m_batch_cands)) {
                for (SizeType s = 0; s < nb; ++s) {
                    const auto& cnt = m_batch_counts[s];
                    const auto off  = m_batch_offsets[s];
                    CandidateResultView view;
                    static_cast<CandidateCounts&>(view) = cnt;
                    view.candidates = std::span<const RawCandidate>(
                        m_batch_cands.data() + off,
                        static_cast<SizeType>(cnt.emitted_count));
                    collect(view, k0 + s, first, local_keep);
                }
            } else {
                for (SizeType s = 0; s < nb; ++s) {
                    run_single_trial(k0 + s);
                }
            }
        }
    } else {
        for (SizeType k = 0; k < ntrials; ++k) {
            // Score in block-local sample indices [0, n) after reset_history(),
            // then offset kept candidates by `first` in collect(). That way
            // skip_cold_prefix suppresses zero-padded partial windows [0, w -
            // 2] on every block (not only block 0) so cold lead-in windows
            // never enter peak tracking or consume per-DM caps on later blocks.
            run_single_trial(k);
        }
    }
    m_driver->set_rows(nullptr, 0, 0);
    cap_candidates();
    m_plane_counts = m_counts;
    CandidateResultView out;
    static_cast<CandidateCounts&>(out) = m_counts;
    out.candidates                     = m_cands;
    out.input_sample_begin             = keep_from;
    out.input_nsamps = first + n > keep_from
                           ? static_cast<SizeType>(first + n - keep_from)
                           : 0;
    out.plane_counts = std::span<const CandidateCounts>(&m_plane_counts, 1);
    return out;
}

} // namespace dmt::algorithms::detail

namespace dmt::algorithms {

namespace {

// The engines take raw bytes; complex float samples are their float32
// elements' bytes (BasebandFormat nbits 32).
template <BasebandDataType DataType>
std::span<const uint8_t> bytes_of(std::span<const DataType> s) {
    return {reinterpret_cast<const uint8_t*>(s.data()), s.size_bytes()};
}
template <BasebandDataType DataType>
DeviceSpan<const uint8_t> bytes_of(DeviceSpan<const DataType> s) {
    if (s.count > std::numeric_limits<SizeType>::max() / sizeof(DataType)) {
        throw std::invalid_argument(
            "CohFDMTBoxcar: device span byte length overflows SizeType");
    }
    DeviceSpan<const uint8_t> out;
    out.handle      = s.handle;
    out.byte_offset = s.byte_offset;
    out.count       = s.count * sizeof(DataType);
    out.device      = s.device;
    return out;
}

void check_boxcar_inputs(const CohFDMTBoxcarConfig& config) {
    if (!config.cfdmt.normalize) {
        throw std::invalid_argument(
            "CohFDMTBoxcar: CohFDMTConfig::normalize must be true (the noise "
            "tables describe the normalised output)");
    }
    if (config.boxcar.max_boxcar == 0) {
        throw std::invalid_argument(
            "CohFDMTBoxcar: BoxcarConfig::max_boxcar must be >= 1");
    }
}

// execute_tail()'s n_valid for the block search, where 0 means a whole
// block: 0 itself is refused as CohFDMT::execute_tail() refuses it.
SizeType tail_n(SizeType n_valid) {
    if (n_valid == 0) {
        throw std::invalid_argument(
            "CohFDMTBoxcar: execute_tail() n_valid must be at least 1");
    }
    return n_valid;
}

} // namespace

class CohFDMTBoxcar::Impl {
public:
    Impl(const CohFDMTBoxcarConfig& config,
         Exec exec,
         std::span<const uint8_t> kill_mask,
         bool estimate_only = false,
         bool minimum_only  = false)
        : m_config(config),
          m_exec(exec) {
        check_boxcar_inputs(config);
        using SearchPtr  = std::unique_ptr<detail::CohFDMTBlockSearch>;
        const auto build = [&](plans::CohFDMTPlan plan, const SearchPtr* reuse,
                               SizeType work_bytes) -> SearchPtr {
            std::vector<plans::BoxcarPlanePlan> planes;
            if (reuse != nullptr &&
                (*reuse)->plan().get_msamp() == plan.get_msamp() &&
                (*reuse)->plan().get_mbin() == plan.get_mbin()) {
                const auto src = (*reuse)->planes();
                planes.assign(src.begin(), src.end());
            }
            return std::make_unique<detail::CohFDMTBlockSearch>(
                std::move(plan), config.boxcar, exec, kill_mask, true,
                std::move(planes), work_bytes);
        };
        const auto budgeted = [](const SearchPtr& s) {
            return s->memory_usage().budgeted();
        };
        const auto plan_of =
            [](const SearchPtr& s) -> const plans::CohFDMTPlan& {
            return s->plan();
        };
        m_search = minimum_only
                       ? cfdmt::fit_minimum_block(config.cfdmt,
                                                  config.boxcar.max_boxcar - 1,
                                                  build, budgeted, plan_of)
                       : cfdmt::fit_auto_block(config.cfdmt,
                                               config.boxcar.max_boxcar - 1,
                                               exec.backend, "CohFDMTBoxcar",
                                               build, budgeted, plan_of);
        if (!estimate_only && !minimum_only) {
            m_search->allocate();
            const auto msamp  = m_search->plan().get_msamp();
            const double frac = static_cast<double>(config.boxcar.max_boxcar) /
                                static_cast<double>(msamp);
            if (frac > 0.1) {
                logging::debug(
                    "CohFDMTBoxcar: max_boxcar={} is {:.1f}% of block "
                    "msamp={}; per-block channel mean subtraction removes "
                    "w/msamp of wide-pulse flux; raise block_nsamps or lower "
                    "max_boxcar",
                    config.boxcar.max_boxcar, 100.0 * frac, msamp);
            }
        }
    }

    template <BasebandDataType DataType> void check_input_type() const {
        constexpr bool kIsFloat = std::is_same_v<DataType, std::complex<float>>;
        const bool want_float   = m_search->plan().get_format().nbits == 32;
        if (kIsFloat != want_float) {
            throw std::invalid_argument(fmt::format(
                "CohFDMTBoxcar: BasebandFormat nbits={} takes {} input",
                m_search->plan().get_format().nbits,
                want_float ? "std::complex<float>"
                           : "byte (char, int8, uint8)"));
        }
    }

    template <BasebandDataType DataType>
    CandidateResultView run(std::span<const std::span<const DataType>> groups,
                            const CohFDMTMask& mask,
                            SizeType n_valid = 0) {
        check_input_type<DataType>();
        std::vector<std::span<const uint8_t>> bytes;
        bytes.reserve(groups.size());
        for (const auto& g : groups) {
            bytes.push_back(bytes_of(g));
        }
        return next_block(
            [&](uint64_t first, bool drop_lead) {
                return m_search->search(bytes, first, drop_lead, mask, n_valid);
            },
            n_valid != 0);
    }

    template <BasebandDataType DataType>
    CandidateResultView run(std::span<const DeviceSpan<const DataType>> groups,
                            const CohFDMTMask& mask,
                            Stream stream,
                            SizeType n_valid = 0) {
        if (!m_search->on_gpu()) {
            detail::throw_no_device_memory("CohFDMTBoxcar::execute",
                                           m_exec.backend);
        }
        check_input_type<DataType>();
        std::vector<DeviceSpan<const uint8_t>> bytes;
        bytes.reserve(groups.size());
        for (const auto& g : groups) {
            detail::check_device(g.device, m_exec.backend, m_exec.device,
                                 "CohFDMTBoxcar::execute");
            bytes.push_back(bytes_of(g));
        }
        return next_block(
            [&](uint64_t first, bool drop_lead) {
                return m_search->search(bytes, first, drop_lead, stream, mask,
                                        n_valid);
            },
            n_valid != 0);
    }

    // Searches the stream's next block with `search(first, drop_lead)`;
    // a tail ends the stream.
    template <typename Search>
    CandidateResultView next_block(const Search& search, bool tail = false) {
        if (m_ended) {
            throw std::logic_error(
                "CohFDMTBoxcar: the stream ended with execute_tail(); call "
                "reset_history() to start a new one");
        }
        const auto& plan  = m_search->plan();
        const auto core   = plan.get_stride_nsamps() / plan.get_n_p();
        const auto result = search(m_blocks * core, m_blocks > 0);
        ++m_blocks;
        m_searched = std::max<uint64_t>(m_searched, result.input_sample_begin +
                                                        result.input_nsamps);
        m_ended    = tail;
        return result;
    }

    void reset() noexcept {
        m_blocks   = 0;
        m_searched = 0;
        m_ended    = false;
    }

    CohFDMTBoxcarConfig m_config;
    Exec m_exec;
    std::unique_ptr<detail::CohFDMTBlockSearch> m_search;
    uint64_t m_blocks   = 0;     // blocks searched since the stream started
    uint64_t m_searched = 0;     // stream output samples searched
    bool m_ended        = false; // execute_tail() ended the stream
};

CohFDMTBoxcar::CohFDMTBoxcar(const CohFDMTBoxcarConfig& config,
                             Exec exec,
                             std::span<const uint8_t> kill_mask)
    : m_impl(std::make_unique<Impl>(config, exec, kill_mask)) {}
CohFDMTBoxcar::~CohFDMTBoxcar()                                   = default;
CohFDMTBoxcar::CohFDMTBoxcar(CohFDMTBoxcar&&) noexcept            = default;
CohFDMTBoxcar& CohFDMTBoxcar::operator=(CohFDMTBoxcar&&) noexcept = default;

template <BasebandDataType DataType>
CandidateResultView CohFDMTBoxcar::execute(std::span<const DataType> data_in) {
    return execute(data_in, CohFDMTMask{});
}
template <BasebandDataType DataType>
CandidateResultView CohFDMTBoxcar::execute(std::span<const DataType> data_in,
                                           const CohFDMTMask& mask) {
    return m_impl->run<DataType>(
        std::span<const std::span<const DataType>>(&data_in, 1), mask);
}
template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute(std::span<const std::span<const DataType>> groups) {
    return execute(groups, CohFDMTMask{});
}
template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute(std::span<const std::span<const DataType>> groups,
                       const CohFDMTMask& mask) {
    return m_impl->run<DataType>(groups, mask);
}
template <BasebandDataType DataType>
CandidateResultView CohFDMTBoxcar::execute(DeviceSpan<const DataType> d_data_in,
                                           Stream stream) {
    return execute(d_data_in, CohFDMTMask{}, stream);
}
template <BasebandDataType DataType>
CandidateResultView CohFDMTBoxcar::execute(DeviceSpan<const DataType> d_data_in,
                                           const CohFDMTMask& mask,
                                           Stream stream) {
    return m_impl->run<DataType>(
        std::span<const DeviceSpan<const DataType>>(&d_data_in, 1), mask,
        stream);
}
template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute(std::span<const DeviceSpan<const DataType>> d_groups,
                       Stream stream) {
    return execute(d_groups, CohFDMTMask{}, stream);
}
template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute(std::span<const DeviceSpan<const DataType>> d_groups,
                       const CohFDMTMask& mask,
                       Stream stream) {
    return m_impl->run<DataType>(d_groups, mask, stream);
}

template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute_tail(std::span<const DataType> data_in,
                            SizeType n_valid) {
    return execute_tail(data_in, n_valid, CohFDMTMask{});
}
template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute_tail(std::span<const DataType> data_in,
                            SizeType n_valid,
                            const CohFDMTMask& mask) {
    return m_impl->run<DataType>(
        std::span<const std::span<const DataType>>(&data_in, 1), mask,
        tail_n(n_valid));
}
template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute_tail(std::span<const std::span<const DataType>> groups,
                            SizeType n_valid) {
    return execute_tail(groups, n_valid, CohFDMTMask{});
}
template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute_tail(std::span<const std::span<const DataType>> groups,
                            SizeType n_valid,
                            const CohFDMTMask& mask) {
    return m_impl->run<DataType>(groups, mask, tail_n(n_valid));
}
template <BasebandDataType DataType>
CandidateResultView CohFDMTBoxcar::execute_tail(
    DeviceSpan<const DataType> d_data_in, SizeType n_valid, Stream stream) {
    return execute_tail(d_data_in, n_valid, CohFDMTMask{}, stream);
}
template <BasebandDataType DataType>
CandidateResultView
CohFDMTBoxcar::execute_tail(DeviceSpan<const DataType> d_data_in,
                            SizeType n_valid,
                            const CohFDMTMask& mask,
                            Stream stream) {
    return m_impl->run<DataType>(
        std::span<const DeviceSpan<const DataType>>(&d_data_in, 1), mask,
        stream, tail_n(n_valid));
}
template <BasebandDataType DataType>
CandidateResultView CohFDMTBoxcar::execute_tail(
    std::span<const DeviceSpan<const DataType>> d_groups,
    SizeType n_valid,
    Stream stream) {
    return execute_tail(d_groups, n_valid, CohFDMTMask{}, stream);
}
template <BasebandDataType DataType>
CandidateResultView CohFDMTBoxcar::execute_tail(
    std::span<const DeviceSpan<const DataType>> d_groups,
    SizeType n_valid,
    const CohFDMTMask& mask,
    Stream stream) {
    return m_impl->run<DataType>(d_groups, mask, stream, tail_n(n_valid));
}

void CohFDMTBoxcar::reset_history() noexcept { m_impl->reset(); }
uint64_t CohFDMTBoxcar::get_searched_nsamps() const noexcept {
    return m_impl->m_searched;
}
uint64_t CohFDMTBoxcar::get_candidate_frontier() const noexcept {
    return get_searched_nsamps();
}
CohFDMTBoxcarMemoryUsage CohFDMTBoxcar::get_memory_usage() const noexcept {
    return m_impl->m_search->memory_usage();
}
CohFDMTBoxcarMemoryUsage
CohFDMTBoxcar::estimate_memory(const CohFDMTBoxcarConfig& config,
                               Exec exec,
                               std::span<const uint8_t> kill_mask) {
    const Impl impl(config, exec, kill_mask, true);
    return impl.m_search->memory_usage();
}
CohFDMTBoxcarPlan
CohFDMTBoxcar::estimate_plan(const CohFDMTBoxcarConfig& config,
                             Exec exec,
                             std::span<const uint8_t> kill_mask) {
    const Impl impl(config, exec, kill_mask, true);
    return {.plan   = impl.m_search->plan(),
            .memory = impl.m_search->memory_usage()};
}
CohFDMTBoxcarMemoryUsage
CohFDMTBoxcar::estimate_minimum_memory(const CohFDMTBoxcarConfig& config,
                                       Exec exec,
                                       std::span<const uint8_t> kill_mask) {
    const Impl impl(config, exec, kill_mask, true, true);
    return impl.m_search->memory_usage();
}
const plans::CohFDMTPlan& CohFDMTBoxcar::get_plan() const noexcept {
    return m_impl->m_search->plan();
}
const CohFDMTBoxcarConfig& CohFDMTBoxcar::get_config() const noexcept {
    return m_impl->m_config;
}
std::span<const plans::BoxcarPlanePlan>
CohFDMTBoxcar::get_search_plans() const noexcept {
    return m_impl->m_search->planes();
}
SizeType CohFDMTBoxcar::get_lead_in_nsamps() const noexcept {
    return m_impl->m_search->lead_nsamps();
}
SizeType CohFDMTBoxcar::get_block_nsamps() const noexcept {
    return get_plan().get_block_nsamps();
}
SizeType CohFDMTBoxcar::get_stride_nsamps() const noexcept {
    return get_plan().get_stride_nsamps();
}
SizeType CohFDMTBoxcar::get_input_size(SizeType igroup) const {
    return get_plan().get_input_size(igroup);
}
CohFDMTBlockStats CohFDMTBoxcar::get_block_stats() const {
    return m_impl->m_search->block_stats();
}
Backend CohFDMTBoxcar::backend() const noexcept {
    return m_impl->m_exec.backend;
}
int CohFDMTBoxcar::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->m_exec.nthreads)
                                      : 1;
}
int CohFDMTBoxcar::device() const noexcept {
    return backend() == Backend::kCPU ? -1 : m_impl->m_exec.device;
}
std::string CohFDMTBoxcar::summary() const {
    const auto& b      = m_impl->m_config.boxcar;
    const auto& planes = get_search_plans();
    std::string out    = get_plan().summary();
    out += fmt::format(
        "Boxcar search: {} widths up to {} (wtsp {}), threshold {} sigma, "
        "noise_sigma {}, lead-in {} samples per block; {} coarse trials of "
        "{} rows searched one at a time\n",
        planes.empty() ? 0 : planes[0].widths.size(), b.max_boxcar, b.wtsp,
        b.detect_thresh, b.noise_sigma, get_lead_in_nsamps(),
        get_plan().get_ndm_coh(), get_plan().get_ndm_fine());
    const auto msamp = get_plan().get_msamp();
    if (static_cast<double>(b.max_boxcar) / static_cast<double>(msamp) > 0.1) {
        out += fmt::format(
            "Note: max_boxcar ({}) is {:.1f}% of block msamp ({}); per-block "
            "mean subtraction removes ~w/msamp of wide-pulse flux\n",
            b.max_boxcar,
            100.0 * static_cast<double>(b.max_boxcar) /
                static_cast<double>(msamp),
            msamp);
    }
    return out;
}

#define DMT_CFDMT_BOXCAR_INSTANTIATE(T)                                        \
    template CandidateResultView CohFDMTBoxcar::execute<T>(                    \
        std::span<const T>);                                                   \
    template CandidateResultView CohFDMTBoxcar::execute<T>(                    \
        std::span<const T>, const CohFDMTMask&);                               \
    template CandidateResultView CohFDMTBoxcar::execute<T>(                    \
        std::span<const std::span<const T>>);                                  \
    template CandidateResultView CohFDMTBoxcar::execute<T>(                    \
        std::span<const std::span<const T>>, const CohFDMTMask&);              \
    template CandidateResultView CohFDMTBoxcar::execute<T>(                    \
        DeviceSpan<const T>, Stream);                                          \
    template CandidateResultView CohFDMTBoxcar::execute<T>(                    \
        DeviceSpan<const T>, const CohFDMTMask&, Stream);                      \
    template CandidateResultView CohFDMTBoxcar::execute<T>(                    \
        std::span<const DeviceSpan<const T>>, Stream);                         \
    template CandidateResultView CohFDMTBoxcar::execute<T>(                    \
        std::span<const DeviceSpan<const T>>, const CohFDMTMask&, Stream);     \
    template CandidateResultView CohFDMTBoxcar::execute_tail<T>(               \
        std::span<const T>, SizeType);                                         \
    template CandidateResultView CohFDMTBoxcar::execute_tail<T>(               \
        std::span<const T>, SizeType, const CohFDMTMask&);                     \
    template CandidateResultView CohFDMTBoxcar::execute_tail<T>(               \
        std::span<const std::span<const T>>, SizeType);                        \
    template CandidateResultView CohFDMTBoxcar::execute_tail<T>(               \
        std::span<const std::span<const T>>, SizeType, const CohFDMTMask&);    \
    template CandidateResultView CohFDMTBoxcar::execute_tail<T>(               \
        DeviceSpan<const T>, SizeType, Stream);                                \
    template CandidateResultView CohFDMTBoxcar::execute_tail<T>(               \
        DeviceSpan<const T>, SizeType, const CohFDMTMask&, Stream);            \
    template CandidateResultView CohFDMTBoxcar::execute_tail<T>(               \
        std::span<const DeviceSpan<const T>>, SizeType, Stream);               \
    template CandidateResultView CohFDMTBoxcar::execute_tail<T>(               \
        std::span<const DeviceSpan<const T>>, SizeType, const CohFDMTMask&,    \
        Stream);

DMT_CFDMT_BOXCAR_INSTANTIATE(char)
DMT_CFDMT_BOXCAR_INSTANTIATE(int8_t)
DMT_CFDMT_BOXCAR_INSTANTIATE(uint8_t)
DMT_CFDMT_BOXCAR_INSTANTIATE(std::complex<float>)
#undef DMT_CFDMT_BOXCAR_INSTANTIATE

} // namespace dmt::algorithms
