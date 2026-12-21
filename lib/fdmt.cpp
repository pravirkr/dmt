#include "dmt/algorithms/fdmt.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/beam_state.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/beam_state_internal.hpp"
#include "dmt/bit_pack_utils.hpp"
#include "dmt/engines.hpp"
#include "dmt/modes.hpp"

namespace dmt::algorithms {

namespace {

std::unique_ptr<detail::FDMTEngine>
make_fdmt_engine(const plans::FDMTPlan& plan,
                 const detail::FDMTEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return detail::make_fdmt_cpu(plan, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == detail::kGPUBackend) {
        return detail::make_fdmt_gpu(plan, cfg);
    }
#endif
    detail::throw_unavailable("FDMT", cfg.exec.backend);
}

detail::FDMTEngineAttempt
try_make_fdmt_engine(const plans::FDMTPlan& plan,
                     const detail::FDMTEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return detail::try_make_fdmt_cpu(plan, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == detail::kGPUBackend) {
        return detail::try_make_fdmt_gpu(plan, cfg);
    }
#endif
    detail::throw_unavailable("FDMT", cfg.exec.backend);
}

} // namespace

class FDMT::Impl {
public:
    Impl(plans::FDMTPlan plan,
         bool use_box_smearing,
         std::string_view mode,
         SizeType nbeams,
         SizeType fuse_levels,
         bool int_tree,
         Exec exec,
         SizeType chunk_nsamps,
         SizeType max_memory_bytes)
        : m_plan(std::move(plan)),
          m_cfg{
              .use_box_smearing = use_box_smearing,
              .mode             = parse_fdmt_mode(mode),
              .nbeams           = nbeams,
              .fuse_levels      = fuse_levels,
              .int_tree         = int_tree,
              .exec             = exec,
              .chunk_nsamps     = chunk_nsamps,
              .max_memory_bytes = max_memory_bytes,
          },
          m_engine(make_fdmt_engine(m_plan, m_cfg)),
          m_swapper(exec.backend != Backend::kCPU
                        ? std::make_unique<detail::GpuBeamSwapper>(
                              exec.device, m_engine->beam_state_bytes())
                        : nullptr) {}

    // The engine holds a reference to m_plan; declaration order matters.
    plans::FDMTPlan m_plan;
    detail::FDMTEngineConfig m_cfg;
    std::unique_ptr<detail::FDMTEngine> m_engine;
    std::unique_ptr<detail::GpuBeamSwapper> m_swapper;
    detail::BeamModeLatch m_beam_latch;

    [[nodiscard]] uint64_t beam_layout_id() const noexcept {
        detail::BeamLayoutHasher h;
        h.mix_u64(static_cast<uint64_t>(detail::BeamEngineKind::kFDMT));
        h.mix_u64(m_engine->beam_state_layout_hash());
        h.mix_u64(m_engine->beam_state_bytes());
        return h.h;
    }

    void require_single_beam(std::string_view where) const {
        if (m_cfg.nbeams != 1) {
            throw std::invalid_argument(fmt::format(
                "FDMT::{}: BeamState API requires nbeams == 1 (got {})", where,
                m_cfg.nbeams));
        }
    }

    template <typename ExecFn>
    void run_beam_batch(std::span<BeamState* const> states,
                        Stream compute_stream,
                        SizeType advance_samples,
                        bool mark_ended,
                        std::string_view where,
                        const ExecFn& exec_fn) {
        m_beam_latch.enter_external(fmt::format("FDMT::{}", where),
                                    m_cfg.nbeams);
        const bool is_gpu = !on_cpu();
        detail::BeamBatchGuard guard(states, beam_layout_id(),
                                     is_gpu ? m_cfg.exec.device : -1, is_gpu,
                                     fmt::format("FDMT::{}", where));
        for (SizeType i = 0; i < states.size(); ++i) {
            if (states[i]->ended()) {
                throw std::logic_error(fmt::format(
                    "FDMT::{}: BeamState {} already ended with execute_tail(); "
                    "call reset_history(state) first",
                    where, i));
            }
        }
        if (states.empty()) {
            return;
        }
        auto import_fn = [&](const void* src, const detail::BeamStateImpl& st,
                             Stream s) {
            m_engine->import_beam_state(src, st.scalars, s);
        };
        auto export_fn = [&](void* dst, detail::BeamStateImpl& st, Stream s) {
            m_engine->export_beam_state(dst, st.scalars, s);
            st.stream_position += advance_samples;
            if (mark_ended) {
                st.ended = true;
            }
        };
        if (m_swapper) {
            m_swapper->run_batch(states, compute_stream, import_fn, exec_fn,
                                 export_fn);
        } else {
            for (SizeType i = 0; i < states.size(); ++i) {
                auto* st = detail::BeamStateAccess::get(*states[i]);
                import_fn(st->data_ptr(), *st, compute_stream);
                exec_fn(i, compute_stream);
                export_fn(st->data_ptr(), *st, compute_stream);
            }
        }
    }

    [[nodiscard]] bool on_cpu() const noexcept {
        return m_cfg.exec.backend == Backend::kCPU;
    }

    // The CPU stepper has no queue: a stream there is a caller mistake.
    void check_stream(Stream stream, std::string_view what) const {
        if (on_cpu() && stream.native != nullptr) {
            throw std::invalid_argument(fmt::format(
                "FDMT::{}: a stream was given, but the cpu backend has none",
                what));
        }
    }

    template <typename T>
    void check_device(const DeviceSpan<T>& span, std::string_view what) const {
        detail::check_device(span.device, m_cfg.exec.backend, m_cfg.exec.device,
                             what);
    }

    /// execute_tail() ended the stream: its history holds padding.
    bool m_ended{false};

    void check_open(std::string_view what) const {
        if (m_ended) {
            throw std::logic_error(fmt::format(
                "FDMT::{}: the stream ended with execute_tail(); call "
                "reset_history() (or load_history()) to start another",
                what));
        }
    }

    void check_tail(SizeType n_tail) const {
        check_open("execute_tail");
        if (m_cfg.mode != FDMTMode::kValid) {
            throw std::invalid_argument(
                "FDMT::execute_tail: needs mode 'valid' (a stream)");
        }
        if (n_tail == 0 || n_tail > m_plan.get_nsamps()) {
            throw std::invalid_argument(fmt::format(
                "FDMT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
                m_plan.get_nsamps(), n_tail));
        }
    }
};

FDMT::FDMT(float f_min,
           float f_max,
           SizeType nchans,
           SizeType nsamps,
           float tsamp,
           IndexType dt_max,
           IndexType dt_min,
           SizeType dt_step,
           bool use_box_smearing,
           std::string_view mode,
           Exec exec,
           SizeType nbeams,
           SizeType fuse_levels,
           bool int_tree,
           SizeType chunk_nsamps,
           SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(plans::FDMTPlan(f_min,
                                                    f_max,
                                                    nchans,
                                                    nsamps,
                                                    tsamp,
                                                    dt_max,
                                                    dt_min,
                                                    dt_step,
                                                    mode),
                                    use_box_smearing,
                                    mode,
                                    nbeams,
                                    fuse_levels,
                                    int_tree,
                                    exec,
                                    chunk_nsamps,
                                    max_memory_bytes)) {}

FDMT::FDMT(float f_min,
           float f_max,
           SizeType nchans,
           SizeType nsamps,
           float tsamp,
           const std::vector<IndexType>& dt_grid,
           bool use_box_smearing,
           std::string_view mode,
           Exec exec,
           SizeType nbeams,
           SizeType fuse_levels,
           bool int_tree,
           SizeType chunk_nsamps,
           SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(
          plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_grid, mode),
          use_box_smearing,
          mode,
          nbeams,
          fuse_levels,
          int_tree,
          exec,
          chunk_nsamps,
          max_memory_bytes)) {}

FDMT::FDMT(float f_min,
           float f_max,
           SizeType nchans,
           SizeType nsamps,
           float tsamp,
           const std::vector<float>& dm_grid,
           bool use_box_smearing,
           std::string_view mode,
           Exec exec,
           SizeType nbeams,
           SizeType fuse_levels,
           bool int_tree,
           SizeType chunk_nsamps,
           SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(
          plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dm_grid, mode),
          use_box_smearing,
          mode,
          nbeams,
          fuse_levels,
          int_tree,
          exec,
          chunk_nsamps,
          max_memory_bytes)) {}

FDMT::FDMT(plans::FDMTPlan plan,
           bool use_box_smearing,
           Exec exec,
           SizeType nbeams,
           SizeType fuse_levels,
           bool int_tree,
           SizeType chunk_nsamps,
           SizeType max_memory_bytes)
    // Read the mode (a string literal) before the plan is moved.
    : m_impl([&] {
          const auto mode = plan.get_mode();
          return std::make_unique<Impl>(std::move(plan), use_box_smearing, mode,
                                        nbeams, fuse_levels, int_tree, exec,
                                        chunk_nsamps, max_memory_bytes);
      }()) {}

namespace {

FDMTMemoryEstimate make_fdmt_estimate(const plans::FDMTPlan& plan,
                                      const detail::FDMTEngine& engine,
                                      Exec exec,
                                      SizeType /*nbeams*/,
                                      SizeType max_memory_bytes) {
    FDMTMemoryEstimate e{.usage            = engine.get_memory_usage(),
                         .chunk_nsamps     = engine.get_chunk_nsamps(),
                         .selected_path    = engine.selected_path(),
                         .max_memory_bytes = max_memory_bytes,
                         .beam_state_bytes = engine.beam_state_bytes()};
    if (exec.backend != Backend::kCPU) {
        const SizeType beam_dmt = plan.get_dmt_size() * sizeof(float);
        e.host_staging =
            (plan.get_nchans() * plan.get_nsamps() * sizeof(float)) + beam_dmt;
        e.host_pinned           = detail::host_staging_pinned_bytes(beam_dmt);
        e.beam_swap_slots_bytes = 2 * e.beam_state_bytes;
    }
    return e;
}

FDMTMemoryEstimate estimate_fdmt(const plans::FDMTPlan& plan,
                                 bool use_box_smearing,
                                 std::string_view mode,
                                 Exec exec,
                                 SizeType nbeams,
                                 SizeType fuse_levels,
                                 bool int_tree,
                                 SizeType chunk_nsamps,
                                 SizeType max_memory_bytes) {
    const detail::FDMTEngineConfig cfg{
        .use_box_smearing = use_box_smearing,
        .mode             = parse_fdmt_mode(mode),
        .nbeams           = nbeams,
        .fuse_levels      = fuse_levels,
        .int_tree         = int_tree,
        .exec             = exec,
        .chunk_nsamps     = chunk_nsamps,
        .max_memory_bytes = max_memory_bytes,
        .defer_allocation = true,
    };
    const auto engine = make_fdmt_engine(plan, cfg);
    return make_fdmt_estimate(plan, *engine, exec, nbeams, max_memory_bytes);
}

FDMTMemoryEstimate estimate_minimum_fdmt(const plans::FDMTPlan& plan,
                                         bool use_box_smearing,
                                         std::string_view mode,
                                         Exec exec,
                                         SizeType nbeams,
                                         SizeType fuse_levels,
                                         bool int_tree,
                                         SizeType chunk_nsamps) {
    detail::FDMTEngineConfig cfg{
        .use_box_smearing = use_box_smearing,
        .mode             = parse_fdmt_mode(mode),
        .nbeams           = nbeams,
        .fuse_levels      = fuse_levels,
        .int_tree         = int_tree,
        .exec             = exec,
        .chunk_nsamps     = chunk_nsamps,
        .max_memory_bytes = 1,
        .defer_allocation = true,
    };
    SizeType budget = 1;
    SizeType failed = 0;
    std::unique_ptr<detail::FDMTEngine> found;
    for (int attempt = 0; attempt < 64 && !found; ++attempt) {
        cfg.max_memory_bytes = budget;
        auto res             = try_make_fdmt_engine(plan, cfg);
        if (res.engine) {
            found = std::move(res.engine);
            break;
        }
        if (res.needed == std::numeric_limits<SizeType>::max()) {
            throw std::invalid_argument(res.error);
        }
        failed = budget;
        if (res.needed > budget) {
            budget = res.needed;
        } else {
            budget += std::max<SizeType>(budget / 1024, SizeType{1} << 20);
        }
    }
    if (!found) {
        throw std::logic_error("FDMT::estimate_minimum_memory: the budget "
                               "search did not converge");
    }
    const SizeType usage = found->get_memory_usage().total();
    if (usage < budget && usage > failed) {
        cfg.max_memory_bytes = usage;
        auto tighter         = try_make_fdmt_engine(plan, cfg);
        if (tighter.engine) {
            found  = std::move(tighter.engine);
            budget = usage;
        }
    }
    SizeType lo = failed + 1;
    SizeType hi = budget;
    while (lo < hi) {
        const SizeType mid   = lo + ((hi - lo) / 2);
        cfg.max_memory_bytes = mid;
        auto res             = try_make_fdmt_engine(plan, cfg);
        if (res.engine) {
            found = std::move(res.engine);
            hi    = mid;
        } else {
            lo = mid + 1;
        }
    }
    return make_fdmt_estimate(plan, *found, exec, nbeams, hi);
}

} // namespace

FDMTMemoryEstimate FDMT::estimate_memory(float f_min,
                                         float f_max,
                                         SizeType nchans,
                                         SizeType nsamps,
                                         float tsamp,
                                         IndexType dt_max,
                                         IndexType dt_min,
                                         SizeType dt_step,
                                         bool use_box_smearing,
                                         std::string_view mode,
                                         Exec exec,
                                         SizeType nbeams,
                                         SizeType fuse_levels,
                                         bool int_tree,
                                         SizeType chunk_nsamps,
                                         SizeType max_memory_bytes) {
    return estimate_fdmt(plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp,
                                         dt_max, dt_min, dt_step, mode),
                         use_box_smearing, mode, exec, nbeams, fuse_levels,
                         int_tree, chunk_nsamps, max_memory_bytes);
}

FDMTMemoryEstimate FDMT::estimate_memory(float f_min,
                                         float f_max,
                                         SizeType nchans,
                                         SizeType nsamps,
                                         float tsamp,
                                         const std::vector<IndexType>& dt_grid,
                                         bool use_box_smearing,
                                         std::string_view mode,
                                         Exec exec,
                                         SizeType nbeams,
                                         SizeType fuse_levels,
                                         bool int_tree,
                                         SizeType chunk_nsamps,
                                         SizeType max_memory_bytes) {
    return estimate_fdmt(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_grid, mode),
        use_box_smearing, mode, exec, nbeams, fuse_levels, int_tree,
        chunk_nsamps, max_memory_bytes);
}

FDMTMemoryEstimate FDMT::estimate_memory(float f_min,
                                         float f_max,
                                         SizeType nchans,
                                         SizeType nsamps,
                                         float tsamp,
                                         const std::vector<float>& dm_grid,
                                         bool use_box_smearing,
                                         std::string_view mode,
                                         Exec exec,
                                         SizeType nbeams,
                                         SizeType fuse_levels,
                                         bool int_tree,
                                         SizeType chunk_nsamps,
                                         SizeType max_memory_bytes) {
    return estimate_fdmt(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dm_grid, mode),
        use_box_smearing, mode, exec, nbeams, fuse_levels, int_tree,
        chunk_nsamps, max_memory_bytes);
}

FDMTMemoryEstimate FDMT::estimate_memory(const plans::FDMTPlan& plan,
                                         bool use_box_smearing,
                                         Exec exec,
                                         SizeType nbeams,
                                         SizeType fuse_levels,
                                         bool int_tree,
                                         SizeType chunk_nsamps,
                                         SizeType max_memory_bytes) {
    return estimate_fdmt(plan, use_box_smearing, plan.get_mode(), exec, nbeams,
                         fuse_levels, int_tree, chunk_nsamps, max_memory_bytes);
}

FDMTMemoryEstimate FDMT::estimate_minimum_memory(float f_min,
                                                 float f_max,
                                                 SizeType nchans,
                                                 SizeType nsamps,
                                                 float tsamp,
                                                 IndexType dt_max,
                                                 IndexType dt_min,
                                                 SizeType dt_step,
                                                 bool use_box_smearing,
                                                 std::string_view mode,
                                                 Exec exec,
                                                 SizeType nbeams,
                                                 SizeType fuse_levels,
                                                 bool int_tree,
                                                 SizeType chunk_nsamps) {
    return estimate_minimum_fdmt(plans::FDMTPlan(f_min, f_max, nchans, nsamps,
                                                 tsamp, dt_max, dt_min, dt_step,
                                                 mode),
                                 use_box_smearing, mode, exec, nbeams,
                                 fuse_levels, int_tree, chunk_nsamps);
}

FDMTMemoryEstimate
FDMT::estimate_minimum_memory(float f_min,
                              float f_max,
                              SizeType nchans,
                              SizeType nsamps,
                              float tsamp,
                              const std::vector<IndexType>& dt_grid,
                              bool use_box_smearing,
                              std::string_view mode,
                              Exec exec,
                              SizeType nbeams,
                              SizeType fuse_levels,
                              bool int_tree,
                              SizeType chunk_nsamps) {
    return estimate_minimum_fdmt(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_grid, mode),
        use_box_smearing, mode, exec, nbeams, fuse_levels, int_tree,
        chunk_nsamps);
}

FDMTMemoryEstimate
FDMT::estimate_minimum_memory(float f_min,
                              float f_max,
                              SizeType nchans,
                              SizeType nsamps,
                              float tsamp,
                              const std::vector<float>& dm_grid,
                              bool use_box_smearing,
                              std::string_view mode,
                              Exec exec,
                              SizeType nbeams,
                              SizeType fuse_levels,
                              bool int_tree,
                              SizeType chunk_nsamps) {
    return estimate_minimum_fdmt(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dm_grid, mode),
        use_box_smearing, mode, exec, nbeams, fuse_levels, int_tree,
        chunk_nsamps);
}

FDMTMemoryEstimate FDMT::estimate_minimum_memory(const plans::FDMTPlan& plan,
                                                 bool use_box_smearing,
                                                 Exec exec,
                                                 SizeType nbeams,
                                                 SizeType fuse_levels,
                                                 bool int_tree,
                                                 SizeType chunk_nsamps) {
    return estimate_minimum_fdmt(plan, use_box_smearing, plan.get_mode(), exec,
                                 nbeams, fuse_levels, int_tree, chunk_nsamps);
}

FDMT::~FDMT()                                = default;
FDMT::FDMT(FDMT&& other) noexcept            = default;
FDMT& FDMT::operator=(FDMT&& other) noexcept = default;

const plans::FDMTPlan& FDMT::get_plan() const noexcept {
    return m_impl->m_plan;
}
SizeType FDMT::get_nbeams() const noexcept { return m_impl->m_cfg.nbeams; }
Backend FDMT::backend() const noexcept { return m_impl->m_cfg.exec.backend; }
int FDMT::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->m_cfg.exec.nthreads)
                                      : 1;
}
int FDMT::device() const noexcept {
    return m_impl->on_cpu() ? -1 : m_impl->m_cfg.exec.device;
}

void FDMT::execute(std::span<const float> waterfall, std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMT::execute");
    m_impl->check_open("execute");
    m_impl->m_engine->execute(waterfall, dmt);
}
void FDMT::execute(std::span<const uint8_t> waterfall_packed,
                   SizeType nbits,
                   std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMT::execute");
    m_impl->check_open("execute");
    m_impl->m_engine->execute(waterfall_packed, nbits, dmt);
}
void FDMT::execute(DeviceSpan<const float> d_waterfall,
                   DeviceSpan<float> d_dmt,
                   Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMT::execute");
    m_impl->check_open("execute");
    m_impl->check_device(d_waterfall, "FDMT::execute");
    m_impl->check_device(d_dmt, "FDMT::execute");
    m_impl->m_engine->execute(d_waterfall, d_dmt, stream);
}
void FDMT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                   SizeType nbits,
                   DeviceSpan<float> d_dmt,
                   Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMT::execute");
    m_impl->check_open("execute");
    m_impl->check_device(d_waterfall_packed, "FDMT::execute");
    m_impl->check_device(d_dmt, "FDMT::execute");
    m_impl->m_engine->execute(d_waterfall_packed, nbits, d_dmt, stream);
}
namespace {

struct ValidSamplesGuard {
    detail::FDMTEngine& eng;
    ValidSamplesGuard(detail::FDMTEngine& e, SizeType n_valid) noexcept
        : eng(e) {
        eng.set_valid_nsamps(n_valid);
    }
    ~ValidSamplesGuard() noexcept {
        eng.set_valid_nsamps(std::numeric_limits<SizeType>::max());
    }
    ValidSamplesGuard(const ValidSamplesGuard&)            = delete;
    ValidSamplesGuard& operator=(const ValidSamplesGuard&) = delete;
    ValidSamplesGuard(ValidSamplesGuard&&)                 = delete;
    ValidSamplesGuard& operator=(ValidSamplesGuard&&)      = delete;
};

} // namespace

// The tail is a whole block whose samples from n_tail on are padding: the
// transform runs as usual (causal in f_min, the first n_tail outputs of
// every row never read the padding), and the stream ends.
void FDMT::execute_tail(std::span<const float> waterfall,
                        SizeType n_tail,
                        std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMT::execute_tail");
    m_impl->check_tail(n_tail);
    const ValidSamplesGuard valid_guard(*m_impl->m_engine, n_tail);
    m_impl->m_engine->execute(waterfall, dmt);
    m_impl->m_ended = true;
}
void FDMT::execute_tail(std::span<const uint8_t> waterfall_packed,
                        SizeType nbits,
                        SizeType n_tail,
                        std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMT::execute_tail");
    m_impl->check_tail(n_tail);
    const ValidSamplesGuard valid_guard(*m_impl->m_engine, n_tail);
    m_impl->m_engine->execute(waterfall_packed, nbits, dmt);
    m_impl->m_ended = true;
}
void FDMT::execute_tail(DeviceSpan<const float> d_waterfall,
                        SizeType n_tail,
                        DeviceSpan<float> d_dmt,
                        Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMT::execute_tail");
    m_impl->check_tail(n_tail);
    m_impl->check_device(d_waterfall, "FDMT::execute_tail");
    m_impl->check_device(d_dmt, "FDMT::execute_tail");
    const ValidSamplesGuard valid_guard(*m_impl->m_engine, n_tail);
    m_impl->m_engine->execute(d_waterfall, d_dmt, stream);
    m_impl->m_ended = true;
}
void FDMT::execute_tail(DeviceSpan<const uint8_t> d_waterfall_packed,
                        SizeType nbits,
                        SizeType n_tail,
                        DeviceSpan<float> d_dmt,
                        Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMT::execute_tail");
    m_impl->check_tail(n_tail);
    m_impl->check_device(d_waterfall_packed, "FDMT::execute_tail");
    m_impl->check_device(d_dmt, "FDMT::execute_tail");
    const ValidSamplesGuard valid_guard(*m_impl->m_engine, n_tail);
    m_impl->m_engine->execute(d_waterfall_packed, nbits, d_dmt, stream);
    m_impl->m_ended = true;
}

SizeType FDMT::get_fuse_levels() const noexcept {
    return m_impl->m_engine->get_fuse_levels();
}
SizeType FDMT::get_chunk_nsamps() const noexcept {
    return m_impl->m_engine->get_chunk_nsamps();
}
bool FDMT::get_int_tree() const noexcept { return m_impl->m_cfg.int_tree; }
FDMTMemoryUsage FDMT::get_memory_usage() const noexcept {
    return m_impl->m_engine->get_memory_usage();
}
SizeType FDMT::get_max_memory_bytes() const noexcept {
    return m_impl->m_cfg.max_memory_bytes;
}
std::string FDMT::selected_path() const {
    return m_impl->m_engine->selected_path();
}
SizeType FDMT::direct_levels() const noexcept {
    return m_impl->m_engine->direct_levels();
}
std::string FDMT::summary() const { return m_impl->m_engine->summary(); }

void FDMT::reset(std::span<const float> waterfall, std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMT::reset");
    m_impl->check_open("reset");
    m_impl->m_engine->reset(waterfall, dmt);
}
void FDMT::reset(std::span<const uint8_t> waterfall_packed,
                 SizeType nbits,
                 std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMT::reset");
    m_impl->check_open("reset");
    m_impl->m_engine->reset(waterfall_packed, nbits, dmt);
}
void FDMT::reset(DeviceSpan<const float> d_waterfall,
                 DeviceSpan<float> d_dmt,
                 Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMT::reset");
    m_impl->check_open("reset");
    m_impl->check_device(d_waterfall, "FDMT::reset");
    m_impl->check_device(d_dmt, "FDMT::reset");
    m_impl->m_engine->reset(d_waterfall, d_dmt, stream);
}
void FDMT::reset(DeviceSpan<const uint8_t> d_waterfall_packed,
                 SizeType nbits,
                 DeviceSpan<float> d_dmt,
                 Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMT::reset");
    m_impl->check_open("reset");
    m_impl->check_device(d_waterfall_packed, "FDMT::reset");
    m_impl->check_device(d_dmt, "FDMT::reset");
    m_impl->m_engine->reset(d_waterfall_packed, nbits, d_dmt, stream);
}

void FDMT::advance(SizeType levels, Stream stream) {
    m_impl->check_stream(stream, "advance");
    m_impl->m_engine->advance(levels, stream);
}
void FDMT::advance_until_remaining(SizeType remaining_levels, Stream stream) {
    m_impl->check_stream(stream, "advance_until_remaining");
    m_impl->m_engine->advance_until_remaining(remaining_levels, stream);
}
void FDMT::finalize(Stream stream) {
    m_impl->check_stream(stream, "finalize");
    m_impl->m_engine->finalize(stream);
}

std::span<const float> FDMT::view_level_data() const {
    return m_impl->m_engine->view_level_data();
}
std::span<const float> FDMT::view_subband_data(SizeType subband_idx) const {
    return m_impl->m_engine->view_subband(subband_idx).data;
}
FDMTSubbandView FDMT::view_subband(SizeType subband_idx) const {
    return m_impl->m_engine->view_subband(subband_idx);
}
DeviceSpan<const float> FDMT::view_level_data_device() const {
    return m_impl->m_engine->view_level_data_device();
}
FDMTSubbandDeviceView FDMT::view_subband_device(SizeType subband_idx) const {
    return m_impl->m_engine->view_subband_device(subband_idx);
}

SizeType FDMT::current_level() const noexcept {
    return m_impl->m_engine->current_level();
}
SizeType FDMT::total_levels() const noexcept {
    return m_impl->m_plan.get_niters() + 1;
}
SizeType FDMT::remaining_levels() const noexcept {
    const auto total = total_levels();
    const auto cur   = current_level();
    return (total <= 1 || cur >= total - 1) ? 0 : (total - 1) - cur;
}
SizeType FDMT::num_subbands() const { return m_impl->m_engine->num_subbands(); }
bool FDMT::is_finished() const noexcept {
    return m_impl->m_engine->is_finished();
}

float FDMT::get_effective_variance(SizeType dm_idx,
                                   SizeType boxcar_width) const {
    return m_impl->m_plan.get_effective_variance(
        dm_idx, boxcar_width, m_impl->m_cfg.use_box_smearing);
}
float FDMT::get_effective_sigma(SizeType dm_idx, SizeType boxcar_width) const {
    return m_impl->m_plan.get_effective_sigma(dm_idx, boxcar_width,
                                              m_impl->m_cfg.use_box_smearing);
}
std::vector<float>
FDMT::get_effective_variance_grid(SizeType boxcar_width) const {
    return m_impl->m_plan.get_effective_variance_grid(
        boxcar_width, m_impl->m_cfg.use_box_smearing);
}
std::vector<float> FDMT::get_effective_sigma_grid(SizeType boxcar_width) const {
    return m_impl->m_plan.get_effective_sigma_grid(
        boxcar_width, m_impl->m_cfg.use_box_smearing);
}
std::vector<float> FDMT::get_subband_variance_grid(
    SizeType level, SizeType subband, SizeType boxcar_width) const {
    return m_impl->m_plan.get_subband_variance_grid(
        level, subband, boxcar_width, m_impl->m_cfg.use_box_smearing);
}
std::vector<float> FDMT::get_subband_sigma_grid(SizeType level,
                                                SizeType subband,
                                                SizeType boxcar_width) const {
    return m_impl->m_plan.get_subband_sigma_grid(
        level, subband, boxcar_width, m_impl->m_cfg.use_box_smearing);
}

void FDMT::reset_history() noexcept {
    m_impl->m_engine->reset_history();
    m_impl->m_ended = false;
    m_impl->m_beam_latch.reset();
}
SizeType FDMT::history_state_size() const noexcept {
    return m_impl->m_engine->history_state_size();
}
void FDMT::save_history(std::span<float> out) const {
    m_impl->check_open("save_history");
    m_impl->m_engine->save_history(out);
}
void FDMT::load_history(std::span<const float> in) {
    m_impl->m_engine->load_history(in);
    m_impl->m_ended = false;
}
void FDMT::save_history(DeviceSpan<float> out, Stream stream) const {
    m_impl->check_open("save_history");
    m_impl->check_device(out, "FDMT::save_history");
    m_impl->m_engine->save_history(out, stream);
}
void FDMT::load_history(DeviceSpan<const float> in, Stream stream) {
    m_impl->check_device(in, "FDMT::load_history");
    m_impl->m_engine->load_history(in, stream);
    m_impl->m_ended = false;
}

SizeType FDMT::beam_state_bytes() const noexcept {
    return m_impl->m_engine->beam_state_bytes();
}

BeamState FDMT::create_beam_state(std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_state");
    const auto st = detail::resolve_beam_storage(storage, backend(), "FDMT");
    return detail::create_beam_state_impl(
        detail::BeamEngineKind::kFDMT, m_impl->beam_layout_id(),
        m_impl->m_engine->beam_state_bytes(),
        m_impl->m_engine->default_beam_scalars(), {}, st, device(), "FDMT");
}

std::vector<BeamState>
FDMT::create_beam_states(SizeType n, std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_states");
    const auto st = detail::resolve_beam_storage(storage, backend(), "FDMT");
    std::vector<BeamState> out;
    out.reserve(n);
    const auto lid   = m_impl->beam_layout_id();
    const auto bytes = m_impl->m_engine->beam_state_bytes();
    const auto sc    = m_impl->m_engine->default_beam_scalars();
    for (SizeType i = 0; i < n; ++i) {
        out.push_back(detail::create_beam_state_impl(
            detail::BeamEngineKind::kFDMT, lid, bytes, sc, {}, st, device(),
            "FDMT"));
    }
    return out;
}

BeamState FDMT::load_beam_state(std::span<const std::byte> data,
                                std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("load_beam_state");
    const auto st = detail::resolve_beam_storage(storage, backend(), "FDMT");
    return detail::load_beam_state_impl(
        data, detail::BeamEngineKind::kFDMT, m_impl->beam_layout_id(),
        m_impl->m_engine->beam_state_bytes(), st, device(), "FDMT");
}

void FDMT::reset_history(BeamState& state) {
    m_impl->require_single_beam("reset_history");
    detail::reset_beam_state_impl(state, m_impl->beam_layout_id(),
                                  m_impl->m_engine->default_beam_scalars(), {},
                                  device(), !m_impl->on_cpu(), "FDMT");
}

void FDMT::execute(std::span<const float> waterfall,
                   std::span<float> dmt,
                   BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall, dmt, std::span<BeamState* const>(&ptr, 1));
}
void FDMT::execute(std::span<const uint8_t> waterfall_packed,
                   SizeType nbits,
                   std::span<float> dmt,
                   BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall_packed, nbits, dmt,
                  std::span<BeamState* const>(&ptr, 1));
}
void FDMT::execute(DeviceSpan<const float> d_waterfall,
                   DeviceSpan<float> d_dmt,
                   BeamState& state,
                   Stream stream) {
    BeamState* ptr = &state;
    execute_batch(d_waterfall, d_dmt, std::span<BeamState* const>(&ptr, 1),
                  stream);
}
void FDMT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                   SizeType nbits,
                   DeviceSpan<float> d_dmt,
                   BeamState& state,
                   Stream stream) {
    BeamState* ptr = &state;
    execute_batch(d_waterfall_packed, nbits, d_dmt,
                  std::span<BeamState* const>(&ptr, 1), stream);
}

void FDMT::execute_tail(std::span<const float> waterfall,
                        SizeType n_tail,
                        std::span<float> dmt,
                        BeamState& state) {
    if (m_impl->m_cfg.mode != FDMTMode::kValid) {
        throw std::invalid_argument(
            "FDMT::execute_tail: needs mode 'valid' (a stream)");
    }
    if (n_tail == 0 || n_tail > m_impl->m_plan.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
            m_impl->m_plan.get_nsamps(), n_tail));
    }
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1),
        m_impl->m_engine->beam_host_stream(), n_tail, /*mark_ended=*/true,
        "execute_tail", [&](SizeType /*i*/, Stream /*s*/) {
            const ValidSamplesGuard valid_guard(*m_impl->m_engine, n_tail);
            m_impl->m_engine->execute(waterfall, dmt);
        });
}
void FDMT::execute_tail(std::span<const uint8_t> waterfall_packed,
                        SizeType nbits,
                        SizeType n_tail,
                        std::span<float> dmt,
                        BeamState& state) {
    if (m_impl->m_cfg.mode != FDMTMode::kValid) {
        throw std::invalid_argument(
            "FDMT::execute_tail: needs mode 'valid' (a stream)");
    }
    if (n_tail == 0 || n_tail > m_impl->m_plan.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
            m_impl->m_plan.get_nsamps(), n_tail));
    }
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1),
        m_impl->m_engine->beam_host_stream(), n_tail, /*mark_ended=*/true,
        "execute_tail", [&](SizeType /*i*/, Stream /*s*/) {
            const ValidSamplesGuard valid_guard(*m_impl->m_engine, n_tail);
            m_impl->m_engine->execute(waterfall_packed, nbits, dmt);
        });
}
void FDMT::execute_tail(DeviceSpan<const float> d_waterfall,
                        SizeType n_tail,
                        DeviceSpan<float> d_dmt,
                        BeamState& state,
                        Stream stream) {
    m_impl->check_device(d_waterfall, "FDMT::execute_tail");
    m_impl->check_device(d_dmt, "FDMT::execute_tail");
    if (m_impl->m_cfg.mode != FDMTMode::kValid) {
        throw std::invalid_argument(
            "FDMT::execute_tail: needs mode 'valid' (a stream)");
    }
    if (n_tail == 0 || n_tail > m_impl->m_plan.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
            m_impl->m_plan.get_nsamps(), n_tail));
    }
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1), stream, n_tail,
        /*mark_ended=*/true, "execute_tail", [&](SizeType /*i*/, Stream s) {
            const ValidSamplesGuard valid_guard(*m_impl->m_engine, n_tail);
            m_impl->m_engine->execute(d_waterfall, d_dmt, s);
        });
}
void FDMT::execute_tail(DeviceSpan<const uint8_t> d_waterfall_packed,
                        SizeType nbits,
                        SizeType n_tail,
                        DeviceSpan<float> d_dmt,
                        BeamState& state,
                        Stream stream) {
    m_impl->check_device(d_waterfall_packed, "FDMT::execute_tail");
    m_impl->check_device(d_dmt, "FDMT::execute_tail");
    if (m_impl->m_cfg.mode != FDMTMode::kValid) {
        throw std::invalid_argument(
            "FDMT::execute_tail: needs mode 'valid' (a stream)");
    }
    if (n_tail == 0 || n_tail > m_impl->m_plan.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
            m_impl->m_plan.get_nsamps(), n_tail));
    }
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1), stream, n_tail,
        /*mark_ended=*/true, "execute_tail", [&](SizeType /*i*/, Stream s) {
            const ValidSamplesGuard valid_guard(*m_impl->m_engine, n_tail);
            m_impl->m_engine->execute(d_waterfall_packed, nbits, d_dmt, s);
        });
}

void FDMT::execute_batch(std::span<const float> waterfalls,
                         std::span<float> dmts,
                         std::span<BeamState* const> states) {
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType beam_in =
        m_impl->m_plan.get_nchans() * m_impl->m_plan.get_nsamps();
    const SizeType beam_out = m_impl->m_plan.get_dmt_size();
    if (waterfalls.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_batch: expected {} waterfall floats, got {}",
            n * beam_in, waterfalls.size()));
    }
    if (dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_batch: expected at least {} output floats, got {}",
            n * beam_out, dmts.size()));
    }
    m_impl->run_beam_batch(states, m_impl->m_engine->beam_host_stream(),
                           m_impl->m_plan.get_nsamps(), /*mark_ended=*/false,
                           "execute_batch", [&](SizeType i, Stream /*s*/) {
                               m_impl->m_engine->execute(
                                   waterfalls.subspan(i * beam_in, beam_in),
                                   dmts.subspan(i * beam_out, beam_out));
                           });
}

void FDMT::execute_batch(std::span<const uint8_t> waterfalls_packed,
                         SizeType nbits,
                         std::span<float> dmts,
                         std::span<BeamState* const> states) {
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType rbytes =
        bit_pack_utils::packed_row_bytes(m_impl->m_plan.get_nsamps(), nbits);
    const SizeType beam_in  = m_impl->m_plan.get_nchans() * rbytes;
    const SizeType beam_out = m_impl->m_plan.get_dmt_size();
    if (waterfalls_packed.size() != n * beam_in) {
        throw std::invalid_argument(
            fmt::format("FDMT::execute_batch: expected {} packed bytes, got {}",
                        n * beam_in, waterfalls_packed.size()));
    }
    if (dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_batch: expected at least {} output floats, got {}",
            n * beam_out, dmts.size()));
    }
    m_impl->run_beam_batch(
        states, m_impl->m_engine->beam_host_stream(),
        m_impl->m_plan.get_nsamps(), /*mark_ended=*/false, "execute_batch",
        [&](SizeType i, Stream /*s*/) {
            m_impl->m_engine->execute(
                waterfalls_packed.subspan(i * beam_in, beam_in), nbits,
                dmts.subspan(i * beam_out, beam_out));
        });
}

void FDMT::execute_batch(DeviceSpan<const float> d_waterfalls,
                         DeviceSpan<float> d_dmts,
                         std::span<BeamState* const> states,
                         Stream stream) {
    m_impl->check_device(d_waterfalls, "FDMT::execute_batch");
    m_impl->check_device(d_dmts, "FDMT::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType beam_in =
        m_impl->m_plan.get_nchans() * m_impl->m_plan.get_nsamps();
    const SizeType beam_out = m_impl->m_plan.get_dmt_size();
    if (d_waterfalls.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_batch: expected {} device waterfall floats, got {}",
            n * beam_in, d_waterfalls.size()));
    }
    if (d_dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_batch: expected at least {} device output floats, "
            "got {}",
            n * beam_out, d_dmts.size()));
    }
    m_impl->run_beam_batch(states, stream, m_impl->m_plan.get_nsamps(),
                           /*mark_ended=*/false, "execute_batch",
                           [&](SizeType i, Stream s) {
                               m_impl->m_engine->execute(
                                   d_waterfalls.subspan(i * beam_in, beam_in),
                                   d_dmts.subspan(i * beam_out, beam_out), s);
                           });
}

void FDMT::execute_batch(DeviceSpan<const uint8_t> d_waterfalls_packed,
                         SizeType nbits,
                         DeviceSpan<float> d_dmts,
                         std::span<BeamState* const> states,
                         Stream stream) {
    m_impl->check_device(d_waterfalls_packed, "FDMT::execute_batch");
    m_impl->check_device(d_dmts, "FDMT::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType rbytes =
        bit_pack_utils::packed_row_bytes(m_impl->m_plan.get_nsamps(), nbits);
    const SizeType beam_in  = m_impl->m_plan.get_nchans() * rbytes;
    const SizeType beam_out = m_impl->m_plan.get_dmt_size();
    if (d_waterfalls_packed.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_batch: expected {} device packed bytes, got {}",
            n * beam_in, d_waterfalls_packed.size()));
    }
    if (d_dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMT::execute_batch: expected at least {} device output floats, "
            "got {}",
            n * beam_out, d_dmts.size()));
    }
    m_impl->run_beam_batch(
        states, stream, m_impl->m_plan.get_nsamps(), /*mark_ended=*/false,
        "execute_batch", [&](SizeType i, Stream s) {
            m_impl->m_engine->execute(
                d_waterfalls_packed.subspan(i * beam_in, beam_in), nbits,
                d_dmts.subspan(i * beam_out, beam_out), s);
        });
}

namespace {

// Runs one block into a contiguous (nbeams, dmt_size) result.
std::tuple<std::vector<float>, plans::FDMTPlan>
run_compute_fdmt(FDMT& fdmt, std::span<const float> waterfall) {
    const plans::FDMTPlan& fdmt_plan = fdmt.get_plan();
    std::vector<float> dmt(fdmt.get_nbeams() * fdmt_plan.get_dmt_size(), 0.0F);
    fdmt.execute(waterfall, dmt);
    return std::make_tuple(std::move(dmt), fdmt_plan);
}

} // namespace

std::tuple<std::vector<float>, plans::FDMTPlan>
compute_fdmt(std::span<const float> waterfall,
             float f_min,
             float f_max,
             SizeType nchans,
             SizeType nsamps,
             float tsamp,
             IndexType dt_max,
             IndexType dt_min,
             SizeType dt_step,
             bool use_box_smearing,
             std::string_view mode,
             Exec exec,
             SizeType nbeams) {
    FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, dt_step,
              use_box_smearing, mode, exec, nbeams);
    return run_compute_fdmt(fdmt, waterfall);
}

std::tuple<std::vector<float>, plans::FDMTPlan>
compute_fdmt(std::span<const float> waterfall,
             float f_min,
             float f_max,
             SizeType nchans,
             SizeType nsamps,
             float tsamp,
             const std::vector<IndexType>& dt_grid,
             bool use_box_smearing,
             std::string_view mode,
             Exec exec,
             SizeType nbeams) {
    FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_grid, use_box_smearing,
              mode, exec, nbeams);
    return run_compute_fdmt(fdmt, waterfall);
}

std::tuple<std::vector<float>, plans::FDMTPlan>
compute_fdmt(std::span<const float> waterfall,
             float f_min,
             float f_max,
             SizeType nchans,
             SizeType nsamps,
             float tsamp,
             const std::vector<float>& dm_grid,
             bool use_box_smearing,
             std::string_view mode,
             Exec exec,
             SizeType nbeams) {
    FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dm_grid, use_box_smearing,
              mode, exec, nbeams);
    return run_compute_fdmt(fdmt, waterfall);
}

void add_frb_track(std::span<float> waterfall,
                   const plans::FDMTPlan& plan,
                   SizeType dm_idx,
                   float amplitude,
                   IndexType toffset,
                   SizeType width) {
    if (width == 0) {
        throw std::invalid_argument(
            "add_frb_track: width must be greater than 0");
    }
    const auto nchans = plan.get_nchans();
    const auto nsamps = plan.get_nsamps();
    if (waterfall.size() != nchans * nsamps) {
        throw std::invalid_argument(fmt::format(
            "add_frb_track: Invalid size of waterfall. Expected {}, got {}",
            nchans * nsamps, waterfall.size()));
    }
    // trace_dm() throws std::out_of_range if dm_idx is invalid.
    const auto shifts = plan.trace_dm(dm_idx);

    for (SizeType c = 0; c < nchans; ++c) {
        const auto start = toffset + shifts[c];
        const auto end   = start + static_cast<IndexType>(width);
        if (start < 0 || std::cmp_greater(end, nsamps)) {
            throw std::out_of_range(fmt::format(
                "add_frb_track: injected pulse for channel {} falls outside "
                "the waterfall (start={}, end={}, nsamps={}); choose a "
                "smaller |toffset| or a dm_idx with less total delay",
                c, start, end, nsamps));
        }
        float* __restrict__ row = waterfall.data() + (c * nsamps);
        for (IndexType t = start; t < end; ++t) {
            row[static_cast<SizeType>(t)] += amplitude;
        }
    }
}

} // namespace dmt::algorithms
