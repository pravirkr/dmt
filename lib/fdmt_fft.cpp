#include "dmt/algorithms/fdmt_fft.hpp"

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
#include "dmt/dm_utils.hpp"
#include "dmt/engines.hpp"
#include "dmt/fdmt_fft_common.hpp"
#include "dmt/fdmt_fft_tree.hpp"
#include "dmt/logging.hpp"
#include "dmt/modes.hpp"

namespace dmt::algorithms {

namespace {

SizeType checked_nbeams(SizeType nbeams) {
    if (nbeams == 0) {
        throw std::invalid_argument("FDMTFFT: nbeams must be positive");
    }
    return nbeams;
}

std::vector<uint8_t> checked_kill_mask(std::span<const uint8_t> mask,
                                       SizeType nchans) {
    if (!mask.empty() && mask.size() != nchans) {
        throw std::invalid_argument(
            fmt::format("FDMTFFT: kill_mask has {} entries, expected nchans = "
                        "{}",
                        mask.size(), nchans));
    }
    if (std::ranges::all_of(mask, [](uint8_t v) { return v != 0; })) {
        return {}; // keeps every channel
    }
    return {mask.begin(), mask.end()};
}

std::unique_ptr<detail::FDMTFFTEngine>
make_fdmt_fft_engine(const plans::FDMTPlan& plan,
                     const detail::FDMTFFTEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return detail::make_fdmt_fft_cpu(plan, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == detail::kGPUBackend) {
        return detail::make_fdmt_fft_gpu(plan, cfg);
    }
#endif
    detail::throw_unavailable("FDMTFFT", cfg.exec.backend);
}

} // namespace

class FDMTFFT::Impl {
public:
    Impl(plans::FDMTPlan plan,
         bool use_box_smearing,
         std::string_view mode,
         Exec exec,
         SizeType nbeams,
         bool fractional_delays,
         std::span<const uint8_t> kill_mask,
         SizeType max_memory,
         bool estimate_only = false)
        : m_plan(std::move(plan)),
          m_cfg{
              .use_box_smearing  = use_box_smearing,
              .mode              = parse_fdmt_mode(mode),
              .nbeams            = checked_nbeams(nbeams),
              .exec              = exec,
              .fractional_delays = fractional_delays,
              .kill_mask = checked_kill_mask(kill_mask, m_plan.get_nchans()),
              // Sized first, then allocated (below) unless only estimated.
              .defer_allocation = true,
          },
          m_geom(fdmt_fft::make_geometry(
              m_plan, m_cfg.mode, fractional_delays, use_box_smearing)),
          m_engine(make_fdmt_fft_engine(m_plan, m_cfg)),
          m_max_memory(max_memory) {
        // Budget: first shrink DM batch Q (keeping FFT length N' and output
        // bits unchanged), plus GPU bin slab B / FFT strip width, then shorten
        // overlap-save segments N' if still over budget.
        if (max_memory > 0 && m_engine->memory_usage().total() > max_memory) {
            const SizeType ndms = m_plan.get_dmt_ndms();
            SizeType q          = ndms;
            while (m_engine->memory_usage().total() > max_memory && q > 128) {
                q                  = std::max<SizeType>(128, q / 2);
                m_cfg.max_dm_batch = q;
                m_engine.reset();
                m_engine = make_fdmt_fft_engine(m_plan, m_cfg);
            }
            if (m_engine->memory_usage().total() > max_memory) {
                m_cfg.max_slab_bins = 32;
                m_engine.reset();
                m_engine = make_fdmt_fft_engine(m_plan, m_cfg);
            }
            if (m_cfg.exec.backend == Backend::kCPU &&
                m_engine->memory_usage().total() > max_memory) {
                m_cfg.max_slab_bins = 16;
                m_engine.reset();
                m_engine = make_fdmt_fft_engine(m_plan, m_cfg);
            }
            if (m_cfg.exec.backend != Backend::kCPU) {
                for (const SizeType se : {SizeType{16} << 20, SizeType{8} << 20,
                                          SizeType{4} << 20}) {
                    if (m_engine->memory_usage().total() <= max_memory) {
                        break;
                    }
                    m_cfg.max_strip_elems = se;
                    m_engine.reset();
                    m_engine = make_fdmt_fft_engine(m_plan, m_cfg);
                }
            }
        }
        fdmt_fft::fit_segments(
            m_geom, m_cfg.mode, max_memory, "FDMTFFT", m_cfg.max_segment,
            [&] {
                m_engine.reset();
                m_engine = make_fdmt_fft_engine(m_plan, m_cfg);
            },
            [&] { return m_engine->memory_usage().total(); },
            [&] { return m_engine->segment_nsamps(); });
        if (!estimate_only) {
            m_engine->allocate();
            if (m_cfg.exec.backend != Backend::kCPU) {
                m_swapper = std::make_unique<detail::GpuBeamSwapper>(
                    m_cfg.exec.device, m_engine->beam_state_bytes());
            }
        }
        const auto ns = m_plan.get_nsamps();
        if (m_cfg.mode == FDMTMode::kValid && (2 * ns) < (3 * m_geom.overlap)) {
            logging::debug("FDMTFFT: blocks of {} samples against a {}-sample "
                           "overlap keep only {:.0f}% of each transform; "
                           "blocks of >= {} samples (get_suggested_nsamps()) "
                           "keep 80%",
                           ns, m_geom.overlap,
                           100.0 * static_cast<double>(ns) /
                               static_cast<double>(ns + m_geom.overlap),
                           suggested_nsamps());
        }
    }

    [[nodiscard]] SizeType suggested_nsamps() const {
        if (m_cfg.mode != FDMTMode::kValid) {
            return m_plan.get_nsamps();
        }
        const auto h = std::max<SizeType>(m_geom.overlap, 1);
        return utils::next_fft_size(5 * h) - h;
    }

    // The engine holds a pointer to m_plan; declaration order matters.
    plans::FDMTPlan m_plan;
    detail::FDMTFFTEngineConfig m_cfg;
    fdmt_fft::Geometry m_geom;
    std::unique_ptr<detail::FDMTFFTEngine> m_engine;
    std::unique_ptr<detail::GpuBeamSwapper> m_swapper;
    detail::BeamModeLatch m_beam_latch;
    SizeType m_max_memory;
    /// execute_tail() ended the stream: its history holds padding.
    bool m_ended{false};

    [[nodiscard]] uint64_t beam_layout_id() const noexcept {
        detail::BeamLayoutHasher h;
        h.mix_u64(static_cast<uint64_t>(detail::BeamEngineKind::kFDMTFFT));
        h.mix_u64(m_engine->beam_state_layout_hash());
        h.mix_u64(m_engine->beam_state_bytes());
        return h.h;
    }

    void require_single_beam(std::string_view where) const {
        if (m_cfg.nbeams != 1) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::{}: BeamState API requires nbeams == 1 (got {})",
                where, m_cfg.nbeams));
        }
    }

    template <typename ExecFn>
    void run_beam_batch(std::span<BeamState* const> states,
                        Stream compute_stream,
                        SizeType advance_samples,
                        bool mark_ended,
                        std::string_view where,
                        const ExecFn& exec_fn) {
        m_beam_latch.enter_external(fmt::format("FDMTFFT::{}", where),
                                    m_cfg.nbeams);
        const bool is_gpu = !on_cpu();
        detail::BeamBatchGuard guard(states, beam_layout_id(),
                                     is_gpu ? m_cfg.exec.device : -1, is_gpu,
                                     fmt::format("FDMTFFT::{}", where));
        for (SizeType i = 0; i < states.size(); ++i) {
            if (states[i]->ended()) {
                throw std::logic_error(fmt::format(
                    "FDMTFFT::{}: BeamState {} already ended with "
                    "execute_tail(); call reset_history(state) first",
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

    void check_open(std::string_view what) const {
        if (m_ended) {
            throw std::logic_error(fmt::format(
                "FDMTFFT::{}: the stream ended with execute_tail(); call "
                "reset_history() (or load_history()) to start another",
                what));
        }
    }

    void check_tail(SizeType n_tail) const {
        check_open("execute_tail");
        if (m_cfg.mode != FDMTMode::kValid) {
            throw std::invalid_argument(
                "FDMTFFT::execute_tail: needs mode 'valid' (a stream)");
        }
        if (n_tail == 0 || n_tail > m_plan.get_nsamps()) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
                m_plan.get_nsamps(), n_tail));
        }
    }

    // Runs `call` (the tail block's execute()) with the samples from n_tail
    // on read as zero, then ends the stream.
    template <typename Call> void run_tail(SizeType n_tail, const Call& call) {
        check_tail(n_tail);
        struct ValidGuard {
            detail::FDMTFFTEngine& eng;
            ValidGuard(detail::FDMTFFTEngine& e, SizeType n) noexcept : eng(e) {
                eng.set_valid_nsamps(n);
            }
            ~ValidGuard() noexcept {
                eng.set_valid_nsamps(std::numeric_limits<SizeType>::max());
            }
            ValidGuard(const ValidGuard&)            = delete;
            ValidGuard& operator=(const ValidGuard&) = delete;
            ValidGuard(ValidGuard&&)                 = delete;
            ValidGuard& operator=(ValidGuard&&)      = delete;
        };
        const ValidGuard guard(*m_engine, n_tail);
        call();
        m_ended = true;
    }

    [[nodiscard]] bool on_cpu() const noexcept {
        return m_cfg.exec.backend == Backend::kCPU;
    }

    void check_stream(Stream stream, std::string_view what) const {
        if (on_cpu() && stream.native != nullptr) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::{}: a stream was given, but the cpu backend has "
                "none",
                what));
        }
    }

    template <typename T>
    void check_device(const DeviceSpan<T>& span, std::string_view what) const {
        detail::check_device(span.device, m_cfg.exec.backend, m_cfg.exec.device,
                             what);
    }
};

FDMTFFT::FDMTFFT(float f_min,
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
                 bool fractional_delays,
                 std::span<const uint8_t> kill_mask,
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
                                    exec,
                                    nbeams,
                                    fractional_delays,
                                    kill_mask,
                                    max_memory_bytes)) {}

FDMTFFT::FDMTFFT(float f_min,
                 float f_max,
                 SizeType nchans,
                 SizeType nsamps,
                 float tsamp,
                 const std::vector<IndexType>& dt_grid,
                 bool use_box_smearing,
                 std::string_view mode,
                 Exec exec,
                 SizeType nbeams,
                 bool fractional_delays,
                 std::span<const uint8_t> kill_mask,
                 SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(
          plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_grid, mode),
          use_box_smearing,
          mode,
          exec,
          nbeams,
          fractional_delays,
          kill_mask,
          max_memory_bytes)) {}

FDMTFFT::FDMTFFT(float f_min,
                 float f_max,
                 SizeType nchans,
                 SizeType nsamps,
                 float tsamp,
                 const std::vector<float>& dm_grid,
                 bool use_box_smearing,
                 std::string_view mode,
                 Exec exec,
                 SizeType nbeams,
                 bool fractional_delays,
                 std::span<const uint8_t> kill_mask,
                 SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(
          plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dm_grid, mode),
          use_box_smearing,
          mode,
          exec,
          nbeams,
          fractional_delays,
          kill_mask,
          max_memory_bytes)) {}

FDMTFFT::FDMTFFT(plans::FDMTPlan plan,
                 bool use_box_smearing,
                 Exec exec,
                 SizeType nbeams,
                 bool fractional_delays,
                 std::span<const uint8_t> kill_mask,
                 SizeType max_memory_bytes)
    // Read the mode (a string literal) before the plan is moved.
    : m_impl([&] {
          const auto mode = plan.get_mode();
          return std::make_unique<Impl>(std::move(plan), use_box_smearing, mode,
                                        exec, nbeams, fractional_delays,
                                        kill_mask, max_memory_bytes);
      }()) {}

FDMTMemoryEstimate FDMTFFT::estimate_memory(float f_min,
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
                                            bool fractional_delays,
                                            std::span<const uint8_t> kill_mask,
                                            SizeType max_memory_bytes) {
    return estimate_memory(plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp,
                                           dt_max, dt_min, dt_step, mode),
                           use_box_smearing, exec, nbeams, fractional_delays,
                           kill_mask, max_memory_bytes);
}

FDMTMemoryEstimate
FDMTFFT::estimate_memory(float f_min,
                         float f_max,
                         SizeType nchans,
                         SizeType nsamps,
                         float tsamp,
                         const std::vector<IndexType>& dt_grid,
                         bool use_box_smearing,
                         std::string_view mode,
                         Exec exec,
                         SizeType nbeams,
                         bool fractional_delays,
                         std::span<const uint8_t> kill_mask,
                         SizeType max_memory_bytes) {
    return estimate_memory(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_grid, mode),
        use_box_smearing, exec, nbeams, fractional_delays, kill_mask,
        max_memory_bytes);
}

FDMTMemoryEstimate FDMTFFT::estimate_memory(float f_min,
                                            float f_max,
                                            SizeType nchans,
                                            SizeType nsamps,
                                            float tsamp,
                                            const std::vector<float>& dm_grid,
                                            bool use_box_smearing,
                                            std::string_view mode,
                                            Exec exec,
                                            SizeType nbeams,
                                            bool fractional_delays,
                                            std::span<const uint8_t> kill_mask,
                                            SizeType max_memory_bytes) {
    return estimate_memory(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dm_grid, mode),
        use_box_smearing, exec, nbeams, fractional_delays, kill_mask,
        max_memory_bytes);
}

FDMTMemoryEstimate FDMTFFT::estimate_memory(const plans::FDMTPlan& plan,
                                            bool use_box_smearing,
                                            Exec exec,
                                            SizeType nbeams,
                                            bool fractional_delays,
                                            std::span<const uint8_t> kill_mask,
                                            SizeType max_memory_bytes) {
    const Impl impl(plan, use_box_smearing, plan.get_mode(), exec, nbeams,
                    fractional_delays, kill_mask, max_memory_bytes,
                    /*estimate_only=*/true);
    FDMTMemoryEstimate e{
        .usage            = impl.m_engine->memory_usage(),
        .chunk_nsamps     = impl.m_engine->segment_nsamps(),
        .selected_path    = impl.m_engine->selected_path(),
        .max_memory_bytes = max_memory_bytes,
        .beam_state_bytes = impl.m_engine->beam_state_bytes(),
    };
    if (exec.backend != Backend::kCPU) {
        // Staged one beam at a time on the device.
        const SizeType out_bytes = plan.get_dmt_size() * sizeof(float);
        e.host_staging =
            (plan.get_nchans() * plan.get_nsamps() * sizeof(float)) + out_bytes;
        e.host_pinned = detail::host_staging_pinned_bytes(out_bytes);
        e.device_staging =
            plan.get_nchans() * plan.get_nsamps() * sizeof(float);
        e.beam_swap_slots_bytes = 2 * e.beam_state_bytes;
    }
    return e;
}

FDMTMemoryEstimate
FDMTFFT::estimate_minimum_memory(float f_min,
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
                                 bool fractional_delays,
                                 std::span<const uint8_t> kill_mask) {
    return estimate_minimum_memory(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                        dt_step, mode),
        use_box_smearing, exec, nbeams, fractional_delays, kill_mask);
}

FDMTMemoryEstimate
FDMTFFT::estimate_minimum_memory(float f_min,
                                 float f_max,
                                 SizeType nchans,
                                 SizeType nsamps,
                                 float tsamp,
                                 const std::vector<IndexType>& dt_grid,
                                 bool use_box_smearing,
                                 std::string_view mode,
                                 Exec exec,
                                 SizeType nbeams,
                                 bool fractional_delays,
                                 std::span<const uint8_t> kill_mask) {
    return estimate_minimum_memory(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_grid, mode),
        use_box_smearing, exec, nbeams, fractional_delays, kill_mask);
}

FDMTMemoryEstimate
FDMTFFT::estimate_minimum_memory(float f_min,
                                 float f_max,
                                 SizeType nchans,
                                 SizeType nsamps,
                                 float tsamp,
                                 const std::vector<float>& dm_grid,
                                 bool use_box_smearing,
                                 std::string_view mode,
                                 Exec exec,
                                 SizeType nbeams,
                                 bool fractional_delays,
                                 std::span<const uint8_t> kill_mask) {
    return estimate_minimum_memory(
        plans::FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dm_grid, mode),
        use_box_smearing, exec, nbeams, fractional_delays, kill_mask);
}

FDMTMemoryEstimate
FDMTFFT::estimate_minimum_memory(const plans::FDMTPlan& plan,
                                 bool use_box_smearing,
                                 Exec exec,
                                 SizeType nbeams,
                                 bool fractional_delays,
                                 std::span<const uint8_t> kill_mask) {
    const auto mode = parse_fdmt_mode(plan.get_mode());
    detail::FDMTFFTEngineConfig cfg{
        .use_box_smearing  = use_box_smearing,
        .mode              = mode,
        .nbeams            = checked_nbeams(nbeams),
        .exec              = exec,
        .fractional_delays = fractional_delays,
        .kill_mask         = checked_kill_mask(kill_mask, plan.get_nchans()),
        .defer_allocation  = true,
    };
    const auto geom = fdmt_fft::make_geometry(plan, mode, fractional_delays,
                                              use_box_smearing);
    auto eng        = make_fdmt_fft_engine(plan, cfg);
    auto best_u     = eng->memory_usage();
    auto best_hop   = eng->segment_nsamps();
    auto best_path  = eng->selected_path();
    SizeType best   = best_u.total();
    auto consider   = [&] {
        const auto u = eng->memory_usage();
        if (u.total() < best) {
            best      = u.total();
            best_u    = u;
            best_hop  = eng->segment_nsamps();
            best_path = eng->selected_path();
        }
    };
    {
        const SizeType ndms = plan.get_dmt_ndms();
        SizeType q          = ndms;
        while (q > 128) {
            q                = std::max<SizeType>(128, q / 2);
            cfg.max_dm_batch = q;
            eng.reset();
            eng = make_fdmt_fft_engine(plan, cfg);
            consider();
        }
        cfg.max_slab_bins = exec.backend == Backend::kCPU ? 16 : 32;
        eng.reset();
        eng = make_fdmt_fft_engine(plan, cfg);
        consider();
        if (exec.backend != Backend::kCPU) {
            cfg.max_strip_elems = SizeType{4} << 20;
            eng.reset();
            eng = make_fdmt_fft_engine(plan, cfg);
            consider();
        }
    }
    if (mode != FDMTMode::kRoll) {
        const SizeType discard = std::max(geom.skip, geom.support);
        const SizeType n_min   = fdmt_fft::min_segment_length(geom);
        for (;;) {
            const SizeType cur_hop = eng->segment_nsamps();
            const SizeType n =
                std::min(geom.n_fft, cur_hop + discard + geom.guard);
            if (n <= n_min) {
                break;
            }
            cfg.max_segment = std::max(n / 2, n_min);
            eng.reset();
            eng = make_fdmt_fft_engine(plan, cfg);
            consider();
            if (eng->segment_nsamps() >= cur_hop) {
                break;
            }
        }
    }
    FDMTMemoryEstimate e{
        .usage            = best_u,
        .chunk_nsamps     = best_hop,
        .selected_path    = std::move(best_path),
        .max_memory_bytes = best,
        .beam_state_bytes = eng->beam_state_bytes(),
    };
    if (exec.backend != Backend::kCPU) {
        const SizeType out_bytes = plan.get_dmt_size() * sizeof(float);
        e.host_staging =
            (plan.get_nchans() * plan.get_nsamps() * sizeof(float)) + out_bytes;
        e.host_pinned = detail::host_staging_pinned_bytes(out_bytes);
        e.device_staging =
            plan.get_nchans() * plan.get_nsamps() * sizeof(float);
        e.beam_swap_slots_bytes = 2 * e.beam_state_bytes;
    }
    return e;
}

FDMTFFT::~FDMTFFT()                                   = default;
FDMTFFT::FDMTFFT(FDMTFFT&& other) noexcept            = default;
FDMTFFT& FDMTFFT::operator=(FDMTFFT&& other) noexcept = default;

const plans::FDMTPlan& FDMTFFT::get_plan() const noexcept {
    return m_impl->m_plan;
}
FDMTMemoryUsage FDMTFFT::get_memory_usage() const noexcept {
    return m_impl->m_engine->memory_usage();
}
SizeType FDMTFFT::get_max_memory_bytes() const noexcept {
    return m_impl->m_max_memory;
}
SizeType FDMTFFT::get_chunk_nsamps() const noexcept {
    return m_impl->m_engine->segment_nsamps();
}
std::string FDMTFFT::selected_path() const {
    return m_impl->m_engine->selected_path();
}
SizeType FDMTFFT::get_nbeams() const noexcept { return m_impl->m_cfg.nbeams; }
Backend FDMTFFT::backend() const noexcept { return m_impl->m_cfg.exec.backend; }
int FDMTFFT::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->m_cfg.exec.nthreads)
                                      : 1;
}
int FDMTFFT::device() const noexcept {
    return m_impl->on_cpu() ? -1 : m_impl->m_cfg.exec.device;
}
bool FDMTFFT::fractional_delays() const noexcept {
    return m_impl->m_cfg.fractional_delays;
}
SizeType FDMTFFT::get_output_latency() const noexcept {
    return m_impl->m_geom.latency;
}
SizeType FDMTFFT::get_startup_samples() const noexcept {
    // Output o is stream time o - latency and reads `support` samples
    // behind it; zero-filled history covers it until o >= support + latency.
    return m_impl->m_geom.support + m_impl->m_geom.latency;
}
SizeType FDMTFFT::get_suggested_nsamps() const noexcept {
    return m_impl->suggested_nsamps();
}
std::string FDMTFFT::summary() const {
    const auto mem = get_memory_usage();
    const auto mib = [](SizeType b) {
        return static_cast<double>(b) / 1048576.0;
    };
    const auto& plan    = get_plan();
    const auto hop      = m_impl->m_engine->segment_nsamps();
    const auto nout     = plan.get_dmt_nsamps();
    const SizeType nseg = hop > 0 ? (nout + hop - 1) / hop : 1;
    return plan.summary() +
           fmt::format(
               "*** FDMTFFT ({}) ***\n"
               "Mode: {}, {}, nbeams {}, {} delays, {} segment(s) of {} "
               "output samples, latency {}\n"
               "Path: {}\n"
               "Memory: plan {:.1f} MiB, state {:.1f} MiB, history {:.1f} "
               "MiB, workspace {:.1f} MiB (total {:.1f} MiB, budget {}); "
               "output buffer {:.1f} MiB per execute()\n",
               to_string(backend()), plan.get_mode(),
               m_impl->on_cpu() ? fmt::format("{} threads", nthreads())
                                : fmt::format("device {}", device()),
               get_nbeams(), fractional_delays() ? "fractional" : "integer",
               nseg, hop, get_output_latency(), selected_path(), mib(mem.plan),
               mib(mem.state), mib(mem.history), mib(mem.workspace),
               mib(mem.total()),
               m_impl->m_max_memory == 0
                   ? std::string("unlimited")
                   : fmt::format("{:.1f} MiB", mib(m_impl->m_max_memory)),
               mib(get_nbeams() * plan.get_dmt_size() * sizeof(float)));
}

void FDMTFFT::execute(std::span<const float> waterfall, std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute");
    m_impl->check_open("execute");
    m_impl->m_engine->execute(waterfall, dmt);
}
void FDMTFFT::execute(DeviceSpan<const float> d_waterfall,
                      DeviceSpan<float> d_dmt,
                      Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute");
    m_impl->check_open("execute");
    m_impl->check_device(d_waterfall, "FDMTFFT::execute");
    m_impl->check_device(d_dmt, "FDMTFFT::execute");
    m_impl->m_engine->execute(d_waterfall, d_dmt, stream);
}
void FDMTFFT::execute(std::span<const uint8_t> waterfall_packed,
                      SizeType nbits,
                      std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute");
    m_impl->check_open("execute");
    m_impl->m_engine->execute(waterfall_packed, nbits, false, dmt);
}
void FDMTFFT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                      SizeType nbits,
                      DeviceSpan<float> d_dmt,
                      Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute");
    m_impl->check_open("execute");
    m_impl->check_device(d_waterfall_packed, "FDMTFFT::execute");
    m_impl->check_device(d_dmt, "FDMTFFT::execute");
    m_impl->m_engine->execute(d_waterfall_packed, nbits, false, d_dmt, stream);
}
void FDMTFFT::execute_time_major(std::span<const uint8_t> filterbank_packed,
                                 SizeType nbits,
                                 std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute_time_major");
    m_impl->check_open("execute_time_major");
    m_impl->m_engine->execute(filterbank_packed, nbits, true, dmt);
}
void FDMTFFT::execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                                 SizeType nbits,
                                 DeviceSpan<float> d_dmt,
                                 Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute_time_major");
    m_impl->check_open("execute_time_major");
    m_impl->check_device(d_filterbank_packed, "FDMTFFT::execute_time_major");
    m_impl->check_device(d_dmt, "FDMTFFT::execute_time_major");
    m_impl->m_engine->execute(d_filterbank_packed, nbits, true, d_dmt, stream);
}
// The tail is a whole block whose samples from n_tail on are padding, read
// as zero; the stream then ends.
void FDMTFFT::execute_tail(std::span<const float> waterfall,
                           SizeType n_tail,
                           std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute_tail");
    m_impl->run_tail(n_tail,
                     [&] { m_impl->m_engine->execute(waterfall, dmt); });
}
void FDMTFFT::execute_tail(std::span<const uint8_t> waterfall_packed,
                           SizeType nbits,
                           SizeType n_tail,
                           std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute_tail");
    m_impl->run_tail(n_tail, [&] {
        m_impl->m_engine->execute(waterfall_packed, nbits, false, dmt);
    });
}
void FDMTFFT::execute_tail(DeviceSpan<const float> d_waterfall,
                           SizeType n_tail,
                           DeviceSpan<float> d_dmt,
                           Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute_tail");
    m_impl->check_device(d_waterfall, "FDMTFFT::execute_tail");
    m_impl->check_device(d_dmt, "FDMTFFT::execute_tail");
    m_impl->run_tail(
        n_tail, [&] { m_impl->m_engine->execute(d_waterfall, d_dmt, stream); });
}
void FDMTFFT::execute_tail(DeviceSpan<const uint8_t> d_waterfall_packed,
                           SizeType nbits,
                           SizeType n_tail,
                           DeviceSpan<float> d_dmt,
                           Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::execute_tail");
    m_impl->check_device(d_waterfall_packed, "FDMTFFT::execute_tail");
    m_impl->check_device(d_dmt, "FDMTFFT::execute_tail");
    m_impl->run_tail(n_tail, [&] {
        m_impl->m_engine->execute(d_waterfall_packed, nbits, false, d_dmt,
                                  stream);
    });
}
void FDMTFFT::reset(std::span<const float> waterfall, std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::reset");
    m_impl->check_open("reset");
    m_impl->m_engine->reset(waterfall, dmt);
}
void FDMTFFT::reset(std::span<const uint8_t> waterfall_packed,
                    SizeType nbits,
                    std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::reset");
    m_impl->check_open("reset");
    m_impl->m_engine->reset(waterfall_packed, nbits, dmt);
}
void FDMTFFT::reset(DeviceSpan<const uint8_t> d_waterfall_packed,
                    SizeType nbits,
                    DeviceSpan<float> d_dmt,
                    Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::reset");
    m_impl->check_open("reset");
    m_impl->check_device(d_waterfall_packed, "FDMTFFT::reset");
    m_impl->check_device(d_dmt, "FDMTFFT::reset");
    m_impl->m_engine->reset(d_waterfall_packed, nbits, d_dmt, stream);
}
void FDMTFFT::reset(DeviceSpan<const float> d_waterfall,
                    DeviceSpan<float> d_dmt,
                    Stream stream) {
    m_impl->m_beam_latch.enter_legacy("FDMTFFT::reset");
    m_impl->check_open("reset");
    m_impl->check_device(d_waterfall, "FDMTFFT::reset");
    m_impl->check_device(d_dmt, "FDMTFFT::reset");
    m_impl->m_engine->reset(d_waterfall, d_dmt, stream);
}

void FDMTFFT::advance(SizeType levels, Stream stream) {
    m_impl->check_stream(stream, "advance");
    m_impl->m_engine->advance(levels, stream);
}
void FDMTFFT::advance_until_remaining(SizeType remaining_levels,
                                      Stream stream) {
    m_impl->check_stream(stream, "advance_until_remaining");
    m_impl->m_engine->advance_until_remaining(remaining_levels, stream);
}
void FDMTFFT::finalize(Stream stream) {
    m_impl->check_stream(stream, "finalize");
    m_impl->m_engine->finalize(stream);
}

std::span<const float> FDMTFFT::view_level_data() const {
    return m_impl->m_engine->view_level_data();
}
std::span<const float> FDMTFFT::view_subband_data(SizeType subband_idx) const {
    return m_impl->m_engine->view_subband(subband_idx).data;
}
FDMTSubbandView FDMTFFT::view_subband(SizeType subband_idx) const {
    return m_impl->m_engine->view_subband(subband_idx);
}
DeviceSpan<const float> FDMTFFT::view_level_data_device() const {
    return m_impl->m_engine->view_level_data_device();
}
FDMTSubbandDeviceView FDMTFFT::view_subband_device(SizeType subband_idx) const {
    return m_impl->m_engine->view_subband_device(subband_idx);
}

SizeType FDMTFFT::current_level() const noexcept {
    return m_impl->m_engine->current_level();
}
SizeType FDMTFFT::total_levels() const noexcept {
    return m_impl->m_plan.get_niters() + 1;
}
SizeType FDMTFFT::remaining_levels() const noexcept {
    const auto total = total_levels();
    const auto cur   = current_level();
    return (total <= 1 || cur >= total - 1) ? 0 : (total - 1) - cur;
}
SizeType FDMTFFT::num_subbands() const {
    return m_impl->m_engine->num_subbands();
}
bool FDMTFFT::is_finished() const noexcept {
    return m_impl->m_engine->is_finished();
}

// Noise of the engine's own transform: its box smearing and kill mask.
float FDMTFFT::get_effective_variance(SizeType dm_idx,
                                      SizeType boxcar_width) const {
    return m_impl->m_plan.get_effective_variance(dm_idx, boxcar_width,
                                                 m_impl->m_cfg.use_box_smearing,
                                                 m_impl->m_cfg.kill_mask);
}
float FDMTFFT::get_effective_sigma(SizeType dm_idx,
                                   SizeType boxcar_width) const {
    return m_impl->m_plan.get_effective_sigma(dm_idx, boxcar_width,
                                              m_impl->m_cfg.use_box_smearing,
                                              m_impl->m_cfg.kill_mask);
}
std::vector<float>
FDMTFFT::get_effective_variance_grid(SizeType boxcar_width) const {
    return m_impl->m_plan.get_effective_variance_grid(
        boxcar_width, m_impl->m_cfg.use_box_smearing, m_impl->m_cfg.kill_mask);
}
std::vector<float>
FDMTFFT::get_effective_sigma_grid(SizeType boxcar_width) const {
    return m_impl->m_plan.get_effective_sigma_grid(
        boxcar_width, m_impl->m_cfg.use_box_smearing, m_impl->m_cfg.kill_mask);
}
std::vector<float> FDMTFFT::get_subband_variance_grid(
    SizeType level, SizeType subband, SizeType boxcar_width) const {
    return m_impl->m_plan.get_subband_variance_grid(
        level, subband, boxcar_width, m_impl->m_cfg.use_box_smearing,
        m_impl->m_cfg.kill_mask);
}
std::vector<float> FDMTFFT::get_subband_sigma_grid(
    SizeType level, SizeType subband, SizeType boxcar_width) const {
    return m_impl->m_plan.get_subband_sigma_grid(level, subband, boxcar_width,
                                                 m_impl->m_cfg.use_box_smearing,
                                                 m_impl->m_cfg.kill_mask);
}

void FDMTFFT::reset_history() noexcept {
    m_impl->m_engine->reset_history();
    m_impl->m_ended = false;
    m_impl->m_beam_latch.reset();
}

SizeType FDMTFFT::history_state_size() const noexcept {
    return m_impl->m_engine->history_state_size();
}
void FDMTFFT::save_history(std::span<float> out) const {
    m_impl->check_open("save_history");
    m_impl->m_engine->save_history(out);
}
void FDMTFFT::load_history(std::span<const float> in) {
    m_impl->m_engine->load_history(in);
    m_impl->m_ended = false;
}
void FDMTFFT::save_history(DeviceSpan<float> d_out, Stream stream) const {
    m_impl->check_open("save_history");
    m_impl->check_device(d_out, "FDMTFFT::save_history");
    m_impl->m_engine->save_history(d_out, stream);
}
void FDMTFFT::load_history(DeviceSpan<const float> d_in, Stream stream) {
    m_impl->check_device(d_in, "FDMTFFT::load_history");
    m_impl->m_engine->load_history(d_in, stream);
    m_impl->m_ended = false;
}

SizeType FDMTFFT::beam_state_bytes() const noexcept {
    return m_impl->m_engine->beam_state_bytes();
}

BeamState FDMTFFT::create_beam_state(std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_state");
    const auto st = detail::resolve_beam_storage(storage, backend(), "FDMTFFT");
    return detail::create_beam_state_impl(
        detail::BeamEngineKind::kFDMTFFT, m_impl->beam_layout_id(),
        m_impl->m_engine->beam_state_bytes(),
        m_impl->m_engine->default_beam_scalars(), {}, st, device(), "FDMTFFT");
}

std::vector<BeamState>
FDMTFFT::create_beam_states(SizeType n,
                            std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_states");
    const auto st = detail::resolve_beam_storage(storage, backend(), "FDMTFFT");
    std::vector<BeamState> out;
    out.reserve(n);
    const auto lid   = m_impl->beam_layout_id();
    const auto bytes = m_impl->m_engine->beam_state_bytes();
    const auto sc    = m_impl->m_engine->default_beam_scalars();
    for (SizeType i = 0; i < n; ++i) {
        out.push_back(detail::create_beam_state_impl(
            detail::BeamEngineKind::kFDMTFFT, lid, bytes, sc, {}, st, device(),
            "FDMTFFT"));
    }
    return out;
}

BeamState FDMTFFT::load_beam_state(std::span<const std::byte> data,
                                   std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("load_beam_state");
    const auto st = detail::resolve_beam_storage(storage, backend(), "FDMTFFT");
    return detail::load_beam_state_impl(
        data, detail::BeamEngineKind::kFDMTFFT, m_impl->beam_layout_id(),
        m_impl->m_engine->beam_state_bytes(), st, device(), "FDMTFFT");
}

void FDMTFFT::reset_history(BeamState& state) {
    m_impl->require_single_beam("reset_history");
    detail::reset_beam_state_impl(state, m_impl->beam_layout_id(),
                                  m_impl->m_engine->default_beam_scalars(), {},
                                  device(), !m_impl->on_cpu(), "FDMTFFT");
}

void FDMTFFT::execute(std::span<const float> waterfall,
                      std::span<float> dmt,
                      BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall, dmt, std::span<BeamState* const>(&ptr, 1));
}
void FDMTFFT::execute(DeviceSpan<const float> d_waterfall,
                      DeviceSpan<float> d_dmt,
                      BeamState& state,
                      Stream stream) {
    BeamState* ptr = &state;
    execute_batch(d_waterfall, d_dmt, std::span<BeamState* const>(&ptr, 1),
                  stream);
}
void FDMTFFT::execute(std::span<const uint8_t> waterfall_packed,
                      SizeType nbits,
                      std::span<float> dmt,
                      BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall_packed, nbits, dmt,
                  std::span<BeamState* const>(&ptr, 1));
}
void FDMTFFT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                      SizeType nbits,
                      DeviceSpan<float> d_dmt,
                      BeamState& state,
                      Stream stream) {
    BeamState* ptr = &state;
    execute_batch(d_waterfall_packed, nbits, d_dmt,
                  std::span<BeamState* const>(&ptr, 1), stream);
}
void FDMTFFT::execute_time_major(std::span<const uint8_t> filterbank_packed,
                                 SizeType nbits,
                                 std::span<float> dmt,
                                 BeamState& state) {
    BeamState* ptr = &state;
    execute_batch_time_major(filterbank_packed, nbits, dmt,
                             std::span<BeamState* const>(&ptr, 1));
}
void FDMTFFT::execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                                 SizeType nbits,
                                 DeviceSpan<float> d_dmt,
                                 BeamState& state,
                                 Stream stream) {
    BeamState* ptr = &state;
    execute_batch_time_major(d_filterbank_packed, nbits, d_dmt,
                             std::span<BeamState* const>(&ptr, 1), stream);
}

namespace {
struct FDMTFFTValidGuard {
    detail::FDMTFFTEngine& eng;
    FDMTFFTValidGuard(detail::FDMTFFTEngine& e, SizeType n) noexcept : eng(e) {
        eng.set_valid_nsamps(n);
    }
    ~FDMTFFTValidGuard() noexcept {
        eng.set_valid_nsamps(std::numeric_limits<SizeType>::max());
    }
    FDMTFFTValidGuard(const FDMTFFTValidGuard&)            = delete;
    FDMTFFTValidGuard& operator=(const FDMTFFTValidGuard&) = delete;
};
} // namespace

void FDMTFFT::execute_tail(std::span<const float> waterfall,
                           SizeType n_tail,
                           std::span<float> dmt,
                           BeamState& state) {
    if (m_impl->m_cfg.mode != FDMTMode::kValid) {
        throw std::invalid_argument(
            "FDMTFFT::execute_tail: needs mode 'valid' (a stream)");
    }
    if (n_tail == 0 || n_tail > m_impl->m_plan.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
            m_impl->m_plan.get_nsamps(), n_tail));
    }
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1),
        m_impl->m_engine->beam_host_stream(), n_tail, /*mark_ended=*/true,
        "execute_tail", [&](SizeType /*i*/, Stream /*s*/) {
            const FDMTFFTValidGuard guard(*m_impl->m_engine, n_tail);
            m_impl->m_engine->execute(waterfall, dmt);
        });
}
void FDMTFFT::execute_tail(std::span<const uint8_t> waterfall_packed,
                           SizeType nbits,
                           SizeType n_tail,
                           std::span<float> dmt,
                           BeamState& state) {
    if (m_impl->m_cfg.mode != FDMTMode::kValid) {
        throw std::invalid_argument(
            "FDMTFFT::execute_tail: needs mode 'valid' (a stream)");
    }
    if (n_tail == 0 || n_tail > m_impl->m_plan.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
            m_impl->m_plan.get_nsamps(), n_tail));
    }
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1),
        m_impl->m_engine->beam_host_stream(), n_tail, /*mark_ended=*/true,
        "execute_tail", [&](SizeType /*i*/, Stream /*s*/) {
            const FDMTFFTValidGuard guard(*m_impl->m_engine, n_tail);
            m_impl->m_engine->execute(waterfall_packed, nbits, false, dmt);
        });
}
void FDMTFFT::execute_tail(DeviceSpan<const float> d_waterfall,
                           SizeType n_tail,
                           DeviceSpan<float> d_dmt,
                           BeamState& state,
                           Stream stream) {
    m_impl->check_device(d_waterfall, "FDMTFFT::execute_tail");
    m_impl->check_device(d_dmt, "FDMTFFT::execute_tail");
    if (m_impl->m_cfg.mode != FDMTMode::kValid) {
        throw std::invalid_argument(
            "FDMTFFT::execute_tail: needs mode 'valid' (a stream)");
    }
    if (n_tail == 0 || n_tail > m_impl->m_plan.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
            m_impl->m_plan.get_nsamps(), n_tail));
    }
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1), stream, n_tail,
        /*mark_ended=*/true, "execute_tail", [&](SizeType /*i*/, Stream s) {
            const FDMTFFTValidGuard guard(*m_impl->m_engine, n_tail);
            m_impl->m_engine->execute(d_waterfall, d_dmt, s);
        });
}
void FDMTFFT::execute_tail(DeviceSpan<const uint8_t> d_waterfall_packed,
                           SizeType nbits,
                           SizeType n_tail,
                           DeviceSpan<float> d_dmt,
                           BeamState& state,
                           Stream stream) {
    m_impl->check_device(d_waterfall_packed, "FDMTFFT::execute_tail");
    m_impl->check_device(d_dmt, "FDMTFFT::execute_tail");
    if (m_impl->m_cfg.mode != FDMTMode::kValid) {
        throw std::invalid_argument(
            "FDMTFFT::execute_tail: needs mode 'valid' (a stream)");
    }
    if (n_tail == 0 || n_tail > m_impl->m_plan.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_tail: n_tail must be 1..nsamps ({}), got {}",
            m_impl->m_plan.get_nsamps(), n_tail));
    }
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1), stream, n_tail,
        /*mark_ended=*/true, "execute_tail", [&](SizeType /*i*/, Stream s) {
            const FDMTFFTValidGuard guard(*m_impl->m_engine, n_tail);
            m_impl->m_engine->execute(d_waterfall_packed, nbits, false, d_dmt,
                                      s);
        });
}

void FDMTFFT::execute_batch(std::span<const float> waterfalls,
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
            "FDMTFFT::execute_batch: expected {} waterfall floats, got {}",
            n * beam_in, waterfalls.size()));
    }
    if (dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch: expected at least {} output floats, got "
            "{}",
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

void FDMTFFT::execute_batch(DeviceSpan<const float> d_waterfalls,
                            DeviceSpan<float> d_dmts,
                            std::span<BeamState* const> states,
                            Stream stream) {
    m_impl->check_device(d_waterfalls, "FDMTFFT::execute_batch");
    m_impl->check_device(d_dmts, "FDMTFFT::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType beam_in =
        m_impl->m_plan.get_nchans() * m_impl->m_plan.get_nsamps();
    const SizeType beam_out = m_impl->m_plan.get_dmt_size();
    if (d_waterfalls.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch: expected {} device waterfall floats, got "
            "{}",
            n * beam_in, d_waterfalls.size()));
    }
    if (d_dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch: expected at least {} device output "
            "floats, got {}",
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

void FDMTFFT::execute_batch(std::span<const uint8_t> waterfalls_packed,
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
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch: expected {} packed bytes, got {}",
            n * beam_in, waterfalls_packed.size()));
    }
    if (dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch: expected at least {} output floats, got "
            "{}",
            n * beam_out, dmts.size()));
    }
    m_impl->run_beam_batch(
        states, m_impl->m_engine->beam_host_stream(),
        m_impl->m_plan.get_nsamps(), /*mark_ended=*/false, "execute_batch",
        [&](SizeType i, Stream /*s*/) {
            m_impl->m_engine->execute(
                waterfalls_packed.subspan(i * beam_in, beam_in), nbits, false,
                dmts.subspan(i * beam_out, beam_out));
        });
}

void FDMTFFT::execute_batch(DeviceSpan<const uint8_t> d_waterfalls_packed,
                            SizeType nbits,
                            DeviceSpan<float> d_dmts,
                            std::span<BeamState* const> states,
                            Stream stream) {
    m_impl->check_device(d_waterfalls_packed, "FDMTFFT::execute_batch");
    m_impl->check_device(d_dmts, "FDMTFFT::execute_batch");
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
            "FDMTFFT::execute_batch: expected {} device packed bytes, got {}",
            n * beam_in, d_waterfalls_packed.size()));
    }
    if (d_dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch: expected at least {} device output "
            "floats, got {}",
            n * beam_out, d_dmts.size()));
    }
    m_impl->run_beam_batch(
        states, stream, m_impl->m_plan.get_nsamps(), /*mark_ended=*/false,
        "execute_batch", [&](SizeType i, Stream s) {
            m_impl->m_engine->execute(
                d_waterfalls_packed.subspan(i * beam_in, beam_in), nbits, false,
                d_dmts.subspan(i * beam_out, beam_out), s);
        });
}

void FDMTFFT::execute_batch_time_major(
    std::span<const uint8_t> filterbanks_packed,
    SizeType nbits,
    std::span<float> dmts,
    std::span<BeamState* const> states) {
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType sbytes =
        bit_pack_utils::packed_row_bytes(m_impl->m_plan.get_nchans(), nbits);
    const SizeType beam_in  = m_impl->m_plan.get_nsamps() * sbytes;
    const SizeType beam_out = m_impl->m_plan.get_dmt_size();
    if (filterbanks_packed.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch_time_major: expected {} packed bytes, got "
            "{}",
            n * beam_in, filterbanks_packed.size()));
    }
    if (dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch_time_major: expected at least {} output "
            "floats, got {}",
            n * beam_out, dmts.size()));
    }
    m_impl->run_beam_batch(
        states, m_impl->m_engine->beam_host_stream(),
        m_impl->m_plan.get_nsamps(), /*mark_ended=*/false,
        "execute_batch_time_major", [&](SizeType i, Stream /*s*/) {
            m_impl->m_engine->execute(
                filterbanks_packed.subspan(i * beam_in, beam_in), nbits, true,
                dmts.subspan(i * beam_out, beam_out));
        });
}

void FDMTFFT::execute_batch_time_major(
    DeviceSpan<const uint8_t> d_filterbanks_packed,
    SizeType nbits,
    DeviceSpan<float> d_dmts,
    std::span<BeamState* const> states,
    Stream stream) {
    m_impl->check_device(d_filterbanks_packed,
                         "FDMTFFT::execute_batch_time_major");
    m_impl->check_device(d_dmts, "FDMTFFT::execute_batch_time_major");
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType sbytes =
        bit_pack_utils::packed_row_bytes(m_impl->m_plan.get_nchans(), nbits);
    const SizeType beam_in  = m_impl->m_plan.get_nsamps() * sbytes;
    const SizeType beam_out = m_impl->m_plan.get_dmt_size();
    if (d_filterbanks_packed.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch_time_major: expected {} device packed "
            "bytes, got {}",
            n * beam_in, d_filterbanks_packed.size()));
    }
    if (d_dmts.size() < n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFT::execute_batch_time_major: expected at least {} device "
            "output floats, got {}",
            n * beam_out, d_dmts.size()));
    }
    m_impl->run_beam_batch(
        states, stream, m_impl->m_plan.get_nsamps(), /*mark_ended=*/false,
        "execute_batch_time_major", [&](SizeType i, Stream s) {
            m_impl->m_engine->execute(
                d_filterbanks_packed.subspan(i * beam_in, beam_in), nbits, true,
                d_dmts.subspan(i * beam_out, beam_out), s);
        });
}

namespace {

std::tuple<std::vector<float>, plans::FDMTPlan>
run_compute_fdmt_fft(FDMTFFT& fdmt, std::span<const float> waterfall) {
    std::vector<float> dmt(fdmt.get_plan().get_dmt_size() * fdmt.get_nbeams());
    fdmt.execute(waterfall, dmt);
    return {std::move(dmt), fdmt.get_plan()};
}

} // namespace

std::tuple<std::vector<float>, plans::FDMTPlan>
compute_fdmt_fft(std::span<const float> waterfall,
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
                 SizeType nbeams,
                 bool fractional_delays) {
    FDMTFFT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, dt_step,
                 use_box_smearing, mode, exec, nbeams, fractional_delays);
    return run_compute_fdmt_fft(fdmt, waterfall);
}

std::tuple<std::vector<float>, plans::FDMTPlan>
compute_fdmt_fft(std::span<const float> waterfall,
                 float f_min,
                 float f_max,
                 SizeType nchans,
                 SizeType nsamps,
                 float tsamp,
                 const std::vector<IndexType>& dt_grid,
                 bool use_box_smearing,
                 std::string_view mode,
                 Exec exec,
                 SizeType nbeams,
                 bool fractional_delays) {
    FDMTFFT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_grid, use_box_smearing,
                 mode, exec, nbeams, fractional_delays);
    return run_compute_fdmt_fft(fdmt, waterfall);
}

std::tuple<std::vector<float>, plans::FDMTPlan>
compute_fdmt_fft(std::span<const float> waterfall,
                 float f_min,
                 float f_max,
                 SizeType nchans,
                 SizeType nsamps,
                 float tsamp,
                 const std::vector<float>& dm_grid,
                 bool use_box_smearing,
                 std::string_view mode,
                 Exec exec,
                 SizeType nbeams,
                 bool fractional_delays) {
    FDMTFFT fdmt(f_min, f_max, nchans, nsamps, tsamp, dm_grid, use_box_smearing,
                 mode, exec, nbeams, fractional_delays);
    return run_compute_fdmt_fft(fdmt, waterfall);
}

} // namespace dmt::algorithms
