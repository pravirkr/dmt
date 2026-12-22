#include "dmt/algorithms/fdmt_fft_boxcar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/beam_state_internal.hpp"
#include "dmt/bit_pack_utils.hpp"
#include "dmt/boxcar.hpp"
#include "dmt/boxcar_drain.hpp"
#include "dmt/dm_utils.hpp"
#include "dmt/fdmt_fft_common.hpp"
#include "dmt/fdmt_fft_tree.hpp"

namespace dmt::algorithms {

class FDMTFFTBoxcar::Impl {
public:
    Impl(plans::FDMTPlan plan,
         BoxcarConfig config,
         bool smear,
         Exec exec,
         SizeType beams,
         bool frac,
         std::span<const uint8_t> kill,
         SizeType max_memory,
         bool estimate_only = false)
        : plan(std::move(plan)),
          config(config),
          search_config(float_search_config(config)),
          exec(exec),
          beams(beams),
          frac(frac),
          max_memory(max_memory) {
        if (this->plan.get_subband_depth() != 0) {
            // The FFT engines inverse-transform only the root rows of each
            // segment; a subband search would need every searched level's
            // rows as well.
            throw std::invalid_argument(
                "FDMTFFTBoxcar: subband search is not supported (plan "
                "subband_depth must be 0)");
        }
        if (config.per_call_masks) {
            throw std::invalid_argument(
                "FDMTFFTBoxcar: per-call kill masks are not supported "
                "(BoxcarConfig::per_call_masks must be false)");
        }
        if (beams == 0 || beams > UINT32_MAX ||
            beams >
                SIZE_MAX / this->plan.get_nchans() / this->plan.get_nsamps()) {
            throw std::invalid_argument("FDMTFFTBoxcar: invalid nbeams");
        }
        // Band-limited (fractional) shifts need context beyond the integer
        // tree's support: hold detections until the FFT support is warm.
        geom =
            fdmt_fft::make_geometry(this->plan, FDMTMode::kValid, frac, smear);
        latency                = geom.latency;
        const uint64_t integer = this->plan.get_fft_support();
        const uint64_t extra   = std::max<uint64_t>(
            geom.guard, geom.support > integer ? geom.support - integer : 0);
        // Packed input is searched as float rows of code - input_mean.
        planes = detail::make_boxcar_plans(
            this->plan, search_config, smear, kill, extra,
            exec.backend == Backend::kCPU ? std::max(1, exec.nthreads) : 1);
        std::vector<uint8_t> compressed_kill;
        if (!kill.empty() &&
            !std::ranges::all_of(kill, [](uint8_t v) { return v != 0; })) {
            compressed_kill.assign(kill.begin(), kill.end());
            ctor_mask.resize(kill.size());
            for (SizeType i = 0; i < kill.size(); ++i) {
                ctor_mask[i] = kill[i] != 0 ? uint8_t{1} : uint8_t{0};
            }
        }
        detail::FDMTFFTEngineConfig fft_cfg{
            .use_box_smearing  = smear,
            .mode              = FDMTMode::kValid,
            .nbeams            = beams,
            .exec              = exec,
            .fractional_delays = frac,
            .kill_mask         = std::move(compressed_kill),
            .search            = true,
            .search_nbits      = config.input_nbits,
            .search_mean       = config.input_mean,
            // Candidates are sized, not allocated: only the chosen one is.
            .defer_allocation = true,
        };
        engine = make_engine(fft_cfg);
        // Budget: shrink GPU DM-batch / bin-slab first, then shorten the
        // overlap-save segments while the instance is over it. The boxcar
        // buffers do not depend on the segment, so fail at once when they
        // alone are over.
        const auto used = engine->memory_usage();
        // Budgeted bytes only: on a GPU the host result storage
        // (max_candidates) is reported, not budgeted.
        const SizeType host_cands =
            exec.backend == Backend::kCPU
                ? SizeType{0}
                : config.max_candidates * sizeof(RawCandidate);
        if (const SizeType fixed = used.peaks + used.candidates - host_cands;
            max_memory > 0 && fixed >= max_memory) {
            detail::throw_memory_budget_error(
                fmt::format(
                    "FDMTFFTBoxcar: the boxcar buffers alone need {:.2f} GiB, "
                    "over max_memory_bytes ({:.2f} GiB); lower max_boxcar or "
                    "max_candidates, or raise the budget",
                    detail::bytes_to_gib(fixed),
                    detail::bytes_to_gib(max_memory)),
                fixed + 1, max_memory);
        }
        const auto rebuild = [&] {
            engine.reset();
            engine = make_engine(fft_cfg);
        };
        const auto budgeted = [&] { return engine->memory_usage().budgeted(); };
        const auto hop      = [&] { return engine->chunk_nsamps(); };
        const auto fit      = [&] {
            fdmt_fft::fit_segments(geom, FDMTMode::kValid, max_memory,
                                   "FDMTFFTBoxcar", fft_cfg.max_segment,
                                   rebuild, budgeted, hop);
        };
        const auto run_ladder = [&] {
            const SizeType ndms = this->plan.get_dmt_ndms();
            if (ndms > 512) {
                for (SizeType q = std::max<SizeType>(256, ndms / 2);
                     budgeted() > max_memory;) {
                    fft_cfg.max_dm_batch = q;
                    rebuild();
                    if (q <= 256) {
                        break;
                    }
                    q = std::max<SizeType>(256, q / 2);
                }
            }
            if (budgeted() > max_memory) {
                fft_cfg.max_slab_bins = 32;
                rebuild();
            }
            if (exec.backend == Backend::kCPU && budgeted() > max_memory) {
                fft_cfg.max_slab_bins = 16;
                rebuild();
            }
            if (exec.backend != Backend::kCPU) {
                for (const SizeType se : {SizeType{16} << 20, SizeType{8} << 20,
                                          SizeType{4} << 20}) {
                    if (budgeted() <= max_memory) {
                        break;
                    }
                    fft_cfg.max_strip_elems = se;
                    rebuild();
                }
            }
        };
        if (max_memory > 0 && budgeted() > max_memory) {
            if (exec.backend == Backend::kCPU) {
                try {
                    fit();
                } catch (const MemoryBudgetError&) {
                    fft_cfg.max_segment = 0;
                    rebuild();
                    run_ladder();
                    fit();
                }
            } else {
                run_ladder();
                if (budgeted() > max_memory) {
                    const auto q            = fft_cfg.max_dm_batch;
                    const auto b            = fft_cfg.max_slab_bins;
                    const auto e            = fft_cfg.max_strip_elems;
                    fft_cfg.max_dm_batch    = 0;
                    fft_cfg.max_slab_bins   = 0;
                    fft_cfg.max_strip_elems = 0;
                    rebuild();
                    try {
                        fit();
                    } catch (const MemoryBudgetError&) {
                        fft_cfg.max_dm_batch    = q;
                        fft_cfg.max_slab_bins   = b;
                        fft_cfg.max_strip_elems = e;
                        fft_cfg.max_segment     = 0;
                        rebuild();
                        fit();
                    }
                } else {
                    fit();
                }
            }
        } else {
            fit();
        }
        if (!estimate_only) {
            engine->allocate(0);
            if (exec.backend != Backend::kCPU) {
                swapper = std::make_unique<detail::GpuBeamSwapper>(
                    exec.device, engine->beam_state_bytes());
            }
        }
        detail::BeamLayoutHasher h;
        h.mix_u64(
            static_cast<uint64_t>(detail::BeamEngineKind::kFDMTFFTBoxcar));
        h.mix_u64(engine->beam_state_layout_hash());
        h.mix_u64(engine->beam_state_bytes());
        detail::mix_boxcar_config(h, this->plan, this->config, planes,
                                  ctor_mask);
        cached_beam_layout_id = h.h;
    }
    // The search runs on float rows: packed input becomes code - mean.
    static BoxcarConfig float_search_config(const BoxcarConfig& c) {
        if (c.input_nbits == 32) {
            return c;
        }
        const bool width_ok = c.input_nbits == 1 || c.input_nbits == 2 ||
                              c.input_nbits == 4 || c.input_nbits == 8 ||
                              c.input_nbits == 16;
        if (!width_ok || !utils::is_finite_bits(c.input_mean) ||
            c.input_mean < 0 ||
            c.input_mean >
                static_cast<float>((uint32_t{1} << c.input_nbits) - 1)) {
            throw std::invalid_argument(
                "FDMTFFTBoxcar: input_nbits must be 32 or 1/2/4/8/16; packed "
                "mean must be finite and within code range");
        }
        BoxcarConfig f = c;
        f.input_nbits  = 32;
        f.input_mean   = 0.0F;
        return f;
    }
    [[nodiscard]] bool packed() const noexcept {
        return config.input_nbits != 32;
    }
    void check_input(bool packed_call, const char* what) const {
        if (packed_call != packed()) {
            throw std::invalid_argument(fmt::format(
                "{}: expected {} input (config.input_nbits = {})", what,
                packed() ? "packed uint8" : "float32", config.input_nbits));
        }
    }
    void check_tail(SizeType n_tail) const {
        if (n_tail == 0 || n_tail > plan.get_nsamps()) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFTBoxcar::drain: n_tail must be 1..nsamps ({}), got {}",
                plan.get_nsamps(), n_tail));
        }
    }
    // A packed host block: fused `code - mean` inside the FFT engine.
    CandidateResultView run_packed_host(std::span<const uint8_t> packed_block) {
        return engine->execute(packed_block);
    }
    // A packed device block (GPU): fused `code - mean` inside the FFT engine.
    // NOLINTNEXTLINE(readability-make-member-function-const)
    CandidateDeviceResultView
    run_packed_device(DeviceSpan<const uint8_t> packed_block, Stream s) {
        if (exec.backend == Backend::kCPU) {
            throw std::invalid_argument(
                "FDMTFFTBoxcar: device memory needs a GPU backend");
        }
        return engine->execute(packed_block, s);
    }
    template <typename Call>
    CandidateResultView drain_beam_impl(bool packed,
                                        SizeType n_tail,
                                        BeamState& state,
                                        Stream stream,
                                        const Call& call) {
        check_input(packed, "FDMTFFTBoxcar::drain");
        check_tail(n_tail);
        BeamState* ptr = &state;
        run_beam_batch(
            std::span<BeamState* const>(&ptr, 1), stream, /*is_drain=*/true,
            "drain", [&](SizeType /*i*/, Stream s) {
                drain_state.reset();
                const auto view = detail::drain_stream(
                    *engine, plan, beams, search_config, planes, latency,
                    drain_state, n_tail, [&] { return call(s); });
                detail::BeamStateAccess::get(state)->set_result(view);
            });
        return *state.result();
    }
    [[nodiscard]] FDMTBoxcarMemoryUsage usage() const noexcept {
        return engine->memory_usage();
    }
    [[nodiscard]] std::unique_ptr<detail::FDMTBoxcarEngine>
    make_engine(const detail::FDMTFFTEngineConfig& fft_cfg) const {
        const detail::FDMTEngineConfig cfg{
            .use_box_smearing = fft_cfg.use_box_smearing,
            .mode             = FDMTMode::kValid,
            .nbeams           = beams,
            .exec             = exec,
            .defer_allocation = fft_cfg.defer_allocation,
        };
        if (exec.backend == Backend::kCPU) {
            return detail::make_fdmt_boxcar_cpu(
                plan, search_config, planes, cfg,
                detail::make_boxcar_driver(
                    detail::make_fdmt_fft_cpu(plan, fft_cfg)));
        }
#ifdef DMT_ENABLE_GPU
        if (exec.backend == detail::kGPUBackend) {
            return detail::make_fdmt_boxcar_gpu(
                plan, search_config, planes, cfg,
                detail::make_boxcar_driver(
                    detail::make_fdmt_fft_gpu(plan, fft_cfg)));
        }
#endif
        detail::throw_unavailable("FDMTFFTBoxcar", exec.backend);
    }
    void check_stream(Stream stream) const {
        if (exec.backend == Backend::kCPU && stream.native != nullptr) {
            throw std::invalid_argument(
                "FDMTFFTBoxcar: CPU backend has no stream");
        }
    }
    plans::FDMTPlan plan;
    BoxcarConfig config;        ///< as given (get_config())
    BoxcarConfig search_config; ///< float search (packed: code - mean)
    Exec exec;
    SizeType beams;
    bool frac{true};
    SizeType max_memory{kFDMTDefaultMaxMemory};
    fdmt_fft::Geometry geom;
    SizeType latency = 0;
    std::vector<plans::BoxcarPlanePlan> planes;
    std::unique_ptr<detail::FDMTBoxcarEngine> engine;
    detail::DrainState drain_state;
    std::unique_ptr<detail::GpuBeamSwapper> swapper;
    detail::BeamModeLatch beam_latch;
    std::vector<uint8_t> ctor_mask;
    uint64_t cached_beam_layout_id{0};

    [[nodiscard]] uint64_t beam_layout_id() const noexcept {
        return cached_beam_layout_id;
    }

    void require_single_beam(std::string_view where) const {
        if (beams != 1) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFTBoxcar::{}: BeamState API requires nbeams == 1 (got "
                "{})",
                where, beams));
        }
    }

    [[nodiscard]] uint64_t
    compute_frontier(bool is_drained, uint64_t drained_end) const noexcept {
        const uint64_t searched =
            is_drained ? drained_end
                       : (engine->stream_position() > latency
                              ? engine->stream_position() - latency
                              : 0);
        const uint64_t raw = std::min(searched, engine->open_begin_min());
        const uint64_t lag = plan.get_level0_causal_delay();
        return raw > lag ? raw - lag : 0;
    }

    template <typename ExecFn>
    void run_beam_batch(std::span<BeamState* const> states,
                        Stream compute_stream,
                        bool is_drain,
                        std::string_view where,
                        const ExecFn& exec_fn) {
        require_single_beam(where);
        const bool is_gpu = (exec.backend != Backend::kCPU);
        detail::BeamBatchGuard guard(states, beam_layout_id(),
                                     is_gpu ? exec.device : -1, is_gpu,
                                     fmt::format("FDMTFFTBoxcar::{}", where));
        for (SizeType i = 0; i < states.size(); ++i) {
            if (states[i]->ended()) {
                throw std::logic_error(fmt::format(
                    "FDMTFFTBoxcar::{}: BeamState {} was already drained; call "
                    "reset_history(state) first",
                    where, i));
            }
        }
        beam_latch.enter_external(fmt::format("FDMTFFTBoxcar::{}", where),
                                  beams);
        if (states.empty()) {
            return;
        }
        auto import_fn = [&](const void* src, const detail::BeamStateImpl& st,
                             Stream s) {
            engine->import_beam_state(src, st.scalars, s);
        };
        auto export_fn = [&](void* dst, detail::BeamStateImpl& st, Stream s) {
            engine->export_beam_state(dst, st.scalars, s);
            st.stream_position = engine->stream_position();
            if (is_drain) {
                st.ended             = true;
                st.scalars.words[20] = drain_state.end;
            }
            st.candidate_frontier =
                compute_frontier(st.ended, st.scalars.words[20]);
            if (is_drain) {
                engine->set_search_stop(std::numeric_limits<uint64_t>::max());
                drain_state.reset();
            }
        };
        if (swapper) {
            swapper->run_batch(states, compute_stream, import_fn, exec_fn,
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
};

FDMTFFTBoxcar::FDMTFFTBoxcar(plans::FDMTPlan plan,
                             BoxcarConfig config,
                             bool use_box_smearing,
                             Exec exec,
                             SizeType nbeams,
                             bool fractional_delays,
                             SizeType max_memory_bytes,
                             std::span<const uint8_t> kill_mask)
    : m_impl(std::make_unique<Impl>(std::move(plan),
                                    config,
                                    use_box_smearing,
                                    exec,
                                    nbeams,
                                    fractional_delays,
                                    kill_mask,
                                    max_memory_bytes)) {}
FDMTBoxcarMemoryEstimate
FDMTFFTBoxcar::estimate_memory(const plans::FDMTPlan& plan,
                               BoxcarConfig config,
                               bool use_box_smearing,
                               Exec exec,
                               SizeType nbeams,
                               bool fractional_delays,
                               SizeType max_memory_bytes,
                               std::span<const uint8_t> kill_mask) {
    const Impl impl(plan, config, use_box_smearing, exec, nbeams,
                    fractional_delays, kill_mask, max_memory_bytes,
                    /*estimate_only=*/true);
    const SizeType bsb = impl.engine->beam_state_bytes();
    return {.usage            = impl.usage(),
            .chunk_nsamps     = impl.engine->chunk_nsamps(),
            .search_path      = impl.engine->search_path(),
            .selected_path    = impl.engine->selected_path(),
            .search_latency   = impl.latency,
            .max_memory_bytes = max_memory_bytes,
            .beam_state_bytes = bsb,
            .beam_swap_slots_bytes =
                exec.backend != Backend::kCPU ? 2 * bsb : SizeType{0}};
}
FDMTBoxcarMemoryEstimate
FDMTFFTBoxcar::estimate_minimum_memory(const plans::FDMTPlan& plan,
                                       BoxcarConfig config,
                                       bool use_box_smearing,
                                       Exec exec,
                                       SizeType nbeams,
                                       bool fractional_delays,
                                       std::span<const uint8_t> kill_mask) {
    // Build geometry, boxcar plans and stager once, then walk the halving
    // ladder once (O(K) instead of restarting fit_segments O(K^2) times).
    Impl impl(plan, config, use_box_smearing, exec, nbeams, fractional_delays,
              kill_mask, /*max_memory=*/0, /*estimate_only=*/true);
    const auto& geom = impl.geom;
    std::vector<uint8_t> compressed_kill;
    if (!kill_mask.empty() &&
        !std::ranges::all_of(kill_mask, [](uint8_t v) { return v != 0; })) {
        compressed_kill.assign(kill_mask.begin(), kill_mask.end());
    }
    detail::FDMTFFTEngineConfig fft_cfg{
        .use_box_smearing  = use_box_smearing,
        .mode              = FDMTMode::kValid,
        .nbeams            = nbeams,
        .exec              = exec,
        .fractional_delays = fractional_delays,
        .kill_mask         = std::move(compressed_kill),
        .max_dm_batch = plan.get_dmt_ndms() > 512 ? SizeType{256} : SizeType{0},
        .max_slab_bins =
            exec.backend == Backend::kCPU ? SizeType{16} : SizeType{32},
        .max_strip_elems =
            exec.backend != Backend::kCPU ? (SizeType{4} << 20) : SizeType{0},
        .search           = true,
        .search_nbits     = config.input_nbits,
        .search_mean      = config.input_mean,
        .defer_allocation = true,
    };
    if (fft_cfg.max_dm_batch > 0 || fft_cfg.max_slab_bins > 0 ||
        fft_cfg.max_strip_elems > 0) {
        impl.engine.reset();
        impl.engine = impl.make_engine(fft_cfg);
    }
    auto best_u            = impl.usage();
    auto best_hop          = impl.engine->chunk_nsamps();
    auto best_path         = impl.engine->search_path();
    auto best_selected     = impl.engine->selected_path();
    auto best_bsb          = impl.engine->beam_state_bytes();
    SizeType best          = best_u.budgeted();
    const SizeType discard = std::max(geom.skip, geom.support);
    const SizeType n_min   = fdmt_fft::min_segment_length(geom);
    for (;;) {
        const SizeType cur_hop = impl.engine->chunk_nsamps();
        const SizeType n = std::min(geom.n_fft, cur_hop + discard + geom.guard);
        if (n <= n_min) {
            break;
        }
        fft_cfg.max_segment = std::max(n / 2, n_min);
        impl.engine.reset();
        impl.engine  = impl.make_engine(fft_cfg);
        const auto u = impl.usage();
        if (u.budgeted() < best) {
            best          = u.budgeted();
            best_u        = u;
            best_hop      = impl.engine->chunk_nsamps();
            best_path     = impl.engine->search_path();
            best_selected = impl.engine->selected_path();
            best_bsb      = impl.engine->beam_state_bytes();
        }
        if (impl.engine->chunk_nsamps() >= cur_hop) {
            break;
        }
    }
    return {.usage            = best_u,
            .chunk_nsamps     = best_hop,
            .search_path      = std::move(best_path),
            .selected_path    = std::move(best_selected),
            .search_latency   = impl.latency,
            .max_memory_bytes = best,
            .beam_state_bytes = best_bsb,
            .beam_swap_slots_bytes =
                exec.backend != Backend::kCPU ? 2 * best_bsb : SizeType{0}};
}
FDMTFFTBoxcar::~FDMTFFTBoxcar()                                   = default;
FDMTFFTBoxcar::FDMTFFTBoxcar(FDMTFFTBoxcar&&) noexcept            = default;
FDMTFFTBoxcar& FDMTFFTBoxcar::operator=(FDMTFFTBoxcar&&) noexcept = default;
CandidateResultView FDMTFFTBoxcar::execute(std::span<const float> waterfall) {
    m_impl->beam_latch.enter_legacy("FDMTFFTBoxcar::execute");
    m_impl->drain_state.check_open("FDMTFFTBoxcar::execute");
    m_impl->check_input(false, "FDMTFFTBoxcar::execute");
    return m_impl->engine->execute(waterfall);
}
CandidateDeviceResultView
FDMTFFTBoxcar::execute(DeviceSpan<const float> waterfall, Stream stream) {
    m_impl->beam_latch.enter_legacy("FDMTFFTBoxcar::execute");
    m_impl->drain_state.check_open("FDMTFFTBoxcar::execute");
    m_impl->check_input(false, "FDMTFFTBoxcar::execute");
    detail::check_device(waterfall.device, backend(), device(),
                         "FDMTFFTBoxcar::execute");
    return m_impl->engine->execute(waterfall, stream);
}
CandidateResultView FDMTFFTBoxcar::execute(std::span<const uint8_t> waterfall) {
    m_impl->beam_latch.enter_legacy("FDMTFFTBoxcar::execute");
    m_impl->drain_state.check_open("FDMTFFTBoxcar::execute");
    m_impl->check_input(true, "FDMTFFTBoxcar::execute");
    return m_impl->run_packed_host(waterfall);
}
CandidateDeviceResultView
FDMTFFTBoxcar::execute(DeviceSpan<const uint8_t> waterfall, Stream stream) {
    m_impl->beam_latch.enter_legacy("FDMTFFTBoxcar::execute");
    m_impl->drain_state.check_open("FDMTFFTBoxcar::execute");
    m_impl->check_input(true, "FDMTFFTBoxcar::execute");
    detail::check_device(waterfall.device, backend(), device(),
                         "FDMTFFTBoxcar::execute");
    return m_impl->run_packed_device(waterfall, stream);
}
CandidateResultView FDMTFFTBoxcar::flush() {
    m_impl->beam_latch.enter_legacy("FDMTFFTBoxcar::flush");
    m_impl->drain_state.check_open("FDMTFFTBoxcar::flush");
    return m_impl->engine->flush();
}
CandidateDeviceResultView FDMTFFTBoxcar::flush_device(Stream stream) {
    m_impl->beam_latch.enter_legacy("FDMTFFTBoxcar::flush_device");
    m_impl->drain_state.check_open("FDMTFFTBoxcar::flush_device");
    m_impl->check_stream(stream);
    return m_impl->engine->flush_device(stream);
}
CandidateResultView FDMTFFTBoxcar::copy_result(Stream stream) {
    m_impl->check_stream(stream);
    return m_impl->engine->copy_result(stream);
}
void FDMTFFTBoxcar::reset_history(Stream stream) {
    m_impl->check_stream(stream);
    m_impl->engine->reset_history(stream);
    m_impl->drain_state.reset();
    m_impl->beam_latch.reset();
}
CandidateResultView FDMTFFTBoxcar::drain() {
    m_impl->beam_latch.enter_legacy("FDMTFFTBoxcar::drain");
    return detail::drain_stream(*m_impl->engine, m_impl->plan, m_impl->beams,
                                m_impl->search_config, get_search_plans(),
                                m_impl->latency, m_impl->drain_state);
}
// The tail's samples from n_tail on read as zero (the FFT engine's valid
// sample count, or the packed unpack), so the fractional delays see zero
// signal after the stream's last sample, as drain()'s padding.
CandidateResultView FDMTFFTBoxcar::drain(std::span<const float> tail,
                                         SizeType n_tail) {
    auto& impl = *m_impl;
    impl.beam_latch.enter_legacy("FDMTFFTBoxcar::drain");
    impl.drain_state.check_open("FDMTFFTBoxcar::drain");
    impl.check_input(false, "FDMTFFTBoxcar::drain");
    impl.check_tail(n_tail);
    return detail::drain_stream(*impl.engine, impl.plan, impl.beams,
                                impl.search_config, get_search_plans(),
                                impl.latency, impl.drain_state, n_tail,
                                [&] { return impl.engine->execute(tail); });
}
CandidateResultView FDMTFFTBoxcar::drain(std::span<const uint8_t> tail,
                                         SizeType n_tail) {
    auto& impl = *m_impl;
    impl.beam_latch.enter_legacy("FDMTFFTBoxcar::drain");
    impl.drain_state.check_open("FDMTFFTBoxcar::drain");
    impl.check_input(true, "FDMTFFTBoxcar::drain");
    impl.check_tail(n_tail);
    return detail::drain_stream(*impl.engine, impl.plan, impl.beams,
                                impl.search_config, get_search_plans(),
                                impl.latency, impl.drain_state, n_tail,
                                [&] { return impl.run_packed_host(tail); });
}
CandidateResultView FDMTFFTBoxcar::drain(DeviceSpan<const float> tail,
                                         SizeType n_tail,
                                         Stream stream) {
    auto& impl = *m_impl;
    impl.beam_latch.enter_legacy("FDMTFFTBoxcar::drain");
    impl.drain_state.check_open("FDMTFFTBoxcar::drain");
    impl.check_input(false, "FDMTFFTBoxcar::drain");
    impl.check_tail(n_tail);
    detail::check_device(tail.device, backend(), device(),
                         "FDMTFFTBoxcar::drain");
    return detail::drain_stream(
        *impl.engine, impl.plan, impl.beams, impl.search_config,
        get_search_plans(), impl.latency, impl.drain_state, n_tail, [&] {
            static_cast<void>(impl.engine->execute(tail, stream));
            return impl.engine->copy_result(stream);
        });
}
CandidateResultView FDMTFFTBoxcar::drain(DeviceSpan<const uint8_t> tail,
                                         SizeType n_tail,
                                         Stream stream) {
    auto& impl = *m_impl;
    impl.beam_latch.enter_legacy("FDMTFFTBoxcar::drain");
    impl.drain_state.check_open("FDMTFFTBoxcar::drain");
    impl.check_input(true, "FDMTFFTBoxcar::drain");
    impl.check_tail(n_tail);
    detail::check_device(tail.device, backend(), device(),
                         "FDMTFFTBoxcar::drain");
    return detail::drain_stream(
        *impl.engine, impl.plan, impl.beams, impl.search_config,
        get_search_plans(), impl.latency, impl.drain_state, n_tail, [&] {
            static_cast<void>(impl.run_packed_device(tail, stream));
            return impl.engine->copy_result(stream);
        });
}
uint64_t FDMTFFTBoxcar::get_searched_nsamps() const noexcept {
    return detail::searched_nsamps(*m_impl->engine, m_impl->drain_state,
                                   m_impl->latency);
}
uint64_t FDMTFFTBoxcar::get_candidate_frontier() const noexcept {
    // New excursions begin at endpoints not yet searched by every row;
    // candidates report them less the plan's level-0 causal delay.
    const uint64_t raw =
        std::min(get_searched_nsamps(), m_impl->engine->open_begin_min());
    const uint64_t lag = get_plan().get_level0_causal_delay();
    return raw > lag ? raw - lag : 0;
}
const plans::FDMTPlan& FDMTFFTBoxcar::get_plan() const noexcept {
    return m_impl->plan;
}
const BoxcarConfig& FDMTFFTBoxcar::get_config() const noexcept {
    return m_impl->config;
}
std::span<const plans::BoxcarPlanePlan>
FDMTFFTBoxcar::get_search_plans() const noexcept {
    return m_impl->planes;
}
SizeType FDMTFFTBoxcar::get_nbeams() const noexcept { return m_impl->beams; }
SizeType FDMTFFTBoxcar::get_chunk_nsamps() const noexcept {
    return m_impl->engine->chunk_nsamps();
}
SizeType FDMTFFTBoxcar::get_max_memory_bytes() const noexcept {
    return m_impl->max_memory;
}
std::string FDMTFFTBoxcar::selected_path() const {
    return m_impl->engine->selected_path();
}
bool FDMTFFTBoxcar::fractional_delays() const noexcept { return m_impl->frac; }
SizeType FDMTFFTBoxcar::get_output_latency() const noexcept {
    return m_impl->latency;
}
uint64_t FDMTFFTBoxcar::get_search_latency() const noexcept {
    return m_impl->latency;
}
Backend FDMTFFTBoxcar::backend() const noexcept { return m_impl->exec.backend; }
int FDMTFFTBoxcar::device() const noexcept {
    return backend() == Backend::kCPU ? -1 : m_impl->exec.device;
}
int FDMTFFTBoxcar::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->exec.nthreads) : 1;
}
FDMTBoxcarMemoryUsage FDMTFFTBoxcar::get_memory_usage() const noexcept {
    return m_impl->usage();
}
std::string FDMTFFTBoxcar::summary() const {
    const auto mem = get_memory_usage();
    const auto mib = [](SizeType b) {
        return static_cast<double>(b) / 1048576.0;
    };
    return fmt::format(
        "{}*** FDMTFFTBoxcar ({}) ***\n"
        "{}, {} beams, {} widths, {} delays, segment {}, latency {}, {} input\n"
        "Path: {}\n"
        "Allocated {:.2f} MiB (budgeted {:.2f} MiB, budget {}); no DM-time "
        "output\n",
        get_plan().summary(), to_string(backend()),
        backend() == Backend::kCPU ? fmt::format("{} threads", nthreads())
                                   : fmt::format("device {}", device()),
        get_nbeams(), m_impl->planes.front().widths.size(),
        fractional_delays() ? "fractional" : "integer", get_chunk_nsamps(),
        get_output_latency(),
        m_impl->packed()
            ? fmt::format("packed {}-bit", m_impl->config.input_nbits)
            : std::string("float32"),
        selected_path(), mib(mem.total()), mib(mem.budgeted()),
        m_impl->max_memory == 0
            ? std::string("unlimited")
            : fmt::format("{:.1f} MiB", mib(m_impl->max_memory)));
}

SizeType FDMTFFTBoxcar::beam_state_bytes() const noexcept {
    return m_impl->engine->beam_state_bytes();
}

BeamState
FDMTFFTBoxcar::create_beam_state(std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_state");
    const auto st =
        detail::resolve_beam_storage(storage, backend(), "FDMTFFTBoxcar");
    return detail::create_beam_state_impl(
        detail::BeamEngineKind::kFDMTFFTBoxcar, m_impl->beam_layout_id(),
        m_impl->engine->beam_state_bytes(),
        m_impl->engine->default_beam_scalars(), {}, st, device(),
        "FDMTFFTBoxcar");
}

std::vector<BeamState>
FDMTFFTBoxcar::create_beam_states(SizeType n,
                                  std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_states");
    const auto st =
        detail::resolve_beam_storage(storage, backend(), "FDMTFFTBoxcar");
    std::vector<BeamState> out;
    out.reserve(n);
    const auto lid   = m_impl->beam_layout_id();
    const auto bytes = m_impl->engine->beam_state_bytes();
    const auto sc    = m_impl->engine->default_beam_scalars();
    for (SizeType i = 0; i < n; ++i) {
        out.push_back(detail::create_beam_state_impl(
            detail::BeamEngineKind::kFDMTFFTBoxcar, lid, bytes, sc, {}, st,
            device(), "FDMTFFTBoxcar"));
    }
    return out;
}

BeamState
FDMTFFTBoxcar::load_beam_state(std::span<const std::byte> data,
                               std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("load_beam_state");
    const auto st =
        detail::resolve_beam_storage(storage, backend(), "FDMTFFTBoxcar");
    auto state = detail::load_beam_state_impl(
        data, detail::BeamEngineKind::kFDMTFFTBoxcar, m_impl->beam_layout_id(),
        m_impl->engine->beam_state_bytes(), st, device(), "FDMTFFTBoxcar");
    m_impl->engine->validate_beam_scalars(
        detail::BeamStateAccess::get(state)->scalars);
    return state;
}

void FDMTFFTBoxcar::reset_history(BeamState& state) {
    m_impl->require_single_beam("reset_history");
    detail::reset_beam_state_impl(
        state, m_impl->beam_layout_id(), m_impl->engine->default_beam_scalars(),
        {}, device(), backend() != Backend::kCPU, "FDMTFFTBoxcar");
}

CandidateResultView FDMTFFTBoxcar::execute(std::span<const float> waterfall,
                                           BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall, std::span<BeamState* const>(&ptr, 1));
    return *state.result();
}

CandidateResultView FDMTFFTBoxcar::execute(DeviceSpan<const float> waterfall,
                                           BeamState& state,
                                           Stream stream) {
    BeamState* ptr = &state;
    execute_batch(waterfall, std::span<BeamState* const>(&ptr, 1), stream);
    return *state.result();
}

CandidateResultView FDMTFFTBoxcar::execute(std::span<const uint8_t> waterfall,
                                           BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall, std::span<BeamState* const>(&ptr, 1));
    return *state.result();
}

CandidateResultView FDMTFFTBoxcar::execute(DeviceSpan<const uint8_t> waterfall,
                                           BeamState& state,
                                           Stream stream) {
    BeamState* ptr = &state;
    execute_batch(waterfall, std::span<BeamState* const>(&ptr, 1), stream);
    return *state.result();
}

void FDMTFFTBoxcar::execute_batch(std::span<const float> waterfalls,
                                  std::span<BeamState* const> states) {
    m_impl->check_input(false, "FDMTFFTBoxcar::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType beam_in =
        m_impl->plan.get_nchans() * m_impl->plan.get_nsamps();
    if (waterfalls.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFTBoxcar::execute_batch: expected {} waterfall floats, got "
            "{}",
            n * beam_in, waterfalls.size()));
    }
    m_impl->run_beam_batch(
        states, m_impl->engine->beam_host_stream(), /*is_drain=*/false,
        "execute_batch", [&](SizeType i, Stream /*s*/) {
            const auto view = m_impl->engine->execute(
                waterfalls.subspan(i * beam_in, beam_in));
            detail::BeamStateAccess::get(*states[i])->set_result(view);
        });
}

void FDMTFFTBoxcar::execute_batch(DeviceSpan<const float> waterfalls,
                                  std::span<BeamState* const> states,
                                  Stream stream) {
    m_impl->check_input(false, "FDMTFFTBoxcar::execute_batch");
    detail::check_device(waterfalls.device, backend(), device(),
                         "FDMTFFTBoxcar::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n = states.size();
    const SizeType beam_in =
        m_impl->plan.get_nchans() * m_impl->plan.get_nsamps();
    if (waterfalls.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFTBoxcar::execute_batch: expected {} device waterfall "
            "floats, got {}",
            n * beam_in, waterfalls.size()));
    }
    m_impl->run_beam_batch(
        states, stream, /*is_drain=*/false, "execute_batch",
        [&](SizeType i, Stream s) {
            const auto wf = waterfalls.subspan(i * beam_in, beam_in);
            static_cast<void>(m_impl->engine->execute(wf, s));
            const auto view = m_impl->engine->copy_result(s);
            detail::BeamStateAccess::get(*states[i])->set_result(view);
        });
}

void FDMTFFTBoxcar::execute_batch(std::span<const uint8_t> waterfalls,
                                  std::span<BeamState* const> states) {
    m_impl->check_input(true, "FDMTFFTBoxcar::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType rbytes = bit_pack_utils::packed_row_bytes(
        m_impl->plan.get_nsamps(), m_impl->config.input_nbits);
    const SizeType beam_in = m_impl->plan.get_nchans() * rbytes;
    if (waterfalls.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFTBoxcar::execute_batch: expected {} packed bytes, got {}",
            n * beam_in, waterfalls.size()));
    }
    m_impl->run_beam_batch(
        states, m_impl->engine->beam_host_stream(), /*is_drain=*/false,
        "execute_batch", [&](SizeType i, Stream /*s*/) {
            const auto view = m_impl->run_packed_host(
                waterfalls.subspan(i * beam_in, beam_in));
            detail::BeamStateAccess::get(*states[i])->set_result(view);
        });
}

void FDMTFFTBoxcar::execute_batch(DeviceSpan<const uint8_t> waterfalls,
                                  std::span<BeamState* const> states,
                                  Stream stream) {
    m_impl->check_input(true, "FDMTFFTBoxcar::execute_batch");
    detail::check_device(waterfalls.device, backend(), device(),
                         "FDMTFFTBoxcar::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType rbytes = bit_pack_utils::packed_row_bytes(
        m_impl->plan.get_nsamps(), m_impl->config.input_nbits);
    const SizeType beam_in = m_impl->plan.get_nchans() * rbytes;
    if (waterfalls.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "FDMTFFTBoxcar::execute_batch: expected {} device packed bytes, "
            "got {}",
            n * beam_in, waterfalls.size()));
    }
    m_impl->run_beam_batch(
        states, stream, /*is_drain=*/false, "execute_batch",
        [&](SizeType i, Stream s) {
            const auto wf = waterfalls.subspan(i * beam_in, beam_in);
            static_cast<void>(m_impl->run_packed_device(wf, s));
            const auto view = m_impl->engine->copy_result(s);
            detail::BeamStateAccess::get(*states[i])->set_result(view);
        });
}

CandidateResultView FDMTFFTBoxcar::flush(BeamState& state) {
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1),
        m_impl->engine->beam_host_stream(), /*is_drain=*/false, "flush",
        [&](SizeType /*i*/, Stream /*s*/) {
            const auto view = m_impl->engine->flush();
            detail::BeamStateAccess::get(state)->set_result(view);
        });
    return *state.result();
}

CandidateResultView FDMTFFTBoxcar::drain(BeamState& state) {
    BeamState* ptr = &state;
    m_impl->run_beam_batch(
        std::span<BeamState* const>(&ptr, 1),
        m_impl->engine->beam_host_stream(), /*is_drain=*/true, "drain",
        [&](SizeType /*i*/, Stream /*s*/) {
            m_impl->drain_state.reset();
            const auto view = detail::drain_stream(
                *m_impl->engine, m_impl->plan, m_impl->beams,
                m_impl->search_config, get_search_plans(), m_impl->latency,
                m_impl->drain_state);
            detail::BeamStateAccess::get(state)->set_result(view);
        });
    return *state.result();
}

CandidateResultView FDMTFFTBoxcar::drain(std::span<const float> tail,
                                         SizeType n_tail,
                                         BeamState& state) {
    return m_impl->drain_beam_impl(
        false, n_tail, state, m_impl->engine->beam_host_stream(),
        [&](Stream) { return m_impl->engine->execute(tail); });
}

CandidateResultView FDMTFFTBoxcar::drain(std::span<const uint8_t> tail,
                                         SizeType n_tail,
                                         BeamState& state) {
    return m_impl->drain_beam_impl(
        true, n_tail, state, m_impl->engine->beam_host_stream(),
        [&](Stream) { return m_impl->run_packed_host(tail); });
}

CandidateResultView FDMTFFTBoxcar::drain(DeviceSpan<const float> tail,
                                         SizeType n_tail,
                                         BeamState& state,
                                         Stream stream) {
    m_impl->check_input(false, "FDMTFFTBoxcar::drain");
    m_impl->check_tail(n_tail);
    detail::check_device(tail.device, backend(), device(),
                         "FDMTFFTBoxcar::drain");
    return m_impl->drain_beam_impl(false, n_tail, state, stream, [&](Stream s) {
        static_cast<void>(m_impl->engine->execute(tail, s));
        return m_impl->engine->copy_result(s);
    });
}

CandidateResultView FDMTFFTBoxcar::drain(DeviceSpan<const uint8_t> tail,
                                         SizeType n_tail,
                                         BeamState& state,
                                         Stream stream) {
    m_impl->check_input(true, "FDMTFFTBoxcar::drain");
    m_impl->check_tail(n_tail);
    detail::check_device(tail.device, backend(), device(),
                         "FDMTFFTBoxcar::drain");
    return m_impl->drain_beam_impl(true, n_tail, state, stream, [&](Stream s) {
        static_cast<void>(m_impl->run_packed_device(tail, s));
        return m_impl->engine->copy_result(s);
    });
}

} // namespace dmt::algorithms
