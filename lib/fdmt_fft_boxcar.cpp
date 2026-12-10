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
          beams(beams) {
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
        const auto geom =
            fdmt_fft::make_geometry(this->plan, FDMTMode::kValid, frac, smear);
        latency                = geom.latency;
        const uint64_t integer = this->plan.get_fft_support();
        const uint64_t extra   = std::max<uint64_t>(
            geom.guard, geom.support > integer ? geom.support - integer : 0);
        // Packed input is searched as float rows of code - input_mean.
        planes = detail::make_boxcar_plans(this->plan, search_config, smear,
                                           kill, extra);
        const SizeType block =
            beams * this->plan.get_nchans() * this->plan.get_nsamps();
        detail::FDMTFFTEngineConfig fft_cfg{
            .use_box_smearing  = smear,
            .mode              = FDMTMode::kValid,
            .nbeams            = beams,
            .exec              = exec,
            .fractional_delays = frac,
            .kill_mask         = std::vector<uint8_t>(kill.begin(), kill.end()),
            .search            = true,
            // Candidates are sized, not allocated: only the chosen one is.
            .defer_allocation = true,
        };
        engine = make_engine(fft_cfg);
        // Packed blocks are unpacked into a float block: on a GPU the
        // engine's own (its host-input staging), with a device copy of a
        // packed host block; on the CPU `unpacked`.
        if (packed()) {
            if (exec.backend == Backend::kCPU) {
                stage_bytes = block * sizeof(float);
            }
#ifdef DMT_ENABLE_GPU
            if (exec.backend == detail::kGPUBackend) {
                if (!engine->has_float_staging()) {
                    throw std::logic_error(
                        "FDMTFFTBoxcar: the GPU search has no float block");
                }
                stager = detail::make_packed_float_block_gpu(
                    beams * this->plan.get_nchans(), this->plan.get_nsamps(),
                    config.input_nbits, config.input_mean, exec.device,
                    /*defer=*/true);
                stage_bytes = stager->bytes();
            }
#endif
        }
        // Budget: shorten the overlap-save segments (halving the transform
        // length) while the instance is over it. The boxcar buffers do not
        // depend on the segment, so fail at once when they alone are over.
        const auto used = engine->memory_usage();
        // Budgeted bytes only: on a GPU the host result storage
        // (max_candidates) is reported, not budgeted.
        const SizeType host_cands =
            exec.backend == Backend::kCPU
                ? SizeType{0}
                : config.max_candidates * sizeof(RawCandidate);
        if (const SizeType fixed =
                used.peaks + used.candidates - host_cands + stage_bytes;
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
        fdmt_fft::fit_segments(
            geom, FDMTMode::kValid, max_memory, "FDMTFFTBoxcar",
            fft_cfg.max_segment,
            [&] {
                engine.reset();
                engine = make_engine(fft_cfg);
            },
            [&] { return engine->memory_usage().budgeted() + stage_bytes; },
            [&] { return engine->chunk_nsamps(); });
        if (!estimate_only) {
            engine->allocate(stager ? stage_bytes : 0);
            if (stager) {
                stager->allocate();
            } else if (packed()) {
                unpacked.resize(block);
            }
        }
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
    // CPU: a packed host block as float rows of code - mean in `unpacked`;
    // samples from n_valid on read zero.
    std::span<const float> unpack_host(std::span<const uint8_t> packed_block,
                                       SizeType n_valid) {
        const SizeType nsamps = plan.get_nsamps();
        const SizeType rows   = beams * plan.get_nchans();
        const SizeType row_bytes =
            bit_pack_utils::packed_row_bytes(nsamps, config.input_nbits);
        if (packed_block.size() != rows * row_bytes) {
            throw std::invalid_argument(
                fmt::format("FDMTFFTBoxcar: expected {} packed bytes, got {}",
                            rows * row_bytes, packed_block.size()));
        }
        const SizeType keep = std::min(n_valid, nsamps);
        const float mean    = config.input_mean;
        const auto nbits    = config.input_nbits;
        const auto n        = static_cast<std::int64_t>(rows);
#pragma omp parallel for num_threads(std::max(1, exec.nthreads))               \
    schedule(static)
        for (std::int64_t r = 0; r < n; ++r) {
            float* out = unpacked.data() + (static_cast<SizeType>(r) * nsamps);
            bit_pack_utils::unpack_row(
                packed_block.data() + (static_cast<SizeType>(r) * row_bytes),
                nbits, nsamps, out);
            for (SizeType t = 0; t < keep; ++t) {
                out[t] -= mean;
            }
            std::fill(out + keep, out + nsamps, 0.0F);
        }
        return unpacked;
    }
    // A packed host block: searched as float rows (host results).
    CandidateResultView run_packed_host(std::span<const uint8_t> packed_block,
                                        SizeType n_valid) {
        if (stager) {
            const auto rows =
                stager->upload(packed_block, n_valid, engine->float_staging());
            static_cast<void>(engine->execute(rows, Stream{}));
            stager->release(Stream{});
            return engine->copy_result(Stream{});
        }
        return engine->execute(unpack_host(packed_block, n_valid));
    }
    // A packed device block (GPU): the device result of its search.
    // Not const: it runs the engine and the stager (owned through pointers).
    // NOLINTNEXTLINE(readability-make-member-function-const)
    CandidateDeviceResultView run_packed_device(
        DeviceSpan<const uint8_t> packed_block, SizeType n_valid, Stream s) {
        if (!stager) {
            throw std::invalid_argument(
                "FDMTFFTBoxcar: device memory needs a GPU backend");
        }
        const auto rows =
            stager->unpack(packed_block, n_valid, engine->float_staging(), s);
        const auto result = engine->execute(rows, s);
        stager->release(s);
        return result;
    }
    [[nodiscard]] FDMTBoxcarMemoryUsage usage() const noexcept {
        auto u = engine->memory_usage();
        u.staging += stage_bytes;
        return u;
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
    SizeType latency = 0;
    std::vector<plans::BoxcarPlanePlan> planes;
    std::unique_ptr<detail::FDMTBoxcarEngine> engine;
    detail::DrainState drain_state;
    /// Packed input, budgeted: a float block (CPU) or a device copy of a
    /// packed host block (GPU, unpacked into the engine's float block).
    SizeType stage_bytes = 0;
    std::vector<float> unpacked;
    std::unique_ptr<detail::PackedFloatBlock> stager;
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
    return {.usage            = impl.usage(),
            .chunk_nsamps     = impl.engine->chunk_nsamps(),
            .search_path      = impl.engine->search_path(),
            .search_latency   = impl.latency,
            .max_memory_bytes = max_memory_bytes};
}
FDMTBoxcarMemoryEstimate
FDMTFFTBoxcar::estimate_minimum_memory(const plans::FDMTPlan& plan,
                                       BoxcarConfig config,
                                       bool use_box_smearing,
                                       Exec exec,
                                       SizeType nbeams,
                                       bool fractional_delays,
                                       std::span<const uint8_t> kill_mask) {
    // Walk the constructor's segment halving: each budget one byte under
    // the last configuration's builds the next shorter one, until none
    // fits. The smallest budget that builds is the least of them.
    const auto estimate = [&](SizeType budget) {
        return estimate_memory(plan, config, use_box_smearing, exec, nbeams,
                               fractional_delays, budget, kill_mask);
    };
    auto e        = estimate(0);
    SizeType best = e.usage.budgeted();
    for (;;) {
        if (e.usage.budgeted() <= 1) {
            break;
        }
        try {
            e = estimate(e.usage.budgeted() - 1);
        } catch (const MemoryBudgetError&) {
            break;
        }
        best = std::min(best, e.usage.budgeted());
    }
    return estimate(best);
}
FDMTFFTBoxcar::~FDMTFFTBoxcar()                                   = default;
FDMTFFTBoxcar::FDMTFFTBoxcar(FDMTFFTBoxcar&&) noexcept            = default;
FDMTFFTBoxcar& FDMTFFTBoxcar::operator=(FDMTFFTBoxcar&&) noexcept = default;
CandidateResultView FDMTFFTBoxcar::execute(std::span<const float> waterfall) {
    m_impl->drain_state.check_open("FDMTFFTBoxcar::execute");
    m_impl->check_input(false, "FDMTFFTBoxcar::execute");
    return m_impl->engine->execute(waterfall);
}
CandidateDeviceResultView
FDMTFFTBoxcar::execute(DeviceSpan<const float> waterfall, Stream stream) {
    m_impl->drain_state.check_open("FDMTFFTBoxcar::execute");
    m_impl->check_input(false, "FDMTFFTBoxcar::execute");
    detail::check_device(waterfall.device, backend(), device(),
                         "FDMTFFTBoxcar::execute");
    return m_impl->engine->execute(waterfall, stream);
}
CandidateResultView FDMTFFTBoxcar::execute(std::span<const uint8_t> waterfall) {
    m_impl->drain_state.check_open("FDMTFFTBoxcar::execute");
    m_impl->check_input(true, "FDMTFFTBoxcar::execute");
    return m_impl->run_packed_host(waterfall,
                                   std::numeric_limits<SizeType>::max());
}
CandidateDeviceResultView
FDMTFFTBoxcar::execute(DeviceSpan<const uint8_t> waterfall, Stream stream) {
    m_impl->drain_state.check_open("FDMTFFTBoxcar::execute");
    m_impl->check_input(true, "FDMTFFTBoxcar::execute");
    detail::check_device(waterfall.device, backend(), device(),
                         "FDMTFFTBoxcar::execute");
    return m_impl->run_packed_device(
        waterfall, std::numeric_limits<SizeType>::max(), stream);
}
CandidateResultView FDMTFFTBoxcar::flush() {
    m_impl->drain_state.check_open("FDMTFFTBoxcar::flush");
    return m_impl->engine->flush();
}
CandidateDeviceResultView FDMTFFTBoxcar::flush_device(Stream stream) {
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
}
CandidateResultView FDMTFFTBoxcar::drain() {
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
    impl.drain_state.check_open("FDMTFFTBoxcar::drain");
    impl.check_input(true, "FDMTFFTBoxcar::drain");
    impl.check_tail(n_tail);
    return detail::drain_stream(
        *impl.engine, impl.plan, impl.beams, impl.search_config,
        get_search_plans(), impl.latency, impl.drain_state, n_tail,
        [&] { return impl.run_packed_host(tail, n_tail); });
}
CandidateResultView FDMTFFTBoxcar::drain(DeviceSpan<const float> tail,
                                         SizeType n_tail,
                                         Stream stream) {
    auto& impl = *m_impl;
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
    impl.drain_state.check_open("FDMTFFTBoxcar::drain");
    impl.check_input(true, "FDMTFFTBoxcar::drain");
    impl.check_tail(n_tail);
    detail::check_device(tail.device, backend(), device(),
                         "FDMTFFTBoxcar::drain");
    return detail::drain_stream(
        *impl.engine, impl.plan, impl.beams, impl.search_config,
        get_search_plans(), impl.latency, impl.drain_state, n_tail, [&] {
            static_cast<void>(impl.run_packed_device(tail, n_tail, stream));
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
    return fmt::format(
        "{}*** FDMTFFTBoxcar ({}) ***\n{} beams, {} widths, segment {}, "
        "latency {}, {} input\nAllocated {:.2f} MiB; no DM-time output\n",
        get_plan().summary(), to_string(backend()), get_nbeams(),
        m_impl->planes.front().widths.size(), get_chunk_nsamps(),
        get_output_latency(),
        m_impl->packed()
            ? fmt::format("packed {}-bit", m_impl->config.input_nbits)
            : std::string("float32"),
        static_cast<double>(get_memory_usage().total()) / 1048576.0);
}

} // namespace dmt::algorithms
