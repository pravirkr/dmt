#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lib/internal/boxcar.hpp"

namespace dmt::algorithms::detail {
namespace {

// The calls both transforms take the same way.
template <class EngineT> class EngineDriver : public BoxcarDriver {
public:
    void search(std::span<const float> in, FDMTSearchSink& sink) override {
        m_engine->execute_search(in, sink);
    }
    void search(DeviceSpan<const float> in,
                FDMTSearchSink& sink,
                Stream stream) override {
        m_engine->execute_search(in, sink, stream);
    }
    void search(std::span<const uint8_t> in,
                SizeType nbits,
                FDMTSearchSink& sink) override {
        m_engine->execute_search(in, nbits, sink);
    }
    void search(DeviceSpan<const uint8_t> in,
                SizeType nbits,
                FDMTSearchSink& sink,
                Stream stream) override {
        m_engine->execute_search(in, nbits, sink, stream);
    }
    void reset(Stream stream) override {
        m_engine->reset_search_history(stream);
    }
    void allocate() override { m_engine->allocate(); }
    [[nodiscard]] bool search_zero_supported() const noexcept override {
        return m_engine->search_zero_supported();
    }
    void search_zero(FDMTSearchSink& sink) override {
        m_engine->execute_search_zero(sink);
    }
    void set_valid_nsamps(SizeType n_valid) noexcept override {
        m_engine->set_valid_nsamps(n_valid);
    }
    [[nodiscard]] std::string selected_path() const override {
        return m_engine->selected_path();
    }
    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        return m_engine->beam_state_bytes();
    }
    [[nodiscard]] BeamScalars default_beam_scalars() const noexcept override {
        return m_engine->default_beam_scalars();
    }
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override {
        return m_engine->beam_state_layout_hash();
    }
    void validate_beam_scalars(const BeamScalars& sc) const override {
        m_engine->validate_beam_scalars(sc);
    }
    void import_beam_state(const void* src,
                           const BeamScalars& sc,
                           Stream s) override {
        m_engine->import_beam_state(src, sc, s);
    }
    void
    export_beam_state(void* dst, BeamScalars& sc, Stream s) const override {
        m_engine->export_beam_state(dst, sc, s);
    }

protected:
    explicit EngineDriver(std::unique_ptr<EngineT> engine)
        : m_engine(std::move(engine)) {}
    std::unique_ptr<EngineT> m_engine;
};

// FDMT: every selected level's rows, the root merged inside the search.
class FDMTDriver final : public EngineDriver<FDMTEngine> {
public:
    explicit FDMTDriver(std::unique_ptr<FDMTEngine> fdmt)
        : EngineDriver(std::move(fdmt)) {}
    [[nodiscard]] bool stages_host_input() const noexcept override {
        return true;
    }
    bool set_search_keep(const uint8_t* keep, float fill) override {
        return m_engine->set_search_keep(keep, fill);
    }
    [[nodiscard]] FDMTMemoryUsage memory() const noexcept override {
        return m_engine->get_memory_usage();
    }
    [[nodiscard]] SizeType chunk_nsamps() const noexcept override {
        return m_engine->get_chunk_nsamps();
    }
    [[nodiscard]] SizeType fuse_levels() const noexcept override {
        return m_engine->get_fuse_levels();
    }
    [[nodiscard]] FDMTPath path() const noexcept override {
        return m_engine->path();
    }
    [[nodiscard]] std::string search_path() const override {
        return m_engine->search_path();
    }
    [[nodiscard]] SizeType direct_levels() const noexcept override {
        return m_engine->direct_levels();
    }
    [[nodiscard]] uint64_t search_latency() const noexcept override {
        return m_engine->search_latency();
    }
};

// FDMT-FFT: the root rows of each overlap-save segment, float or fused packed
// `code - mean` input.
class FDMTFFTDriver final : public EngineDriver<FDMTFFTEngine> {
public:
    explicit FDMTFFTDriver(std::unique_ptr<FDMTFFTEngine> fft)
        : EngineDriver(std::move(fft)) {}
    [[nodiscard]] bool stages_host_input() const noexcept override {
        return m_engine->stages_host_input();
    }
    [[nodiscard]] SizeType host_staging_bytes() const noexcept override {
        return m_engine->host_staging_bytes();
    }
    [[nodiscard]] bool packed_float_search() const noexcept override {
        return m_engine->search_nbits() != 32;
    }
    [[nodiscard]] SizeType search_nbits() const noexcept override {
        return m_engine->search_nbits();
    }
    [[nodiscard]] FDMTMemoryUsage memory() const noexcept override {
        return m_engine->memory_usage();
    }
    [[nodiscard]] SizeType chunk_nsamps() const noexcept override {
        return m_engine->segment_nsamps();
    }
    [[nodiscard]] SizeType fuse_levels() const noexcept override { return 0; }
    [[nodiscard]] std::string search_path() const override {
        return m_engine->selected_path();
    }
};

std::unique_ptr<BoxcarDriver> wrapped(std::unique_ptr<BoxcarDriver> driver) {
    return g_boxcar_driver_wrap != nullptr
               ? g_boxcar_driver_wrap(std::move(driver))
               : std::move(driver);
}

} // namespace

std::unique_ptr<BoxcarDriver>
make_boxcar_driver(std::unique_ptr<FDMTEngine> fdmt) {
    return wrapped(std::make_unique<FDMTDriver>(std::move(fdmt)));
}

std::unique_ptr<BoxcarDriver>
make_boxcar_driver(std::unique_ptr<FDMTFFTEngine> fft) {
    return wrapped(std::make_unique<FDMTFFTDriver>(std::move(fft)));
}

FDMTEngineAttempt try_make_fdmt(std::string_view who,
                                const plans::FDMTPlan& plan,
                                const FDMTEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return try_make_fdmt_cpu(plan, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == kGPUBackend) {
        return try_make_fdmt_gpu(plan, cfg);
    }
#endif
    throw_unavailable(who, cfg.exec.backend);
}

std::unique_ptr<FDMTFFTEngine> make_fdmt_fft(std::string_view who,
                                             const plans::FDMTPlan& plan,
                                             const FDMTFFTEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return make_fdmt_fft_cpu(plan, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == kGPUBackend) {
        return make_fdmt_fft_gpu(plan, cfg);
    }
#endif
    throw_unavailable(who, cfg.exec.backend);
}

std::unique_ptr<FDMTBoxcarEngine>
make_fdmt_boxcar(std::string_view who,
                 const plans::FDMTPlan& plan,
                 const BoxcarConfig& config,
                 const std::vector<plans::BoxcarPlanePlan>& planes,
                 const FDMTEngineConfig& cfg,
                 std::unique_ptr<BoxcarDriver> driver,
                 std::vector<std::pair<SizeType, SizeType>> kill_runs) {
    if (cfg.exec.backend == Backend::kCPU) {
        return make_fdmt_boxcar_cpu(plan, config, planes, cfg,
                                    std::move(driver), std::move(kill_runs));
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == kGPUBackend) {
        return make_fdmt_boxcar_gpu(plan, config, planes, cfg,
                                    std::move(driver), std::move(kill_runs));
    }
#endif
    throw_unavailable(who, cfg.exec.backend);
}

} // namespace dmt::algorithms::detail
