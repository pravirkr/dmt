#include <cstdint>
#include <memory>
#include <span>
#include <utility>

#include "dmt/boxcar.hpp"

namespace dmt::algorithms::detail {
namespace {

// FDMT: every selected level's rows, the root merged inside the search.
class FDMTDriver final : public BoxcarDriver {
public:
    explicit FDMTDriver(std::unique_ptr<FDMTEngine> fdmt)
        : m_fdmt(std::move(fdmt)) {}
    void search(std::span<const float> in, FDMTSearchSink& sink) override {
        m_fdmt->execute_search(in, sink);
    }
    void search(DeviceSpan<const float> in,
                FDMTSearchSink& sink,
                Stream stream) override {
        m_fdmt->execute_search(in, sink, stream);
    }
    void search(std::span<const uint8_t> in,
                SizeType nbits,
                FDMTSearchSink& sink) override {
        m_fdmt->execute_search(in, nbits, sink);
    }
    void search(DeviceSpan<const uint8_t> in,
                SizeType nbits,
                FDMTSearchSink& sink,
                Stream stream) override {
        m_fdmt->execute_search(in, nbits, sink, stream);
    }
    void reset(Stream stream) override { m_fdmt->reset_search_history(stream); }
    void allocate() override { m_fdmt->allocate(); }
    [[nodiscard]] bool stages_host_input() const noexcept override {
        return true;
    }
    bool set_search_keep(const uint8_t* keep, float fill) override {
        return m_fdmt->set_search_keep(keep, fill);
    }
    [[nodiscard]] bool search_zero_supported() const noexcept override {
        return m_fdmt->search_zero_supported();
    }
    void search_zero(FDMTSearchSink& sink) override {
        m_fdmt->execute_search_zero(sink);
    }
    void set_valid_nsamps(SizeType n_valid) noexcept override {
        m_fdmt->set_valid_nsamps(n_valid);
    }
    [[nodiscard]] FDMTMemoryUsage memory() const noexcept override {
        return m_fdmt->get_memory_usage();
    }
    [[nodiscard]] SizeType chunk_nsamps() const noexcept override {
        return m_fdmt->get_chunk_nsamps();
    }
    [[nodiscard]] SizeType fuse_levels() const noexcept override {
        return m_fdmt->get_fuse_levels();
    }
    [[nodiscard]] FDMTPath path() const noexcept override {
        return m_fdmt->path();
    }
    [[nodiscard]] std::string search_path() const override {
        return m_fdmt->search_path();
    }
    [[nodiscard]] std::string selected_path() const override {
        return m_fdmt->selected_path();
    }
    [[nodiscard]] SizeType direct_levels() const noexcept override {
        return m_fdmt->direct_levels();
    }
    [[nodiscard]] uint64_t search_latency() const noexcept override {
        return m_fdmt->search_latency();
    }
    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        return m_fdmt->beam_state_bytes();
    }
    [[nodiscard]] BeamScalars default_beam_scalars() const noexcept override {
        return m_fdmt->default_beam_scalars();
    }
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override {
        return m_fdmt->beam_state_layout_hash();
    }
    void validate_beam_scalars(const BeamScalars& sc) const override {
        m_fdmt->validate_beam_scalars(sc);
    }
    void import_beam_state(const void* src,
                           const BeamScalars& sc,
                           Stream s) override {
        m_fdmt->import_beam_state(src, sc, s);
    }
    void
    export_beam_state(void* dst, BeamScalars& sc, Stream s) const override {
        m_fdmt->export_beam_state(dst, sc, s);
    }

private:
    std::unique_ptr<FDMTEngine> m_fdmt;
};

// FDMT-FFT: the root rows of each overlap-save segment, float or fused packed
// `code - mean` input.
class FDMTFFTDriver final : public BoxcarDriver {
public:
    explicit FDMTFFTDriver(std::unique_ptr<FDMTFFTEngine> fft)
        : m_fft(std::move(fft)) {}
    void search(std::span<const float> in, FDMTSearchSink& sink) override {
        m_fft->execute_search(in, sink);
    }
    void search(DeviceSpan<const float> in,
                FDMTSearchSink& sink,
                Stream stream) override {
        m_fft->execute_search(in, sink, stream);
    }
    void search(std::span<const uint8_t> in,
                SizeType nbits,
                FDMTSearchSink& sink) override {
        m_fft->execute_search(in, nbits, sink);
    }
    void search(DeviceSpan<const uint8_t> in,
                SizeType nbits,
                FDMTSearchSink& sink,
                Stream stream) override {
        m_fft->execute_search(in, nbits, sink, stream);
    }
    void reset(Stream stream) override { m_fft->reset_search_history(stream); }
    void allocate() override { m_fft->allocate(); }
    [[nodiscard]] bool stages_host_input() const noexcept override {
        return m_fft->stages_host_input();
    }
    [[nodiscard]] SizeType host_staging_bytes() const noexcept override {
        return m_fft->host_staging_bytes();
    }
    [[nodiscard]] bool packed_float_search() const noexcept override {
        return m_fft->search_nbits() != 32;
    }
    [[nodiscard]] SizeType search_nbits() const noexcept override {
        return m_fft->search_nbits();
    }
    [[nodiscard]] bool search_zero_supported() const noexcept override {
        return m_fft->search_zero_supported();
    }
    void search_zero(FDMTSearchSink& sink) override {
        m_fft->execute_search_zero(sink);
    }
    void set_valid_nsamps(SizeType n_valid) noexcept override {
        m_fft->set_valid_nsamps(n_valid);
    }
    [[nodiscard]] FDMTMemoryUsage memory() const noexcept override {
        return m_fft->memory_usage();
    }
    [[nodiscard]] SizeType chunk_nsamps() const noexcept override {
        return m_fft->segment_nsamps();
    }
    [[nodiscard]] SizeType fuse_levels() const noexcept override { return 0; }
    [[nodiscard]] std::string search_path() const override {
        return m_fft->selected_path();
    }
    [[nodiscard]] std::string selected_path() const override {
        return m_fft->selected_path();
    }
    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        return m_fft->beam_state_bytes();
    }
    [[nodiscard]] BeamScalars default_beam_scalars() const noexcept override {
        return m_fft->default_beam_scalars();
    }
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override {
        return m_fft->beam_state_layout_hash();
    }
    void validate_beam_scalars(const BeamScalars& sc) const override {
        m_fft->validate_beam_scalars(sc);
    }
    void import_beam_state(const void* src,
                           const BeamScalars& sc,
                           Stream s) override {
        m_fft->import_beam_state(src, sc, s);
    }
    void
    export_beam_state(void* dst, BeamScalars& sc, Stream s) const override {
        m_fft->export_beam_state(dst, sc, s);
    }

private:
    std::unique_ptr<FDMTFFTEngine> m_fft;
};

} // namespace

namespace {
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

} // namespace dmt::algorithms::detail
