#pragma once

// FDMTBoxcarEngine::execute_driven() (internal tests, CPU and GPU): a driver
// that produces the block's rows itself (here: the FDMT driver searching a
// block set beforehand) gives the same candidates as execute() on that
// block, and a driven block at any stream sample after a reset equals the
// same block searched from a zero carry, shifted.

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/boxcar.hpp"
#include "dmt/boxcar_noise.hpp"
#include "dmt/engines.hpp"
#include "dmt/fdmt_search.hpp"

#include "fdmt_boxcar_reference.hpp"

namespace boxcar_test {

namespace driven {

using algorithms::detail::BoxcarDriver;
using algorithms::detail::FDMTBoxcarEngine;
using algorithms::detail::FDMTSearchInput;
using algorithms::detail::FDMTSearchSink;

// Adds `offset` to every chunk's first stream sample.
class OffsetSink final : public FDMTSearchSink {
public:
    OffsetSink(FDMTSearchSink& inner, uint64_t offset)
        : m_inner(inner),
          m_offset(offset) {}
    void consume(SizeType level, const FDMTSearchInput& in) override {
        FDMTSearchInput shifted = in;
        shifted.sample_begin += m_offset;
        m_inner.consume(level, shifted);
    }

private:
    FDMTSearchSink& m_inner;
    uint64_t m_offset;
};

// search_driven(): the inner driver searches `host` (or `device`, when
// set), its chunks moved by `offset` stream samples.
class Driver final : public BoxcarDriver {
public:
    explicit Driver(std::unique_ptr<BoxcarDriver> inner)
        : m_inner(std::move(inner)) {}

    using BoxcarDriver::search; // packed input: unsupported

    std::span<const float> host;
    DeviceSpan<const float> device;
    uint64_t offset = 0;
    bool throw_next = false;

    void search_driven(FDMTSearchSink& sink, Stream stream) override {
        if (throw_next) {
            throw_next = false;
            throw std::runtime_error("injected driven failure");
        }
        OffsetSink shifted(sink, offset);
        if (device.data() != nullptr) {
            m_inner->search(device, shifted, stream);
        } else {
            m_inner->search(host, shifted);
        }
    }
    void search(std::span<const float> in, FDMTSearchSink& sink) override {
        m_inner->search(in, sink);
    }
    void search(DeviceSpan<const float> in,
                FDMTSearchSink& sink,
                Stream stream) override {
        m_inner->search(in, sink, stream);
    }
    void reset(Stream stream) override { m_inner->reset(stream); }
    void allocate() override { m_inner->allocate(); }
    [[nodiscard]] bool stages_host_input() const noexcept override {
        return m_inner->stages_host_input();
    }
    bool set_search_keep(const uint8_t* keep, float fill) override {
        return m_inner->set_search_keep(keep, fill);
    }
    [[nodiscard]] algorithms::FDMTMemoryUsage memory() const noexcept override {
        return m_inner->memory();
    }
    [[nodiscard]] SizeType chunk_nsamps() const noexcept override {
        return m_inner->chunk_nsamps();
    }
    [[nodiscard]] SizeType fuse_levels() const noexcept override {
        return m_inner->fuse_levels();
    }
    [[nodiscard]] algorithms::detail::FDMTPath path() const noexcept override {
        return m_inner->path();
    }
    [[nodiscard]] std::string search_path() const override {
        return m_inner->search_path();
    }
    [[nodiscard]] uint64_t search_latency() const noexcept override {
        return m_inner->search_latency();
    }

private:
    std::unique_ptr<BoxcarDriver> m_inner;
};

// The engine keeps references to the plan and the planes: the planes live
// here, before it, and the caller's plan outlives both.
struct Engine {
    std::unique_ptr<std::vector<plans::BoxcarPlanePlan>> planes;
    std::unique_ptr<FDMTBoxcarEngine> engine;
    Driver* driver = nullptr;
};

inline plans::FDMTPlan plan() {
    return {700,     1200,   32,
            400,     0.001F, std::vector<IndexType>{0, 3, 9, 20, 41, 77, 120},
            "valid", 0};
}

inline BoxcarConfig config(PeakFindingMode mode) {
    BoxcarConfig cfg;
    cfg.max_boxcar       = 37;
    cfg.wtsp             = 1.5F;
    cfg.detect_thresh    = 2.7F;
    cfg.peak_mode        = mode;
    cfg.max_candidates   = 1U << 20;
    cfg.max_cands_per_dm = 0;
    return cfg;
}

// The engine FDMTBoxcar builds for `plan` (float input, one beam), with
// the FDMT driver wrapped in a Driver.
inline Engine
make_engine(const plans::FDMTPlan& plan, BoxcarConfig config, Exec exec) {
    namespace detail = algorithms::detail;
    const bool gpu   = exec.backend != Backend::kCPU;
    config           = detail::resolve_screen_mode(config, gpu);
    const detail::FDMTEngineConfig cfg{
        .use_box_smearing = true,
        .mode             = FDMTMode::kValid,
        .nbeams           = 1,
        .int_tree         = false,
        .exec             = exec,
        .max_fuse_levels  = plan.get_niters() - 1,
        .search_nbits     = 32,
        .search_only      = true,
    };
    Engine out;
    out.planes = std::make_unique<std::vector<plans::BoxcarPlanePlan>>(
        detail::make_boxcar_plans(plan, config, true));
    const auto& planes = *out.planes;
    detail::FDMTEngineAttempt fdmt;
#ifdef DMT_ENABLE_GPU
    if (gpu) {
        fdmt = detail::try_make_fdmt_gpu(plan, cfg);
    } else {
        fdmt = detail::try_make_fdmt_cpu(plan, cfg);
    }
#else
    fdmt = detail::try_make_fdmt_cpu(plan, cfg);
#endif
    REQUIRE(fdmt.engine != nullptr);
    auto wrapped = std::make_unique<Driver>(
        detail::make_boxcar_driver(std::move(fdmt.engine)));
    out.driver = wrapped.get();
#ifdef DMT_ENABLE_GPU
    if (gpu) {
        out.engine = detail::make_fdmt_boxcar_gpu(plan, config, planes, cfg,
                                                  std::move(wrapped));
        return out;
    }
#endif
    out.engine = detail::make_fdmt_boxcar_cpu(plan, config, planes, cfg,
                                              std::move(wrapped));
    return out;
}

inline std::vector<RawCandidate> shifted(std::vector<RawCandidate> c,
                                         uint64_t back) {
    for (auto& x : c) {
        x.peak_sample -= back;
        x.begin_sample -= back;
        x.end_sample -= back;
    }
    return c;
}

} // namespace driven

// Host calls: execute() against execute_driven() block by block (each
// peak mode); one driven block far into the stream after a reset against
// the same block after a zero block (both search it from a zero carry,
// past every row's warm-up); a block longer than the plan.
inline void check_driven_equals_execute(Exec exec) {
    const auto plan  = driven::plan();
    const auto input = waterfalls(plan, 1, 4);
    const SizeType n = plan.get_nsamps();
    SECTION("block by block") {
        for (const auto mode : {PeakFindingMode::kContiguousPeakPerWidth,
                                PeakFindingMode::kAllAboveThreshold}) {
            INFO("peak mode " << static_cast<int>(mode));
            auto a = driven::make_engine(plan, driven::config(mode), exec);
            auto b = driven::make_engine(plan, driven::config(mode), exec);
            std::vector<RawCandidate> ca;
            std::vector<RawCandidate> cb;
            for (const auto& block : input) {
                append(ca, a.engine->execute(std::span<const float>(block)));
                b.driver->host       = block;
                const uint64_t first = b.engine->stream_position();
                const auto view      = b.engine->execute_driven(first, n);
                CHECK(view.input_sample_begin == first);
                CHECK(view.input_nsamps == n);
                append(cb, view);
                CHECK(b.engine->stream_position() ==
                      a.engine->stream_position());
            }
            append(ca, a.engine->flush());
            append(cb, b.engine->flush());
            REQUIRE_FALSE(ca.empty());
            compare_exact(cb, ca);
        }
    }
    SECTION("a driven block after a reset at any stream sample") {
        constexpr uint64_t kFirst = 1'000'003;
        const auto mode           = PeakFindingMode::kContiguousPeakPerWidth;
        auto a = driven::make_engine(plan, driven::config(mode), exec);
        auto b = driven::make_engine(plan, driven::config(mode), exec);
        const std::vector<float> zeros(input[0].size(), 0.0F);
        std::vector<RawCandidate> ca;
        append(ca, a.engine->execute(std::span<const float>(zeros)));
        REQUIRE(ca.empty());
        append(ca, a.engine->execute(std::span<const float>(input[0])));
        append(ca, a.engine->flush());
        // b's state from an earlier block, cleared by the reset.
        b.driver->host = input[1];
        (void)b.engine->execute_driven(0, n);
        b.engine->reset_history({});
        std::vector<RawCandidate> cb;
        b.driver->host   = input[0];
        b.driver->offset = kFirst;
        const auto view  = b.engine->execute_driven(kFirst, n);
        CHECK(view.input_sample_begin == kFirst);
        append(cb, view);
        CHECK(b.engine->stream_position() == kFirst + n);
        append(cb, b.engine->flush());
        REQUIRE_FALSE(ca.empty());
        compare_exact(driven::shifted(cb, kFirst), driven::shifted(ca, n));
    }
    SECTION("a block longer than the plan is refused") {
        auto b = driven::make_engine(
            plan, driven::config(PeakFindingMode::kAllAboveThreshold), exec);
        b.driver->host = input[0];
        CHECK_THROWS_AS(b.engine->execute_driven(0, n + 1),
                        std::invalid_argument);
        CHECK_THROWS_AS(b.engine->execute_driven(UINT64_MAX - n + 1, n),
                        std::overflow_error);
        CHECK(b.engine->stream_position() == 0);
    }
    SECTION("a throwing driven block rolls back block noise") {
        const auto mode = PeakFindingMode::kContiguousPeakPerWidth;
        auto a          = driven::make_engine(plan, driven::config(mode), exec);
        auto b          = driven::make_engine(plan, driven::config(mode), exec);
        const auto& p   = b.planes->front();
        const SizeType nrows   = p.coord_indices.size();
        const SizeType nwidths = p.widths.size();
        b.engine->enable_block_noise(
            std::make_shared<const std::vector<uint64_t>>(nrows, uint64_t{0}));
        // Push tables that would suppress every detection, then fail the
        // driven call: rollback must pop that entry so the next call (with no
        // push) falls back to the constructor tables.
        auto high = std::make_shared<algorithms::detail::NoiseTables>();
        high->id  = 1;
        high->thresh.assign(nrows * nwidths, 1.0E9F);
        high->inv_sigma.assign(nrows * nwidths, 1.0E-9F);
        algorithms::detail::BlockNoise entry;
        entry.steady = std::move(high);
        b.engine->push_block_noise(std::move(entry));
        b.driver->host       = input[0];
        b.driver->throw_next = true;
        CHECK_THROWS_AS(b.engine->execute_driven(0, n), std::runtime_error);
        CHECK(b.engine->stream_position() == 0);
        std::vector<RawCandidate> ca;
        std::vector<RawCandidate> cb;
        append(ca, a.engine->execute(std::span<const float>(input[0])));
        append(ca, a.engine->flush());
        append(cb, b.engine->execute_driven(0, n));
        append(cb, b.engine->flush());
        REQUIRE_FALSE(ca.empty());
        compare_exact(cb, ca);
    }
}

} // namespace boxcar_test
