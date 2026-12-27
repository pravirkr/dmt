#pragma once

// DDMT/SDMT::estimate_memory() cases shared by the CPU and GPU tests: an
// instance making calls of the estimated length holds what the estimate
// says, after every call of a stream from a cold start.

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/sdmt.hpp"
#include "dmt/common/plans.hpp"

#include "lib/internal/engines.hpp"

#include "ddmt_call_cases.hpp"

namespace dmt::ddmt_estimate {

using algorithms::DDMT;
using algorithms::DDMTMemoryEstimate;
using algorithms::DDMTMemoryUsage;
using algorithms::SDMT;
using ddmt_call::HostCall;
using ddmt_call::plan_of;

struct Case {
    std::string name;
    plans::DDMTPlan plan;
    SizeType nbeams{1};
    SizeType nsamps{};
    SizeType gulp{0}; // set_gulp_size (0: default)
};

inline constexpr const char* kBitSliceCase = "1-bit 128 channels";

/// Formats, beams, kill mask, and the host path's chunking: an explicit
/// gulp below the call (not a multiple of 8), above it, and the default
/// gulp splitting a long call into three chunks. Then the plans whose GPU
/// tables differ: enough 1-bit channels for the bit-sliced kernel, an
/// unsorted DM grid (order table) and no live channel (direct kernel).
inline std::vector<Case> cases() {
    std::vector<uint8_t> mask(16, 1);
    mask[5] = 0;
    const std::vector<float> dms{15.0F, 0.0F, 20.0F, 5.0F, 10.0F};
    return {
        {"float", plan_of(20.0F, 32), 1, 1000, 0},
        {"4-bit 2 beams gulp 300", plan_of(20.0F, 4), 2, 1000, 300},
        {"8-bit masked gulp 4096", plan_of(20.0F, 8, mask), 1, 1000, 4096},
        {"2-bit auto chunks", plan_of(20.0F, 2), 1, 60000, 0},
        {kBitSliceCase,
         {1200.0F, 1600.0F, 128, 1.0E-3F, 20.0F, 0.5F, 0.0F, 1},
         1,
         1000,
         0},
        {"8-bit unsorted", {1200.0F, 1600.0F, 16, 1.0E-3F, dms, 8}, 1, 1000, 0},
        {"8-bit all killed", plan_of(20.0F, 8, std::vector<uint8_t>(16, 0)), 1,
         1000, 0},
    };
}

// GPU SDMT engine with force_shared_sums = true (small plans otherwise run
// the DDMT kernel and upload no shared-sum tables).
inline std::unique_ptr<algorithms::detail::DDMTEngine>
make_forced_sdmt_gpu(const Case& c, const Exec& exec, bool defer) {
#ifdef DMT_ENABLE_GPU
    auto eng =
        algorithms::detail::make_sdmt_gpu(c.plan, {.nbeams           = c.nbeams,
                                                   .exec             = exec,
                                                   .defer_allocation = defer,
                                                   .force_shared_sums = true});
    eng->set_gulp_size(c.gulp);
    return eng;
#else
    (void)c;
    (void)exec;
    (void)defer;
    throw std::invalid_argument("SDMT GPU not enabled");
#endif
}

inline DDMTMemoryUsage usage_of(const DDMT& eng) {
    return eng.get_memory_usage();
}
inline DDMTMemoryUsage usage_of(const algorithms::detail::DDMTEngine& eng) {
    return eng.memory_usage();
}

inline std::unique_ptr<DDMT> make(bool sdmt, const Case& c, const Exec& exec) {
    std::unique_ptr<DDMT> e;
    if (sdmt) {
        e = std::make_unique<SDMT>(c.plan, exec, c.nbeams);
    } else {
        e = std::make_unique<DDMT>(c.plan, exec, c.nbeams);
    }
    e->set_gulp_size(c.gulp);
    return e;
}

inline DDMTMemoryEstimate
estimate(bool sdmt,
         const Case& c,
         const Exec& exec,
         SizeType max_memory_bytes = algorithms::kDDMTDefaultMaxMemory) {
    return sdmt ? SDMT::estimate_memory(c.plan, c.nsamps, exec, c.nbeams,
                                        c.gulp, max_memory_bytes)
                : DDMT::estimate_memory(c.plan, c.nsamps, exec, c.nbeams,
                                        c.gulp, max_memory_bytes);
}

inline void check_usage(const DDMTMemoryUsage& want,
                        SizeType staging,
                        SizeType pinned,
                        const DDMTMemoryUsage& got) {
    CHECK(want.plan == got.plan);
    CHECK(want.history == got.history);
    CHECK(staging == got.staging);
    CHECK(pinned == got.pinned);
    CHECK(want.staging == 0);
    CHECK(want.pinned == 0);
    CHECK(want.total() > 0);
}

/// From a cold start until one call past warm-up, the usage after every
/// call equals the estimate plus `staging` and `pinned`.
template <typename Engine, typename F>
void check_stream(Engine& eng,
                  SizeType nsamps,
                  const DDMTMemoryEstimate& e,
                  SizeType staging,
                  SizeType pinned,
                  const F& call) {
    bool warm = false;
    for (int i = 0; i < 100 && !warm; ++i) {
        warm = eng.get_output_nsamps(nsamps) == nsamps;
        call(eng.get_output_nsamps(nsamps));
        check_usage(e.usage, staging, pinned, usage_of(eng));
    }
    REQUIRE(warm);
}

/// Every case, DDMT and SDMT, through host-memory calls: channel-major and,
/// for packed plans, time-major (each on a fresh instance).
inline void check_host(const Exec& exec) {
    const auto check_one = [](const Case& c, const DDMTMemoryEstimate& e,
                              const auto& make_eng) {
        const auto run = [&](HostCall kind, SizeType staging, SizeType pinned) {
            auto eng = make_eng();
            check_stream(*eng, c.nsamps, e, staging, pinned, [&](SizeType out) {
                ddmt_call::host_call<int32_t>(*eng, c.plan, c.nbeams, c.nsamps,
                                              out, kind);
            });
        };
        run(HostCall::kChannelMajor, e.host_staging, e.host_pinned);
        if (c.plan.get_nbits() != 32) {
            run(HostCall::kTimeMajor, e.time_major_staging,
                e.time_major_pinned);
        } else {
            CHECK(e.time_major_staging == 0);
            CHECK(e.time_major_pinned == 0);
            CHECK(e.device_time_major_staging == 0);
        }
    };
    for (const bool sdmt : {false, true}) {
        for (const auto& c : cases()) {
            INFO((sdmt ? "SDMT " : "DDMT ") << c.name);
            if (sdmt && exec.backend != Backend::kCPU) {
                const auto e =
                    make_forced_sdmt_gpu(c, exec, true)->estimate(c.nsamps);
                check_one(c, e,
                          [&] { return make_forced_sdmt_gpu(c, exec, false); });
            } else {
                const auto e = estimate(sdmt, c, exec);
                check_one(c, e, [&] { return make(sdmt, c, exec); });
            }
        }
    }
}

/// SDMT's estimate counts its own programs: on the same plan its plan
/// tables differ from DDMT's.
inline void check_sdmt_differs(const Exec& exec) {
    const Case c{"sdmt vs ddmt", plan_of(60.0F, 32), 1, 1000, 0};
    const auto d = estimate(false, c, exec);
    const auto s =
        exec.backend == Backend::kCPU
            ? estimate(true, c, exec)
            : make_forced_sdmt_gpu(c, exec, true)->estimate(c.nsamps);
    CHECK(d.usage.plan != s.usage.plan);
    CHECK(d.usage.history == s.usage.history);
}

/// Zero delay, one channel, no live channel and an empty call.
inline void check_edge_geometries(const Exec& exec) {
    SECTION("max_delay == 0 streaming and history") {
        const std::vector<float> zero_dm = {0.0F};
        const plans::DDMTPlan plan(1000.0F, 1500.0F, 8, 0.001F, zero_dm);
        REQUIRE(plan.get_max_delay() == 0);
        DDMT ddmt(plan, exec);
        SDMT sdmt(plan, exec);
        CHECK(ddmt.get_max_delay() == 0);
        CHECK(sdmt.get_max_delay() == 0);
        if (exec.backend == Backend::kCPU) {
            CHECK(ddmt.selected_path() == "direct");
            CHECK(ddmt.get_max_memory_bytes() ==
                  algorithms::kDDMTDefaultMaxMemory);
        }

        const std::vector<float> wf(8 * 16, 1.0F);
        std::vector<float> out_d(16);
        std::vector<float> out_s(16);
        ddmt.execute(wf, out_d);
        sdmt.execute(wf, out_s);
        for (SizeType i = 0; i < 16; ++i) {
            CHECK(out_d[i] == Catch::Approx(8.0F));
            CHECK(out_s[i] == Catch::Approx(8.0F));
        }
        std::vector<float> snap(ddmt.history_state_size());
        CHECK_NOTHROW(ddmt.save_history(snap));
        CHECK_NOTHROW(sdmt.load_history(snap));
    }

    SECTION("nchans == 1, all-masked kill_mask, and nsamps == 0") {
        const std::vector<float> dms = {0.0F, 10.0F};
        DDMT one_ch(1000.0F, 1500.0F, 1, 0.001F, dms, exec);
        const SizeType ns1 = one_ch.get_max_delay() + 4;
        std::vector<float> wf1(ns1);
        for (SizeType i = 0; i < ns1; ++i) {
            wf1[i] = static_cast<float>(i + 1);
        }
        std::vector<float> out1(dms.size() * 4);
        one_ch.execute(wf1, out1);
        const int32_t d0 = one_ch.get_plan().delay(0, 0);
        const int32_t d1 = one_ch.get_plan().delay(1, 0);
        for (SizeType i = 0; i < 4; ++i) {
            CHECK(out1[i] == Catch::Approx(wf1[i + static_cast<SizeType>(d0)]));
            CHECK(out1[4 + i] ==
                  Catch::Approx(wf1[i + static_cast<SizeType>(d1)]));
        }

        const std::vector<uint8_t> all_zero_mask(8, 0);
        const plans::DDMTPlan masked(1000.0F, 1500.0F, 8, 0.001F, dms, 32,
                                     all_zero_mask);
        const SizeType ns = masked.get_max_delay() + 8;
        const std::vector<float> wf(8 * ns, 3.0F);
        const auto check_masked = [&](DDMT& eng) {
            std::vector<float> out(dms.size() * eng.get_output_nsamps(ns),
                                   9.0F);
            eng.execute(wf, out);
            for (const float v : out) {
                CHECK(v == 0.0F);
            }
            // nsamps == 0 is a no-op
            const std::vector<float> empty_in;
            std::vector<float> empty_out;
            CHECK_NOTHROW(eng.execute(empty_in, empty_out));
        };
        DDMT dm_eng(masked, exec);
        SDMT sm_eng(masked, exec);
        check_masked(dm_eng);
        check_masked(sm_eng);
    }
}

/// A configuration whose history alone (two copies of nbeams x 16 channels
/// x max-delay floats) grows with `nbeams`; no plan table does.
inline Case many_beams(SizeType nbeams) {
    return {"many beams", plan_of(20.0F, 32), nbeams, 1000, 0};
}

} // namespace dmt::ddmt_estimate
