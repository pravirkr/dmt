// Peak memory of the skewed-window CPU engine (lib/internal/fdmt_skew.hpp)
// against the tree engine at the reference point of the preset
// (DMT_BENCH_CONFIG), 8 threads, float and packed 8-bit input: peak_rss_bytes
// (reset per benchmark, suite_memory.hpp) and the engines' own accounting
// (engine_MB).

#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>

#include "dmt/algorithms/fdmt.hpp"

#include "lib/internal/fdmt_skew.hpp"

#include "suite/suite_common.hpp"
#include "suite/suite_memory.hpp"

namespace dmt {
namespace {

using algorithms::FDMT;
using algorithms::kFDMTAutoFuse;
using algorithms::detail::FDMTSkewCpu;
using namespace bench_suite; // NOLINT

constexpr int kThreads = 8;

/// Chunk length of both engines: DMT_BENCH_CHUNK (default 4096).
SizeType chunk_nsamps() {
    const char* env = std::getenv("DMT_BENCH_CHUNK"); // NOLINT
    return (env != nullptr && *env != '\0')
               ? static_cast<SizeType>(std::stoul(env))
               : SizeType{4096};
}

Point ref_point(SizeType nbits) {
    return {Sweep::kNdms, kNsampsRef, kDmMaxRef, nbits};
}

void bm_tree(benchmark::State& state, SizeType nbits) {
    PeakRss mem;
    mem.begin();
    const auto p    = ref_point(nbits);
    const auto plan = make_plan(p);
    for (auto _ : state) {
        FDMT fdmt(plan, true, Exec::cpu(kThreads), 1, kFDMTAutoFuse, true,
                  chunk_nsamps());
        std::vector<float> dmt(plan.get_dmt_size());
        if (nbits == 32) {
            const auto wf = make_float_input(kNchans * p.nsamps);
            fdmt.execute(wf, dmt);
        } else {
            const auto wf = make_packed_input(packed_bytes(p.nsamps, nbits));
            fdmt.execute(std::span<const uint8_t>(wf), nbits, dmt);
        }
        const auto usage = fdmt.get_memory_usage();
        state.counters["engine_MB"] =
            static_cast<double>(usage.total()) / (1024.0 * 1024.0);
        state.counters["history_MB"] =
            static_cast<double>(usage.history) / (1024.0 * 1024.0);
    }
    mem.report(state);
}

void bm_skew(benchmark::State& state, SizeType nbits, SizeType level) {
    PeakRss mem;
    mem.begin();
    const auto p    = ref_point(nbits);
    const auto plan = make_plan(p);
    for (auto _ : state) {
        FDMTSkewCpu skew(plan, true, kThreads, chunk_nsamps(), level, nbits);
        std::vector<float> dmt(plan.get_dmt_size());
        if (nbits == 32) {
            const auto wf = make_float_input(kNchans * p.nsamps);
            skew.execute(wf, dmt);
        } else {
            const auto wf = make_packed_input(packed_bytes(p.nsamps, nbits));
            skew.execute(std::span<const uint8_t>(wf), nbits, dmt);
        }
        const auto usage = skew.memory_usage();
        state.counters["engine_MB"] =
            static_cast<double>(usage.total()) / (1024.0 * 1024.0);
        state.counters["rings_MB"] =
            static_cast<double>(usage.rings) / (1024.0 * 1024.0);
        state.counters["ring_MB"] =
            static_cast<double>(usage.ring) / (1024.0 * 1024.0);
        state.counters["chunk"] = static_cast<double>(chunk_nsamps());
    }
    mem.report(state);
}

} // namespace

BENCHMARK_CAPTURE(bm_tree, float32, 32)->Iterations(1)->UseRealTime();
BENCHMARK_CAPTURE(bm_tree, packed8, 8)->Iterations(1)->UseRealTime();
BENCHMARK_CAPTURE(bm_skew, float32_level4, 32, 4)->Iterations(1)->UseRealTime();
BENCHMARK_CAPTURE(bm_skew, packed8_level4, 8, 4)->Iterations(1)->UseRealTime();
BENCHMARK_CAPTURE(bm_skew, packed8_level3, 8, 3)->Iterations(1)->UseRealTime();
BENCHMARK_CAPTURE(bm_skew, packed8_level5, 8, 5)->Iterations(1)->UseRealTime();

} // namespace dmt
