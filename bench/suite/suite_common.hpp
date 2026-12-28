#pragma once

// Configuration, points, names and counters of the published suite
// (dmt_bench_suite): one data configuration (DMT_BENCH_CONFIG) shared by FDMT,
// FDMT-FFT (fractional merge delays), DDMT, SDMT and DDMT-FFT (NUFFT) on every
// backend; only block length, DM range and input bit width are swept.
// Method: bench/README.md.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/algorithms/fdmt.hpp"
#include "dmt/algorithms/fdmt_boxcar.hpp"
#include "dmt/algorithms/fdmt_fft.hpp"
#include "dmt/algorithms/sdmt.hpp"
#include "dmt/common/boxcar_plans.hpp"
#include "dmt/common/build_info.hpp"
#include "dmt/common/candidate.hpp"
#include "dmt/common/dm_grids.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

namespace dmt::bench_suite {

/// The build identity in every result file's context (dmt_build_*), next to
/// the machine description run_suite.py passes. Registered once, before
/// main() (Google Benchmark keeps the context in a lazily created map).
inline const bool kBuildContext = [] {
    const auto& b = build_info();
    benchmark::AddCustomContext("dmt_build_git_sha", std::string(b.git_sha));
    benchmark::AddCustomContext("dmt_build_git_dirty",
                                b.git_dirty ? "yes" : "no");
    benchmark::AddCustomContext("dmt_build_compiler", std::string(b.compiler));
    benchmark::AddCustomContext("dmt_build_cxx_flags",
                                std::string(b.cxx_flags));
    benchmark::AddCustomContext("dmt_build_gpu", std::string(b.gpu));
    benchmark::AddCustomContext("dmt_build_fftw", std::string(b.fftw));
    return true;
}();

/// FNV-1a (32 bit) of a float grid's bytes: exact in a double counter, so a
/// result file identifies the grid it ran on without storing it.
inline double grid_fingerprint(const std::vector<float>& grid) {
    uint32_t h = 2166136261U;
    for (const float v : grid) {
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(v));
        std::memcpy(&bits, &v, sizeof(v));
        for (int k = 0; k < 4; ++k) {
            h ^= (bits >> (8 * k)) & 0xFFU;
            h *= 16777619U;
        }
    }
    return static_cast<double>(h);
}

/// One preset, selected with DMT_BENCH_CONFIG (run_suite.py --config). Every
/// preset uses dmt's piecewise all-channel S/N-loss DM grid (generate_dm_grid,
/// piecewise, box smearing, pulse_width = tsamp) and the default 10 GiB memory
/// budget. The benchmark names do not carry the configuration; run_suite.py
/// writes each one to its own results tree. Numbers: bench/README.md.
struct SuiteConfig {
    std::string_view name;
    float f_min;
    float f_max;
    float tsamp;
    SizeType nchans;
    float max_snr_loss;
    /// DM range of the reference point every sweep passes through.
    float dm_max_ref;
    std::span<const float> dm_max_sweep;
    /// Maximum FDMTBoxcar search depth (swept 0..subband_depth at wtsp=1.5);
    /// transform-only runs are unchanged.
    SizeType subband_depth;
};

inline constexpr std::array kDefaultDms{60.0F,   125.0F,  250.0F,  500.0F,
                                        1000.0F, 2000.0F, 3000.0F, 5000.0F};
inline constexpr std::array kUwlDms{125.0F, 250.0F, 500.0F, 1000.0F, 2000.0F};

// Fields: name, f_min, f_max (MHz), tsamp (s), nchans, max_snr_loss,
// dm_max_ref, dm_max_sweep, subband_depth.
inline constexpr std::array<SuiteConfig, 5> kPresets{{
    {"cryopaf_low", 704.0F, 1216.0F, 5.12e-4F, 512, 0.10F, 3000.0F, kDefaultDms,
     3},
    {"cryopaf_lband", 1100.0F, 1714.0F, 455.6e-6F, 1152, 0.10F, 3000.0F,
     kDefaultDms, 3},
    {"parkes_uwl", 704.0F, 4032.0F, 64e-6F, 6656, 0.10F, 2000.0F, kUwlDms, 4},
    {"meerkat_lband", 856.0F, 1712.0F, 612.48e-6F, 4096, 0.10F, 3000.0F,
     kDefaultDms, 3},
    {"dsa_full", 700.0F, 2000.0F, 1.0e-3F, 10752, 0.10F, 3000.0F, kDefaultDms,
     4},
}};

inline const SuiteConfig& suite_config() {
    static const SuiteConfig& cfg = []() -> const SuiteConfig& {
        const char* env = std::getenv("DMT_BENCH_CONFIG"); // NOLINT
        const std::string_view sel =
            (env != nullptr && *env != '\0') ? env : "meerkat_lband";
        const auto* it = std::ranges::find(kPresets, sel, &SuiteConfig::name);
        if (it == kPresets.end()) {
            std::string names;
            for (const auto& preset : kPresets) {
                names += fmt::format(" {}", preset.name);
            }
            throw std::invalid_argument(fmt::format(
                "DMT_BENCH_CONFIG={}: expected one of{}", sel, names));
        }
        return *it;
    }();
    return cfg;
}

// Shorthands for the active configuration.
inline const float kFMin                        = suite_config().f_min;
inline const float kFMax                        = suite_config().f_max;
inline const float kTsamp                       = suite_config().tsamp;
inline const SizeType kNchans                   = suite_config().nchans;
inline const float kMaxSnrLoss                  = suite_config().max_snr_loss;
inline const float kDmMaxRef                    = suite_config().dm_max_ref;
inline const std::span<const float> kDmMaxSweep = suite_config().dm_max_sweep;

// The same blocks and input widths on every preset.
inline constexpr SizeType kNsampsRef = 32768;
inline constexpr std::array<SizeType, 4> kNsampsSweep{8192, 16384, 32768,
                                                      65536};
inline constexpr std::array<SizeType, 6> kNbitsSweep{1, 2, 4, 8, 16, 32};

/// kRef is the reference point (kNsampsRef, kDmMaxRef, 32-bit input), shared
/// by the three sweeps: it is registered once and the plotters add it to each.
enum class Sweep { kRef, kNsamps, kNdms, kNbits };
enum class Algo {
    kFDMT,
    kFDMTFFTFrac,
    kDDMT,
    kSDMT,
    kDDMTFFT,
};

struct Point {
    Sweep sweep;
    SizeType nsamps;
    float dm_max;
    SizeType nbits;
};

inline std::string_view sweep_name(Sweep s) {
    switch (s) {
    case Sweep::kRef:
        return "ref";
    case Sweep::kNsamps:
        return "nsamps";
    case Sweep::kNdms:
        return "ndms";
    case Sweep::kNbits:
        return "nbits";
    }
    return "?";
}

inline std::string_view algo_name(Algo a) {
    switch (a) {
    case Algo::kFDMT:
        return "FDMT";
    case Algo::kDDMT:
        return "DDMT";
    case Algo::kSDMT:
        return "SDMT";
    case Algo::kFDMTFFTFrac:
        return "FDMT-FFT-frac";
    case Algo::kDDMTFFT:
        return "DDMT-FFT";
    }
    return "?";
}

inline const Point kRefPoint{Sweep::kRef, kNsampsRef, kDmMaxRef, 32};

/// The points of one sweep, without the reference point (registered once,
/// as Sweep::kRef); sweep_points(Sweep::kRef) is that point alone.
inline std::vector<Point> sweep_points(Sweep sweep) {
    constexpr SizeType kNbitsRef = 32;
    std::vector<Point> points;
    switch (sweep) {
    case Sweep::kRef:
        points.push_back(kRefPoint);
        break;
    case Sweep::kNsamps:
        for (const auto n : kNsampsSweep) {
            if (n != kNsampsRef) {
                points.push_back({sweep, n, kDmMaxRef, kNbitsRef});
            }
        }
        break;
    case Sweep::kNdms:
        for (const auto dm : kDmMaxSweep) {
            if (dm != kDmMaxRef) {
                points.push_back({sweep, kNsampsRef, dm, kNbitsRef});
            }
        }
        break;
    case Sweep::kNbits:
        for (const auto b : kNbitsSweep) {
            if (b != kNbitsRef) {
                points.push_back({sweep, kNsampsRef, kDmMaxRef, b});
            }
        }
        break;
    }
    return points;
}

/// CPU thread count: DMT_BENCH_THREADS (default 8, one thread per core
/// complex; the published suite never runs fewer).
inline int cpu_threads() {
    const char* env = std::getenv("DMT_BENCH_THREADS"); // NOLINT
    const int n     = (env != nullptr && *env != '\0') ? std::stoi(env) : 8;
    if (n < 1) {
        throw std::invalid_argument(
            fmt::format("DMT_BENCH_THREADS={}: expected a thread count", n));
    }
    return n;
}

/**
 * Benchmark name, parsed by bench/scripts/plot_suite.py:
 * "suite/<sweep>/<algo>/<backend>/nsamps:<n>/dmmax:<dm>/nbits:<b>", sweep
 * "ref", "nsamps", "ndms" or "nbits"; backend is "cpu<threads>" or the GPU
 * backend ("cuda"/"hip": device-resident input and output).
 */
inline std::string
bench_name(Algo algo, std::string_view backend, const Point& p) {
    return fmt::format("suite/{}/{}/{}/nsamps:{}/dmmax:{:g}/nbits:{}",
                       sweep_name(p.sweep), algo_name(algo), backend, p.nsamps,
                       p.dm_max, p.nbits);
}

/// The DM grid of a point: dmt's piecewise all-channel S/N-loss grid from 0
/// to dm_max (pulse width one sample, box smearing), given to every engine.
inline std::vector<float> make_dm_grid(float tsamp, float dm_max) {
    plans::DMGridConfig cfg;
    cfg.f_min        = static_cast<double>(kFMin);
    cfg.f_max        = static_cast<double>(kFMax);
    cfg.nchans       = kNchans;
    cfg.tsamp        = static_cast<double>(tsamp);
    cfg.pulse_width  = static_cast<double>(tsamp);
    cfg.max_snr_loss = static_cast<double>(kMaxSnrLoss);
    cfg.piecewise    = true;
    cfg.box_smearing = true;
    const auto dms =
        plans::generate_dm_grid(cfg, 0.0, static_cast<double>(dm_max));
    return {dms.begin(), dms.end()};
}

inline std::vector<float> dm_grid(const Point& p) {
    return make_dm_grid(kTsamp, p.dm_max);
}

/// The FDMT plan of a point (its grid rounds dm_grid() to integer delays,
/// keeping every trial: the grid steps are at least 3 samples).
inline plans::FDMTPlan make_plan(const Point& p, SizeType subband_depth = 0) {
    return {kFMin,  kFMax,      kNchans, p.nsamps,
            kTsamp, dm_grid(p), "valid", subband_depth};
}

/// Memory budget in bytes: DMT_BENCH_MAX_GB (GiB; set by run_suite.py,
/// default 10, the library's default). It is every engine's
/// max_memory_bytes: like the library's budget it bounds the memory the
/// engine owns (get_memory_usage().total()), not the caller's input and
/// output. Engines with a budget choose their path or chunk to fit it; a
/// point whose engine is estimated above it (an engine without a budget, or
/// one that cannot fit) is skipped, not run, on the CPU and the GPU alike.
inline double memory_budget_bytes() {
    const char* env = std::getenv("DMT_BENCH_MAX_GB"); // NOLINT
    const double gb = (env != nullptr && *env != '\0') ? std::stod(env) : 10.0;
    return gb * 1024.0 * 1024.0 * 1024.0;
}

/// memory_budget_bytes() as the engines' max_memory_bytes argument.
inline SizeType engine_budget() {
    return static_cast<SizeType>(memory_budget_bytes());
}

/// DMT_BENCH_CHUNK overrides the automatic FDMT chunk length (tuning).
inline SizeType bench_chunk() {
    const char* env = std::getenv("DMT_BENCH_CHUNK"); // NOLINT
    return env != nullptr ? static_cast<SizeType>(std::stoull(env)) : 0;
}

inline SizeType packed_bytes(SizeType nsamps, SizeType nbits) {
    return kNchans * (((nsamps * nbits) + 7) / 8);
}

/// Estimated memory of one engine at point `p`, for the skip decision: what
/// the engine owns (its estimate_memory() at engine_budget(), compared with
/// the budget) and the caller's input and output arrays (counted only
/// against the device's free memory). An engine whose estimate rejects the
/// configuration (std::invalid_argument: nothing fits the budget) counts as
/// over any budget, so the point is skipped like the others.
struct MemoryNeed {
    double engine;
    double arrays;
};

inline MemoryNeed estimate_bytes(Algo algo,
                                 const plans::FDMTPlan& plan,
                                 const Point& p,
                                 Exec exec) {
    const double input =
        (p.nbits == 32)
            ? static_cast<double>(kNchans * p.nsamps) * sizeof(float)
            : static_cast<double>(packed_bytes(p.nsamps, p.nbits));
    constexpr double kOver = std::numeric_limits<double>::max();
    try {
        switch (algo) {
        case Algo::kFDMT: {
            const double out =
                static_cast<double>(plan.get_dmt_size()) * sizeof(float);
            const auto est = algorithms::FDMT::estimate_memory(
                plan, true, exec, 1, algorithms::kFDMTAutoFuse, true, 0,
                engine_budget());
            return {static_cast<double>(est.usage.total()), input + out};
        }
        case Algo::kFDMTFFTFrac: {
            const double out =
                static_cast<double>(plan.get_dmt_size()) * sizeof(float);
            const auto est = algorithms::FDMTFFT::estimate_memory(
                plan, true, exec, 1, true, {}, engine_budget());
            return {static_cast<double>(est.usage.total()), input + out};
        }
        case Algo::kDDMT:
        case Algo::kSDMT: {
            const auto dms = dm_grid(p);
            const plans::DDMTPlan dplan(kFMin, kFMax, kNchans, kTsamp, dms,
                                        p.nbits);
            const double out =
                static_cast<double>(dms.size() * p.nsamps) * sizeof(float);
            const auto est =
                (algo == Algo::kDDMT)
                    ? algorithms::DDMT::estimate_memory(dplan, p.nsamps, exec,
                                                        1, 0, engine_budget())
                    : algorithms::SDMT::estimate_memory(dplan, p.nsamps, exec,
                                                        1, 0, engine_budget());
            return {static_cast<double>(est.usage.total()), input + out};
        }
        case Algo::kDDMTFFT: {
            const auto dms = dm_grid(p);
            const plans::DDMTPlan dplan(kFMin, kFMax, kNchans, kTsamp, dms,
                                        p.nbits);
            const double out =
                static_cast<double>(dms.size() * p.nsamps) * sizeof(float);
            const auto est = algorithms::DDMTFFT::estimate_memory(
                dplan, p.nsamps, exec, 1,
                algorithms::DDMTFFTOptions{
                    .method           = algorithms::DDMTFFTMethod::kNUFFT,
                    .max_memory_bytes = engine_budget()});
            return {static_cast<double>(est.usage.total()), input + out};
        }
        }
    } catch (const std::invalid_argument&) {
        return {kOver, 0.0};
    }
    return {0.0, 0.0};
}

/// Skips a point whose engine is estimated at `engine_bytes`, over the suite
/// budget.
inline bool skip_over_engine_budget(benchmark::State& state,
                                    double engine_bytes) {
    const double budget = memory_budget_bytes();
    if (engine_bytes <= budget) {
        return false;
    }
    if (engine_bytes >= std::numeric_limits<double>::max() * 0.5) {
        state.SkipWithError(
            fmt::format("skipped: no configuration fits the {:.1f} GiB budget "
                        "(DMT_BENCH_MAX_GB)",
                        budget / 1.0737e9));
    } else {
        state.SkipWithError(fmt::format(
            "skipped: the engine needs ~{:.1f} GiB, over the {:.1f} GiB "
            "budget (DMT_BENCH_MAX_GB)",
            engine_bytes / 1.0737e9, budget / 1.0737e9));
    }
    return true;
}

/// The DM grids of a point: the requested grid (every engine's input)
/// and the FDMT's effective grid (rounded to integer band delays), as
/// fingerprints, the trial range and the largest rounding shift in DM.
inline void set_grid_counters(benchmark::State& state,
                              const plans::FDMTPlan& plan,
                              const Point& p) {
    const auto req = dm_grid(p);
    const auto eff = plan.get_dm_grid_final();
    double shift   = 0.0;
    if (eff.size() == req.size()) {
        for (SizeType i = 0; i < req.size(); ++i) {
            shift =
                std::max(shift, static_cast<double>(std::abs(eff[i] - req[i])));
        }
    } else {
        shift = -1.0; // trial counts differ: no per-trial comparison
    }
    state.counters["dm_grid_requested_fnv"] = grid_fingerprint(req);
    state.counters["dm_grid_requested_n"]   = static_cast<double>(req.size());
    state.counters["dm_grid_effective_fnv"] = grid_fingerprint(eff);
    state.counters["dm_grid_effective_lo"] =
        eff.empty() ? 0.0 : static_cast<double>(eff.front());
    state.counters["dm_grid_effective_hi"] =
        eff.empty() ? 0.0 : static_cast<double>(eff.back());
    state.counters["dm_grid_max_shift"] = shift;
}

/// Machine-readable counters (the name carries the same information).
inline void set_counters(benchmark::State& state,
                         const plans::FDMTPlan& plan,
                         const Point& p,
                         int nthreads) {
    state.counters["nsamps"]       = static_cast<double>(p.nsamps);
    state.counters["ndms"]         = static_cast<double>(plan.get_dmt_ndms());
    state.counters["nchans"]       = static_cast<double>(kNchans);
    state.counters["f_min"]        = kFMin;
    state.counters["f_max"]        = kFMax;
    state.counters["tsamp"]        = kTsamp;
    state.counters["max_snr_loss"] = kMaxSnrLoss;
    state.counters["dm_max"]       = static_cast<double>(p.dm_max);
    state.counters["nbits"]        = static_cast<double>(p.nbits);
    state.counters["nthreads"]     = static_cast<double>(nthreads);
    state.counters["block_s"]      = static_cast<double>(p.nsamps) * kTsamp;
    set_grid_counters(state, plan, p);
}

/// FDMT-FFT overlap-save segment of the point ("segment_nsamps": output
/// samples per segment), from the engine's estimate at the suite budget
/// (engine_budget()): a segment shorter than the block shows that the
/// budget, not speed, chose it.
inline void set_segment_counter(benchmark::State& state,
                                const plans::FDMTPlan& plan,
                                Exec exec) {
    state.counters["segment_nsamps"] =
        static_cast<double>(algorithms::FDMTFFT::estimate_memory(
                                plan, true, exec, 1, true, {}, engine_budget())
                                .chunk_nsamps);
}

/// DDMT throughput in delay-and-sum additions per second (nchans x ndm per
/// output sample), comparable against the machine's load/add roofline. For
/// SDMT it is the equivalent brute-force rate (it performs fewer additions).
inline void set_ddmt_rate(benchmark::State& state,
                          const plans::FDMTPlan& plan,
                          const Point& p) {
    state.counters["adds_per_s"] =
        benchmark::Counter(static_cast<double>(kNchans) *
                               static_cast<double>(plan.get_dmt_ndms()) *
                               static_cast<double>(p.nsamps),
                           benchmark::Counter::kIsIterationInvariantRate);
}

/// Warm-up of a streaming direct engine (DDMT, SDMT, DDMT-FFT): runs
/// `run(n)` -- one block into an output of n samples per trial -- until a
/// call returns the whole block. Blocks shorter than the largest delay need
/// several calls before the history is full.
template <typename Engine, typename Run>
void warm_up_stream(const Engine& engine, SizeType nsamps, Run&& run) {
    for (int call = 0; call < 1024; ++call) {
        const SizeType n = engine.get_output_nsamps(nsamps);
        run(n);
        if (n == nsamps) {
            return;
        }
    }
}

/// Deterministic input: float samples in [0, 1) or packed random bytes.
inline std::vector<float> make_float_input(SizeType n) {
    std::vector<float> v(n);
    unsigned x = 12345U;
    for (auto& e : v) {
        x = (x * 1664525U) + 1013904223U;
        e = static_cast<float>(x >> 8) / 16777216.0F;
    }
    return v;
}

inline std::vector<uint8_t> make_packed_input(SizeType nbytes) {
    std::vector<uint8_t> v(nbytes);
    unsigned x = 67890U;
    for (auto& e : v) {
        x = (x * 1664525U) + 1013904223U;
        e = static_cast<uint8_t>(x >> 24);
    }
    return v;
}

/// Candidate-search benchmarks: boxcars up to 100 ms (floor(0.1 s / tsamp)
/// samples), at the preset's width spacings (wtsp_sweep()).
inline SizeType max_boxcar_100ms() {
    return static_cast<SizeType>(std::floor(0.1 / kTsamp));
}

/// parkes_uwl real-time sweep (BM_fdmt_boxcar_rt): FDMTBoxcar at subband
/// depth 4 on the preset's band, DM 0-2000, at the
/// native 64 us and downsampled to 256, 512 and 1024 us. Blocks span the
/// same 2.097 s at every resolution; boxcars run to 100 ms, wtsp 1.5.
struct RtPoint {
    float tsamp;
    SizeType nsamps;
};

inline std::vector<RtPoint> rt_points() {
    std::vector<RtPoint> pts;
    for (const SizeType down : {1, 4, 8, 16}) {
        pts.push_back({kTsamp * static_cast<float>(down), kNsampsRef / down});
    }
    return pts;
}

inline constexpr SizeType kRtSubbandDepth = 4;
inline constexpr float kRtWtsp            = 1.5F;

inline plans::FDMTPlan make_rt_plan(const RtPoint& p) {
    const auto grid = make_dm_grid(p.tsamp, kDmMaxRef);
    return {kFMin,   kFMax, kNchans, p.nsamps,
            p.tsamp, grid,  "valid", kRtSubbandDepth};
}

inline SizeType rt_max_boxcar(const RtPoint& p) {
    return static_cast<SizeType>(std::floor(0.1 / p.tsamp));
}

inline std::string
rt_name(std::string_view backend, const RtPoint& p, bool packed) {
    return fmt::format("BM_fdmt_boxcar_rt/{}/tsamp_us:{}/{}/sb:{}/{}",
                       suite_config().name,
                       static_cast<int>(std::lround(p.tsamp * 1e6)),
                       packed ? "uint8" : "float32", kRtSubbandDepth, backend);
}

inline bool rt_sweep_enabled() { return suite_config().name == "parkes_uwl"; }

/// One benchmark point's warmed state: the context for `key` is built (and
/// warmed) once, also if a developer run asks for repetitions (Google
/// Benchmark calls the function once per repetition), and the previous
/// point's is released first, so at most one point's memory is held.
struct ContextSlot {
    std::string key;
    std::shared_ptr<void> ctx;
};
inline ContextSlot& context_slot() {
    static ContextSlot slot;
    return slot;
}

template <typename T, typename Make>
std::shared_ptr<T> cached_context(const std::string& key, Make&& make) {
    auto& [slot_key, slot] = context_slot();
    if (slot_key != key || !slot) {
        slot.reset();
        slot_key.clear();
        slot     = std::forward<Make>(make)();
        slot_key = key;
    }
    return std::static_pointer_cast<T>(slot);
}

/// Boxcar width spacings: every width (sb=0) and ~1.5x (sb=0..subband_depth);
/// 1.5x only for parkes_uwl.
inline std::vector<float> wtsp_sweep() {
    return rt_sweep_enabled() ? std::vector<float>{kRtWtsp}
                              : std::vector<float>{1.0F, 1.5F};
}

inline std::string_view screen_mode_name(BoxcarScreenMode mode) {
    switch (mode) {
    case BoxcarScreenMode::kPrefix:
        return "prefix";
    case BoxcarScreenMode::kKadane:
        return "kadane";
    case BoxcarScreenMode::kNone:
        return "none";
    case BoxcarScreenMode::kAuto:
        return "auto";
    }
    return "unknown";
}

inline BoxcarScreenMode parse_screen_mode(std::string_view token) {
    if (token == "prefix") {
        return BoxcarScreenMode::kPrefix;
    }
    if (token == "kadane") {
        return BoxcarScreenMode::kKadane;
    }
    if (token == "none") {
        return BoxcarScreenMode::kNone;
    }
    if (token == "auto") {
        return BoxcarScreenMode::kAuto;
    }
    throw std::invalid_argument(
        fmt::format("DMT_BENCH_SCREEN token '{}': expected prefix, kadane, "
                    "none, auto or all",
                    token));
}

/// True when DMT_BENCH_SCREEN was explicitly set in the environment.
inline bool boxcar_screen_explicit() {
    const char* env = std::getenv("DMT_BENCH_SCREEN"); // NOLINT
    return env != nullptr && *env != '\0';
}

/// Split a comma-separated environment-variable string into unique parsed
/// items.
template <typename T, typename ParseFn>
inline std::vector<T> split_csv_unique(std::string_view spec,
                                       const ParseFn& parse) {
    std::vector<T> out;
    std::size_t start = 0;
    while (start < spec.size()) {
        const auto end   = spec.find(',', start);
        const auto token = spec.substr(start, end - start);
        if (!token.empty()) {
            const T val = parse(token);
            if (std::find(out.begin(), out.end(), val) == out.end()) {
                out.push_back(val);
            }
        }
        if (end == std::string_view::npos) {
            break;
        }
        start = end + 1;
    }
    return out;
}

/// Bit width of the multibeam benchmarks.
inline constexpr SizeType kMultibeamNbits = 4;

/// The full band and the preset's maximum subband depth.
inline std::vector<SizeType> band_depths() {
    std::vector<SizeType> depths{0};
    if (suite_config().subband_depth != 0) {
        depths.push_back(suite_config().subband_depth);
    }
    return depths;
}

/// Subband depths of the FDMTBoxcar points at width spacing `wtsp`:
/// 0..subband_depth at 1.5, full band (0) only at 1.0 so the suite stays
/// fast; 0 and subband_depth on parkes_uwl.
inline std::vector<SizeType> boxcar_depths(float wtsp) {
    if (rt_sweep_enabled()) {
        return band_depths();
    }
    std::vector<SizeType> depths{0};
    if (wtsp == kRtWtsp) {
        for (SizeType d = 1; d <= suite_config().subband_depth; ++d) {
            depths.push_back(d);
        }
    }
    return depths;
}

/// Shared boxcar suite configuration for CPU and GPU benchmarks.
inline BoxcarConfig
make_suite_boxcar_config(float wtsp,
                         SizeType input_nbits,
                         SizeType max_cands_per_dm    = 0,
                         BoxcarScreenMode screen_mode = BoxcarScreenMode::kAuto,
                         bool trapezoid               = false,
                         float detect_thresh          = 6.0F) {
    float mean  = 0.0F;
    float sigma = 1.0F;
    if (input_nbits == 8) {
        mean  = 127.0F;
        sigma = 12.0F;
    } else if (input_nbits == 4) {
        mean  = 7.0F;
        sigma = 2.0F;
    }
    return BoxcarConfig{.max_boxcar    = max_boxcar_100ms(),
                        .wtsp          = wtsp,
                        .detect_thresh = detect_thresh,
                        .noise_sigma   = sigma,
                        .peak_mode = PeakFindingMode::kContiguousPeakPerWidth,
                        .max_candidates   = 131072,
                        .max_cands_per_dm = max_cands_per_dm,
                        .skip_cold_prefix = true,
                        .input_nbits      = input_nbits,
                        .input_mean       = mean,
                        .use_trapezoid    = trapezoid,
                        .overflow_policy  = OverflowPolicy::kDropNew,
                        .screen_mode      = screen_mode};
}

/// The search of one real-time sweep point.
inline BoxcarConfig make_rt_boxcar_config(const RtPoint& p,
                                          bool packed,
                                          SizeType max_cands_per_dm,
                                          BoxcarScreenMode screen_mode,
                                          bool trapezoid) {
    auto config = make_suite_boxcar_config(
        kRtWtsp, packed ? 8 : 32, max_cands_per_dm, screen_mode, trapezoid);
    config.max_boxcar = rt_max_boxcar(p);
    return config;
}

/// Counters of every FDMTBoxcar point: `config` as requested, `input_bytes`
/// of one block.
inline void set_search_counters(benchmark::State& state,
                                const algorithms::FDMTBoxcar& search,
                                const BoxcarConfig& config,
                                SizeType input_bytes) {
    const auto& plan  = search.get_plan();
    const auto planes = search.get_search_plans();
    const auto engine = search.get_memory_usage().total();
    SizeType rows     = 0;
    for (const auto& plane : planes) {
        rows += plane.dm_grid.size();
    }
    state.counters["realtime_factor"] = benchmark::Counter(
        static_cast<double>(plan.get_nsamps()) * plan.get_tsamp(),
        benchmark::Counter::kIsIterationInvariantRate);
    state.counters["working_bytes"] = static_cast<double>(engine + input_bytes);
    state.counters["engine_bytes"]  = static_cast<double>(engine);
    state.counters["input_nbits"]   = static_cast<double>(config.input_nbits);
    state.counters["max_boxcar"]    = static_cast<double>(config.max_boxcar);
    state.counters["nwidths"] =
        static_cast<double>(planes.front().widths.size());
    state.counters["subband_depth"] =
        static_cast<double>(plan.get_subband_depth());
    state.counters["screen_mode"]   = static_cast<double>(config.screen_mode);
    state.counters["use_trapezoid"] = config.use_trapezoid ? 1.0 : 0.0;
    state.counters["chunk_nsamps"] =
        static_cast<double>(search.get_chunk_nsamps());
    state.counters["search_rows"] = static_cast<double>(rows);
    state.SetItemsProcessed(
        state.iterations() *
        static_cast<int64_t>(plan.get_nchans() * plan.get_nsamps()));
}

/// Counters of a point on the suite's blocks; `result` is that of its last
/// block.
inline void set_stream_counters(benchmark::State& state,
                                const algorithms::FDMTBoxcar& search,
                                const BoxcarConfig& config,
                                const Point& p,
                                SizeType input_bytes,
                                const CandidateResultView& result,
                                int nthreads) {
    set_counters(state, search.get_plan(), p, nthreads);
    set_search_counters(state, search, config, input_bytes);
    state.counters["fuse_levels"] =
        static_cast<double>(search.get_fuse_levels());
    state.counters["search_latency"] =
        static_cast<double>(search.get_search_latency());
    state.counters["detect_thresh"] = static_cast<double>(config.detect_thresh);
    state.counters["candidates_per_block"] =
        static_cast<double>(result.emitted_count);
    state.counters["total_detected"] =
        static_cast<double>(result.total_detected);
}

/// Counters of a real-time sweep point.
inline void set_rt_counters(benchmark::State& state,
                            const algorithms::FDMTBoxcar& search,
                            const BoxcarConfig& config,
                            SizeType input_bytes) {
    const auto& plan = search.get_plan();
    set_search_counters(state, search, config, input_bytes);
    state.counters["tsamp"]  = plan.get_tsamp();
    state.counters["nsamps"] = static_cast<double>(plan.get_nsamps());
    state.counters["block_s"] =
        static_cast<double>(plan.get_nsamps()) * plan.get_tsamp();
    state.counters["ndms"]   = static_cast<double>(plan.get_dmt_ndms());
    state.counters["dt_max"] = static_cast<double>(plan.get_dt_max());
}

/// Counters of a multibeam point; `state_bytes` is one beam state's size (0
/// if the engine holds the beams itself).
inline void set_multibeam_counters(benchmark::State& state,
                                   const algorithms::FDMTBoxcar& search,
                                   const Point& p,
                                   SizeType nbeams,
                                   SizeType state_bytes,
                                   int nthreads) {
    const auto& plan = search.get_plan();
    set_counters(state, plan, p, nthreads);
    state.counters["nbeams"] = static_cast<double>(nbeams);
    state.counters["subband_depth"] =
        static_cast<double>(plan.get_subband_depth());
    state.counters["input_nbits"] = static_cast<double>(p.nbits);
    state.counters["engine_bytes"] =
        static_cast<double>(search.get_memory_usage().total());
    state.counters["beam_state_bytes"] = static_cast<double>(state_bytes);
    state.counters["total_state_bytes"] =
        static_cast<double>(state_bytes * nbeams);
    state.counters["chunk_nsamps"] =
        static_cast<double>(search.get_chunk_nsamps());
    state.counters["realtime_factor"] = benchmark::Counter(
        static_cast<double>(p.nsamps) * kTsamp * static_cast<double>(nbeams),
        benchmark::Counter::kIsIterationInvariantRate);
    state.SetItemsProcessed(state.iterations() *
                            static_cast<int64_t>(nbeams * kNchans * p.nsamps));
}

/// Fill `nbytes` of host packed 4-bit or 8-bit Gaussian noise (seed 42).
inline std::vector<uint8_t> make_cpu_packed_noise(SizeType nbytes,
                                                  SizeType nbits) {
    std::vector<uint8_t> buf(nbytes);
    std::mt19937 random(42);
    std::normal_distribution<float> noise;
    if (nbits == 4) {
        for (auto& x : buf) {
            const auto lo = static_cast<uint8_t>(std::clamp(
                std::round(7.0F + 2.0F * noise(random)), 0.0F, 15.0F));
            const auto hi = static_cast<uint8_t>(std::clamp(
                std::round(7.0F + 2.0F * noise(random)), 0.0F, 15.0F));
            x             = static_cast<uint8_t>(lo | (hi << 4U));
        }
    } else {
        for (auto& x : buf) {
            x = static_cast<uint8_t>(std::clamp(
                std::round(127.0F + 12.0F * noise(random)), 0.0F, 255.0F));
        }
    }
    return buf;
}

/// Total warm-up samples needed so every boxcar plane window is full.
inline uint64_t
boxcar_warmup_samples(std::span<const plans::BoxcarPlanePlan> planes) {
    uint64_t warmup = 1;
    for (const auto& plane : planes) {
        for (const auto support : plane.warmup_samples) {
            warmup = std::max(warmup, support + plane.widths.back() - 1);
        }
    }
    return warmup;
}

/// Unset defaults to {kAuto} (kKadane on CPU, kPrefix on GPU) with no name
/// suffix so published suite names stay unchanged; "auto" runs kAuto with an
/// explicit "/screen:auto" suffix.
inline std::vector<BoxcarScreenMode> boxcar_screen_modes() {
    const char* env = std::getenv("DMT_BENCH_SCREEN"); // NOLINT
    if (env == nullptr || *env == '\0') {
        return {BoxcarScreenMode::kAuto};
    }
    const std::string_view spec(env);
    if (spec == "all") {
        return {BoxcarScreenMode::kPrefix, BoxcarScreenMode::kKadane,
                BoxcarScreenMode::kNone};
    }
    auto modes = split_csv_unique<BoxcarScreenMode>(spec, parse_screen_mode);
    if (modes.empty()) {
        throw std::invalid_argument("DMT_BENCH_SCREEN must not be empty");
    }
    return modes;
}

/// Trapezoid filter toggle: DMT_BENCH_TRAPEZOID ("0", "1" or "both"; default
/// {false}).
inline std::vector<bool> boxcar_trapezoid_modes() {
    const char* env = std::getenv("DMT_BENCH_TRAPEZOID"); // NOLINT
    const std::string_view spec(env != nullptr ? env : "");
    if (spec.empty() || spec == "0") {
        return {false};
    }
    if (spec == "1") {
        return {true};
    }
    if (spec == "both") {
        return {false, true};
    }
    throw std::invalid_argument(
        fmt::format("DMT_BENCH_TRAPEZOID={}: expected 0, 1 or both", spec));
}

/// True when DMT_BENCH_THRESH was explicitly set in the environment.
inline bool boxcar_thresh_explicit() {
    const char* env = std::getenv("DMT_BENCH_THRESH"); // NOLINT
    return env != nullptr && *env != '\0';
}

/// Detection threshold sweep: DMT_BENCH_THRESH (comma-separated floats;
/// unset defaults to {6.0} with no name suffix).
inline std::vector<float> boxcar_thresh_modes() {
    const char* env = std::getenv("DMT_BENCH_THRESH"); // NOLINT
    if (env == nullptr || *env == '\0') {
        return {6.0F};
    }
    const std::string_view spec(env);
    auto out = split_csv_unique<float>(spec, [&](std::string_view token) {
        const float v = std::stof(std::string(token));
        if (v <= 0.0F) {
            throw std::invalid_argument(
                fmt::format("DMT_BENCH_THRESH={}: expected > 0", spec));
        }
        return v;
    });
    if (out.empty()) {
        throw std::invalid_argument("DMT_BENCH_THRESH must not be empty");
    }
    return out;
}

/// Name suffix for non-default or explicitly requested screen/trapezoid/thresh
/// modes.
inline std::string boxcar_mode_suffix(BoxcarScreenMode mode,
                                      bool trapezoid      = false,
                                      float detect_thresh = 6.0F) {
    std::string suffix;
    if (trapezoid) {
        suffix += "/trapezoid";
    }
    if (boxcar_screen_explicit() || mode != BoxcarScreenMode::kAuto) {
        suffix += fmt::format("/screen:{}", screen_mode_name(mode));
    }
    if (boxcar_thresh_explicit() || detect_thresh != 6.0F) {
        suffix += fmt::format("/thresh:{:g}", detect_thresh);
    }
    return suffix;
}

} // namespace dmt::bench_suite
