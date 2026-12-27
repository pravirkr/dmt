#pragma once

// GUPPI baseband search matrix section of the published suite
// (dmt_bench_suite, run_suite.py --suite cfdmt_boxcar):
//
// Production geometry: stitched GBT 820 MHz GUPPI band (96 x 2.9296875 MHz,
// 660.84-942.09 MHz, int8 FTPRI descending + lower sideband, DM 500 + dDM,
// dt_step = 1, max_boxcar = 128, wtsp = 1.5, detect_thresh = 8.0):
//   1. single   : single-stage skewed CohFDMTBoxcar over (n_p, dDM)
//   2. twostage : BasebandDechirp(500) + CohFDMTBoxcar(0, dDM) over (n_p, dDM)
//   3. filterbank : BasebandFilterbank RFI/diagnostic views on a 2^19 block
//   4. dense_ref  : CohFDMT dt_step = 1 reference points (L-band & GBT 820)
//
// Names (parsed by bench/scripts/plot_cfdmt_boxcar.py):
//   "cfdmt_boxcar/single/<backend>/np:<n>/dmw:<w>"
//   "cfdmt_boxcar/twostage/<backend>/np:<n>/dmw:<w>"
//   "cfdmt_boxcar/filterbank/<backend>/view:<name>"
//   "cfdmt_boxcar/dense_ref/<backend>/cfg:<name>"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>

#include "dmt/algorithms/baseband_dechirp.hpp"
#include "dmt/algorithms/baseband_filterbank.hpp"
#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/algorithms/cfdmt_boxcar.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "suite_common.hpp"

namespace dmt::bench_suite::cfdmt_boxcar {

inline constexpr float kFCenter      = 801.46484375F;
inline constexpr float kBwSub        = 1500.0F / 512.0F;
inline constexpr SizeType kNsub      = 96;
inline constexpr float kDmMin        = 500.0F;
inline constexpr SizeType kMaxBoxcar = 128;
inline constexpr float kWtsp         = 1.5F;
inline constexpr float kDetectThresh = 8.0F;
inline constexpr SizeType kGuppiBlk  = SizeType{1} << 19; // 524,288 samples

inline BasebandFormat guppi_format() {
    return BasebandFormat{.order          = "FTPRI",
                          .nbits          = 8,
                          .is_signed      = true,
                          .descending     = true,
                          .lower_sideband = true};
}

inline BoxcarConfig boxcar_config() {
    return BoxcarConfig{.max_boxcar    = kMaxBoxcar,
                        .wtsp          = kWtsp,
                        .detect_thresh = kDetectThresh};
}

inline double tbin_s() { return 1.0 / (static_cast<double>(kBwSub) * 1.0E6); }

inline float tp_for_np(SizeType n_p) {
    return static_cast<float>(static_cast<double>(n_p) * tbin_s());
}

struct MatrixPoint {
    SizeType n_p;
    SizeType dm_width;
};

struct FilterbankView {
    std::string_view name;
    SizeType n_v;
    SizeType tscrunch;
};

struct DenseRefPoint {
    std::string_view name;
    float f_center;
    float bw_sub;
    SizeType nsub;
    float t_p;
    float dm_min;
    float dm_max;
    bool skewed_input;
    BasebandFormat format;
};

/// Every DM width at each of `nps` samples per t_p.
inline std::vector<MatrixPoint>
matrix_points(std::initializer_list<SizeType> nps) {
    std::vector<MatrixPoint> pts;
    for (const auto n_p : nps) {
        for (const auto dmw : {SizeType{20}, SizeType{5}, SizeType{2}}) {
            pts.push_back({.n_p = n_p, .dm_width = dmw});
        }
    }
    return pts;
}

inline std::vector<FilterbankView> filterbank_views() {
    return {
        {.name = "time_3072", .n_v = 32, .tscrunch = 128},
        {.name = "time_768", .n_v = 8, .tscrunch = 128},
        {.name = "line_4096", .n_v = 4096, .tscrunch = 0},
    };
}

inline std::vector<DenseRefPoint> dense_ref_points() {
    return {
        {.name         = "lband_dt1",
         .f_center     = 1406.25F,
         .bw_sub       = kBwSub,
         .nsub         = 64,
         .t_p          = 10.0E-6F,
         .dm_min       = 50.0F,
         .dm_max       = 60.0F,
         .skewed_input = false,
         .format       = BasebandFormat{.order = "FTPRI", .nbits = 8}},
        {.name         = "gbt820_dt1",
         .f_center     = kFCenter,
         .bw_sub       = kBwSub,
         .nsub         = kNsub,
         .t_p          = tp_for_np(32),
         .dm_min       = kDmMin,
         .dm_max       = kDmMin + 20.0F,
         .skewed_input = true,
         .format       = guppi_format()},
    };
}

inline CohFDMTBoxcarConfig make_single_config(const MatrixPoint& p,
                                              SizeType budget) {
    return CohFDMTBoxcarConfig{
        .cfdmt =
            CohFDMTConfig{.f_center  = kFCenter,
                          .bw_sub    = kBwSub,
                          .nsub      = kNsub,
                          .t_p       = tp_for_np(p.n_p),
                          .dm_min    = kDmMin,
                          .dm_max    = kDmMin + static_cast<float>(p.dm_width),
                          .dt_step   = 1,
                          .normalize = true,
                          .skewed_input     = true,
                          .max_memory_bytes = budget,
                          .format           = guppi_format()},
        .boxcar = boxcar_config()};
}

inline CohFDMTBoxcarConfig make_stage2_config(const MatrixPoint& p,
                                              SizeType budget) {
    return CohFDMTBoxcarConfig{
        .cfdmt =
            CohFDMTConfig{.f_center         = kFCenter,
                          .bw_sub           = kBwSub,
                          .nsub             = kNsub,
                          .t_p              = tp_for_np(p.n_p),
                          .dm_min           = 0.0F,
                          .dm_max           = static_cast<float>(p.dm_width),
                          .dt_step          = 1,
                          .normalize        = true,
                          .skewed_input     = false,
                          .max_memory_bytes = budget,
                          .format =
                              algorithms::BasebandDechirp::get_output_format()},
        .boxcar = boxcar_config()};
}

inline BasebandDechirpConfig make_dechirp_config(SizeType out_nsamps) {
    const SizeType blk =
        out_nsamps == 0 ? 0
                        : algorithms::BasebandDechirp::required_block_nsamps(
                              kFCenter, kBwSub, kNsub, kDmMin, out_nsamps);
    return BasebandDechirpConfig{.f_center     = kFCenter,
                                 .bw_sub       = kBwSub,
                                 .nsub         = kNsub,
                                 .dm_ref       = kDmMin,
                                 .block_nsamps = blk,
                                 .format       = guppi_format()};
}

inline BasebandFilterbankConfig
make_filterbank_config(const FilterbankView& v) {
    return BasebandFilterbankConfig{.f_center     = kFCenter,
                                    .bw_sub       = kBwSub,
                                    .nsub         = kNsub,
                                    .block_nsamps = kGuppiBlk,
                                    .n_v          = v.n_v,
                                    .tscrunch     = v.tscrunch,
                                    .per_pol      = false,
                                    .format       = guppi_format()};
}

inline CohFDMTConfig make_dense_config(const DenseRefPoint& p,
                                       SizeType budget) {
    return CohFDMTConfig{.f_center         = p.f_center,
                         .bw_sub           = p.bw_sub,
                         .nsub             = p.nsub,
                         .t_p              = p.t_p,
                         .dm_min           = p.dm_min,
                         .dm_max           = p.dm_max,
                         .dt_step          = 1,
                         .normalize        = true,
                         .skewed_input     = p.skewed_input,
                         .max_memory_bytes = budget,
                         .format           = p.format};
}

inline std::string single_name(std::string_view backend, const MatrixPoint& p) {
    return fmt::format("cfdmt_boxcar/single/{}/np:{}/dmw:{}", backend, p.n_p,
                       p.dm_width);
}

inline std::string twostage_name(std::string_view backend,
                                 const MatrixPoint& p) {
    return fmt::format("cfdmt_boxcar/twostage/{}/np:{}/dmw:{}", backend, p.n_p,
                       p.dm_width);
}

inline std::string filterbank_name(std::string_view backend,
                                   const FilterbankView& v) {
    return fmt::format("cfdmt_boxcar/filterbank/{}/view:{}", backend, v.name);
}

inline std::string dense_ref_name(std::string_view backend,
                                  const DenseRefPoint& p) {
    return fmt::format("cfdmt_boxcar/dense_ref/{}/cfg:{}", backend, p.name);
}

/// Deterministic white complex noise (mean 0, unit real/imag variance).
inline std::vector<ComplexType> make_complex_input(SizeType n) {
    std::vector<ComplexType> v(n);
    unsigned x        = 98765U;
    const auto next_u = [&]() {
        x = (x * 1664525U) + 1013904223U;
        // Uniform in [-sqrt(3), sqrt(3)] -> variance 1.0.
        return ((static_cast<float>(x >> 8) / 8388608.0F) - 1.0F) * 1.7320508F;
    };
    for (auto& z : v) {
        z = ComplexType{next_u(), next_u()};
    }
    return v;
}

/// `fused`: the engine runs the fused coherent kernel (GPU only).
inline void set_boxcar_counters(benchmark::State& state,
                                const plans::CohFDMTPlan& plan,
                                SizeType n_p,
                                SizeType dmw,
                                SizeType engine_bytes,
                                SizeType cands,
                                double data_s,
                                int nthreads,
                                bool fused = false) {
    state.counters["rtf"] = benchmark::Counter(
        data_s, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["data_s"] = data_s;
    state.counters["block_s"] =
        static_cast<double>(plan.get_block_nsamps()) * plan.get_tbin();
    state.counters["stride_s"] =
        static_cast<double>(plan.get_stride_nsamps()) * plan.get_tbin();
    state.counters["efficiency"] =
        static_cast<double>(plan.get_stride_nsamps()) /
        static_cast<double>(plan.get_block_nsamps());
    state.counters["np"]       = static_cast<double>(n_p);
    state.counters["tsamp_us"] = plan.get_tsamp() * 1.0E6;
    state.counters["dmw"]      = static_cast<double>(dmw);
    state.counters["nchans"]   = static_cast<double>(plan.get_nchans());
    state.counters["ndm"]      = static_cast<double>(plan.get_ndm());
    state.counters["ndm_coh"]  = static_cast<double>(plan.get_ndm_coh());
    state.counters["mbin"]     = static_cast<double>(plan.get_mbin());
    state.counters["nbin"]     = static_cast<double>(plan.get_nbin());
    state.counters["nfft"]     = static_cast<double>(plan.get_nfft());
    state.counters["fused"]    = fused ? 1.0 : 0.0;
    state.counters["cands"]    = static_cast<double>(cands);
    state.counters["engine_mib"] =
        static_cast<double>(engine_bytes) / (1024.0 * 1024.0);
    state.counters["nthreads"] = static_cast<double>(nthreads);
}

/// Skips a single-stage point whose engine is estimated over the budget.
inline bool skip_over_search_budget(benchmark::State& state,
                                    SizeType engine_bytes,
                                    SizeType budget) {
    if (engine_bytes <= budget) {
        return false;
    }
    state.SkipWithError(
        fmt::format("skipped: needs {:.2f} GiB, over {:.1f} GiB budget",
                    static_cast<double>(engine_bytes) / 1.073741824E9,
                    static_cast<double>(budget) / 1.073741824E9));
    return true;
}

/// Counters of a dense_ref point.
inline void set_dense_counters(benchmark::State& state,
                               const algorithms::CohFDMT& search,
                               int nthreads) {
    const auto& plan = search.get_plan();
    const double data_s =
        static_cast<double>(plan.get_stride_nsamps()) * plan.get_tbin();
    state.counters["rtf"] = benchmark::Counter(
        data_s, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["data_s"] = data_s;
    state.counters["block_s"] =
        static_cast<double>(plan.get_block_nsamps()) * plan.get_tbin();
    state.counters["efficiency"] =
        static_cast<double>(plan.get_stride_nsamps()) /
        static_cast<double>(plan.get_block_nsamps());
    state.counters["nchans"]  = static_cast<double>(plan.get_nchans());
    state.counters["ndm"]     = static_cast<double>(plan.get_ndm());
    state.counters["ndm_coh"] = static_cast<double>(plan.get_ndm_coh());
    state.counters["mbin"]    = static_cast<double>(plan.get_mbin());
    state.counters["engine_mib"] =
        static_cast<double>(search.get_memory_usage().total()) /
        (1024.0 * 1024.0);
    state.counters["nthreads"] = static_cast<double>(nthreads);
}

/// Counters of a filterbank point.
inline void set_filterbank_counters(benchmark::State& state,
                                    const algorithms::BasebandFilterbank& fb,
                                    int nthreads) {
    const double data_s =
        static_cast<double>(fb.get_block_nsamps()) * fb.get_tbin();
    state.counters["rtf"] = benchmark::Counter(
        data_s, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["data_s"]   = data_s;
    state.counters["nchans"]   = static_cast<double>(fb.get_nchans());
    state.counters["ntime"]    = static_cast<double>(fb.get_output_nsamps());
    state.counters["n_v"]      = static_cast<double>(fb.get_n_v());
    state.counters["tscrunch"] = static_cast<double>(fb.get_tscrunch());
    state.counters["engine_mib"] =
        static_cast<double>(fb.get_memory_usage().total()) / (1024.0 * 1024.0);
    state.counters["output_mib"] =
        static_cast<double>(fb.get_memory_usage().output) / (1024.0 * 1024.0);
    state.counters["nthreads"] = static_cast<double>(nthreads);
}

/// The two engines of a two-stage point. The dechirp stage is sized to
/// produce k_stage2 strides of the search per call, with k_stage2 >= 1 the
/// smallest that fills one of its natural (auto-sized) steps.
struct TwoStage {
    algorithms::CohFDMTBoxcar search;
    SizeType k_stage2;
    algorithms::BasebandDechirp dechirp;

    TwoStage(const CohFDMTBoxcarConfig& search_cfg,
             const BasebandDechirpConfig& dechirp_auto,
             Exec exec)
        : search(search_cfg, exec),
          k_stage2(calls_per_dechirp(search, dechirp_auto, exec)),
          dechirp(make_dechirp_config(dechirp_nsamps()), exec) {}

    /// Complex samples per subband that one dechirp call produces.
    [[nodiscard]] SizeType dechirp_nsamps() const {
        return k_stage2 * search.get_plan().get_stride_nsamps();
    }

private:
    static SizeType calls_per_dechirp(const algorithms::CohFDMTBoxcar& search,
                                      const BasebandDechirpConfig& dechirp_auto,
                                      Exec exec) {
        const SizeType stride = search.get_plan().get_stride_nsamps();
        // A temporary: only the engines a pipeline holds count as peak memory.
        const SizeType step =
            algorithms::BasebandDechirp(dechirp_auto, exec).get_step_nsamps();
        return std::max<SizeType>(1, (step + stride - 1) / stride);
    }
};

/// The engines of a two-stage point, or nothing (the point is skipped) if
/// they exceed the suite budget together.
inline std::optional<TwoStage>
make_twostage(benchmark::State& state, const MatrixPoint& p, Exec exec) {
    const SizeType budget   = engine_budget();
    const auto dechirp_auto = make_dechirp_config(0);
    const auto dechirp_mem =
        algorithms::BasebandDechirp::estimate_memory(dechirp_auto, exec)
            .total();
    if (dechirp_mem >= budget) {
        state.SkipWithError("skipped: dechirp stage exceeds memory budget");
        return std::nullopt;
    }
    const auto search_cfg = make_stage2_config(p, budget - dechirp_mem);
    const auto est =
        algorithms::CohFDMTBoxcar::estimate_memory(search_cfg, exec);
    if (est.budgeted() + dechirp_mem > budget) {
        state.SkipWithError("skipped: two-stage exceeds memory budget");
        return std::nullopt;
    }
    return std::optional<TwoStage>(std::in_place, search_cfg, dechirp_auto,
                                   exec);
}

/// Counters of a two-stage point; `search_bytes` is the search engine's
/// memory.
inline void set_twostage_counters(benchmark::State& state,
                                  const TwoStage& stages,
                                  const MatrixPoint& p,
                                  SizeType search_bytes,
                                  SizeType cands,
                                  double stage1_ms,
                                  double stage2_ms,
                                  int nthreads,
                                  bool fused = false) {
    const auto& plan    = stages.search.get_plan();
    const auto& dechirp = stages.dechirp;
    const double data_s =
        static_cast<double>(stages.dechirp_nsamps()) * plan.get_tbin();
    const SizeType dechirp_bytes = dechirp.get_memory_usage().total();
    set_boxcar_counters(state, plan, p.n_p, p.dm_width,
                        dechirp_bytes + search_bytes, cands, data_s, nthreads,
                        fused);
    state.counters["stage1_ms"] = stage1_ms;
    state.counters["stage2_ms"] = stage2_ms;
    state.counters["k_stage2"]  = static_cast<double>(stages.k_stage2);
    state.counters["dc_mib"] =
        static_cast<double>(dechirp_bytes) / (1024.0 * 1024.0);
    state.counters["s2_mib"] =
        static_cast<double>(search_bytes) / (1024.0 * 1024.0);
    state.counters["dc_nbin"]     = static_cast<double>(dechirp.get_nbin());
    state.counters["dc_noverlap"] = static_cast<double>(dechirp.get_noverlap());
}

} // namespace dmt::bench_suite::cfdmt_boxcar
