#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/common/plans.hpp"
#include "dmt/utils/simulate.hpp"

#include "dmt/boxcar.hpp"
#include "dmt/cfdmt_boxcar.hpp"
#include "dmt/cfdmt_common.hpp"
#include "dmt/engines.hpp"
#include "dmt/fdmt_box_weights.hpp"

#include "cfdmt_behaviour.hpp"

// Internal: the stateless CohFDMT block search (CohFDMTBlockSearch),
// checks shared by the CPU and GPU tests: each check_*() runs one scenario
// on the backend of its Exec.

namespace dmt::test::cfdmt_boxcar_cases {

using algorithms::detail::CohFDMTBlockSearch;
using plans::CohFDMTPlan;
using Access = plans::detail::CohFDMTPlanAccess;

inline std::vector<uint8_t> pack_block(const CohFDMTPlan& plan,
                                       const std::vector<ComplexType>& v,
                                       SizeType total,
                                       SizeType t_begin) {
    return utils::pack_baseband(v, plan.get_nsub(), total, plan.get_format(),
                                1.0F, 0, 0, t_begin, plan.get_block_nsamps());
}

inline CandidateResultView search_block(CohFDMTBlockSearch& s,
                                        const std::vector<uint8_t>& bytes,
                                        uint64_t first,
                                        bool drop_lead,
                                        const CohFDMTMask& mask = {}) {
    const std::span<const uint8_t> group(bytes);
    return s.search(std::span(&group, 1), first, drop_lead, mask);
}

inline std::vector<float> dense_block(const Exec& exec,
                                      const CohFDMTPlan& plan,
                                      const std::vector<uint8_t>& bytes,
                                      std::span<const uint8_t> kill   = {},
                                      std::span<const SizeType> valid = {}) {
    algorithms::detail::CohFDMTEngineConfig cfg;
    cfg.exec      = exec;
    cfg.kill_mask = std::vector<uint8_t>(kill.begin(), kill.end());
#ifdef DMT_ENABLE_GPU
    auto engine = exec.backend == Backend::kCPU
                      ? algorithms::detail::make_cfdmt_cpu(plan, cfg)
                      : algorithms::detail::make_cfdmt_gpu(plan, cfg);
#else
    auto engine = algorithms::detail::make_cfdmt_cpu(plan, cfg);
#endif
    const std::span<const uint8_t> group(bytes);
    std::vector<float> dmt(plan.get_dmt_size());
    engine->execute(std::span(&group, 1), dmt, {}, valid);
    return dmt;
}

// S/N of every (row, window end, width) of one dense block, from prefix
// sums in double, with the plan's variance grid.
class DenseSnr {
public:
    DenseSnr(const CohFDMTPlan& plan,
             const std::vector<float>& dmt,
             const std::vector<uint32_t>& widths,
             float noise_sigma,
             std::span<const uint8_t> live = {})
        : m_nout(plan.get_output_nsamps()),
          m_nfine(plan.get_ndm_fine()),
          m_widths(widths) {
        const auto ndm = plan.get_ndm();
        m_cs.resize(ndm * (m_nout + 1));
        for (SizeType r = 0; r < ndm; ++r) {
            double acc             = 0.0;
            m_cs[r * (m_nout + 1)] = 0.0;
            for (SizeType j = 0; j < m_nout; ++j) {
                acc += static_cast<double>(dmt[(r * m_nout) + j]);
                m_cs[(r * (m_nout + 1)) + j + 1] = acc;
            }
        }
        const bool norm    = plan.get_config().normalize;
        const auto n_block = static_cast<double>(plan.get_msamp());
        for (const auto w : widths) {
            const auto g = plan.get_effective_variance_grid(w, live);
            const double scale_block =
                norm ? std::max(0.0, 1.0 - (static_cast<double>(w) / n_block))
                     : 1.0;
            std::vector<double> inv(m_nfine);
            for (SizeType r = 0; r < m_nfine; ++r) {
                inv[r] =
                    1.0 / (static_cast<double>(noise_sigma) *
                           std::sqrt(static_cast<double>(g[r]) * scale_block));
            }
            m_inv.push_back(std::move(inv));
        }
    }
    // Window of width index f ending at local sample `end` (inclusive).
    [[nodiscard]] double snr(SizeType row, SizeType end, SizeType f) const {
        const SizeType w = m_widths[f];
        const double* c  = m_cs.data() + (row * (m_nout + 1));
        return (c[end + 1] - c[end + 1 - w]) * m_inv[f][row % m_nfine];
    }
    [[nodiscard]] SizeType nout() const noexcept { return m_nout; }

private:
    SizeType m_nout;
    SizeType m_nfine;
    std::vector<uint32_t> m_widths;
    std::vector<double> m_cs;
    std::vector<std::vector<double>> m_inv;
};

using Key = std::tuple<uint32_t, uint64_t, uint32_t>; // row, end, filter

// CohFDMT block search equals thresholding the dense output.
inline void check_dense_agreement(const Exec& exec) {
    auto cfg         = test::cfdmt::small_config();
    cfg.block_nsamps = SizeType{1} << 17U;
    BoxcarConfig bc{.max_boxcar = 64, .detect_thresh = 5.0F};
    bc.peak_mode       = PeakFindingMode::kAllAboveThreshold;
    const auto plan    = Access::make(cfg, bc.max_boxcar - 1);
    const auto total   = plan.get_block_nsamps();
    const double dm    = plan.get_dm_grid_coh()[2];
    const double t_ref = plan.get_output_time_offset() +
                         (2000.0 * static_cast<double>(plan.get_tsamp()));
    const utils::BasebandPulse pulse{
        .dm        = dm,
        .t_arrival = t_ref - test::cfdmt::disp(dm, plan.get_f_ref()),
        .fluence   = 3e4,
        .width     = 20.0 * static_cast<double>(plan.get_tsamp())};
    const auto v =
        utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, total,
                                 std::span(&pulse, 1), 16.0F, 9, 1);
    const auto bytes = pack_block(plan, v, total, 0);
    const auto dense = dense_block(exec, plan, bytes);
    for (const auto mode :
         {BoxcarScreenMode::kPrefix, BoxcarScreenMode::kKadane,
          BoxcarScreenMode::kNone}) {
        CAPTURE(static_cast<int>(mode));
        bc.screen_mode = mode;
        CohFDMTBlockSearch search(plan, bc, exec);
        const auto& widths = search.planes()[0].widths;
        const DenseSnr ref(plan, dense, widths, bc.noise_sigma);
        const auto res = search_block(search, bytes, 0, false);
        REQUIRE_FALSE(res.overflowed());
        CHECK(res.input_sample_begin == 0);
        CHECK(res.input_nsamps == plan.get_output_nsamps());
        // Every candidate's S/N is its dense window's.
        std::set<Key> got;
        double worst = 0.0;
        for (const auto& c : res.candidates) {
            const double s = ref.snr(c.dm_idx, c.peak_sample, c.filter_idx);
            worst = std::max(worst, std::abs(s - static_cast<double>(c.snr)) /
                                        std::abs(s));
            CHECK(c.width == widths[c.filter_idx]);
            CHECK(c.dm == plan.get_dm_grid_final()[c.dm_idx]);
            got.insert({c.dm_idx, c.peak_sample, c.filter_idx});
        }
        INFO("largest relative S/N difference " << worst);
        CHECK(worst < 1.0E-4);
        // Same set as the dense windows above threshold, away from it.
        const double thr = bc.detect_thresh;
        SizeType missing = 0;
        SizeType extra   = 0;
        SizeType dense_n = 0;
        for (SizeType row = 0; row < plan.get_ndm(); ++row) {
            for (SizeType f = 0; f < widths.size(); ++f) {
                for (SizeType e = widths[f] - 1; e < ref.nout(); ++e) {
                    const double s = ref.snr(row, e, f);
                    const bool have =
                        got.contains({static_cast<uint32_t>(row), e,
                                      static_cast<uint32_t>(f)});
                    dense_n += s > thr ? 1 : 0;
                    missing += (s > thr * (1.0 + 1.0E-5) && !have) ? 1 : 0;
                    extra += (s < thr * (1.0 - 1.0E-5) && have) ? 1 : 0;
                }
            }
        }
        CAPTURE(dense_n, got.size());
        CHECK(dense_n > 100); // the pulse and some noise
        CHECK(missing == 0);
        CHECK(extra == 0);
    }
}

// Block 1 of a stream (its lead-in dropped) with channels killed, by the
// constructor mask (one entry in `kills`) or by each block's per-call
// mask (one search, a block per mask): the candidates are the dense
// windows that end in its core, at the S/N of the masked variance.
inline void check_masked_blocks(const Exec& exec,
                                const std::vector<std::vector<uint8_t>>& kills,
                                bool per_call) {
    auto cfg         = test::cfdmt::small_config();
    cfg.block_nsamps = SizeType{1} << 17U;
    BoxcarConfig bc{.max_boxcar = 64, .detect_thresh = 5.0F};
    bc.peak_mode        = PeakFindingMode::kAllAboveThreshold;
    const SizeType lead = bc.max_boxcar - 1;
    const auto plan     = Access::make(cfg, lead);
    const auto core     = plan.get_stride_nsamps() / plan.get_n_p();
    const auto total    = plan.get_block_nsamps() + plan.get_stride_nsamps();
    const double dm     = plan.get_dm_grid_coh()[1];
    const double t_ref =
        plan.get_output_time_offset() + (static_cast<double>(core + lead + 10) *
                                         static_cast<double>(plan.get_tsamp()));
    const utils::BasebandPulse pulse{
        .dm        = dm,
        .t_arrival = t_ref - test::cfdmt::disp(dm, plan.get_f_ref()),
        .fluence   = 5e3};
    const auto v =
        utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, total,
                                 std::span(&pulse, 1), 16.0F, 13, 1);
    const auto bytes = pack_block(plan, v, total, plan.get_stride_nsamps());
    REQUIRE((per_call || kills.size() == 1));
    CohFDMTBlockSearch search(plan, bc, exec,
                              per_call ? std::span<const uint8_t>{}
                                       : std::span<const uint8_t>(kills[0]));
    const auto& widths = search.planes()[0].widths;
    for (const auto& kill : kills) {
        CAPTURE(std::ranges::count(kill, uint8_t{0}), kill.front());
        const auto dense = dense_block(exec, plan, bytes, kill);
        const DenseSnr ref(plan, dense, widths, bc.noise_sigma, kill);
        const uint64_t first = core;
        const auto res = search_block(search, bytes, first, true,
                                      per_call ? CohFDMTMask{.channel = kill}
                                               : CohFDMTMask{});
        REQUIRE_FALSE(res.overflowed());
        CHECK(std::ranges::equal(search.block_live(), kill));
        CHECK(search.block_noise() == per_call);
        CHECK(res.input_sample_begin == first + lead);
        CHECK(res.input_nsamps == core);
        std::set<Key> got;
        double worst = 0.0;
        for (const auto& c : res.candidates) {
            REQUIRE(c.peak_sample >= first + lead);
            const SizeType e = c.peak_sample - first;
            const double s   = ref.snr(c.dm_idx, e, c.filter_idx);
            worst = std::max(worst, std::abs(s - static_cast<double>(c.snr)) /
                                        std::abs(s));
            got.insert({c.dm_idx, e, c.filter_idx});
        }
        INFO("largest relative S/N difference " << worst);
        CHECK(worst < 1.0E-4);
        const double thr = bc.detect_thresh;
        SizeType missing = 0;
        SizeType extra   = 0;
        SizeType dense_n = 0;
        for (SizeType row = 0; row < plan.get_ndm(); ++row) {
            for (SizeType f = 0; f < widths.size(); ++f) {
                for (SizeType e = lead; e < ref.nout(); ++e) {
                    const double s = ref.snr(row, e, f);
                    const bool have =
                        got.contains({static_cast<uint32_t>(row), e,
                                      static_cast<uint32_t>(f)});
                    dense_n += s > thr ? 1 : 0;
                    missing += (s > thr * (1.0 + 1.0E-5) && !have) ? 1 : 0;
                    extra += (s < thr * (1.0 - 1.0E-5) && have) ? 1 : 0;
                }
            }
        }
        CAPTURE(dense_n, got.size());
        CHECK(dense_n > 20);
        CHECK(missing == 0);
        CHECK(extra == 0);
    }
}

// CohFDMT block search: a later block with a kill mask.
inline void check_later_masked_block(const Exec& exec) {
    // 10% of the channels killed by the constructor.
    const auto nchans =
        Access::make(test::cfdmt::small_config(), 0).get_nchans();
    std::vector<uint8_t> kill(nchans, 1);
    for (SizeType c = 3; c < kill.size(); c += 10) {
        kill[c] = 0;
    }
    check_masked_blocks(exec, {kill}, false);
}

// Per-call masks of 10% and 25% of the
// channels at the low and at the high edge of the band, one search.
inline void check_per_call_masks(const Exec& exec) {
    const auto nchans =
        Access::make(test::cfdmt::small_config(), 0).get_nchans();
    std::vector<std::vector<uint8_t>> kills;
    for (const SizeType pct : {SizeType{10}, SizeType{25}}) {
        const SizeType n = (nchans * pct) / 100;
        REQUIRE(n > 0);
        std::vector<uint8_t> low(nchans, 1);
        std::vector<uint8_t> high(nchans, 1);
        std::fill_n(low.begin(), n, uint8_t{0});
        std::fill_n(high.end() - static_cast<std::ptrdiff_t>(n), n, uint8_t{0});
        kills.push_back(low);
        kills.push_back(high);
    }
    check_masked_blocks(exec, kills, true);
}

struct Injected {
    double dm;
    SizeType j;   // stream output sample of the pulse's arrival at f_ref
    double width; // Gaussian sigma in output samples
    double fluence = 1e4;
};

// Raw stream holding pulses at stream output samples (plan's frame: stream
// raw sample 0 is block 0's first sample).
inline std::vector<ComplexType> stream_with(const CohFDMTPlan& plan,
                                            const CohFDMTConfig& cfg,
                                            SizeType total,
                                            const std::vector<Injected>& pulses,
                                            float noise,
                                            uint64_t seed) {
    const double ts = plan.get_tsamp();
    std::vector<utils::BasebandPulse> p;
    for (const auto& q : pulses) {
        const double t_ref =
            plan.get_output_time_offset() + (static_cast<double>(q.j) * ts);
        p.push_back(
            {.dm        = q.dm,
             .t_arrival = t_ref - test::cfdmt::disp(q.dm, plan.get_f_ref()),
             .fluence   = q.fluence,
             .width     = q.width * ts});
    }
    return utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, total,
                                    p, noise, seed, 1);
}

// Candidates of `nb` consecutive blocks of `s` (block 0 keeps its lead-in).
inline std::vector<RawCandidate>
search_stream(CohFDMTBlockSearch& s,
              const std::vector<ComplexType>& v,
              SizeType total,
              SizeType nb,
              float scale) {
    const auto& plan = s.plan();
    const auto core  = plan.get_stride_nsamps() / plan.get_n_p();
    std::vector<RawCandidate> out;
    for (SizeType b = 0; b < nb; ++b) {
        const auto bytes = utils::pack_baseband(
            v, plan.get_nsub(), total, plan.get_format(), scale, 0, 0,
            b * plan.get_stride_nsamps(), plan.get_block_nsamps());
        const auto res = search_block(s, bytes, b * core, b > 0);
        REQUIRE_FALSE(res.overflowed());
        out.insert(out.end(), res.candidates.begin(), res.candidates.end());
    }
    return out;
}

inline std::vector<RawCandidate>
near(const std::vector<RawCandidate>& c, SizeType j, SizeType reach) {
    std::vector<RawCandidate> out;
    for (const auto& x : c) {
        if (x.peak_sample + reach >= j && x.peak_sample <= j + reach) {
            out.push_back(x);
        }
    }
    return out;
}

inline const RawCandidate& brightest(const std::vector<RawCandidate>& c) {
    return *std::ranges::max_element(
        c, [](const auto& a, const auto& b) { return a.snr < b.snr; });
}

// CohFDMT block search tiles the stream like one long block.
inline void check_tiling_exact(const Exec& exec) {
    // Tiling in time: three short blocks against one block
    // three cores long. normalize = false and no noise: every output sample
    // depends on its own input only, so both tilings see the same rows.
    auto cfg         = test::cfdmt::small_config();
    cfg.normalize    = false;
    cfg.block_nsamps = SizeType{1} << 17U;
    const BoxcarConfig bc{.max_boxcar = 64, .detect_thresh = 6.0F};
    const SizeType lead = bc.max_boxcar - 1;
    const auto shortp   = Access::make(cfg, lead);
    const auto core     = shortp.get_stride_nsamps() / shortp.get_n_p();
    auto long_cfg       = cfg;
    long_cfg.block_nsamps =
        shortp.get_block_nsamps() + (2 * shortp.get_stride_nsamps());
    const auto longp = Access::make(long_cfg, lead);
    REQUIRE(longp.get_stride_nsamps() == 3 * shortp.get_stride_nsamps());
    REQUIRE(core > 4000);
    const auto& coh = shortp.get_dm_grid_coh();
    REQUIRE(coh.size() >= 4);
    // In the first block's lead-in (kept), inside the cores, and at the
    // boundary of blocks 0 and 1: one ending in block 0's last samples
    // (block 1 drops it from its lead-in) and one starting in block 1's
    // lead-in and peaking in its core (block 0 sees its rising edge).
    const std::vector<Injected> inner{
        {coh[0], 20, 0.0},
        {coh[1], lead + (core / 2), 2.0},
        {coh[3], (2 * core) + lead + (core / 2), 0.0}};
    const std::vector<Injected> edge{{coh[2], core + lead - 30, 0.0},
                                     {coh[1], core + lead + 8, 10.0}};
    auto all = inner;
    all.insert(all.end(), edge.begin(), edge.end());
    const auto total  = longp.get_block_nsamps();
    const auto v      = stream_with(shortp, cfg, total, all, 0.0F, 1);
    const float scale = test::cfdmt::scale_for(v);
    CohFDMTBlockSearch s_short(shortp, bc, exec);
    CohFDMTBlockSearch s_long(longp, bc, exec);
    const auto tiled     = search_stream(s_short, v, total, 3, scale);
    const auto whole     = search_stream(s_long, v, total, 1, scale);
    const SizeType reach = 3 * bc.max_boxcar;
    for (const auto& q : inner) {
        CAPTURE(q.dm, q.j);
        const auto a = near(tiled, q.j, reach);
        const auto b = near(whole, q.j, reach);
        REQUIRE_FALSE(b.empty());
        // Away from the threshold, each candidate of one tiling has one of
        // the other at the same row and width, at its S/N; its peak may
        // move within the box (a flat top of a noiseless pulse is decided
        // by rounding, which differs with the block length on a GPU).
        const auto& widths = s_short.planes()[0].widths;
        const float floor =
            (exec.backend == Backend::kCPU ? 1.001F : 1.5F) * bc.detect_thresh;
        const auto strong = [&](const std::vector<RawCandidate>& v) {
            std::vector<RawCandidate> out;
            for (const auto& c : v) {
                if (c.snr >= floor) {
                    out.push_back(c);
                }
            }
            return out;
        };
        const auto sa = strong(a);
        const auto sb = strong(b);
        REQUIRE_FALSE(sb.empty());
        CHECK(sa.size() == sb.size());
        const auto matched = [&](const std::vector<RawCandidate>& from,
                                 const std::vector<RawCandidate>& to) {
            SizeType bad = 0;
            for (const auto& c : from) {
                const uint64_t max_dt =
                    exec.backend == Backend::kCPU ? 0 : widths[c.filter_idx];
                const bool ok = std::ranges::any_of(to, [&](const auto& d) {
                    const auto dt = c.peak_sample > d.peak_sample
                                        ? c.peak_sample - d.peak_sample
                                        : d.peak_sample - c.peak_sample;
                    return d.dm_idx == c.dm_idx &&
                           d.filter_idx == c.filter_idx && dt <= max_dt &&
                           std::abs(d.snr - c.snr) <= 1.0E-4F * c.snr;
                });
                bad += ok ? 0 : 1;
            }
            return bad;
        };
        CHECK(matched(sa, sb) == 0);
        CHECK(matched(sb, sa) == 0);
    }
    for (const auto& q : edge) {
        CAPTURE(q.dm, q.j);
        const auto a = near(tiled, q.j, reach);
        const auto b = near(whole, q.j, reach);
        REQUIRE_FALSE(b.empty());
        // The true peak is reported exactly once, at its S/N.
        const auto& best = brightest(b);
        SizeType n       = 0;
        for (const auto& c : a) {
            if (c.dm_idx == best.dm_idx && c.peak_sample == best.peak_sample &&
                c.filter_idx == best.filter_idx) {
                ++n;
                CHECK(std::abs(c.snr - best.snr) <= 1.0E-4F * best.snr);
            }
        }
        CHECK(n == 1);
        CHECK(std::abs(brightest(a).snr - best.snr) <= 1.0E-4F * best.snr);
    }
}

// CohFDMT block search tiles noisy blocks within 3 percent.
inline void check_tiling_noisy(const Exec& exec) {
    // Tiling with normalisation: the block statistics differ
    // between the tilings, so compare the brightest S/N of each pulse.
    auto cfg         = test::cfdmt::small_config();
    cfg.block_nsamps = SizeType{1} << 17U;
    const BoxcarConfig bc{.max_boxcar = 64, .detect_thresh = 6.0F};
    const SizeType lead = bc.max_boxcar - 1;
    const auto shortp   = Access::make(cfg, lead);
    const auto core     = shortp.get_stride_nsamps() / shortp.get_n_p();
    auto long_cfg       = cfg;
    long_cfg.block_nsamps =
        shortp.get_block_nsamps() + (2 * shortp.get_stride_nsamps());
    const auto longp = Access::make(long_cfg, lead);
    const auto& coh  = shortp.get_dm_grid_coh();
    const std::vector<Injected> pulses{
        {coh[1], lead + (core / 2), 0.0, 1e4},
        {coh[2], core + lead + (core / 2), 0.0, 5e3},
        {coh[3], (2 * core) + lead + (core / 3), 3.0, 4e6}};
    const auto total = longp.get_block_nsamps();
    const auto v     = stream_with(shortp, cfg, total, pulses, 16.0F, 2);
    CohFDMTBlockSearch s_short(shortp, bc, exec);
    CohFDMTBlockSearch s_long(longp, bc, exec);
    const auto tiled = search_stream(s_short, v, total, 3, 1.0F);
    const auto whole = search_stream(s_long, v, total, 1, 1.0F);
    for (const auto& q : pulses) {
        CAPTURE(q.dm, q.j);
        const auto a = near(tiled, q.j, 3 * bc.max_boxcar);
        const auto b = near(whole, q.j, 3 * bc.max_boxcar);
        REQUIRE_FALSE(a.empty());
        REQUIRE_FALSE(b.empty());
        const auto& x = brightest(a);
        const auto& y = brightest(b);
        CAPTURE(x.snr, y.snr);
        CHECK(y.snr > 15.0F);
        CHECK(std::abs(x.snr - y.snr) <= 0.03F * y.snr);
    }
}

// CohFDMT block search: ownership leaves one copy of a seam DM.
inline void check_seam_ownership(const Exec& exec) {
    // DM seam: a pulse on the seam of trials 1 and 2 is found
    // by rows of both; along the grid order their DMs overlap, the owned
    // rows' do not.
    auto cfg         = test::cfdmt::small_config();
    cfg.normalize    = false;
    cfg.block_nsamps = SizeType{1} << 17U;
    const BoxcarConfig bc{.max_boxcar = 16, .detect_thresh = 6.0F};
    const auto plan = Access::make(cfg, bc.max_boxcar - 1);
    const double seam =
        static_cast<double>(cfg.dm_min) +
        (2.0 *
         (static_cast<double>(cfg.dm_max) - static_cast<double>(cfg.dm_min)) /
         static_cast<double>(plan.get_ndm_coh()));
    const SizeType j = 3000;
    const auto total = plan.get_block_nsamps();
    const auto v     = stream_with(plan, cfg, total, {{seam, j, 0.0}}, 0.0F, 3);
    CohFDMTBlockSearch search(plan, bc, exec);
    const auto cands =
        search_stream(search, v, total, 1, test::cfdmt::scale_for(v));
    const auto& best = brightest(cands);
    const auto nfine = plan.get_ndm_fine();
    const auto& own  = plan.get_row_owned();
    // Rows detecting the pulse (best S/N at least half the brightest), in
    // grid order.
    std::map<uint32_t, float> rows;
    for (const auto& c : cands) {
        auto& x = rows[c.dm_idx];
        x       = std::max(x, c.snr);
    }
    std::vector<double> all;
    std::vector<double> owned;
    std::set<SizeType> trials;
    for (const auto& [row, snr] : rows) {
        if (snr < 0.5F * best.snr) {
            continue;
        }
        const SizeType k = row / nfine;
        trials.insert(k);
        const double dm = plan.get_dm(k, row % nfine);
        all.push_back(dm);
        if (own[row] != 0) {
            owned.push_back(dm);
        }
    }
    REQUIRE(trials.contains(1));
    REQUIRE(trials.contains(2));
    CHECK_FALSE(std::ranges::is_sorted(all)); // the windows overlap
    REQUIRE(owned.size() >= 2);
    for (SizeType i = 1; i < owned.size(); ++i) {
        CHECK(owned[i] > owned[i - 1]);
    }
}

// Q(a, x): the regularised upper incomplete gamma function, by Simpson's
// rule on the density in log space (a test-only helper).
inline double gamma_q(double a, double x) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): the test runs one thread
    const double lg  = std::lgamma(a);
    const double end = x + (60.0 * std::sqrt(a)) + 60.0;
    const int n      = 20000;
    const double h   = (end - x) / n;
    const auto f     = [&](double t) {
        return std::exp(((a - 1.0) * std::log(t)) - t - lg);
    };
    double acc = f(x) + f(end);
    for (int i = 1; i < n; ++i) {
        acc += (i % 2 == 1 ? 4.0 : 2.0) * f(x + (i * h));
    }
    return acc * h / 3.0;
}

// CohFDMT block search false alarms follow the Gamma tail.
inline void check_gamma_false_alarms(const Exec& exec) {
    // Noise only, every window above 6 sigma counted
    // (kAllAboveThreshold). A w-sum of detected power is moment-matched by
    // a Gamma of mean sqrt(2) C w and variance V (C the count grid, V the
    // variance grid): shape kappa = 2 C^2 w^2 / V, and a window exceeds
    // 6 sigma with probability Q(kappa, kappa + 6 sqrt(kappa)). Four
    // channels keep the tail far from Gaussian and the count measurable.
    const CohFDMTConfig cfg{.f_center     = 400.0F,
                            .bw_sub       = 1.0F,
                            .nsub         = 2,
                            .t_p          = 2.0E-6F,
                            .dm_min       = 0.0F,
                            .dm_max       = 20.0F,
                            .block_nsamps = SizeType{1} << 17U,
                            .format       = BasebandFormat{.order = "FTPRI"}};
    BoxcarConfig bc{.max_boxcar = 16, .detect_thresh = 6.0F};
    bc.peak_mode    = PeakFindingMode::kAllAboveThreshold;
    const auto plan = Access::make(cfg, bc.max_boxcar - 1);
    REQUIRE(plan.get_nchans() == 4);
    CohFDMTBlockSearch search(plan, bc, exec);
    const auto& widths = search.planes()[0].widths;
    const auto nfine   = plan.get_ndm_fine();
    const auto nout    = plan.get_output_nsamps();
    const auto count   = plan.get_cumulative_count_grid();
    double per_block   = 0.0;
    for (const auto w : widths) {
        const auto var = plan.get_effective_variance_grid(w);
        for (SizeType r = 0; r < plan.get_ndm(); ++r) {
            const double c = static_cast<double>(count[r % nfine]) * w;
            const double k = 2.0 * c * c / static_cast<double>(var[r % nfine]);
            per_block += gamma_q(k, k + (6.0 * std::sqrt(k))) *
                         static_cast<double>(nout - w + 1);
        }
    }
    const SizeType nblocks = 4;
    uint64_t found         = 0;
    for (SizeType b = 0; b < nblocks; ++b) {
        const auto v = utils::simulate_baseband(
            cfg.f_center, cfg.bw_sub, cfg.nsub, plan.get_block_nsamps(), {},
            16.0F, 100 + b, 1);
        const auto res = search_block(
            search, pack_block(plan, v, plan.get_block_nsamps(), 0), 0, false);
        found += res.total_detected;
    }
    const double expected = per_block * static_cast<double>(nblocks);
    CAPTURE(expected, found, plan.get_ndm(), widths.size());
    REQUIRE(expected > 50.0);
    CHECK(static_cast<double>(found) > expected / 2.0);
    CHECK(static_cast<double>(found) < expected * 2.0);
}

// Sorted (row, peak, filter, S/N) of a block's candidates.
inline std::vector<std::tuple<uint32_t, uint64_t, uint32_t, float>>
sorted_keys(const CandidateResultView& res) {
    std::vector<std::tuple<uint32_t, uint64_t, uint32_t, float>> out;
    for (const auto& c : res.candidates) {
        out.emplace_back(c.dm_idx, c.peak_sample, c.filter_idx, c.snr);
    }
    std::ranges::sort(out);
    return out;
}

// A per-call mask equals the same constructor mask, and channels dead in
// the data equal masking them (per call or at construction), candidate for
// candidate; a declared per_call_masks search with no mask equals a plain
// one. Two blocks of a stream, every screen mode.
inline void check_mask_equivalence(const Exec& exec) {
    auto cfg         = test::cfdmt::small_config();
    cfg.block_nsamps = SizeType{1} << 17U;
    BoxcarConfig bc{.max_boxcar = 64, .detect_thresh = 5.0F};
    bc.peak_mode      = PeakFindingMode::kAllAboveThreshold;
    const auto plan   = Access::make(cfg, bc.max_boxcar - 1);
    const auto core   = plan.get_stride_nsamps() / plan.get_n_p();
    const auto n_p    = plan.get_n_p();
    const auto nchans = plan.get_nchans();
    const SizeType nb = 2;
    const auto total  = plan.get_block_nsamps() + plan.get_stride_nsamps();
    REQUIRE(cfg.nsub >= 4);
    const std::vector<Injected> pulses{
        {plan.get_dm_grid_coh()[1], core / 2, 0.0, 1e4},
        {plan.get_dm_grid_coh()[2], core + (core / 3), 0.0, 1e4}};
    const auto v = stream_with(plan, cfg, total, pulses, 16.0F, 21);
    // 10% of the channels at the low edge; subband 2 silent in the data.
    std::vector<uint8_t> edge(nchans, 1);
    std::fill_n(edge.begin(), nchans / 10, uint8_t{0});
    auto silent = v;
    for (SizeType p = 0; p < 2; ++p) {
        std::fill_n(silent.begin() + static_cast<std::ptrdiff_t>(
                                         ((p * cfg.nsub) + 2) * total),
                    total, ComplexType{});
    }
    std::vector<uint8_t> dead(nchans, 1);
    std::fill_n(dead.begin() + static_cast<std::ptrdiff_t>(2 * n_p), n_p,
                uint8_t{0});
    for (const auto mode :
         {BoxcarScreenMode::kPrefix, BoxcarScreenMode::kKadane,
          BoxcarScreenMode::kNone}) {
        CAPTURE(static_cast<int>(mode));
        bc.screen_mode          = mode;
        auto declared           = bc;
        declared.per_call_masks = true;
        CohFDMTBlockSearch plain(plan, bc, exec);
        CohFDMTBlockSearch ring(plan, declared, exec);
        CohFDMTBlockSearch ctor_edge(plan, bc, exec, edge);
        CohFDMTBlockSearch ctor_dead(plan, bc, exec, dead);
        SizeType seen = 0;
        for (SizeType b = 0; b < nb; ++b) {
            CAPTURE(b);
            const uint64_t first = b * core;
            const bool drop      = b > 0;
            const auto bytes =
                pack_block(plan, v, total, b * plan.get_stride_nsamps());
            const auto quiet =
                pack_block(plan, silent, total, b * plan.get_stride_nsamps());
            // No mask: the declared search's null tables are the planes'.
            const auto a = sorted_keys(search_block(plain, bytes, first, drop));
            CHECK(sorted_keys(search_block(ring, bytes, first, drop)) == a);
            // Edge channels: constructor mask == per-call mask.
            const auto e =
                sorted_keys(search_block(ctor_edge, bytes, first, drop));
            CHECK(sorted_keys(search_block(plain, bytes, first, drop,
                                           {.channel = edge})) == e);
            CHECK(plain.block_noise());
            CHECK(std::ranges::equal(plain.block_live(), edge));
            CHECK(e != a);
            // A silent subband: dead == per-call mask == constructor mask.
            const auto d =
                sorted_keys(search_block(ctor_dead, quiet, first, drop));
            CHECK(sorted_keys(search_block(ring, quiet, first, drop)) == d);
            CHECK(std::ranges::equal(ring.block_live(), dead));
            CHECK(sorted_keys(search_block(ring, quiet, first, drop,
                                           {.channel = dead})) == d);
            seen += a.size() + d.size();
        }
        CHECK(seen > 100);
        // One table set each; the constructor masks need none.
        CHECK(plain.cached_tables() == 1);
        CHECK(ring.cached_tables() == 1);
        CHECK(plain.computed_tables() == 1);
        CHECK_FALSE(ctor_edge.block_noise());
        CHECK_FALSE(ctor_dead.block_noise());
    }
}

// Each fine row's DC gain from the live channels only (the plan's count
// grid restricted to `live`: sum of box weight x box length).
inline std::vector<double> live_count_grid(const CohFDMTPlan& plan,
                                           std::span<const uint8_t> live) {
    const auto& fp      = plan.get_fdmt_plan();
    const auto smearing = fp.get_smearing_grid_final();
    const auto bits     = fp.get_box_fraction_bits();
    const auto nchans   = plan.get_nchans();
    std::vector<double> out(plan.get_ndm_fine(), 0.0);
    for (SizeType i = 0; i < out.size(); ++i) {
        for (SizeType c = 0; c < nchans; ++c) {
            if (live[c] == 0) {
                continue;
            }
            const auto s =
                static_cast<SizeType>(std::lround(smearing[(i * nchans) + c])) +
                1;
            out[i] += std::ldexp(static_cast<double>(
                                     algorithms::detail::box_weight(s, bits)),
                                 -static_cast<int>(bits)) *
                      static_cast<double>(s);
        }
    }
    return out;
}

// Noise only with a different per-call mask in every
// block. The false alarms at 6 sigma follow the Gamma prediction of each
// block's live channels within a factor 2 (as the unmasked test), and the
// rise over the unmasked search on the same noise is the predicted rise
// within a factor 2 (four channels: killing one or two makes the sums less
// Gaussian, so the predicted rise is about 3). The prefix screen keeps the
// test short: the CPU Kadane gate keeps the constructor's bias under
// per-block tables and loosens for masks this large (same candidates).
inline void check_masked_false_alarms(const Exec& exec) {
    const CohFDMTConfig cfg{.f_center     = 400.0F,
                            .bw_sub       = 1.0F,
                            .nsub         = 2,
                            .t_p          = 2.0E-6F,
                            .dm_min       = 0.0F,
                            .dm_max       = 20.0F,
                            .block_nsamps = SizeType{1} << 15U,
                            .format       = BasebandFormat{.order = "FTPRI"}};
    BoxcarConfig bc{.max_boxcar = 16, .detect_thresh = 6.0F};
    bc.peak_mode    = PeakFindingMode::kAllAboveThreshold;
    bc.screen_mode  = BoxcarScreenMode::kPrefix;
    const auto plan = Access::make(cfg, bc.max_boxcar - 1);
    REQUIRE(plan.get_nchans() == 4);
    const std::vector<uint8_t> all(4, 1);
    const auto c_all = live_count_grid(plan, all);
    const auto count = plan.get_cumulative_count_grid();
    for (SizeType r = 0; r < c_all.size(); ++r) {
        CHECK(static_cast<float>(c_all[r]) == count[r]);
    }
    CohFDMTBlockSearch masked(plan, bc, exec);
    CohFDMTBlockSearch plain(plan, bc, exec);
    const auto& widths = masked.planes()[0].widths;
    const auto nfine   = plan.get_ndm_fine();
    const auto nout    = plan.get_output_nsamps();
    const std::vector<std::vector<uint8_t>> masks{
        {0, 1, 1, 1}, {1, 1, 1, 0}, {1, 0, 0, 1}, {0, 1, 1, 0}};
    // Expected false alarms of one block with the channels `live`.
    const auto predict = [&](std::span<const uint8_t> live) {
        const auto cl = live_count_grid(plan, live);
        double sum    = 0.0;
        for (const auto w : widths) {
            const auto var = plan.get_effective_variance_grid(w, live);
            for (SizeType r = 0; r < plan.get_ndm(); ++r) {
                const double c = cl[r % nfine] * w;
                const double k =
                    2.0 * c * c / static_cast<double>(var[r % nfine]);
                sum += gamma_q(k, k + (6.0 * std::sqrt(k))) *
                       static_cast<double>(nout - w + 1);
            }
        }
        return sum;
    };
    const double per_block_0 = predict(all);
    double expected          = 0.0;
    uint64_t found           = 0;
    uint64_t found_0         = 0;
    for (SizeType b = 0; b < masks.size(); ++b) {
        const auto& live = masks[b];
        expected += predict(live);
        const auto v = utils::simulate_baseband(
            cfg.f_center, cfg.bw_sub, cfg.nsub, plan.get_block_nsamps(), {},
            16.0F, 200 + b, 1);
        const auto bytes = pack_block(plan, v, plan.get_block_nsamps(), 0);
        found += search_block(masked, bytes, 0, false, {.channel = live})
                     .total_detected;
        CHECK(std::ranges::equal(masked.block_live(), live));
        found_0 += search_block(plain, bytes, 0, false).total_detected;
    }
    const double expected_0 = per_block_0 * static_cast<double>(masks.size());
    const double rise =
        static_cast<double>(found) / static_cast<double>(found_0);
    const double predicted_rise = expected / expected_0;
    CAPTURE(expected, found, expected_0, found_0, rise, predicted_rise);
    REQUIRE(expected > 50.0);
    REQUIRE(found_0 > 0);
    CHECK(static_cast<double>(found) > expected / 2.0);
    CHECK(static_cast<double>(found) < expected * 2.0);
    CHECK(rise > predicted_rise / 2.0);
    CHECK(rise < predicted_rise * 2.0);
}

// 200 blocks whose masks cycle through five sets
// (so the three kept table sets keep changing): the cache stays at three
// sets and the search's memory does not grow.
inline void check_mask_memory_flat(const Exec& exec) {
    const CohFDMTConfig cfg{.f_center     = 400.0F,
                            .bw_sub       = 1.0F,
                            .nsub         = 2,
                            .t_p          = 2.0E-6F,
                            .dm_min       = 0.0F,
                            .dm_max       = 2.0F,
                            .block_nsamps = SizeType{1} << 13U,
                            .format       = BasebandFormat{.order = "FTPRI"}};
    BoxcarConfig bc{.max_boxcar = 8, .detect_thresh = 4.5F};
    const auto plan = Access::make(cfg, bc.max_boxcar - 1);
    REQUIRE(plan.get_nchans() == 4);
    CohFDMTBlockSearch search(plan, bc, exec);
    const auto v =
        utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                 plan.get_block_nsamps(), {}, 16.0F, 5, 1);
    const auto bytes = pack_block(plan, v, plan.get_block_nsamps(), 0);
    const std::vector<std::vector<uint8_t>> masks{
        {0, 1, 1, 1}, {1, 0, 1, 1}, {1, 1, 0, 1}, {1, 1, 1, 0}, {0, 1, 1, 0}};
    const auto core  = plan.get_stride_nsamps() / plan.get_n_p();
    SizeType after_3 = 0;
    // Each mask's candidates (relative to the block's first sample) from
    // its second use on, when the tables of every mask have been made,
    // dropped and remade: the same block gives the same candidates.
    using Rel = std::tuple<uint32_t, uint64_t, uint32_t, float>;
    std::vector<std::vector<Rel>> first_seen(masks.size());
    SizeType compared = 0;
    for (SizeType b = 0; b < 200; ++b) {
        const auto& m        = masks[b % masks.size()];
        const uint64_t first = b * core;
        const auto res =
            search_block(search, bytes, first, b > 0, {.channel = m});
        std::vector<Rel> rel;
        for (const auto& c : res.candidates) {
            rel.emplace_back(c.dm_idx, c.peak_sample - first, c.filter_idx,
                             c.snr);
        }
        std::ranges::sort(rel);
        auto& ref = first_seen[b % masks.size()];
        if (b >= masks.size() && b < 2 * masks.size()) {
            ref = rel;
        } else if (b >= 2 * masks.size()) {
            REQUIRE(rel == ref);
            compared += rel.size();
        }
        REQUIRE(search.cached_tables() <= CohFDMTBlockSearch::kCacheMasks);
        if (b == 2) {
            after_3 = search.memory_bytes();
        }
        if (b > 2) {
            REQUIRE(search.memory_bytes() == after_3);
        }
    }
    CHECK(compared > 1000);
    CHECK(search.cached_tables() == CohFDMTBlockSearch::kCacheMasks);
    CHECK(search.computed_tables() == 200); // every block missed the cache
}

// A tail block (n_valid raw samples per subband): its candidates are the
// windows of the dense tail output that end in its first
// cfdmt::tail_outputs() samples; a later block's tail that ends within
// the lead-in gives none.
inline void check_tail_dense(const Exec& exec) {
    auto cfg         = test::cfdmt::small_config();
    cfg.block_nsamps = SizeType{1} << 17U;
    BoxcarConfig bc{.max_boxcar = 64, .detect_thresh = 5.0F};
    bc.peak_mode         = PeakFindingMode::kAllAboveThreshold;
    const auto plan      = Access::make(cfg, bc.max_boxcar - 1);
    const auto block     = plan.get_block_nsamps();
    const SizeType n_val = (block / 2) + 37;
    const auto n_out     = ::dmt::cfdmt::tail_outputs(plan, n_val);
    REQUIRE(n_out > 1000);
    const std::vector<Injected> pulses{
        {plan.get_dm_grid_coh()[1], n_out / 3, 0.0, 1e4}};
    const auto v     = stream_with(plan, cfg, block, pulses, 16.0F, 31);
    const auto bytes = pack_block(plan, v, block, 0);
    const auto valid = ::dmt::cfdmt::tail_valid(plan, n_val, "test");
    const auto dense = dense_block(exec, plan, bytes, {}, valid);
    CohFDMTBlockSearch search(plan, bc, exec);
    const auto& widths = search.planes()[0].widths;
    const DenseSnr ref(plan, dense, widths, bc.noise_sigma);
    const std::span<const uint8_t> group(bytes);
    const auto res = search.search(std::span(&group, 1), 0, false, {}, n_val);
    REQUIRE_FALSE(res.overflowed());
    CHECK(res.input_sample_begin == 0);
    CHECK(res.input_nsamps == n_out);
    std::set<Key> got;
    double worst = 0.0;
    for (const auto& c : res.candidates) {
        REQUIRE(c.peak_sample < n_out);
        const double s = ref.snr(c.dm_idx, c.peak_sample, c.filter_idx);
        worst = std::max(worst, std::abs(s - static_cast<double>(c.snr)) /
                                    std::abs(s));
        got.insert({c.dm_idx, c.peak_sample, c.filter_idx});
    }
    INFO("largest relative S/N difference " << worst);
    CHECK(worst < 1.0E-4);
    const double thr = bc.detect_thresh;
    SizeType missing = 0;
    SizeType extra   = 0;
    SizeType dense_n = 0;
    for (SizeType row = 0; row < plan.get_ndm(); ++row) {
        for (SizeType f = 0; f < widths.size(); ++f) {
            for (SizeType e = widths[f] - 1; e < n_out; ++e) {
                const double s  = ref.snr(row, e, f);
                const bool have = got.contains(
                    {static_cast<uint32_t>(row), e, static_cast<uint32_t>(f)});
                dense_n += s > thr ? 1 : 0;
                missing += (s > thr * (1.0 + 1.0E-5) && !have) ? 1 : 0;
                extra += (s < thr * (1.0 - 1.0E-5) && have) ? 1 : 0;
            }
        }
    }
    CAPTURE(dense_n, got.size());
    CHECK(dense_n > 20);
    CHECK(missing == 0);
    CHECK(extra == 0);
    // A later block whose data end before its lead-in does: nothing.
    const auto core = plan.get_stride_nsamps() / plan.get_n_p();
    const auto short_res =
        search.search(std::span(&group, 1), core, true, {}, 1);
    CHECK(::dmt::cfdmt::tail_outputs(plan, 1) <= search.lead_nsamps());
    CHECK(short_res.candidates.empty());
    CHECK(short_res.input_nsamps == 0);
    CHECK(short_res.input_sample_begin == core + search.lead_nsamps());
}

// The block keeps at most max_candidates: the counters add up, every
// detection is still counted, kKeepBrightest keeps exactly the brightest,
// and a second call leaves the memory alone (the store holds at most
// twice max_candidates); on block 0 and on a later block (lead-in dropped).
inline void check_overflow(const Exec& exec) {
    auto cfg         = test::cfdmt::small_config();
    cfg.block_nsamps = SizeType{1} << 17U;
    BoxcarConfig bc{.max_boxcar = 64, .detect_thresh = 5.0F};
    bc.peak_mode        = PeakFindingMode::kAllAboveThreshold;
    bc.max_cands_per_dm = 1024;
    const auto plan     = Access::make(cfg, bc.max_boxcar - 1);
    const auto core     = plan.get_stride_nsamps() / plan.get_n_p();
    const auto total    = plan.get_block_nsamps() + plan.get_stride_nsamps();
    const std::vector<Injected> pulses{
        {plan.get_dm_grid_coh()[1], core / 2, 0.0, 1e4},
        {plan.get_dm_grid_coh()[2], core + (core / 2), 0.0, 1e4}};
    const auto v = stream_with(plan, cfg, total, pulses, 16.0F, 41);
    for (SizeType b = 0; b < 2; ++b) {
        CAPTURE(b);
        const auto bytes =
            pack_block(plan, v, total, b * plan.get_stride_nsamps());
        CohFDMTBlockSearch open(plan, bc, exec);
        const auto all = search_block(open, bytes, b * core, b > 0);
        REQUIRE_FALSE(all.overflowed());
        std::vector<RawCandidate> want(all.candidates.begin(),
                                       all.candidates.end());
        const uint64_t detected = all.total_detected;
        REQUIRE(want.size() > 60);
        const SizeType cap = want.size() / 3;
        for (const auto policy :
             {OverflowPolicy::kDropNew, OverflowPolicy::kKeepBrightest}) {
            for (const bool via_plane_cap : {false, true}) {
                CAPTURE(static_cast<int>(policy), via_plane_cap);
                auto capped           = bc;
                capped.max_candidates = via_plane_cap ? want.size() * 2 : cap;
                capped.max_candidates_per_plane = via_plane_cap ? cap : 0;
                capped.overflow_policy          = policy;
                CohFDMTBlockSearch s(plan, capped, exec);
                static_cast<void>(search_block(s, bytes, b * core, b > 0));
                const auto bytes_before = s.memory_bytes();
                CHECK(bytes_before <= s.memory_usage().total());
                const auto res = search_block(s, bytes, b * core, b > 0);
                CHECK(res.overflowed());
                CHECK(res.candidates.size() == cap);
                CHECK(res.emitted_count == res.candidates.size());
                REQUIRE(res.plane_counts.size() == 1);
                CHECK(res.plane_counts[0].emitted_count == cap);
                CHECK(res.total_detected == detected);
                CHECK(res.dropped_global + res.dropped_per_dm >=
                      want.size() - cap);
                CHECK(s.memory_bytes() == bytes_before);
                if (policy == OverflowPolicy::kKeepBrightest) {
                    auto best = want;
                    std::ranges::sort(
                        best, [](const RawCandidate& x, const RawCandidate& y) {
                            return algorithms::detail::brighter(x, y);
                        });
                    best.resize(cap);
                    const auto key = [](const RawCandidate& c) {
                        return std::tuple(c.dm_idx, c.peak_sample, c.filter_idx,
                                          c.snr);
                    };
                    std::vector<RawCandidate> got(res.candidates.begin(),
                                                  res.candidates.end());
                    std::ranges::sort(best, {}, key);
                    std::ranges::sort(got, {}, key);
                    CHECK(std::ranges::equal(best, got, {}, key, key));
                }
            }
        }
    }
}

// CohFDMT block search refuses what it does not support.
inline void check_refusals(const Exec& exec) {
    const auto cfg  = test::cfdmt::small_config();
    const auto plan = Access::make(cfg, 15);
    const BoxcarConfig ok{.max_boxcar = 16};
    REQUIRE_NOTHROW(CohFDMTBlockSearch(plan, ok, exec));
    auto trap          = ok;
    trap.use_trapezoid = true;
    CHECK_THROWS_AS(CohFDMTBlockSearch(plan, trap, exec),
                    std::invalid_argument);
    // Declared per-call masks set up the per-block tables at once.
    auto masks           = ok;
    masks.per_call_masks = true;
    CHECK_FALSE(CohFDMTBlockSearch(plan, ok, exec).block_noise());
    CHECK(CohFDMTBlockSearch(plan, masks, exec).block_noise());
    auto packed        = ok;
    packed.input_nbits = 8;
    CHECK_THROWS_AS(CohFDMTBlockSearch(plan, packed, exec),
                    std::invalid_argument);
    auto wide       = ok;
    wide.max_boxcar = 17; // longer than the lead-in covers
    CHECK_THROWS_AS(CohFDMTBlockSearch(plan, wide, exec), std::logic_error);
    const std::vector<uint8_t> short_mask(plan.get_nchans() - 1, 1);
    CHECK_THROWS_AS(CohFDMTBlockSearch(plan, ok, exec, short_mask),
                    std::invalid_argument);
    // Extreme noise_sigma / detect_thresh overflowing or underflowing float32
    // noise tables (both through CohFDMTBlockSearch and directly through
    // make_cfdmt_noise_tables()).
    const auto base_planes =
        algorithms::detail::make_cfdmt_boxcar_planes(plan, ok);
    auto huge_sigma        = ok;
    huge_sigma.noise_sigma = 1.0E38F;
    CHECK_THROWS_AS(CohFDMTBlockSearch(plan, huge_sigma, exec),
                    std::invalid_argument);
    CHECK_THROWS_AS(algorithms::detail::make_cfdmt_noise_tables(
                        plan, huge_sigma, base_planes[0], {}, 1),
                    std::invalid_argument);
    auto tiny_thresh          = ok;
    tiny_thresh.noise_sigma   = 1.0E-36F;
    tiny_thresh.detect_thresh = 1.0E-10F;
    CHECK_THROWS_AS(CohFDMTBlockSearch(plan, tiny_thresh, exec),
                    std::invalid_argument);
    CHECK_THROWS_AS(algorithms::detail::make_cfdmt_noise_tables(
                        plan, tiny_thresh, base_planes[0], {}, 1),
                    std::invalid_argument);
}

} // namespace dmt::test::cfdmt_boxcar_cases
