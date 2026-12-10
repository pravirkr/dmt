#pragma once

// CohFDMTBoxcar behaviour checks shared by the backends: each check_*()
// runs one scenario on the backend given by its Exec.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "dmt/algorithms/cfdmt_boxcar.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/utils/simulate.hpp"

#include "cfdmt_behaviour.hpp"

namespace dmt::test::cfdmt_boxcar {

using algorithms::CohFDMTBoxcar;

inline CohFDMTBoxcarConfig small_search_config() {
    auto c         = cfdmt::small_config();
    c.block_nsamps = SizeType{1} << 17U;
    return {.cfdmt = c, .boxcar = {.max_boxcar = 64, .detect_thresh = 7.0F}};
}

// Raw stream with impulses at stream output samples `js` of the coarse
// trials `ks` (DM at the trial centres), noise 16.
inline std::vector<ComplexType> stream_of(const plans::CohFDMTPlan& plan,
                                          const CohFDMTConfig& cfg,
                                          SizeType total,
                                          const std::vector<SizeType>& js,
                                          const std::vector<SizeType>& ks) {
    std::vector<utils::BasebandPulse> p;
    for (SizeType i = 0; i < js.size(); ++i) {
        const double dm    = plan.get_dm_grid_coh()[ks[i]];
        const double t_ref = plan.get_output_time_offset() +
                             (static_cast<double>(js[i]) *
                              static_cast<double>(plan.get_tsamp()));
        p.push_back({.dm        = dm,
                     .t_arrival = t_ref - cfdmt::disp(dm, plan.get_f_ref()),
                     .fluence   = 1e4});
    }
    return utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, total,
                                    p, 16.0F, 21, 1);
}

inline std::vector<uint8_t> block_bytes(const CohFDMTBoxcar& s,
                                        const std::vector<ComplexType>& v,
                                        SizeType total,
                                        SizeType b) {
    const auto& plan = s.get_plan();
    return utils::pack_baseband(v, plan.get_nsub(), total, plan.get_format(),
                                1.0F, 0, 0, b * s.get_stride_nsamps(),
                                s.get_block_nsamps());
}

// A stream of three blocks: each pulse found once, at its DM and time; the
// blocks' sample ranges tile the stream; reset_history() restarts it.
inline void check_stream(const Exec& exec) {
    const auto cfg = small_search_config();
    CohFDMTBoxcar search(cfg, exec);
    const auto& plan    = search.get_plan();
    const SizeType lead = search.get_lead_in_nsamps();
    const SizeType core = plan.get_stride_nsamps() / plan.get_n_p();
    REQUIRE(lead == cfg.boxcar.max_boxcar - 1);
    REQUIRE(plan.get_output_nsamps() == core + lead);
    REQUIRE(plan.get_ndm_coh() >= 4);
    // One pulse in block 0's lead-in, one per core, one on a boundary.
    const std::vector<SizeType> js{20, lead + (core / 2),
                                   core + lead + (core / 2), (2 * core) + lead,
                                   (2 * core) + lead + (core / 2)};
    const std::vector<SizeType> ks{0, 1, 2, 3, 1};
    const SizeType nb = 3;
    const SizeType total =
        search.get_block_nsamps() + ((nb - 1) * search.get_stride_nsamps());
    const auto v = stream_of(plan, cfg.cfdmt, total, js, ks);
    std::vector<RawCandidate> all;
    uint64_t next = 0;
    std::vector<RawCandidate> first_block;
    for (SizeType b = 0; b < nb; ++b) {
        const auto bytes = block_bytes(search, v, total, b);
        const auto res =
            search.execute<uint8_t>(std::span<const uint8_t>(bytes));
        REQUIRE_FALSE(res.overflowed());
        CHECK(res.input_sample_begin == next);
        next = res.input_sample_begin + res.input_nsamps;
        CHECK(search.get_searched_nsamps() == next);
        for (const auto& c : res.candidates) {
            CHECK(c.peak_sample >= res.input_sample_begin);
            CHECK(c.peak_sample < next);
        }
        if (b == 0) {
            first_block.assign(res.candidates.begin(), res.candidates.end());
        }
        all.insert(all.end(), res.candidates.begin(), res.candidates.end());
    }
    CHECK(next == (nb * core) + lead);
    const double fine = std::abs(plan.get_dm(0, 1) - plan.get_dm(0, 0)) * 4.0;
    for (SizeType i = 0; i < js.size(); ++i) {
        CAPTURE(i, js[i], ks[i]);
        const double dm = plan.get_dm_grid_coh()[ks[i]];
        // The brightest candidate within max_boxcar of the pulse.
        const RawCandidate* best = nullptr;
        for (const auto& c : all) {
            if (c.peak_sample + 64 >= js[i] && c.peak_sample <= js[i] + 64 &&
                (best == nullptr || c.snr > best->snr)) {
                best = &c;
            }
        }
        REQUIRE(best != nullptr);
        CHECK(best->snr > 20.0F);
        CHECK(std::abs(static_cast<double>(best->dm) - dm) <= fine);
        CHECK(std::abs(static_cast<double>(best->peak_sample) -
                       static_cast<double>(js[i])) <= 4.0);
        // Exactly one candidate at that (row, time, width).
        CHECK(std::ranges::count_if(all, [&](const RawCandidate& c) {
                  return c.dm_idx == best->dm_idx &&
                         c.peak_sample == best->peak_sample &&
                         c.filter_idx == best->filter_idx;
              }) == 1);
    }
    // A new stream: block 0 again gives the same candidates.
    search.reset_history();
    CHECK(search.get_searched_nsamps() == 0);
    const auto bytes = block_bytes(search, v, total, 0);
    const auto again = search.execute<uint8_t>(std::span<const uint8_t>(bytes));
    REQUIRE(again.candidates.size() == first_block.size());
    auto a         = std::vector<RawCandidate>(again.candidates.begin(),
                                               again.candidates.end());
    const auto key = [](const RawCandidate& c) {
        return std::tuple(c.dm_idx, c.peak_sample, c.filter_idx, c.snr);
    };
    std::ranges::sort(a, {}, key);
    std::ranges::sort(first_block, {}, key);
    CHECK(std::ranges::equal(a, first_block, {}, key, key));
}

// Complex float samples give the int8 candidates.
inline void check_complex_input(const Exec& exec) {
    auto cfg                = small_search_config();
    auto fcfg               = cfg;
    fcfg.cfdmt.format.nbits = 32;
    CohFDMTBoxcar bytes_search(cfg, exec);
    CohFDMTBoxcar float_search(fcfg, exec);
    const auto& plan     = bytes_search.get_plan();
    const auto core      = plan.get_stride_nsamps() / plan.get_n_p();
    const SizeType total = bytes_search.get_block_nsamps();
    const auto v         = stream_of(plan, cfg.cfdmt, total, {core / 2}, {2});
    const auto bytes     = block_bytes(bytes_search, v, total, 0);
    // The int8 codes as complex floats, in the same layout.
    std::vector<std::complex<float>> f(bytes.size() / 2);
    for (SizeType i = 0; i < f.size(); ++i) {
        f[i] = {static_cast<float>(static_cast<int8_t>(bytes[2 * i])),
                static_cast<float>(static_cast<int8_t>(bytes[(2 * i) + 1]))};
    }
    const auto a =
        bytes_search.execute<uint8_t>(std::span<const uint8_t>(bytes));
    const std::vector<RawCandidate> ca(a.candidates.begin(),
                                       a.candidates.end());
    const auto b = float_search.execute<std::complex<float>>(
        std::span<const std::complex<float>>(f));
    REQUIRE(ca.size() == b.candidates.size());
    REQUIRE_FALSE(ca.empty());
    std::vector<RawCandidate> cb(b.candidates.begin(), b.candidates.end());
    const auto key = [](const RawCandidate& c) {
        return std::tuple(c.dm_idx, c.peak_sample, c.filter_idx);
    };
    auto sa = ca;
    std::ranges::sort(sa, {}, key);
    std::ranges::sort(cb, {}, key);
    for (SizeType i = 0; i < sa.size(); ++i) {
        CHECK(key(sa[i]) == key(cb[i]));
        CHECK(std::abs(sa[i].snr - cb[i].snr) <= 1.0E-4F * sa[i].snr);
    }
    CHECK_THROWS_AS(bytes_search.execute<std::complex<float>>(
                        std::span<const std::complex<float>>(f)),
                    std::invalid_argument);
}

// A per-call mask gives the candidates of the same constructor mask, over
// two blocks of a stream; the pulse is the brightest candidate.
inline void check_masks(const Exec& exec) {
    const auto cfg = small_search_config();
    CohFDMTBoxcar per_call(cfg, exec);
    const auto& plan    = per_call.get_plan();
    const auto nchans   = plan.get_nchans();
    const SizeType lead = per_call.get_lead_in_nsamps();
    const SizeType core = plan.get_stride_nsamps() / plan.get_n_p();
    std::vector<uint8_t> kill(nchans, 1);
    std::fill_n(kill.begin(), nchans / 10, uint8_t{0});
    CohFDMTBoxcar ctor(cfg, exec, kill);
    const SizeType total =
        per_call.get_block_nsamps() + per_call.get_stride_nsamps();
    const SizeType j = core + lead + (core / 3);
    const auto v     = stream_of(plan, cfg.cfdmt, total, {j}, {2});
    const auto key   = [](const RawCandidate& c) {
        return std::tuple(c.dm_idx, c.peak_sample, c.filter_idx, c.snr);
    };
    std::vector<RawCandidate> all;
    for (SizeType b = 0; b < 2; ++b) {
        CAPTURE(b);
        const auto bytes = block_bytes(per_call, v, total, b);
        const std::span<const uint8_t> in(bytes);
        const auto rc = ctor.execute<uint8_t>(in);
        std::vector<RawCandidate> want(rc.candidates.begin(),
                                       rc.candidates.end());
        const auto rp =
            per_call.execute<uint8_t>(in, CohFDMTMask{.channel = kill});
        std::vector<RawCandidate> got(rp.candidates.begin(),
                                      rp.candidates.end());
        CHECK(per_call.get_block_stats().live == kill);
        std::ranges::sort(want, {}, key);
        std::ranges::sort(got, {}, key);
        CHECK(std::ranges::equal(want, got, {}, key, key));
        all.insert(all.end(), got.begin(), got.end());
    }
    REQUIRE_FALSE(all.empty());
    const auto best = std::ranges::max_element(
        all, {}, [](const RawCandidate& c) { return c.snr; });
    CHECK(best->snr > 20.0F);
    CHECK(std::abs(static_cast<double>(best->peak_sample) -
                   static_cast<double>(j)) <= 4.0);
    const double fine = std::abs(plan.get_dm(0, 1) - plan.get_dm(0, 0)) * 4.0;
    CHECK(std::abs(static_cast<double>(best->dm) - plan.get_dm_grid_coh()[2]) <=
          fine);
}

// Memory: estimate_memory() equals the built instance, which holds it
// after a masked block too (on a GPU plus the host input's device copy);
// max_memory_bytes bounds budgeted().
inline void check_memory(const Exec& exec) {
    const auto same = [](const CohFDMTBoxcarMemoryUsage& a,
                         const CohFDMTBoxcarMemoryUsage& b) {
        CHECK(a.transform.total() == b.transform.total());
        CHECK(a.transform.output == b.transform.output);
        CHECK(a.transform.host_staging == b.transform.host_staging);
        CHECK(a.search.total() == b.search.total());
        CHECK(a.search.host == b.search.host);
        CHECK(a.tables == b.tables);
        CHECK(a.candidates == b.candidates);
        CHECK(a.host == b.host);
        CHECK(a.total() == b.total());
        CHECK(a.budgeted() == b.budgeted());
    };
    const auto base   = small_search_config();
    const auto nchans = CohFDMTBoxcar(base, exec).get_plan().get_nchans();
    std::vector<uint8_t> kill(nchans, 1);
    std::fill_n(kill.begin(), nchans / 10, uint8_t{0});
    std::vector<uint8_t> other(nchans, 1);
    std::fill_n(other.end() - static_cast<std::ptrdiff_t>(nchans / 5),
                nchans / 5, uint8_t{0});
    for (int variant = 0; variant < 4; ++variant) {
        CAPTURE(variant);
        auto cfg = base;
        if (variant == 2) {
            cfg.boxcar.per_call_masks = true;
        }
        if (variant == 3) {
            cfg.boxcar.overflow_policy  = OverflowPolicy::kKeepBrightest;
            cfg.boxcar.max_cands_per_dm = 16;
        }
        const std::span<const uint8_t> ctor =
            variant == 1 ? std::span<const uint8_t>(kill)
                         : std::span<const uint8_t>{};
        const auto est = CohFDMTBoxcar::estimate_memory(cfg, exec, ctor);
        CohFDMTBoxcar s(cfg, exec, ctor);
        same(est, s.get_memory_usage());
        CHECK(est.transform.output == 0);
        CHECK(est.tables > 0);
        CHECK(est.candidates == (variant == 3 ? 2 : 1) *
                                    cfg.boxcar.max_candidates *
                                    sizeof(RawCandidate));
        CHECK(est.budgeted() == (exec.backend == Backend::kCPU
                                     ? est.total()
                                     : est.total() - est.host));
        // A block with its own mask sets up the per-block tables.
        const std::vector<uint8_t> zeros(s.get_input_size(), 0);
        (void)s.execute<uint8_t>(std::span<const uint8_t>(zeros),
                                 CohFDMTMask{.channel = other});
        const auto after = s.get_memory_usage();
        CHECK(after.total() == est.total() + est.transform.host_staging);
        CHECK(after.budgeted() == est.budgeted() + est.transform.host_staging);
        // The budget bounds budgeted().
        auto tight                   = cfg;
        tight.cfdmt.max_memory_bytes = est.budgeted();
        CHECK_NOTHROW(CohFDMTBoxcar(tight, exec, ctor));
        tight.cfdmt.max_memory_bytes = est.budgeted() - 1;
        CHECK_THROWS_AS(CohFDMTBoxcar(tight, exec, ctor), MemoryBudgetError);
        try {
            (void)CohFDMTBoxcar::estimate_memory(tight, exec, ctor);
            FAIL("expected MemoryBudgetError");
        } catch (const MemoryBudgetError& e) {
            CHECK(e.required_bytes() == est.budgeted());
            CHECK(e.budget_bytes() == tight.cfdmt.max_memory_bytes);
        }
        // Still caught as std::invalid_argument for backwards compatibility.
        CHECK_THROWS_AS(CohFDMTBoxcar::estimate_plan(tight, exec, ctor),
                        std::invalid_argument);
    }
    // Automatic block sizing shrinks against the real engine's budgeted()
    // bytes when max_memory_bytes is tighter than the default auto block.
    auto auto_cfg               = base;
    auto_cfg.cfdmt.block_nsamps = 0;
    const auto full_planned     = CohFDMTBoxcar::estimate_plan(auto_cfg, exec);
    const auto full_est = CohFDMTBoxcar::estimate_memory(auto_cfg, exec);
    const CohFDMTBoxcar full_eng(auto_cfg, exec);
    const auto full_block = full_eng.get_block_nsamps();
    same(full_planned.memory, full_est);
    CHECK(full_planned.plan.get_block_nsamps() == full_block);
    CHECK(full_planned.plan.get_stride_nsamps() ==
          full_eng.get_stride_nsamps());
    CHECK(full_planned.plan.get_lead_in_nsamps() ==
          full_eng.get_lead_in_nsamps());
    CHECK(full_planned.plan.get_subband_read_offsets() ==
          full_eng.get_plan().get_subband_read_offsets());
    CHECK(full_planned.plan.get_useful_fraction() >=
          static_cast<double>(auto_cfg.cfdmt.min_useful_fraction));
    // Plain CohFDMTPlan useful_fraction equals stride / block.
    const plans::CohFDMTPlan plain_plan(auto_cfg.cfdmt);
    CHECK(plain_plan.get_useful_fraction() ==
          Catch::Approx(static_cast<double>(plain_plan.get_stride_nsamps()) /
                        static_cast<double>(plain_plan.get_block_nsamps())));
    auto shrunk_cfg                   = auto_cfg;
    shrunk_cfg.cfdmt.max_memory_bytes = full_est.budgeted() - 1;
    const auto shrunk_planned = CohFDMTBoxcar::estimate_plan(shrunk_cfg, exec);
    const auto shrunk_est = CohFDMTBoxcar::estimate_memory(shrunk_cfg, exec);
    const CohFDMTBoxcar shrunk(shrunk_cfg, exec);
    same(shrunk_est, shrunk.get_memory_usage());
    same(shrunk_planned.memory, shrunk.get_memory_usage());
    CHECK(shrunk_planned.plan.get_block_nsamps() == shrunk.get_block_nsamps());
    CHECK(shrunk_planned.plan.get_stride_nsamps() ==
          shrunk.get_stride_nsamps());
    CHECK(shrunk.get_memory_usage().budgeted() <=
          shrunk_cfg.cfdmt.max_memory_bytes);
    CHECK(shrunk.get_block_nsamps() < full_block);
    // Tighter still: half the unconstrained block's budget (still above the
    // 0.25 useful-fraction floor) shrinks further and still fits.
    auto half_cfg                   = auto_cfg;
    half_cfg.cfdmt.max_memory_bytes = (full_est.budgeted() * 3) / 5;
    const auto half_est = CohFDMTBoxcar::estimate_memory(half_cfg, exec);
    const CohFDMTBoxcar half(half_cfg, exec);
    same(half_est, half.get_memory_usage());
    CHECK(half.get_memory_usage().budgeted() <=
          half_cfg.cfdmt.max_memory_bytes);
    CHECK(half.get_block_nsamps() < shrunk.get_block_nsamps());
    // A floor whose shortest block exceeds the budget throws MemoryBudgetError.
    auto floor_cfg                      = auto_cfg;
    floor_cfg.cfdmt.min_useful_fraction = 0.9F;
    const auto floor_planned = CohFDMTBoxcar::estimate_plan(floor_cfg, exec);
    CHECK(floor_planned.plan.get_useful_fraction() >= 0.9);
    const auto floor_est             = floor_planned.memory;
    floor_cfg.cfdmt.max_memory_bytes = floor_est.budgeted() - 1;
    CHECK_THROWS_WITH(
        CohFDMTBoxcar(floor_cfg, exec),
        Catch::Matchers::ContainsSubstring("min_useful_fraction"));
    try {
        (void)CohFDMTBoxcar::estimate_plan(floor_cfg, exec);
        FAIL("expected MemoryBudgetError");
    } catch (const MemoryBudgetError& e) {
        CHECK(e.required_bytes() > e.budget_bytes());
        CHECK(e.budget_bytes() == floor_cfg.cfdmt.max_memory_bytes);
    }
    // Non-budget invalid config throws std::invalid_argument, not
    // MemoryBudgetError.
    auto bad_cfg            = auto_cfg;
    bad_cfg.cfdmt.normalize = false;
    try {
        (void)CohFDMTBoxcar::estimate_plan(bad_cfg, exec);
        FAIL("expected std::invalid_argument");
    } catch (const MemoryBudgetError&) {
        FAIL("invalid config must not throw MemoryBudgetError");
    } catch (const std::invalid_argument&) {
    }
}

// A stream of two blocks and a tail: a pulse in the tail's searched outputs
// is found once; the tail ends the stream until reset_history().
inline void check_tail(const Exec& exec) {
    const auto cfg = small_search_config();
    CohFDMTBoxcar search(cfg, exec);
    const auto& plan     = search.get_plan();
    const SizeType lead  = search.get_lead_in_nsamps();
    const SizeType core  = plan.get_stride_nsamps() / plan.get_n_p();
    const SizeType block = search.get_block_nsamps();
    const SizeType total = block + (2 * search.get_stride_nsamps());
    // Block 2 holds n_valid samples: its outputs up to lead + core / 2.
    const SizeType n_valid = block - ((core / 2) * plan.get_n_p());
    const SizeType j       = (2 * core) + lead + (core / 4);
    const auto v           = stream_of(plan, cfg.cfdmt, total, {j}, {1});
    std::vector<RawCandidate> all;
    for (SizeType b = 0; b < 2; ++b) {
        const auto bytes = block_bytes(search, v, total, b);
        const auto r = search.execute<uint8_t>(std::span<const uint8_t>(bytes));
        all.insert(all.end(), r.candidates.begin(), r.candidates.end());
    }
    const auto bytes = block_bytes(search, v, total, 2);
    const std::span<const uint8_t> in(bytes);
    CHECK_THROWS_AS(search.execute_tail<uint8_t>(in, 0), std::invalid_argument);
    const auto r = search.execute_tail<uint8_t>(in, n_valid);
    CHECK(r.input_sample_begin == (2 * core) + lead);
    CHECK(r.input_nsamps == core - (core / 2));
    CHECK(search.get_searched_nsamps() ==
          r.input_sample_begin + r.input_nsamps);
    for (const auto& c : r.candidates) {
        CHECK(c.peak_sample >= r.input_sample_begin);
        CHECK(c.peak_sample < r.input_sample_begin + r.input_nsamps);
    }
    all.insert(all.end(), r.candidates.begin(), r.candidates.end());
    REQUIRE_FALSE(all.empty());
    const auto best = std::ranges::max_element(
        all, {}, [](const RawCandidate& c) { return c.snr; });
    CHECK(best->snr > 20.0F);
    CHECK(std::abs(static_cast<double>(best->peak_sample) -
                   static_cast<double>(j)) <= 4.0);
    CHECK(std::ranges::count_if(all, [&](const RawCandidate& c) {
              return c.dm_idx == best->dm_idx &&
                     c.peak_sample == best->peak_sample &&
                     c.filter_idx == best->filter_idx;
          }) == 1);
    // The stream has ended.
    CHECK_THROWS_AS(search.execute<uint8_t>(in), std::logic_error);
    CHECK_THROWS_AS(search.execute_tail<uint8_t>(in, n_valid),
                    std::logic_error);
    search.reset_history();
    CHECK(search.get_searched_nsamps() == 0);
    const auto first = block_bytes(search, v, total, 0);
    CHECK_NOTHROW(
        (void)search.execute<uint8_t>(std::span<const uint8_t>(first)));
}

// Block b of a skewed search (FTPRI, one group): subband s read from
// b * stride + get_subband_read_offsets()[s].
inline std::vector<uint8_t>
skewed_block_bytes(const CohFDMTBoxcar& s,
                   const std::vector<ComplexType>& v,
                   SizeType total,
                   SizeType b) {
    const auto& plan = s.get_plan();
    REQUIRE(plan.get_format().order == "FTPRI");
    REQUIRE_FALSE(plan.get_format().descending);
    const auto& off = plan.get_subband_read_offsets();
    std::vector<uint8_t> out;
    for (SizeType sub = 0; sub < plan.get_nsub(); ++sub) {
        const auto one = utils::pack_baseband(
            v, plan.get_nsub(), total, plan.get_format(), 1.0F, sub, 1,
            (b * s.get_stride_nsamps()) + off[sub], s.get_block_nsamps());
        out.insert(out.end(), one.begin(), one.end());
    }
    return out;
}

// Candidates sorted by (dm_idx, peak_sample, filter_idx): parallel output
// order is unspecified.
inline std::vector<RawCandidate> sorted(std::span<const RawCandidate> in) {
    std::vector<RawCandidate> c(in.begin(), in.end());
    std::ranges::sort(c, {}, [](const RawCandidate& x) {
        return std::tuple(x.dm_idx, x.peak_sample, x.filter_idx);
    });
    return c;
}

inline bool same_candidates(std::span<const RawCandidate> a,
                            std::span<const RawCandidate> b) {
    return std::ranges::equal(
        sorted(a), sorted(b), [](const auto& x, const auto& y) {
            return x.dm_idx == y.dm_idx && x.peak_sample == y.peak_sample &&
                   x.filter_idx == y.filter_idx && x.snr == y.snr;
        });
}

// execute_tail() with skewed input: a whole tail (block + the largest read
// offset) is execute(); a short one searches the outputs its data cover;
// past the limit is refused.
inline void check_tail_skewed(const Exec& exec) {
    auto cfg               = small_search_config();
    cfg.cfdmt.skewed_input = true;
    CohFDMTBoxcar ref(cfg, exec);
    CohFDMTBoxcar search(cfg, exec);
    const auto& plan       = search.get_plan();
    const auto& off        = plan.get_subband_read_offsets();
    const SizeType max_off = *std::ranges::max_element(off);
    REQUIRE(max_off > 0);
    const SizeType n_p   = plan.get_n_p();
    const SizeType lead  = search.get_lead_in_nsamps();
    const SizeType core  = plan.get_stride_nsamps() / n_p;
    const SizeType block = search.get_block_nsamps();
    const SizeType nout  = plan.get_output_nsamps();
    const SizeType total = block + max_off + search.get_stride_nsamps();
    const SizeType j     = core + lead + (core / 4);
    const auto v         = stream_of(plan, cfg.cfdmt, total, {j}, {1});
    const auto b0        = skewed_block_bytes(search, v, total, 0);
    const auto b1        = skewed_block_bytes(search, v, total, 1);
    const std::span<const uint8_t> in0(b0);
    const std::span<const uint8_t> in1(b1);

    static_cast<void>(ref.execute<uint8_t>(in0));
    const auto want = ref.execute<uint8_t>(in1);
    REQUIRE_FALSE(want.candidates.empty());

    static_cast<void>(search.execute<uint8_t>(in0));
    CHECK_THROWS_AS(search.execute_tail<uint8_t>(in1, block + max_off + 1),
                    std::invalid_argument);
    const auto whole = search.execute_tail<uint8_t>(in1, block + max_off);
    CHECK(whole.input_sample_begin == want.input_sample_begin);
    CHECK(whole.input_nsamps == want.input_nsamps);
    CHECK(same_candidates(whole.candidates, want.candidates));

    // A short tail: its data cover nout - ceil(missing / n_p) outputs, of
    // which those past the lead-in are searched.
    search.reset_history();
    static_cast<void>(search.execute<uint8_t>(in0));
    const SizeType n_valid = max_off + (block / 2);
    const auto tail        = search.execute_tail<uint8_t>(in1, n_valid);
    const SizeType covered =
        nout - (((block + max_off - n_valid) + n_p - 1) / n_p);
    CAPTURE(block, max_off, n_valid, nout, lead, core, covered);
    CHECK(tail.input_sample_begin == want.input_sample_begin);
    CHECK(tail.input_nsamps == (covered > lead ? covered - lead : 0));
    for (const auto& c : tail.candidates) {
        CHECK(c.peak_sample >= tail.input_sample_begin);
        CHECK(c.peak_sample < tail.input_sample_begin + tail.input_nsamps);
    }
}

// On blocks >= 1, skip_cold_prefix must still suppress zero-padded partial
// windows [first, first + width - 2] after the per-block scorer reset:
// otherwise a bright pulse early in block 1's lead-in drags a widest-width
// contiguous excursion's begin_sample into the partial prefix (below
// first + lead).
inline void check_block_cold_prefix(const Exec& exec) {
    auto cfg                 = small_search_config();
    cfg.boxcar.max_boxcar    = 16;
    cfg.boxcar.wtsp          = 16.0F; // widths {1, 16}
    cfg.boxcar.detect_thresh = 6.0F;
    cfg.boxcar.peak_mode     = PeakFindingMode::kContiguousPeakPerWidth;
    CohFDMTBoxcar search(cfg, exec);
    const auto& plan    = search.get_plan();
    const SizeType lead = search.get_lead_in_nsamps(); // 15
    const SizeType core = plan.get_stride_nsamps() / plan.get_n_p();
    const SizeType total =
        search.get_block_nsamps() + search.get_stride_nsamps();
    // Put a bright impulse at block 1's local sample 2 (inside the cold
    // partial prefix [0, 14] of width 16). Its full width-16 window first
    // completes at local sample 15 (stream sample core + lead).
    const SizeType pulse_sample = core + 2;
    const auto v  = stream_of(plan, cfg.cfdmt, total, {pulse_sample}, {1});
    const auto b0 = block_bytes(search, v, total, 0);
    const auto b1 = block_bytes(search, v, total, 1);

    // Block 0 (first == 0): advance stream to block 1.
    static_cast<void>(search.execute<uint8_t>(std::span<const uint8_t>(b0)));
    const auto r1 = search.execute<uint8_t>(std::span<const uint8_t>(b1));
    REQUIRE(r1.input_sample_begin == core + lead);
    SizeType wide_hits = 0;
    for (const auto& c : r1.candidates) {
        CHECK(c.peak_sample >= core + lead);
        if (c.width == 16) {
            ++wide_hits;
            // Must not start inside the zero-padded partial prefix [core, core
            // + 14].
            CHECK(c.begin_sample >= core + lead);
        }
    }
    // Block 1 sees the run from its first full window on. Block 0 reports
    // the same run up to its last sample (see "Block starts" in
    // dmt/algorithms/cfdmt_boxcar.hpp).
    CHECK(wide_hits > 0);
}

// Unsupported settings are refused at construction.
inline void check_refusals(const Exec& exec) {
    const auto ok = small_search_config();
    REQUIRE_NOTHROW(CohFDMTBoxcar(ok, exec));
    auto raw            = ok;
    raw.cfdmt.normalize = false;
    CHECK_THROWS_AS(CohFDMTBoxcar(raw, exec), std::invalid_argument);
    auto zero              = ok;
    zero.boxcar.max_boxcar = 0;
    CHECK_THROWS_AS(CohFDMTBoxcar(zero, exec), std::invalid_argument);
    auto trap                 = ok;
    trap.boxcar.use_trapezoid = true;
    CHECK_THROWS_AS(CohFDMTBoxcar(trap, exec), std::invalid_argument);
    auto masks                  = ok;
    masks.boxcar.per_call_masks = true;
    CHECK_NOTHROW(CohFDMTBoxcar(masks, exec));
    auto packed               = ok;
    packed.boxcar.input_nbits = 8;
    CHECK_THROWS_AS(CohFDMTBoxcar(packed, exec), std::invalid_argument);
    const CohFDMTBoxcar s(ok, exec);
    CHECK_THAT(s.summary(), Catch::Matchers::ContainsSubstring("Lead-in"));
    CHECK_THAT(s.summary(),
               Catch::Matchers::ContainsSubstring("Boxcar search"));
    CHECK(s.get_search_plans().size() == 1);
    CHECK(s.get_input_size() == s.get_plan().get_input_size());
}

// kKeepBrightestByWidth Step-2 cap_candidates() preserves narrow/wide balance
// across coarse trials on CohFDMTBoxcar.
inline void check_keep_by_width(const Exec& exec) {
    auto open                    = small_search_config();
    open.boxcar.max_boxcar       = 64;
    open.boxcar.wtsp             = 2.0F;
    open.boxcar.detect_thresh    = 2.5F;
    open.boxcar.overflow_policy  = OverflowPolicy::kKeepBrightestByWidth;
    open.boxcar.max_cands_per_dm = 8;
    open.boxcar.max_candidates   = 1U << 18;

    CohFDMTBoxcar s_open(open, exec);
    const auto& plan    = s_open.get_plan();
    const SizeType lead = s_open.get_lead_in_nsamps();
    const SizeType core = plan.get_stride_nsamps() / plan.get_n_p();
    const SizeType j    = lead + (core / 2);
    const auto v =
        stream_of(plan, open.cfdmt, s_open.get_block_nsamps(), {j}, {1});
    const auto bytes = block_bytes(s_open, v, s_open.get_block_nsamps(), 0);
    const auto r_open =
        s_open.execute<uint8_t>(std::span<const uint8_t>(bytes));
    SizeType open_narrow = 0;
    SizeType open_wide   = 0;
    for (const auto& c : r_open.candidates) {
        CHECK(c.flags == 0U);
        if (static_cast<uint64_t>(c.width) * c.width <=
            open.boxcar.max_boxcar) {
            ++open_narrow;
        } else {
            ++open_wide;
        }
    }
    REQUIRE(open_narrow >= 10);
    REQUIRE(open_wide >= 10);

    auto capped                  = open;
    capped.boxcar.max_candidates = 16;
    CohFDMTBoxcar s_cap(capped, exec);
    const auto r_cap = s_cap.execute<uint8_t>(std::span<const uint8_t>(bytes));
    REQUIRE(r_cap.overflowed());
    REQUIRE(r_cap.candidates.size() == 16);
    CHECK(r_cap.emitted_count == 16);
    CHECK(r_cap.total_detected == r_open.total_detected);
    CHECK(r_cap.dropped_per_dm == r_open.dropped_per_dm);
    CHECK(r_cap.dropped_global == r_open.candidates.size() - 16);
    SizeType cap_narrow = 0;
    SizeType cap_wide   = 0;
    for (const auto& c : r_cap.candidates) {
        CHECK(c.flags == 0U);
        if (static_cast<uint64_t>(c.width) * c.width <=
            capped.boxcar.max_boxcar) {
            ++cap_narrow;
        } else {
            ++cap_wide;
        }
    }
    CHECK(cap_narrow == 8);
    CHECK(cap_wide == 8);
}

// CohFDMTBoxcar regressions:
// - finite-block (1 - w / msamp) variance correction in search plane LUTs
// - fused execute_driven + flush_end enforces max_cands_per_dm across closed
//   and end-of-block-open excursions
// - lead-in emit_from prevents lead-in pulses from consuming core per-DM quota
// - get_candidate_frontier() matches get_searched_nsamps()
// - nthreads() returns 1 on GPU backends
inline void check_fused_flush_and_lead_quota(const Exec& exec) {
    auto cfg                    = small_search_config();
    cfg.boxcar.max_boxcar       = 32;
    cfg.boxcar.wtsp             = 2.0F;
    cfg.boxcar.detect_thresh    = 5.0F;
    cfg.boxcar.peak_mode        = PeakFindingMode::kContiguousPeakPerWidth;
    cfg.boxcar.overflow_policy  = OverflowPolicy::kKeepBrightest;
    cfg.boxcar.max_cands_per_dm = 2;

    {
        // Value check only: this engine is constructed, never executed.
        Exec exec_multi     = exec;
        exec_multi.nthreads = 4;
        const CohFDMTBoxcar multi(cfg, exec_multi);
        CHECK(multi.nthreads() == (exec.backend == Backend::kCPU ? 4 : 1));
    }
    CohFDMTBoxcar search(cfg, exec);
    CHECK(search.get_candidate_frontier() == 0);

    // Verify finite-block (1 - w / msamp) variance factor in inv_sigma_lut.
    const auto& plan   = search.get_plan();
    const auto& plane  = search.get_search_plans().front();
    const double msamp = static_cast<double>(plan.get_msamp());
    const SizeType nw  = plane.widths.size();
    for (SizeType f = 0; f < nw; ++f) {
        const auto w   = plane.widths[f];
        const auto var = plan.get_effective_variance_grid(w);
        const double ex =
            1.0 / (static_cast<double>(cfg.boxcar.noise_sigma) *
                   std::sqrt(static_cast<double>(var[0]) *
                             (1.0 - (static_cast<double>(w) / msamp))));
        CHECK(plane.inv_sigma_lut[f] == Catch::Approx(ex).epsilon(1.0E-5));
    }

    // Block 0: inject 3 pulses in the core including one right at the end of
    // block 0 so it stays open and gets flushed at end-of-block. Every DM row
    // must still emit at most max_cands_per_dm (2), never up to 2x cap.
    const SizeType lead = search.get_lead_in_nsamps();
    const SizeType core = plan.get_stride_nsamps() / plan.get_n_p();
    const SizeType nout = plan.get_output_nsamps();
    const SizeType total =
        search.get_block_nsamps() + search.get_stride_nsamps();
    const std::vector<SizeType> samples{
        lead + 20,        // block 0 core
        lead + 80,        // block 0 core
        nout - 2,         // end of block 0 (open at flush) AND block 1 lead-in
        core + lead + 40, // block 1 core
    };
    const std::vector<SizeType> widths_in{1, 1, 4, 1};
    const auto v  = stream_of(plan, cfg.cfdmt, total, samples, widths_in);
    const auto b0 = block_bytes(search, v, total, 0);
    const auto b1 = block_bytes(search, v, total, 1);

    const auto r0 = search.execute<uint8_t>(std::span<const uint8_t>(b0));
    CHECK(search.get_candidate_frontier() == search.get_searched_nsamps());
    CHECK(search.get_candidate_frontier() == nout);
    std::vector<SizeType> per_row(plan.get_ndm(), 0);
    for (const auto& c : r0.candidates) {
        ++per_row[c.dm_idx];
    }
    for (const SizeType cnt : per_row) {
        CHECK(cnt <= cfg.boxcar.max_cands_per_dm);
    }

    // Block 1 with max_cands_per_dm = 1: a bright pulse sits inside block 1's
    // lead-in (core + lead - 2) while another pulse sits in block 1's core
    // (core + lead + 40). Lead-in filtering inside the scorer must let the
    // core pulse survive without losing its per-DM slot to the lead-in.
    auto lead_cfg                    = cfg;
    lead_cfg.boxcar.max_cands_per_dm = 1;
    CohFDMTBoxcar s1(lead_cfg, exec);
    static_cast<void>(s1.execute<uint8_t>(std::span<const uint8_t>(b0)));
    const auto r1 = s1.execute<uint8_t>(std::span<const uint8_t>(b1));
    CHECK(s1.get_candidate_frontier() == s1.get_searched_nsamps());
    bool found_core = false;
    for (const auto& c : r1.candidates) {
        CHECK(c.peak_sample >= core + lead);
        if (c.peak_sample + 8 >= core + lead + 40 &&
            c.peak_sample <= core + lead + 48) {
            found_core = true;
        }
    }
    CHECK(found_core);
}

// Regression: shrinking block_nsamps under max_memory_bytes must rebuild the
// (1 - w / msamp) finite-block noise LUTs for the fitted msamp, matching an
// explicit CohFDMTBoxcar constructed with that fitted block_nsamps bit for bit.
inline void check_tight_budget_noise_tables(const Exec& exec) {
    auto cfg_unlim                   = small_search_config();
    cfg_unlim.cfdmt.block_nsamps     = 0;
    cfg_unlim.cfdmt.max_memory_bytes = 0;
    cfg_unlim.boxcar.max_boxcar      = 32;
    cfg_unlim.boxcar.wtsp            = 2.0F;
    cfg_unlim.boxcar.detect_thresh   = 5.0F;

    const auto est_unlim = CohFDMTBoxcar::estimate_plan(cfg_unlim, exec);
    CohFDMTBoxcar s_unlim(cfg_unlim, exec);
    auto cfg_tight                   = cfg_unlim;
    cfg_tight.cfdmt.max_memory_bytes = est_unlim.memory.budgeted() - 1;

    const auto est_tight = CohFDMTBoxcar::estimate_plan(cfg_tight, exec);
    REQUIRE(est_tight.plan.get_msamp() < est_unlim.plan.get_msamp());

    CohFDMTBoxcar s_auto(cfg_tight, exec);
    REQUIRE(s_auto.get_plan().get_msamp() == est_tight.plan.get_msamp());

    auto cfg_explicit                   = cfg_tight;
    cfg_explicit.cfdmt.block_nsamps     = s_auto.get_block_nsamps();
    cfg_explicit.cfdmt.max_memory_bytes = 0;
    CohFDMTBoxcar s_explicit(cfg_explicit, exec);
    REQUIRE(s_explicit.get_plan().get_msamp() == s_auto.get_plan().get_msamp());

    const auto& p_unlim    = s_unlim.get_search_plans().front();
    const auto& p_auto     = s_auto.get_search_plans().front();
    const auto& p_explicit = s_explicit.get_search_plans().front();
    CHECK(p_auto.raw_thresh_lut != p_unlim.raw_thresh_lut);
    CHECK(p_auto.inv_sigma_lut != p_unlim.inv_sigma_lut);
    CHECK(p_auto.raw_thresh_lut == p_explicit.raw_thresh_lut);
    CHECK(p_auto.inv_sigma_lut == p_explicit.inv_sigma_lut);

    const SizeType lead = s_auto.get_lead_in_nsamps();
    const SizeType core =
        s_auto.get_plan().get_stride_nsamps() / s_auto.get_plan().get_n_p();
    const SizeType j = lead + (core / 2);
    const auto v     = stream_of(s_auto.get_plan(), cfg_explicit.cfdmt,
                                 s_auto.get_block_nsamps(), {j}, {1});
    const auto bytes = block_bytes(s_auto, v, s_auto.get_block_nsamps(), 0);
    const auto r_auto =
        s_auto.execute<uint8_t>(std::span<const uint8_t>(bytes));
    const auto r_explicit =
        s_explicit.execute<uint8_t>(std::span<const uint8_t>(bytes));
    REQUIRE(!r_auto.candidates.empty());
    // Both engines share the exact same block_nsamps and msamp; the explicit
    // plan searches an extra lead-in FFT block past nout_auto, so compare the
    // injected pulse (peak near j) and verify identical S/N and LUTs.
    const auto best_near = [&](std::span<const RawCandidate> cands) {
        const RawCandidate* best = nullptr;
        for (const auto& c : cands) {
            if (c.peak_sample + 32 >= j && c.peak_sample <= j + 32 &&
                (best == nullptr || c.snr > best->snr)) {
                best = &c;
            }
        }
        return best;
    };
    const RawCandidate* best_auto     = best_near(r_auto.candidates);
    const RawCandidate* best_explicit = best_near(r_explicit.candidates);
    REQUIRE(best_auto != nullptr);
    REQUIRE(best_explicit != nullptr);
    CHECK(best_auto->dm_idx == best_explicit->dm_idx);
    CHECK(best_auto->width == best_explicit->width);
    CHECK(best_auto->peak_sample == best_explicit->peak_sample);
    CHECK(best_auto->snr == best_explicit->snr);
}

} // namespace dmt::test::cfdmt_boxcar
