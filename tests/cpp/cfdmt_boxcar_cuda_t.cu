#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <thrust/device_vector.h>

#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"

#include "cfdmt_boxcar_behaviour.hpp"
#include "cfdmt_boxcar_cases.hpp"
#include "cfdmt_estimate_cases.hpp"
#include "test_gpu_utils.cuh"
#include "test_helpers.hpp"

namespace dmt {

// The checks shared with the CPU are registered in cfdmt_boxcar_cpu_t.cpp and
// cfdmt_boxcar_cpu_api_t.cpp.

using test::cfdmt_boxcar::same_candidates;
using test::cfdmt_boxcar::sorted;

TEST_CASE("CohFDMTBoxcar device input equals host input (gpu)",
          "[cfdmt][gpu][cfdmt_boxcar]") {
    const Exec exec = test::gpu_exec();
    // Three blocks of a stream: host input on one instance, device input
    // (one span on a created stream, then groups on the default stream) on
    // another; the same backend gives the same candidates.
    using test::cfdmt_boxcar::block_bytes;
    using test::cfdmt_boxcar::small_search_config;
    using test::cfdmt_boxcar::stream_of;
    const auto cfg = small_search_config();
    algorithms::CohFDMTBoxcar host(cfg, exec);
    algorithms::CohFDMTBoxcar dev(cfg, exec);
    const auto& plan    = host.get_plan();
    const SizeType lead = host.get_lead_in_nsamps();
    const SizeType core = plan.get_stride_nsamps() / plan.get_n_p();
    const SizeType nb   = 3;
    const SizeType total =
        host.get_block_nsamps() + ((nb - 1) * host.get_stride_nsamps());
    const auto v = stream_of(
        plan, cfg.cfdmt, total,
        {lead + (core / 2), core + lead + 100, (2 * core) + lead}, {1, 2, 3});
    const test::NonBlockingStream s;
    SizeType found = 0;
    for (SizeType b = 0; b < nb; ++b) {
        CAPTURE(b);
        const auto bytes = block_bytes(host, v, total, b);
        const auto rh = host.execute<uint8_t>(std::span<const uint8_t>(bytes));
        const thrust::device_vector<uint8_t> d_in(bytes.begin(), bytes.end());
        const auto din = test::dcspan(d_in);
        const auto rd =
            b == 0 ? dev.execute<uint8_t>(din, s.stream())
                   : dev.execute<uint8_t>(
                         std::span<const DeviceSpan<const uint8_t>>(&din, 1));
        CHECK(rd.input_sample_begin == rh.input_sample_begin);
        CHECK(rd.input_nsamps == rh.input_nsamps);
        CHECK(rd.emitted_count == rh.emitted_count);
        CHECK(rd.total_detected == rh.total_detected);
        CHECK(same_candidates(rh.candidates, rd.candidates));
        found += rh.candidates.size();
    }
    CHECK(found > 0);
    CHECK(dev.get_searched_nsamps() == host.get_searched_nsamps());
    // A per-call mask on device input, as on host input.
    {
        host.reset_history();
        dev.reset_history();
        std::vector<uint8_t> kill(plan.get_nchans(), 1);
        std::fill_n(kill.end() - static_cast<std::ptrdiff_t>(kill.size() / 4),
                    kill.size() / 4, uint8_t{0});
        const CohFDMTMask mask{.channel = kill};
        const auto bytes = block_bytes(host, v, total, 0);
        const auto rh =
            host.execute<uint8_t>(std::span<const uint8_t>(bytes), mask);
        const thrust::device_vector<uint8_t> d_in(bytes.begin(), bytes.end());
        const auto din = test::dcspan(d_in);
        const auto rd  = dev.execute<uint8_t>(din, mask, s.stream());
        CHECK_FALSE(rh.candidates.empty());
        CHECK(same_candidates(rh.candidates, rd.candidates));
        CHECK(dev.get_block_stats().live == kill);
        // Tails: device with a mask, and device groups, as on the host
        // (the block's first pulse is in the tail's outputs).
        const SizeType n_valid = host.get_block_nsamps();
        const auto tail_pair   = [&](const CandidateResultView& h,
                                     const CandidateResultView& d) {
            CHECK_FALSE(h.candidates.empty());
            CHECK(h.input_nsamps == d.input_nsamps);
            CHECK(same_candidates(h.candidates, d.candidates));
        };
        host.reset_history();
        dev.reset_history();
        const auto th = host.execute_tail<uint8_t>(
            std::span<const uint8_t>(bytes), n_valid, mask);
        const auto td =
            dev.execute_tail<uint8_t>(din, n_valid, mask, s.stream());
        tail_pair(th, td);
        host.reset_history();
        dev.reset_history();
        const std::span<const uint8_t> hb(bytes);
        const auto gh = host.execute_tail<uint8_t>(
            std::span<const std::span<const uint8_t>>(&hb, 1), n_valid);
        const auto gd = dev.execute_tail<uint8_t>(
            std::span<const DeviceSpan<const uint8_t>>(&din, 1), n_valid);
        tail_pair(gh, gd);
        host.reset_history();
        dev.reset_history();
    }
    // Refusals leave the stream position alone.
    const thrust::device_vector<uint8_t> d_zero(dev.get_input_size(), 0);
    const auto zero = test::dcspan(d_zero);
    const DeviceSpan<const uint8_t> elsewhere(
        zero.data(), zero.size(), Device{.backend = exec.backend, .id = 7});
    CHECK_THROWS_AS(dev.execute<uint8_t>(elsewhere), std::invalid_argument);
    const DeviceSpan<const std::complex<float>> as_float(
        reinterpret_cast<const std::complex<float>*>(zero.data()),
        zero.size() / sizeof(std::complex<float>));
    CHECK_THROWS_AS(dev.execute<std::complex<float>>(as_float),
                    std::invalid_argument);
    CHECK_THROWS_AS(dev.execute<uint8_t>(zero.subspan(0, zero.size() - 1)),
                    std::invalid_argument);
    const std::array<DeviceSpan<const uint8_t>, 2> two{zero, zero};
    CHECK_THROWS_AS(
        dev.execute<uint8_t>(std::span<const DeviceSpan<const uint8_t>>(two)),
        std::invalid_argument);
    CHECK(dev.get_searched_nsamps() == host.get_searched_nsamps());
}

TEST_CASE("CohFDMTBoxcar (gpu) estimates beyond the device without "
          "allocating",
          "[cfdmt][gpu][cfdmt_boxcar]") {
    const Exec exec = test::gpu_exec();
    // Deferred device buffers register in this outer list instead of
    // allocating: none may.
    gpu_utils::PendingList stray;
    CohFDMTBoxcarMemoryUsage e{};
    {
        const gpu_utils::DeferScope outer(&stray);
        e = algorithms::CohFDMTBoxcar::estimate_memory(
            {.cfdmt  = cfdmt_estimate::beyond_device_config(),
             .boxcar = {.max_boxcar = 64}},
            exec);
    }
    CHECK(stray.registered() == 0);
    const auto& props = gpu_utils::device_properties(exec.device);
    if (e.budgeted() <= props.totalGlobalMem) {
        SKIP("device larger than the probe (" << props.totalGlobalMem
                                              << " bytes)");
    }
    CHECK(e.budgeted() > props.totalGlobalMem);
}

TEST_CASE("CohFDMT block search: GPU candidates equal CPU candidates",
          "[cfdmt][gpu][cfdmt_boxcar]") {
    const Exec exec = test::gpu_exec();
    // Same set away from the threshold (the backends round differently),
    // S/N to 1e-4, across 8/4/2-bit encodings, three layouts, descending/LSB,
    // and constructor + per-call masks, over two blocks of a stream.
    using test::cfdmt_boxcar_cases::Access;
    using test::cfdmt_boxcar_cases::search_block;
    struct ParityCase {
        const char* label;
        const char* order;
        SizeType nbits;
        bool descending;
        bool lower_sideband;
        bool masked;
    };
    const std::array<ParityCase, 5> cases{{
        {"8-bit FTPRI", "FTPRI", 8, false, false, false},
        {"4-bit TFPRI", "TFPRI", 4, false, false, false},
        {"2-bit PRITF desc+LSB", "PRITF", 2, true, true, false},
        {"8-bit FTPRI masked", "FTPRI", 8, false, false, true},
        {"4-bit PRITF masked", "PRITF", 4, true, false, true},
    }};
    for (const auto& cs : cases) {
        CAPTURE(cs.label);
        auto cfg                  = test::cfdmt::small_config();
        cfg.block_nsamps          = SizeType{1} << 17U;
        cfg.format.order          = cs.order;
        cfg.format.nbits          = cs.nbits;
        cfg.format.descending     = cs.descending;
        cfg.format.lower_sideband = cs.lower_sideband;
        BoxcarConfig bc{.max_boxcar = 64, .detect_thresh = 5.0F};
        bc.peak_mode    = PeakFindingMode::kAllAboveThreshold;
        const auto plan = Access::make(cfg, bc.max_boxcar - 1);
        const auto core = plan.get_stride_nsamps() / plan.get_n_p();
        const auto nch  = plan.get_nchans();
        std::vector<uint8_t> ctor_kill;
        std::vector<uint8_t> call_kill;
        if (cs.masked) {
            ctor_kill.assign(nch, 1);
            std::fill_n(ctor_kill.begin(), nch / 10, uint8_t{0});
            call_kill.assign(nch, 1);
            std::fill_n(call_kill.end() - static_cast<std::ptrdiff_t>(nch / 8),
                        nch / 8, uint8_t{0});
        }
        const float noise =
            cs.nbits == 8 ? 16.0F : (cs.nbits == 4 ? 2.5F : 1.0F);
        const double scale_p = static_cast<double>(noise) / 16.0;
        const std::vector<test::cfdmt_boxcar_cases::Injected> pulses{
            {plan.get_dm_grid_coh()[1], core / 2, 0.0,
             1e4 * scale_p * scale_p}};
        const auto total = plan.get_block_nsamps() + plan.get_stride_nsamps();
        const auto v = test::cfdmt_boxcar_cases::stream_with(plan, cfg, total,
                                                             pulses, noise, 4);
        algorithms::detail::CohFDMTBlockSearch cpu(plan, bc, Exec::cpu(),
                                                   ctor_kill);
        algorithms::detail::CohFDMTBlockSearch gpu(plan, bc, exec, ctor_kill);
        for (SizeType b = 0; b < 2; ++b) {
            CAPTURE(b);
            const auto bytes = test::cfdmt_boxcar_cases::pack_block(
                plan, v, total, b * plan.get_stride_nsamps());
            const CohFDMTMask mask = (cs.masked && b == 1)
                                         ? CohFDMTMask{.channel = call_kill}
                                         : CohFDMTMask{};
            const auto rc = search_block(cpu, bytes, b * core, b > 0, mask);
            REQUIRE_FALSE(rc.overflowed());
            const auto rg = search_block(gpu, bytes, b * core, b > 0, mask);
            REQUIRE_FALSE(rg.overflowed());
            REQUIRE(rc.candidates.size() > 50);
            const float thr   = bc.detect_thresh;
            const auto by_key = [](const RawCandidate& x,
                                   const RawCandidate& y) {
                return std::tie(x.dm_idx, x.peak_sample, x.filter_idx) <
                       std::tie(y.dm_idx, y.peak_sample, y.filter_idx);
            };
            const auto sc        = sorted(rc.candidates);
            const auto sg        = sorted(rg.candidates);
            const auto unmatched = [&](const std::vector<RawCandidate>& from,
                                       const std::vector<RawCandidate>& to) {
                SizeType bad = 0;
                for (const auto& x : from) {
                    if (std::abs(x.snr - thr) <= 1.0E-3F * thr) {
                        continue;
                    }
                    const auto it = std::ranges::lower_bound(to, x, by_key);
                    const bool ok =
                        it != to.end() && !by_key(x, *it) &&
                        std::abs(it->snr - x.snr) <= 1.0E-4F * x.snr;
                    bad += ok ? 0 : 1;
                }
                return bad;
            };
            CHECK(unmatched(sc, sg) == 0);
            CHECK(unmatched(sg, sc) == 0);
        }
    }
}

TEST_CASE("CohFDMTBoxcar runs two engines on two streams (gpu)",
          "[cfdmt][gpu][cfdmt_boxcar]") {
    const Exec exec = test::gpu_exec();
    using test::cfdmt_boxcar::block_bytes;
    using test::cfdmt_boxcar::small_search_config;
    using test::cfdmt_boxcar::stream_of;
    const auto cfg = small_search_config();
    algorithms::CohFDMTBoxcar ref(cfg, exec);
    const auto& plan    = ref.get_plan();
    const SizeType lead = ref.get_lead_in_nsamps();
    const SizeType core = plan.get_stride_nsamps() / plan.get_n_p();
    const SizeType nb   = 2;
    const SizeType total =
        ref.get_block_nsamps() + ((nb - 1) * ref.get_stride_nsamps());
    const auto v = stream_of(plan, cfg.cfdmt, total,
                             {lead + (core / 2), core + lead + 100}, {1, 2});
    std::vector<std::vector<uint8_t>> blocks;
    std::vector<std::vector<RawCandidate>> want;
    for (SizeType b = 0; b < nb; ++b) {
        blocks.push_back(block_bytes(ref, v, total, b));
        const auto r =
            ref.execute<uint8_t>(std::span<const uint8_t>(blocks.back()));
        REQUIRE_FALSE(r.candidates.empty());
        want.push_back(sorted(r.candidates));
    }
    std::vector<thrust::device_vector<uint8_t>> d_blocks;
    d_blocks.reserve(nb);
    for (const auto& blk : blocks) {
        d_blocks.emplace_back(blk.begin(), blk.end());
    }
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const std::array<test::NonBlockingStream, 2> streams;
    std::array<std::vector<std::vector<RawCandidate>>, 2> got;
    std::array<std::thread, 2> workers;
    for (SizeType t = 0; t < 2; ++t) {
        workers[t] = std::thread([&, t]() {
            algorithms::CohFDMTBoxcar eng(cfg, exec);
            for (SizeType b = 0; b < nb; ++b) {
                const auto span = test::dcspan(d_blocks[b]);
                const auto r = eng.execute<uint8_t>(span, streams[t].stream());
                got[t].push_back(sorted(r.candidates));
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    for (SizeType t = 0; t < 2; ++t) {
        REQUIRE(got[t].size() == nb);
        for (SizeType b = 0; b < nb; ++b) {
            CHECK(same_candidates(got[t][b], want[b]));
        }
    }
}

} // namespace dmt
