// FDMTBoxcar per-call kill mask on the GPU: parity with the direct
// reference (host and device input), calls with different masks queued on
// a stream without host synchronisation, and memory accounting.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <thrust/device_vector.h>

#include "lib/cuda/gpu_compat.cuh"
#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/bit_pack_utils.hpp"
#include "lib/internal/boxcar.hpp"
#include "lib/internal/engines.hpp"
#include "lib/internal/fdmt_int_tree.hpp"

#include "fdmt_boxcar_mask_cases.hpp"
#include "fdmt_boxcar_reference.hpp"
#include "fdmt_boxcar_stream_run.cuh"
#include "test_helpers.hpp"

using namespace boxcar_test;

namespace {

// run_on_stream() with per-block masks.
template <typename T>
std::vector<RawCandidate>
run_masked_on_stream(FDMTBoxcar& search,
                     const std::vector<std::vector<T>>& blocks,
                     const Masks& masks,
                     EmptyMask empty,
                     const Exec& exec,
                     cudaStream_t stream,
                     bool drain) {
    return run_on_stream(
        search, blocks, exec, stream, drain,
        [&](SizeType k, const DeviceSpan<const T>& block, Stream s) {
            (void)execute_masked(search, block, masks, k, empty, s);
        });
}

} // namespace

TEST_CASE("GPU FDMTBoxcar per-call masks match the reference",
          "[gpu][parity][boxcar][kill][mask]") {
    // Host input, then device input on a nondefault stream; an omitted mask is
    // an empty span, in mid-stream too.
    const Exec gexec = test::gpu_exec();
    check_masks_every_block(
        gexec, EmptyMask::kSpan,
        [&](FDMTBoxcar& search, const std::vector<std::vector<float>>& input,
            const Masks& masks, const std::vector<RawCandidate>& expected) {
            cudaStream_t stream;
            gpu_utils::check_gpu_call(cudaStreamCreate(&stream));
            compare(run_masked_on_stream(search, input, masks, EmptyMask::kSpan,
                                         gexec, stream, false),
                    expected);
            gpu_utils::check_gpu_call(cudaStreamDestroy(stream));
        });
}

TEST_CASE("GPU FDMTBoxcar per-call masks: calls queued without host sync",
          "[gpu][boxcar][kill][mask]") {
    const Exec gexec = test::gpu_exec();
    // Every block in its own device buffer, all queued back to back with a
    // different mask each (the masks are host temporaries freed after each
    // call); only the last call's result and the flush are read. They must
    // equal a run that synchronises after every call.
    const auto plan  = mask_plan(2);
    const auto masks = mask_list();
    const auto input = waterfalls(plan, 1, masks.size());
    BoxcarConfig cfg;
    cfg.max_boxcar       = 37;
    cfg.wtsp             = 1.5F;
    cfg.detect_thresh    = 2.7F;
    cfg.max_candidates   = 1U << 20;
    cfg.max_cands_per_dm = 0;
    std::vector<thrust::device_vector<float>> bufs;
    for (const auto& block : input) {
        bufs.emplace_back(block.begin(), block.end());
    }
    const auto run = [&](bool sync) {
        FDMTBoxcar search(plan, cfg, true, gexec);
        cudaStream_t stream;
        gpu_utils::check_gpu_call(cudaStreamCreate(&stream));
        std::vector<RawCandidate> out;
        for (SizeType k = 0; k < input.size(); ++k) {
            const auto mask = masks[k]; // freed after the call
            (void)search.execute(DeviceSpan<const float>(
                                     thrust::raw_pointer_cast(bufs[k].data()),
                                     bufs[k].size(), {gexec.backend, 0}),
                                 std::span<const uint8_t>(mask),
                                 Stream{stream});
            if (sync || k + 1 == input.size()) {
                const auto r = search.copy_result(Stream{stream});
                if (k + 1 == input.size()) {
                    append(out, r);
                }
            }
        }
        (void)search.flush_device(Stream{stream});
        append(out, search.copy_result(Stream{stream}));
        gpu_utils::check_gpu_call(cudaStreamDestroy(stream));
        return out;
    };
    const auto synced = run(true);
    REQUIRE_FALSE(synced.empty());
    compare(run(false), synced);
}

TEST_CASE("GPU FDMTBoxcar masks device input without a block copy",
          "[gpu][boxcar][kill][mask]") {
    const Exec gexec = test::gpu_exec();
    // 1024 channels x 65536 samples (256 MiB per block). The budget leaves
    // less than half a block above the unmasked search, so a staging copy
    // of the block (the 0.8.0 behaviour) could not fit; the transform reads
    // killed rows as zero instead. Constructor and per-call masks.
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 1024, 65536, 0.000256F, 500);
    BoxcarConfig cfg;
    cfg.max_boxcar = 16;
    const SizeType block_bytes =
        plan.get_nchans() * plan.get_nsamps() * sizeof(float);
    const SizeType base =
        FDMTBoxcar(plan, cfg, true, gexec).get_memory_usage().budgeted();
    const SizeType budget = base + (block_bytes / 2);
    std::vector<float> host(plan.get_nchans() * plan.get_nsamps());
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> dist(-4, 4);
    for (auto& v : host) {
        v = static_cast<float>(dist(rng));
    }
    const thrust::device_vector<float> buf(host.begin(), host.end());
    const DeviceSpan<const float> span(thrust::raw_pointer_cast(buf.data()),
                                       buf.size(), {gexec.backend, 0});
    const auto ctor_mask = random_mask(plan.get_nchans(), 5, 0.2);
    FDMTBoxcar search(plan, cfg, true, gexec, 1, algorithms::kFDMTAutoFuse, 0,
                      budget, ctor_mask);
    for (unsigned k = 0; k < 3; ++k) {
        const auto mask = random_mask(plan.get_nchans(), 11 + k, 0.1);
        REQUIRE_NOTHROW(search.execute(span, std::span<const uint8_t>(mask)));
        (void)search.copy_result();
    }
    const auto usage = search.get_memory_usage();
    CHECK(usage.staging == plan.get_nchans());
    CHECK(usage.budgeted() + usage.host == usage.total());
    CHECK(usage.budgeted() <= budget);
}

TEST_CASE("GPU FDMTBoxcar per-call masks: memory is accounted",
          "[gpu][boxcar][kill][mask]") {
    const Exec gexec = test::gpu_exec();
    const auto plan  = mask_plan(1);
    const auto input = waterfalls(plan, 1, 2);
    BoxcarConfig cfg;
    cfg.max_boxcar = 37;
    FDMTBoxcar search(plan, cfg, true, gexec);
    // Device input: no host staging before the first mask.
    thrust::device_vector<float> buf(input[0].begin(), input[0].end());
    const DeviceSpan<const float> span(thrust::raw_pointer_cast(buf.data()),
                                       buf.size(), {gexec.backend, 0});
    (void)search.execute(span);
    (void)search.copy_result();
    const auto before = search.get_memory_usage();
    // A subband search reserves the keep bytes (one per channel) for
    // drain()'s zero blocks from the start; the first mask reuses them.
    REQUIRE(plan.get_subband_depth() > 0);
    CHECK(before.staging == plan.get_nchans());
    const auto mask = random_mask(32, 3, 0.3);
    (void)search.execute(span, std::span<const uint8_t>(mask));
    (void)search.copy_result();
    const auto after = search.get_memory_usage();
    // Device input with a mask: no staging copy of the block, only one keep
    // byte per channel read by the transform.
    CHECK(after.staging == plan.get_nchans());
    CHECK(after.plan > before.plan);
    CHECK(after.workspace > before.workspace);
    // The noise model lives in host memory: reported, not budgeted.
    CHECK(after.host > before.host);
    CHECK(after.budgeted() + after.host == after.total());
    CHECK(after.budgeted() <= algorithms::kFDMTDefaultMaxMemory);
}

TEST_CASE("GPU FDMTBoxcar per-call masks support kKadane and kNone",
          "[gpu][parity][boxcar][kill][mask][kadane]") {
    const Exec gexec = test::gpu_exec();
    const auto masks = mask_list();
    const auto plan  = mask_plan(2);
    const auto input = waterfalls(plan, 1, masks.size());
    const auto ctor  = random_mask(32, 99, 0.25);

    for (const auto screen :
         {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
        for (const bool trap : {false, true}) {
            BoxcarConfig cfg;
            cfg.max_boxcar       = 37;
            cfg.wtsp             = 1.5F;
            cfg.detect_thresh    = 2.9F;
            cfg.peak_mode        = PeakFindingMode::kContiguousPeakAcrossWidths;
            cfg.use_trapezoid    = trap;
            cfg.screen_mode      = screen;
            cfg.max_candidates   = 1U << 20;
            cfg.max_cands_per_dm = 0;

            FDMTBoxcar cpu(plan, cfg, true, Exec::cpu(), 1, 0, 64,
                           algorithms::kFDMTDefaultMaxMemory, ctor);
            FDMTBoxcar gpu(plan, cfg, true, gexec, 1, algorithms::kFDMTAutoFuse,
                           64, algorithms::kFDMTDefaultMaxMemory, ctor);
            std::vector<RawCandidate> expected;
            std::vector<RawCandidate> actual;
            for (SizeType k = 0; k < input.size(); ++k) {
                append(expected,
                       cpu.execute(std::span<const float>(input[k]),
                                   std::span<const uint8_t>(masks[k])));
                append(actual, gpu.execute(std::span<const float>(input[k]),
                                           std::span<const uint8_t>(masks[k])));
            }
            append(expected, cpu.flush());
            append(actual, gpu.flush());
            compare(actual, expected);
        }
    }
}

TEST_CASE("GPU FDMTBoxcar declared per-call masks: reserved at construction, "
          "usage fixed",
          "[gpu][boxcar][kill][mask][memory]") {
    const Exec gexec = test::gpu_exec();
    const auto masks = mask_list();
    for (const SizeType depth : {SizeType{0}, SizeType{2}}) {
        DYNAMIC_SECTION("depth " << depth) {
            const auto plan  = mask_plan(depth);
            const auto input = waterfalls(plan, 1, masks.size());
            BoxcarConfig cfg;
            cfg.max_boxcar          = 37;
            cfg.wtsp                = 1.5F;
            cfg.detect_thresh       = 2.7F;
            cfg.max_candidates      = 1U << 20;
            cfg.max_cands_per_dm    = 0;
            auto declared           = cfg;
            declared.per_call_masks = true;
            const auto est =
                FDMTBoxcar::estimate_memory(plan, declared, true, gexec);
            const auto lazy_est =
                FDMTBoxcar::estimate_memory(plan, cfg, true, gexec);
            // Device table slots and row supports, up front.
            CHECK(est.usage.budgeted() > lazy_est.usage.budgeted());
            CHECK(est.usage.host > lazy_est.usage.host);
            FDMTBoxcar search(plan, declared, true, gexec);
            FDMTBoxcar lazy(plan, cfg, true, gexec);
            const auto same = [&](const algorithms::FDMTBoxcarMemoryUsage& u) {
                check_same_usage(u, est.usage);
                CHECK(u.total() == est.usage.total());
            };
            same(search.get_memory_usage());
            CHECK(est.search_latency == search.get_search_latency());
            // Device input only, a mask per call.
            thrust::device_vector<float> buf(input[0].size());
            std::vector<RawCandidate> got;
            std::vector<RawCandidate> want;
            for (SizeType k = 0; k < input.size(); ++k) {
                thrust::copy(input[k].begin(), input[k].end(), buf.begin());
                const DeviceSpan<const float> span(
                    thrust::raw_pointer_cast(buf.data()), buf.size(),
                    {gexec.backend, 0});
                (void)search.execute(span, std::span<const uint8_t>(masks[k]));
                gpu_utils::check_gpu_call(cudaDeviceSynchronize());
                append(got, search.copy_result());
                append(want, lazy.execute(std::span<const float>(input[k]),
                                          std::span<const uint8_t>(masks[k])));
                same(search.get_memory_usage());
            }
            append(got, search.drain());
            append(want, lazy.drain());
            same(search.get_memory_usage());
            REQUIRE_FALSE(want.empty());
            compare(got, want);
        }
    }
}

TEST_CASE("GPU FDMTBoxcar declared per-call masks: a search latency over one "
          "block builds, at its estimate",
          "[gpu][boxcar][kill][mask]") {
    const Exec gexec = test::gpu_exec();
    // The windowed top of a 4096-channel subband search at DM 2000 on
    // 4096-sample blocks waits several blocks; the estimate reports it. The
    // older blocks share the catch-all, so declared masks build (they were
    // rejected while the GPU kept two whole blocks only).
    const float tsamp = 455.6e-6F;
    const auto grid   = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, 2000.0F, tsamp, tsamp, 856.0F, 1712.0F, 4096, 1.1F);
    const plans::FDMTPlan plan(856.0F, 1712.0F, 4096, 4096, tsamp, grid,
                               "valid", 2);
    BoxcarConfig cfg{.max_boxcar = 24};
    const SizeType budget =
        (plan.get_history_size() + plan.get_tree_history_size()) *
        sizeof(float) * 8 / 10;
    const auto est = FDMTBoxcar::estimate_memory(
        plan, cfg, true, gexec, 1, algorithms::kFDMTAutoFuse, 0, budget);
    INFO(est.selected_path);
    REQUIRE(est.selected_path.find("windowed top") != std::string::npos);
    REQUIRE(est.search_latency > plan.get_nsamps());
    cfg.per_call_masks  = true;
    const auto declared = FDMTBoxcar::estimate_memory(
        plan, cfg, true, gexec, 1, algorithms::kFDMTAutoFuse, 0, budget);
    const FDMTBoxcar search(plan, cfg, true, gexec, 1,
                            algorithms::kFDMTAutoFuse, 0, budget);
    CHECK(search.get_memory_usage().total() == declared.usage.total());
    CHECK(search.get_search_latency() > plan.get_nsamps());
}

TEST_CASE("GPU FDMTBoxcar per-call masks on blocks shorter than a window",
          "[gpu][parity][boxcar][kill][mask]") {
    const Exec gexec = test::gpu_exec();
    check_masks_short_blocks(gexec, {1, 7, 64}, {false},
                             {PeakFindingMode::kContiguousPeakPerWidth},
                             EmptyMask::kSpan, mask_list());
}

TEST_CASE("GPU FDMTBoxcar per-call mask: the catch-all through the facade",
          "[gpu][boxcar][kill][mask]") {
    const Exec gexec = test::gpu_exec();
    // The windowed top of a 4096-channel DM 2000 subband search on
    // 256-sample blocks waits ~66 blocks: the facade asks for the
    // catch-all. A constant mask gives the same tables everywhere, so the
    // result is the constructor mask's (no cold-prefix skip).
    const float tsamp = 455.6e-6F;
    const auto grid   = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, 2000.0F, tsamp, tsamp, 856.0F, 1712.0F, 4096, 1.1F);
    const plans::FDMTPlan plan(856.0F, 1712.0F, 4096, 256, tsamp, grid, "valid",
                               2);
    BoxcarConfig cfg{.max_boxcar = 24};
    cfg.detect_thresh    = 4.5F;
    cfg.skip_cold_prefix = false;
    cfg.per_call_masks   = true;
    const auto min =
        FDMTBoxcar::estimate_minimum_memory(plan, cfg, true, gexec);
    INFO(min.selected_path);
    REQUIRE(min.search_latency > 2 * plan.get_nsamps());
    FDMTBoxcar call(plan, cfg, true, gexec, 1, algorithms::kFDMTAutoFuse, 0,
                    min.max_memory_bytes);
    REQUIRE(call.get_search_latency() > 2 * plan.get_nsamps());
    const SizeType nb   = 90;
    const SizeType size = 4096 * 256;
    const auto m        = random_mask(4096, 7, 0.3);
    cfg.per_call_masks  = false;
    FDMTBoxcar ctor(plan, cfg, true, gexec, 1, algorithms::kFDMTAutoFuse, 0,
                    min.max_memory_bytes, m);
    std::vector<RawCandidate> base;
    std::vector<RawCandidate> out;
    for (SizeType k = 0; k < nb; ++k) {
        const auto block = test_random::normal<float>(size, 300 + k);
        append(base, ctor.execute(std::span<const float>(block)));
        append(out, call.execute(std::span<const float>(block),
                                 std::span<const uint8_t>(m)));
    }
    append(base, ctor.drain());
    append(out, call.drain());
    REQUIRE(base.size() > 50);
    compare(out, base);
}

// --- Packed input under per-call masks: the GPU equals the CPU ---------

namespace {

constexpr Depth kDepth16{16, 30000, 3000.0F};

BoxcarConfig
packed_cfg(PeakFindingMode mode, unsigned nbits = 8, SizeType width = 37) {
    BoxcarConfig cfg;
    cfg.max_boxcar       = width;
    cfg.wtsp             = 1.5F;
    cfg.detect_thresh    = 2.7F;
    cfg.peak_mode        = mode;
    cfg.max_candidates   = 1U << 20;
    cfg.max_cands_per_dm = 0;
    cfg.input_nbits      = static_cast<int>(nbits);
    cfg.input_mean       = nbits == 16 ? 30000.0F : 128.0F;
    cfg.noise_sigma      = nbits == 16 ? 3000.0F : 10.0F;
    cfg.screen_mode      = BoxcarScreenMode::kPrefix;
    return cfg;
}

// run() with an empty span for every omitted mask but the first block's.
std::vector<RawCandidate>
host_run(FDMTBoxcar& search,
         const std::vector<std::vector<uint8_t>>& input,
         const Masks& masks,
         bool drain               = false,
         std::vector<bool>* flags = nullptr) {
    return run(search, input, masks, drain, EmptyMask::kOverloadFirst, flags);
}

FDMTBoxcar make_packed(const plans::FDMTPlan& plan,
                       const BoxcarConfig& cfg,
                       Exec exec,
                       std::span<const uint8_t> ctor = {},
                       SizeType chunk                = 0) {
    return FDMTBoxcar(plan, cfg, true, exec, 1, algorithms::kFDMTAutoFuse,
                      chunk, algorithms::kFDMTDefaultMaxMemory, ctor);
}

} // namespace

TEST_CASE("GPU FDMTBoxcar packed per-call masks equal the CPU",
          "[gpu][parity][boxcar][kill][mask][packed]") {
    const Exec gexec = test::gpu_exec();
    const auto masks = mask_list(true);
    for (const SizeType depth : {SizeType{0}, SizeType{2}}) {
        const auto plan   = mask_plan(depth);
        const auto stream = waterfalls(plan, 1, masks.size());
        const auto input  = pack_stream(stream, 32, 400, kDepth8).packed;
        for (const bool with_ctor : {false, true}) {
            const auto ctor =
                with_ctor ? random_mask(32, 99, 0.25) : std::vector<uint8_t>{};
            for (const auto screen :
                 {BoxcarScreenMode::kPrefix, BoxcarScreenMode::kNone,
                  BoxcarScreenMode::kKadane}) {
                for (const auto mode :
                     {PeakFindingMode::kContiguousPeakPerWidth,
                      PeakFindingMode::kContiguousPeakAcrossWidths,
                      PeakFindingMode::kAllAboveThreshold}) {
                    for (const bool trap : {false, true}) {
                        DYNAMIC_SECTION(
                            "depth " << depth << " ctor " << with_ctor
                                     << " screen " << static_cast<int>(screen)
                                     << " mode " << static_cast<int>(mode)
                                     << " trapezoid " << trap) {
                            auto cfg          = packed_cfg(mode);
                            cfg.use_trapezoid = trap;
                            cfg.screen_mode   = screen;
                            auto cpu =
                                make_packed(plan, cfg, Exec::cpu(), ctor);
                            const auto want = host_run(cpu, input, masks, true);
                            REQUIRE(want.size() > 50);
                            for (const SizeType chunk :
                                 {SizeType{128}, plan.get_nsamps()}) {
                                auto gpu =
                                    make_packed(plan, cfg, gexec, ctor, chunk);
                                compare_exact(host_run(gpu, input, masks, true),
                                              want);
                                // Device input on a nondefault stream.
                                cudaStream_t st;
                                gpu_utils::check_gpu_call(
                                    cudaStreamCreate(&st));
                                compare_exact(run_masked_on_stream(
                                                  gpu, input, masks,
                                                  EmptyMask::kOverloadFirst,
                                                  gexec, st, true),
                                              want);
                                gpu_utils::check_gpu_call(
                                    cudaStreamDestroy(st));
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("GPU FDMTBoxcar packed per-call masks: short blocks at 1-8 bits, "
          "keep-brightest, wide boxes and 16-bit",
          "[gpu][parity][boxcar][kill][mask][packed]") {
    const Exec gexec = test::gpu_exec();
    const auto ctor  = random_mask(32, 99, 0.25);
    SECTION("blocks shorter than a window, 1-8 bits") {
        const auto long_plan = mask_plan(0);
        const auto stream    = waterfalls(long_plan, 1, 2);
        // The mean code of each depth (1-bit: 0), as the CPU test.
        for (const Depth d : {Depth{1, 0, 1.0F}, Depth{2, 1, 1.0F},
                              Depth{4, 8, 2.0F}, Depth{8, 128, 10.0F}}) {
            for (const SizeType ns : {SizeType{7}, SizeType{64}}) {
                DYNAMIC_SECTION("nbits " << d.nbits << " block " << ns) {
                    const auto plan   = mask_plan(0, ns);
                    const auto blocks = reblock(stream, 32, 400, ns);
                    const auto input  = pack_stream(blocks, 32, ns, d).packed;
                    Masks masks;
                    const auto pool = mask_list();
                    for (SizeType k = 0; k < input.size(); ++k) {
                        masks.push_back(pool[(k / 5) % pool.size()]);
                    }
                    auto cfg = packed_cfg(
                        PeakFindingMode::kContiguousPeakPerWidth, d.nbits);
                    cfg.input_mean  = static_cast<float>(d.mean);
                    cfg.noise_sigma = d.scale;
                    auto cpu        = make_packed(plan, cfg, Exec::cpu(), ctor);
                    auto gpu        = make_packed(plan, cfg, gexec, ctor);
                    REQUIRE(gpu.get_search_latency() == 0);
                    const auto want = host_run(cpu, input, masks);
                    REQUIRE(want.size() > 20);
                    compare_exact(host_run(gpu, input, masks), want);
                }
            }
        }
    }
    SECTION("kKeepBrightest, max_boxcar over 4096, 16-bit (uint64 rows)") {
        const auto plan   = mask_plan(2);
        const auto masks  = mask_list(true);
        const auto stream = waterfalls(plan, 1, masks.size());
        struct Case {
            const char* name;
            unsigned nbits;
            SizeType width;
            bool keep;
            BoxcarScreenMode screen;
        };
        // Kadane over 4096 takes the prefix kernel (the fallback).
        constexpr auto kP = BoxcarScreenMode::kPrefix;
        constexpr auto kK = BoxcarScreenMode::kKadane;
        for (const Case c :
             {Case{"keep", 8, 37, true, kP}, Case{"wide", 8, 4200, false, kP},
              Case{"16-bit", 16, 37, false, kP},
              Case{"keep kadane", 8, 37, true, kK},
              Case{"wide kadane", 8, 4200, false, kK},
              Case{"16-bit kadane", 16, 37, false, kK}}) {
            DYNAMIC_SECTION(c.name) {
                const Depth d    = c.nbits == 16 ? kDepth16 : kDepth8;
                const auto input = pack_stream(stream, 32, 400, d).packed;
                auto cfg = packed_cfg(PeakFindingMode::kContiguousPeakPerWidth,
                                      c.nbits, c.width);
                cfg.screen_mode = c.screen;
                // This plan's rows carry in uint32 (uint64: the next section).
                REQUIRE(algorithms::detail::int_search_fits_u32(plan, true,
                                                                c.nbits));
                if (c.keep) {
                    cfg.overflow_policy  = OverflowPolicy::kKeepBrightest;
                    cfg.max_cands_per_dm = 3;
                }
                auto cpu = make_packed(plan, cfg, Exec::cpu(), ctor);
                auto gpu = make_packed(plan, cfg, gexec, ctor);
                std::vector<bool> cpu_flags;
                std::vector<bool> gpu_flags;
                const auto want =
                    host_run(cpu, input, masks, false, &cpu_flags);
                REQUIRE(want.size() > 20);
                compare_exact(host_run(gpu, input, masks, false, &gpu_flags),
                              want);
                CHECK(gpu_flags == cpu_flags);
                if (c.keep) {
                    CHECK(std::ranges::count(cpu_flags, true) > 0);
                } else {
                    CHECK(std::ranges::count(cpu_flags, true) == 0);
                }
            }
        }
    }
    SECTION("uint64 carry (16-bit, smeared, delays to 8200)") {
        const plans::FDMTPlan plan(700, 1200, 32, 2048, 0.001F,
                                   std::vector<IndexType>{0, 4100, 8200});
        REQUIRE_FALSE(algorithms::detail::int_search_fits_u32(plan, true, 16));
        const auto masks  = mask_list(true);
        const auto stream = waterfalls(plan, 1, masks.size());
        const auto input  = pack_stream(stream, 32, 2048, kDepth16).packed;
        const auto cfg =
            packed_cfg(PeakFindingMode::kContiguousPeakPerWidth, 16);
        auto cpu        = make_packed(plan, cfg, Exec::cpu(), ctor);
        auto gpu        = make_packed(plan, cfg, gexec, ctor);
        const auto want = host_run(cpu, input, masks, true);
        REQUIRE(want.size() > 20);
        compare_exact(host_run(gpu, input, masks, true), want);
    }
}

TEST_CASE("GPU FDMTBoxcar packed per-call masks: the screens skip tiles",
          "[gpu][parity][boxcar][kill][mask][packed]") {
    const Exec gexec = test::gpu_exec();
    // Quiet noise and a high threshold: runs close, so the prefix screen
    // (per-call tables' group bounds) and the Kadane gate (per-call cuts)
    // skip tiles; the dense tests above keep runs open, so every tile takes
    // the bookkeeping there. 8-bit rows on 256 channels carry in uint32
    // (the int32 Kadane gate); 16-bit rows with delays to 8200 carry in
    // uint64 (the float gate on centred sums). Heavy kills move the cuts.
    struct Case {
        const char* name;
        SizeType nchans;
        std::vector<IndexType> dms;
        unsigned nbits;
        float mean;
        float sigma;
        SizeType ns;
        float f_lo;
        float f_hi;
        float tsamp;
    };
    const std::vector<Case> cases = {
        {"8-bit",
         256,
         {0, 2, 5, 9, 14, 20, 30, 45, 60},
         8,
         128.0F,
         10.0F,
         4096,
         1200.0F,
         1500.0F,
         64e-6F},
        {"16-bit uint64",
         32,
         {0, 4100, 8200},
         16,
         30000.0F,
         3000.0F,
         4096,
         700.0F,
         1200.0F,
         0.001F},
    };
    for (const auto& c : cases) {
        const plans::FDMTPlan plan(c.f_lo, c.f_hi, c.nchans, c.ns, c.tsamp,
                                   c.dms, "valid", 0);
        REQUIRE(algorithms::detail::int_search_fits_u32(plan, true, c.nbits) ==
                (c.nbits == 8));
        const SizeType nc = plan.get_nchans();
        const SizeType ns = plan.get_nsamps();
        const SizeType nb = 6;
        const SizeType rb = bit_pack_utils::packed_row_bytes(ns, c.nbits);
        const float top   = c.nbits == 16 ? 65535.0F : 255.0F;
        std::vector<std::vector<uint8_t>> input;
        Masks masks;
        for (SizeType b = 0; b < nb; ++b) {
            const auto x = test_random::normal<float>(nc * ns, 40 + b);
            std::vector<uint8_t> p(nc * rb);
            for (SizeType ch = 0; ch < nc; ++ch) {
                for (SizeType t = 0; t < ns; ++t) {
                    // Bright boxes, some crossing block boundaries.
                    const SizeType at = (b * ns) + t;
                    const bool pulse  = (at % 1500) < (3 + (at / 1500) % 20);
                    const float v     = c.mean + (c.sigma * x[(ch * ns) + t]) +
                                        (pulse ? 0.4F * c.sigma : 0.0F);
                    const auto code   = static_cast<uint32_t>(
                        std::clamp(std::round(v), 0.0F, top));
                    if (c.nbits == 16) {
                        bit_pack_utils::write_packed_sample<16>(
                            p.data() + (ch * rb), t, code);
                    } else {
                        bit_pack_utils::write_packed_sample<8>(
                            p.data() + (ch * rb), t, code);
                    }
                }
            }
            input.push_back(std::move(p));
            masks.push_back(random_mask(nc, 160 + static_cast<unsigned>(b),
                                        0.1 + (0.12 * static_cast<double>(b))));
        }
        masks[0] = {};
        for (const auto screen :
             {BoxcarScreenMode::kPrefix, BoxcarScreenMode::kKadane}) {
            for (const auto mode : {PeakFindingMode::kContiguousPeakPerWidth,
                                    PeakFindingMode::kAllAboveThreshold}) {
                DYNAMIC_SECTION(c.name << " screen " << static_cast<int>(screen)
                                       << " mode " << static_cast<int>(mode)) {
                    // Dense widths: the prefix screen groups them (sparse
                    // widths leave each to the per-width check).
                    BoxcarConfig cfg{.max_boxcar = 256};
                    cfg.wtsp             = 1.05F;
                    cfg.detect_thresh    = 6.0F;
                    cfg.noise_sigma      = c.sigma;
                    cfg.input_nbits      = static_cast<int>(c.nbits);
                    cfg.input_mean       = c.mean;
                    cfg.peak_mode        = mode;
                    cfg.screen_mode      = screen;
                    cfg.max_candidates   = 1U << 20;
                    cfg.max_cands_per_dm = 0;
                    auto cpu             = make_packed(plan, cfg, Exec::cpu());
                    auto gpu             = make_packed(plan, cfg, gexec);
                    const auto& widths = gpu.get_search_plans().front().widths;
                    REQUIRE_FALSE(
                        algorithms::detail::boxcar_screen_groups(widths, false)
                            .empty());
                    const auto want = host_run(cpu, input, masks, true);
                    REQUIRE(want.size() > 20);
                    compare_exact(host_run(gpu, input, masks, true), want);
                }
            }
        }
    }
}

TEST_CASE("GPU FDMTBoxcar packed per-call masks: the catch-all",
          "[gpu][parity][boxcar][kill][mask][packed]") {
    const Exec gexec = test::gpu_exec();
    // The windowed top waits over a block: entries older than the newest
    // share the catch-all (the CPU keeps more entries, so it is no oracle
    // here). Killed channels read the mean code, so without box smearing
    // the packed search equals the float one on codes minus the mean, whose
    // catch-all is checked against the reference above.
    const float tsamp = 455.6e-6F;
    const auto grid   = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, 600.0F, tsamp, tsamp, 1100.0F, 1714.0F, 1152, 1.1F);
    const plans::FDMTPlan plan(1100.0F, 1714.0F, 1152, 128, tsamp, grid,
                               "valid", 3);
    const SizeType nc = plan.get_nchans();
    const SizeType ns = plan.get_nsamps();
    const SizeType nb = 48;
    Masks masks;
    for (SizeType b = 0; b < nb; ++b) {
        std::vector<uint8_t> m(nc, 1);
        const auto kill = [&](double lo, double hi) {
            for (auto c = static_cast<SizeType>(lo * nc);
                 c < static_cast<SizeType>(hi * nc); ++c) {
                m[c] = 0;
            }
        };
        kill(b < nb / 2 ? 0.0 : 0.7, b < nb / 2 ? 0.3 : 1.0);
        if (b % 5 == 0) {
            kill(0.5, 0.6);
        }
        masks.push_back(std::move(m));
    }
    masks[0] = {};
    std::vector<std::vector<uint8_t>> packed;
    std::vector<std::vector<float>> centred;
    for (SizeType b = 0; b < nb; ++b) {
        const auto x = test_random::normal<float>(nc * ns, 900 + b);
        std::vector<uint8_t> p(nc * ns);
        std::vector<float> c(nc * ns);
        for (SizeType i = 0; i < x.size(); ++i) {
            const float v =
                std::clamp(std::round(128.0F + (10.0F * x[i])), 0.0F, 255.0F);
            p[i] = static_cast<uint8_t>(v);
            c[i] = v - 128.0F;
        }
        packed.push_back(std::move(p));
        centred.push_back(std::move(c));
    }
    for (const auto mode : {PeakFindingMode::kContiguousPeakPerWidth,
                            PeakFindingMode::kAllAboveThreshold}) {
        DYNAMIC_SECTION("mode " << static_cast<int>(mode)) {
            BoxcarConfig fl{.max_boxcar = 24};
            fl.detect_thresh    = 4.75F;
            fl.noise_sigma      = 10.0F;
            fl.peak_mode        = mode;
            fl.skip_cold_prefix = false;
            fl.per_call_masks   = true;
            fl.max_candidates   = 1U << 20;
            auto pk             = fl;
            pk.input_nbits      = 8;
            pk.input_mean       = 128.0F;
            auto kd             = pk;
            kd.screen_mode      = BoxcarScreenMode::kKadane;
            auto pf             = pk;
            pf.screen_mode      = BoxcarScreenMode::kPrefix;
            // The skewed path (search latency) on every engine: an explicit
            // (shortest) chunk keeps the path the budget gives (an automatic
            // one takes the faster direct path where it fits).
            const SizeType chunk = 256;
            const auto minimum   = [&](const BoxcarConfig& c, bool smear) {
                return FDMTBoxcar::estimate_minimum_memory(
                    plan, c, smear, gexec, 1, algorithms::kFDMTAutoFuse, chunk);
            };
            const auto min  = minimum(pk, false);
            SizeType budget = 0;
            for (const auto& [c, smear] :
                 {std::pair{pk, false}, std::pair{fl, false},
                  std::pair{kd, false}, std::pair{kd, true},
                  std::pair{pf, true}}) {
                budget = std::max(budget, minimum(c, smear).max_memory_bytes);
            }
            FDMTBoxcar a(plan, pk, false, gexec, 1, algorithms::kFDMTAutoFuse,
                         chunk, budget);
            FDMTBoxcar b(plan, fl, false, gexec, 1, algorithms::kFDMTAutoFuse,
                         chunk, budget);
            // The Kadane gate's catch-all cuts: exact against the prefix
            // screen (both exact searches), with box smearing too.
            FDMTBoxcar ka(plan, kd, false, gexec, 1, algorithms::kFDMTAutoFuse,
                          chunk, budget);
            FDMTBoxcar ks(plan, kd, true, gexec, 1, algorithms::kFDMTAutoFuse,
                          chunk, budget);
            FDMTBoxcar ps(plan, pf, true, gexec, 1, algorithms::kFDMTAutoFuse,
                          chunk, budget);
            INFO(min.selected_path);
            REQUIRE(a.get_search_latency() > ns);
            REQUIRE(b.get_search_latency() == a.get_search_latency());
            REQUIRE(ka.get_search_latency() == a.get_search_latency());
            REQUIRE(ks.get_search_latency() == ps.get_search_latency());
            REQUIRE(ks.get_search_latency() > ns);
            std::vector<RawCandidate> got;
            std::vector<RawCandidate> want;
            std::vector<RawCandidate> kad;
            std::vector<RawCandidate> ksm;
            std::vector<RawCandidate> psm;
            for (SizeType k = 0; k < nb; ++k) {
                const std::span<const uint8_t> in(packed[k]);
                if (k == 0) {
                    append(got, a.execute(in));
                    append(want, b.execute(std::span<const float>(centred[k])));
                    append(kad, ka.execute(in));
                    append(ksm, ks.execute(in));
                    append(psm, ps.execute(in));
                    continue;
                }
                const std::span<const uint8_t> m(masks[k]);
                append(got, a.execute(in, m));
                append(want, b.execute(std::span<const float>(centred[k]), m));
                append(kad, ka.execute(in, m));
                append(ksm, ks.execute(in, m));
                append(psm, ps.execute(in, m));
            }
            append(got, a.drain());
            append(want, b.drain());
            append(kad, ka.drain());
            append(ksm, ks.drain());
            append(psm, ps.drain());
            REQUIRE(want.size() > 50);
            compare(got, want);
            compare_exact(kad, got);
            REQUIRE(psm.size() > 50);
            compare_exact(ksm, psm);
        }
    }
}

TEST_CASE("GPU FDMTBoxcar packed per-call masks: queued calls, memory and "
          "limits",
          "[gpu][boxcar][kill][mask][packed]") {
    const Exec gexec  = test::gpu_exec();
    const auto plan   = mask_plan(2);
    const auto masks  = mask_list(true);
    const auto stream = waterfalls(plan, 1, masks.size());
    const auto input  = pack_stream(stream, 32, 400, kDepth8).packed;
    const auto cfg    = packed_cfg(PeakFindingMode::kContiguousPeakPerWidth);

    SECTION("calls queued without host sync") {
        // Every block in its own device buffer, queued back to back; the
        // first per-call mask arrives right after an unmasked queued call.
        auto cpu        = make_packed(plan, cfg, Exec::cpu());
        const auto want = host_run(cpu, input, masks);
        auto gpu        = make_packed(plan, cfg, gexec);
        cudaStream_t st;
        gpu_utils::check_gpu_call(cudaStreamCreate(&st));
        std::vector<thrust::device_vector<uint8_t>> bufs;
        for (const auto& b : input) {
            bufs.emplace_back(b.begin(), b.end());
        }
        gpu_utils::check_gpu_call(cudaDeviceSynchronize());
        std::vector<RawCandidate> got;
        for (SizeType k = 0; k < input.size(); ++k) {
            const DeviceSpan<const uint8_t> span(
                thrust::raw_pointer_cast(bufs[k].data()), bufs[k].size(),
                {gexec.backend, 0});
            const auto view =
                k == 0 ? gpu.execute(span, Stream{st})
                       : gpu.execute(span, std::span<const uint8_t>(masks[k]),
                                     Stream{st});
            (void)view;
            append(got, gpu.copy_result(Stream{st}));
        }
        append(got, gpu.flush());
        compare_exact(got, want);
        gpu_utils::check_gpu_call(cudaStreamDestroy(st));
    }

    SECTION("memory is accounted; declared masks keep the estimate") {
        auto gpu          = make_packed(plan, cfg, gexec);
        const auto before = gpu.get_memory_usage();
        (void)gpu.execute(std::span<const uint8_t>(input[1]),
                          std::span<const uint8_t>(masks[1]));
        const auto after = gpu.get_memory_usage();
        CHECK(after.plan > before.plan);
        CHECK(after.host > before.host);
        CHECK(after.budgeted() <= algorithms::kFDMTDefaultMaxMemory);
        for (const auto [on_gpu, screen] :
             {std::pair{true, BoxcarScreenMode::kPrefix},
              std::pair{false, BoxcarScreenMode::kPrefix},
              std::pair{true, BoxcarScreenMode::kKadane},
              std::pair{false, BoxcarScreenMode::kKadane}}) {
            INFO("gpu " << on_gpu << " screen " << static_cast<int>(screen));
            const Exec ex           = on_gpu ? gexec : Exec::cpu();
            auto base               = cfg;
            base.screen_mode        = screen;
            auto declared           = base;
            declared.per_call_masks = true;
            const auto est =
                FDMTBoxcar::estimate_memory(plan, declared, true, ex);
            auto search = make_packed(plan, declared, ex);
            CHECK(search.get_memory_usage().total() == est.usage.total());
            CHECK(search.get_memory_usage().host == est.usage.host);
            auto lazy = make_packed(plan, base, ex);
            // Device input on the GPU (host input stages the block).
            thrust::device_vector<uint8_t> buf(input[0].size());
            std::vector<RawCandidate> got;
            std::vector<RawCandidate> want;
            for (SizeType k = 1; k < input.size(); ++k) {
                const std::span<const uint8_t> mask(masks[k]);
                if (on_gpu) {
                    thrust::copy(input[k].begin(), input[k].end(), buf.begin());
                    const DeviceSpan<const uint8_t> span(
                        thrust::raw_pointer_cast(buf.data()), buf.size(),
                        {gexec.backend, 0});
                    (void)search.execute(span, mask);
                    gpu_utils::check_gpu_call(cudaDeviceSynchronize());
                    append(got, search.copy_result());
                } else {
                    append(got, search.execute(
                                    std::span<const uint8_t>(input[k]), mask));
                }
                append(want,
                       lazy.execute(std::span<const uint8_t>(input[k]), mask));
                CHECK(search.get_memory_usage().total() == est.usage.total());
            }
            append(got, search.drain());
            append(want, lazy.drain());
            CHECK(search.get_memory_usage().total() == est.usage.total());
            REQUIRE(want.size() > 20);
            compare_exact(got, want);
        }
    }
}

TEST_CASE("GPU FDMTBoxcar 1-bit and 4-bit kill-mask, screen-mode, subband "
          "and tail parity",
          "[gpu][boxcar][kill][mask][packed]") {
    const Exec gexec  = test::gpu_exec();
    const auto plan   = mask_plan(2);
    const auto masks  = mask_list(true);
    const auto stream = waterfalls(plan, 1, masks.size());
    std::vector<uint8_t> ctor_m(32, 1);
    ctor_m[2]               = 0;
    ctor_m[3]               = 0;
    ctor_m[19]              = 0;
    const SizeType tail_len = 137;
    for (const SizeType nbits : {SizeType{1}, SizeType{4}}) {
        const uint32_t maxv = (1U << nbits) - 1U;
        const float mean    = nbits == 1 ? 0.0F : static_cast<float>(maxv / 2);
        const float sigma   = nbits == 1 ? 0.5F : 1.0F;
        // Pack stream deterministically into [0, maxv] integer codes.
        std::vector<std::vector<uint8_t>> packed;
        packed.reserve(stream.size());
        for (const auto& blk : stream) {
            std::vector<uint32_t> codes(blk.size());
            for (SizeType i = 0; i < codes.size(); ++i) {
                codes[i] = nbits == 1 ? (blk[i] > 0.0F ? 1U : 0U)
                                      : static_cast<uint32_t>(std::clamp(
                                            static_cast<int>(std::lround(
                                                mean + (blk[i] * 1.5F))),
                                            0, static_cast<int>(maxv)));
            }
            packed.push_back(test::pack_rows(codes, plan.get_nchans(),
                                             plan.get_nsamps(), nbits));
        }
        for (const BoxcarScreenMode screen :
             {BoxcarScreenMode::kPrefix, BoxcarScreenMode::kKadane}) {
            DYNAMIC_SECTION(
                "nbits=" << nbits << " screen=" << static_cast<int>(screen)) {
                auto cfg = packed_cfg(PeakFindingMode::kContiguousPeakPerWidth);
                cfg.input_nbits    = nbits;
                cfg.input_mean     = mean;
                cfg.noise_sigma    = sigma;
                cfg.detect_thresh  = 4.0F;
                cfg.screen_mode    = screen;
                cfg.per_call_masks = true;
                FDMTBoxcar cpu(plan, cfg, true, Exec::cpu(1), 1,
                               algorithms::kFDMTAutoFuse, 0,
                               algorithms::kFDMTDefaultMaxMemory, ctor_m);
                FDMTBoxcar gpu(plan, cfg, true, gexec, 1,
                               algorithms::kFDMTAutoFuse, 0,
                               algorithms::kFDMTDefaultMaxMemory, ctor_m);
                CHECK_FALSE(cpu.selected_path().empty());
                CHECK_FALSE(gpu.selected_path().empty());
                CHECK(cpu.get_max_memory_bytes() ==
                      algorithms::kFDMTDefaultMaxMemory);
                CHECK(gpu.get_max_memory_bytes() ==
                      algorithms::kFDMTDefaultMaxMemory);
                std::vector<RawCandidate> want;
                std::vector<RawCandidate> got;
                for (SizeType k = 0; k + 1 < packed.size(); ++k) {
                    const std::span<const uint8_t> in(packed[k]);
                    const std::span<const uint8_t> m(masks[k]);
                    append(want, cpu.execute(in, m));
                    append(got, gpu.execute(in, m));
                }
                append(want, cpu.drain(std::span<const uint8_t>(packed.back()),
                                       tail_len,
                                       std::span<const uint8_t>(masks.back())));
                append(got, gpu.drain(std::span<const uint8_t>(packed.back()),
                                      tail_len,
                                      std::span<const uint8_t>(masks.back())));
                compare_exact(got, want);
            }
        }
    }
}
