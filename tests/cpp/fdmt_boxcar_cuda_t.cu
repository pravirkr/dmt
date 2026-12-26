#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <thrust/device_vector.h>

#include "dmt/bit_pack_utils.hpp"
#include "dmt/boxcar.hpp"
#include "dmt/engines.hpp"
#include "dmt/fdmt_int_tree.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_utils.cuh"

#include "fdmt_boxcar_nan_cases.hpp"
#include "fdmt_boxcar_reference.hpp"
#include "fdmt_tail_cases.hpp"
#include "test_helpers.hpp"

using namespace boxcar_test;

TEST_CASE("FDMTBoxcar GPU Kadane screen recovers after a NaN block",
          "[boxcar][gpu]") {
    test::check_nan_block_does_not_blind(test::gpu_exec());
}

TEST_CASE("FDMT GPU execute_tail: blocks plus a short tail equal one pass",
          "[fdmt][gpu]") {
    boxcar_test::check_fdmt_tail(test::gpu_exec());
}

TEST_CASE("FDMTBoxcar GPU drain(tail): blocks plus a short tail equal one "
          "pass",
          "[boxcar][gpu]") {
    boxcar_test::check_boxcar_tail(test::gpu_exec());
}

TEST_CASE("GPU device-memory tails match host-memory tails",
          "[fdmt][boxcar][gpu]") {
    constexpr SizeType kTail = 45;
    const plans::FDMTPlan plan(1200.0F, 1600.0F, 16, 128, 0.001F,
                               std::vector<IndexType>{0, 3, 8, 15, 24, 40},
                               "valid");
    const Exec exec = test::gpu_exec();
    const Device dev{exec.backend, exec.device};
    const SizeType n = plan.get_nchans() * plan.get_nsamps();
    const SizeType m = plan.get_dmt_size();
    const auto codes = test_random::uniform_int<uint8_t>(3 * n, 93, 76, 180);
    std::vector<float> values(codes.size());
    for (SizeType i = 0; i < codes.size(); ++i) {
        values[i] = (static_cast<float>(codes[i]) - 128.0F) / 30.0F;
    }

    const auto check = [&]<typename T>(const std::vector<T>& in) {
        constexpr bool kPacked = std::is_same_v<T, uint8_t>;
        CAPTURE(kPacked);
        const auto host_block = [&](SizeType k) {
            return std::span<const T>(in).subspan(k * n, n);
        };
        thrust::device_vector<T> buf(n);
        const auto device_block = [&](SizeType k) {
            const auto h = host_block(k);
            thrust::copy(h.begin(), h.end(), buf.begin());
            return DeviceSpan<const T>(thrust::raw_pointer_cast(buf.data()), n,
                                       dev);
        };

        // FDMT with its own history, then with a BeamState.
        for (const bool state : {false, true}) {
            CAPTURE(state);
            FDMT host(plan, true, exec);
            FDMT device(plan, true, exec);
            auto st = device.create_beam_state();
            std::vector<float> want(m);
            thrust::device_vector<float> d_out(m);
            const DeviceSpan<float> o(thrust::raw_pointer_cast(d_out.data()), m,
                                      dev);
            const auto run = [&](auto&&... args) {
                state ? device.execute(args..., st) : device.execute(args...);
            };
            const auto run_tail = [&](auto&&... args) {
                state ? device.execute_tail(args..., st)
                      : device.execute_tail(args...);
            };
            for (SizeType k = 0; k < 3; ++k) {
                const auto h = host_block(k);
                const auto d = device_block(k);
                if constexpr (kPacked) {
                    if (k < 2) {
                        host.execute(h, 8, want);
                        run(d, SizeType{8}, o);
                    } else {
                        host.execute_tail(h, 8, kTail, want);
                        run_tail(d, SizeType{8}, kTail, o);
                    }
                } else {
                    if (k < 2) {
                        host.execute(h, want);
                        run(d, o);
                    } else {
                        host.execute_tail(h, kTail, want);
                        run_tail(d, kTail, o);
                    }
                }
                REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
                std::vector<float> got(m);
                thrust::copy(d_out.begin(), d_out.end(), got.begin());
                REQUIRE(got == want);
            }
        }

        BoxcarConfig cfg;
        cfg.max_boxcar       = 16;
        cfg.wtsp             = 1.5F;
        cfg.detect_thresh    = 2.5F;
        cfg.max_candidates   = SizeType{1} << 20;
        cfg.max_cands_per_dm = 0;
        if constexpr (kPacked) {
            cfg.input_nbits = 8;
            cfg.input_mean  = 128.0F;
            cfg.noise_sigma = 30.0F;
        }
        FDMTBoxcar host(plan, cfg, true, exec);
        FDMTBoxcar device(plan, cfg, true, exec);
        std::vector<RawCandidate> want;
        std::vector<RawCandidate> got;
        for (SizeType k = 0; k < 2; ++k) {
            append(want, host.execute(host_block(k)));
            (void)device.execute(device_block(k));
            append(got, device.copy_result());
        }
        append(want, host.drain(host_block(2), kTail));
        append(got, device.drain(device_block(2), kTail));
        REQUIRE(want.size() > 20);
        compare_exact(got, want);
    };
    check(codes);
    check(values);
}

TEST_CASE("FDMTBoxcar GPU host and device APIs match direct reference",
          "[gpu][parity][boxcar]") {
    const plans::FDMTPlan plan(700, 1200, 7, 733, 0.001F,
                               std::vector<IndexType>{-73, -12, 0, 4, 97},
                               "valid", 2);
    const auto input = waterfalls(plan, 2, 3);
    for (const bool smear : {true, false}) {
        for (const auto mode : {PeakFindingMode::kContiguousPeakPerWidth,
                                PeakFindingMode::kContiguousPeakAcrossWidths,
                                PeakFindingMode::kAllAboveThreshold}) {
            BoxcarConfig cfg;
            cfg.max_boxcar       = 37;
            cfg.wtsp             = 1;
            cfg.detect_thresh    = 2.7F;
            cfg.peak_mode        = mode;
            cfg.max_candidates   = 500000;
            cfg.max_cands_per_dm = 0;
            const auto expected = batched_reference(plan, cfg, smear, 2, input);
            for (const SizeType chunk : {SizeType{64}, plan.get_nsamps()}) {
                const Exec exec = test::gpu_exec();
                FDMTBoxcar search(plan, cfg, smear, exec, 2,
                                  algorithms::kFDMTAutoFuse, chunk);
                std::vector<RawCandidate> actual;
                for (const auto& block : input) {
                    append(actual, search.execute(block));
                }
                append(actual, search.flush());
                compare(actual, expected);

                cudaStream_t stream;
                gpu_utils::check_gpu_call(cudaStreamCreate(&stream));
                search.reset_history(Stream{stream});
                thrust::device_vector<float> device_input(input.front().size());
                auto* ptr = thrust::raw_pointer_cast(device_input.data());
                actual.clear();
                for (const auto& block : input) {
                    gpu_utils::check_gpu_call(cudaMemcpyAsync(
                        ptr, block.data(), block.size() * sizeof(float),
                        cudaMemcpyHostToDevice, stream));
                    const auto result = search.execute(
                        DeviceSpan<const float>(ptr, block.size(),
                                                {exec.backend, 0}),
                        Stream{stream});
                    CHECK(result.candidates.size() == cfg.max_candidates);
                    CHECK(result.counts.size() == 1);
                    append(actual, search.copy_result(Stream{stream}));
                }
                (void)search.flush_device(Stream{stream});
                append(actual, search.copy_result(Stream{stream}));
                compare(actual, expected);
                (void)search.flush_device(Stream{stream});
                CHECK(search.copy_result(Stream{stream}).candidates.empty());
                CHECK_THROWS_AS(
                    search.execute(DeviceSpan<const float>(
                        ptr, device_input.size(), {Backend::kCPU, 0})),
                    std::invalid_argument);
                CHECK_THROWS_AS(
                    search.execute(DeviceSpan<const float>(
                        ptr, device_input.size(), {exec.backend, 100})),
                    std::invalid_argument);
                gpu_utils::check_gpu_call(cudaStreamDestroy(stream));
            }
        }
    }
}

TEST_CASE("FDMTBoxcar GPU supports width 4096 and bounded overflow",
          "[gpu][parity][boxcar]") {
    plans::FDMTPlan plan(700, 1200, 3, 1047, 0.001F,
                         std::vector<IndexType>{-5, 0, 7}, "valid", 1);
    const auto input = waterfalls(plan, 1, 5);
    BoxcarConfig cfg;
    cfg.max_boxcar       = 4096;
    cfg.wtsp             = 2;
    cfg.detect_thresh    = 4;
    cfg.max_cands_per_dm = 0;
    const auto expected  = reference(plan, cfg, true, 1, input);
    FDMTBoxcar search(plan, cfg, true, test::gpu_exec(), 1,
                      algorithms::kFDMTAutoFuse, 128);
    std::vector<RawCandidate> actual;
    for (const auto& block : input) {
        append(actual, search.execute(block));
    }
    append(actual, search.flush());
    compare(actual, expected);

    cfg.max_boxcar       = 9;
    cfg.wtsp             = 1;
    cfg.detect_thresh    = 1;
    cfg.max_candidates   = 2;
    cfg.max_cands_per_dm = 3;
    cfg.skip_cold_prefix = false;
    cfg.peak_mode        = PeakFindingMode::kAllAboveThreshold;
    FDMTBoxcar limited(plan, cfg, true, test::gpu_exec());
    std::vector<float> loud(3 * plan.get_nsamps(), 20);
    const auto result = limited.execute(loud);
    CHECK(result.emitted_count == 2);
    CHECK(result.overflowed());
    CHECK(result.dropped_per_dm > 0);
    CHECK(result.dropped_global > 0);
    CHECK(result.total_detected ==
          result.emitted_count + result.dropped_global + result.dropped_per_dm);
    limited.reset_history();
    std::ranges::fill(loud, 0.0F);
    CHECK(limited.execute(loud).candidates.empty());
}

TEST_CASE("FDMTBoxcar GPU searches plans whose root plane exceeds 32 bits",
          "[gpu][parity][boxcar]") {
    // 1024 delay trials x 2,101,248 samples: the root plane has more than
    // INT32_MAX elements. Standalone FDMT on the GPU rejects it (it writes
    // that plane); FDMTBoxcar never materialises it and must match the CPU.
    constexpr SizeType kNsamps = (SizeType{1} << 21) + 4096;
    constexpr IndexType kDtMax = 1023;
    static_assert(SizeType{kDtMax + 1} * kNsamps >
                  SizeType{std::numeric_limits<int32_t>::max()});
    CHECK_THROWS_AS(FDMT(1200.0F, 1500.0F, 4, kNsamps, 0.001F, kDtMax, 0, 1,
                         true, "valid", test::gpu_exec()),
                    std::invalid_argument);

    const plans::FDMTPlan plan(1200.0F, 1500.0F, 4, kNsamps, 0.001F, kDtMax);
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> dist(-3, 3);
    std::vector<float> block(plan.get_nchans() * kNsamps);
    for (auto& v : block) {
        v = static_cast<float>(dist(rng));
    }
    // A bright pulse at zero delay, late in the block (row offsets past the
    // 32-bit range of the full-block root layout).
    const SizeType t_pulse = kNsamps - 50000;
    for (SizeType c = 0; c < plan.get_nchans(); ++c) {
        for (SizeType t = t_pulse; t < t_pulse + 3; ++t) {
            block[(c * kNsamps) + t] += 40.0F;
        }
    }
    BoxcarConfig cfg;
    cfg.max_boxcar       = 4;
    cfg.detect_thresh    = 7.0F;
    cfg.noise_sigma      = 2.0F;
    cfg.peak_mode        = PeakFindingMode::kContiguousPeakAcrossWidths;
    cfg.max_candidates   = SizeType{1} << 16;
    cfg.max_cands_per_dm = 0;
    FDMTBoxcar cpu(plan, cfg, true, Exec::cpu());
    FDMTBoxcar gpu(plan, cfg, true, test::gpu_exec());
    std::vector<RawCandidate> expected;
    std::vector<RawCandidate> actual;
    append(expected, cpu.execute(block));
    append(expected, cpu.flush());
    append(actual, gpu.execute(block));
    append(actual, gpu.flush());
    REQUIRE_FALSE(expected.empty());
    CHECK(std::ranges::any_of(expected, [&](const RawCandidate& c) {
        return c.peak_sample >= t_pulse && c.peak_sample < t_pulse + 8;
    }));
    compare(actual, expected);
}

TEST_CASE("FDMTBoxcar GPU accepts all 4096 integer width trials",
          "[gpu][boxcar]") {
    plans::FDMTPlan plan(700, 1200, 2, 17, 0.001F, 1);
    BoxcarConfig cfg;
    cfg.max_boxcar = 4096;
    cfg.wtsp       = 1;
    cfg.peak_mode  = PeakFindingMode::kAllAboveThreshold;
    FDMTBoxcar search(plan, cfg, true, test::gpu_exec());
    std::vector<float> zero(34);
    CHECK(search.get_search_plans().front().widths.size() == 4096);
    CHECK(search.execute(zero).candidates.empty());
    CHECK(search.flush().candidates.empty());
}

TEST_CASE("Packed FDMTBoxcar GPU searches boxes far wider than 4096",
          "[gpu][parity][boxcar][packed]") {
    // max_boxcar 65536 on 301 DM rows: each block's 1 MiB ring lives in
    // device memory, and the rows run in batches of 256 blocks that reuse
    // the rings. Exact against the CPU, across blocks shorter than the box.
    const plans::FDMTPlan plan(700, 1200, 16, 1024, 0.001F, 300);
    std::mt19937 random(11);
    std::vector<std::vector<uint8_t>> input(3, std::vector<uint8_t>(16 * 1024));
    for (auto& block : input) {
        for (auto& x : block) {
            x = static_cast<uint8_t>(random());
        }
    }
    BoxcarConfig cfg;
    cfg.input_nbits      = 8;
    cfg.input_mean       = 127.5F;
    cfg.noise_sigma      = std::sqrt(255.0F * 257.0F / 12.0F);
    cfg.max_boxcar       = 65536;
    cfg.wtsp             = 2;
    cfg.detect_thresh    = 2.5F;
    cfg.max_cands_per_dm = 0;
    cfg.max_candidates   = 1U << 20;
    const auto run       = [&](const Exec& exec) {
        FDMTBoxcar search(plan, cfg, true, exec);
        std::vector<RawCandidate> out;
        for (const auto& block : input) {
            append(out, search.execute(std::span<const uint8_t>(block)));
        }
        append(out, search.flush());
        return out;
    };
    const auto expected = run(Exec::cpu());
    REQUIRE(expected.size() > 100);
    compare(run(test::gpu_exec()), expected);
}

TEST_CASE("Packed FDMTBoxcar GPU fits max_boxcar 4096 with dense widths",
          "[gpu][parity][boxcar][packed]") {
    // Packed rows keep 64-bit prefixes: with the width screen, max_boxcar
    // 4096 needs about 145 KB per block, over the L40's 99 KB. The search
    // drops the screen and matches the CPU exactly.
    const plans::FDMTPlan plan(700, 1200, 7, 2048, 0.001F,
                               std::vector<IndexType>{-5, 0, 7, 40}, "valid",
                               1);
    std::mt19937 random(7);
    std::vector<std::vector<uint8_t>> input(4, std::vector<uint8_t>(7 * 2048));
    for (auto& block : input) {
        for (auto& x : block) {
            x = static_cast<uint8_t>(random());
        }
    }
    BoxcarConfig cfg;
    cfg.input_nbits      = 8;
    cfg.input_mean       = 127.5F;
    cfg.noise_sigma      = std::sqrt(255.0F * 257.0F / 12.0F);
    cfg.max_boxcar       = 4096;
    cfg.wtsp             = 1.02F;
    cfg.detect_thresh    = 2.5F;
    cfg.max_cands_per_dm = 0;
    cfg.max_candidates   = 1U << 20;
    const auto run       = [&](const Exec& exec) {
        FDMTBoxcar search(plan, cfg, true, exec);
        std::vector<RawCandidate> out;
        for (const auto& block : input) {
            append(out, search.execute(std::span<const uint8_t>(block)));
        }
        append(out, search.flush());
        return out;
    };
    const auto expected = run(Exec::cpu());
    REQUIRE(expected.size() > 100);
    compare(run(test::gpu_exec()), expected);

    // Float rows at the same width: the GPU's float prefix rings against
    // the CPU, within float rounding.
    const auto floats    = waterfalls(plan, 1, 3);
    BoxcarConfig fcfg    = cfg;
    fcfg.input_nbits     = 32;
    fcfg.input_mean      = 0.0F;
    fcfg.noise_sigma     = 1.0F;
    const auto run_float = [&](const Exec& exec) {
        FDMTBoxcar search(plan, fcfg, true, exec);
        std::vector<RawCandidate> out;
        for (const auto& block : floats) {
            append(out, search.execute(block));
        }
        append(out, search.flush());
        return out;
    };
    const auto expected_f = run_float(Exec::cpu());
    REQUIRE(expected_f.size() > 100);
    compare(run_float(test::gpu_exec()), expected_f);
}

TEST_CASE("Packed FDMTBoxcar GPU matches CPU on host and nondefault stream",
          "[gpu][parity][boxcar][packed]") {
    const plans::FDMTPlan plan(700, 1200, 7, 733, 0.001F,
                               std::vector<IndexType>{-73, -12, 0, 4, 97},
                               "valid", 2);
    constexpr SizeType beams = 2;
    for (const SizeType bits : {1, 2, 4, 8, 16}) {
        const SizeType bytes = (plan.get_nsamps() * bits + 7) / 8;
        std::mt19937 random(121);
        std::vector<std::vector<uint8_t>> input(
            7, std::vector<uint8_t>(beams * 7 * bytes));
        for (auto& block : input) {
            for (auto& x : block) {
                x = static_cast<uint8_t>(random());
            }
        }
        for (const bool smear : {true, false}) {
            for (const auto mode :
                 {PeakFindingMode::kContiguousPeakPerWidth,
                  PeakFindingMode::kContiguousPeakAcrossWidths,
                  PeakFindingMode::kAllAboveThreshold}) {
                DYNAMIC_SECTION("bits=" << bits << " smear=" << smear
                                        << " mode=" << static_cast<int>(mode)) {
                    BoxcarConfig cfg;
                    cfg.input_nbits       = bits;
                    const uint32_t maxval = (1U << bits) - 1;
                    cfg.input_mean        = maxval * 0.5F;
                    cfg.noise_sigma    = std::sqrt(static_cast<float>(maxval) *
                                                   (maxval + 2.0F) / 12.0F);
                    cfg.max_boxcar     = 4096;
                    cfg.detect_thresh  = 2.713F;
                    cfg.peak_mode      = mode;
                    cfg.max_candidates = 500000;
                    cfg.max_cands_per_dm = 0;
                    FDMTBoxcar cpu(plan, cfg, smear, Exec::cpu(), beams, 0, 64);
                    std::vector<RawCandidate> expected;
                    for (const auto& block : input) {
                        append(expected, cpu.execute(block));
                    }
                    append(expected, cpu.flush());
                    const Exec exec = test::gpu_exec();
                    FDMTBoxcar gpu(plan, cfg, smear, exec, beams,
                                   algorithms::kFDMTAutoFuse, 128);
                    std::vector<RawCandidate> actual;
                    for (const auto& block : input) {
                        append(actual, gpu.execute(block));
                    }
                    append(actual, gpu.flush());
                    compare(actual, expected);
                    cudaStream_t stream;
                    gpu_utils::check_gpu_call(cudaStreamCreate(&stream));
                    gpu.reset_history(Stream{stream});
                    thrust::device_vector<uint8_t> device_input(
                        input.front().size());
                    auto* ptr = thrust::raw_pointer_cast(device_input.data());
                    actual.clear();
                    for (const auto& block : input) {
                        gpu_utils::check_gpu_call(
                            cudaMemcpyAsync(ptr, block.data(), block.size(),
                                            cudaMemcpyHostToDevice, stream));
                        (void)gpu.execute(
                            DeviceSpan<const uint8_t>(ptr, block.size(),
                                                      {exec.backend, 0}),
                            Stream{stream});
                        append(actual, gpu.copy_result(Stream{stream}));
                    }
                    (void)gpu.flush_device(Stream{stream});
                    append(actual, gpu.copy_result(Stream{stream}));
                    compare(actual, expected);
                    gpu_utils::check_gpu_call(cudaStreamDestroy(stream));
                }
            }
        }
    }
}

TEST_CASE("GPU FDMTBoxcar kill mask agrees with the CPU",
          "[gpu][parity][boxcar][kill]") {
    // 512 channels at depth 1: packed input takes the direct levels and top,
    // float32 the tree. The mask kills channel 0, a run inside the lower
    // half and the whole upper half (rows without noise never detect; the
    // screen thresholds see their sentinels). Killed rows hold the largest
    // code or a strong float value. Packed candidates are bit-identical,
    // S/N included; float32 agrees within rounding near the threshold.
    // Host input and device input on a nondefault stream.
    const plans::FDMTPlan plan(1100.0F, 1714.0F, 512, 256, 455.6e-6F, 300, 0, 1,
                               "valid", 1);
    constexpr SizeType kBeams  = 2;
    constexpr SizeType kBlocks = 3;
    const SizeType nchans      = plan.get_nchans();
    std::vector<uint8_t> kill(nchans, 1);
    kill[0] = 0;
    std::fill(kill.begin() + 40, kill.begin() + 57, 0);
    std::fill(kill.begin() + 256, kill.end(), 0);
    const auto killed_row = [&](SizeType row) {
        return kill[row % nchans] == 0;
    };
    for (const SizeType bits : {SizeType{8}, SizeType{16}, SizeType{32}}) {
        DYNAMIC_SECTION("bits=" << bits) {
            const uint32_t maximum = bits == 32 ? 0U : (1U << bits) - 1U;
            const SizeType nsamps  = plan.get_nsamps();
            std::mt19937 random(static_cast<uint32_t>(5 + bits));
            std::normal_distribution<float> normal(0.0F, 1.0F);
            std::vector<std::vector<uint8_t>> packed(kBlocks);
            std::vector<std::vector<float>> floats(kBlocks);
            for (SizeType k = 0; k < kBlocks; ++k) {
                if (bits == 32) {
                    floats[k].resize(kBeams * nchans * nsamps);
                    for (SizeType i = 0; i < floats[k].size(); ++i) {
                        floats[k][i] =
                            killed_row(i / nsamps) ? 40.0F : normal(random);
                    }
                    continue;
                }
                const SizeType bytes = bits / 8;
                packed[k].resize(kBeams * nchans * nsamps * bytes);
                for (SizeType i = 0; i < kBeams * nchans * nsamps; ++i) {
                    const uint32_t v =
                        killed_row(i / nsamps) ? maximum : random() & maximum;
                    packed[k][i * bytes] = static_cast<uint8_t>(v);
                    if (bits == 16) {
                        packed[k][(i * 2) + 1] = static_cast<uint8_t>(v >> 8U);
                    }
                }
            }
            BoxcarConfig cfg{.max_boxcar    = 24,
                             .wtsp          = 1.5F,
                             .detect_thresh = 3.2F,
                             .noise_sigma   = 1.0F,
                             .peak_mode =
                                 PeakFindingMode::kContiguousPeakPerWidth};
            cfg.max_candidates   = 4000000;
            cfg.max_cands_per_dm = 0;
            if (bits != 32) {
                cfg.input_nbits = bits;
                cfg.input_mean  = static_cast<float>(maximum) * 0.5F;
                cfg.noise_sigma = std::sqrt(static_cast<float>(maximum) *
                                            (maximum + 2.0F) / 12.0F);
            }
            FDMTBoxcar cpu_s(plan, cfg, true, Exec::cpu(), kBeams,
                             algorithms::kFDMTAutoFuse, 64,
                             algorithms::kFDMTDefaultMaxMemory, kill);
            const Exec exec = test::gpu_exec();
            FDMTBoxcar gpu_s(plan, cfg, true, exec, kBeams,
                             algorithms::kFDMTAutoFuse, 0,
                             algorithms::kFDMTDefaultMaxMemory, kill);
            std::vector<RawCandidate> c;
            std::vector<RawCandidate> g;
            for (SizeType k = 0; k < kBlocks; ++k) {
                if (bits == 32) {
                    append(c, cpu_s.execute(floats[k]));
                    append(g, gpu_s.execute(floats[k]));
                } else {
                    append(c, cpu_s.execute(packed[k]));
                    append(g, gpu_s.execute(packed[k]));
                }
            }
            append(c, cpu_s.flush());
            append(g, gpu_s.flush());
            REQUIRE_FALSE(c.empty());
            for (const auto& x : c) {
                CHECK(x.chan_begin < 256);
            }
            const auto check = [&](std::vector<RawCandidate> actual) {
                if (bits == 32) {
                    compare_near_threshold(actual, c, cfg.detect_thresh);
                    return;
                }
                compare(actual, c);
                auto expected = c;
                sort(actual);
                sort(expected);
                for (SizeType i = 0; i < actual.size(); ++i) {
                    CHECK(actual[i].snr == expected[i].snr);
                }
            };
            check(g);
            // The transform's keep bytes (one per beam and channel): the
            // mask needs no block copy of its own, and host input is staged
            // chunk by chunk inside the transform.
            CHECK(gpu_s.get_memory_usage().staging ==
                  plan.get_nchans() * gpu_s.get_nbeams());

            cudaStream_t stream;
            gpu_utils::check_gpu_call(cudaStreamCreate(&stream));
            gpu_s.reset_history(Stream{stream});
            const SizeType size = bits == 32
                                      ? floats.front().size() * sizeof(float)
                                      : packed.front().size();
            thrust::device_vector<uint8_t> device_input(size);
            auto* ptr = thrust::raw_pointer_cast(device_input.data());
            std::vector<RawCandidate> d;
            for (SizeType k = 0; k < kBlocks; ++k) {
                const void* src =
                    bits == 32 ? static_cast<const void*>(floats[k].data())
                               : packed[k].data();
                gpu_utils::check_gpu_call(cudaMemcpyAsync(
                    ptr, src, size, cudaMemcpyHostToDevice, stream));
                if (bits == 32) {
                    (void)gpu_s.execute(DeviceSpan<const float>(
                                            reinterpret_cast<const float*>(ptr),
                                            floats[k].size(),
                                            {exec.backend, 0}),
                                        Stream{stream});
                } else {
                    (void)gpu_s.execute(
                        DeviceSpan<const uint8_t>(ptr, size, {exec.backend, 0}),
                        Stream{stream});
                }
                append(d, gpu_s.copy_result(Stream{stream}));
                // The caller's buffer is not modified.
                std::vector<uint8_t> back(size);
                gpu_utils::check_gpu_call(cudaMemcpyAsync(
                    back.data(), ptr, size, cudaMemcpyDeviceToHost, stream));
                gpu_utils::check_gpu_call(cudaStreamSynchronize(stream));
                CHECK(std::memcmp(back.data(), src, size) == 0);
            }
            (void)gpu_s.flush_device(Stream{stream});
            append(d, gpu_s.copy_result(Stream{stream}));
            check(d);
            gpu_utils::check_gpu_call(cudaStreamDestroy(stream));
        }
    }
}

TEST_CASE("FDMTBoxcar GPU screen modes match bit-for-bit",
          "[gpu][parity][boxcar][kadane]") {
    const plans::FDMTPlan plan(700, 1200, 7, 733, 0.001F,
                               std::vector<IndexType>{-73, -12, 0, 4, 97},
                               "valid", 2);
    const Exec gpu_exec = test::gpu_exec();

    SECTION("float streaming (rectangular, trapezoid, and async DeviceSpan)") {
        const auto input = waterfalls(plan, 2, 3);
        for (const auto& [trap, mode] :
             std::array<std::pair<bool, PeakFindingMode>, 3>{
                 {{false, PeakFindingMode::kContiguousPeakAcrossWidths},
                  {false, PeakFindingMode::kContiguousPeakPerWidth},
                  {true, PeakFindingMode::kContiguousPeakAcrossWidths}}}) {
            BoxcarConfig base_cfg;
            base_cfg.max_boxcar       = 64;
            base_cfg.wtsp             = 1.5F;
            base_cfg.detect_thresh    = 2.7F;
            base_cfg.peak_mode        = mode;
            base_cfg.use_trapezoid    = trap;
            base_cfg.max_candidates   = 500000;
            base_cfg.max_cands_per_dm = 0;

            FDMTBoxcar ref_gpu(plan, base_cfg, true, gpu_exec, 2,
                               algorithms::kFDMTAutoFuse, 64);
            std::vector<RawCandidate> expected;
            for (const auto& block : input) {
                append(expected, ref_gpu.execute(block));
            }
            append(expected, ref_gpu.drain());
            REQUIRE_FALSE(expected.empty());

            for (const auto screen :
                 {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
                BoxcarConfig cfg = base_cfg;
                cfg.screen_mode  = screen;
                FDMTBoxcar search(plan, cfg, true, gpu_exec, 2,
                                  algorithms::kFDMTAutoFuse, 64);
                std::vector<RawCandidate> actual;
                for (const auto& block : input) {
                    append(actual, search.execute(block));
                }
                append(actual, search.drain());
                compare(actual, expected);

                cudaStream_t stream;
                gpu_utils::check_gpu_call(cudaStreamCreate(&stream));
                search.reset_history(Stream{stream});
                thrust::device_vector<float> dev_in(input.front().size());
                auto* ptr = thrust::raw_pointer_cast(dev_in.data());
                actual.clear();
                for (const auto& block : input) {
                    gpu_utils::check_gpu_call(cudaMemcpyAsync(
                        ptr, block.data(), block.size() * sizeof(float),
                        cudaMemcpyHostToDevice, stream));
                    (void)search.execute(
                        DeviceSpan<const float>(ptr, block.size(),
                                                {gpu_exec.backend, 0}),
                        Stream{stream});
                    append(actual, search.copy_result(Stream{stream}));
                }
                gpu_utils::check_gpu_call(cudaStreamSynchronize(stream));
                append(actual, search.drain());
                compare(actual, expected);
                gpu_utils::check_gpu_call(cudaStreamDestroy(stream));
            }
        }
    }

    SECTION("packed 8-bit and 16-bit streaming match CPU") {
        constexpr SizeType kBeams = 2;
        for (const SizeType bits : {SizeType{8}, SizeType{16}}) {
            const SizeType bytes = (plan.get_nsamps() * bits + 7) / 8;
            std::mt19937 random(static_cast<uint32_t>(331 + bits));
            std::vector<std::vector<uint8_t>> input(
                3, std::vector<uint8_t>(kBeams * 7 * bytes));
            for (auto& block : input) {
                for (auto& x : block) {
                    x = static_cast<uint8_t>(random());
                }
            }
            BoxcarConfig cfg;
            cfg.input_nbits     = bits;
            const uint32_t maxv = (1U << bits) - 1U;
            cfg.input_mean      = static_cast<float>(maxv) * 0.5F;
            cfg.noise_sigma =
                std::sqrt(static_cast<float>(maxv) * (maxv + 2.0F) / 12.0F);
            cfg.max_boxcar       = 128;
            cfg.detect_thresh    = 2.75F;
            cfg.max_candidates   = 500000;
            cfg.max_cands_per_dm = 0;

            FDMTBoxcar cpu(plan, cfg, true, Exec::cpu(), kBeams, 0, 64);
            std::vector<RawCandidate> expected;
            for (const auto& block : input) {
                append(expected, cpu.execute(block));
            }
            append(expected, cpu.flush());
            REQUIRE_FALSE(expected.empty());

            for (const auto screen :
                 {BoxcarScreenMode::kPrefix, BoxcarScreenMode::kKadane,
                  BoxcarScreenMode::kNone}) {
                cfg.screen_mode = screen;
                FDMTBoxcar gpu(plan, cfg, true, gpu_exec, kBeams,
                               algorithms::kFDMTAutoFuse, 128);
                std::vector<RawCandidate> actual;
                for (const auto& block : input) {
                    append(actual, gpu.execute(block));
                }
                append(actual, gpu.flush());
                compare(actual, expected);
            }
        }
    }

    SECTION("per-call kill masks") {
        const auto input = waterfalls(plan, 1, 3);
        const std::vector<uint8_t> ctor_mask{1, 0, 1, 1, 1, 1, 1};
        const std::vector<std::vector<uint8_t>> masks = {
            {}, {1, 1, 0, 1, 1, 0, 1}, {1, 1, 1, 1, 0, 1, 1}};
        BoxcarConfig cfg;
        cfg.max_boxcar       = 64;
        cfg.wtsp             = 1.5F;
        cfg.detect_thresh    = 2.7F;
        cfg.max_candidates   = 500000;
        cfg.max_cands_per_dm = 0;

        auto run_screen = [&](BoxcarScreenMode screen) {
            cfg.screen_mode = screen;
            FDMTBoxcar s(plan, cfg, true, gpu_exec, 1,
                         algorithms::kFDMTAutoFuse, 64,
                         algorithms::kFDMTDefaultMaxMemory, ctor_mask);
            std::vector<RawCandidate> out;
            for (SizeType k = 0; k < input.size(); ++k) {
                if (masks[k].empty()) {
                    append(out, s.execute(input[k]));
                } else {
                    append(out, s.execute(std::span<const float>(input[k]),
                                          std::span<const uint8_t>(masks[k])));
                }
            }
            append(out, s.drain());
            return out;
        };
        const auto expected = run_screen(BoxcarScreenMode::kPrefix);
        REQUIRE_FALSE(expected.empty());
        for (const auto screen :
             {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
            compare(run_screen(screen), expected);
        }
    }

    SECTION("wide boxcars (> 4096, device-memory ring)") {
        const plans::FDMTPlan wide_plan(700, 1200, 7, 2048, 0.001F,
                                        std::vector<IndexType>{-5, 0, 7, 40},
                                        "valid", 1);
        const auto input = waterfalls(wide_plan, 1, 4);
        for (const SizeType max_w : {SizeType{8192}, SizeType{16384}}) {
            for (const auto screen :
                 {BoxcarScreenMode::kKadane, BoxcarScreenMode::kNone}) {
                BoxcarConfig cfg;
                cfg.max_boxcar       = max_w;
                cfg.wtsp             = 2.0F;
                cfg.detect_thresh    = 3.0F;
                cfg.screen_mode      = screen;
                cfg.max_candidates   = 1U << 20;
                cfg.max_cands_per_dm = 0;
                const auto expected = reference(wide_plan, cfg, true, 1, input);
                REQUIRE_FALSE(expected.empty());
                FDMTBoxcar gpu(wide_plan, cfg, true, gpu_exec, 1,
                               algorithms::kFDMTAutoFuse, 128);
                std::vector<RawCandidate> actual;
                for (const auto& block : input) {
                    append(actual, gpu.execute(block));
                }
                append(actual, gpu.flush());
                compare(actual, expected);
            }
        }
    }
}

TEST_CASE("GPU host-memory calls stage inside the budget",
          "[gpu][boxcar][budget]") {
    // FDMTBoxcar copies a host block chunk by chunk into a buffer reserved
    // at construction, FDMTFFTBoxcar the whole block (both part of the
    // budgeted usage): host calls allocate nothing. Plain FDMT still copies
    // the block and output plane on the first host call, outside its
    // budget.
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 64, 2048, 0.000256F, 200);
    const SizeType beams = 2;
    const SizeType block =
        beams * plan.get_nchans() * plan.get_nsamps() * sizeof(float);
    const auto input = waterfalls(plan, beams, 2);
    const Exec exec  = test::gpu_exec();
    BoxcarConfig cfg;
    cfg.max_boxcar = 16;

    SECTION("FDMTBoxcar") {
        FDMTBoxcar search(plan, cfg, true, exec, beams);
        const auto e =
            FDMTBoxcar::estimate_memory(plan, cfg, true, exec, beams);
        const auto before = search.get_memory_usage();
        CHECK(before.total() == e.usage.total());
        CHECK(before.staging == 0);
        (void)search.execute(std::span<const float>(input[0]));
        (void)search.execute(std::span<const float>(input[1]));
        CHECK(search.get_memory_usage().total() == before.total());
        CHECK(search.get_memory_usage().staging == 0);
    }
    SECTION("FDMTBoxcar, packed 8-bit input") {
        cfg.input_nbits = 8;
        cfg.input_mean  = 2.0F;
        FDMTBoxcar search(plan, cfg, true, exec, beams);
        const auto before = search.get_memory_usage();
        const std::vector<uint8_t> packed(block / sizeof(float), 2);
        (void)search.execute(std::span<const uint8_t>(packed));
        CHECK(search.get_memory_usage().total() == before.total());
        CHECK(search.get_memory_usage().staging == 0);
    }
    SECTION("FDMTFFTBoxcar") {
        algorithms::FDMTFFTBoxcar search(plan, cfg, true, exec, beams);
        const auto e = algorithms::FDMTFFTBoxcar::estimate_memory(
            plan, cfg, true, exec, beams);
        const auto before = search.get_memory_usage();
        CHECK(before.total() == e.usage.total());
        CHECK(before.staging == block / beams);
        (void)search.execute(std::span<const float>(input[0]));
        (void)search.execute(std::span<const float>(input[1]));
        CHECK(search.get_memory_usage().total() == before.total());
    }
    SECTION("FDMT") {
        FDMT fdmt(plan, true, exec, beams);
        const auto before = fdmt.get_memory_usage();
        std::vector<float> out(beams * plan.get_dmt_size());
        fdmt.execute(std::span<const float>(input[0]), std::span<float>(out));
        const auto after = fdmt.get_memory_usage();
        CHECK(after.workspace ==
              before.workspace +
                  ((block + (out.size() * sizeof(float))) / beams));
        fdmt.execute(std::span<const float>(input[1]), std::span<float>(out));
        CHECK(fdmt.get_memory_usage().total() == after.total());
    }
}

TEST_CASE("FDMTBoxcar GPU host input staged per chunk equals device input",
          "[gpu][boxcar][budget][parity]") {
    // Host blocks are copied chunk by chunk (rows `chunk` apart) into the
    // transform's reserved buffer. Every search path reads them as it reads
    // a device block: identical candidates, bit for bit, over several
    // blocks and drain(), and no memory beyond the estimate.
    const Exec exec   = test::gpu_exec();
    const float tsamp = 455.6e-6F;
    struct Case {
        std::string name;
        plans::FDMTPlan plan;
        SizeType nbits;
        SizeType beams;
        SizeType chunk;  // 0: automatic
        SizeType budget; // 0: default; 1: the minimum
        bool ctor_mask;
        bool call_masks;
        SizeType fuse; // kFDMTAutoFuse: direct levels where eligible
    };
    const SizeType kAuto = algorithms::kFDMTAutoFuse;
    const plans::FDMTPlan small(1200.0F, 1500.0F, 64, 2500, 0.000256F, 200);
    const plans::FDMTPlan sub(1100.0F, 1714.0F, 1152, 4096, tsamp, 2700, 0, 1,
                              "valid", 2);
    const plans::FDMTPlan chan_dm(1100.0F, 1714.0F, 256, 2048, tsamp, 600, 0, 1,
                                  "valid", 1, 150.0);
    // Blocks that are not a multiple of the chunk (2500 samples), two
    // beams, constructor and per-call masks, float and 1-8 bits. The
    // skewed path on packed input is compared host vs device by the
    // drain() test below.
    const std::vector<Case> cases{
        {"tree f32", small, 32, 2, 1024, 0, true, false, 0},
        {"tree 4-bit", small, 4, 2, 1024, 0, false, true, 0},
        {"fused f32", small, 32, 1, 512, 0, false, true, 2},
        {"direct f32", small, 32, 2, 1024, 0, true, false, kAuto},
        {"direct 1-bit", small, 1, 1, 512, 0, true, false, kAuto},
        {"subband direct f32", sub, 32, 1, 0, 0, false, true, kAuto},
        {"subband direct 8-bit", sub, 8, 1, 0, 0, true, false, kAuto},
        {"subband minimum f32", sub, 32, 1, 0, 1, true, false, kAuto},
        {"subband minimum 8-bit", sub, 8, 2, 0, 1, false, true, kAuto},
        {"chan_dm 8-bit", chan_dm, 8, 1, 0, 0, true, true, kAuto},
    };
    for (const auto& c : cases) {
        DYNAMIC_SECTION(c.name) {
            const auto& plan = c.plan;
            BoxcarConfig cfg;
            cfg.max_boxcar = 24;
            cfg.wtsp       = 1.5F;
            // Enough candidates on the 64-channel plan, few enough elsewhere.
            cfg.detect_thresh    = plan.get_nchans() < 256 ? 3.5F : 4.5F;
            cfg.max_candidates   = 1U << 20;
            cfg.max_cands_per_dm = 0;
            cfg.input_nbits      = c.nbits;
            const int top        = c.nbits == 32 ? 255 : (1 << c.nbits) - 1;
            cfg.input_mean = c.nbits == 32 ? 0.0F : static_cast<float>(top / 2);
            // Uniform codes 0..top (float: shifted by -127.5).
            cfg.noise_sigma = static_cast<float>(
                std::sqrt((((top + 1.0) * (top + 1.0)) - 1.0) / 12.0));
            cfg.per_call_masks    = c.call_masks;
            const SizeType nchans = plan.get_nchans();
            std::vector<uint8_t> ctor_mask;
            if (c.ctor_mask) {
                ctor_mask.assign(nchans, 1);
                for (SizeType ch = 3; ch < nchans; ch += 7) {
                    ctor_mask[ch] = 0;
                }
            }
            SizeType budget = algorithms::kFDMTDefaultMaxMemory;
            if (c.budget == 1) {
                budget = FDMTBoxcar::estimate_minimum_memory(
                             plan, cfg, true, exec, c.beams, c.fuse, c.chunk,
                             ctor_mask)
                             .max_memory_bytes;
            }
            const auto est =
                FDMTBoxcar::estimate_memory(plan, cfg, true, exec, c.beams,
                                            c.fuse, c.chunk, budget, ctor_mask);
            FDMTBoxcar host(plan, cfg, true, exec, c.beams, c.fuse, c.chunk,
                            budget, ctor_mask);
            FDMTBoxcar device(plan, cfg, true, exec, c.beams, c.fuse, c.chunk,
                              budget, ctor_mask);
            INFO(host.summary());
            const SizeType per_block = c.beams * nchans * plan.get_nsamps();
            const SizeType bytes = c.nbits == 32
                                       ? per_block
                                       : c.beams * nchans *
                                             bit_pack_utils::packed_row_bytes(
                                                 plan.get_nsamps(), c.nbits);
            std::mt19937 gen(97);
            std::uniform_int_distribution<int> code(0, top);
            thrust::device_vector<float> fbuf(per_block);
            thrust::device_vector<uint8_t> pbuf(bytes);
            std::vector<RawCandidate> got;
            std::vector<RawCandidate> want;
            constexpr SizeType kBlocks = 3;
            for (SizeType b = 0; b < kBlocks; ++b) {
                std::vector<uint8_t> mask(nchans, 1);
                for (SizeType ch = b; ch < nchans; ch += 5) {
                    mask[ch] = 0;
                }
                const std::span<const uint8_t> call_mask =
                    c.call_masks ? std::span<const uint8_t>(mask)
                                 : std::span<const uint8_t>{};
                if (c.nbits == 32) {
                    std::vector<float> v(per_block);
                    for (auto& x : v) {
                        x = static_cast<float>(code(gen)) - 127.5F;
                    }
                    thrust::copy(v.begin(), v.end(), fbuf.begin());
                    const DeviceSpan<const float> d(
                        thrust::raw_pointer_cast(fbuf.data()), per_block,
                        {exec.backend, 0});
                    (void)device.execute(d, call_mask);
                    append(want, device.copy_result());
                    append(got,
                           host.execute(std::span<const float>(v), call_mask));
                } else {
                    std::vector<uint8_t> v(bytes);
                    for (auto& x : v) {
                        x = static_cast<uint8_t>(code(gen) & 0xFF);
                        if (c.nbits < 8) {
                            x = static_cast<uint8_t>(
                                std::uniform_int_distribution<int>(0,
                                                                   255)(gen));
                        }
                    }
                    thrust::copy(v.begin(), v.end(), pbuf.begin());
                    const DeviceSpan<const uint8_t> d(
                        thrust::raw_pointer_cast(pbuf.data()), bytes,
                        {exec.backend, 0});
                    (void)device.execute(d, call_mask);
                    append(want, device.copy_result());
                    append(got, host.execute(std::span<const uint8_t>(v),
                                             call_mask));
                }
                CHECK(host.get_memory_usage().total() == est.usage.total());
                CHECK(host.get_memory_usage().staging == est.usage.staging);
            }
            append(got, host.drain());
            append(want, device.drain());
            CHECK(host.get_memory_usage().total() == est.usage.total());
            REQUIRE(want.size() > 50);
            compare(got, want);
        }
    }
}

TEST_CASE("FDMTBoxcar estimate_memory equals the constructed instance (gpu)",
          "[boxcar][gpu][budget]") {
    const Exec gpu = test::gpu_exec();
    const std::string name(to_string(gpu.backend));
    const SizeType big = algorithms::kFDMTDefaultMaxMemory;
    for (const auto& c : estimate_cases(gpu)) {
        INFO(c.name << " beams " << c.beams);
        const auto e = FDMTBoxcar::estimate_memory(
            c.plan, c.config, true, gpu, c.beams, algorithms::kFDMTAutoFuse,
            c.chunk, c.budget, c.kill);
        FDMTBoxcar f(c.plan, c.config, true, gpu, c.beams,
                     algorithms::kFDMTAutoFuse, c.chunk, c.budget, c.kill);
        check_estimate(e, f);
        CHECK(e.usage.budgeted() <= c.budget);
        if (c.chunk != 0) {
            CHECK(e.chunk_nsamps == c.chunk);
        }
        if (c.budget < big) {
            CHECK(e.chunk_nsamps < c.plan.get_nsamps());
        }
        // Host calls stage inside the estimate: they add nothing.
        const SizeType rows = c.beams * c.plan.get_nchans();
        const auto total    = f.get_memory_usage().total();
        if (c.config.input_nbits == 32) {
            std::vector<float> in(rows * c.plan.get_nsamps());
            (void)f.execute(std::span<const float>(in));
        } else {
            std::vector<uint8_t> in(rows * c.plan.get_nsamps(), 127);
            (void)f.execute(std::span<const uint8_t>(in));
        }
        CHECK(f.get_memory_usage().total() == total);
    }
    SECTION("nothing is allocated") {
        // A 2^40-candidate store (tens of TB) on the device and host: sized,
        // never allocated (an allocation would throw).
        const auto cases   = estimate_cases();
        BoxcarConfig cfg   = cases.front().config;
        cfg.max_candidates = SizeType{1} << 40;
        const auto e       = FDMTBoxcar::estimate_memory(
            cases.front().plan, cfg, true, gpu, 1, algorithms::kFDMTAutoFuse, 0,
            SIZE_MAX / 2);
        CHECK(e.usage.candidates >= cfg.max_candidates * sizeof(RawCandidate));
    }
    SECTION("a transform the device cannot hold fails with the boxcar's need") {
        // The FDMT allocates first; its failure reports FDMTBoxcar's total,
        // not the FDMT's own message.
        const auto c         = estimate_cases().front();
        const SizeType beams = SizeType{1} << 14;
        const auto e         = FDMTBoxcar::estimate_memory(
            c.plan, c.config, true, gpu, beams, algorithms::kFDMTAutoFuse, 0,
            SIZE_MAX / 2);
        const auto& props = gpu_utils::device_properties(gpu.device);
        if (e.usage.state + e.usage.history <= props.totalGlobalMem) {
            SKIP("device larger than the probe");
        }
        // Checked against the free memory before anything is allocated
        // (the check's own wording), with the budget advice.
        CHECK_THROWS_MATCHES(
            FDMTBoxcar(c.plan, c.config, true, gpu, beams,
                       algorithms::kFDMTAutoFuse, 0, SIZE_MAX / 2),
            std::bad_alloc,
            Catch::Matchers::MessageMatches(
                Catch::Matchers::StartsWith("FDMTBoxcar (" + name +
                                            "): this configuration needs") &&
                Catch::Matchers::ContainsSubstring(
                    "is free on the device (nothing allocated)") &&
                Catch::Matchers::ContainsSubstring("max_memory_bytes") &&
                Catch::Matchers::ContainsSubstring(
                    "estimate_minimum_memory()") &&
                !Catch::Matchers::ContainsSubstring("nsamps") &&
                !Catch::Matchers::ContainsSubstring("FDMT (" + name +
                                                    "): this")));
    }
}

TEST_CASE("The free-memory check fails early and only when over",
          "[gpu][budget]") {
    constexpr SizeType kGiB = SizeType{1} << 30;
    const gpu_utils::DeviceMemoryInfo dev{
        .free = 3 * kGiB, .total = 8 * kGiB, .known = true};
    CHECK_NOTHROW(gpu_utils::check_free_memory("X", 3 * kGiB, dev,
                                               gpu_utils::kAdviceBudget));
    CHECK_NOTHROW(
        gpu_utils::check_free_memory("X", kGiB, dev, gpu_utils::kAdviceBudget));
    CHECK_NOTHROW(gpu_utils::check_free_memory("X", 100 * kGiB,
                                               gpu_utils::DeviceMemoryInfo{},
                                               gpu_utils::kAdviceBudget));
    CHECK_THROWS_AS(gpu_utils::check_free_memory("FDMT (cuda)", (3 * kGiB) + 1,
                                                 dev, gpu_utils::kAdviceBudget),
                    gpu_utils::DeviceAllocationError);
}

TEST_CASE("FDMTBoxcar GPU drain() after device input allocates nothing",
          "[gpu][boxcar][drain][memory]") {
    // A subband search on the windowed (skewed) top has a search latency, so
    // drain() pads the stream. Driven by device spans only, the instance
    // never exceeds its estimate, drain() included, and finds what a
    // host-driven instance finds.
    const float tsamp = 455.6e-6F;
    const auto grid   = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, 2000.0F, tsamp, tsamp, 856.0F, 1712.0F, 4096, 1.1F);
    const plans::FDMTPlan plan(856.0F, 1712.0F, 4096, 4096, tsamp, grid,
                               "valid", 2);
    const Exec exec            = test::gpu_exec();
    constexpr SizeType kBlocks = 3;
    const SizeType n           = plan.get_nchans() * plan.get_nsamps();
    std::vector<std::vector<uint8_t>> bytes(kBlocks);
    std::vector<std::vector<float>> values(kBlocks);
    std::mt19937 gen(4242);
    std::uniform_int_distribution<int> dist(0, 255);
    for (SizeType b = 0; b < kBlocks; ++b) {
        bytes[b].resize(n);
        values[b].resize(n);
        for (SizeType i = 0; i < n; ++i) {
            bytes[b][i]  = static_cast<uint8_t>(dist(gen));
            values[b][i] = static_cast<float>(bytes[b][i]) - 128.0F;
        }
    }
    for (const bool packed : {false, true}) {
        DYNAMIC_SECTION("packed " << packed) {
            const BoxcarConfig cfg{
                .max_boxcar       = 24,
                .wtsp             = 1.5F,
                .detect_thresh    = 4.2F,
                .noise_sigma      = 73.9F,
                .peak_mode        = PeakFindingMode::kContiguousPeakPerWidth,
                .max_candidates   = 1U << 20,
                .max_cands_per_dm = 0,
                .skip_cold_prefix = true,
                .input_nbits      = packed ? SizeType{8} : SizeType{32},
                .input_mean       = packed ? 127.5F : 0.0F};
            // The windowed top replaces the tree when the tree histories
            // exceed the budget: try budgets around their size.
            const SizeType hist =
                (plan.get_history_size() + plan.get_tree_history_size()) *
                sizeof(float);
            SizeType budget  = 0;
            uint64_t latency = 0;
            for (const SizeType tenths : {10, 9, 8}) {
                try {
                    FDMTBoxcar probe(plan, cfg, true, exec, 1,
                                     algorithms::kFDMTAutoFuse, 0,
                                     hist * tenths / 10);
                    if (probe.get_search_latency() > 0) {
                        budget  = hist * tenths / 10;
                        latency = probe.get_search_latency();
                        break;
                    }
                } catch (const std::invalid_argument&) {
                }
            }
            INFO("history " << hist << " B");
            // Several blocks of padding.
            REQUIRE(latency > plan.get_nsamps());
            const auto est = FDMTBoxcar::estimate_memory(
                plan, cfg, true, exec, 1, algorithms::kFDMTAutoFuse, 0, budget);
            FDMTBoxcar device(plan, cfg, true, exec, 1,
                              algorithms::kFDMTAutoFuse, 0, budget);
            FDMTBoxcar host(plan, cfg, true, exec, 1, algorithms::kFDMTAutoFuse,
                            0, budget);
            INFO(device.summary());
            REQUIRE(device.get_search_latency() == latency);
            REQUIRE(device.get_memory_usage().total() == est.usage.total());
            thrust::device_vector<float> fbuf(n);
            thrust::device_vector<uint8_t> pbuf(n);
            std::vector<RawCandidate> got;
            std::vector<RawCandidate> want;
            for (SizeType b = 0; b < kBlocks; ++b) {
                if (packed) {
                    thrust::copy(bytes[b].begin(), bytes[b].end(),
                                 pbuf.begin());
                    (void)device.execute(DeviceSpan<const uint8_t>(
                        thrust::raw_pointer_cast(pbuf.data()), n,
                        {exec.backend, 0}));
                    append(want,
                           host.execute(std::span<const uint8_t>(bytes[b])));
                } else {
                    thrust::copy(values[b].begin(), values[b].end(),
                                 fbuf.begin());
                    (void)device.execute(DeviceSpan<const float>(
                        thrust::raw_pointer_cast(fbuf.data()), n,
                        {exec.backend, 0}));
                    append(want,
                           host.execute(std::span<const float>(values[b])));
                }
                gpu_utils::check_gpu_call(cudaDeviceSynchronize());
                append(got, device.copy_result());
                CHECK(device.get_memory_usage().total() == est.usage.total());
            }
            append(got, device.drain());
            append(want, host.drain());
            CHECK(device.get_memory_usage().total() == est.usage.total());
            CHECK(device.get_memory_usage().staging == est.usage.staging);
            CHECK(device.get_searched_nsamps() == kBlocks * plan.get_nsamps());
            REQUIRE(want.size() > 100);
            compare(got, want);
            // reset_history() starts a new stream: an abandoned stream's
            // carried windowed-top spreads must not reach it. They would sit
            // in the cold prefix, so search it.
            auto cold             = cfg;
            cold.skip_cold_prefix = false;
            FDMTBoxcar fresh(plan, cold, true, exec, 1,
                             algorithms::kFDMTAutoFuse, 0, budget);
            FDMTBoxcar reused(plan, cold, true, exec, 1,
                              algorithms::kFDMTAutoFuse, 0, budget);
            REQUIRE(reused.get_search_latency() == latency);
            const auto run = [&](FDMTBoxcar& s, SizeType b) {
                return packed ? s.execute(std::span<const uint8_t>(bytes[b]))
                              : s.execute(std::span<const float>(values[b]));
            };
            // An abandoned loud stream (bright enough to show any carry).
            std::vector<float> loud(values[2]);
            for (auto& v : loud) {
                v *= 1000.0F;
            }
            const std::vector<uint8_t> loud_codes(n, 255);
            for (int k = 0; k < 3; ++k) {
                (void)(packed ? reused.execute(
                                    std::span<const uint8_t>(loud_codes))
                              : reused.execute(std::span<const float>(loud)));
            }
            reused.reset_history();
            std::vector<RawCandidate> first;
            std::vector<RawCandidate> again;
            for (SizeType b = 0; b < kBlocks; ++b) {
                append(first, run(fresh, b));
                append(again, run(reused, b));
            }
            append(first, fresh.drain());
            append(again, reused.drain());
            REQUIRE(first.size() > 100);
            compare(again, first);
        }
    }
}

TEST_CASE("GPU engines with different shared-memory needs coexist",
          "[gpu][boxcar]") {
    // A kernel's dynamic shared-memory limit is shared by every engine in
    // the process: an engine built later with a smaller need must not lower
    // it under one built earlier (whose launches then failed with "invalid
    // argument"). Each engine built first runs as when built alone.
    const auto blocks = [](SizeType n, SizeType count) {
        std::mt19937 gen(5);
        std::normal_distribution<float> nd;
        std::vector<std::vector<uint8_t>> out(count, std::vector<uint8_t>(n));
        for (auto& b : out) {
            for (auto& v : b) {
                v = static_cast<uint8_t>(std::clamp(
                    std::round(128.0F + (10.0F * nd(gen))), 0.0F, 255.0F));
            }
        }
        return out;
    };
    const Exec gpu = test::gpu_exec();
    const auto run = [](FDMTBoxcar& s,
                        const std::vector<std::vector<uint8_t>>& in) {
        std::vector<RawCandidate> out;
        for (const auto& b : in) {
            append(out, s.execute(std::span<const uint8_t>(b)));
        }
        append(out, s.drain());
        return out;
    };
    SECTION("FDMT direct levels: box smearing, then none") {
        // The skewed direct levels of the smeared transform need more
        // shared memory than the unsmeared one's.
        const float tsamp = 455.6e-6F;
        const auto grid   = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
            0.0F, 600.0F, tsamp, tsamp, 1100.0F, 1714.0F, 1152, 1.1F);
        const plans::FDMTPlan plan(1100.0F, 1714.0F, 1152, 128, tsamp, grid,
                                   "valid", 3);
        BoxcarConfig cfg{.max_boxcar = 24};
        cfg.detect_thresh    = 3.75F;
        cfg.noise_sigma      = 10.0F;
        cfg.input_nbits      = 8;
        cfg.input_mean       = 128.0F;
        cfg.skip_cold_prefix = false;
        cfg.per_call_masks   = true;
        cfg.max_candidates   = 1U << 20;
        const SizeType budget =
            std::max(FDMTBoxcar::estimate_minimum_memory(plan, cfg, true, gpu)
                         .max_memory_bytes,
                     FDMTBoxcar::estimate_minimum_memory(plan, cfg, false, gpu)
                         .max_memory_bytes);
        const auto in = blocks(1152 * 128, 6);
        std::vector<RawCandidate> first;
        {
            FDMTBoxcar a(plan, cfg, true, gpu, 1, algorithms::kFDMTAutoFuse, 0,
                         budget);
            FDMTBoxcar b(plan, cfg, false, gpu, 1, algorithms::kFDMTAutoFuse, 0,
                         budget);
            first = run(a, in);
            (void)run(b, in);
        }
        FDMTBoxcar alone(plan, cfg, true, gpu, 1, algorithms::kFDMTAutoFuse, 0,
                         budget);
        REQUIRE(first.size() > 20);
        compare(first, run(alone, in));
    }
    SECTION("FDMTBoxcar kernels: a wide boxcar, then a narrow one") {
        // 8-bit rows keep a uint64 prefix ring of the boxcar's width in
        // shared memory: 4000 needs over the 48 KiB default, 37 far less.
        const plans::FDMTPlan plan(700, 1200, 32, 400, 0.001F,
                                   std::vector<IndexType>{0, 3, 9, 20, 41},
                                   "valid", 0);
        BoxcarConfig wide{.max_boxcar = 4000};
        wide.detect_thresh  = 3.0F;
        wide.noise_sigma    = 10.0F;
        wide.input_nbits    = 8;
        wide.input_mean     = 128.0F;
        wide.max_candidates = 1U << 20;
        auto narrow         = wide;
        narrow.max_boxcar   = 37;
        const auto in       = blocks(32 * 400, 8);
        std::vector<RawCandidate> first;
        {
            FDMTBoxcar a(plan, wide, true, gpu);
            FDMTBoxcar b(plan, narrow, true, gpu);
            first = run(a, in);
            (void)run(b, in);
        }
        FDMTBoxcar alone(plan, wide, true, gpu);
        REQUIRE(first.size() > 20);
        compare(first, run(alone, in));
    }
}

TEST_CASE("GPU subband searches skip paths beyond the 32-bit index range",
          "[gpu][boxcar][budget]") {
    // UWL to DM 2000 at subband depth 2: the tree history exceeds the CUDA
    // backend's 32-bit index, so the direct entries cannot run and the
    // windowed (skewed) path is taken at any budget.
    const float tsamp = 64e-6F;
    const auto grid   = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, 2000.0F, tsamp, tsamp, 704.0F, 4032.0F, 6656, 1.1F);
    const plans::FDMTPlan plan(704.0F, 4032.0F, 6656, 4096, tsamp, grid,
                               "valid", 2);
    REQUIRE(plan.get_tree_history_size() >
            std::numeric_limits<uint32_t>::max());
    const BoxcarConfig cfg{.max_boxcar    = 1562,
                           .wtsp          = 1.5F,
                           .detect_thresh = 6.0F,
                           .noise_sigma   = 12.0F,
                           .peak_mode =
                               PeakFindingMode::kContiguousPeakPerWidth,
                           .max_candidates   = 1U << 20,
                           .max_cands_per_dm = 0,
                           .skip_cold_prefix = true,
                           .input_nbits      = 8,
                           .input_mean       = 127.0F};
    const Exec exec = test::gpu_exec();
    for (const SizeType gib : {10, 40}) {
        INFO(gib << " GiB");
        const auto est = FDMTBoxcar::estimate_memory(plan, cfg, true, exec, 1,
                                                     algorithms::kFDMTAutoFuse,
                                                     0, SizeType{gib} << 30);
        INFO(est.selected_path);
        CHECK(est.selected_path.find("windowed top") != std::string::npos);
        CHECK(est.search_latency > 0);
    }
}

namespace {

// Uniform random `bits`-bit codes: `nblocks` packed blocks of `beams` beams.
std::vector<std::vector<uint8_t>>
random_packed_blocks(const plans::FDMTPlan& plan,
                     SizeType bits,
                     SizeType beams,
                     SizeType nblocks) {
    const SizeType bytes = ((plan.get_nsamps() * bits) + 7) / 8;
    std::mt19937 random(static_cast<uint32_t>(97 + bits));
    std::vector<std::vector<uint8_t>> out(
        nblocks, std::vector<uint8_t>(beams * plan.get_nchans() * bytes));
    for (auto& block : out) {
        for (auto& x : block) {
            x = static_cast<uint8_t>(random());
        }
    }
    return out;
}

BoxcarConfig packed_search_cfg(SizeType bits) {
    BoxcarConfig cfg;
    cfg.input_nbits      = bits;
    const auto maxval    = static_cast<float>((1U << bits) - 1);
    cfg.input_mean       = maxval * 0.5F;
    cfg.noise_sigma      = std::sqrt(maxval * (maxval + 2.0F) / 12.0F);
    cfg.max_boxcar       = 64;
    cfg.detect_thresh    = 2.713F;
    cfg.peak_mode        = PeakFindingMode::kContiguousPeakPerWidth;
    cfg.max_candidates   = 500000;
    cfg.max_cands_per_dm = 0;
    cfg.skip_cold_prefix = false;
    return cfg;
}

std::vector<RawCandidate>
run_packed_blocks(FDMTBoxcar& search,
                  const std::vector<std::vector<uint8_t>>& blocks) {
    std::vector<RawCandidate> out;
    for (const auto& block : blocks) {
        append(out, search.execute(std::span<const uint8_t>(block)));
    }
    append(out, search.flush());
    return out;
}

// The fused integer search (explicit depth `fuse`) against fuse_levels = 0
// on the same stream: integer sums are exact, so every candidate field is
// bit-identical. reset_history() restarts the fused stream from zero
// history (FIFOs and ring).
void check_fused_integer_search(const plans::FDMTPlan& plan,
                                SizeType bits,
                                bool smear,
                                SizeType beams,
                                SizeType fuse,
                                SizeType chunk,
                                SizeType nblocks) {
    const auto cfg    = packed_search_cfg(bits);
    const auto blocks = random_packed_blocks(plan, bits, beams, nblocks);
    const Exec gpu    = test::gpu_exec();
    FDMTBoxcar unfused(plan, cfg, smear, gpu, beams, 0, chunk);
    REQUIRE(unfused.get_fuse_levels() == 0);
    const auto want = run_packed_blocks(unfused, blocks);
    REQUIRE(want.size() > 20);
    FDMTBoxcar fused(plan, cfg, smear, gpu, beams, fuse, chunk);
    INFO(fused.summary());
    REQUIRE(fused.get_fuse_levels() == fuse);
    REQUIRE(fused.get_chunk_nsamps() == unfused.get_chunk_nsamps());
    // The tree path: no direct levels or direct top.
    REQUIRE(fused.summary().find("Transform:") == std::string::npos);
    compare_exact(run_packed_blocks(fused, blocks), want);
    fused.reset_history();
    compare_exact(run_packed_blocks(fused, blocks), want);
}

} // namespace

TEST_CASE("Packed FDMTBoxcar GPU fused integer levels equal the unfused tree",
          "[gpu][boxcar][packed][fused]") {
    // 64 channels, 6 levels: 1000 = 15 * 64 + 40 ends on a partial chunk;
    // 1000-sample chunks span several tiles.
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 64, 1000, 0.001F, 400);
    for (const SizeType bits : {1, 2, 4, 8, 16}) {
        for (const bool smear : {true, false}) {
            for (const SizeType chunk : {SizeType{64}, SizeType{1000}}) {
                DYNAMIC_SECTION("bits=" << bits << " smear=" << smear
                                        << " chunk=" << chunk) {
                    REQUIRE(algorithms::detail::int_search_fits_u32(plan, smear,
                                                                    bits));
                    check_fused_integer_search(plan, bits, smear, 2, 3, chunk,
                                               3);
                }
            }
        }
    }
}

TEST_CASE("Packed FDMTBoxcar GPU fused integer subband search at the cap",
          "[gpu][boxcar][packed][fused]") {
    // Subband depth 2: fusion stops below the searched levels.
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 64, 1000, 0.001F, 400, 0, 1,
                               "valid", 2);
    const SizeType cap = std::min({plan.get_niters() - 1,
                                   plan.get_niters() - plan.get_subband_depth(),
                                   plan.get_max_fuse_levels()});
    REQUIRE(cap >= 2);
    for (const SizeType bits : {2, 8, 16}) {
        DYNAMIC_SECTION("bits=" << bits) {
            check_fused_integer_search(plan, bits, true, 2, cap, 128, 3);
        }
    }
}

TEST_CASE("Packed FDMTBoxcar GPU fused integer search with uint64 state",
          "[gpu][boxcar][packed][fused]") {
    // 16-bit boxes of up to ~130 samples (scale 2^10) summed over 128
    // channels exceed 2^32: uint64_t state, FIFOs and ring (8-bit input
    // stays uint32_t). The level-1 merges delay by more than a 64-sample
    // chunk, so the FIFOs shift history. Six blocks outlast the
    // 8000-sample delays (cold sums find no candidates).
    const plans::FDMTPlan plan(700.0F, 1200.0F, 128, 2048, 0.001F, 8000, 7900);
    SizeType delay1 = 0;
    for (const auto& c : plan.get_container().coordinates_sum[1]) {
        delay1 = std::max<SizeType>(delay1, c.delay);
    }
    REQUIRE(delay1 > 64);
    REQUIRE_FALSE(algorithms::detail::int_search_fits_u32(plan, true, 16));
    REQUIRE(algorithms::detail::int_search_fits_u32(plan, true, 8));
    for (const SizeType bits : {8, 16}) {
        DYNAMIC_SECTION("bits=" << bits) {
            check_fused_integer_search(plan, bits, true, 2, 2, 64, 6);
        }
    }
    SECTION("automatic depth") {
        const auto cfg    = packed_search_cfg(16);
        const auto blocks = random_packed_blocks(plan, 16, 1, 6);
        const Exec gpu    = test::gpu_exec();
        FDMTBoxcar unfused(plan, cfg, true, gpu, 1, 0, 64);
        FDMTBoxcar autod(plan, cfg, true, gpu, 1, algorithms::kFDMTAutoFuse,
                         64);
        INFO(autod.summary());
        REQUIRE(autod.get_fuse_levels() > 0);
        const auto want = run_packed_blocks(unfused, blocks);
        REQUIRE(want.size() > 20);
        compare_exact(run_packed_blocks(autod, blocks), want);
    }
}

TEST_CASE("Packed FDMTBoxcar GPU fused integer search on a chan_dm plan",
          "[gpu][boxcar][packed][fused]") {
    // Level-0 boxes from the plan's (lag, s) table.
    const plans::FDMTPlan plan(1100.0F, 1714.0F, 64, 1000, 455.6e-6F, 300, 0, 1,
                               "valid", 0, 150.0);
    for (const SizeType bits : {2, 8}) {
        DYNAMIC_SECTION("bits=" << bits) {
            check_fused_integer_search(plan, bits, true, 1, 2, 128, 3);
        }
    }
}

TEST_CASE("Packed FDMTBoxcar GPU fused integer search drains a short tail",
          "[gpu][boxcar][packed][fused]") {
    // Three blocks, the last one a 437-sample tail with bright padding:
    // drain(tail) on the fused integer levels equals the unfused stream.
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 64, 1000, 0.001F, 400);
    constexpr SizeType kTail = 437;
    for (const SizeType bits : {2, 8, 16}) {
        DYNAMIC_SECTION("bits=" << bits) {
            const auto cfg = packed_search_cfg(bits);
            auto blocks    = random_packed_blocks(plan, bits, 1, 3);
            const SizeType row_bytes =
                bit_pack_utils::packed_row_bytes(plan.get_nsamps(), bits);
            const SizeType tail_bytes = ((kTail * bits) + 7) / 8;
            for (SizeType c = 0; c < plan.get_nchans(); ++c) {
                std::fill(blocks.back().begin() +
                              static_cast<std::ptrdiff_t>((c * row_bytes) +
                                                          tail_bytes),
                          blocks.back().begin() +
                              static_cast<std::ptrdiff_t>((c + 1) * row_bytes),
                          uint8_t{0xFF});
            }
            const Exec gpu    = test::gpu_exec();
            const auto stream = [&](SizeType fuse) {
                FDMTBoxcar search(plan, cfg, true, gpu, 1, fuse, 128);
                REQUIRE(search.get_fuse_levels() == fuse);
                std::vector<RawCandidate> out;
                for (SizeType b = 0; b + 1 < blocks.size(); ++b) {
                    append(out,
                           search.execute(std::span<const uint8_t>(blocks[b])));
                }
                append(out,
                       search.drain(std::span<const uint8_t>(blocks.back()),
                                    kTail));
                return out;
            };
            const auto want = stream(0);
            REQUIRE(want.size() > 20);
            compare_exact(stream(3), want);
        }
    }
}

TEST_CASE("Packed FDMTBoxcar GPU integer search follows the float path",
          "[gpu][boxcar][packed][fused]") {
    // The automatic depth is the float search's: where float fuses (too few
    // levels for the direct levels) the integer search fuses as deep, and
    // where float takes the direct levels so does the integer search.
    const Exec gpu = test::gpu_exec();
    BoxcarConfig float_cfg;
    float_cfg.max_boxcar  = 64;
    const auto packed_cfg = packed_search_cfg(8);
    SECTION("fused (3 levels)") {
        const plans::FDMTPlan plan(1200.0F, 1500.0F, 8, 1000, 0.001F, 60);
        FDMTBoxcar flt(plan, float_cfg, true, gpu);
        FDMTBoxcar packed(plan, packed_cfg, true, gpu);
        INFO(flt.summary() << packed.summary());
        REQUIRE(flt.get_fuse_levels() > 0);
        CHECK(packed.get_fuse_levels() == flt.get_fuse_levels());
        CHECK(packed.summary().find("Transform:") == std::string::npos);
        check_fused_integer_search(plan, 8, true, 1, packed.get_fuse_levels(),
                                   0, 3);
    }
    SECTION("fused (9 levels, no direct levels)") {
        // Small delays: float fuses at least 3 levels, so neither search
        // takes the direct levels.
        const plans::FDMTPlan plan(1200.0F, 1500.0F, 512, 1024, 0.001F, 16);
        FDMTBoxcar flt(plan, float_cfg, true, gpu);
        FDMTBoxcar packed(plan, packed_cfg, true, gpu);
        INFO(flt.summary() << packed.summary());
        REQUIRE(flt.get_fuse_levels() >= 3);
        REQUIRE(flt.summary().find("Transform:") == std::string::npos);
        CHECK(packed.get_fuse_levels() == flt.get_fuse_levels());
        CHECK(packed.summary().find("Transform:") == std::string::npos);
        check_fused_integer_search(plan, 8, true, 1, packed.get_fuse_levels(),
                                   0, 3);
    }
    SECTION("direct levels") {
        const plans::FDMTPlan plan(1200.0F, 1500.0F, 256, 1024, 0.001F, 400);
        FDMTBoxcar flt(plan, float_cfg, true, gpu);
        FDMTBoxcar packed(plan, packed_cfg, true, gpu);
        INFO(flt.summary() << packed.summary());
        REQUIRE(flt.summary().find("direct levels") != std::string::npos);
        CHECK(packed.summary().find("direct levels") != std::string::npos);
    }
}

TEST_CASE("Packed FDMTBoxcar GPU tree search equals the CPU on long boxes",
          "[gpu][parity][boxcar][packed]") {
    // 16-bit codes in level-0 boxes of up to ~60 samples: box sums above
    // 2^24, which the uint32_t search state keeps exact on both backends.
    const plans::FDMTPlan plan(1200.0F, 1500.0F, 16, 2048, 0.001F, 1000);
    const auto cfg    = packed_search_cfg(16);
    const auto blocks = random_packed_blocks(plan, 16, 1, 4);
    for (const bool smear : {true, false}) {
        INFO("smear " << smear);
        FDMTBoxcar cpu(plan, cfg, smear, Exec::cpu(), 1, 0);
        const auto want = run_packed_blocks(cpu, blocks);
        REQUIRE(want.size() > 20);
        for (const SizeType fuse : {SizeType{0}, algorithms::kFDMTAutoFuse}) {
            FDMTBoxcar gpu(plan, cfg, smear, test::gpu_exec(), 1, fuse);
            INFO(gpu.summary());
            compare_exact(run_packed_blocks(gpu, blocks), want);
        }
    }
}
