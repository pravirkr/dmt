#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>
#include <thrust/device_vector.h>

#include "dmt/algorithms/ddmt_fft.hpp"

#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"

#include "ddmt_call_cases.cuh"
#include "ddmt_fft_cases.hpp"
#include "ddmt_fft_estimate_cases.hpp"
#include "test_gpu_utils.cuh"
#include "test_helpers.hpp"

namespace dmt {

using algorithms::DDMTFFT;
using algorithms::DDMTFFTMethod;
using algorithms::DDMTFFTOptions;

namespace {

std::vector<float> noise(SizeType n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = dist(rng);
    }
    return v;
}

} // namespace

// GPU vs CPU over a stream of blocks (history, beams, kill mask), both
// methods. Forced segments: fft_engines_cuda_t.cu.
TEST_CASE("DDMTFFT GPU matches CPU", "[ddmt_fft_gpu][gpu][parity]") {
    const SizeType nchans = 64;
    const SizeType nsamps = 3000;
    for (const auto method : {DDMTFFTMethod::kBrute, DDMTFFTMethod::kNUFFT}) {
        CAPTURE(algorithms::to_string(method));
        const DDMTFFTOptions opts{.method = method, .guard = 32};
        std::vector<uint8_t> mask(nchans, 1);
        mask[5] = 0;
        DDMTFFT cpu(1100.0F, 1500.0F, nchans, 1e-3F, 40.0F, 0.4F, 0.0F,
                    Exec::cpu(), 32, mask, 2, opts);
        DDMTFFT gpu(1100.0F, 1500.0F, nchans, 1e-3F, 40.0F, 0.4F, 0.0F,
                    test::gpu_exec(), 32, mask, 2, opts);
        CHECK(gpu.get_max_delay() == cpu.get_max_delay());
        const auto ndm = cpu.get_plan().get_dm_arr().size();
        for (unsigned blk = 0; blk < 3; ++blk) {
            auto wf = noise(2 * nchans * nsamps, 10 + blk);
            REQUIRE(gpu.get_output_nsamps(nsamps) ==
                    cpu.get_output_nsamps(nsamps));
            const auto n = 2 * ndm * cpu.get_output_nsamps(nsamps);
            std::vector<float> a(n);
            std::vector<float> b(n);
            cpu.execute(wf, a);
            gpu.execute(wf, b);
            CHECK(test::max_rel(b, a) < 2e-5);
        }
        std::vector<float> ha(cpu.history_state_size());
        std::vector<float> hb(gpu.history_state_size());
        cpu.save_history(ha);
        gpu.save_history(hb);
        CHECK(test::max_rel(hb, ha) < 1e-7);
    }
}

TEST_CASE("DDMTFFT GPU device memory and packed input",
          "[ddmt_fft_gpu][gpu][parity]") {
    const SizeType nchans = 32;
    const SizeType nsamps = 2048;
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> packed(nchans * nsamps);
    for (auto& v : packed) {
        v = static_cast<uint8_t>(byte(rng));
    }
    DDMTFFT cpu(1100.0F, 1500.0F, nchans, 1e-3F, 20.0F, 0.5F, 0.0F, Exec::cpu(),
                8);
    DDMTFFT gpu(1100.0F, 1500.0F, nchans, 1e-3F, 20.0F, 0.5F, 0.0F,
                test::gpu_exec(), 8);
    const auto n =
        cpu.get_plan().get_dm_arr().size() * cpu.get_output_nsamps(nsamps);
    std::vector<float> a(n);
    cpu.execute(packed, nsamps, a);

    thrust::device_vector<uint8_t> in_d(packed.begin(), packed.end());
    thrust::device_vector<float> out_d(n, 0.0F);
    gpu.execute(test::dcspan(in_d), nsamps, test::dspan(out_d));
    cudaDeviceSynchronize();
    std::vector<float> b(n);
    thrust::copy(out_d.begin(), out_d.end(), b.begin());
    CHECK(test::max_rel(b, a) < 2e-5);
}

TEST_CASE("DDMTFFT GPU piecewise-uniform grid matches CPU",
          "[ddmt_fft_gpu][gpu][parity]") {
    // Two uniform runs around scattered trials: NUFFT per run + brute force.
    std::vector<float> dms;
    for (int i = 0; i < 40; ++i) {
        dms.push_back(0.5F * static_cast<float>(i));
    }
    for (const float v : {20.3F, 21.7F, 23.0F}) {
        dms.push_back(v);
    }
    for (int i = 0; i < 64; ++i) {
        dms.push_back(24.0F + (0.75F * static_cast<float>(i)));
    }
    const SizeType nchans = 48;
    const SizeType nsamps = 2500;
    DDMTFFT cpu(1100.0F, 1500.0F, nchans, 1e-3F, dms, Exec::cpu());
    DDMTFFT gpu(1100.0F, 1500.0F, nchans, 1e-3F, dms, test::gpu_exec());
    CHECK(cpu.method_used() == "piecewise_nufft");
    CHECK(gpu.method_used() == cpu.method_used());
    for (unsigned blk = 0; blk < 2; ++blk) {
        auto wf      = noise(nchans * nsamps, 40 + blk);
        const auto n = dms.size() * cpu.get_output_nsamps(nsamps);
        std::vector<float> a(n);
        std::vector<float> b(n);
        cpu.execute(wf, a);
        gpu.execute(wf, b);
        CHECK(test::max_rel(b, a) < 2e-5);
    }
}

TEST_CASE("DDMTFFT (gpu) estimate_memory equals a warm stream",
          "[ddmt_fft_gpu][gpu][budget]") {
    const auto exec = test::gpu_exec();
    for (const auto& c : ddmt_fft_estimate::cases()) {
        ddmt_fft_estimate::check_host(c, exec);
        INFO(c.name << " (device memory)");
        ddmt_fft_estimate::with_engine(
            c, exec,
            [&](const algorithms::DDMTFFTMemoryEstimate& e,
                const auto& make_eng) {
                auto eng        = make_eng();
                const auto call = [&](SizeType out, bool time_major) {
                    ddmt_call::device_call<float>(*eng, c.plan, c.nbeams,
                                                  c.nsamps, out, time_major);
                };
                ddmt_fft_estimate::check_stream(
                    *eng, c.nsamps, e, 0, 0,
                    [&](SizeType out) { call(out, false); });
                if (c.plan.get_nbits() == 32) {
                    CHECK(e.device_staging == 0);
                } else {
                    CHECK(e.device_staging > 0);
                    call(eng->get_output_nsamps(c.nsamps), true);
                    CHECK(ddmt_fft_estimate::usage_of(*eng).staging ==
                          e.device_staging);
                }
            });
    }
    ddmt_fft_estimate::check_call_lengths(exec);
    // The estimate allocates nothing: a history larger than the device
    // (2^24 beams, one circular ring per beam) is sized; a buffer made outside
    // the engine's own deferral scope would defer into this outer list instead.
    gpu_utils::PendingList stray;
    algorithms::DDMTFFTMemoryEstimate e{};
    {
        const gpu_utils::DeferScope outer(&stray);
        const auto big = ddmt_fft_estimate::many_beams(SizeType{1} << 24);
        e = DDMTFFT::estimate_memory(big.plan, big.nsamps, exec, big.nbeams,
                                     big.options);
    }
    CHECK(stray.registered() == 0);
    const auto& props = gpu_utils::device_properties(exec.device);
    if (e.usage.total() <= props.totalGlobalMem) {
        SKIP("device larger than the probe (" << props.totalGlobalMem
                                              << " bytes)");
    }
    CHECK(e.usage.total() > props.totalGlobalMem);
    // Building it fails before allocating with std::bad_alloc (Python
    // MemoryError) reporting what was needed vs free on the device.
    const auto big = ddmt_fft_estimate::many_beams(SizeType{1} << 24);
    CHECK_THROWS_MATCHES(
        DDMTFFT(big.plan, exec, big.nbeams, big.options), std::bad_alloc,
        Catch::Matchers::MessageMatches(
            Catch::Matchers::ContainsSubstring(
                "is free on the device (nothing allocated)") &&
            Catch::Matchers::ContainsSubstring("estimate_memory()")));
}

TEST_CASE("DDMTFFT geometry cache evicts one LRU entry (gpu)",
          "[ddmt_fft_cuda][gpu]") {
    ddmt_fft_cases::check_lru_cache(test::gpu_exec());
}

TEST_CASE("DDMTFFT async DeviceSpan LRU eviction across >4 lengths (gpu)",
          "[ddmt_fft_cuda][gpu]") {
    const auto exec       = test::gpu_exec();
    const Device dev      = {.backend = exec.backend, .id = exec.device};
    const SizeType nchans = 32;
    const auto dms        = plans::DDMTPlan::generate_levin_dm_grid_piecewise(
        0.0F, 30.0F, 0.001F, 0.001F, 1100.0F, 1500.0F, nchans, 1.1F);
    const plans::DDMTPlan plan(1100.0F, 1500.0F, nchans, 0.001F, dms);
    const SizeType ndm = dms.size();

    const std::array<SizeType, 6> lens{192, 256, 320, 384, 512, 640};
    std::vector<std::vector<float>> h_in(lens.size());
    std::vector<thrust::device_vector<float>> d_in(lens.size());
    std::vector<thrust::device_vector<float>> d_out(lens.size());
    std::vector<std::vector<float>> ref_out(lens.size());

    DDMTFFT cpu(plan, Exec::cpu());
    DDMTFFT gpu(plan, exec);
    const test::NonBlockingStream s;
    for (SizeType i = 0; i < lens.size(); ++i) {
        h_in[i].resize(nchans * lens[i]);
        for (SizeType j = 0; j < h_in[i].size(); ++j) {
            h_in[i][j] = static_cast<float>(((j + i) % 9) + 1) * 0.5F;
        }
        d_in[i].assign(h_in[i].begin(), h_in[i].end());
        ref_out[i].resize(ndm * cpu.get_output_nsamps(lens[i]));
        d_out[i].resize(ref_out[i].size());
        cpu.execute(h_in[i], ref_out[i]);
    }
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    // Queue 6 distinct transform lengths asynchronously with no host sync.
    for (SizeType i = 0; i < lens.size(); ++i) {
        gpu.execute(
            DeviceSpan<const float>(thrust::raw_pointer_cast(d_in[i].data()),
                                    d_in[i].size(), dev),
            DeviceSpan<float>(thrust::raw_pointer_cast(d_out[i].data()),
                              d_out[i].size(), dev),
            s.stream());
    }
    REQUIRE(cudaStreamSynchronize(s.s) == cudaSuccess);

    for (SizeType i = 0; i < lens.size(); ++i) {
        std::vector<float> got(d_out[i].size());
        thrust::copy(d_out[i].begin(), d_out[i].end(), got.begin());
        REQUIRE(got.size() == ref_out[i].size());
        float max_err = 0.0F;
        for (SizeType k = 0; k < got.size(); ++k) {
            max_err = std::max(max_err, std::abs(got[k] - ref_out[i][k]));
        }
        CHECK(max_err < 5e-3F);
    }
}

TEST_CASE("DDMTFFT execute_time_major handles zero samples (gpu)",
          "[ddmt_fft_cuda][gpu]") {
    const Exec exec = test::gpu_exec();
    const plans::DDMTPlan plan(1100.0F, 1500.0F, 16, 0.001F, 20.0F, 5.0F, 0.0F,
                               /*nbits=*/8);
    DDMTFFT gpu(plan, exec);
    CHECK_NOTHROW(gpu.execute_time_major(std::span<const uint8_t>{}, 0,
                                         std::span<float>{}));
}

TEST_CASE("DDMTFFT GPU adversarial DC+1e7 tol=1e-7 determinism and parity",
          "[ddmt_fft_cuda][gpu]") {
    const Exec exec       = test::gpu_exec();
    const SizeType nchans = 512;
    const SizeType nsamps = 512;
    const plans::DDMTPlan plan(1200.0F, 1500.0F, nchans, 0.001F, 40.0F, 0.5F,
                               0.0F);
    algorithms::DDMTFFTOptions opts{};
    opts.method    = algorithms::DDMTFFTMethod::kNUFFT;
    opts.tolerance = 1e-7;
    std::vector<float> wf(nchans * nsamps, 1.0F);
    // Inject extreme 1e7 spike + huge DC dynamic range (tests p=42 two-limb
    // deterministic spreading without overflow or precision loss).
    wf[(17 * nsamps) + 123]  = 1.0e7F;
    wf[(251 * nsamps) + 400] = -5.0e6F;

    DDMTFFT cpu(plan, Exec::cpu(1), 1, opts);
    DDMTFFT gpu1(plan, exec, 1, opts);
    DDMTFFT gpu2(plan, exec, 1, opts);
    const SizeType n_out =
        plan.get_dm_arr().size() * cpu.get_output_nsamps(nsamps);
    std::vector<float> o_cpu(n_out), o_g1(n_out), o_g2(n_out);
    cpu.execute(wf, o_cpu);
    gpu1.execute(wf, o_g1);
    gpu2.execute(wf, o_g2);
    // GPU spreading must be 100% bitwise deterministic across runs.
    CHECK(o_g1 == o_g2);
    float max_err = 0.0F;
    float max_ref = 0.0F;
    for (SizeType i = 0; i < n_out; ++i) {
        max_err = std::max(max_err, std::abs(o_cpu[i] - o_g1[i]));
        max_ref = std::max(max_ref, std::abs(o_cpu[i]));
    }
    CHECK(max_err / (max_ref + 1e-12F) < 2e-6F);
}

TEST_CASE(
    "DDMTFFT GPU all-killed channels, 64B history validation and budget sweep",
    "[ddmt_fft_cuda][gpu][budget]") {
    ddmt_fft_cases::check_killed_history_and_budget(test::gpu_exec());
}

} // namespace dmt
