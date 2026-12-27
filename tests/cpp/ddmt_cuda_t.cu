#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <thrust/device_vector.h>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/common/plans.hpp"

#include "lib/cuda/gpu_compat.cuh"
#include "lib/cuda/gpu_utils.cuh"

#include "ddmt_call_cases.cuh"
#include "ddmt_estimate_cases.hpp"
#include "test_gpu_utils.cuh"
#include "test_helpers.hpp"
#include "test_random.hpp"

namespace dmt {

using algorithms::DDMT;
using plans::DDMTPlan;

TEST_CASE("DDMT and SDMT (gpu) estimate_memory equal the instance",
          "[ddmt_gpu][gpu][budget]") {
    const auto exec = test::gpu_exec();
    ddmt_estimate::check_host(exec);
    ddmt_estimate::check_sdmt_differs(exec);
    for (const bool sdmt : {false, true}) {
        for (const auto& c : ddmt_estimate::cases()) {
            INFO((sdmt ? "SDMT " : "DDMT ") << c.name << " (device memory)");
            const auto run_dev = [&](const algorithms::DDMTMemoryEstimate& e,
                                     auto make_eng) {
                for (const bool tm : {false, true}) {
                    if (tm && c.plan.get_nbits() == 32) {
                        continue;
                    }
                    auto eng = make_eng();
                    ddmt_estimate::check_stream(
                        *eng, c.nsamps, e, tm ? e.device_time_major_staging : 0,
                        0, [&](SizeType out) {
                            ddmt_call::device_call<int32_t>(
                                *eng, c.plan, c.nbeams, c.nsamps, out, tm);
                        });
                }
            };
            if (sdmt) {
                const auto e =
                    ddmt_estimate::make_forced_sdmt_gpu(c, exec, true)
                        ->estimate(c.nsamps);
                run_dev(e, [&] {
                    return ddmt_estimate::make_forced_sdmt_gpu(c, exec, false);
                });
            } else {
                const auto e = ddmt_estimate::estimate(false, c, exec);
                if (c.name == ddmt_estimate::kBitSliceCase) {
                    CHECK(e.selected_path == "tiled_bitslice");
                }
                run_dev(e, [&] { return ddmt_estimate::make(false, c, exec); });
            }
        }
    }
    // The estimate allocates nothing: one history copy alone (2^25 beams,
    // about 50 GiB) is beyond the device.
    const auto& props = gpu_utils::device_properties(exec.device);
    const auto big    = ddmt_estimate::many_beams(SizeType{1} << 25);
    for (const bool sdmt : {false, true}) {
        // Default 10 GiB budget rejects ~100 GiB history before allocation.
        CHECK_THROWS_AS(ddmt_estimate::estimate(sdmt, big, exec),
                        MemoryBudgetError);
        // Unlimited (0) estimates without allocating device memory.
        const auto e = ddmt_estimate::estimate(sdmt, big, exec, 0);
        CHECK(e.usage.history > props.totalGlobalMem);
    }
}

TEST_CASE("DDMT (gpu) device-memory calls reject 32-bit sample overflow",
          "[ddmt_gpu][gpu]") {
    const Exec exec = test::gpu_exec();
    constexpr auto kMaxInt =
        static_cast<SizeType>(std::numeric_limits<int>::max());
    const Device dev{exec.backend, exec.device};
    constexpr SizeType nchans = 8;

    SECTION("float device execute: nsamps > INT_MAX and history + nsamps > "
            "INT_MAX") {
        DDMT ddmt(test::kFMin, test::kFMax, nchans, test::kTsamp, 100.0F, 50.0F,
                  0.0F, exec);
        thrust::device_vector<float> dummy(nchans * 16, 0.0F);
        auto* ptr = thrust::raw_pointer_cast(dummy.data());

        // Cold stream: nsamps alone exceeds INT_MAX.
        const SizeType over = kMaxInt + 1;
        CHECK_THROWS_AS(
            ddmt.execute(
                DeviceSpan<const float>(ptr, nchans * over, dev),
                DeviceSpan<float>(ptr,
                                  ddmt.get_output_nsamps(over) *
                                      ddmt.get_plan().get_dm_arr().size(),
                                  dev)),
            std::invalid_argument);

        // Warm the stream with a real small block so m_history_len > 0; then
        // nsamps == INT_MAX fits in int32 alone, but history + nsamps
        // overflows.
        const SizeType warm_n = 16;
        const thrust::device_vector<float> wf_warm(nchans * warm_n, 0.0F);
        thrust::device_vector<float> out_warm(
            std::max<SizeType>(1, ddmt.get_output_nsamps(warm_n) *
                                      ddmt.get_plan().get_dm_arr().size()),
            0.0F);
        ddmt.execute(
            DeviceSpan<const float>(thrust::raw_pointer_cast(wf_warm.data()),
                                    wf_warm.size(), dev),
            DeviceSpan<float>(thrust::raw_pointer_cast(out_warm.data()),
                              ddmt.get_output_nsamps(warm_n) *
                                  ddmt.get_plan().get_dm_arr().size(),
                              dev));
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

        const SizeType at_max = kMaxInt;
        CHECK_THROWS_AS(
            ddmt.execute(
                DeviceSpan<const float>(ptr, nchans * at_max, dev),
                DeviceSpan<float>(ptr,
                                  ddmt.get_output_nsamps(at_max) *
                                      ddmt.get_plan().get_dm_arr().size(),
                                  dev)),
            std::invalid_argument);
    }

    SECTION("packed channel-major and time-major device execute") {
        DDMT ddmt(test::kFMin, test::kFMax, nchans, test::kTsamp, 100.0F, 50.0F,
                  0.0F, exec, /*nbits=*/8);
        thrust::device_vector<uint8_t> d_in(1, 0);
        thrust::device_vector<int32_t> d_out(1, 0);
        auto* in_ptr        = thrust::raw_pointer_cast(d_in.data());
        auto* out_ptr       = thrust::raw_pointer_cast(d_out.data());
        const SizeType over = kMaxInt + 1;
        const SizeType out_elems =
            ddmt.get_output_nsamps(over) * ddmt.get_plan().get_dm_arr().size();
        const auto row_bytes  = bit_pack_utils::packed_row_bytes(over, 8);
        const auto samp_bytes = bit_pack_utils::packed_row_bytes(nchans, 8);

        CHECK_THROWS_AS(
            ddmt.execute(
                DeviceSpan<const uint8_t>(in_ptr, nchans * row_bytes, dev),
                over, DeviceSpan<int32_t>(out_ptr, out_elems, dev)),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ddmt.execute_time_major(
                DeviceSpan<const uint8_t>(in_ptr, over * samp_bytes, dev), over,
                DeviceSpan<int32_t>(out_ptr, out_elems, dev)),
            std::invalid_argument);
    }
}

TEST_CASE("DDMT (gpu) host calls reject 32-bit overflow in a later chunk",
          "[ddmt_gpu][gpu]") {
    const Exec exec = test::gpu_exec();
    // The delay is just under 2^31 samples: the first chunk fits, the history
    // it leaves plus a later chunk does not.
    constexpr SizeType nchans = 2;
    constexpr SizeType nsamps = SizeType{1} << 31;
    const std::vector<float> dms{16510.0F};
    const DDMTPlan plan(100.0F, 200.0F, nchans, 1.0E-6F, dms, /*nbits=*/1);
    DDMT ddmt(plan, exec);
    ddmt.set_gulp_size(SizeType{1} << 24);
    const std::vector<uint8_t> in(nchans * (nsamps / 8), 0xFF);
    std::vector<int32_t> out(ddmt.get_output_nsamps(nsamps), -1);
    REQUIRE_FALSE(out.empty());
    const auto before = ddmt.get_memory_usage().total();
    CHECK_THROWS_AS(ddmt.execute(std::span<const uint8_t>(in), nsamps, out),
                    std::invalid_argument);
    CHECK(ddmt.get_memory_usage().total() == before);
}

TEST_CASE("DDMT and SDMT accept odd-aligned 16-bit packed device input (gpu)",
          "[ddmt_gpu][gpu]") {
    const auto exec       = test::gpu_exec();
    const Device dev      = {.backend = exec.backend, .id = exec.device};
    const SizeType nchans = 16;
    const SizeType nsamps = 128;
    const DDMTPlan plan(test::kFMin, test::kFMax, nchans, test::kTsamp, 20.0F,
                        5.0F, 0.0F, /*nbits=*/16);
    const SizeType row_bytes = bit_pack_utils::packed_row_bytes(nsamps, 16);
    std::vector<uint8_t> h_packed(nchans * row_bytes);
    for (SizeType c = 0; c < nchans; ++c) {
        for (SizeType t = 0; t < nsamps; ++t) {
            const auto val =
                static_cast<uint32_t>(((c * 131U) + (t * 17U) + 300U) & 0xFFFF);
            bit_pack_utils::write_packed_sample<16>(
                h_packed.data() + (c * row_bytes), t, val);
        }
    }
    // Prepend 1 byte so the DeviceSpan starts at an odd device address.
    std::vector<uint8_t> h_padded(1 + h_packed.size(), 0xA5U);
    std::ranges::copy(h_packed, h_padded.begin() + 1);
    const thrust::device_vector<uint8_t> d_padded(h_padded.begin(),
                                                  h_padded.end());
    const uint8_t* odd_ptr = thrust::raw_pointer_cast(d_padded.data()) + 1;
    REQUIRE((reinterpret_cast<std::uintptr_t>(odd_ptr) & 1U) == 1U);

    DDMT cpu(plan, Exec::cpu());
    const SizeType out_n =
        cpu.get_output_nsamps(nsamps) * plan.get_dm_arr().size();
    std::vector<int32_t> expected(out_n);
    cpu.execute(std::span<const uint8_t>(h_packed), nsamps,
                std::span<int32_t>(expected));

    for (const bool use_sdmt : {false, true}) {
        CAPTURE(use_sdmt);
        thrust::device_vector<int32_t> d_out(out_n, 0);
        const DeviceSpan<const uint8_t> din(odd_ptr, h_packed.size(), dev);
        const DeviceSpan<int32_t> dout(thrust::raw_pointer_cast(d_out.data()),
                                       d_out.size(), dev);
        if (use_sdmt) {
            algorithms::SDMT eng(plan, exec);
            eng.execute(din, nsamps, dout);
        } else {
            DDMT eng(plan, exec);
            eng.execute(din, nsamps, dout);
        }
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<int32_t> got(out_n);
        thrust::copy(d_out.begin(), d_out.end(), got.begin());
        CHECK(got == expected);
    }
}

TEST_CASE("DDMT and SDMT GPU unsorted DMs stay tiled/shared and match CPU",
          "[ddmt_gpu][gpu]") {
    const auto exec       = test::gpu_exec();
    const SizeType nchans = 128;
    const SizeType nsamps = 2048;
    auto dms              = test::linear_dms(256, 0.5F);
    std::mt19937 rng(2026);
    std::ranges::shuffle(dms, rng);

    SECTION("float32") {
        const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms);
        DDMT cpu_d(plan, Exec::cpu());
        DDMT gpu_d(plan, exec);
        algorithms::SDMT gpu_s(plan, exec);
        CHECK(gpu_d.selected_path() != "direct");
        CHECK(gpu_s.selected_path() != "direct");

        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        std::vector<float> wf(nchans * nsamps);
        for (auto& v : wf) {
            v = dist(rng);
        }
        const SizeType n_out = cpu_d.get_output_nsamps(nsamps);
        std::vector<float> ref(dms.size() * n_out);
        std::vector<float> got_d(dms.size() * n_out);
        std::vector<float> got_s(dms.size() * n_out);
        cpu_d.execute(wf, ref);
        gpu_d.execute(wf, got_d);
        gpu_s.execute(wf, got_s);
        for (SizeType i = 0; i < ref.size(); ++i) {
            CHECK(got_d[i] == Catch::Approx(ref[i]).margin(1e-4F));
            CHECK(got_s[i] == Catch::Approx(ref[i]).margin(1e-4F));
        }
    }

    SECTION("packed 8-bit exact") {
        const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms,
                            /*nbits=*/8);
        DDMT cpu_d(plan, Exec::cpu());
        DDMT gpu_d(plan, exec);
        algorithms::SDMT gpu_s(plan, exec);
        CHECK(gpu_d.selected_path() != "direct");
        CHECK(gpu_s.selected_path() != "direct");

        const auto wf = dmt::test_random::uniform_int<uint8_t>(nchans * nsamps,
                                                               2027, 0, 255);
        const SizeType n_out = cpu_d.get_output_nsamps(nsamps);
        std::vector<int32_t> ref(dms.size() * n_out);
        std::vector<int32_t> got_d(dms.size() * n_out);
        std::vector<int32_t> got_s(dms.size() * n_out);
        cpu_d.execute(wf, nsamps, ref);
        gpu_d.execute(wf, nsamps, got_d);
        gpu_s.execute(wf, nsamps, got_s);
        CHECK(got_d == ref);
        CHECK(got_s == ref);
    }
}

TEST_CASE("DDMT and SDMT GPU partial-warmup and cross-backend history handoff",
          "[ddmt_gpu][gpu]") {
    const auto exec              = test::gpu_exec();
    const Device dev             = {.backend = exec.backend, .id = exec.device};
    const SizeType nchans        = 32;
    const std::vector<float> dms = {0.0F, 5.0F, 10.0F, 15.0F, 20.0F};

    const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms, /*nbits=*/8);
    const SizeType max_delay = plan.get_max_delay();
    REQUIRE(max_delay > 16);
    const SizeType b1    = max_delay / 3;
    const SizeType b2    = max_delay / 3;
    const SizeType b3    = max_delay + 23;
    const SizeType total = b1 + b2 + b3;

    const auto wf =
        dmt::test_random::uniform_int<uint8_t>(nchans * total, 77, 0, 255);
    const auto slice = [&](SizeType off, SizeType len) {
        return test::slice_block(wf, nchans, total, off, len, len, uint8_t{0});
    };

    DDMT ref(plan, Exec::cpu());
    const SizeType expected_n = ref.get_output_nsamps(total);
    std::vector<int32_t> expected(dms.size() * expected_n);
    ref.execute(wf, total, expected);

    // Cold save on GPU -> load on CPU -> feed b1 -> save -> load on GPU SDMT
    // -> feed b2 -> device save -> device load on GPU DDMT -> feed b3.
    DDMT gpu_cold(plan, exec);
    std::vector<uint8_t> snap(gpu_cold.history_state_size());
    CHECK_NOTHROW(gpu_cold.save_history(snap));

    DDMT cpu_step1(plan, Exec::cpu());
    cpu_step1.load_history(snap);
    std::vector<int32_t> empty_out;
    cpu_step1.execute(slice(0, b1), b1, empty_out);
    cpu_step1.save_history(snap);

    algorithms::SDMT gpu_step2(plan, exec);
    gpu_step2.load_history(snap);
    gpu_step2.execute(slice(b1, b2), b2, empty_out);

    thrust::device_vector<uint8_t> d_snap(gpu_step2.history_state_size(), 0);
    gpu_step2.save_history(DeviceSpan<uint8_t>(
        thrust::raw_pointer_cast(d_snap.data()), d_snap.size(), dev));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    DDMT gpu_step3(plan, exec);
    gpu_step3.load_history(DeviceSpan<const uint8_t>(
        thrust::raw_pointer_cast(d_snap.data()), d_snap.size(), dev));
    const SizeType n_out = gpu_step3.get_output_nsamps(b3);
    REQUIRE(n_out == expected_n);
    std::vector<int32_t> got(dms.size() * n_out);
    gpu_step3.execute(slice(b1 + b2, b3), b3, got);
    CHECK(got == expected);

    // Header validation rejects zeroed buffers on host and device.
    std::vector<uint8_t> zeros(snap.size(), 0);
    CHECK_THROWS_AS(gpu_step3.load_history(zeros), std::invalid_argument);
    thrust::device_vector<uint8_t> d_zeros(snap.size(), 0);
    CHECK_THROWS_AS(
        gpu_step3.load_history(DeviceSpan<const uint8_t>(
            thrust::raw_pointer_cast(d_zeros.data()), d_zeros.size(), dev)),
        std::invalid_argument);
}

TEST_CASE(
    "DDMT and SDMT GPU memory budget, auto-gulp shrink, and edge geometries",
    "[ddmt_gpu][gpu][budget]") {
    const auto exec = test::gpu_exec();

    SECTION("auto-gulp shrinks to fit tight budget and stays exact") {
        const SizeType nchans = 64;
        const SizeType nsamps = 131072;
        const auto dms        = test::linear_dms(128, 0.5F);
        const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms,
                            /*nbits=*/8);
        const auto base_est =
            DDMT::estimate_memory(plan, nsamps, exec, /*nbeams=*/2, 0);
        // Pick a budget strictly between floor-chunk staging (~18.9 MiB) and
        // unlimited auto-gulp staging (~50.3 MiB), forcing auto-gulp to shrink.
        const SizeType persistent =
            base_est.usage.plan + base_est.usage.history;
        const SizeType tight_budget = persistent + (SizeType{24} << 20);
        const auto tight_est        = DDMT::estimate_memory(
            plan, nsamps, exec, /*nbeams=*/2, 0, tight_budget);
        CHECK(tight_est.usage.total() + tight_est.host_staging <= tight_budget);
        CHECK(tight_est.host_staging < base_est.host_staging);

        // Explicit gulp stays honoured (host staging sits outside the budget).
        const auto explicit_est = DDMT::estimate_memory(
            plan, nsamps, exec, /*nbeams=*/2, nsamps, tight_budget);
        CHECK(explicit_est.host_staging >= tight_est.host_staging);

        DDMT unbounded(plan, exec, /*nbeams=*/2);
        DDMT budgeted(plan, exec, /*nbeams=*/2, tight_budget);
        CHECK(budgeted.get_max_memory_bytes() == tight_budget);

        const auto wf = dmt::test_random::uniform_int<uint8_t>(
            2 * nchans * nsamps, 9, 0, 255);
        const SizeType n_out = unbounded.get_output_nsamps(nsamps);
        std::vector<int32_t> ref(2 * dms.size() * n_out);
        std::vector<int32_t> got(2 * dms.size() * n_out);
        unbounded.execute(wf, nsamps, ref);
        budgeted.execute(wf, nsamps, got);
        CHECK(got == ref);
        CHECK(budgeted.get_memory_usage().total() <= tight_budget);
    }

    SECTION("DSA-scale 8-beam estimate fits inside default 10 GiB budget") {
        const auto dms = test::linear_dms(4096, 1.2F);
        const DDMTPlan plan(700.0F, 1500.0F, 8192, 0.001F, dms, /*nbits=*/8);
        const auto est =
            DDMT::estimate_memory(plan, 65536, exec, /*nbeams=*/8, 0);
        CHECK(est.usage.total() + est.host_staging <=
              algorithms::kDDMTDefaultMaxMemory);
        CHECK(est.host_staging > 0);
    }

    ddmt_estimate::check_edge_geometries(exec);
}

TEST_CASE("DDMT and SDMT GPU match CPU with f_ref = f_max across float and "
          "packed widths",
          "[ddmt_gpu][gpu]") {
    const auto gexec             = test::gpu_exec();
    const auto cexec             = Exec::cpu(1);
    const SizeType nchans        = 128;
    const SizeType nsamps        = 512;
    const std::vector<float> dms = {0.0F, 4.0F, 12.5F, 25.0F, 40.0F};

    SECTION("float32 streaming") {
        const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms,
                            /*nbits=*/32, /*kill_mask=*/{}, /*f_ref=*/1500.0F);
        REQUIRE(plan.get_f_ref() == Catch::Approx(1500.0F));
        std::mt19937 rng(41);
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        std::vector<float> b1(nchans * nsamps);
        std::vector<float> b2(nchans * nsamps);
        for (auto& v : b1) {
            v = dist(rng);
        }
        for (auto& v : b2) {
            v = dist(rng);
        }

        DDMT d_cpu(plan, cexec);
        DDMT d_gpu(plan, gexec);
        algorithms::SDMT s_cpu(plan, cexec);
        algorithms::SDMT s_gpu(plan, gexec);

        for (const auto& blk : {b1, b2}) {
            const SizeType n_out = d_cpu.get_output_nsamps(nsamps);
            REQUIRE(d_gpu.get_output_nsamps(nsamps) == n_out);
            std::vector<float> ref_d(dms.size() * n_out);
            std::vector<float> got_d(dms.size() * n_out);
            std::vector<float> ref_s(dms.size() * n_out);
            std::vector<float> got_s(dms.size() * n_out);
            d_cpu.execute(blk, ref_d);
            d_gpu.execute(blk, got_d);
            s_cpu.execute(blk, ref_s);
            s_gpu.execute(blk, got_s);
            for (SizeType i = 0; i < ref_d.size(); ++i) {
                CHECK(got_d[i] == Catch::Approx(ref_d[i]).margin(1e-4F));
                CHECK(got_s[i] == Catch::Approx(ref_s[i]).margin(1e-4F));
            }
        }
    }

    SECTION("packed 4-bit and 8-bit exact parity") {
        for (const SizeType nbits : {SizeType{4}, SizeType{8}}) {
            const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms, nbits,
                                /*kill_mask=*/{}, /*f_ref=*/1500.0F);
            const SizeType rb = ((nsamps * nbits) + 7U) / 8U;
            const auto b1     = dmt::test_random::uniform_int<uint8_t>(
                nchans * rb, 40 + nbits, 0, 255);
            const auto b2 = dmt::test_random::uniform_int<uint8_t>(
                nchans * rb, 60 + nbits, 0, 255);
            DDMT d_cpu(plan, cexec);
            DDMT d_gpu(plan, gexec);
            algorithms::SDMT s_cpu(plan, cexec);
            algorithms::SDMT s_gpu(plan, gexec);

            for (const auto& blk : {b1, b2}) {
                const SizeType n_out = d_cpu.get_output_nsamps(nsamps);
                std::vector<int32_t> ref_d(dms.size() * n_out);
                std::vector<int32_t> got_d(dms.size() * n_out);
                std::vector<int32_t> ref_s(dms.size() * n_out);
                std::vector<int32_t> got_s(dms.size() * n_out);
                d_cpu.execute(blk, nsamps, ref_d);
                d_gpu.execute(blk, nsamps, got_d);
                s_cpu.execute(blk, nsamps, ref_s);
                s_gpu.execute(blk, nsamps, got_s);
                CHECK(got_d == ref_d);
                CHECK(got_s == ref_s);
            }
        }
    }
}

TEST_CASE("SDMT GPU 4-bit multi-flush (>256 subbands) matches CPU bit-for-bit",
          "[ddmt_gpu][gpu]") {
    const Exec exec = test::gpu_exec();
    // 4608 channels -> 288 subbands (16 ch/subband), crossing the 256-subband
    // uint16 SWAR flush boundary in the BT=256 GPU SDMT kernel.
    const SizeType nchans = 4608;
    const SizeType nsamps = 1024;
    const auto dms        = test::linear_dms(128, 0.25F);
    const DDMTPlan plan(700.0F, 1500.0F, nchans, 0.001F, dms, /*nbits=*/4);
    const SizeType rb = (nsamps * 4U + 7U) / 8U;
    const auto wf =
        dmt::test_random::uniform_int<uint8_t>(nchans * rb, 2026, 0, 255);

    algorithms::SDMT s_cpu(plan, Exec::cpu(1));
    algorithms::SDMT s_gpu(plan, exec);
    CHECK(s_gpu.selected_path() == "shared_sums");
    const SizeType n_out = s_cpu.get_output_nsamps(nsamps);
    REQUIRE(n_out > 0);
    std::vector<int32_t> ref(dms.size() * n_out);
    std::vector<int32_t> got(dms.size() * n_out);
    s_cpu.execute(wf, nsamps, ref);
    s_gpu.execute(wf, nsamps, got);
    CHECK(got == ref);
}

TEST_CASE("DDMT GPU bit-sliced 1-bit and 2-bit match CPU bit-for-bit across "
          "kill masks, non-aligned seams, and boundary channel counts",
          "[ddmt_gpu][gpu][bitslice]") {
    const auto gexec = test::gpu_exec();
    const auto cexec = Exec::cpu(1);
    const auto dms   = test::linear_dms(300, 0.25F);

    unsigned seed = 7777; // one per block
    for (const SizeType nbits : {SizeType{1}, SizeType{2}}) {
        for (const SizeType nchans : {SizeType{255}, SizeType{257}}) {
            std::vector<uint8_t> mask(nchans, 1);
            if (nchans == 257) {
                mask[0]   = 0;
                mask[128] = 0; // leaves 255 active channels with kill_mask
            }
            const DDMTPlan plan(800.0F, 1500.0F, nchans, 0.001F, dms, nbits,
                                mask);
            DDMT d_cpu(plan, cexec, /*nbeams=*/2);
            DDMT d_gpu(plan, gexec, /*nbeams=*/2);
            REQUIRE(d_gpu.selected_path() == "tiled_bitslice");

            // Prime chunk lengths to hit non-byte-aligned seams (a_off 0..7
            // and seam mod 32) and non-32-multiple output tails.
            const std::vector<SizeType> chunks = {197, 211, 251};
            for (const SizeType ns : chunks) {
                const SizeType rb = ((ns * nbits) + 7U) / 8U;
                const auto wf     = dmt::test_random::uniform_int<uint8_t>(
                    2 * nchans * rb, seed++, 0, 255);
                const SizeType n_out = d_cpu.get_output_nsamps(ns);
                REQUIRE(d_gpu.get_output_nsamps(ns) == n_out);
                std::vector<int32_t> ref(2 * dms.size() * n_out);
                std::vector<int32_t> got(2 * dms.size() * n_out);
                d_cpu.execute(wf, ns, ref);
                d_gpu.execute(wf, ns, got);
                CHECK(got == ref);
            }
        }
    }
}

TEST_CASE("DDMT GPU host staging checks free memory and recovers after OOM",
          "[ddmt_gpu][gpu][oom]") {
    const auto exec       = test::gpu_exec();
    const SizeType nchans = 512;
    const SizeType nsamps = 65536;
    const auto dms        = test::linear_dms(128, 0.2F);
    const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms, /*nbits=*/8);
    DDMT ref_eng(plan, exec, /*nbeams=*/1);
    DDMT eng(plan, exec, /*nbeams=*/1);

    std::vector<uint8_t> wf(nchans * nsamps);
    for (SizeType i = 0; i < wf.size(); ++i) {
        wf[i] = static_cast<uint8_t>((i * 29U + 7U) & 0xFFU);
    }
    const SizeType n_out = ref_eng.get_output_nsamps(nsamps);
    std::vector<int32_t> ref_out(dms.size() * n_out);
    std::vector<int32_t> got_out(dms.size() * n_out);
    ref_eng.execute(wf, nsamps, ref_out);

    test::VramFiller filler(SizeType{4} << 20);
    REQUIRE_THROWS_AS(eng.execute(wf, nsamps, got_out),
                      gpu_utils::DeviceAllocationError);
    filler.free_all();

    eng.execute(wf, nsamps, got_out);
    REQUIRE(got_out == ref_out);
}

TEST_CASE("DDMT GPU mixed host execute and execute_time_major stay in budget",
          "[ddmt_gpu][gpu][budget]") {
    const auto exec       = test::gpu_exec();
    const SizeType nchans = 4096;
    const SizeType nsamps = 131072;
    const auto dms        = test::linear_dms(32, 0.25F);
    const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms, /*nbits=*/8);
    const SizeType min_mem =
        DDMT::estimate_minimum_memory(plan, nsamps, exec, 1).usage.total();
    const auto unlim_est  = DDMT::estimate_memory(plan, nsamps, exec, 1, 0, 0);
    const SizeType budget = min_mem + (unlim_est.time_major_staging / 2);

    std::vector<uint8_t> cm(nchans * nsamps);
    std::vector<uint8_t> tm(nsamps * nchans);
    for (SizeType c = 0; c < nchans; ++c) {
        for (SizeType s = 0; s < nsamps; ++s) {
            const auto v         = static_cast<uint8_t>(((c * 13) + s) & 0xFFU);
            cm[(c * nsamps) + s] = v;
            tm[(s * nchans) + c] = v;
        }
    }
    DDMT ref_eng(plan, exec, 1, 0);
    const SizeType n_out1 = ref_eng.get_output_nsamps(nsamps);
    std::vector<int32_t> ref1(dms.size() * n_out1);
    ref_eng.execute(cm, nsamps, ref1);
    const SizeType n_out2 = ref_eng.get_output_nsamps(nsamps);
    std::vector<int32_t> ref2(dms.size() * n_out2);
    ref_eng.execute_time_major(tm, nsamps, ref2);

    // Order A: execute then execute_time_major
    {
        DDMT eng(plan, exec, 1, budget);
        std::vector<int32_t> o1(dms.size() * n_out1);
        std::vector<int32_t> o2(dms.size() * n_out2);
        eng.execute(cm, nsamps, o1);
        CHECK(eng.get_memory_usage().total() <= budget);
        eng.execute_time_major(tm, nsamps, o2);
        CHECK(eng.get_memory_usage().total() <= budget);
        REQUIRE(o1 == ref1);
        REQUIRE(o2 == ref2);
    }
    // Order B: execute_time_major then execute
    {
        DDMT eng(plan, exec, 1, budget);
        std::vector<int32_t> o1(dms.size() * n_out1);
        std::vector<int32_t> o2(dms.size() * n_out2);
        eng.execute_time_major(tm, nsamps, o1);
        CHECK(eng.get_memory_usage().total() <= budget);
        eng.execute(cm, nsamps, o2);
        CHECK(eng.get_memory_usage().total() <= budget);
        REQUIRE(o1 == ref1);
        REQUIRE(o2 == ref2);
    }
}

TEST_CASE("DDMT GPU tight budget keeps auto-chunk floor without reallocating",
          "[ddmt_gpu][gpu][budget]") {
    const auto exec       = test::gpu_exec();
    const SizeType nchans = 512;
    const SizeType nsamps = 65536;
    const auto dms        = test::linear_dms(64, 0.25F);
    const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms, /*nbits=*/8);
    const SizeType min_mem =
        DDMT::estimate_minimum_memory(plan, nsamps, exec, 1).usage.total();
    const SizeType floor_s = std::min<SizeType>(nsamps, 16384);
    const SizeType min_staging_bytes =
        2 * ((nchans * floor_s) + (dms.size() * floor_s * sizeof(int32_t)));

    std::vector<uint8_t> wf(nchans * nsamps);
    for (SizeType i = 0; i < wf.size(); ++i) {
        wf[i] = static_cast<uint8_t>((i * 19U + 3U) & 0xFFU);
    }
    DDMT unlim(plan, exec, 1, 0);
    const SizeType n_out1 = unlim.get_output_nsamps(nsamps);
    std::vector<int32_t> ref1(dms.size() * n_out1);
    unlim.execute(wf, nsamps, ref1);
    const SizeType n_out2 = unlim.get_output_nsamps(nsamps);
    std::vector<int32_t> ref2(dms.size() * n_out2);
    unlim.execute(wf, nsamps, ref2);

    for (const SizeType slack : {SizeType{0}, SizeType{1} << 20}) {
        DYNAMIC_SECTION("slack=" << slack) {
            DDMT eng(plan, exec, 1, min_mem + slack);
            std::vector<int32_t> got1(dms.size() * n_out1);
            std::vector<int32_t> got2(dms.size() * n_out2);
            eng.execute(wf, nsamps, got1);
            REQUIRE(got1 == ref1);
            const auto u1 = eng.get_memory_usage();
            REQUIRE(u1.staging >= min_staging_bytes);

            eng.execute(wf, nsamps, got2);
            REQUIRE(got2 == ref2);
            const auto u2 = eng.get_memory_usage();
            REQUIRE(u2.staging == u1.staging);
            REQUIRE(u2.total() == u1.total());
        }
    }
}

TEST_CASE("DDMT and SDMT GPU device execute_time_major works at minimum budget",
          "[ddmt_gpu][gpu][budget]") {
    const auto exec       = test::gpu_exec();
    const SizeType nchans = 128;
    const SizeType nsamps = 2048;
    const auto dms        = test::linear_dms(64, 0.25F);
    const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms, /*nbits=*/8);
    for (const SizeType nbeams : {SizeType{1}, SizeType{4}}) {
        std::vector<uint8_t> h_tm(nbeams * nsamps * nchans);
        for (SizeType i = 0; i < h_tm.size(); ++i) {
            h_tm[i] = static_cast<uint8_t>((i * 41U + 5U) & 0xFFU);
        }
        const thrust::device_vector<uint8_t> d_tm(h_tm.begin(), h_tm.end());
        const auto in_span = test::dcspan(d_tm);

        const auto run = [&]<class Engine>() {
            const SizeType min_mem =
                Engine::estimate_minimum_memory(plan, nsamps, exec, nbeams)
                    .usage.total();
            Engine ref_eng(plan, exec, nbeams, 0);
            Engine min_eng(plan, exec, nbeams, min_mem);
            const SizeType out_n =
                nbeams * dms.size() * ref_eng.get_output_nsamps(nsamps);
            thrust::device_vector<int32_t> d_ref(out_n, 0);
            thrust::device_vector<int32_t> d_got(out_n, 0);
            ref_eng.execute_time_major(in_span, nsamps, test::dspan(d_ref));
            REQUIRE_NOTHROW(min_eng.execute_time_major(in_span, nsamps,
                                                       test::dspan(d_got)));
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            REQUIRE(test::to_host(d_got) == test::to_host(d_ref));
        };
        DYNAMIC_SECTION("DDMT nbeams=" << nbeams) {
            run.template operator()<DDMT>();
        }
        DYNAMIC_SECTION("SDMT nbeams=" << nbeams) {
            run.template operator()<algorithms::SDMT>();
        }
    }
}

} // namespace dmt
