#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>
#include <thrust/device_vector.h>

#include "dmt/algorithms/fdmt.hpp"

#include "test_gpu_compat.cuh"
#include "test_helpers.hpp"

namespace dmt {

using algorithms::FDMT;
using algorithms::kFDMTAutoFuse;

TEST_CASE("FDMT Constructor and getter methods", "[fdmt_gpu][gpu]") {

    FDMT fdmt_cuda(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0, 1, true,
                   "valid", test::gpu_exec());
    FDMT fdmt_cpu(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0);
    REQUIRE(fdmt_cuda.get_plan().get_df() == fdmt_cpu.get_plan().get_df());
    REQUIRE(fdmt_cuda.get_plan().get_niters() ==
            fdmt_cpu.get_plan().get_niters());
    REQUIRE_THAT(
        fdmt_cuda.get_plan().get_dt_grid_final(),
        Catch::Matchers::Equals(fdmt_cpu.get_plan().get_dt_grid_final()));
    REQUIRE_THAT(
        fdmt_cuda.get_plan().get_dm_grid_final(),
        Catch::Matchers::Equals(fdmt_cpu.get_plan().get_dm_grid_final()));
}

TEST_CASE("FDMT execute method (on device)", "[fdmt_gpu][gpu]") {

    FDMT fdmt_cpu(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0);
    CHECK_FALSE(fdmt_cpu.get_plan().summary().empty());
    FDMT fdmt_cuda(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0, 1, true,
                   "valid", test::gpu_exec());
    std::vector<float> waterfall(static_cast<size_t>(500 * 1024), 1.0F);
    thrust::device_vector<float> waterfall_d = waterfall;
    const size_t dmt_size = fdmt_cpu.get_plan().get_dmt_size();
    std::vector<float> dmt(dmt_size, 0.0F);
    thrust::device_vector<float> dmt_d = dmt;
    REQUIRE_NOTHROW(fdmt_cpu.execute(waterfall, dmt));
    REQUIRE_NOTHROW(fdmt_cuda.execute(
        DeviceSpan<const float>(thrust::raw_pointer_cast(waterfall_d.data()),
                                waterfall_d.size()),
        DeviceSpan<float>(thrust::raw_pointer_cast(dmt_d.data()),
                          dmt_d.size())));

    std::vector<float> dmt_h(dmt_size, 0.0F);
    thrust::copy(dmt_d.begin(), dmt_d.end(), dmt_h.begin());
    test::require_approx(dmt_h, dmt, fdmt_cpu.get_plan().get_dmt_size());
}

TEST_CASE("FDMT host-memory execute matches device execute (large, "
          "multi-beam, streaming)",
          "[fdmt_gpu][gpu]") {
    // Two beams of 257 x 32768 float results (~67 MB): large enough for the
    // host path's pinned multi-threaded copy-back.
    const SizeType nchans = 256;
    const SizeType nsamps = 32768;
    const SizeType nbeams = 2;
    for (const SizeType nbits : {32, 1}) {
        DYNAMIC_SECTION("nbits = " << nbits) {
            FDMT host(1000.0F, 1500.0F, nchans, nsamps, 0.001F, 256, 0, 1, true,
                      "valid", test::gpu_exec(), nbeams);
            FDMT dev(1000.0F, 1500.0F, nchans, nsamps, 0.001F, 256, 0, 1, true,
                     "valid", test::gpu_exec(), nbeams);
            // Output beams are dmt_size apart (compact output); the host
            // buffer is larger to check the tail beyond the result.
            const auto dsz      = host.get_plan().get_dmt_size();
            const SizeType tail = 1024;
            const auto in_bytes = nbits == 32
                                      ? nbeams * nchans * nsamps * sizeof(float)
                                      : nbeams * nchans * nsamps / 8;
            thrust::device_vector<float> d_out(nbeams * dsz);
            for (int call = 0; call < 2; ++call) {
                std::vector<uint8_t> in(in_bytes);
                for (SizeType i = 0; i < in.size(); ++i) {
                    in[i] =
                        static_cast<uint8_t>((i * 2654435761U) >> 13) & 0x3F;
                }
                std::vector<float> h_out((nbeams * dsz) + tail, -1.0F);
                const thrust::device_vector<uint8_t> d_in(in.begin(), in.end());
                if (nbits == 32) {
                    const std::span<const float> fin(
                        reinterpret_cast<const float*>(in.data()),
                        in.size() / sizeof(float));
                    host.execute(fin, std::span<float>(h_out));
                    dev.execute(DeviceSpan<const float>(
                                    reinterpret_cast<const float*>(
                                        thrust::raw_pointer_cast(d_in.data())),
                                    fin.size()),
                                DeviceSpan<float>(
                                    thrust::raw_pointer_cast(d_out.data()),
                                    d_out.size()));
                } else {
                    host.execute(std::span<const uint8_t>(in), nbits,
                                 std::span<float>(h_out));
                    dev.execute(
                        DeviceSpan<const uint8_t>(
                            thrust::raw_pointer_cast(d_in.data()), d_in.size()),
                        nbits,
                        DeviceSpan<float>(
                            thrust::raw_pointer_cast(d_out.data()),
                            d_out.size()));
                }
                std::vector<float> expected(d_out.size());
                thrust::copy(d_out.begin(), d_out.end(), expected.begin());
                for (SizeType b = 0; b < nbeams; ++b) {
                    const auto first = h_out.begin() + (b * dsz);
                    REQUIRE(std::equal(first, first + dsz,
                                       expected.begin() + (b * dsz)));
                }
                // The tail beyond the (nbeams * dmt_size) result is left
                // untouched.
                REQUIRE(std::all_of(h_out.begin() + (nbeams * dsz), h_out.end(),
                                    [](float v) { return v == -1.0F; }));
            }
        }
    }
}

TEST_CASE("FDMT stepper: bit-exact equivalence with single-shot execute on "
          "device",
          "[fdmt_gpu][gpu]") {

    FDMT fdmt_cuda(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0, 1, true,
                   "valid", test::gpu_exec());
    FDMT fdmt_cpu(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0);
    std::vector<float> waterfall(static_cast<size_t>(500 * 1024), 1.0F);
    thrust::device_vector<float> waterfall_d = waterfall;
    const size_t dmt_size = fdmt_cpu.get_plan().get_dmt_size();
    std::vector<float> dmt_ref(dmt_size, 0.0F);
    fdmt_cpu.execute(waterfall, dmt_ref);

    thrust::device_vector<float> dmt_d(dmt_size, 0.0F);
    auto d_wf_span = DeviceSpan<const float>(
        thrust::raw_pointer_cast(waterfall_d.data()), waterfall_d.size());
    auto d_dmt_span =
        DeviceSpan<float>(thrust::raw_pointer_cast(dmt_d.data()), dmt_d.size());

    fdmt_cuda.reset(d_wf_span, d_dmt_span);
    CHECK(fdmt_cuda.current_level() == 0);
    CHECK(fdmt_cuda.remaining_levels() == fdmt_cuda.total_levels() - 1);
    CHECK(fdmt_cuda.num_subbands() == 500);

    fdmt_cuda.advance_until_remaining(0);
    CHECK(fdmt_cuda.is_finished());
    CHECK(fdmt_cuda.remaining_levels() == 0);
    fdmt_cuda.finalize();

    std::vector<float> dmt_h(dmt_size, 0.0F);
    thrust::copy(dmt_d.begin(), dmt_d.end(), dmt_h.begin());
    test::require_approx(dmt_h, dmt_ref, fdmt_cpu.get_plan().get_dmt_size());
}

TEST_CASE("FDMT stepper: 1 level remaining (2 subbands) on device",
          "[fdmt_gpu][gpu]") {

    FDMT fdmt_cuda(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0, 1, true,
                   "valid", test::gpu_exec());
    FDMT fdmt_cpu(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0);
    std::vector<float> waterfall(static_cast<size_t>(500 * 1024), 1.0F);
    thrust::device_vector<float> waterfall_d = waterfall;
    const size_t dmt_size = fdmt_cpu.get_plan().get_dmt_size();
    std::vector<float> dmt_ref(dmt_size, 0.0F);
    fdmt_cpu.execute(waterfall, dmt_ref);

    thrust::device_vector<float> dmt_d(dmt_size, 0.0F);
    auto d_wf_span = DeviceSpan<const float>(
        thrust::raw_pointer_cast(waterfall_d.data()), waterfall_d.size());
    auto d_dmt_span =
        DeviceSpan<float>(thrust::raw_pointer_cast(dmt_d.data()), dmt_d.size());

    fdmt_cuda.reset(d_wf_span, d_dmt_span);
    fdmt_cuda.advance_until_remaining(1);
    CHECK(fdmt_cuda.remaining_levels() == 1);
    CHECK(fdmt_cuda.num_subbands() == 2);
    CHECK(!fdmt_cuda.is_finished());

    auto sub0 = fdmt_cuda.view_subband_device(0);
    auto sub1 = fdmt_cuda.view_subband_device(1);
    CHECK(sub0.subband_idx == 0);
    CHECK(sub1.subband_idx == 1);
    CHECK(sub0.f_start == Catch::Approx(1000.0F));
    CHECK(sub0.f_end == Catch::Approx(sub1.f_start));
    CHECK(sub1.f_end == Catch::Approx(1500.0F));
    CHECK(sub0.data.size() == sub0.ndt * sub0.nsamps);
    CHECK(sub1.data.size() == sub1.ndt * sub1.nsamps);

    fdmt_cuda.finalize();
    CHECK_FALSE(fdmt_cuda.is_finished());

    std::vector<float> dmt_h(dmt_size, 0.0F);
    thrust::copy(dmt_d.begin(), dmt_d.end(), dmt_h.begin());
    test::require_approx(dmt_h, dmt_ref, fdmt_cpu.get_plan().get_dmt_size());
}

TEST_CASE("FDMT stepper: 2 levels remaining (4 subbands) on device",
          "[fdmt_gpu][gpu]") {

    FDMT fdmt_cuda(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0, 1, true,
                   "valid", test::gpu_exec());
    std::vector<float> waterfall(static_cast<size_t>(500 * 1024), 1.0F);
    thrust::device_vector<float> waterfall_d = waterfall;
    const size_t dmt_size = fdmt_cuda.get_plan().get_dmt_size();
    thrust::device_vector<float> dmt_d(dmt_size, 0.0F);

    auto d_wf_span = DeviceSpan<const float>(
        thrust::raw_pointer_cast(waterfall_d.data()), waterfall_d.size());
    auto d_dmt_span =
        DeviceSpan<float>(thrust::raw_pointer_cast(dmt_d.data()), dmt_d.size());

    fdmt_cuda.reset(d_wf_span, d_dmt_span);
    fdmt_cuda.advance_until_remaining(2);
    CHECK(fdmt_cuda.remaining_levels() == 2);
    CHECK(fdmt_cuda.num_subbands() == 4);

    for (size_t s = 0; s < 4; ++s) {
        auto sub       = fdmt_cuda.view_subband_device(s);
        auto data_span = fdmt_cuda.view_subband_device(s).data;
        CHECK(sub.data.data() == data_span.data());
        CHECK(sub.data.size() == data_span.size());
    }
    CHECK_THROWS_AS(fdmt_cuda.view_subband_device(4), std::out_of_range);
    CHECK_THROWS_AS(fdmt_cuda.view_subband_device(4).data, std::out_of_range);
}

TEST_CASE("FDMT (gpu) valid-mode stepper must finish a block before the next",
          "[fdmt_gpu][gpu]") {
    FDMT fdmt_cuda(1000.0F, 1500.0F, 64, 256, 0.001F, 64, 0, 1, true, "valid",
                   test::gpu_exec());
    thrust::device_vector<float> waterfall_d(64 * 256, 1.0F);
    thrust::device_vector<float> dmt_d(fdmt_cuda.get_plan().get_dmt_size());
    const auto d_wf = DeviceSpan<const float>(
        thrust::raw_pointer_cast(waterfall_d.data()), waterfall_d.size());
    const auto d_dmt =
        DeviceSpan<float>(thrust::raw_pointer_cast(dmt_d.data()), dmt_d.size());

    fdmt_cuda.reset(d_wf, d_dmt);
    fdmt_cuda.advance_until_remaining(2);
    CHECK_THROWS_AS(fdmt_cuda.reset(d_wf, d_dmt), std::logic_error);
    CHECK_THROWS_AS(fdmt_cuda.execute(d_wf, d_dmt), std::logic_error);
    fdmt_cuda.reset_history(); // abandons the block and the stream
    CHECK_NOTHROW(fdmt_cuda.reset(d_wf, d_dmt));
    fdmt_cuda.finalize();
    CHECK_NOTHROW(fdmt_cuda.execute(d_wf, d_dmt));
    cudaDeviceSynchronize();
}

TEST_CASE("FDMT stepper: lifecycle and error handling", "[fdmt_gpu][gpu]") {

    FDMT fdmt_cuda(1000.0F, 1500.0F, 500, 1024, 0.001F, 512, 0, 1, true,
                   "valid", test::gpu_exec());
    CHECK_THROWS_AS(fdmt_cuda.advance(), std::logic_error);
    CHECK_THROWS_AS(fdmt_cuda.view_level_data_device(), std::logic_error);
    CHECK_THROWS_AS(fdmt_cuda.view_subband_device(0), std::logic_error);
}

TEST_CASE("FDMT odd channels and padding safety on device", "[fdmt_gpu][gpu]") {

    const float f_min   = 1000.0F;
    const float f_max   = 1500.0F;
    const size_t nsamps = 256;
    const float tsamp   = 0.001F;
    const size_t dt_max = 32;
    const size_t dt_min = 0;

    const std::vector<size_t> odd_chans = {13, 63};

    for (const auto nchans : odd_chans) {
        DYNAMIC_SECTION("nchans = " << nchans) {
            FDMT fdmt_cuda(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                           1, true, "valid", test::gpu_exec());
            FDMT fdmt_cpu(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min);
            const auto& plan = fdmt_cpu.get_plan();

            std::vector<float> waterfall(nchans * nsamps);
            for (size_t i = 0; i < waterfall.size(); ++i) {
                waterfall[i] = static_cast<float>((i % 7) + 1);
            }

            std::vector<float> dmt_ref(plan.get_dmt_size(), 0.0F);
            fdmt_cpu.execute(waterfall, dmt_ref);

            thrust::device_vector<float> waterfall_d = waterfall;
            thrust::device_vector<float> dmt_d(plan.get_dmt_size(), -42.0F);
            auto d_wf_span = DeviceSpan<const float>(
                thrust::raw_pointer_cast(waterfall_d.data()),
                waterfall_d.size());
            auto d_dmt_span = DeviceSpan<float>(
                thrust::raw_pointer_cast(dmt_d.data()), dmt_d.size());

            fdmt_cuda.reset(d_wf_span, d_dmt_span);
            while (!fdmt_cuda.is_finished()) {
                fdmt_cuda.advance(1);
            }
            fdmt_cuda.finalize();

            std::vector<float> dmt_h(plan.get_dmt_size(), 0.0F);
            thrust::copy(dmt_d.begin(), dmt_d.end(), dmt_h.begin());

            const auto dmt_size = plan.get_dmt_size();
            test::require_approx(dmt_h, dmt_ref, dmt_size, 0.0001);
        }
    }
}

TEST_CASE("FDMT negative and symmetric dispersion parity between CPU and CUDA",
          "[fdmt_gpu][gpu][parity]") {

    // Exercises the sign-aware level-0 init path in kernel_init_fdmt
    // (mirroring the CPU fdmt_init_subband fix) and the IndexType
    // dt_max/dt_min plumbing through FDMT/compute_fdmt_cuda.
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const size_t nchans    = 32;
    const size_t nsamps    = 512;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 32;
    const IndexType dt_min = -32;

    for (const bool use_box_smearing : {false, true}) {
        DYNAMIC_SECTION("use_box_smearing=" << use_box_smearing) {
            FDMT fdmt_cuda(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                           1, use_box_smearing, "valid", test::gpu_exec());
            FDMT fdmt_cpu(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                          1, use_box_smearing);

            CHECK(fdmt_cuda.get_plan().get_dt_min() == -32);
            CHECK(fdmt_cuda.get_plan().get_dt_max() == 32);

            std::vector<float> wf(nchans * nsamps);
            for (size_t i = 0; i < wf.size(); ++i) {
                wf[i] = static_cast<float>((i % 23) + 1);
            }
            const size_t dmt_size = fdmt_cpu.get_plan().get_dmt_size();
            std::vector<float> dmt_cpu(dmt_size, 0.0F);
            std::vector<float> dmt_cuda(dmt_size, 0.0F);
            fdmt_cpu.execute(wf, dmt_cpu);
            fdmt_cuda.execute(wf, dmt_cuda);
            test::require_approx(dmt_cuda, dmt_cpu,
                                 fdmt_cpu.get_plan().get_dmt_size());
        }
    }
}

TEST_CASE("FDMT add_frb_track pulse recovery parity between CPU and CUDA",
          "[fdmt_gpu][gpu][parity]") {

    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const size_t nchans    = 64;
    const size_t nsamps    = 512;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 32;
    const IndexType dt_min = -32;
    const SizeType toffset = 150;

    FDMT fdmt_cpu(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min);
    FDMT fdmt_cuda(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1, true,
                   "valid", test::gpu_exec());
    const auto& plan = fdmt_cpu.get_plan();

    std::vector<float> waterfall(nchans * nsamps, 0.0F);
    algorithms::add_frb_track(waterfall, plan, /*dm_idx=*/16, 1.0F,
                              static_cast<IndexType>(toffset), 1);

    const size_t dmt_size = plan.get_dmt_size();
    std::vector<float> dmt_cpu(dmt_size, 0.0F);
    std::vector<float> dmt_cuda(dmt_size, 0.0F);
    fdmt_cpu.execute(waterfall, dmt_cpu);
    fdmt_cuda.execute(waterfall, dmt_cuda);
    test::require_approx(dmt_cuda, dmt_cpu, dmt_size);

    const auto dmt_nsamps = plan.get_dmt_nsamps();
    const auto value_cpu  = dmt_cpu[(16 * dmt_nsamps) + toffset];
    const auto value_cuda = dmt_cuda[(16 * dmt_nsamps) + toffset];
    // Box smearing (default): the sum of the channels' box-mean weights.
    const auto gain = test::frb_track_gain(plan, 16, true);
    CHECK(value_cpu == Catch::Approx(gain));
    CHECK(value_cuda == Catch::Approx(gain));
}

TEST_CASE("FDMT get_effective_variance parity between CPU and CUDA",
          "[fdmt_gpu][gpu][parity]") {

    FDMT fdmt_cpu(1000.0F, 1500.0F, 32, 512, 0.001F, 32, -32);
    FDMT fdmt_cuda(1000.0F, 1500.0F, 32, 512, 0.001F, 32, -32, 1, true, "valid",
                   test::gpu_exec());
    for (size_t dm_idx = 0; dm_idx < fdmt_cpu.get_plan().get_dmt_ndms();
         dm_idx += 8) {
        CHECK(fdmt_cuda.get_effective_variance(dm_idx, 4) ==
              Catch::Approx(fdmt_cpu.get_effective_variance(dm_idx, 4)));
    }
    REQUIRE_THAT(
        fdmt_cuda.get_effective_variance_grid(2),
        Catch::Matchers::Approx(fdmt_cpu.get_effective_variance_grid(2)));
}

TEST_CASE("FDMT valid-mode tree-history streaming parity between CPU and CUDA",
          "[fdmt_gpu][gpu][parity]") {

    const float f_min       = 1000.0F;
    const float f_max       = 1500.0F;
    const size_t nchans     = 32;
    const float tsamp       = 0.001F;
    const IndexType dt_max  = 32;
    const IndexType dt_min  = -32;
    const size_t block_size = 128;
    const size_t n_blocks   = 5;
    const size_t total      = block_size * n_blocks;

    FDMT fdmt_full(f_min, f_max, nchans, total, tsamp, dt_max, dt_min, 1, true,
                   "full");
    std::vector<float> waterfall(nchans * total);
    for (size_t i = 0; i < waterfall.size(); ++i) {
        waterfall[i] = static_cast<float>((i % 23) + 1);
    }
    std::vector<float> dmt_full(fdmt_full.get_plan().get_dmt_size(), 0.0F);
    fdmt_full.execute(waterfall, dmt_full);
    const auto full_nsamps = fdmt_full.get_plan().get_dmt_nsamps();

    FDMT fdmt_cpu_valid(f_min, f_max, nchans, block_size, tsamp, dt_max, dt_min,
                        1, true, "valid");
    FDMT fdmt_cuda_valid(f_min, f_max, nchans, block_size, tsamp, dt_max,
                         dt_min, 1, true, "valid", test::gpu_exec());
    const auto ndms = fdmt_cpu_valid.get_plan().get_dmt_ndms();
    REQUIRE(ndms == fdmt_cuda_valid.get_plan().get_dmt_ndms());

    std::vector<float> streamed_cpu(ndms * total, 0.0F);
    std::vector<float> streamed_cuda(ndms * total, 0.0F);
    for (size_t b = 0; b < n_blocks; ++b) {
        std::vector<float> block(nchans * block_size);
        for (size_t c = 0; c < nchans; ++c) {
            std::copy_n(waterfall.data() + (c * total) + (b * block_size),
                        block_size, block.data() + (c * block_size));
        }
        std::vector<float> dmt_block_cpu(
            fdmt_cpu_valid.get_plan().get_dmt_size(), 0.0F);
        std::vector<float> dmt_block_cuda(
            fdmt_cuda_valid.get_plan().get_dmt_size(), 0.0F);
        fdmt_cpu_valid.execute(block, dmt_block_cpu);
        fdmt_cuda_valid.execute(block, dmt_block_cuda);
        for (size_t d = 0; d < ndms; ++d) {
            std::copy_n(dmt_block_cpu.data() + (d * block_size), block_size,
                        streamed_cpu.data() + (d * total) + (b * block_size));
            std::copy_n(dmt_block_cuda.data() + (d * block_size), block_size,
                        streamed_cuda.data() + (d * total) + (b * block_size));
        }
    }

    // Both backends must agree with each other AND with the monolithic
    // full-mode reference (this is the actual regression this test
    // guards: before the CUDA port, CUDA had no cross-block tree
    // history at all, so it would only match dmt_full at dt=0).
    const auto abs_dt_max =
        static_cast<size_t>(std::max(std::abs(dt_min), std::abs(dt_max)));
    for (size_t d = 0; d < ndms; ++d) {
        for (size_t t = abs_dt_max; t < total; ++t) {
            const auto ref = dmt_full[(d * full_nsamps) + t];
            CHECK(streamed_cpu[(d * total) + t] ==
                  Catch::Approx(ref).margin(1e-3));
            CHECK(streamed_cuda[(d * total) + t] ==
                  Catch::Approx(ref).margin(1e-3));
        }
    }
}

TEST_CASE("FDMT reset_history() on CUDA matches a fresh instance",
          "[fdmt_gpu][gpu]") {

    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const size_t nchans    = 32;
    const size_t nsamps    = 128;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 32;
    const IndexType dt_min = -32;

    std::vector<float> block1(nchans * nsamps);
    std::vector<float> block2(nchans * nsamps);
    for (size_t i = 0; i < block1.size(); ++i) {
        block1[i] = static_cast<float>((i % 17) + 1);
        block2[i] = static_cast<float>((i % 13) + 1);
    }

    FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1, true,
              "valid", test::gpu_exec());
    std::vector<float> dmt1(fdmt.get_plan().get_dmt_size(), 0.0F);
    std::vector<float> dmt2_with_history(fdmt.get_plan().get_dmt_size(), 0.0F);
    fdmt.execute(block1, dmt1);
    fdmt.execute(block2, dmt2_with_history);

    fdmt.reset_history();
    std::vector<float> dmt2_after_reset(fdmt.get_plan().get_dmt_size(), 0.0F);
    fdmt.execute(block2, dmt2_after_reset);

    FDMT fdmt_fresh(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1,
                    true, "valid", test::gpu_exec());
    std::vector<float> dmt2_fresh(fdmt_fresh.get_plan().get_dmt_size(), 0.0F);
    fdmt_fresh.execute(block2, dmt2_fresh);

    REQUIRE_THAT(dmt2_after_reset,
                 Catch::Matchers::Approx(dmt2_fresh).margin(0.0001));
    CHECK_FALSE(std::equal(dmt2_with_history.begin(), dmt2_with_history.end(),
                           dmt2_after_reset.begin()));
}

namespace {

// Keeps the default stream busy for `cycles` device clock cycles.
__global__ void kernel_spin(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {
    }
}

} // namespace

TEST_CASE("FDMT reset_history() on CUDA is ordered before a call on a "
          "non-blocking stream",
          "[fdmt_gpu][gpu]") {
    // reset_history() zeroes the history on the default stream. A call on a
    // non-blocking stream right after it must still read the zeros: queue
    // the zeroing behind a busy default stream and check the next block
    // against a fresh instance.
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const size_t nchans    = 256;
    const size_t nsamps    = 1024;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 512;
    std::vector<float> block1(nchans * nsamps);
    std::vector<float> block2(nchans * nsamps);
    for (size_t i = 0; i < block1.size(); ++i) {
        block1[i] = static_cast<float>((i % 17) + 1);
        block2[i] = static_cast<float>((i % 13) + 1);
    }
    FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, 0, 1, true, "valid",
              test::gpu_exec());
    FDMT fresh(f_min, f_max, nchans, nsamps, tsamp, dt_max, 0, 1, true, "valid",
               test::gpu_exec());
    const auto dmt_size = fdmt.get_plan().get_dmt_size();
    thrust::device_vector<float> d_block1(block1.begin(), block1.end());
    thrust::device_vector<float> d_block2(block2.begin(), block2.end());
    thrust::device_vector<float> d_out(dmt_size, -1.0F);
    thrust::device_vector<float> d_ref(dmt_size, -2.0F);
    const auto in1 = DeviceSpan<const float>(
        thrust::raw_pointer_cast(d_block1.data()), d_block1.size());
    const auto in2 = DeviceSpan<const float>(
        thrust::raw_pointer_cast(d_block2.data()), d_block2.size());
    const auto out =
        DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()), dmt_size);
    const auto ref =
        DeviceSpan<float>(thrust::raw_pointer_cast(d_ref.data()), dmt_size);

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    fdmt.execute(in1, out, Stream{stream});
    fdmt.execute(in1, out, Stream{stream});
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    kernel_spin<<<1, 1>>>(400'000'000LL); // ~0.2 s on the default stream
    fdmt.reset_history();
    fdmt.execute(in2, out, Stream{stream});
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);

    fresh.execute(in2, ref);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const std::vector<float> got(d_out.begin(), d_out.end());
    const std::vector<float> want(d_ref.begin(), d_ref.end());
    test::require_exact(got, want);
}

TEST_CASE("FDMT add_frb_track recovery across a valid-mode block boundary "
          "on  CUDA",
          "[fdmt_gpu][gpu]") {

    const float f_min       = 1000.0F;
    const float f_max       = 1500.0F;
    const size_t nchans     = 64;
    const size_t block_size = 128;
    const size_t n_blocks   = 4;
    const size_t total      = block_size * n_blocks;
    const float tsamp       = 0.001F;
    const IndexType dt_max  = 32;
    const IndexType dt_min  = -32;
    const size_t toffset    = block_size + 5; // straddles the boundary

    plans::FDMTPlan plan(f_min, f_max, nchans, total, tsamp, dt_max, dt_min);
    const auto& dt_grid = plan.get_dt_grid_final();
    const auto it = std::find(dt_grid.begin(), dt_grid.end(), IndexType{-16});
    REQUIRE(it != dt_grid.end());
    const auto dm_idx =
        static_cast<SizeType>(std::distance(dt_grid.begin(), it));

    std::vector<float> waterfall(nchans * total, 0.0F);
    algorithms::add_frb_track(waterfall, plan, dm_idx, 1.0F,
                              static_cast<IndexType>(toffset), 1);

    FDMT fdmt_valid(f_min, f_max, nchans, block_size, tsamp, dt_max, dt_min, 1,
                    false, "valid", test::gpu_exec());
    const auto ndms = plan.get_dmt_ndms();
    std::vector<float> streamed(ndms * total, 0.0F);
    for (size_t b = 0; b < n_blocks; ++b) {
        std::vector<float> block(nchans * block_size);
        for (size_t c = 0; c < nchans; ++c) {
            std::copy_n(waterfall.data() + (c * total) + (b * block_size),
                        block_size, block.data() + (c * block_size));
        }
        std::vector<float> dmt_block(fdmt_valid.get_plan().get_dmt_size(),
                                     0.0F);
        fdmt_valid.execute(block, dmt_block);
        for (size_t d = 0; d < ndms; ++d) {
            std::copy_n(dmt_block.data() + (d * block_size), block_size,
                        streamed.data() + (d * total) + (b * block_size));
        }
    }

    CHECK(streamed[(dm_idx * total) + toffset] ==
          Catch::Approx(static_cast<float>(nchans)));
}

TEST_CASE("FDMT valid-mode tree-history streaming parity with CPU in "
          "small-block regime (nsamps < dt_max)",
          "[fdmt_gpu][gpu][parity]") {

    const float f_min         = 1000.0F;
    const float f_max         = 1500.0F;
    const SizeType nchans     = 24;
    const float tsamp         = 0.001F;
    const IndexType dt_max    = 40;
    const IndexType dt_min    = 0;
    const SizeType block_size = 8; // block_size (8) < dt_max (40)
    const SizeType n_blocks   = 16;
    const auto total_nsamp    = block_size * n_blocks;

    std::vector<float> waterfall(nchans * total_nsamp);
    for (size_t i = 0; i < waterfall.size(); ++i) {
        waterfall[i] = static_cast<float>((i % 29) + 1);
    }

    FDMT fdmt_cpu(f_min, f_max, nchans, block_size, tsamp, dt_max, dt_min, 1,
                  true, "valid");
    FDMT fdmt_cuda(f_min, f_max, nchans, block_size, tsamp, dt_max, dt_min, 1,
                   true, "valid", test::gpu_exec());

    const auto& plan = fdmt_cpu.get_plan();
    const auto ndms  = plan.get_dmt_ndms();
    std::vector<float> block(nchans * block_size);
    std::vector<float> dmt_cpu_block(plan.get_dmt_size(), 0.0F);
    std::vector<float> dmt_cuda_block(plan.get_dmt_size(), 0.0F);

    for (SizeType b = 0; b < n_blocks; ++b) {
        for (SizeType c = 0; c < nchans; ++c) {
            std::copy_n(waterfall.data() + (c * total_nsamp) + (b * block_size),
                        block_size, block.data() + (c * block_size));
        }
        fdmt_cpu.execute(block, dmt_cpu_block);
        fdmt_cuda.execute(block, dmt_cuda_block);
        test::require_approx(dmt_cuda_block, dmt_cpu_block, plan.get_dmt_size(),
                             1e-3);
    }
}

TEST_CASE("FDMT FDMT nbeams>1 multi-beam execution parity with single-beam",
          "[fdmt_gpu][gpu][parity]") {

    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const SizeType nchans  = 32;
    const SizeType nsamps  = 64;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 16;
    const IndexType dt_min = 0;
    const SizeType nbeams  = 3;

    std::vector<float> multi_wf(nbeams * nchans * nsamps);
    for (size_t b = 0; b < nbeams; ++b) {
        for (size_t i = 0; i < nchans * nsamps; ++i) {
            multi_wf[(b * nchans * nsamps) + i] =
                static_cast<float>((i % 17) + (b + 1) * 3);
        }
    }

    FDMT fdmt_multi(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1,
                    true, "full", test::gpu_exec(), nbeams);
    CHECK(fdmt_multi.get_nbeams() == nbeams);

    // Output beams are dmt_size apart (compact output).
    const auto buf_size = fdmt_multi.get_plan().get_dmt_size();
    std::vector<float> multi_dmt(nbeams * buf_size, 0.0F);
    fdmt_multi.execute(multi_wf, multi_dmt);

    FDMT fdmt_single(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1,
                     true, "full", test::gpu_exec(), 1);
    std::vector<float> single_wf(nchans * nsamps);
    std::vector<float> single_dmt(buf_size, 0.0F);

    const auto dmt_size = fdmt_multi.get_plan().get_dmt_size();
    for (size_t b = 0; b < nbeams; ++b) {
        std::copy_n(multi_wf.data() + (b * nchans * nsamps), nchans * nsamps,
                    single_wf.data());
        std::fill(single_dmt.begin(), single_dmt.end(), 0.0F);
        fdmt_single.execute(single_wf, single_dmt);

        test::require_approx(
            std::vector<float>(
                multi_dmt.begin() + static_cast<std::ptrdiff_t>(b * buf_size),
                multi_dmt.begin() +
                    static_cast<std::ptrdiff_t>(b * buf_size + dmt_size)),
            test::prefix(single_dmt, dmt_size), 1e-3);
    }
}

TEST_CASE("FDMT sparse and custom dt_grid parity with CPU",
          "[fdmt_gpu][gpu][parity]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 32;
    const SizeType nsamps = 128;
    const float tsamp     = 0.001F;
    auto waterfall        = test::sequential_waterfall(nchans, nsamps, 29, 1);

    SECTION("dt_min and dt_step") {
        FDMT fdmt_cpu(f_min, f_max, nchans, nsamps, tsamp, 32, 4, 4, false,
                      "full");
        FDMT fdmt_cuda(f_min, f_max, nchans, nsamps, tsamp, 32, 4, 4, false,
                       "full", test::gpu_exec());
        const auto n = fdmt_cpu.get_plan().get_dmt_size();
        std::vector<float> dmt_cpu(n, 0.0F);
        std::vector<float> dmt_cuda(n, 0.0F);
        fdmt_cpu.execute(waterfall, dmt_cpu);
        fdmt_cuda.execute(waterfall, dmt_cuda);
        test::require_approx(dmt_cuda, dmt_cpu,
                             fdmt_cpu.get_plan().get_dmt_size());
        REQUIRE_THAT(
            fdmt_cuda.get_plan().get_dt_grid_final(),
            Catch::Matchers::Equals(fdmt_cpu.get_plan().get_dt_grid_final()));
    }

    SECTION("custom dt_grid") {
        const std::vector<IndexType> dts = {4, 8, 12, 16};
        FDMT fdmt_cpu(f_min, f_max, nchans, nsamps, tsamp, dts, false, "full");
        FDMT fdmt_cuda(f_min, f_max, nchans, nsamps, tsamp, dts, false, "full",
                       test::gpu_exec());
        const auto n = fdmt_cpu.get_plan().get_dmt_size();
        std::vector<float> dmt_cpu(n, 0.0F);
        std::vector<float> dmt_cuda(n, 0.0F);
        fdmt_cpu.execute(waterfall, dmt_cpu);
        fdmt_cuda.execute(waterfall, dmt_cuda);
        test::require_approx(dmt_cuda, dmt_cpu,
                             fdmt_cpu.get_plan().get_dmt_size());
    }
}

TEST_CASE(
    "FDMT (gpu) save_history/load_history multiplexes independent streams",
    "[fdmt_gpu][gpu]") {
    const float f_min         = 1000.0F;
    const float f_max         = 1500.0F;
    const SizeType nchans     = 16;
    const float tsamp         = 0.001F;
    const IndexType dt_max    = 8;
    const IndexType dt_min    = -8;
    const SizeType block_size = 32;
    const SizeType n_blocks   = 3;
    const SizeType n_streams  = 2;

    std::vector<std::vector<float>> stream_data(n_streams);
    std::vector<std::vector<float>> expected(n_streams);
    for (SizeType s = 0; s < n_streams; ++s) {
        stream_data[s] = test::sequential_waterfall(
            nchans, block_size * n_blocks, 23, 1 + s);
        FDMT dedicated(f_min, f_max, nchans, block_size, tsamp, dt_max, dt_min,
                       1, false, "valid", test::gpu_exec());
        expected[s].assign(dedicated.get_plan().get_dmt_size() * n_blocks,
                           0.0F);
        for (SizeType b = 0; b < n_blocks; ++b) {
            std::span<const float> block(stream_data[s].data() +
                                             (b * nchans * block_size),
                                         nchans * block_size);
            std::span<float> out(expected[s].data() +
                                     (b * dedicated.get_plan().get_dmt_size()),
                                 dedicated.get_plan().get_dmt_size());
            dedicated.execute(block, out);
        }
    }

    FDMT shared(f_min, f_max, nchans, block_size, tsamp, dt_max, dt_min, 1,
                false, "valid", test::gpu_exec());
    const auto hist_size = shared.history_state_size();
    REQUIRE(hist_size > 0);
    // Every stream starts from a cold history (saved with its header).
    std::vector<float> cold(hist_size);
    shared.save_history(cold);
    std::vector<thrust::device_vector<float>> histories(
        n_streams, thrust::device_vector<float>(cold.begin(), cold.end()));
    const auto buf_size = shared.get_plan().get_dmt_size();
    std::vector<std::vector<float>> actual(
        n_streams, std::vector<float>(buf_size * n_blocks, 0.0F));

    for (SizeType b = 0; b < n_blocks; ++b) {
        for (SizeType s = 0; s < n_streams; ++s) {
            shared.load_history(DeviceSpan<const float>(
                thrust::raw_pointer_cast(histories[s].data()), hist_size));
            std::span<const float> block(stream_data[s].data() +
                                             (b * nchans * block_size),
                                         nchans * block_size);
            std::span<float> out(actual[s].data() + (b * buf_size), buf_size);
            shared.execute(block, out);
            shared.save_history(DeviceSpan<float>(
                thrust::raw_pointer_cast(histories[s].data()), hist_size));
        }
    }
    for (SizeType s = 0; s < n_streams; ++s) {
        test::require_approx(actual[s], expected[s], 1e-3);
    }
}

TEST_CASE("FDMT device load_history checks the history header",
          "[fdmt_gpu][gpu][history]") {
    // The device overload copies the header to the host to check it before
    // anything is replaced.
    const auto make = [](bool smearing) {
        return FDMT(1000.0F, 1500.0F, 32, 128, 0.001F, 40, 0, 1, smearing,
                    "valid", test::gpu_exec());
    };
    FDMT a = make(true);
    FDMT b = make(false);
    REQUIRE(a.history_state_size() == b.history_state_size());
    const auto size = a.history_state_size();
    const auto wf   = test::sequential_waterfall(32, 128, 11, 1);
    std::vector<float> out(a.get_plan().get_dmt_size());
    a.execute(wf, out);
    thrust::device_vector<float> hist(size);
    const DeviceSpan<float> hist_out(thrust::raw_pointer_cast(hist.data()),
                                     size);
    const DeviceSpan<const float> hist_in(thrust::raw_pointer_cast(hist.data()),
                                          size);
    a.save_history(hist_out);
    cudaDeviceSynchronize();
    std::vector<float> host(size);
    thrust::copy(hist.begin(), hist.end(), host.begin());
    std::vector<float> host_saved(size);
    a.save_history(host_saved);
    REQUIRE(host == host_saved);
    REQUIRE_THROWS_WITH(
        b.load_history(hist_in),
        Catch::Matchers::ContainsSubstring("different configuration"));
    thrust::device_vector<float> zeros(size, 0.0F);
    REQUIRE_THROWS_WITH(a.load_history(DeviceSpan<const float>(
                            thrust::raw_pointer_cast(zeros.data()), size)),
                        Catch::Matchers::ContainsSubstring("reset_history()"));
    REQUIRE_NOTHROW(make(true).load_history(hist_in));
}

TEST_CASE("FDMT device load_history updates input width record",
          "[fdmt_gpu][gpu][history]") {
    const SizeType nchans  = 32;
    const SizeType nsamps  = 256;
    const IndexType dt_max = 64;
    const float bound      = (0.5F * static_cast<float>(nchans)) + 1.0F;
    const plans::FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 0.001F, dt_max,
                               0, 1, "valid");
    const SizeType dsz = plan.get_dmt_size();

    for (const SizeType fuse : {SizeType{0}, dmt::algorithms::kFDMTAutoFuse}) {
        DYNAMIC_SECTION("fuse=" << fuse) {
            FDMT eng_a(plan, true, test::gpu_exec(), 1, fuse, true);
            FDMT eng_dev(plan, true, test::gpu_exec(), 1, fuse, true);
            FDMT eng_host(plan, true, test::gpu_exec(), 1, fuse, true);
            FDMT eng_ref(plan, true, test::gpu_exec(), 1, 0, false);

            const std::vector<float> wf_f(nchans * nsamps, 1000.0F);
            const std::vector<uint8_t> wf_u8(nchans * nsamps, 0);
            const std::vector<float> wf_f0(nchans * nsamps, 0.0F);
            std::vector<float> out_a(dsz), out_dev(dsz), out_host(dsz),
                out_ref(dsz);

            eng_a.execute(wf_f, out_a);
            eng_ref.execute(wf_f, out_ref);

            const auto hsize = eng_a.history_state_size();
            thrust::device_vector<float> d_hist(hsize);
            eng_a.save_history(DeviceSpan<float>(
                thrust::raw_pointer_cast(d_hist.data()), hsize));
            cudaDeviceSynchronize();
            std::vector<float> h_hist(hsize);
            eng_a.save_history(std::span<float>(h_hist));

            eng_dev.load_history(DeviceSpan<const float>(
                thrust::raw_pointer_cast(d_hist.data()), hsize));
            eng_host.load_history(std::span<const float>(h_hist));
            cudaDeviceSynchronize();

            eng_dev.execute(std::span<const uint8_t>(wf_u8), 8, out_dev);
            eng_host.execute(std::span<const uint8_t>(wf_u8), 8, out_host);
            eng_ref.execute(wf_f0, out_ref);

            REQUIRE_THAT(out_dev, Catch::Matchers::Equals(out_host));
            for (SizeType i = 0; i < dsz; ++i) {
                INFO("i=" << i << " got=" << out_dev[i]
                          << " ref=" << out_ref[i]);
                REQUIRE(std::abs(out_dev[i] - out_ref[i]) <= bound);
            }

            // Used-engine case: float block, several 8-bit blocks, then device
            // load of a 4-bit stream; after dt_max + dt0_max + window samples
            // output must be bit-identical to the uninterrupted 4-bit stream.
            FDMT used(plan, true, test::gpu_exec(), 1, fuse, true);
            FDMT src4(plan, true, test::gpu_exec(), 1, fuse, true);
            FDMT ref4(plan, true, test::gpu_exec(), 1, fuse, true);
            used.execute(wf_f, out_a);
            for (int k = 0; k < 4; ++k) {
                used.execute(std::span<const uint8_t>(wf_u8), 8, out_a);
            }
            const auto wf4_0 = test::random_packed(nchans, nsamps, 4, 41);
            src4.execute(std::span<const uint8_t>(wf4_0.packed), 4, out_a);
            ref4.execute(std::span<const uint8_t>(wf4_0.packed), 4, out_ref);
            src4.save_history(DeviceSpan<float>(
                thrust::raw_pointer_cast(d_hist.data()), hsize));
            used.load_history(DeviceSpan<const float>(
                thrust::raw_pointer_cast(d_hist.data()), hsize));
            cudaDeviceSynchronize();
            for (int blk = 1; blk <= 3; ++blk) {
                const auto wf4 =
                    test::random_packed(nchans, nsamps, 4, 41 + blk);
                used.execute(std::span<const uint8_t>(wf4.packed), 4, out_dev);
                ref4.execute(std::span<const uint8_t>(wf4.packed), 4, out_ref);
                if (blk >= 2) {
                    REQUIRE_THAT(out_dev, Catch::Matchers::Equals(out_ref));
                }
            }
        }
    }
}

TEST_CASE("FDMT nbeams>1 valid-mode streaming keeps per-beam history isolated",
          "[fdmt_gpu][gpu]") {
    const float f_min         = 1000.0F;
    const float f_max         = 1500.0F;
    const SizeType nchans     = 8;
    const float tsamp         = 0.001F;
    const IndexType dt_max    = 8;
    const IndexType dt_min    = -8;
    const SizeType nbeams     = 2;
    const SizeType block_size = 4;
    const SizeType n_blocks   = 4;
    const auto total_nsamp    = block_size * n_blocks;

    std::vector<float> waterfall_multi(nbeams * nchans * total_nsamp);
    for (SizeType b = 0; b < nbeams; ++b) {
        for (SizeType i = 0; i < nchans * total_nsamp; ++i) {
            waterfall_multi[(b * nchans * total_nsamp) + i] =
                static_cast<float>(((i + (b * 11)) % 23) + 1);
        }
    }

    FDMT fdmt_multi(f_min, f_max, nchans, block_size, tsamp, dt_max, dt_min, 1,
                    true, "valid", test::gpu_exec(), nbeams);
    // Output beams are dmt_size apart (compact output).
    const auto buffer_size = fdmt_multi.get_plan().get_dmt_size();

    std::vector<FDMT> fdmt_singles;
    fdmt_singles.reserve(nbeams);
    for (SizeType b = 0; b < nbeams; ++b) {
        fdmt_singles.emplace_back(f_min, f_max, nchans, block_size, tsamp,
                                  dt_max, dt_min, 1, true, "valid",
                                  test::gpu_exec(), 1);
    }

    for (SizeType blk = 0; blk < n_blocks; ++blk) {
        std::vector<float> block_multi(nbeams * nchans * block_size);
        for (SizeType b = 0; b < nbeams; ++b) {
            for (SizeType c = 0; c < nchans; ++c) {
                std::copy_n(waterfall_multi.data() +
                                (b * nchans * total_nsamp) + (c * total_nsamp) +
                                (blk * block_size),
                            block_size,
                            block_multi.data() + (b * nchans * block_size) +
                                (c * block_size));
            }
        }
        std::vector<float> dmt_multi(nbeams * buffer_size, 0.0F);
        fdmt_multi.execute(block_multi, dmt_multi);

        for (SizeType b = 0; b < nbeams; ++b) {
            std::vector<float> block_single(nchans * block_size);
            for (SizeType c = 0; c < nchans; ++c) {
                std::copy_n(waterfall_multi.data() +
                                (b * nchans * total_nsamp) + (c * total_nsamp) +
                                (blk * block_size),
                            block_size, block_single.data() + (c * block_size));
            }
            std::vector<float> dmt_single(buffer_size, 0.0F);
            fdmt_singles[b].execute(block_single, dmt_single);
            test::require_approx(
                std::vector<float>(
                    dmt_multi.begin() +
                        static_cast<std::ptrdiff_t>(b * buffer_size),
                    dmt_multi.begin() +
                        static_cast<std::ptrdiff_t>((b + 1) * buffer_size)),
                dmt_single, 1e-3);
        }
    }
}

TEST_CASE("FDMT (gpu) chunked execution matches whole blocks",
          "[fdmt_gpu][gpu][chunk]") {
    // Chunked execution (chunk_nsamps, mode "valid"): a block of nsamps runs
    // as chunks through the engine's own state (remainder chunks included),
    // which must give exactly the whole-block output over several streamed
    // blocks, for float and packed input -- and the CPU engine's output.
    // Integer-valued input keeps every sum exact (as in the parity tests), so
    // GPU vs CPU is bit-exact too.
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const SizeType nchans  = 64;
    const SizeType nsamps  = 1000;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 300; // delays longer than the chunks
    const IndexType dt_min = 0;
    const SizeType nbeams  = 2;
    const auto make        = [&](Exec exec, SizeType fuse, SizeType chunk) {
        return FDMT(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1,
                    true, "valid", exec, nbeams, fuse, true, chunk);
    };
    // nbits 0: float input; else packed rows of `nbits`.
    const auto run = [&](FDMT& fdmt, const std::vector<uint32_t>& ints,
                         SizeType nbits) {
        std::vector<float> dmt(nbeams * fdmt.get_plan().get_dmt_size(), -9.0F);
        if (nbits == 0) {
            const std::vector<float> wf(ints.begin(), ints.end());
            fdmt.execute(std::span<const float>(wf), std::span<float>(dmt));
            return dmt;
        }
        REQUIRE(nbits == 2);
        const auto packed =
            test::pack_rows(ints, nbeams * nchans, nsamps, nbits);
        fdmt.execute(std::span<const uint8_t>(packed), nbits,
                     std::span<float>(dmt));
        return dmt;
    };

    for (const SizeType nbits : {SizeType{0}, SizeType{2}}) {
        for (const SizeType chunk : {SizeType{64}, SizeType{128}}) {
            for (const SizeType fuse : {SizeType{0}, kFDMTAutoFuse}) {
                DYNAMIC_SECTION("nbits=" << nbits << " chunk=" << chunk
                                         << " fuse=" << fuse) {
                    auto whole   = make(test::gpu_exec(), fuse, nsamps);
                    auto chunked = make(test::gpu_exec(), fuse, chunk);
                    auto cpu     = make(Exec::cpu(), fuse, nsamps);
                    REQUIRE(whole.get_chunk_nsamps() == nsamps);
                    REQUIRE(chunked.get_chunk_nsamps() == chunk);
                    const uint32_t max_val = nbits == 0 ? 7U : 3U;
                    std::mt19937 gen(31 + static_cast<unsigned>(chunk + fuse));
                    std::uniform_int_distribution<uint32_t> dis(0, max_val);
                    for (unsigned blk = 0; blk < 3; ++blk) {
                        std::vector<uint32_t> ints(nbeams * nchans * nsamps);
                        for (auto& v : ints) {
                            v = dis(gen);
                        }
                        INFO("block " << blk);
                        const auto got      = run(chunked, ints, nbits);
                        const auto expected = run(whole, ints, nbits);
                        REQUIRE_THAT(got, Catch::Matchers::Equals(expected));
                        test::require_exact(got, run(cpu, ints, nbits),
                                            nbeams *
                                                cpu.get_plan().get_dmt_size());
                    }
                    // Same stream state, in the saved (FIFO) layout.
                    std::vector<float> h_whole(whole.history_state_size());
                    std::vector<float> h_chunked(chunked.history_state_size());
                    whole.save_history(std::span<float>(h_whole));
                    chunked.save_history(std::span<float>(h_chunked));
                    REQUIRE_THAT(h_chunked, Catch::Matchers::Equals(h_whole));
                }
            }
        }
    }

    // The stepper runs whole blocks only.
    auto chunked = make(test::gpu_exec(), 0, 128);
    const std::vector<float> wf(nbeams * nchans * nsamps, 1.0F);
    std::vector<float> dmt(nbeams * chunked.get_plan().get_dmt_size());
    REQUIRE_THROWS_AS(
        chunked.reset(std::span<const float>(wf), std::span<float>(dmt)),
        std::logic_error);
}

TEST_CASE("FDMT (gpu) multi-stream device execute, stepper and history",
          "[fdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto exec       = test::gpu_exec();
    const Device dev      = {.backend = exec.backend, .id = exec.device};
    const SizeType nchans = 32;
    const SizeType nsamps = 256;
    const IndexType dt    = 32;
    const plans::FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 0.001F, dt);

    cudaStream_t s_a = nullptr;
    cudaStream_t s_b = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&s_a, cudaStreamNonBlocking) ==
            cudaSuccess);
    REQUIRE(cudaStreamCreateWithFlags(&s_b, cudaStreamNonBlocking) ==
            cudaSuccess);

    constexpr SizeType kBlocks = 4;
    std::mt19937 gen(20261208);
    std::uniform_int_distribution<int> dis(0, 7);
    std::vector<std::vector<float>> h_in(kBlocks,
                                         std::vector<float>(nchans * nsamps));
    std::vector<thrust::device_vector<float>> d_in(kBlocks);
    for (SizeType b = 0; b < kBlocks; ++b) {
        for (float& v : h_in[b]) {
            v = static_cast<float>(dis(gen));
        }
        d_in[b].assign(h_in[b].begin(), h_in[b].end());
    }
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    const SizeType out_n = plan.get_dmt_size();
    std::vector<std::vector<float>> ref_out(kBlocks, std::vector<float>(out_n));
    {
        FDMT ref(plan, true, exec, 1);
        for (SizeType b = 0; b < kBlocks; ++b) {
            ref.execute(std::span<const float>(h_in[b]),
                        std::span<float>(ref_out[b]));
        }
    }

    // Alternating non-blocking streams without host sync between blocks.
    {
        FDMT eng(plan, true, exec, 1);
        std::vector<thrust::device_vector<float>> d_out(kBlocks);
        for (SizeType b = 0; b < kBlocks; ++b) {
            d_out[b].resize(out_n);
            const Stream st{(b % 2 == 0) ? s_a : s_b};
            eng.execute(
                DeviceSpan<const float>(
                    thrust::raw_pointer_cast(d_in[b].data()), d_in[b].size(),
                    dev),
                DeviceSpan<float>(thrust::raw_pointer_cast(d_out[b].data()),
                                  d_out[b].size(), dev),
                st);
        }
        REQUIRE(cudaStreamSynchronize(s_a) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(s_b) == cudaSuccess);
        for (SizeType b = 0; b < kBlocks; ++b) {
            std::vector<float> got(out_n);
            thrust::copy(d_out[b].begin(), d_out[b].end(), got.begin());
            REQUIRE_THAT(got, Catch::Matchers::Equals(ref_out[b]));
        }
        // Engine-owned non-blocking reset_history() leaves state cleanly cold.
        eng.reset_history();
        thrust::device_vector<float> d_cold(out_n);
        eng.execute(
            DeviceSpan<const float>(thrust::raw_pointer_cast(d_in[0].data()),
                                    d_in[0].size(), dev),
            DeviceSpan<float>(thrust::raw_pointer_cast(d_cold.data()),
                              d_cold.size(), dev),
            Stream{s_b});
        REQUIRE(cudaStreamSynchronize(s_b) == cudaSuccess);
        std::vector<float> got_cold(out_n);
        thrust::copy(d_cold.begin(), d_cold.end(), got_cold.begin());
        REQUIRE_THAT(got_cold, Catch::Matchers::Equals(ref_out[0]));
    }

    // Multi-stream stepper + save_history / load_history across streams.
    {
        FDMT eng(plan, true, exec, 1, kFDMTAutoFuse, true, nsamps);
        FDMT copy_eng(plan, true, exec, 1, kFDMTAutoFuse, true, nsamps);
        thrust::device_vector<float> d_out0(out_n);
        thrust::device_vector<float> d_out1(out_n);
        thrust::device_vector<float> d_hist(eng.history_state_size());

        eng.reset(
            DeviceSpan<const float>(thrust::raw_pointer_cast(d_in[0].data()),
                                    d_in[0].size(), dev),
            DeviceSpan<float>(thrust::raw_pointer_cast(d_out0.data()),
                              d_out0.size(), dev),
            Stream{s_a});
        eng.advance(1, Stream{s_b});
        eng.advance(2, Stream{s_a});
        eng.finalize(Stream{s_b});
        eng.save_history(
            DeviceSpan<float>(thrust::raw_pointer_cast(d_hist.data()),
                              d_hist.size(), dev),
            Stream{s_a});
        // Order copy_eng's load on s_b after eng's save on s_a via stream_wait.
        stream_wait(exec.backend, exec.device, Stream{s_b}, Stream{s_a});
        copy_eng.load_history(
            DeviceSpan<const float>(thrust::raw_pointer_cast(d_hist.data()),
                                    d_hist.size(), dev),
            Stream{s_b});
        copy_eng.execute(
            DeviceSpan<const float>(thrust::raw_pointer_cast(d_in[1].data()),
                                    d_in[1].size(), dev),
            DeviceSpan<float>(thrust::raw_pointer_cast(d_out1.data()),
                              d_out1.size(), dev),
            Stream{s_a});
        REQUIRE(cudaStreamSynchronize(s_a) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(s_b) == cudaSuccess);

        std::vector<float> got0(out_n);
        std::vector<float> got1(out_n);
        thrust::copy(d_out0.begin(), d_out0.end(), got0.begin());
        thrust::copy(d_out1.begin(), d_out1.end(), got1.begin());
        REQUIRE_THAT(got0, Catch::Matchers::Equals(ref_out[0]));
        REQUIRE_THAT(got1, Catch::Matchers::Equals(ref_out[1]));
    }

    REQUIRE(cudaStreamDestroy(s_a) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(s_b) == cudaSuccess);
}

TEST_CASE("FDMT GPU direct levels match tree on DC-offset and integer floats",
          "[fdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto exec         = test::gpu_exec();
    const float f_min       = 1200.0F;
    const float f_max       = 1600.0F;
    const SizeType nchans   = 256;
    const SizeType nsamps   = 4096;
    const float tsamp       = 64e-6F;
    const IndexType dt_max  = 256;
    const SizeType wf_elems = nchans * nsamps;

    std::mt19937 gen(20261208U);
    std::normal_distribution<float> norm(128.0F, 1.0F);
    std::vector<float> wf_dc(wf_elems);
    for (auto& v : wf_dc) {
        v = norm(gen);
    }
    std::uniform_int_distribution<uint32_t> u16(0U, 65535U);
    std::vector<float> wf_i16(wf_elems);
    for (auto& v : wf_i16) {
        v = static_cast<float>(u16(gen));
    }

    for (const bool smear : {false, true}) {
        CAPTURE(smear);
        const plans::FDMTPlan plan(f_min, f_max, nchans, nsamps, tsamp, dt_max);
        FDMT tree(plan, smear, exec, 1, /*fuse_levels=*/0);
        FDMT direct(plan, smear, exec, 1, kFDMTAutoFuse);
        const SizeType out_n = plan.get_dmt_size();
        std::vector<float> o_tree(out_n);
        std::vector<float> o_dir(out_n);

        // 1) noise + 128 DC offset: must stay within float32 association error
        // (formerly ~0.46 row-sigma with float32 running sums).
        tree.execute(wf_dc, o_tree);
        direct.execute(wf_dc, o_dir);
        float max_dc_err = 0.0F;
        for (SizeType i = 0; i < out_n; ++i) {
            max_dc_err = std::max(max_dc_err, std::abs(o_tree[i] - o_dir[i]));
        }
        CHECK(max_dc_err < 0.05F);

        // 2) float-held 16-bit integers: bit-exact without box smearing and
        // within a few float32 ULPs at ~1e7 scale with box smearing.
        tree.reset_history();
        direct.reset_history();
        tree.execute(wf_i16, o_tree);
        direct.execute(wf_i16, o_dir);
        float max_i16_err = 0.0F;
        for (SizeType i = 0; i < out_n; ++i) {
            max_i16_err = std::max(max_i16_err, std::abs(o_tree[i] - o_dir[i]));
        }
        if (!smear) {
            CHECK(max_i16_err == 0.0F);
        } else {
            CHECK(max_i16_err <= 4.0F);
        }
    }
}

TEST_CASE("FDMT GPU save_history rejects unfinished stepper block",
          "[fdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto exec = test::gpu_exec();
    const plans::FDMTPlan plan(1000.0F, 1500.0F, 32, 256, 0.001F, 32);
    FDMT eng(plan, true, exec, 1, kFDMTAutoFuse, true, 256);
    const std::vector<float> wf(32 * 256, 1.0F);
    std::vector<float> dmt(plan.get_dmt_size(), 0.0F);
    std::vector<float> hist(eng.history_state_size(), 0.0F);
    thrust::device_vector<float> d_hist(eng.history_state_size(), 0.0F);

    eng.reset(wf, dmt);
    eng.advance(1);
    REQUIRE_FALSE(eng.is_finished());
    const Device dev{exec.backend, exec.device};
    CHECK_THROWS_AS(eng.save_history(hist), std::logic_error);
    CHECK_THROWS_AS(
        eng.save_history(DeviceSpan<float>(
            thrust::raw_pointer_cast(d_hist.data()), d_hist.size(), dev)),
        std::logic_error);
    eng.finalize();
    CHECK_NOTHROW(eng.save_history(hist));
}

} // namespace dmt
