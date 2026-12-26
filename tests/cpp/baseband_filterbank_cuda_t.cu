#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <thrust/device_vector.h>

#include "dmt/algorithms/baseband_filterbank.hpp"
#include "dmt/utils/simulate.hpp"

#include "baseband_filterbank_behaviour.hpp"
#include "test_gpu_compat.cuh"
#include "test_helpers.hpp"

namespace dmt {

using algorithms::BasebandFilterbank;
using test::filterbank::require_close;

namespace {

void check_gpu_matches_cpu(const BasebandFilterbankConfig& cfg,
                           const std::vector<ComplexType>& voltages,
                           double rel = 1.0E-5) {
    const BasebandFilterbank cpu(cfg, Exec::cpu(1));
    const BasebandFilterbank gpu(cfg, test::gpu_exec());

    std::vector<float> cpu_out(cpu.get_output_size());
    std::vector<float> gpu_out(gpu.get_output_size());

    if (cfg.format.nbits == 32) {
        const auto bytes = utils::pack_baseband(
            voltages, cfg.nsub, cfg.block_nsamps, cfg.format, 1.0F);
        std::vector<ComplexType> cpx(bytes.size() / sizeof(ComplexType));
        std::memcpy(cpx.data(), bytes.data(), bytes.size());
        cpu.execute<ComplexType>(cpx, cpu_out);
        gpu.execute<ComplexType>(cpx, gpu_out);
    } else if (cfg.subband_groups.size() > 1) {
        std::vector<std::vector<uint8_t>> gbufs;
        SizeType off = 0;
        for (const SizeType cnt : cfg.subband_groups) {
            gbufs.push_back(utils::pack_baseband(voltages, cfg.nsub,
                                                 cfg.block_nsamps, cfg.format,
                                                 1.0F, off, cnt));
            off += cnt;
        }
        std::vector<std::span<const uint8_t>> spans;
        spans.reserve(gbufs.size());
        for (const auto& b : gbufs) {
            spans.emplace_back(b);
        }
        cpu.execute<uint8_t>(spans, cpu_out);
        gpu.execute<uint8_t>(spans, gpu_out);
    } else {
        const auto bytes = utils::pack_baseband(
            voltages, cfg.nsub, cfg.block_nsamps, cfg.format, 1.0F);
        cpu.execute<uint8_t>(bytes, cpu_out);
        gpu.execute<uint8_t>(bytes, gpu_out);
    }
    require_close(gpu_out, cpu_out, rel);
}

/// The chunked cuFFT path holds a scratch spectrum; the fused kernels none.
bool uses_cufft(const BasebandFilterbankConfig& cfg) {
    return BasebandFilterbank::estimate_memory(cfg, test::gpu_exec())
               .workspace >= (SizeType{32} << 20);
}

} // namespace

TEST_CASE("BasebandFilterbank GPU behaviour", "[baseband_filterbank][gpu]") {
    test::filterbank::run_shared_behaviour(test::gpu_exec());
}

TEST_CASE("BasebandFilterbank GPU matches CPU across formats and regimes",
          "[baseband_filterbank][gpu]") {
    SECTION("formats, orders, per_pol, non-power-of-two n_v and groups") {
        constexpr SizeType kNsub   = 6;
        constexpr SizeType kNsamps = 300;
        const auto v = utils::simulate_baseband(1400.0F, 4.0F, kNsub, kNsamps,
                                                {}, 8.0F, 31, 1);

        const std::array<BasebandFormat, 6> formats = {{
            {.order          = "FTPRI",
             .nbits          = 8,
             .is_signed      = true,
             .descending     = true,
             .lower_sideband = true},
            {.order = "FTPRI", .nbits = 8, .is_signed = false},
            {.order = "TFPRI", .nbits = 8, .is_signed = true},
            {.order     = "PRITF",
             .nbits     = 4,
             .is_signed = true,
             .msb_first = false},
            {.order = "FTPRI", .nbits = 2, .msb_first = true},
            {.order = "FTPRI", .nbits = 32, .descending = true},
        }};

        for (const auto& fmt : formats) {
            for (const bool per_pol : {false, true}) {
                BasebandFilterbankConfig cfg{
                    .f_center       = 1400.0F,
                    .bw_sub         = 4.0F,
                    .nsub           = kNsub,
                    .block_nsamps   = kNsamps,
                    .n_v            = 20, // non-power-of-two
                    .tscrunch       = 5,
                    .per_pol        = per_pol,
                    .format         = fmt,
                    .subband_groups = fmt.nbits == 32
                                          ? std::vector<SizeType>{}
                                          : std::vector<SizeType>{2, 4}};
                check_gpu_matches_cpu(cfg, v, 1.0E-5);
            }
        }
    }

    SECTION("subband chunks with a remainder") {
        // n_v = 3840 (not a power of two: cuFFT) -> max_frames 1092; 300
        // frames -> chunks of 1092 / 300 = 3 subbands, so nsub 4 runs 3 + 1
        // (groups {1, 3}).
        constexpr SizeType kNsub   = 4;
        constexpr SizeType kNv     = 3840;
        constexpr SizeType kNsamps = kNv + (299 * (kNv / 2));
        const auto v = utils::simulate_baseband(1400.0F, 4.0F, kNsub, kNsamps,
                                                {}, 6.0F, 59, 1);
        for (const bool per_pol : {false, true}) {
            const BasebandFilterbankConfig cfg{.f_center     = 1400.0F,
                                               .bw_sub       = 4.0F,
                                               .nsub         = kNsub,
                                               .block_nsamps = kNsamps,
                                               .n_v          = kNv,
                                               .tscrunch     = 1,
                                               .per_pol      = per_pol,
                                               .format       = BasebandFormat{},
                                               .subband_groups = {1, 3}};
            CHECK(uses_cufft(cfg));
            check_gpu_matches_cpu(cfg, v, 1.0E-5);
        }
    }

    SECTION("row-chunking and frame-chunking regimes (>64 MiB scratch cap)") {
        // n_v = 3840 -> max_frames = 64 MiB / (2 * 3840 * 8) = 1092 frames;
        // 1200 frames need two chunks.
        constexpr SizeType kNsub   = 1;
        constexpr SizeType kNv     = 3840;
        constexpr SizeType kNsamps = kNv + (1199 * (kNv / 2));
        const auto v = utils::simulate_baseband(1400.0F, 4.0F, kNsub, kNsamps,
                                                {}, 6.0F, 53, 1);

        // Regime 2 (kRow): tscrunch=100 <= 1092 < frames_used=1200, 10 + 2
        // rows.
        BasebandFilterbankConfig cfg_row{.f_center     = 1400.0F,
                                         .bw_sub       = 4.0F,
                                         .nsub         = kNsub,
                                         .block_nsamps = kNsamps,
                                         .n_v          = kNv,
                                         .tscrunch     = 100,
                                         .per_pol      = true,
                                         .format       = BasebandFormat{}};
        CHECK(uses_cufft(cfg_row));
        check_gpu_matches_cpu(cfg_row, v, 1.0E-5);

        // Regime 3 (kFrame): tscrunch=0 (1200) > max_frames (1092); fewer
        // than 4096 cells take the wide detect kernel.
        auto cfg_frame     = cfg_row;
        cfg_frame.tscrunch = 0;
        cfg_frame.per_pol  = false;
        CHECK(uses_cufft(cfg_frame));
        check_gpu_matches_cpu(cfg_frame, v, 1.0E-5);

        // Memory stays bounded near 64 MiB scratch even for huge block.
        const auto est =
            BasebandFilterbank::estimate_memory(cfg_frame, test::gpu_exec());
        CHECK(est.workspace < (SizeType{128} << 20));
    }
}

TEST_CASE("BasebandFilterbank GPU device spans, streams and host staging",
          "[baseband_filterbank][gpu]") {
    BasebandFilterbankConfig cfg{.f_center     = 1400.0F,
                                 .bw_sub       = 4.0F,
                                 .nsub         = 6,
                                 .block_nsamps = 512,
                                 .n_v          = 32,
                                 .tscrunch     = 4,
                                 .per_pol      = true,
                                 .format = BasebandFormat{.descending = true},
                                 .subband_groups = {2, 4}};
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            cfg.block_nsamps, {}, 7.0F, 91, 1);
    const auto raw_g0 = utils::pack_baseband(v, cfg.nsub, cfg.block_nsamps,
                                             cfg.format, 1.0F, 0, 2);
    const auto raw_g1 = utils::pack_baseband(v, cfg.nsub, cfg.block_nsamps,
                                             cfg.format, 1.0F, 2, 4);

    const BasebandFilterbank cpu(cfg, Exec::cpu(1));
    std::vector<float> cpu_out(cpu.get_output_size());
    const std::array<std::span<const uint8_t>, 2> h_groups = {raw_g0, raw_g1};
    cpu.execute<uint8_t>(h_groups, cpu_out);

    const BasebandFilterbank gpu(cfg, test::gpu_exec());
    const auto mem_before = gpu.get_memory_usage();
    CHECK(mem_before.host_staging ==
          raw_g0.size() + raw_g1.size() +
              (gpu.get_output_size() * sizeof(float)));

    // Device-only execution allocates no host staging.
    const thrust::device_vector<uint8_t> d_g0(raw_g0.begin(), raw_g0.end());
    const thrust::device_vector<uint8_t> d_g1(raw_g1.begin(), raw_g1.end());
    thrust::device_vector<float> d_out1(gpu.get_output_size(), 0.0F);
    thrust::device_vector<float> d_out2(gpu.get_output_size(), 0.0F);

    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) ==
            cudaSuccess);
    REQUIRE(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) ==
            cudaSuccess);

    const Device dev{.backend = test::gpu_exec().backend, .id = gpu.device()};
    const std::array<DeviceSpan<const uint8_t>, 2> d_groups = {
        DeviceSpan<const uint8_t>{thrust::raw_pointer_cast(d_g0.data()),
                                  d_g0.size(), dev},
        DeviceSpan<const uint8_t>{thrust::raw_pointer_cast(d_g1.data()),
                                  d_g1.size(), dev}};
    const DeviceSpan<float> out_span1{thrust::raw_pointer_cast(d_out1.data()),
                                      d_out1.size(), dev};
    const DeviceSpan<float> out_span2{thrust::raw_pointer_cast(d_out2.data()),
                                      d_out2.size(), dev};

    // Back-to-back calls on two different non-blocking streams: engine fence
    // must keep shared scratch ordered with zero races.
    gpu.execute<uint8_t>(d_groups, out_span1, s1);
    gpu.execute<uint8_t>(d_groups, out_span2, s2);
    REQUIRE(cudaStreamSynchronize(s1) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s2) == cudaSuccess);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);

    std::vector<float> got1(gpu.get_output_size());
    std::vector<float> got2(gpu.get_output_size());
    thrust::copy(d_out1.begin(), d_out1.end(), got1.begin());
    thrust::copy(d_out2.begin(), d_out2.end(), got2.begin());
    require_close(got1, cpu_out, 1.0E-5);
    require_close(got2, cpu_out, 1.0E-5);

    // Still zero host staging allocated after device-only calls.
    const auto mem_after_dev = gpu.get_memory_usage();
    CHECK(mem_after_dev.workspace == mem_before.workspace);
    CHECK(mem_after_dev.host_staging == mem_before.host_staging);

    // First host call lazily allocates host_staging into workspace.
    std::vector<float> got_host(gpu.get_output_size());
    gpu.execute<uint8_t>(h_groups, got_host);
    require_close(got_host, cpu_out, 1.0E-5);
    const auto mem_after_host = gpu.get_memory_usage();
    CHECK(mem_after_host.host_staging == 0);
    CHECK(mem_after_host.workspace ==
          mem_before.workspace + mem_before.host_staging);

    // Wrong device rejected.
    const Device wrong_dev{.backend = dev.backend, .id = gpu.device() + 1};
    const DeviceSpan<float> bad_out{thrust::raw_pointer_cast(d_out1.data()),
                                    d_out1.size(), wrong_dev};
    CHECK_THROWS_AS(gpu.execute<uint8_t>(d_groups, bad_out),
                    std::invalid_argument);
}

} // namespace dmt
