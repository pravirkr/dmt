#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <thrust/device_vector.h>

#include "dmt/algorithms/baseband_dechirp.hpp"
#include "dmt/utils/simulate.hpp"

#include "baseband_dechirp_behaviour.hpp"
#include "test_gpu_compat.cuh"
#include "test_helpers.hpp"

namespace dmt {

using algorithms::BasebandDechirp;
using test::dechirp::require_close;

namespace {

void check_gpu_matches_cpu(const BasebandDechirpConfig& cfg,
                           const std::vector<ComplexType>& voltages,
                           double rel = 1.0E-5) {
    const BasebandDechirp cpu(cfg, Exec::cpu(1));
    const BasebandDechirp gpu(cfg, test::gpu_exec());

    std::vector<ComplexType> cpu_out(cpu.get_output_size());
    std::vector<ComplexType> gpu_out(gpu.get_output_size());

    if (cfg.format.nbits == 32) {
        const auto bytes = utils::pack_baseband(
            voltages, cfg.nsub, cpu.get_block_nsamps(), cfg.format, 1.0F);
        std::vector<ComplexType> cpx(bytes.size() / sizeof(ComplexType));
        std::memcpy(cpx.data(), bytes.data(), bytes.size());
        cpu.execute<ComplexType>(cpx, cpu_out);
        gpu.execute<ComplexType>(cpx, gpu_out);
    } else if (cfg.subband_groups.size() > 1) {
        std::vector<std::vector<uint8_t>> gbufs;
        SizeType off = 0;
        for (const SizeType cnt : cfg.subband_groups) {
            gbufs.push_back(utils::pack_baseband(voltages, cfg.nsub,
                                                 cpu.get_block_nsamps(),
                                                 cfg.format, 1.0F, off, cnt));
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
            voltages, cfg.nsub, cpu.get_block_nsamps(), cfg.format, 1.0F);
        cpu.execute<uint8_t>(bytes, cpu_out);
        gpu.execute<uint8_t>(bytes, gpu_out);
    }
    require_close(gpu_out, cpu_out, rel);
}

} // namespace

TEST_CASE("BasebandDechirp GPU behaviour", "[baseband_dechirp][gpu]") {
    test::dechirp::run_shared_behaviour(test::gpu_exec());
}

TEST_CASE("BasebandDechirp GPU matches CPU across formats and chunking",
          "[baseband_dechirp][gpu]") {
    constexpr float kFCenter   = 800.0F;
    constexpr float kBwSub     = 2.9296875F;
    constexpr SizeType kNsub   = 6;
    constexpr float kDmRef     = 25.0F;
    const SizeType block_samps = BasebandDechirp::required_block_nsamps(
        kFCenter, kBwSub, kNsub, kDmRef, 9000);
    const auto v = utils::simulate_baseband(kFCenter, kBwSub, kNsub,
                                            block_samps, {}, 6.0F, 37, 1);

    const std::array<BasebandFormat, 6> formats = {{
        {.order          = "FTPRI",
         .nbits          = 8,
         .is_signed      = true,
         .descending     = true,
         .lower_sideband = true},
        {.order = "FTPRI", .nbits = 8, .is_signed = false},
        {.order = "TFPRI", .nbits = 8, .is_signed = true},
        {.order = "PRITF", .nbits = 4, .is_signed = true, .msb_first = false},
        {.order = "FTPRI", .nbits = 2, .msb_first = true},
        {.order = "FTPRI", .nbits = 32, .descending = true},
    }};

    for (const auto& fmt : formats) {
        const BasebandDechirpConfig cfg{
            .f_center       = kFCenter,
            .bw_sub         = kBwSub,
            .nsub           = kNsub,
            .dm_ref         = kDmRef,
            .block_nsamps   = block_samps,
            .format         = fmt,
            .subband_groups = fmt.nbits == 32 ? std::vector<SizeType>{}
                                              : std::vector<SizeType>{2, 4}};
        check_gpu_matches_cpu(cfg, v, 1.0E-5);
    }
}

// Subband batches with a remainder: nbin 2^20 gives batches of
// 64 MiB / (2 nbin 8 B) = 4 subbands, so nsub 5 runs 4 + 1, over two FFT
// blocks; with groups {2, 3} the last batch starts inside the second group.
TEST_CASE("BasebandDechirp GPU matches CPU with a partial subband batch",
          "[baseband_dechirp][gpu]") {
    constexpr SizeType kNbin  = SizeType{1} << 20U;
    constexpr SizeType kNsub  = 5;
    constexpr SizeType kBlock = 2 * kNbin;
    const auto v =
        utils::simulate_baseband(1400.0F, 4.0F, kNsub, kBlock, {}, 6.0F, 71, 1);
    for (const auto& fmt :
         {BasebandFormat{.order = "FTPRI", .nbits = 8, .is_signed = true},
          BasebandFormat{.order     = "PRITF",
                         .nbits     = 4,
                         .is_signed = true,
                         .msb_first = false}}) {
        CAPTURE(fmt.nbits);
        const BasebandDechirpConfig cfg{.f_center       = 1400.0F,
                                        .bw_sub         = 4.0F,
                                        .nsub           = kNsub,
                                        .dm_ref         = 1.0F,
                                        .block_nsamps   = kBlock,
                                        .nbin           = kNbin,
                                        .format         = fmt,
                                        .subband_groups = {2, 3}};
        const BasebandDechirp probe(cfg, Exec::cpu(1));
        REQUIRE(probe.get_nbin() == kNbin);
        REQUIRE(probe.get_nfft() >= 2);
        check_gpu_matches_cpu(cfg, v, 1.0E-5);
    }
}

TEST_CASE("BasebandDechirp GPU device spans, streams and host staging",
          "[baseband_dechirp][gpu]") {
    constexpr float kFCenter   = 800.0F;
    constexpr float kBwSub     = 2.9296875F;
    constexpr SizeType kNsub   = 6;
    constexpr float kDmRef     = 20.0F;
    const SizeType block_samps = BasebandDechirp::required_block_nsamps(
        kFCenter, kBwSub, kNsub, kDmRef, 6000);
    const BasebandDechirpConfig cfg{
        .f_center     = kFCenter,
        .bw_sub       = kBwSub,
        .nsub         = kNsub,
        .dm_ref       = kDmRef,
        .block_nsamps = block_samps,
        .format = BasebandFormat{.descending = true, .lower_sideband = true},
        .subband_groups = {2, 4}};
    const auto v = utils::simulate_baseband(kFCenter, kBwSub, kNsub,
                                            block_samps, {}, 7.0F, 91, 1);
    const auto raw_g0 =
        utils::pack_baseband(v, kNsub, block_samps, cfg.format, 1.0F, 0, 2);
    const auto raw_g1 =
        utils::pack_baseband(v, kNsub, block_samps, cfg.format, 1.0F, 2, 4);

    const BasebandDechirp cpu(cfg, Exec::cpu(1));
    std::vector<ComplexType> cpu_out(cpu.get_output_size());
    const std::array<std::span<const uint8_t>, 2> h_groups = {raw_g0, raw_g1};
    cpu.execute<uint8_t>(h_groups, cpu_out);

    const BasebandDechirp gpu(cfg, test::gpu_exec());
    const auto mem_before = gpu.get_memory_usage();
    CHECK(mem_before.host_staging ==
          raw_g0.size() + raw_g1.size() +
              (gpu.get_output_size() * sizeof(ComplexType)));

    const thrust::device_vector<uint8_t> d_g0(raw_g0.begin(), raw_g0.end());
    const thrust::device_vector<uint8_t> d_g1(raw_g1.begin(), raw_g1.end());
    thrust::device_vector<ComplexType> d_out1(gpu.get_output_size());
    thrust::device_vector<ComplexType> d_out2(gpu.get_output_size());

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
    const DeviceSpan<ComplexType> out_span1{
        thrust::raw_pointer_cast(d_out1.data()), d_out1.size(), dev};
    const DeviceSpan<ComplexType> out_span2{
        thrust::raw_pointer_cast(d_out2.data()), d_out2.size(), dev};

    // Back-to-back calls on two different non-blocking streams: engine fence
    // must keep shared scratch ordered with zero races.
    gpu.execute<uint8_t>(d_groups, out_span1, s1);
    gpu.execute<uint8_t>(d_groups, out_span2, s2);
    REQUIRE(cudaStreamSynchronize(s1) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s2) == cudaSuccess);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);

    std::vector<ComplexType> got1(gpu.get_output_size());
    std::vector<ComplexType> got2(gpu.get_output_size());
    thrust::copy(d_out1.begin(), d_out1.end(), got1.begin());
    thrust::copy(d_out2.begin(), d_out2.end(), got2.begin());
    require_close(got1, cpu_out, 1.0E-5);
    require_close(got2, cpu_out, 1.0E-5);

    // Zero host staging allocated by device-only calls.
    const auto mem_after_dev = gpu.get_memory_usage();
    CHECK(mem_after_dev.workspace == mem_before.workspace);
    CHECK(mem_after_dev.host_staging == mem_before.host_staging);

    // First host call lazily allocates host_staging into workspace.
    std::vector<ComplexType> got_host(gpu.get_output_size());
    gpu.execute<uint8_t>(h_groups, got_host);
    require_close(got_host, cpu_out, 1.0E-5);
    const auto mem_after_host = gpu.get_memory_usage();
    CHECK(mem_after_host.host_staging == 0);
    CHECK(mem_after_host.workspace ==
          mem_before.workspace + mem_before.host_staging);

    // Wrong device rejected.
    const Device wrong_dev{.backend = dev.backend, .id = gpu.device() + 1};
    const DeviceSpan<ComplexType> bad_out{
        thrust::raw_pointer_cast(d_out1.data()), d_out1.size(), wrong_dev};
    CHECK_THROWS_AS(gpu.execute<uint8_t>(d_groups, bad_out),
                    std::invalid_argument);
}

TEST_CASE("BasebandDechirp GPU rejects input longer than the block",
          "[baseband_dechirp][gpu]") {
    constexpr float kFCenter   = 800.0F;
    constexpr float kBwSub     = 2.9296875F;
    constexpr SizeType kNsub   = 6;
    constexpr float kDmRef     = 20.0F;
    constexpr SizeType kExtra  = 4096;
    const SizeType block_samps = BasebandDechirp::required_block_nsamps(
        kFCenter, kBwSub, kNsub, kDmRef, 6000);
    const auto v = utils::simulate_baseband(kFCenter, kBwSub, kNsub,
                                            block_samps, {}, 7.0F, 53, 1);

    for (const auto& groups :
         {std::vector<SizeType>{}, std::vector<SizeType>{2, 4}}) {
        CAPTURE(groups.size());
        const BasebandDechirpConfig cfg{
            .f_center     = kFCenter,
            .bw_sub       = kBwSub,
            .nsub         = kNsub,
            .dm_ref       = kDmRef,
            .block_nsamps = block_samps,
            .format =
                BasebandFormat{.descending = true, .lower_sideband = true},
            .subband_groups = groups};

        std::vector<std::vector<uint8_t>> exact;
        if (groups.empty()) {
            exact.push_back(
                utils::pack_baseband(v, kNsub, block_samps, cfg.format, 1.0F));
        } else {
            SizeType off = 0;
            for (const SizeType cnt : groups) {
                exact.push_back(utils::pack_baseband(
                    v, kNsub, block_samps, cfg.format, 1.0F, off, cnt));
                off += cnt;
            }
        }

        const BasebandDechirp cpu(cfg, Exec::cpu(1));
        const BasebandDechirp gpu(cfg, test::gpu_exec());
        const Device dev{.backend = test::gpu_exec().backend,
                         .id      = gpu.device()};
        std::vector<ComplexType> out(gpu.get_output_size());
        thrust::device_vector<ComplexType> d_out(gpu.get_output_size());
        const DeviceSpan<ComplexType> d_out_span{
            thrust::raw_pointer_cast(d_out.data()), d_out.size(), dev};

        // Pad one group at a time: host and device calls both refuse it.
        for (SizeType g = 0; g < exact.size(); ++g) {
            CAPTURE(g);
            REQUIRE(exact[g].size() == gpu.get_input_size(g));
            auto bufs = exact;
            bufs[g].resize(exact[g].size() + kExtra, uint8_t{0x5A});
            std::vector<std::span<const uint8_t>> spans;
            std::vector<thrust::device_vector<uint8_t>> d_bufs;
            std::vector<DeviceSpan<const uint8_t>> d_spans;
            d_bufs.reserve(bufs.size());
            for (const auto& b : bufs) {
                spans.emplace_back(b);
                const auto& d = d_bufs.emplace_back(b.begin(), b.end());
                d_spans.push_back(DeviceSpan<const uint8_t>{
                    thrust::raw_pointer_cast(d.data()), d.size(), dev});
            }
            CHECK_THROWS_AS(gpu.execute<uint8_t>(spans, out),
                            std::invalid_argument);
            CHECK_THROWS_AS(gpu.execute<uint8_t>(d_spans, d_out_span),
                            std::invalid_argument);
            if (groups.empty()) {
                CHECK_THROWS_AS(gpu.execute<uint8_t>(
                                    std::span<const uint8_t>(bufs[0]), out),
                                std::invalid_argument);
                CHECK_THROWS_AS(gpu.execute<uint8_t>(d_spans[0], d_out_span),
                                std::invalid_argument);
            }
        }

        // The refused calls leave the engine usable.
        std::vector<std::span<const uint8_t>> exact_spans;
        for (const auto& b : exact) {
            exact_spans.emplace_back(b);
        }
        std::vector<ComplexType> cpu_out(cpu.get_output_size());
        cpu.execute<uint8_t>(exact_spans, cpu_out);
        gpu.execute<uint8_t>(exact_spans, out);
        require_close(out, cpu_out, 1.0E-5);
    }
}

TEST_CASE("BasebandDechirp GPU handles 8-byte-aligned device output slices",
          "[baseband_dechirp][gpu]") {
    constexpr float kFCenter   = 800.0F;
    constexpr float kBwSub     = 2.9296875F;
    constexpr SizeType kNsub   = 4;
    constexpr float kDmRef     = 20.0F;
    const SizeType block_samps = BasebandDechirp::required_block_nsamps(
        kFCenter, kBwSub, kNsub, kDmRef, 4096);
    const auto v = utils::simulate_baseband(kFCenter, kBwSub, kNsub,
                                            block_samps, {}, 6.0F, 91, 1);
    const BasebandDechirpConfig cfg{.f_center     = kFCenter,
                                    .bw_sub       = kBwSub,
                                    .nsub         = kNsub,
                                    .dm_ref       = kDmRef,
                                    .block_nsamps = block_samps};
    const BasebandDechirp cpu(cfg, Exec::cpu(1));
    const BasebandDechirp gpu(cfg, test::gpu_exec());
    const auto raw =
        utils::pack_baseband(v, kNsub, block_samps, cfg.format, 1.0F);

    std::vector<ComplexType> cpu_out(cpu.get_output_size());
    cpu.execute<uint8_t>(raw, cpu_out);

    const Device dev{.backend = test::gpu_exec().backend, .id = gpu.device()};
    thrust::device_vector<uint8_t> d_in(raw.begin(), raw.end());
    const DeviceSpan<const uint8_t> d_in_span{
        thrust::raw_pointer_cast(d_in.data()), d_in.size(), dev};

    // Shift output pointer by 1 ComplexType (8 bytes -> 8-byte aligned, not 16)
    // with sentinel guards before and after the slice.
    const ComplexType kSentinel{12345.0F, -6789.0F};
    thrust::device_vector<ComplexType> d_buf(gpu.get_output_size() + 2,
                                             kSentinel);
    ComplexType* base = thrust::raw_pointer_cast(d_buf.data());
    REQUIRE((reinterpret_cast<uintptr_t>(base + 1) & 15U) == 8U);
    const DeviceSpan<ComplexType> d_slice{base + 1, gpu.get_output_size(), dev};

    gpu.execute<uint8_t>(d_in_span, d_slice);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<ComplexType> host_buf(d_buf.size());
    REQUIRE(cudaMemcpy(host_buf.data(), base,
                       host_buf.size() * sizeof(ComplexType),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(host_buf.front() == kSentinel);
    CHECK(host_buf.back() == kSentinel);
    const std::vector<ComplexType> got(host_buf.begin() + 1,
                                       host_buf.end() - 1);
    require_close(got, cpu_out, 1.0E-5);
}

TEST_CASE("BasebandDechirp GPU direct chirp fallback handles large multi-FFT "
          "blocks",
          "[baseband_dechirp][gpu]") {
    // nbin = 4 Mi bins => 1 chirp row is 32 MiB (> 16 MiB tile cap), forcing
    // the direct 2D chirp kernel even with nfft >= 2 and nsub == 2.
    constexpr SizeType kNbin  = SizeType{1} << 22U;
    constexpr SizeType kNsub  = 2;
    constexpr SizeType kBlock = kNbin + (kNbin / 2);
    const BasebandDechirpConfig cfg{.f_center     = 1400.0F,
                                    .bw_sub       = 4.0F,
                                    .nsub         = kNsub,
                                    .dm_ref       = 10.0F,
                                    .block_nsamps = kBlock,
                                    .nbin         = kNbin};
    const BasebandDechirp cpu(cfg, Exec::cpu(1));
    const BasebandDechirp gpu(cfg, test::gpu_exec());
    REQUIRE(gpu.get_nbin() == kNbin);
    REQUIRE(gpu.get_nfft() == 2);

    std::vector<uint8_t> raw(gpu.get_input_size());
    for (SizeType i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
    }
    std::vector<ComplexType> cpu_out(cpu.get_output_size());
    std::vector<ComplexType> gpu_out(gpu.get_output_size());
    cpu.execute<uint8_t>(raw, cpu_out);
    gpu.execute<uint8_t>(raw, gpu_out);
    require_close(gpu_out, cpu_out, 1.0E-5);
}

} // namespace dmt
