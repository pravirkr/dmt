#pragma once

// GPU checks shared by the two baseband stages (BasebandDechirp and
// BasebandFilterbank). `Out` is the element type of the stage's output. The
// caller gives the tolerance: |gpu - cpu| <= rel * max(1, max |cpu|) +
// abs_tol.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/types.hpp"
#include "dmt/utils/simulate.hpp"

#include "test_gpu_compat.cuh"
#include "test_gpu_utils.cuh"
#include "test_helpers.hpp"

namespace dmt::test::baseband_gpu {

/// Sample formats of the CPU/GPU parity tests: bit depths, axis orders,
/// signedness, bit order, descending subbands and lower sideband.
inline std::array<BasebandFormat, 6> parity_formats() {
    return {{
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
}

/// One packed buffer per subband group of `cfg` (one in all without groups).
template <class Config>
std::vector<std::vector<uint8_t>>
pack_groups(const std::vector<ComplexType>& voltages,
            const Config& cfg,
            SizeType block_nsamps) {
    const auto groups = cfg.subband_groups.empty()
                            ? std::vector<SizeType>{cfg.nsub}
                            : cfg.subband_groups;
    std::vector<std::vector<uint8_t>> out;
    SizeType off = 0;
    for (const SizeType cnt : groups) {
        out.push_back(utils::pack_baseband(voltages, cfg.nsub, block_nsamps,
                                           cfg.format, 1.0F, off, cnt));
        off += cnt;
    }
    return out;
}

inline std::vector<std::span<const uint8_t>>
host_spans(const std::vector<std::vector<uint8_t>>& groups) {
    return {groups.begin(), groups.end()};
}

/// The GPU output of host input (complex floats, subband groups or one
/// buffer, as `cfg` says) agrees with the CPU's.
template <class Engine, class Out, class Config>
void check_gpu_matches_cpu(const Config& cfg,
                           const std::vector<ComplexType>& voltages,
                           double rel,
                           double abs_tol) {
    const Engine cpu(cfg, Exec::cpu(1));
    const Engine gpu(cfg, gpu_exec());

    std::vector<Out> cpu_out(cpu.get_output_size());
    std::vector<Out> gpu_out(gpu.get_output_size());

    const auto groups = pack_groups(voltages, cfg, cpu.get_block_nsamps());
    if (cfg.format.nbits == 32) {
        REQUIRE(groups.size() == 1);
        const auto cpx = as_complex(groups[0]);
        cpu.template execute<ComplexType>(cpx, cpu_out);
        gpu.template execute<ComplexType>(cpx, gpu_out);
    } else if (groups.size() > 1) {
        const auto spans = host_spans(groups);
        cpu.template execute<uint8_t>(spans, cpu_out);
        gpu.template execute<uint8_t>(spans, gpu_out);
    } else {
        cpu.template execute<uint8_t>(groups[0], cpu_out);
        gpu.template execute<uint8_t>(groups[0], gpu_out);
    }
    require_close<Out>(gpu_out, cpu_out, rel, abs_tol);
}

/// Host callback: holds its stream for 200 ms, then sets the flag.
inline void CUDART_CB release_later(void* released) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    static_cast<std::atomic<bool>*>(released)->store(true);
}

/// Two subband groups in device memory, one engine on two streams with
/// different input: each output agrees with the CPU's, device calls allocate no
/// host staging, the first host call does, and an output on another device is
/// refused.
template <class Engine, class Out, class Config>
void check_device_groups_streams_staging(
    const Config& cfg,
    const std::vector<ComplexType>& voltages,
    double rel,
    double abs_tol) {
    const Engine cpu(cfg, Exec::cpu(1));
    const auto raw = pack_groups(voltages, cfg, cpu.get_block_nsamps());
    REQUIRE(raw.size() == 2);
    std::vector<Out> cpu_out(cpu.get_output_size());
    const auto h_groups = host_spans(raw);
    cpu.template execute<uint8_t>(h_groups, cpu_out);
    // The second stream's input: the same voltages in reverse.
    const auto raw2 = pack_groups({voltages.rbegin(), voltages.rend()}, cfg,
                                  cpu.get_block_nsamps());
    std::vector<Out> cpu_out2(cpu.get_output_size());
    cpu.template execute<uint8_t>(host_spans(raw2), cpu_out2);
    REQUIRE(cpu_out2 != cpu_out);

    const Engine gpu(cfg, gpu_exec());
    const auto mem_before = gpu.get_memory_usage();
    CHECK(mem_before.host_staging == raw[0].size() + raw[1].size() +
                                         (gpu.get_output_size() * sizeof(Out)));

    const thrust::device_vector<uint8_t> d_g0(raw[0].begin(), raw[0].end());
    const thrust::device_vector<uint8_t> d_g1(raw[1].begin(), raw[1].end());
    const thrust::device_vector<uint8_t> d_h0(raw2[0].begin(), raw2[0].end());
    const thrust::device_vector<uint8_t> d_h1(raw2[1].begin(), raw2[1].end());
    thrust::device_vector<Out> d_out1(gpu.get_output_size());
    thrust::device_vector<Out> d_out2(gpu.get_output_size());

    const Device dev{.backend = gpu_exec().backend, .id = gpu.device()};
    const auto spans_of = [&](const thrust::device_vector<uint8_t>& g0,
                              const thrust::device_vector<uint8_t>& g1) {
        return std::array<DeviceSpan<const uint8_t>, 2>{
            {{thrust::raw_pointer_cast(g0.data()), g0.size(), dev},
             {thrust::raw_pointer_cast(g1.data()), g1.size(), dev}}};
    };
    const auto d_groups  = spans_of(d_g0, d_g1);
    const auto d_groups2 = spans_of(d_h0, d_h1);
    const DeviceSpan<Out> out_span1{thrust::raw_pointer_cast(d_out1.data()),
                                    d_out1.size(), dev};
    const DeviceSpan<Out> out_span2{thrust::raw_pointer_cast(d_out2.data()),
                                    d_out2.size(), dev};
    {
        // Back-to-back calls on two streams: the engine must order the uses
        // of its scratch memory, so the second waits while the first is held
        // back. The streams are gone before the next call.
        static std::atomic<bool> released;
        released = false;
        const NonBlockingStream s1;
        const NonBlockingStream s2;
        // Loads the kernels first: that may wait for all work on the device,
        // the held stream included.
        gpu.template execute<uint8_t>(d_groups2, out_span1, s1.stream());
        REQUIRE(cudaStreamSynchronize(s1.s) == cudaSuccess);
        REQUIRE(cudaLaunchHostFunc(s1.s, release_later, &released) ==
                cudaSuccess);
        gpu.template execute<uint8_t>(d_groups, out_span1, s1.stream());
        gpu.template execute<uint8_t>(d_groups2, out_span2, s2.stream());
        const auto synced2         = cudaStreamSynchronize(s2.s);
        const bool second_was_last = released;
        REQUIRE(cudaStreamSynchronize(s1.s) == cudaSuccess);
        REQUIRE(synced2 == cudaSuccess);
        CHECK(second_was_last);
    }
    require_close<Out>(to_host(d_out1), cpu_out, rel, abs_tol);
    require_close<Out>(to_host(d_out2), cpu_out2, rel, abs_tol);

    // Device calls allocate no host staging.
    const auto mem_after_dev = gpu.get_memory_usage();
    CHECK(mem_after_dev.workspace == mem_before.workspace);
    CHECK(mem_after_dev.host_staging == mem_before.host_staging);

    // The first host call allocates it, in the workspace from then on.
    std::vector<Out> got_host(gpu.get_output_size());
    gpu.template execute<uint8_t>(h_groups, got_host);
    require_close<Out>(got_host, cpu_out, rel, abs_tol);
    const auto mem_after_host = gpu.get_memory_usage();
    CHECK(mem_after_host.host_staging == 0);
    CHECK(mem_after_host.workspace ==
          mem_before.workspace + mem_before.host_staging);

    const Device wrong_dev{.backend = dev.backend, .id = gpu.device() + 1};
    const DeviceSpan<Out> bad_out{thrust::raw_pointer_cast(d_out1.data()),
                                  d_out1.size(), wrong_dev};
    CHECK_THROWS_AS(gpu.template execute<uint8_t>(d_groups, bad_out),
                    std::invalid_argument);
}

} // namespace dmt::test::baseband_gpu
