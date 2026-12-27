#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>
#include <thrust/device_vector.h>

#include "dmt/algorithms/fdmt.hpp"

#include "lib/cuda/gpu_compat.cuh"
#include "lib/internal/bit_pack_utils.hpp"

#include "bench_gpu_utils.cuh"

namespace dmt {
using algorithms::FDMT;
using algorithms::kFDMTAutoFuse;

class FDMTCUDAFixture : public benchmark::Fixture {
public:
    using benchmark::Fixture::SetUp; // the non-const State& overload

    void SetUp(const ::benchmark::State& state) override {
        f_min       = 704.0F;
        f_max       = 1216.0F;
        nchans      = 4096;
        tsamp       = 0.00008192F;
        dt_max      = 2048;
        nsamps      = state.range(0);
        waterfall_d = thrust::device_vector<float>(nchans * nsamps, 0.5F);
    }

    void TearDown(const ::benchmark::State& /*unused*/) override {
        waterfall_d.clear();
        waterfall_d.shrink_to_fit();
    }

    void TearDown(benchmark::State& state) override {
        TearDown(static_cast<const benchmark::State&>(state));
    }

    float f_min{}, f_max{}, tsamp{};
    size_t nchans{}, dt_max{}, nsamps{};
    thrust::device_vector<float> waterfall_d;
};

// Packed low-bit input and level fusion. Args: (nsamps, nbits [32 = float
// reference], int_tree, fuse_levels [-1 = kFDMTAutoFuse, the default]).
// Device-resident input and output: measures the kernels (level-0 sample
// loads, narrow-integer tree state, fused levels in shared memory). The
// "fuse" counter is the depth actually used.
BENCHMARK_DEFINE_F(FDMTCUDAFixture, BM_fdmt_execute_cuda_packed)
(benchmark::State& state) {
    const auto nbits = static_cast<SizeType>(state.range(1));
    const auto fuse  = state.range(3) < 0
                           ? kFDMTAutoFuse
                           : static_cast<SizeType>(state.range(3));
    FDMT fdmt_cuda(f_min, f_max, nchans, nsamps, tsamp, dt_max, 0, 1, true,
                   "valid", bench_gpu_exec(), 1, fuse, state.range(2) != 0);
    state.counters["fuse"] = static_cast<double>(fdmt_cuda.get_fuse_levels());
    thrust::device_vector<float> dmt_d(fdmt_cuda.get_plan().get_buffer_size(),
                                       0.0F);
    const auto dmt_span = dspan(dmt_d);
    if (nbits == 32) {
        const auto wf_span = dspan_c(waterfall_d);
        fdmt_cuda.execute(wf_span, dmt_span); // history fill, untimed
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        gpu_timed_loop(state, [&] { fdmt_cuda.execute(wf_span, dmt_span); });
        return;
    }
    std::vector<uint8_t> packed_h(
        nchans * bit_pack_utils::packed_row_bytes(nsamps, nbits));
    std::mt19937 gen(42);
    for (auto& b : packed_h) {
        b = static_cast<uint8_t>(gen() & 0xFFU);
    }
    thrust::device_vector<uint8_t> packed_d(packed_h.begin(), packed_h.end());
    const auto packed_span = dspan_c(packed_d);
    fdmt_cuda.execute(packed_span, nbits, dmt_span); // history fill, untimed
    BENCH_GPU_TRY(cudaDeviceSynchronize());
    gpu_timed_loop(state,
                   [&] { fdmt_cuda.execute(packed_span, nbits, dmt_span); });
}

// Fusion depth sweep (float and 1-bit + int tree) calibrates kFDMTAutoFuse;
// then the other bit depths at the default (automatic) and unfused depth.
BENCHMARK_REGISTER_F(FDMTCUDAFixture, BM_fdmt_execute_cuda_packed) // NOLINT
    ->ArgsProduct({{1 << 14, 1 << 15}, {32}, {0}, {0, 1, 2, 3, 4, 5, -1}})
    ->ArgsProduct({{1 << 14, 1 << 15}, {1}, {1}, {0, 1, 2, 3, 4, 5, -1}})
    ->ArgsProduct({{1 << 14, 1 << 15}, {2, 4, 8, 16}, {0, 1}, {0, -1}})
    ->UseManualTime();
} // namespace dmt
