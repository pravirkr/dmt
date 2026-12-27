#pragma once

// The device-memory twin of ddmt_call_cases.hpp. As for test_gpu_utils.cuh,
// include a GPU portability header first.

#include <cstdint>

#include <catch2/catch_test_macros.hpp>
#include <thrust/device_vector.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/bit_pack_utils.hpp"

#include "test_gpu_utils.cuh"

namespace dmt::ddmt_call {

/// A device-memory call of `nsamps` zero samples (float or packed, as the
/// plan; time-major packed when asked), and a wait for it.
template <typename PackedOut, typename Engine>
void device_call(Engine& eng,
                 const plans::DDMTPlan& plan,
                 SizeType nbeams,
                 SizeType nsamps,
                 SizeType out,
                 bool time_major) {
    const auto nbits  = plan.get_nbits();
    const auto nchans = plan.get_nchans();
    const auto rows   = nbeams * nchans;
    const auto nout   = nbeams * plan.get_dm_arr().size() * out;
    if (nbits == 32) {
        const thrust::device_vector<float> wf(rows * nsamps, 0.0F);
        thrust::device_vector<float> dmt(nout);
        eng.execute(test::dcspan(wf), test::dspan(dmt), Stream{});
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        return;
    }
    const auto bytes =
        time_major
            ? nbeams * nsamps * bit_pack_utils::packed_row_bytes(nchans, nbits)
            : rows * bit_pack_utils::packed_row_bytes(nsamps, nbits);
    const thrust::device_vector<uint8_t> wf(bytes, 0);
    thrust::device_vector<PackedOut> dmt(nout);
    if (time_major) {
        eng.execute_time_major(test::dcspan(wf), nsamps, test::dspan(dmt),
                               Stream{});
    } else {
        eng.execute(test::dcspan(wf), nsamps, test::dspan(dmt), Stream{});
    }
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
}

} // namespace dmt::ddmt_call
