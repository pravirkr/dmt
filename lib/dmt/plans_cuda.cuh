#pragma once

#include <vector>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"

namespace dmt::plans {

struct FDMTCoordDPtrs {
    const int* nsamps;
    const int* buf_offset;
    const int* offset;
    const int* tail_buf_offset;
    const int* tail_nsamps;
    const int* head_buf_offset;
    const int* head_nsamps;
    // Valid-mode cross-block tree history slot (coordinates_sum only):
    // unsigned, so one beam's tree history may hold up to 2^32 - 1 elements.
    const uint32_t* hist_offset;

    __host__ __device__ void update_offsets(int offset_value) {
        nsamps += offset_value;
        buf_offset += offset_value;
        offset += offset_value;
        tail_buf_offset += offset_value;
        tail_nsamps += offset_value;
        head_buf_offset += offset_value;
        head_nsamps += offset_value;
        hist_offset += offset_value;
    }
};

struct FDMTCoordD {
    gpu_utils::PlannedVector<int> nsamps;
    gpu_utils::PlannedVector<int> buf_offset;
    gpu_utils::PlannedVector<int> offset;
    gpu_utils::PlannedVector<int> tail_buf_offset;
    gpu_utils::PlannedVector<int> tail_nsamps;
    gpu_utils::PlannedVector<int> head_buf_offset;
    gpu_utils::PlannedVector<int> head_nsamps;
    gpu_utils::PlannedVector<uint32_t> hist_offset;

    __host__ FDMTCoordDPtrs get_raw_ptrs() const {
        return {
            .nsamps          = thrust::raw_pointer_cast(nsamps.data()),
            .buf_offset      = thrust::raw_pointer_cast(buf_offset.data()),
            .offset          = thrust::raw_pointer_cast(offset.data()),
            .tail_buf_offset = thrust::raw_pointer_cast(tail_buf_offset.data()),
            .tail_nsamps     = thrust::raw_pointer_cast(tail_nsamps.data()),
            .head_buf_offset = thrust::raw_pointer_cast(head_buf_offset.data()),
            .head_nsamps     = thrust::raw_pointer_cast(head_nsamps.data()),
            .hist_offset     = thrust::raw_pointer_cast(hist_offset.data())};
    }
};

struct FDMTCoordCopyDPtrs {
    const int* nsamps;
    const int* buf_offset;
    const int* tail_buf_offset;
    const int* tail_nsamps;

    __host__ __device__ void update_offsets(int offset_value) {
        nsamps += offset_value;
        buf_offset += offset_value;
        tail_buf_offset += offset_value;
        tail_nsamps += offset_value;
    }
};

struct FDMTCoordCopyD {
    gpu_utils::PlannedVector<int> nsamps;
    gpu_utils::PlannedVector<int> buf_offset;
    gpu_utils::PlannedVector<int> tail_buf_offset;
    gpu_utils::PlannedVector<int> tail_nsamps;

    __host__ FDMTCoordCopyDPtrs get_raw_ptrs() const {
        return {.nsamps     = thrust::raw_pointer_cast(nsamps.data()),
                .buf_offset = thrust::raw_pointer_cast(buf_offset.data()),
                .tail_buf_offset =
                    thrust::raw_pointer_cast(tail_buf_offset.data()),
                .tail_nsamps = thrust::raw_pointer_cast(tail_nsamps.data())};
    }
};

struct FDMTCoordGridD {
    gpu_utils::PlannedVector<int> dt_grid;
    gpu_utils::PlannedVector<int> ndt;
    gpu_utils::PlannedVector<int> coord_offset;
};

struct FDMTPlanContainerD {
    FDMTCoordGridD grids0;
    FDMTCoordD coordinates_sum;
    FDMTCoordCopyD coordinates_copy;
};

namespace detail {
/// Uploads one member of every coordinate, level after level.
template <typename T>
__host__ void
upload_field(const std::vector<std::vector<FDMTCoord>>& host_coords,
             SizeType FDMTCoord::* field,
             gpu_utils::PlannedVector<T>& out) {
    SizeType total = 0;
    for (const auto& level : host_coords) {
        total += level.size();
    }
    std::vector<T> values;
    values.reserve(total);
    for (const auto& level : host_coords) {
        for (const auto& coord : level) {
            values.push_back(static_cast<T>(coord.*field));
        }
    }
    out = values;
}
} // namespace detail

__host__ inline void transfer_fdmt_plan_to_device(const FDMTPlanContainer& plan,
                                                  FDMTPlanContainerD& plan_d) {
    // Built on the host and uploaded once per table (deferrable: see
    // gpu_planned_vector.cuh).
    const auto& grid_init = plan.grids[0];
    const auto nsubs      = grid_init.size();
    std::vector<int> ndt(nsubs);
    std::vector<int> coord_offset(nsubs);
    std::vector<int> dt_grid;
    dt_grid.reserve(plan.state_shape[0].ncoords);
    for (SizeType i = 0; i < nsubs; ++i) {
        ndt[i]          = static_cast<int>(grid_init[i].ndt);
        coord_offset[i] = static_cast<int>(grid_init[i].coord_offset);
        for (const auto dt : grid_init[i].dt_grid) {
            dt_grid.push_back(static_cast<int>(dt));
        }
    }
    plan_d.grids0.ndt          = ndt;
    plan_d.grids0.coord_offset = coord_offset;
    plan_d.grids0.dt_grid      = dt_grid;

    using C          = FDMTCoord;
    const auto& sum  = plan.coordinates_sum;
    auto& sum_d      = plan_d.coordinates_sum;
    const auto& copy = plan.coordinates_copy;
    auto& copy_d     = plan_d.coordinates_copy;
    detail::upload_field(sum, &C::nsamps, sum_d.nsamps);
    detail::upload_field(sum, &C::buf_offset, sum_d.buf_offset);
    detail::upload_field(sum, &C::delay, sum_d.offset);
    detail::upload_field(sum, &C::tail_buf_offset, sum_d.tail_buf_offset);
    detail::upload_field(sum, &C::tail_nsamps, sum_d.tail_nsamps);
    detail::upload_field(sum, &C::head_buf_offset, sum_d.head_buf_offset);
    detail::upload_field(sum, &C::head_nsamps, sum_d.head_nsamps);
    detail::upload_field(sum, &C::hist_offset, sum_d.hist_offset);
    detail::upload_field(copy, &C::nsamps, copy_d.nsamps);
    detail::upload_field(copy, &C::buf_offset, copy_d.buf_offset);
    detail::upload_field(copy, &C::tail_buf_offset, copy_d.tail_buf_offset);
    detail::upload_field(copy, &C::tail_nsamps, copy_d.tail_nsamps);
}

} // namespace dmt::plans
