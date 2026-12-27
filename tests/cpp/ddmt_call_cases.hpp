#pragma once

// The plan and the host-memory call shared by the DDMT/SDMT and DDMTFFT
// estimate cases. PackedOut is the output type of packed input: int32_t for
// DDMT and SDMT, float for DDMTFFT.

#include <cstdint>
#include <vector>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/bit_pack_utils.hpp"

namespace dmt::ddmt_call {

inline plans::DDMTPlan
plan_of(float dm_max, SizeType nbits, std::vector<uint8_t> mask = {}) {
    return {1200.0F, 1600.0F, 16, 1.0E-3F, dm_max, 0.5F, 0.0F, nbits, mask};
}

enum class HostCall : std::uint8_t { kChannelMajor, kTimeMajor };

/// A host-memory call of `nsamps` zero samples (float or packed, as the
/// plan; time-major packed when asked).
template <typename PackedOut, typename Engine>
void host_call(Engine& eng,
               const plans::DDMTPlan& plan,
               SizeType nbeams,
               SizeType nsamps,
               SizeType out,
               HostCall kind) {
    const auto nbits  = plan.get_nbits();
    const auto nchans = plan.get_nchans();
    const auto rows   = nbeams * nchans;
    const auto nout   = nbeams * plan.get_dm_arr().size() * out;
    if (nbits == 32) {
        const std::vector<float> wf(rows * nsamps, 0.0F);
        std::vector<float> dmt(nout);
        eng.execute(wf, dmt);
        return;
    }
    std::vector<PackedOut> dmt(nout);
    if (kind == HostCall::kChannelMajor) {
        const std::vector<uint8_t> wf(
            rows * bit_pack_utils::packed_row_bytes(nsamps, nbits), 0);
        eng.execute(wf, nsamps, dmt);
    } else {
        const std::vector<uint8_t> wf(
            nbeams * nsamps * bit_pack_utils::packed_row_bytes(nchans, nbits),
            0);
        eng.execute_time_major(wf, nsamps, dmt);
    }
}

} // namespace dmt::ddmt_call
