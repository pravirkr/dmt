#include "dmt/algorithms/sdmt.hpp"

#include <cstdint>
#include <span>

#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

namespace dmt::algorithms {

SDMT::SDMT(float f_min,
           float f_max,
           SizeType nchans,
           float tsamp,
           float dm_max,
           float dm_step,
           float dm_min,
           Exec exec,
           SizeType nbits,
           std::span<const uint8_t> kill_mask,
           SizeType nbeams,
           std::optional<float> f_ref,
           SizeType max_memory_bytes)
    : DDMT(plans::DDMTPlan(f_min,
                           f_max,
                           nchans,
                           tsamp,
                           dm_max,
                           dm_step,
                           dm_min,
                           nbits,
                           kill_mask,
                           f_ref),
           exec,
           nbeams,
           EngineKind::kSharedSums,
           max_memory_bytes) {}

SDMT::SDMT(float f_min,
           float f_max,
           SizeType nchans,
           float tsamp,
           std::span<const float> dm_arr,
           Exec exec,
           SizeType nbits,
           std::span<const uint8_t> kill_mask,
           SizeType nbeams,
           std::optional<float> f_ref,
           SizeType max_memory_bytes)
    : DDMT(plans::DDMTPlan(
               f_min, f_max, nchans, tsamp, dm_arr, nbits, kill_mask, f_ref),
           exec,
           nbeams,
           EngineKind::kSharedSums,
           max_memory_bytes) {}

SDMT::SDMT(float f_min,
           float f_max,
           SizeType nchans,
           float tsamp,
           const plans::LevinConfig& levin,
           Exec exec,
           SizeType nbits,
           std::span<const uint8_t> kill_mask,
           SizeType nbeams,
           std::optional<float> f_ref,
           SizeType max_memory_bytes)
    : DDMT(plans::DDMTPlan(
               f_min, f_max, nchans, tsamp, levin, nbits, kill_mask, f_ref),
           exec,
           nbeams,
           EngineKind::kSharedSums,
           max_memory_bytes) {}

SDMT::SDMT(const plans::DDMTPlan& plan,
           Exec exec,
           SizeType nbeams,
           SizeType max_memory_bytes)
    : DDMT(plan, exec, nbeams, EngineKind::kSharedSums, max_memory_bytes) {}

DDMTMemoryEstimate SDMT::estimate_memory(const plans::DDMTPlan& plan,
                                         SizeType nsamps,
                                         Exec exec,
                                         SizeType nbeams,
                                         SizeType gulp_size,
                                         SizeType max_memory_bytes) {
    return DDMT::estimate_memory(plan, nsamps, exec, nbeams, gulp_size,
                                 EngineKind::kSharedSums, max_memory_bytes);
}

DDMTMemoryEstimate SDMT::estimate_minimum_memory(const plans::DDMTPlan& plan,
                                                 SizeType nsamps,
                                                 Exec exec,
                                                 SizeType nbeams) {
    const auto e0 = DDMT::estimate_memory(plan, nsamps, exec, nbeams, 0,
                                          EngineKind::kSharedSums, 0);
    const SizeType min_bytes = e0.usage.total();
    return min_bytes > 0
               ? DDMT::estimate_memory(plan, nsamps, exec, nbeams, 0,
                                       EngineKind::kSharedSums, min_bytes)
               : e0;
}

} // namespace dmt::algorithms
