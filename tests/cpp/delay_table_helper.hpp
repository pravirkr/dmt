#pragma once

#include <span>
#include <vector>

#include "dmt/common/types.hpp"

#include "lib/internal/dm_utils.hpp"

namespace dmt::test {

/// Test-only full integer delay table matching DDMTPlan's lazy delay lookup.
inline std::vector<SizeType> generate_delay_table(std::span<const float> dm_arr,
                                                  SizeType nchans,
                                                  float f_min,
                                                  double df,
                                                  float tsamp,
                                                  double f_ref) {
    const auto offset =
        utils::generate_delay_offset(dm_arr, nchans, f_min, df, tsamp, f_ref);
    const auto rates =
        utils::generate_delay_rates(nchans, f_min, df, tsamp, f_ref);
    const auto ndm = dm_arr.size();
    std::vector<SizeType> table(nchans * ndm);
    for (SizeType idm = 0; idm < ndm; ++idm) {
        const auto dm = static_cast<double>(dm_arr[idm]);
        for (SizeType c = 0; c < nchans; ++c) {
            table[(idm * nchans) + c] =
                utils::compute_delay_checked(dm, rates[c], offset);
        }
    }
    return table;
}

} // namespace dmt::test
