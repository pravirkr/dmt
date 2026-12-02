#pragma once

#include <cstdint>
#include <cstring>
#include <utility>

#include <pybind11/numpy.h>

#include "dmt/common/candidate.hpp"
#include "dmt/common/types.hpp"

namespace dmt {

// A boxcar search's candidates as Python owns them (FDMTBoxcar,
// FDMTFFTBoxcar, CohFDMTBoxcar): copies of a call's result view, which is
// valid only until the next call.
struct BoxcarResult {
    pybind11::array_t<RawCandidate> candidates;
    CandidateCounts counts;
    uint64_t input_sample_begin;
    SizeType input_nsamps;
    pybind11::array_t<CandidateCounts> plane_counts;
};

inline BoxcarResult own_result(CandidateResultView view) {
    pybind11::array_t<RawCandidate> array(
        static_cast<pybind11::ssize_t>(view.candidates.size()));
    if (!view.candidates.empty()) {
        std::memcpy(array.mutable_data(), view.candidates.data(),
                    view.candidates.size_bytes());
    }
    pybind11::array_t<CandidateCounts> planes(
        static_cast<pybind11::ssize_t>(view.plane_counts.size()));
    if (!view.plane_counts.empty()) {
        std::memcpy(planes.mutable_data(), view.plane_counts.data(),
                    view.plane_counts.size_bytes());
    }
    return {std::move(array), view, view.input_sample_begin, view.input_nsamps,
            std::move(planes)};
}

} // namespace dmt
