#pragma once

// Boxcar searches on device input and a caller's stream. Include
// lib/cuda/gpu_compat.cuh first: it defines the runtime names under HIP.

#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <thrust/device_vector.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/types.hpp"

#include "fdmt_boxcar_reference.hpp"

namespace boxcar_test {

/// The candidates of `blocks` through `search` on `stream`, from a new history:
/// every block is copied into one device buffer without waiting,
/// execute(k, block, stream) searches it, and copy_result() reads the
/// candidates. Ends with flush_device() or, with `drain`, waits for the stream
/// and calls drain() (which takes no stream). The caller owns the stream.
template <typename Search, typename T, typename Execute>
std::vector<RawCandidate>
run_on_stream(Search& search,
              const std::vector<std::vector<T>>& blocks,
              const Exec& exec,
              cudaStream_t stream,
              bool drain,
              const Execute& execute) {
    const Stream s{stream};
    search.reset_history(s);
    thrust::device_vector<T> buffer(blocks.front().size());
    auto* ptr = thrust::raw_pointer_cast(buffer.data());
    std::vector<RawCandidate> out;
    for (SizeType k = 0; k < blocks.size(); ++k) {
        REQUIRE(blocks[k].size() == buffer.size());
        REQUIRE(cudaMemcpyAsync(ptr, blocks[k].data(),
                                blocks[k].size() * sizeof(T),
                                cudaMemcpyHostToDevice, stream) == cudaSuccess);
        execute(k,
                DeviceSpan<const T>(ptr, blocks[k].size(),
                                    {exec.backend, exec.device}),
                s);
        append(out, search.copy_result(s));
    }
    if (drain) {
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        append(out, search.drain());
    } else {
        (void)search.flush_device(s);
        append(out, search.copy_result(s));
    }
    return out;
}

/// run_on_stream() without per-call masks.
template <typename Search, typename T>
std::vector<RawCandidate>
run_on_stream(Search& search,
              const std::vector<std::vector<T>>& blocks,
              const Exec& exec,
              cudaStream_t stream,
              bool drain = false) {
    return run_on_stream(search, blocks, exec, stream, drain,
                         [&](SizeType, const DeviceSpan<const T>& block,
                             Stream s) { (void)search.execute(block, s); });
}

} // namespace boxcar_test
