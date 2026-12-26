#pragma once

// Input rows of one Fourier-engine call on the CPU: float32, or packed at
// nbits (LSB first), read straight into the transform rows (no unpacked copy
// of the block). Shared by the FDMTFFT and DDMTFFT CPU engines.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"

namespace dmt::algorithms::fft_cpu {

struct Source {
    const float* f{nullptr};
    const uint8_t* p{nullptr};
    SizeType row_bytes{0};
    SizeType nbits{32};
    SizeType nsamps{0};
    /// Samples from n_valid on read as zero (the padding of a stream's short
    /// last block).
    SizeType n_valid{std::numeric_limits<SizeType>::max()};
    /// Optional mean subtracted from valid packed samples (`code - bias`).
    float bias{0.0F};
};

/// Samples [s0, s0 + n) of packed row @p row as codes (no bias, no n_valid).
/// The engines validate nbits with the input, before any parallel loop.
template <typename T>
// NOLINTNEXTLINE(bugprone-exception-escape): nbits is validated by the caller
inline void copy_codes(
    const Source& src, SizeType row, SizeType s0, SizeType n, T* out) noexcept {
    bit_pack_utils::dispatch_nbits(src.nbits, [&]<unsigned NB>() {
        if constexpr (NB <= 16 && NB <= 8 * sizeof(T)) {
            bit_pack_utils::unpack_range<NB>(src.p + (row * src.row_bytes), s0,
                                             n, out);
        } else {
            std::abort();
        }
    });
}

inline void copy_samples(
    const Source& src, SizeType row, SizeType s0, SizeType n, float* out) {
    if (s0 + n > src.n_valid) {
        const SizeType keep = src.n_valid > s0 ? src.n_valid - s0 : 0;
        std::fill(out + keep, out + n, 0.0F);
        n = keep;
        if (n == 0) {
            return;
        }
    }
    if (src.f != nullptr) {
        std::copy_n(src.f + (row * src.nsamps) + s0, n, out);
        return;
    }
    copy_codes(src, row, s0, n, out);
    if (src.bias != 0.0F) {
        const float b = src.bias;
#pragma omp simd
        for (SizeType i = 0; i < n; ++i) {
            out[i] -= b;
        }
    }
}

} // namespace dmt::algorithms::fft_cpu
