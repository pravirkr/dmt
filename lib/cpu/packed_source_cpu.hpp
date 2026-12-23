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

// Calls f.operator()<NB>() for an integer width of up to 8 bits. The engines
// validate nbits with the input, before any parallel loop.
template <typename F>
inline void dispatch_upto8(SizeType nbits, const F& f) noexcept {
    switch (nbits) {
    case 1:
        f.template operator()<1>();
        break;
    case 2:
        f.template operator()<2>();
        break;
    case 4:
        f.template operator()<4>();
        break;
    case 8:
        f.template operator()<8>();
        break;
    default:
        std::abort();
    }
}

// Samples [s0, s0 + n) of packed row @p row as float.
template <unsigned NB>
inline void
unpack_range(const uint8_t* row, SizeType s0, SizeType n, float* out) {
    constexpr SizeType kPer = (NB < 8) ? (8 / NB) : 1;
    SizeType i              = 0;
    if constexpr (NB < 8) {
        for (; i < n && ((s0 + i) % kPer) != 0; ++i) {
            out[i] = static_cast<float>(
                bit_pack_utils::read_packed_sample<NB>(row, s0 + i));
        }
    }
    if (i < n) {
        const auto byte0 = ((s0 + i) * NB) / 8;
        bit_pack_utils::unpack_row<NB>(row + byte0, n - i, out + i);
    }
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
    const uint8_t* r = src.p + (row * src.row_bytes);
    switch (src.nbits) {
    case 1:
        unpack_range<1>(r, s0, n, out);
        break;
    case 2:
        unpack_range<2>(r, s0, n, out);
        break;
    case 4:
        unpack_range<4>(r, s0, n, out);
        break;
    case 8:
        unpack_range<8>(r, s0, n, out);
        break;
    case 16:
        unpack_range<16>(r, s0, n, out);
        break;
    default:
        std::abort();
    }
    if (src.bias != 0.0F) {
        const float b = src.bias;
#pragma omp simd
        for (SizeType i = 0; i < n; ++i) {
            out[i] -= b;
        }
    }
}

} // namespace dmt::algorithms::fft_cpu
