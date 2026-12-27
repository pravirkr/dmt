#pragma once

// Helpers shared by the Fourier-domain GPU engines (FDMTFFT, DDMTFFT):
// grow-only device buffers (other GPU engines use them too), exact
// fixed-point phases and a few kernels.
//
// Phases: a delay of `shift` samples in an N-point transform turns bin k by
// shift * k / N turns. phase_fixed() stores (-shift / N mod 1) as a 0.64
// fixed-point number s; phasor(s, k) then multiplies by k modulo 2^64
// (exact reduction, no FP64) and evaluates exp(2 pi i t) from the top 32
// bits, t in [-1/2, 1/2): W^(shift k) = exp(-2 pi i shift k / N) to ~2^-32
// turns.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#include "dmt/common/types.hpp"

#include "lib/cuda/gpu_compat.cuh"
#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/bit_pack_utils.hpp"
#include "lib/internal/planned_vector.hpp"

namespace dmt::fourier_gpu {

inline constexpr int kBlock         = 256;
inline constexpr unsigned kMaxGridY = 65535;

/// Butterfly sum of N per-lane values (N a power of two, 2..32) across a
/// logical warp in N - 1 + log2(32 / N) shuffles instead of N log2(32):
/// each xor step over lane bits 4, 3, ... halves the values a lane holds,
/// the remaining lane bits finish the sum. Returns the warp total of value
/// lane / (32 / N); the lanes with lane % (32 / N) == 0 hold all N. a is
/// clobbered.
template <unsigned N>
__device__ __forceinline__ float warp_sum_slots(float (&a)[N]) {
    static_assert(N >= 2 && N <= 32 && (N & (N - 1)) == 0);
    const unsigned lane = threadIdx.x % 32U;
#pragma unroll
    for (unsigned n = N, o = 16; n > 1; n /= 2, o /= 2) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (unsigned k = 0; k < n / 2; ++k) {
            const float keep = upper ? a[k + (n / 2)] : a[k];
            const float send = upper ? a[k] : a[k + (n / 2)];
            a[k]             = keep + gpu_compat::shfl_xor(send, o);
        }
    }
    float t = a[0];
#pragma unroll
    for (unsigned o = 16 / N; o > 0; o /= 2) {
        t += gpu_compat::shfl_xor(t, o);
    }
    return t;
}

/// Grow-only raw device buffer: no default-stream work (unlike
/// thrust::device_vector), contents undefined after a growth.
///
/// Inside a planned::DeferScope, reserve() and upload() size the buffer
/// (capacity() and bytes() report it) without allocating; data() is null
/// until the scope's list is materialised, which allocates, uploads and
/// zeroes (reserve_zeroed()) what was planned.
template <typename T> class DevBuf : public planned::PlannedBase {
public:
    DevBuf() = default;
    ~DevBuf() override { release(); }
    DevBuf(const DevBuf&)            = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : planned::PlannedBase() { take(o); }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            release();
            take(o);
        }
        return *this;
    }

    void reserve(SizeType n) {
        if (n <= m_cap) {
            return;
        }
        if (auto* list = planned::active_pending();
            list != nullptr || m_list != nullptr) {
            defer(list != nullptr ? list : m_list);
            m_host.clear();
            m_zero = false;
            m_cap  = n;
            return;
        }
        release();
        gpu_utils::check_allocation(
            cudaMalloc(reinterpret_cast<void**>(&m_ptr),
                       std::max<SizeType>(n, 1) * sizeof(T)),
            n * sizeof(T), "device allocation");
        m_cap = n;
    }
    /// reserve(n), then every byte zero.
    void reserve_zeroed(SizeType n) {
        reserve(n);
        if (m_list != nullptr) {
            m_host.clear(); // zeroed, as allocated: no earlier upload
            m_zero = true;
        } else if (n > 0) {
            gpu_utils::check_gpu_call(cudaMemset(m_ptr, 0, n * sizeof(T)),
                                      "device memset failed");
            gpu_utils::check_gpu_call(cudaStreamSynchronize(nullptr),
                                      "device memset sync failed");
        }
    }
    /// Synchronous upload (set-up only).
    void upload(std::span<const T> h) {
        reserve(h.size());
        if (m_list != nullptr) {
            m_host.assign(h.begin(), h.end());
            return;
        }
        if (!h.empty()) {
            gpu_utils::check_gpu_call(cudaMemcpy(m_ptr, h.data(),
                                                 h.size_bytes(),
                                                 cudaMemcpyHostToDevice),
                                      "device upload failed");
            gpu_utils::check_gpu_call(cudaStreamSynchronize(nullptr),
                                      "device upload sync failed");
        }
    }
    /// Asynchronous upload on @p s (non-deferred scratch only).
    void upload_async(std::span<const T> h, cudaStream_t s) {
        reserve(h.size());
        if (!h.empty()) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(m_ptr, h.data(), h.size_bytes(),
                                cudaMemcpyHostToDevice, s),
                "device upload failed");
        }
    }
    [[nodiscard]] T* data() const noexcept { return m_ptr; }
    [[nodiscard]] SizeType capacity() const noexcept { return m_cap; }
    [[nodiscard]] SizeType bytes() const noexcept { return m_cap * sizeof(T); }
    [[nodiscard]] bool pending() const noexcept { return m_list != nullptr; }
    void release() noexcept {
        if (m_list != nullptr) {
            m_list->replace(this, nullptr);
            m_list = nullptr;
            m_host.clear();
            m_zero = false;
            m_cap  = 0;
        }
        if (m_ptr != nullptr) {
            cudaFree(m_ptr);
            m_ptr = nullptr;
            m_cap = 0;
        }
    }

    void materialize() override {
        // Allocate now, even if a deferral scope is active.
        const planned::DeferScope none(nullptr);
        m_list          = nullptr;
        const auto n    = m_cap;
        auto host       = std::move(m_host);
        const bool zero = m_zero;
        m_host.clear();
        m_zero = false;
        m_cap  = 0;
        reserve(n);
        if (!host.empty()) {
            upload(host);
        } else if (zero) {
            reserve_zeroed(n);
        }
    }
    void detach() noexcept override {
        m_list = nullptr;
        m_host.clear();
        m_zero = false;
        m_cap  = 0;
    }

private:
    void defer(planned::PendingList* list) {
        if (m_list == nullptr) {
            if (m_ptr != nullptr) {
                // Grow-only: the old contents are undefined after a growth.
                cudaFree(m_ptr);
                m_ptr = nullptr;
                m_cap = 0;
            }
            m_list = list;
            list->add(this);
        } else if (m_list != list) {
            throw std::logic_error("DevBuf: two deferral scopes");
        }
    }
    void take(DevBuf& o) noexcept {
        m_ptr  = o.m_ptr;
        m_cap  = o.m_cap;
        m_list = o.m_list;
        m_host = std::move(o.m_host);
        m_zero = o.m_zero;
        if (m_list != nullptr) {
            m_list->replace(&o, this);
        }
        o.m_ptr  = nullptr;
        o.m_cap  = 0;
        o.m_list = nullptr;
        o.m_host.clear();
        o.m_zero = false;
    }

    T* m_ptr{nullptr};
    SizeType m_cap{0};
    planned::PendingList* m_list{nullptr};
    std::vector<T> m_host;
    bool m_zero{false};
};

/// buf.reserve(n) for a buffer that earlier work on @p fence may still use:
/// a growth waits for that work and checks the free memory first (@p what
/// names the engine and the buffer in the error).
template <typename T>
void reserve_synced(DevBuf<T>& buf,
                    SizeType n,
                    gpu_utils::DeviceWorkFence& fence,
                    std::string_view what) {
    if (n <= buf.capacity()) {
        return;
    }
    if (planned::active_pending() == nullptr) {
        fence.wait();
        gpu_utils::check_free_memory(what, (n - buf.capacity()) * sizeof(T),
                                     gpu_utils::device_memory_info(),
                                     gpu_utils::kAdviceBudget);
    }
    buf.reserve(n);
}

/// -shift / n turns per bin modulo 1, in 0.64 fixed point (see file
/// comment). Exact for the integer part of shift.
inline unsigned long long phase_fixed(double shift, SizeType n) {
    const double fl    = std::floor(shift);
    const auto nn      = static_cast<long long>(n);
    const long long ni = ((static_cast<long long>(fl) % nn) + nn) % nn;
    const auto q       = static_cast<unsigned long long>(
        (static_cast<unsigned __int128>(ni) << 64U) / n);
    const double f = shift - fl; // [0, 1)
    const auto qf  = static_cast<unsigned long long>(
        std::ldexp(f / static_cast<double>(n), 64));
    return 0ULL - (q + qf);
}

inline unsigned blocks_for(int64_t n, int block = kBlock) {
    return static_cast<unsigned>(std::max<int64_t>(1, (n + block - 1) / block));
}

/// Grid y extent for n rows: kernels loop rows with stride gridDim.y.
inline unsigned grid_y(int64_t rows) {
    return static_cast<unsigned>(
        std::clamp<int64_t>(rows, 1, static_cast<int64_t>(kMaxGridY)));
}

/// Grid x extent for n elements: kernels stride by gridDim.x blocks.
inline unsigned grid_x(SizeType n) {
    return std::min(blocks_for(static_cast<int64_t>(n)), kMaxGridY);
}

__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return {fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x)};
}

/// t + h * w
__device__ __forceinline__ float2 cfma(float2 t, float2 h, float2 w) {
    return {fmaf(h.x, w.x, fmaf(-h.y, w.y, t.x)),
            fmaf(h.x, w.y, fmaf(h.y, w.x, t.y))};
}

/// Turn in [-1/2, 1/2) of frac(s * k / 2^64).
__device__ __forceinline__ float fixed_turn(unsigned long long s,
                                            unsigned long long k) {
    const unsigned long long p = s * k;
    return static_cast<float>(static_cast<int>(p >> 32U)) *
           2.3283064365386963e-10F;
}

/// exp(2 pi i frac(s * k / 2^64)) via exact integer quadrant peel + degree-7/8
/// explicit-fmaf minimax polynomials on [-pi/4, pi/4]. Max complex error
/// <= 1.34e-7, mean(|w|-1) <= 1e-9 across all 2^32 reduced phases.
__device__ __forceinline__ float2 phasor(unsigned long long s,
                                         unsigned long long k) {
    const unsigned long long p     = s * k;
    const unsigned u               = static_cast<unsigned>(p >> 32U);
    const unsigned q               = (u + 0x20000000U) >> 30U;
    const int rem                  = static_cast<int>(u - (q << 30U));
    constexpr float kTwoPiOver2_32 = 1.4629180792671596e-9F; // 2*pi / 2^32
    const float x                  = static_cast<float>(rem) * kTwoPiOver2_32;
    const float x2                 = x * x;
    constexpr float s3             = -1.950727e-4F;
    constexpr float s2             = 8.332161e-3F;
    constexpr float s1             = -1.66666546e-1F;
    const float sn     = fmaf(x * x2, fmaf(x2, fmaf(x2, s3, s2), s1), x);
    constexpr float c4 = 2.4433157e-5F;
    constexpr float c3 = -1.3887316e-3F;
    constexpr float c2 = 4.16666457e-2F;
    constexpr float c1 = -0.5F;
    const float cs =
        fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c4, c3), c2), c1), 1.0F);
    const bool swap = (q & 1U) != 0U;
    float re        = swap ? sn : cs;
    float im        = swap ? cs : sn;
    if (((q + 1U) & 2U) != 0U) {
        re = -re;
    }
    if ((q & 2U) != 0U) {
        im = -im;
    }
    return {re, im};
}

/// As phasor(), through the special-function unit (~4e-7 absolute on the
/// reduced angle).
__device__ __forceinline__ float2 phasor_fast(unsigned long long s,
                                              unsigned long long k) {
    float sn = 0.0F;
    float cs = 0.0F;
    __sincosf(6.28318530717958647692F * fixed_turn(s, k), &sn, &cs);
    return {cs, sn};
}

/// A real signal's spectrum has real DC and (even N) Nyquist bins. Phase
/// ramps of fractional shifts leave an imaginary part there, which FFTW's
/// C2R ignores but cuFFT's does not: drop it so every backend inverts the
/// same Hermitian spectrum.
template <typename T>
__global__ void kernel_hermitian_edges(T* __restrict__ spec,
                                       int64_t nrows,
                                       int64_t row_dist,
                                       int64_t n_bins,
                                       int even) {
    const auto row =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    auto* r = reinterpret_cast<float2*>(spec + (row * row_dist));
    r[0].y  = 0.0F;
    if (even != 0) {
        r[n_bins - 1].y = 0.0F;
    }
}

template <typename T>
void hermitian_edges(T* spec,
                     SizeType nrows,
                     SizeType row_dist,
                     SizeType n_bins,
                     SizeType n_fft,
                     cudaStream_t s) {
    if (nrows == 0) {
        return;
    }
    kernel_hermitian_edges<T>
        <<<blocks_for(static_cast<int64_t>(nrows)), kBlock, 0, s>>>(
            spec, static_cast<int64_t>(nrows), static_cast<int64_t>(row_dist),
            static_cast<int64_t>(n_bins), (n_fft % 2 == 0) ? 1 : 0);
}

/// Time-major packed (nbeams, nsamps, nchans) -> channel-major float
/// (nbeams, nchans, nsamps), through a shared-memory tile (coalesced both
/// ways). Launch: block (32, 8), grid (ceil(nsamps / 32), ceil(nchans /
/// 32), nbeams).
template <int NB>
__global__ void kernel_unpack_time_major(const uint8_t* __restrict__ packed,
                                         float* __restrict__ out,
                                         int nbeams,
                                         int nchans,
                                         int64_t nsamps,
                                         int64_t samp_bytes) {
    __shared__ float tile[32][33];
    const auto t0      = static_cast<int64_t>(blockIdx.x) * 32;
    const int nc_tiles = (nchans + 31) / 32;
    for (int beam = static_cast<int>(blockIdx.z); beam < nbeams;
         beam += static_cast<int>(gridDim.z)) {
        for (int cy = static_cast<int>(blockIdx.y); cy < nc_tiles;
             cy += static_cast<int>(gridDim.y)) {
            const int c0 = cy * 32;
            __syncthreads();
            for (auto r = static_cast<int>(threadIdx.y); r < 32;
                 r += static_cast<int>(blockDim.y)) {
                const auto t = t0 + r;
                const int c  = c0 + static_cast<int>(threadIdx.x);
                if (t < nsamps && c < nchans) {
                    const auto* row =
                        packed + (((static_cast<int64_t>(beam) * nsamps) + t) *
                                  samp_bytes);
                    tile[r][threadIdx.x] = static_cast<float>(
                        bit_pack_utils::read_packed_sample<NB>(
                            row, static_cast<SizeType>(c)));
                }
            }
            __syncthreads();
            for (auto r = static_cast<int>(threadIdx.y); r < 32;
                 r += static_cast<int>(blockDim.y)) {
                const int c  = c0 + r;
                const auto t = t0 + static_cast<int64_t>(threadIdx.x);
                if (t < nsamps && c < nchans) {
                    out[(((static_cast<int64_t>(beam) * nchans) + c) * nsamps) +
                        t] = tile[threadIdx.x][r];
                }
            }
        }
    }
}

template <int NB>
void launch_unpack_time_major(const uint8_t* packed,
                              float* out,
                              SizeType nbeams,
                              SizeType nchans,
                              SizeType nsamps,
                              cudaStream_t s) {
    const auto samp_bytes = static_cast<int64_t>(
        bit_pack_utils::packed_row_bytes(nchans, static_cast<SizeType>(NB)));
    const dim3 block(32, 8);
    const dim3 grid(static_cast<unsigned>((nsamps + 31) / 32),
                    grid_y(static_cast<int64_t>((nchans + 31) / 32)),
                    grid_y(static_cast<int64_t>(nbeams)));
    gpu_utils::check_kernel_launch_params(grid, block);
    kernel_unpack_time_major<NB><<<grid, block, 0, s>>>(
        packed, out, static_cast<int>(nbeams), static_cast<int>(nchans),
        static_cast<int64_t>(nsamps), samp_bytes);
}

/// dst row r, samples [o0, o0 + cnt) = time row r from sample skip (zero
/// past n_fft for stepper views); when `accumulate` is true, adds into dst.
__global__ inline void kernel_trim(const float* __restrict__ time,
                                   float* __restrict__ dst,
                                   int64_t nrows,
                                   int64_t n_fft,
                                   int64_t dst_len,
                                   int64_t o0,
                                   int64_t cnt,
                                   int64_t skip,
                                   bool accumulate = false) {
    const auto t =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (t >= cnt) {
        return;
    }
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const auto s    = skip + t;
        const float val = s < n_fft ? time[(row * n_fft) + s] : 0.0F;
        float& cell     = dst[(row * dst_len) + o0 + t];
        cell            = accumulate ? (cell + val) : val;
    }
}

/// Sample s of input row `row`: float32 (NB = 32, row_len in floats) or
/// packed at NB bits (row_len in bytes).
template <int NB>
__device__ __forceinline__ float read_sample(const void* __restrict__ src,
                                             int64_t row,
                                             int64_t row_len,
                                             int64_t s) {
    if constexpr (NB == 32) {
        return static_cast<const float*>(src)[(row * row_len) + s];
    } else {
        const auto* r = static_cast<const uint8_t*>(src) + (row * row_len);
        return static_cast<float>(bit_pack_utils::read_packed_sample<NB>(
            r, static_cast<SizeType>(s)));
    }
}

/// In-place circular-ring history update of one beam's channel rows: writes
/// `count` = min(new samples, len) newest samples src[src_off .. src_off +
/// count) into slots (write_start + i) % len of `hist`, less `bias` for a
/// float ring. Samples >= n_valid and killed channels write zero.
template <int NB, typename HistT>
__global__ void kernel_update_history_ring(const void* __restrict__ src,
                                           int64_t row_len,
                                           const uint8_t* __restrict__ keep,
                                           HistT* __restrict__ hist,
                                           int64_t nrows,
                                           int64_t len,
                                           int64_t write_start,
                                           int64_t src_off,
                                           int64_t count,
                                           int64_t n_valid,
                                           float bias) {
    const auto i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i >= count) {
        return;
    }
    int64_t dst = write_start + i;
    if (dst >= len) {
        dst -= len;
    }
    const int64_t s = src_off + i;
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const bool killed = keep != nullptr && keep[row] == 0;
        if (killed || s >= n_valid || src == nullptr) {
            hist[(row * len) + dst] = HistT{0};
        } else if constexpr (std::is_same_v<HistT, float>) {
            hist[(row * len) + dst] =
                read_sample<NB>(src, row, row_len, s) - bias;
        } else {
            hist[(row * len) + dst] =
                static_cast<HistT>(read_sample<NB>(src, row, row_len, s));
        }
    }
}

/// Unwraps a circular ring history [nrows][ring_len] starting at `head` into
/// chronological float32 order [nrows][ring_len], zeroing samples >= valid_len
/// and killed channels (keep[row % nchans] == 0 when keep != nullptr).
template <typename HistT = float>
__global__ inline void kernel_unwrap_history(const HistT* __restrict__ ring,
                                             const uint8_t* __restrict__ keep,
                                             float* __restrict__ out,
                                             int64_t nrows,
                                             int64_t nchans,
                                             int64_t ring_len,
                                             int64_t head,
                                             int64_t valid_len) {
    const auto t =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (t >= ring_len) {
        return;
    }
    const int64_t idx =
        (t + head < ring_len) ? (t + head) : (t + head - ring_len);
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const bool alive = (keep == nullptr) || (keep[row % nchans] != 0);
        out[(row * ring_len) + t] =
            (alive && t < valid_len)
                ? static_cast<float>(ring[(row * ring_len) + idx])
                : 0.0F;
    }
}

/// Converts chronological float32 history payload into compact HistT ring.
template <typename HistT>
__global__ inline void kernel_pack_history(const float* __restrict__ in,
                                           HistT* __restrict__ out,
                                           int64_t n) {
    const auto i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n) {
        out[i] = static_cast<HistT>(in[i]);
    }
}

/// Time-major packed input at `nbits` -> channel-major float rows.
inline void unpack_time_major(const uint8_t* packed,
                              float* out,
                              SizeType nbits,
                              SizeType nbeams,
                              SizeType nchans,
                              SizeType nsamps,
                              cudaStream_t s) {
    if (nsamps == 0 || nchans == 0 || nbeams == 0) {
        return;
    }
    bit_pack_utils::dispatch_nbits(nbits, [&]<unsigned NB>() {
        if constexpr (NB != 32) {
            launch_unpack_time_major<NB>(packed, out, nbeams, nchans, nsamps,
                                         s);
        }
    });
}

} // namespace dmt::fourier_gpu
