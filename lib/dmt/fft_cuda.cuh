#pragma once

/**
 * @file fft_cuda.cuh
 * @brief cuFFT manager for batched GPU FFT plans (private).
 */

#include <memory>
#include <span>
#include <vector>

#include "dmt/common/types.hpp"

#include "dmt/fft.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_utils.cuh"

namespace dmt::utils {

/**
 * @brief One batched 1D cuFFT, planned once and executed later.
 *
 * Encapsulates the creation and management of FFT plans and provides
 * methods for forward and backward transforms. Performs the FFT using
 * cuFFT. The caller passes the stream at execute time. Do not execute the
 * same CUFFTManager concurrently.
 */
class CUFFTManager {
public:
    /**
     * @brief Plan a batched 1D transform on @p device_id.
     * @param kind Transform kind.
     * @param length Real or complex length of one transform.
     * @param howmany Number of contiguous transforms.
     * @param device_id CUDA device that owns the plan and its workspace.
     */
    CUFFTManager(FFTKind kind,
                 SizeType length,
                 SizeType howmany,
                 int device_id,
                 bool external_workspace = false);

    /**
     * @brief As above, with row distances: @p real_dist floats between real
     *        rows and @p freq_dist complex values between spectra (0: packed,
     *        i.e. the length and length / 2 + 1), and element strides within
     *        a row (e.g. freq_stride = howmany, freq_dist = 1 for a
     *        bin-major spectrum). Spans passed to execute() must then hold
     *        (howmany - 1) * dist + (row - 1) * stride + 1 elements at least.
     *        When @p external_workspace is true, no device work area is
     *        allocated internally; the caller must bind a shared buffer of at
     *        least workspace_bytes() via set_work_area() before execute().
     */
    CUFFTManager(FFTKind kind,
                 SizeType length,
                 SizeType howmany,
                 int device_id,
                 SizeType real_dist,
                 SizeType freq_dist,
                 SizeType real_stride    = 1,
                 SizeType freq_stride    = 1,
                 bool external_workspace = false);

    /// @brief Bytes of the plan's device work area.
    [[nodiscard]] SizeType workspace_bytes() const noexcept;
    /// @brief Exact workspace bytes for a packed 1D batched plan (memoized).
    [[nodiscard]] static SizeType query_workspace_bytes(FFTKind kind,
                                                        SizeType length,
                                                        SizeType howmany,
                                                        int device_id);
    /// @brief Bind an externally owned device work area (>= workspace_bytes()).
    void set_work_area(void* ptr, SizeType bytes);

    ~CUFFTManager();
    CUFFTManager(CUFFTManager&&) noexcept;
    CUFFTManager& operator=(CUFFTManager&&) noexcept;
    CUFFTManager(const CUFFTManager&)            = delete;
    CUFFTManager& operator=(const CUFFTManager&) = delete;

    /**
     * @brief In-place C2C transform. @p data must hold `howmany * length`
     *        complex samples.
     */
    void execute(cuda::std::span<ComplexTypeGPU> data,
                 cudaStream_t stream = nullptr) const;
    /**
     * @brief Direction-agnostic in-place C2C transform on a C2C plan
     *        (cufftExecC2C / hipfftExecC2C takes direction at execute time).
     */
    void execute_c2c(cuda::std::span<ComplexTypeGPU> data,
                     bool inverse,
                     cudaStream_t stream = nullptr) const;

    /**
     * @brief Out-of-place R2C or C2R.
     *
     * For R2C, @p real is the input and @p freq is the output. For C2R the
     * roles are reversed. C2R may overwrite @p freq.
     */
    void execute(cuda::std::span<float> real,
                 cuda::std::span<ComplexTypeGPU> freq,
                 cudaStream_t stream = nullptr) const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/// Target elements per strip-mined cuFFT batch (~128 MiB float / ~256 MiB
/// complex): saturates GPU SMs while capping cuFFT scratch workspace.
inline constexpr SizeType kTargetFFTStripElems = SizeType{32} << 20;

[[nodiscard]] inline SizeType
strip_batch_rows(SizeType total_rows,
                 SizeType row_elems,
                 SizeType target_elems = kTargetFFTStripElems) noexcept {
    if (total_rows == 0) {
        return 0;
    }
    const SizeType cap =
        std::max<SizeType>(1, target_elems / std::max<SizeType>(row_elems, 1));
    return std::min(total_rows, cap);
}

[[nodiscard]] inline SizeType query_batched_workspace_bytes(FFTKind kind,
                                                            SizeType length,
                                                            SizeType total,
                                                            SizeType max_batch,
                                                            int device_id) {
    if (total == 0 || length == 0) {
        return 0;
    }
    const SizeType batch = std::min(total, std::max<SizeType>(max_batch, 1));
    SizeType bytes =
        CUFFTManager::query_workspace_bytes(kind, length, batch, device_id);
    const SizeType rem = total % batch;
    if (rem != 0) {
        bytes = std::max(bytes, CUFFTManager::query_workspace_bytes(
                                    kind, length, rem, device_id));
    }
    return bytes;
}

/**
 * @brief Strip-mined batched 1D cuFFT over `total_rows` rows in strips of at
 *        most `batch_rows` rows (one full-strip plan + optional tail plan),
 *        both sharing an externally owned device work area.
 */
struct BatchedCUFFT {
    SizeType total_rows{0};
    SizeType batch_rows{0};
    SizeType real_dist{0};
    SizeType freq_dist{0};
    std::unique_ptr<CUFFTManager> full;
    std::unique_ptr<CUFFTManager> tail;

    BatchedCUFFT() = default;
    BatchedCUFFT(FFTKind kind,
                 SizeType length,
                 SizeType total,
                 SizeType max_batch,
                 int device_id,
                 SizeType rdist = 0,
                 SizeType fdist = 0,
                 SizeType rstr  = 1,
                 SizeType fstr  = 1)
        : total_rows(total),
          batch_rows(std::min(total, std::max<SizeType>(max_batch, 1))),
          real_dist(rdist == 0 ? length : rdist),
          freq_dist(fdist == 0
                        ? ((kind == FFTKind::kR2C || kind == FFTKind::kC2R)
                               ? (length / 2) + 1
                               : length)
                        : fdist) {
        if (total == 0) {
            return;
        }
        full = std::make_unique<CUFFTManager>(
            kind, length, batch_rows, device_id, rdist, fdist, rstr, fstr,
            /*external_workspace=*/true);
        const SizeType rem = total % batch_rows;
        if (rem != 0) {
            tail = std::make_unique<CUFFTManager>(kind, length, rem, device_id,
                                                  rdist, fdist, rstr, fstr,
                                                  /*external_workspace=*/true);
        }
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return full != nullptr;
    }

    [[nodiscard]] SizeType max_workspace_bytes() const noexcept {
        SizeType b = full ? full->workspace_bytes() : 0;
        if (tail) {
            b = std::max(b, tail->workspace_bytes());
        }
        return b;
    }

    void set_work_area(void* ptr, SizeType bytes) const {
        if (full) {
            full->set_work_area(ptr, bytes);
        }
        if (tail) {
            tail->set_work_area(ptr, bytes);
        }
    }

    void execute(cuda::std::span<ComplexTypeGPU> data,
                 cudaStream_t stream = nullptr) const {
        for (SizeType r = 0; r < total_rows; r += batch_rows) {
            const SizeType cnt = std::min(batch_rows, total_rows - r);
            const auto& plan   = (cnt == batch_rows) ? *full : *tail;
            plan.execute(data.subspan(r * freq_dist, cnt * freq_dist), stream);
        }
    }

    void execute_strip(cuda::std::span<ComplexTypeGPU> data,
                       SizeType cnt,
                       cudaStream_t stream = nullptr) const {
        const auto& plan = (cnt == batch_rows) ? *full : *tail;
        plan.execute(data, stream);
    }

    void execute_strip(cuda::std::span<float> real,
                       cuda::std::span<ComplexTypeGPU> freq,
                       SizeType cnt,
                       cudaStream_t stream = nullptr) const {
        const auto& plan = (cnt == batch_rows) ? *full : *tail;
        plan.execute(real, freq, stream);
    }

    void execute(cuda::std::span<float> real,
                 cuda::std::span<ComplexTypeGPU> freq,
                 cudaStream_t stream = nullptr) const {
        for (SizeType r = 0; r < total_rows; r += batch_rows) {
            const SizeType cnt = std::min(batch_rows, total_rows - r);
            execute_strip(real.subspan(r * real_dist, cnt * real_dist),
                          freq.subspan(r * freq_dist, cnt * freq_dist), cnt,
                          stream);
        }
    }
};

} // namespace dmt::utils
