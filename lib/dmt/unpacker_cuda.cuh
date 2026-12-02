#pragma once

/**
 * @file unpacker_cuda.cuh
 * @brief Baseband block unpacker on the GPU (private): the device twin of
 * BasebandUnpackerCPU.
 */

#include <memory>
#include <span>
#include <vector>

#include "dmt/common/baseband.hpp"
#include "dmt/common/types.hpp"

#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_utils.cuh"

namespace dmt::utils {

/**
 * @brief Decodes one device-resident baseband block (one device span per
 * subband group) into the forward-FFT input layout (sub, ifft, pol, nbin) of
 * complex float, like BasebandUnpackerCPU::execute().
 */
class BasebandUnpackerCUDA {
public:
    BasebandUnpackerCUDA(const BasebandFormat& format,
                         std::span<const SizeType> subband_groups,
                         SizeType nbin,
                         SizeType nfft,
                         SizeType noverlap,
                         int device_id = 0);
    ~BasebandUnpackerCUDA();
    BasebandUnpackerCUDA(BasebandUnpackerCUDA&&) noexcept;
    BasebandUnpackerCUDA& operator=(BasebandUnpackerCUDA&&) noexcept;
    BasebandUnpackerCUDA(const BasebandUnpackerCUDA&)            = delete;
    BasebandUnpackerCUDA& operator=(const BasebandUnpackerCUDA&) = delete;

    [[nodiscard]] SizeType block_nsamps() const noexcept;
    [[nodiscard]] SizeType input_size(SizeType igroup) const;
    [[nodiscard]] SizeType output_size() const noexcept;
    /// Device bytes of the decode tables and statistics (planned while
    /// deferred).
    [[nodiscard]] SizeType memory_bytes() const noexcept;
    /**
     * @brief Device statistics of the last unpacked block, (nsub, 8) doubles
     * in ascending frequency: clips, sum re, sum im, sum |x|^2, each (pol 0,
     * pol 1), over each raw sample once, as recorded (before a lower-
     * sideband conjugation; see BasebandRawStats). unpack() keeps per-warp
     * partials of its subbands; this sums them on @p stream (ready when the
     * stream is).
     */
    [[nodiscard]] const double* stats(cudaStream_t stream);

    /**
     * @param groups One device span per subband group, input_size(g) bytes.
     * @param out output_size() complex values (device).
     * @throws std::invalid_argument on a size mismatch.
     */
    void execute(std::span<const cuda::std::span<const uint8_t>> groups,
                 cuda::std::span<ComplexTypeGPU> out,
                 cudaStream_t stream = nullptr);

    /**
     * @brief execute() in two steps, so the unpack can follow a chunked
     * upload: prepare() validates @p groups and enqueues their descriptors
     * on @p stream; unpack() then decodes subbands [sub_begin, sub_end) of
     * the prepared groups into their rows of @p out. @p valid is empty or
     * holds, per subband in ascending frequency, the raw samples that are
     * data: later ones are unpacked as zero and left out of stats().
     */
    void prepare(std::span<const cuda::std::span<const uint8_t>> groups,
                 cudaStream_t stream             = nullptr,
                 std::span<const SizeType> valid = {});
    void unpack(cuda::std::span<ComplexTypeGPU> out,
                SizeType sub_begin,
                SizeType sub_end,
                cudaStream_t stream = nullptr);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dmt::utils
