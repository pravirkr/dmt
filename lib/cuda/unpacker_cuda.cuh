#pragma once

/**
 * @file unpacker_cuda.cuh
 * @brief Baseband block unpacker on the GPU (private): the device twin of
 * BasebandUnpackerCPU.
 */

#include <cstdint>
#include <span>
#include <vector>

#include "dmt/common/baseband.hpp"
#include "dmt/common/types.hpp"

#include "lib/cuda/fourier_gpu.cuh"
#include "lib/cuda/gpu_compat.cuh"
#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/baseband_layout.hpp"

namespace dmt::utils {

/// Where one subband's elements live: element e of (pol, ri, t) is data[e]
/// (8-bit) or a field of data[e / per_byte].
struct UnpackerSubband {
    const uint8_t* data;
    uint64_t base; // subband offset (elements)
    uint64_t pol;  // element strides
    uint64_t ri;
    uint64_t time;
    uint64_t valid; // raw samples of the subband that are data
};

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
    // Thread blocks (tiles) per FFT block row.
    [[nodiscard]] SizeType ntiles() const noexcept;

    BasebandFormat m_format;
    std::vector<SizeType> m_groups;
    SizeType m_nbin;
    SizeType m_nfft;
    SizeType m_noverlap;
    int m_device_id;
    SizeType m_step{};
    SizeType m_nsamps{};
    SizeType m_nsub{};
    std::vector<BasebandStrides> m_strides;
    std::vector<UnpackerSubband> m_desc_h;
    fourier_gpu::DevBuf<UnpackerSubband> m_desc;
    gpu_utils::PinnedStage<UnpackerSubband> m_desc_stage;
    fourier_gpu::DevBuf<double> m_stats;   // (nsub, 8)
    fourier_gpu::DevBuf<float> m_partials; // (nsub, nfft, tile, warp, 8)
    float m_level_lo{};
    float m_level_hi{};
};

} // namespace dmt::utils
