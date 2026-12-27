#pragma once

/**
 * @file unpacker.hpp
 * @brief Baseband block unpacker: any BasebandFormat -> overlapping FFT
 * blocks of complex float per polarisation and subband.
 */

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "dmt/common/baseband.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/baseband_layout.hpp"

namespace dmt::utils {

/// Sums over raw samples of one subband, per polarisation, as recorded
/// (before a lower-sideband conjugation).
struct BasebandRawStats {
    uint64_t clips[2]{}; // real elements at the lowest or highest level
    double sum_re[2]{};
    double sum_im[2]{};
    double power[2]{}; // sum of |x|^2
};

/**
 * @brief Decodes one baseband block (one span per subband group) into the
 * forward-FFT input layout (sub, ifft, pol, nbin) of complex float.
 *
 * FFT block j of a subband holds raw samples [j * L, j * L + nbin), with
 * L = nbin - 2 * noverlap, so consecutive blocks overlap by 2 * noverlap
 * (overlap-save). The input block holds nfft * L + 2 * noverlap samples per
 * subband; nothing is zero-padded.
 */
class BasebandUnpackerCPU {
public:
    BasebandUnpackerCPU(const BasebandFormat& format,
                        std::span<const SizeType> subband_groups,
                        SizeType nbin,
                        SizeType nfft,
                        SizeType noverlap,
                        int nthreads = 1);

    /// Raw samples per subband of one block (nfft * L + 2 * noverlap).
    [[nodiscard]] SizeType block_nsamps() const noexcept;
    /// Bytes of group @p igroup per block.
    [[nodiscard]] SizeType input_size(SizeType igroup) const;
    /// Complex elements of the output (nsub * nfft * 2 * nbin).
    [[nodiscard]] SizeType output_size() const noexcept;

    /// @throws std::invalid_argument unless there is one span of
    /// input_size(g) bytes per group.
    void validate(std::span<const std::span<const uint8_t>> groups) const;

    /**
     * @brief Decodes FFT block @p ifft of subband @p isub (both
     * polarisations, nbin samples each). No validation: call validate()
     * once per block of input first.
     *
     * With @p stats, also sums the block's own samples into it: [0, L) of
     * every FFT block, and the rest of the last one, so the blocks of a
     * subband count each raw sample once.
     *
     * Only the subband's first @p valid raw samples are data: later ones
     * are written as zero and left out of @p stats.
     */
    void unpack_block(
        std::span<const std::span<const uint8_t>> groups,
        SizeType isub,
        SizeType ifft,
        ComplexType* pol0,
        ComplexType* pol1,
        BasebandRawStats* stats = nullptr,
        SizeType valid = std::numeric_limits<SizeType>::max()) const noexcept;

    /**
     * @param groups One span per subband group, each input_size(g) bytes.
     * @param out output_size() complex values.
     * @throws std::invalid_argument on a size mismatch.
     */
    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<ComplexType> out) const;

private:
    BasebandFormat m_format;
    std::vector<SizeType> m_groups;
    std::vector<SizeType> m_group_offset;
    std::vector<SizeType> m_sub_group;
    std::vector<BasebandStrides> m_strides;
    SizeType m_nbin;
    SizeType m_nfft;
    SizeType m_noverlap;
    SizeType m_step{};
    SizeType m_nsamps{};
    SizeType m_nsub{};
    int m_nthreads;
    BasebandDecodeTable m_table;
    float m_level_lo{};
    float m_level_hi{};
};

} // namespace dmt::utils
