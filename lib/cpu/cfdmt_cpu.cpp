#include "dmt/algorithms/cfdmt.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>
#include <omp.h>

#include "dmt/algorithms/fdmt.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/cfdmt_common.hpp"
#include "lib/internal/engines.hpp"
#include "lib/internal/fft.hpp"
#include "lib/internal/planned_vector.hpp"
#include "lib/internal/simd_math.hpp"
#include "lib/internal/unpacker.hpp"

namespace dmt::algorithms {

namespace {

// CPU engine. Per block:
//   unpack -> forward FFT (once) -> channel noise statistics (once) ->
//   per coarse trial: fused per-channel coherent stage (gather + chirp +
//   inverse FFT + detect + normalise + trim + delay-aligned write) -> fine
//   FDMT -> crop copy of the valid output window.
class CohFDMTCpuEngine final : public detail::CohFDMTEngine {
public:
    CohFDMTCpuEngine(const plans::CohFDMTPlan& plan,
                     const detail::CohFDMTEngineConfig& cfg)
        : m_plan(plan),
          m_nthreads(std::max(1, cfg.exec.nthreads)),
          m_unpacker(plan.get_format(),
                     plan.get_subband_groups(),
                     plan.get_nbin(),
                     plan.get_nfft(),
                     plan.get_noverlap(),
                     m_nthreads),
          m_fstride(utils::fft_row_stride<ComplexType>(plan.get_nbin())),
          m_mstride(utils::fft_row_stride<ComplexType>(plan.get_mbin())),
          m_kill(cfg.kill_mask) {
        // Deferred: the working buffers and the fine FDMT wait for
        // allocate(); the tables (chirp phases, taper) are built.
        m_deferred.defer(cfg.defer_allocation);
        if (cfg.defer_allocation) {
            m_fdmt_planned =
                FDMT::estimate_memory(fdmt_plan(), true, fdmt_exec()).usage;
        } else {
            m_fdmt.emplace(fdmt_plan(), true, fdmt_exec());
        }
        const auto nchans = plan.get_nchans();
        const auto mbin   = plan.get_mbin();
        // (sub, ifft, pol) rows of m_fstride: every row stays aligned for
        // the FFT wrapper, whatever nbin.
        m_deferred.resize(m_spec,
                          plan.get_nsub() * plan.get_nfft() * 2 * m_fstride);
        m_phases_count = (2 * nchans * mbin) + (plan.get_ndm_coh() * nchans);
        if (!cfg.defer_allocation) {
            m_phases = cfdmt::make_chirp_phases(plan);
        }
        const auto& taper = plan.get_channel_taper();
        const float scale = 1.0F / static_cast<float>(plan.get_nbin());
        m_taper.resize(mbin);
        for (SizeType b = 0; b < mbin; ++b) {
            m_taper[b] = taper[b] * scale;
        }
        m_w0.assign(nchans, 1.0F);
        m_w1.assign(nchans, 1.0F);
        m_off.assign(nchans, 0.0F);
        m_live     = cfdmt::combine_masks(nchans, m_kill, {});
        m_stepwise = cfg.stepwise;
        if (cfg.stepwise) {
            const auto nf    = plan.get_fdmt_nsamps();
            const auto& offs = plan.get_row_offsets();
            m_search_off.resize(offs.size());
            for (SizeType r = 0; r < offs.size(); ++r) {
                m_search_off[r] = (r * nf) + offs[r];
            }
            m_search_lag.assign(offs.size(), 0);
        }
        m_raw_stats.resize(plan.get_nsub() * plan.get_nfft());
        if (plan.get_config().normalize) {
            m_deferred.assign(m_power,
                              plan.get_nsub() * plan.get_nfft() *
                                  plan.get_n_p() * kPowerSlots,
                              0.0F);
            m_chpow.assign(nchans * 2, 0.0F);
        }
        m_deferred.resize(m_waterfall, nchans * plan.get_fdmt_nsamps());
        // The fine FDMT keeps its own levels: only its root output here.
        m_deferred.resize(m_fdmt_out, fdmt_plan().get_dmt_size());
        // Inverse transforms of up to kChunk FFT blocks (both pols) per call.
        const auto lc   = mbin - (2 * (plan.get_noverlap() / plan.get_n_p()));
        const auto nwin = ((plan.get_fdmt_nsamps() + lc - 1) / lc) + 1;
        m_chunk         = std::min<SizeType>(kChunk, nwin);
        if (!cfg.defer_allocation) {
            create_fft_plans();
        }
        // Per thread: chirp (mbin) + two pol rows (2 * mstride).
        m_deferred.resize(m_scratch,
                          static_cast<SizeType>(m_nthreads) * scratch_stride());
    }

    void allocate() override {
        if (m_fdmt) {
            return;
        }
        const auto planned = memory_usage();
        create_fft_plans();
        m_deferred.materialize();
        if (m_phases.base.empty()) {
            m_phases = cfdmt::make_chirp_phases(m_plan);
        }
        m_fdmt.emplace(fdmt_plan(), true, fdmt_exec());
        const auto got = memory_usage();
        if (got.spectrum != planned.spectrum ||
            got.waterfall != planned.waterfall || got.fdmt != planned.fdmt ||
            got.workspace != planned.workspace) {
            throw std::logic_error(
                "CohFDMT (cpu): allocated memory differs from the plan");
        }
    }

    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<float> dmt,
                 const CohFDMTMask& mask,
                 std::span<const SizeType> valid) override {
        if (dmt.size() < m_plan.get_dmt_size()) {
            throw std::invalid_argument(fmt::format(
                "CohFDMT: dmt buffer too small. Expected at least {} "
                "(get_dmt_size()), got {}",
                m_plan.get_dmt_size(), dmt.size()));
        }
        prepare(groups, mask, valid);
        const auto ndm_coh = m_plan.get_ndm_coh();
        for (SizeType k = 0; k < ndm_coh; ++k) {
            static_cast<void>(trial(k));
            crop_rows(k, dmt);
        }
    }

    void prepare(std::span<const std::span<const uint8_t>> groups,
                 const CohFDMTMask& mask,
                 std::span<const SizeType> valid) override {
        m_unpacker.validate(groups);
        auto keep =
            cfdmt::combine_masks(m_plan.get_nchans(), m_kill, mask.channel);
        const auto notch = cfdmt::make_notch_intervals(m_plan, mask.notch);
        cfdmt::apply_notch_bw_frac(m_plan, notch, keep);
        m_valid.assign(valid.begin(), valid.end());
        m_prepared = false;
        front_end(groups, keep, notch, valid);
        m_has_stats = true;
        m_prepared  = true;
    }

    [[nodiscard]] std::span<const float> trial(SizeType k) override {
        if (!m_prepared) {
            throw std::logic_error("CohFDMT: trial() before prepare()");
        }
        if (k >= m_plan.get_ndm_coh()) {
            throw std::out_of_range(
                fmt::format("CohFDMT: coarse trial {} out of range [0, {})", k,
                            m_plan.get_ndm_coh()));
        }
        // No reset_history(): the FDMT window's lead-in keeps its history
        // out of every cropped output (see CohFDMTPlan).
        coherent_trial(k);
        // The facade allocates every engine it executes.
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        m_fdmt->execute(m_waterfall, m_fdmt_out);
        return m_fdmt_out;
    }

    [[nodiscard]] const SizeType* search_row_offsets() const noexcept override {
        return m_search_off.empty() ? nullptr : m_search_off.data();
    }
    [[nodiscard]] const uint64_t* search_row_lags() const noexcept override {
        return m_search_lag.empty() ? nullptr : m_search_lag.data();
    }

    [[nodiscard]] plans::CohFDMTMemoryUsage
    memory_usage() const noexcept override {
        const auto fdmt_mem =
            m_fdmt ? m_fdmt->get_memory_usage() : m_fdmt_planned;
        const auto& d = m_deferred;
        // Stepwise (CohFDMTBoxcar): trials are read in place, no result.
        const SizeType output =
            m_stepwise ? 0 : m_plan.get_dmt_size() * sizeof(float);
        return {.spectrum  = d.size(m_spec) * sizeof(ComplexType),
                .waterfall = d.size(m_waterfall) * sizeof(float),
                .fdmt = fdmt_mem.total() + (d.size(m_fdmt_out) * sizeof(float)),
                .workspace =
                    (m_phases_count * sizeof(uint64_t)) +
                    (d.size(m_scratch) * sizeof(ComplexType)) +
                    ((d.size(m_power) + m_w0.size() + m_w1.size() +
                      m_off.size() + m_chpow.size() + m_taper.size()) *
                     sizeof(float)) +
                    m_live.size() + m_kill.size() +
                    (m_search_off.size() * sizeof(SizeType)) +
                    (m_search_lag.size() * sizeof(uint64_t)) +
                    (m_raw_stats.size() * sizeof(utils::BasebandRawStats)),
                .output = output};
    }

    [[nodiscard]] CohFDMTBlockStats block_stats() override {
        if (!m_has_stats) {
            return cfdmt::empty_block_stats(m_plan);
        }
        const auto nsub = m_plan.get_nsub();
        const auto nfft = m_plan.get_nfft();
        std::vector<utils::BasebandRawStats> sub(nsub);
        for (SizeType s = 0; s < nsub; ++s) {
            for (SizeType j = 0; j < nfft; ++j) {
                const auto& t = m_raw_stats[(s * nfft) + j];
                for (SizeType p = 0; p < 2; ++p) {
                    sub[s].clips[p] += t.clips[p];
                    sub[s].sum_re[p] += t.sum_re[p];
                    sub[s].sum_im[p] += t.sum_im[p];
                    sub[s].power[p] += t.power[p];
                }
            }
        }
        return cfdmt::make_block_stats(m_plan, sub, m_chpow, m_live, m_valid);
    }

    void block_live(std::span<uint8_t> live, Stream /*stream*/) override {
        if (live.size() != m_live.size()) {
            throw std::invalid_argument(
                fmt::format("CohFDMT: block_live() takes {} entries, got {}",
                            m_live.size(), live.size()));
        }
        std::ranges::copy(m_live, live.begin());
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return Backend::kCPU;
    }

private:
    void create_fft_plans() {
        m_fwd.emplace(utils::FFTKind::kC2CForward, m_plan.get_nbin(), 2,
                      m_fstride, m_fstride);
        for (SizeType n = 1; n <= m_chunk; ++n) {
            m_inv.emplace_back(utils::FFTKind::kC2CBackward, m_plan.get_mbin(),
                               2 * n, m_mstride, m_mstride);
        }
    }

    const plans::CohFDMTPlan& m_plan; // owned by the CohFDMT facade
    // The last call's raw samples per subband that are data (empty: all).
    std::vector<SizeType> m_valid;
    bool m_prepared{false};  // a block's front end ran (trial() may run)
    bool m_has_stats{false}; // at least one block completed front_end()
    bool m_stepwise{false};  // CohFDMTEngineConfig::stepwise: no result
    // CohFDMTEngineConfig::stepwise: search_row_offsets() / lags.
    std::vector<SizeType> m_search_off;
    std::vector<uint64_t> m_search_lag;
    int m_nthreads;
    static constexpr SizeType kChunk = 8;
    // Power partials per (sub, ifft, chan): |X0|^2, |X1|^2, X0 conj(X1).
    static constexpr SizeType kPowerSlots = 4;

    utils::BasebandUnpackerCPU m_unpacker;
    SizeType m_fstride; // spectrum row pitch (>= nbin, aligned)
    /// Both pols of one FFT block; empty, as m_inv, until allocated.
    std::optional<utils::FFTWRowPlan> m_fwd;
    SizeType m_mstride;
    std::optional<algorithms::FDMT> m_fdmt; // built by allocate() if deferred
    FDMTMemoryUsage m_fdmt_planned{};       // its estimate until then
    SizeType m_chunk{1};
    std::vector<utils::FFTWRowPlan> m_inv; // [n - 1]: 2 * n inverse rows

    utils::FFTVector<ComplexType> m_spec; // (sub, ifft, pol, m_fstride)
    std::vector<float> m_power; // (sub, ifft, chan, kPowerSlots) partials
    cfdmt::ChirpPhases m_phases;
    SizeType m_phases_count{0};
    std::vector<float> m_taper;  // channel response / nbin
    std::vector<uint8_t> m_kill; // constructor mask (empty: keep all)
    // Per channel of the last block: out = w0 |y0|^2 + w1 |y1|^2 - off
    // (cfdmt::channel_norm), whether it is searched, and (normalize) the
    // mean power of each polarisation.
    std::vector<float> m_w0;
    std::vector<float> m_w1;
    std::vector<float> m_off;
    std::vector<uint8_t> m_live;
    std::vector<float> m_chpow;
    std::vector<utils::BasebandRawStats> m_raw_stats; // (sub, ifft)
    std::vector<float> m_waterfall;                   // (nchans, fdmt_nsamps)
    std::vector<float> m_fdmt_out;
    utils::FFTVector<ComplexType> m_scratch;
    /// Working buffers a deferred construction sized for allocate().
    planned::HostPlan m_deferred;

    // The fine FDMT's plan, shared by all coarse trials.
    [[nodiscard]] const plans::FDMTPlan& fdmt_plan() const noexcept {
        return m_plan.get_fdmt_plan();
    }

    [[nodiscard]] Exec fdmt_exec() const noexcept {
        return Exec::cpu(m_nthreads);
    }

    [[nodiscard]] SizeType scratch_stride() const noexcept {
        return m_mstride * (1 + (2 * m_chunk));
    }

    // Offset of channel ichan's first bin in the unshifted spectrum: the
    // fftshift is folded into the gather index.
    [[nodiscard]] SizeType bin_offset(SizeType ichan) const noexcept {
        const auto nbin = m_plan.get_nbin();
        return ((ichan * m_plan.get_mbin()) + (nbin / 2)) % nbin;
    }

    // Fused front end, one task per (subband, FFT block): unpack both
    // polarisations (summing the raw statistics), forward transform them in
    // place while they are in cache, zero the notched bins and (if
    // normalising) accumulate each channel's filtered powers.
    //
    // Per channel the mean power of each polarisation after the channel
    // filter is m_p = E|y_p|^2 = sum_b |c_b|^2 |X_p(b)|^2 and their cross
    // power c = sum_b |c_b|^2 X_0(b) conj(X_1(b)) (Parseval; independent of
    // the chirp phase, so shared by all coarse trials); cfdmt::channel_norm
    // turns them into the channel's weights.
    void front_end(std::span<const std::span<const uint8_t>> groups,
                   std::span<const uint8_t> keep,
                   std::span<const cfdmt::NotchInterval> notch,
                   std::span<const SizeType> valid) {
        const auto nchans    = m_plan.get_nchans();
        const auto n_p       = m_plan.get_n_p();
        const auto nsub      = m_plan.get_nsub();
        const auto nfft      = m_plan.get_nfft();
        const auto nbin      = m_plan.get_nbin();
        const auto mbin      = m_plan.get_mbin();
        const auto fstride   = m_fstride;
        const bool norm      = m_plan.get_config().normalize;
        const bool remove_dc = m_plan.get_config().remove_dc;
        // Notch intervals of subband s: [first[s], first[s + 1]).
        std::vector<SizeType> first(nsub + 1, notch.size());
        for (SizeType i = notch.size(); i-- > 0;) {
            first[notch[i].isub] = i;
        }
        for (SizeType s = nsub; s-- > 0;) {
            first[s] = std::min(first[s], first[s + 1]);
        }
        ComplexType* spec  = m_spec.data();
        const float* taper = m_taper.data();
        float* power       = m_power.data();
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
        for (SizeType task = 0; task < nsub * nfft; ++task) {
            ComplexType* row0   = spec + (task * 2 * fstride);
            ComplexType* row1   = row0 + fstride;
            const SizeType isub = task / nfft;
            m_raw_stats[task]   = {};
            m_unpacker.unpack_block(
                groups, isub, task % nfft, row0, row1, &m_raw_stats[task],
                valid.empty() ? std::numeric_limits<SizeType>::max()
                              : valid[isub]);
            // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
            m_fwd->c2c(row0);
            if (remove_dc) {
                row0[0] = ComplexType{};
                row1[0] = ComplexType{};
            }
            for (SizeType i = first[isub]; i < first[isub + 1]; ++i) {
                std::fill(row0 + notch[i].lo, row0 + notch[i].hi,
                          ComplexType{});
                std::fill(row1 + notch[i].lo, row1 + notch[i].hi,
                          ComplexType{});
            }
            if (!norm) {
                continue;
            }
            const auto* x0 = reinterpret_cast<const float*>(row0);
            const auto* x1 = reinterpret_cast<const float*>(row1);
            for (SizeType ichan = 0; ichan < n_p; ++ichan) {
                const SizeType off     = bin_offset(ichan);
                const SizeType head    = std::min(mbin, nbin - off);
                float acc[kPowerSlots] = {};
                // Bins [0, head) from off, the rest from the row start.
                const auto sum = [&](SizeType b0, SizeType b1, SizeType at) {
                    // Zero-based unit-stride walk (an index of the form
                    // at + b - b0 makes GCC fall back to gathers).
                    const float* __restrict__ a = x0 + (2 * at);
                    const float* __restrict__ y = x1 + (2 * at);
                    const float* __restrict__ w = taper + b0;
                    const SizeType len          = b1 - b0;
                    float p0                    = 0.0F;
                    float p1                    = 0.0F;
                    float cr                    = 0.0F;
                    float ci                    = 0.0F;
#pragma omp simd reduction(+ : p0, p1, cr, ci)
                    for (SizeType i = 0; i < len; ++i) {
                        const float w2 = w[i] * w[i];
                        const float ar = a[2 * i];
                        const float ai = a[(2 * i) + 1];
                        const float br = y[2 * i];
                        const float bi = y[(2 * i) + 1];
                        p0 += w2 * ((ar * ar) + (ai * ai));
                        p1 += w2 * ((br * br) + (bi * bi));
                        cr += w2 * ((ar * br) + (ai * bi));
                        ci += w2 * ((ai * br) - (ar * bi));
                    }
                    acc[0] += p0;
                    acc[1] += p1;
                    acc[2] += cr;
                    acc[3] += ci;
                };
                sum(0, head, off);
                sum(head, mbin, 0);
                std::copy_n(acc, kPowerSlots,
                            power + (((task * n_p) + ichan) * kPowerSlots));
            }
        }
        if (!norm) {
            m_live.assign(keep.begin(), keep.end());
            return;
        }
        // FFT blocks' worth of data per subband (nfft for a whole block).
        std::vector<double> nblocks(nsub, static_cast<double>(nfft));
        if (!valid.empty()) {
            const auto step = m_plan.get_nbin() - (2 * m_plan.get_noverlap());
            for (SizeType s = 0; s < nsub; ++s) {
                nblocks[s] =
                    cfdmt::valid_fft_blocks(valid[s], nfft, step, nbin);
            }
        }
        for (SizeType c = 0; c < nchans; ++c) {
            const SizeType isub   = c / n_p;
            const SizeType ichan  = c % n_p;
            double m[kPowerSlots] = {};
            for (SizeType j = 0; j < nfft; ++j) {
                const float* pw =
                    power +
                    (((((isub * nfft) + j) * n_p) + ichan) * kPowerSlots);
                for (SizeType q = 0; q < kPowerSlots; ++q) {
                    m[q] += static_cast<double>(pw[q]);
                }
            }
            for (auto& v : m) {
                v = nblocks[isub] > 0.0 ? v / nblocks[isub] : 0.0;
            }
            const auto cn =
                cfdmt::channel_norm(m[0], m[1], m[2], m[3], keep[c] != 0);
            m_w0[c]            = cn.w0;
            m_w1[c]            = cn.w1;
            m_off[c]           = cn.off;
            m_live[c]          = cn.live ? 1 : 0;
            m_chpow[2 * c]     = static_cast<float>(m[0]);
            m_chpow[2 * c + 1] = static_cast<float>(m[1]);
        }
    }

    // Aligned waterfall of coarse trial k: row c holds channel c's detected
    // intensity at aligned times [a, a + fdmt_nsamps) (a = the plan's FDMT
    // window start), i.e. channel samples m = t - S_c(k); samples outside the
    // block are zero.
    void coherent_trial(SizeType k) {
        const auto nchans = m_plan.get_nchans();
        const auto n_p    = m_plan.get_n_p();
        const auto nfft   = m_plan.get_nfft();
        const auto nbin   = m_plan.get_nbin();
        const auto mbin   = m_plan.get_mbin();
        const auto fs     = m_fstride;
        const auto novc   = m_plan.get_noverlap() / n_p;
        const auto lc     = mbin - (2 * novc);
        const auto msamp  = static_cast<IndexType>(m_plan.get_msamp());
        const auto nf     = static_cast<IndexType>(m_plan.get_fdmt_nsamps());
        const auto a      = m_plan.get_fdmt_window_start();
        const auto shifts = m_plan.get_channel_shifts(k);
        const bool norm   = m_plan.get_config().normalize;
        const auto kk     = static_cast<uint64_t>(k);
        const ComplexType* spec  = m_spec.data();
        ComplexType* scratch_all = m_scratch.data();
        const SizeType sstride   = scratch_stride();
        const SizeType ms        = m_mstride;

#pragma omp parallel for num_threads(m_nthreads) schedule(dynamic, 4)
        for (SizeType c = 0; c < nchans; ++c) {
            ComplexType* scratch =
                scratch_all +
                (static_cast<SizeType>(omp_get_thread_num()) * sstride);
            ComplexType* chirp = scratch;
            ComplexType* rows  = scratch + ms; // (block, pol) rows
            float* row = m_waterfall.data() + (c * static_cast<SizeType>(nf));
            const IndexType s    = shifts[c];
            const IndexType m_lo = std::max<IndexType>(0, a - s);
            const IndexType m_hi = std::min<IndexType>(msamp, a + nf - s);
            if (m_lo >= m_hi || m_live[c] == 0) {
                std::fill_n(row, nf, 0.0F);
                continue;
            }
            // Zero the parts of the window outside the block.
            std::fill_n(row, m_lo + s - a, 0.0F);
            std::fill(row + (m_hi + s - a), row + nf, 0.0F);

            // Chirp of trial k for this channel.
            const uint64_t* base = m_phases.base.data() + (c * mbin);
            const uint64_t* inc  = m_phases.inc.data() + (c * mbin);
            const uint64_t ramp  = m_phases.ramp[(kk * nchans) + c];
            const float* taper   = m_taper.data();
#pragma omp simd
            for (SizeType b = 0; b < mbin; ++b) {
                float sn = 0.0F;
                float cs = 0.0F;
                simd::sincos_turns(cfdmt::turn_of(cfdmt::chirp_turns(
                                       base[b], inc[b], ramp, kk, b, mbin)),
                                   sn, cs);
                chirp[b] = {taper[b] * cs, taper[b] * sn};
            }

            const SizeType isub = c / n_p;
            const SizeType off  = bin_offset(c % n_p);
            const SizeType head = std::min(mbin, nbin - off); // before wrap
            const float w0      = m_w0[c];
            const float w1      = m_w1[c];
            const float wo      = m_off[c];
            const auto j_first  = static_cast<SizeType>(m_lo) / lc;
            const auto j_last   = static_cast<SizeType>(m_hi - 1) / lc;
            for (SizeType j0 = j_first; j0 <= j_last; j0 += m_chunk) {
                const SizeType nj = std::min(m_chunk, j_last + 1 - j0);
                for (SizeType q = 0; q < nj; ++q) {
                    const ComplexType* x =
                        spec + ((((isub * nfft) + j0 + q) * 2) * fs);
                    gather(x + off, x, chirp, rows + (2 * q * ms), head, mbin);
                    gather(x + fs + off, x + fs, chirp,
                           rows + (((2 * q) + 1) * ms), head, mbin);
                }
                m_inv[nj - 1].c2c(rows);
                for (SizeType q = 0; q < nj; ++q) {
                    // Kept samples of block j: channel samples [j lc,
                    // (j + 1) lc) from inverse-FFT bins [novc, novc + lc).
                    const auto m0       = static_cast<IndexType>((j0 + q) * lc);
                    const IndexType beg = std::max(m_lo, m0);
                    const IndexType end =
                        std::min(m_hi, m0 + static_cast<IndexType>(lc));
                    if (beg >= end) {
                        continue;
                    }
                    const auto first = novc + static_cast<SizeType>(beg - m0);
                    // Window index beg + s - a >= 0 (beg >= m_lo); form it
                    // before the pointer (row + (s - a) can lie before row).
                    detect(reinterpret_cast<const float*>(rows + (2 * q * ms) +
                                                          first),
                           reinterpret_cast<const float*>(
                               rows + (((2 * q) + 1) * ms) + first),
                           row + (beg + s - a),
                           static_cast<SizeType>(end - beg), norm, w0, w1, wo);
                }
            }
        }
    }

    // dst[i] = w0 |y0[i]|^2 + w1 |y1[i]|^2 - off (normalised), else
    // |y0[i]|^2 + |y1[i]|^2; i < n (interleaved complex y).
    static void detect(const float* __restrict__ y0,
                       const float* __restrict__ y1,
                       float* __restrict__ dst,
                       SizeType n,
                       bool norm,
                       float w0,
                       float w1,
                       float off) noexcept {
        if (!norm) {
#pragma omp simd
            for (SizeType i = 0; i < n; ++i) {
                dst[i] = (y0[2 * i] * y0[2 * i]) +
                         (y0[(2 * i) + 1] * y0[(2 * i) + 1]) +
                         (y1[2 * i] * y1[2 * i]) +
                         (y1[(2 * i) + 1] * y1[(2 * i) + 1]);
            }
            return;
        }
#pragma omp simd
        for (SizeType i = 0; i < n; ++i) {
            const float a =
                (y0[2 * i] * y0[2 * i]) + (y0[(2 * i) + 1] * y0[(2 * i) + 1]);
            const float b =
                (y1[2 * i] * y1[2 * i]) + (y1[(2 * i) + 1] * y1[(2 * i) + 1]);
            dst[i] = ((a * w0) + (b * w1)) - off;
        }
    }

    // dst[b] = src[(off + b) mod nbin] * chirp[b]: bins [0, head) come from
    // src_off, the rest wrap to the start of the row.
    static void gather(const ComplexType* src_off,
                       const ComplexType* src_row,
                       const ComplexType* chirp,
                       ComplexType* dst,
                       SizeType head,
                       SizeType mbin) noexcept {
        const auto* s = reinterpret_cast<const float*>(src_off);
        const auto* w = reinterpret_cast<const float*>(src_row);
        const auto* h = reinterpret_cast<const float*>(chirp);
        auto* d       = reinterpret_cast<float*>(dst);
#pragma omp simd
        for (SizeType b = 0; b < head; ++b) {
            const float xr = s[2 * b];
            const float xi = s[(2 * b) + 1];
            const float hr = h[2 * b];
            const float hi = h[(2 * b) + 1];
            d[2 * b]       = (xr * hr) - (xi * hi);
            d[(2 * b) + 1] = (xr * hi) + (xi * hr);
        }
#pragma omp simd
        for (SizeType b = head; b < mbin; ++b) {
            const SizeType q = b - head;
            const float xr   = w[2 * q];
            const float xi   = w[(2 * q) + 1];
            const float hr   = h[2 * b];
            const float hi   = h[(2 * b) + 1];
            d[2 * b]         = (xr * hr) - (xi * hi);
            d[(2 * b) + 1]   = (xr * hi) + (xi * hr);
        }
    }

    // Row r of trial k: the FDMT output row from its reference offset.
    void crop_rows(SizeType k, std::span<float> dmt) const {
        const auto nfine = m_plan.get_ndm_fine();
        const auto nout  = m_plan.get_output_nsamps();
        const auto nf    = m_plan.get_fdmt_nsamps();
        const auto& offs = m_plan.get_row_offsets();
        const float* src = m_fdmt_out.data();
        float* dst       = dmt.data() + (k * nfine * nout);
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
        for (SizeType r = 0; r < nfine; ++r) {
            std::copy_n(src + (r * nf) + offs[r], nout, dst + (r * nout));
        }
    }
};

} // namespace

std::unique_ptr<detail::CohFDMTEngine>
detail::make_cfdmt_cpu(const plans::CohFDMTPlan& plan,
                       const detail::CohFDMTEngineConfig& cfg) {
    return std::make_unique<CohFDMTCpuEngine>(plan, cfg);
}

} // namespace dmt::algorithms
