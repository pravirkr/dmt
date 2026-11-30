#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/baseband.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/baseband_layout.hpp"
#include "dmt/dm_utils.hpp"
#include "dmt/fdmt_box_weights.hpp"
#include "dmt/logging.hpp"

namespace dmt::plans {

namespace {

constexpr double kHzPerMHz = 1.0E6;

// Channel response: a steep Butterworth-like edge at 0.47 of the channel
// width (as in cdmt), sampled on the mbin DC-centred bins of a channel.
std::vector<float> make_channel_taper(SizeType mbin) {
    std::vector<float> taper(mbin);
    for (SizeType b = 0; b < mbin; ++b) {
        const double x =
            (static_cast<double>(b) - (static_cast<double>(mbin) / 2.0)) /
            static_cast<double>(mbin);
        taper[b] =
            static_cast<float>(1.0 / std::sqrt(1.0 + std::pow(x / 0.47, 80.0)));
    }
    return taper;
}

// Half-length (channel samples) of the channel filter's impulse response
// holding all but @p leakage of its energy. Independent of mbin for mbin >>
// 1, so it is measured on a reference length.
SizeType taper_ringing_length(double leakage) {
    constexpr SizeType kRef = 1024;
    const auto taper        = make_channel_taper(kRef);
    std::vector<double> energy((kRef / 2) + 1, 0.0);
    double total = 0.0;
    for (SizeType t = 0; t <= kRef / 2; ++t) {
        std::complex<double> h{0.0, 0.0};
        for (SizeType b = 0; b < kRef; ++b) {
            const double ang = 2.0 * std::numbers::pi *
                               static_cast<double>(b * t % kRef) /
                               static_cast<double>(kRef);
            h += static_cast<double>(taper[b]) *
                 std::complex<double>(std::cos(ang), std::sin(ang));
        }
        // Lags +t and -t (except t = 0 and t = kRef / 2).
        const double mult = (t == 0 || t == kRef / 2) ? 1.0 : 2.0;
        energy[t]         = mult * std::norm(h);
        total += energy[t];
    }
    double tail = total;
    for (SizeType t = 0; t <= kRef / 2; ++t) {
        tail -= energy[t];
        if (tail < leakage * total) {
            return t + 1;
        }
    }
    return kRef / 2;
}

// 7-smooth integer nearest to x (>= 1); ties go down.
SizeType nearest_smooth7(double x) {
    const auto lo0 = static_cast<SizeType>(std::max(1.0, std::floor(x)));
    SizeType lo    = lo0;
    while (lo > 1 && !utils::is_smooth7(lo)) {
        --lo;
    }
    SizeType hi = std::max<SizeType>(1, static_cast<SizeType>(std::ceil(x)));
    while (!utils::is_smooth7(hi)) {
        ++hi;
    }
    return (x - static_cast<double>(lo) <= static_cast<double>(hi) - x) ? lo
                                                                        : hi;
}

// Dispersion delay (s) between frequencies f_lo < f_hi (MHz) at DM dm.
double disp_delay(double dm, double f_lo, double f_hi) {
    return kDispConst * dm * ((1.0 / (f_lo * f_lo)) - (1.0 / (f_hi * f_hi)));
}

// a + b, rejecting a sum SizeType cannot hold.
SizeType checked_add(SizeType a, SizeType b, std::string_view what) {
    if (b > std::numeric_limits<SizeType>::max() - a) {
        throw std::invalid_argument(fmt::format(
            "CohFDMT: {} ({} + {}) overflows the index type", what, a, b));
    }
    return a + b;
}

// a * b, rejecting a product SizeType cannot hold.
SizeType checked_mul(SizeType a, SizeType b, std::string_view what) {
    if (a != 0 && b > std::numeric_limits<SizeType>::max() / a) {
        throw std::invalid_argument(fmt::format(
            "CohFDMT: {} ({} x {}) overflows the index type", what, a, b));
    }
    return a * b;
}

SizeType ceil_to(SizeType v, SizeType m) {
    const SizeType rem = v % m;
    return rem == 0 ? v : checked_add(v, m - rem, "aligned size");
}

// Autocorrelation sum A(tau) of the per-channel weights of an FDMT row: a
// box of s samples (box smearing) convolved with the boxcar of w samples.
// A = tri_s * tri_w evaluated at tau (tri_n(u) = max(0, n - |u|)).
double window_autocorr(IndexType s, IndexType w, IndexType tau) {
    double acc = 0.0;
    for (IndexType u = -(s - 1); u <= s - 1; ++u) {
        const auto tw = w - std::abs(tau - u);
        if (tw > 0) {
            acc +=
                static_cast<double>(s - std::abs(u)) * static_cast<double>(tw);
        }
    }
    return acc;
}

} // namespace

class CohFDMTPlan::Impl {
public:
    explicit Impl(CohFDMTConfig config) : m_cfg(std::move(config)) {
        validate();
        configure();
    }
    Impl(const Impl&)            = default;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&)                 = delete;
    Impl& operator=(Impl&&)      = delete;
    ~Impl()                      = default;

    // --- getters ---
    const CohFDMTConfig& config() const noexcept { return m_cfg; }
    float f_min() const noexcept { return m_f_min; }
    float f_max() const noexcept { return m_f_max; }
    double tbin() const noexcept { return m_tbin; }
    SizeType n_p() const noexcept { return m_n_p; }
    SizeType nchans() const noexcept { return m_nchans; }
    float bw_chan() const noexcept { return m_bw_chan; }
    float tsamp() const noexcept { return m_tsamp; }
    float f_ref() const noexcept { return m_f_min; }
    SizeType nbin() const noexcept { return m_nbin; }
    SizeType mbin() const noexcept { return m_mbin; }
    SizeType noverlap() const noexcept { return m_noverlap; }
    SizeType nfft() const noexcept { return m_nfft; }
    SizeType block_nsamps() const noexcept { return m_block_nsamps; }
    SizeType stride_nsamps() const noexcept { return m_nout * m_n_p; }
    SizeType msamp() const noexcept { return m_msamp; }
    SizeType nout() const noexcept { return m_nout; }
    double output_time_offset() const noexcept {
        return static_cast<double>(m_noverlap + (m_max_delay * m_n_p)) * m_tbin;
    }
    const std::vector<SizeType>& groups() const noexcept { return m_groups; }
    SizeType input_size(SizeType igroup) const {
        if (igroup >= m_groups.size()) {
            throw std::out_of_range(
                fmt::format("CohFDMTPlan: group {} out of range [0, {})",
                            igroup, m_groups.size()));
        }
        return utils::baseband_block_bytes(m_cfg.format, m_block_nsamps,
                                           m_groups[igroup]);
    }
    const std::vector<float>& dm_grid_coh() const noexcept {
        return m_dm_grid_coh;
    }
    float dm_step_coh() const noexcept { return m_dm_step_coh; }
    SizeType ndm_fine() const noexcept { return fdmt_plan().get_dmt_ndms(); }
    SizeType fine_dt_max() const noexcept { return m_fine_dt_max; }
    const std::vector<float>& dm_grid_final() const noexcept {
        return m_dm_grid_final;
    }
    SizeType max_delay() const noexcept { return m_max_delay; }
    SizeType fdmt_nsamps() const noexcept {
        return m_nout + (2 * m_fine_dt_max) + m_fdmt_margin;
    }
    IndexType fdmt_window_start() const noexcept {
        return static_cast<IndexType>(m_max_delay) -
               static_cast<IndexType>(m_fine_dt_max + m_fdmt_margin);
    }
    std::span<const IndexType> channel_shifts(SizeType idm) const {
        if (idm >= m_dm_grid_coh.size()) {
            throw std::out_of_range(
                fmt::format("CohFDMTPlan: coarse trial {} out of range [0, {})",
                            idm, m_dm_grid_coh.size()));
        }
        return {m_shifts.data() + (idm * m_nchans), m_nchans};
    }
    const std::vector<SizeType>& row_offsets() const noexcept {
        return m_row_offsets;
    }
    float intra_channel_smear() const noexcept { return m_intra_smear; }
    SizeType dmt_size() const noexcept {
        return m_dm_grid_final.size() * m_nout;
    }
    const std::vector<float>& taper() const noexcept { return m_taper; }
    const FDMTPlan& fdmt_plan() const noexcept {
        // Set by configure(), in the constructor.
        return *m_fdmt_plan; // NOLINT(bugprone-unchecked-optional-access)
    }

    std::vector<double> lag_correlation(SizeType max_lag) const {
        // Detected noise of a complex Gaussian channel: Cov(I_t, I_t+tau) is
        // proportional to |rho_tau|^2, rho the autocorrelation of the
        // channel response |H|^2 (circular over mbin; beyond mbin / 2 it is
        // negligible and set to 0).
        std::vector<double> r(max_lag + 1, 0.0);
        double norm = 0.0;
        for (const float w : m_taper) {
            norm += static_cast<double>(w) * static_cast<double>(w);
        }
        const SizeType lag_end = std::min(max_lag, m_mbin / 2);
        for (SizeType tau = 0; tau <= lag_end; ++tau) {
            std::complex<double> acc{0.0, 0.0};
            for (SizeType b = 0; b < m_mbin; ++b) {
                const double w2  = static_cast<double>(m_taper[b]) *
                                   static_cast<double>(m_taper[b]);
                const double ang = 2.0 * std::numbers::pi *
                                   static_cast<double>((b * tau) % m_mbin) /
                                   static_cast<double>(m_mbin);
                acc += w2 * std::complex<double>(std::cos(ang), std::sin(ang));
            }
            r[tau] = std::norm(acc) / (norm * norm);
        }
        return r;
    }

    std::vector<float> variance_grid(SizeType boxcar_width) const {
        if (boxcar_width == 0) {
            throw std::invalid_argument("boxcar_width must be greater than 0");
        }
        const auto smearing = fdmt_plan().get_smearing_grid_final();
        const auto nfine    = ndm_fine();
        const auto w        = static_cast<IndexType>(boxcar_width);
        IndexType s_max     = 1;
        for (const float v : smearing) {
            s_max = std::max(s_max, static_cast<IndexType>(std::lround(v)) + 1);
        }
        const auto r = lag_correlation(static_cast<SizeType>(s_max + w));
        // Variance of one channel's window (unit-variance correlated
        // samples), cached per smearing length.
        std::map<IndexType, double> cache;
        const auto channel_var = [&](IndexType s) {
            const auto it = cache.find(s);
            if (it != cache.end()) {
                return it->second;
            }
            double v = window_autocorr(s, w, 0);
            for (IndexType tau = 1; tau < s + w - 1; ++tau) {
                v += 2.0 * r[static_cast<SizeType>(tau)] *
                     window_autocorr(s, w, tau);
            }
            cache.emplace(s, v);
            return v;
        };
        std::vector<float> fine(nfine);
        for (SizeType i = 0; i < nfine; ++i) {
            double var = 0.0;
            for (SizeType c = 0; c < m_nchans; ++c) {
                const auto s = static_cast<IndexType>(
                                   std::lround(smearing[(i * m_nchans) + c])) +
                               1;
                const double weight = box_weight(s);
                var += weight * weight * channel_var(s);
            }
            fine[i] = static_cast<float>(var);
        }
        return tile_fine(fine);
    }

    // DC gain of every row: the output for a unit constant input, sum over
    // channels of box weight x box length (~ nchans with box means).
    std::vector<float> count_grid() const {
        const auto smearing = fdmt_plan().get_smearing_grid_final();
        const auto nfine    = ndm_fine();
        std::vector<float> fine(nfine, 0.0F);
        for (SizeType i = 0; i < nfine; ++i) {
            double count = 0.0;
            for (SizeType c = 0; c < m_nchans; ++c) {
                const auto s = static_cast<IndexType>(
                                   std::lround(smearing[(i * m_nchans) + c])) +
                               1;
                count += box_weight(s) * static_cast<double>(s);
            }
            fine[i] = static_cast<float>(count);
        }
        return tile_fine(fine);
    }

    // Effective level-0 weight round(2^b / L) * 2^-b of the fine FDMT's box
    // of L samples (the FDMT runs with box smearing; fdmt_box_weights.hpp).
    double box_weight(IndexType box_len) const {
        const auto bits = fdmt_plan().get_box_fraction_bits();
        return std::ldexp(static_cast<double>(algorithms::detail::box_weight(
                              static_cast<SizeType>(box_len), bits)),
                          -static_cast<int>(bits));
    }

    CohFDMTMemoryUsage memory_estimate() const noexcept {
        const SizeType spectrum  = spectrum_bytes(m_nfft);
        const SizeType waterfall = m_nchans * fdmt_nsamps() * sizeof(float);
        // One working level and the root output of the fine FDMT.
        const SizeType fdmt =
            ((fdmt_plan().get_buffer_size() + fdmt_plan().get_dmt_size()) *
             sizeof(float)) +
            (m_nchans * m_fine_dt_max * sizeof(float));
        const SizeType workspace =
            (m_nchans * m_mbin * 2 * sizeof(unsigned long long)) +
            (m_shifts.size() * sizeof(IndexType)) +
            (m_nchans * 2 * sizeof(float));
        return {.spectrum  = spectrum,
                .waterfall = waterfall,
                .fdmt      = fdmt,
                .workspace = workspace,
                .output    = dmt_size() * sizeof(float)};
    }

    std::string summary() const {
        const auto mib = [](SizeType bytes) {
            return static_cast<double>(bytes) / (1024.0 * 1024.0);
        };
        const auto mem  = memory_estimate();
        std::string out = "*** CohFDMT Plan Summary ***\n";
        out += fmt::format(
            "Band: {:.4f}-{:.4f} MHz, {} subbands x {:.6f} MHz ({} group(s)), "
            "tbin {:.4g} s\n",
            m_f_min, m_f_max, m_cfg.nsub, m_cfg.bw_sub, m_groups.size(),
            m_tbin);
        out += fmt::format(
            "Input: {} order, {}-bit {}, {} subbands, {} sideband, {:.1f} MiB "
            "per block\n",
            m_cfg.format.order, m_cfg.format.nbits,
            m_cfg.format.nbits == 2
                ? "levels"
                : (m_cfg.format.is_signed ? "signed" : "offset-binary"),
            m_cfg.format.descending ? "descending" : "ascending",
            m_cfg.format.lower_sideband ? "lower" : "upper",
            mib(utils::baseband_block_bytes(m_cfg.format, m_block_nsamps,
                                            m_cfg.nsub)));
        out += fmt::format(
            "Channels: n_p={} per subband, {} total of {:.6f} MHz, tsamp "
            "{:.4g} s (t_p requested {:.4g} s)\n",
            m_n_p, m_nchans, m_bw_chan, m_tsamp, m_cfg.t_p);
        out += fmt::format(
            "FFT: nbin={} (fwd), mbin={} (inv), noverlap={} raw samples/side, "
            "nfft={}\n",
            m_nbin, m_mbin, m_noverlap, m_nfft);
        out += fmt::format(
            "Block: {} raw samples/subband, stride {}, overlap {} ({:.1f}%); "
            "{} valid output samples (max delay {} samples)\n",
            m_block_nsamps, stride_nsamps(), m_block_nsamps - stride_nsamps(),
            100.0 * static_cast<double>(m_block_nsamps - stride_nsamps()) /
                static_cast<double>(m_block_nsamps),
            m_nout, m_max_delay);
        if (low_useful_fraction()) {
            out +=
                fmt::format("Note: only {:.1f}% of the block is valid output; "
                            "block_nsamps={} gives 80% (spectrum {:.1f} MiB)\n",
                            100.0 * static_cast<double>(stride_nsamps()) /
                                static_cast<double>(m_block_nsamps),
                            block_nsamps_80(), mib(spectrum_bytes(m_nfft_80)));
        }
        out += fmt::format(
            "DM: [{}, {}] pc/cc, {} coarse trials (step {:.6g}, residual "
            "intra-channel smear {:.3f} tsamp), {} fine rows each "
            "(dt in [-{}, {}] step {}), {} rows total\n",
            m_cfg.dm_min, m_cfg.dm_max, m_dm_grid_coh.size(), m_dm_step_coh,
            m_intra_smear, ndm_fine(), m_fine_dt_max, m_fine_dt_max,
            m_cfg.dt_step, m_dm_grid_final.size());
        out += fmt::format(
            "Memory (est.): spectrum {:.1f} MiB, waterfall {:.1f} MiB, FDMT "
            "{:.1f} MiB, workspace {:.1f} MiB; output {:.1f} MiB\n",
            mib(mem.spectrum), mib(mem.waterfall), mib(mem.fdmt),
            mib(mem.workspace), mib(mem.output));
        out += fdmt_plan().summary("\t");
        out += fmt::format("{:*>80}\n", "");
        return out;
    }

private:
    CohFDMTConfig m_cfg;
    std::vector<SizeType> m_groups;
    float m_f_min{};
    float m_f_max{};
    double m_tbin{};
    SizeType m_n_p{};
    SizeType m_nchans{};
    float m_bw_chan{};
    float m_tsamp{};
    SizeType m_nbin{};
    SizeType m_mbin{};
    SizeType m_noverlap{};
    SizeType m_nfft{};
    SizeType m_block_nsamps{};
    SizeType m_msamp{};
    SizeType m_nout{};
    SizeType m_max_delay{};
    SizeType m_fine_dt_max{};
    SizeType m_fdmt_margin{};
    SizeType m_nfft_80{}; // FFT blocks for 80% valid output
    float m_dm_step_coh{};
    float m_intra_smear{};
    std::vector<float> m_dm_grid_coh;
    std::vector<float> m_dm_grid_final;
    std::vector<IndexType> m_shifts; // (ndm_coh, nchans)
    std::vector<SizeType> m_row_offsets;
    std::vector<float> m_taper;
    std::optional<FDMTPlan> m_fdmt_plan;

    std::vector<float> tile_fine(const std::vector<float>& fine) const {
        std::vector<float> grid;
        grid.reserve(fine.size() * m_dm_grid_coh.size());
        for (SizeType k = 0; k < m_dm_grid_coh.size(); ++k) {
            grid.insert(grid.end(), fine.begin(), fine.end());
        }
        return grid;
    }

    void validate() {
        const auto& c     = m_cfg;
        const auto finite = [](double v) { return utils::is_finite_bits(v); };
        if (c.nsub == 0) {
            throw std::invalid_argument("CohFDMT: nsub must be > 0");
        }
        if (!finite(c.bw_sub) || c.bw_sub <= 0.0F) {
            throw std::invalid_argument("CohFDMT: bw_sub must be positive");
        }
        const double bw =
            static_cast<double>(c.bw_sub) * static_cast<double>(c.nsub);
        const double f_min = static_cast<double>(c.f_center) - (bw / 2.0);
        const double f_max = static_cast<double>(c.f_center) + (bw / 2.0);
        if (!finite(c.f_center) ||
            f_min < static_cast<double>(std::numeric_limits<float>::min())) {
            throw std::invalid_argument(fmt::format(
                "CohFDMT: f_center={} MHz leaves the band below 0 MHz "
                "(total bandwidth {} MHz)",
                c.f_center, bw));
        }
        if (!finite(f_max) ||
            f_max > static_cast<double>(std::numeric_limits<float>::max()) ||
            !utils::is_finite_bits(static_cast<float>(f_max))) {
            throw std::invalid_argument(fmt::format(
                "CohFDMT: upper band edge ({} MHz) exceeds float range",
                f_max));
        }
        if (!finite(c.t_p) || c.t_p <= 0.0F) {
            throw std::invalid_argument("CohFDMT: t_p must be positive");
        }
        if (!finite(c.dm_min) || !finite(c.dm_max) || c.dm_min < 0.0F ||
            c.dm_max < c.dm_min) {
            throw std::invalid_argument(
                fmt::format("CohFDMT: need 0 <= dm_min <= dm_max, got [{}, {}]",
                            c.dm_min, c.dm_max));
        }
        if (!finite(c.smear_tol) || c.smear_tol <= 0.0F) {
            throw std::invalid_argument("CohFDMT: smear_tol must be positive");
        }
        if (c.dt_step == 0) {
            throw std::invalid_argument("CohFDMT: dt_step must be > 0");
        }
        if (!finite(c.filter_leakage) || c.filter_leakage <= 0.0F ||
            c.filter_leakage >= 1.0F) {
            throw std::invalid_argument(
                "CohFDMT: filter_leakage must be in (0, 1)");
        }
        utils::validate_baseband_format(c.format);
        m_groups     = c.subband_groups.empty() ? std::vector<SizeType>{c.nsub}
                                                : c.subband_groups;
        SizeType sum = 0;
        for (const SizeType g : m_groups) {
            if (g == 0 || g > c.nsub - sum) {
                throw std::invalid_argument(
                    "CohFDMT: subband_groups must be positive and sum to nsub");
            }
            sum += g;
        }
        if (sum != c.nsub) {
            throw std::invalid_argument(
                "CohFDMT: subband_groups must be positive and sum to nsub");
        }
    }

    void configure() {
        const auto& c = m_cfg;
        const double bw =
            static_cast<double>(c.bw_sub) * static_cast<double>(c.nsub);
        const double f_min = static_cast<double>(c.f_center) - (bw / 2.0);
        const double f_max = static_cast<double>(c.f_center) + (bw / 2.0);
        m_f_min            = static_cast<float>(f_min);
        m_f_max            = static_cast<float>(f_max);

        // Channelisation: n_p channels per subband, output sample n_p * tbin.
        m_tbin = 1.0 / (static_cast<double>(c.bw_sub) * kHzPerMHz);
        const double n_p_exact  = static_cast<double>(c.t_p) / m_tbin;
        constexpr double kMaxNp = 0x1p52; // exact in double and SizeType
        if (!(n_p_exact < kMaxNp)) {
            throw std::invalid_argument(
                fmt::format("CohFDMT: t_p={} s is {} subband samples, too long",
                            c.t_p, n_p_exact));
        }
        m_n_p    = nearest_smooth7(n_p_exact);
        m_nchans = checked_mul(c.nsub, m_n_p, "nsub * n_p channels");
        if (m_nchans < 2) {
            // The fine FDMT needs two channels or more.
            throw std::invalid_argument(fmt::format(
                "CohFDMT: nsub * n_p = {} channel; need at least 2 (more "
                "subbands, or t_p of 2 or more subband samples, {} s)",
                m_nchans, 2.0 * m_tbin));
        }
        const double bw_chan =
            static_cast<double>(c.bw_sub) / static_cast<double>(m_n_p);
        const double tsamp = static_cast<double>(m_n_p) * m_tbin;
        m_bw_chan          = static_cast<float>(bw_chan);
        m_tsamp            = static_cast<float>(tsamp);

        // Coarse grid: residual intra-channel smearing of the bottom channel
        // at a window edge (half a step from the trial) <= smear_tol * tsamp.
        const double smear_per_dm = disp_delay(1.0, f_min, f_min + bw_chan);
        const double range =
            static_cast<double>(c.dm_max) - static_cast<double>(c.dm_min);
        double ncoh_exact = 1.0;
        if (range > 0.0 && smear_per_dm > 0.0) {
            const double step_max =
                2.0 * static_cast<double>(c.smear_tol) * tsamp / smear_per_dm;
            if (!(step_max > 0.0) || range / kMaxNp >= step_max) {
                throw std::invalid_argument(
                    "CohFDMT: coarse DM trial count overflows the index type");
            }
            ncoh_exact = std::ceil((range / step_max) * (1.0 - 1.0E-9));
        }
        if (!(ncoh_exact < kMaxNp)) {
            throw std::invalid_argument(
                "CohFDMT: coarse DM trial count overflows the index type");
        }
        const auto ncoh =
            std::max<SizeType>(1, static_cast<SizeType>(ncoh_exact));
        const SizeType nshifts = checked_mul(ncoh, m_nchans, "ncoh * nchans");
        const double step      = range / static_cast<double>(ncoh);
        m_dm_step_coh          = static_cast<float>(step);
        m_intra_smear = static_cast<float>(smear_per_dm * (step / 2.0) / tsamp);
        m_dm_grid_coh.resize(ncoh);
        for (SizeType k = 0; k < ncoh; ++k) {
            m_dm_grid_coh[k] =
                static_cast<float>(static_cast<double>(c.dm_min) +
                                   ((static_cast<double>(k) + 0.5) * step));
        }

        // Fine FDMT: dt in [-Delta, Delta] covers each window's half-width.
        const double dt_exact = disp_delay(step / 2.0, f_min, f_max) / tsamp;
        const auto dt_step    = static_cast<double>(c.dt_step);
        if (!(dt_exact / dt_step < kMaxNp)) {
            throw std::invalid_argument(
                "CohFDMT: fine FDMT delay range overflows the index type");
        }
        const double dt_steps = std::ceil(dt_exact / dt_step);
        if (!(dt_steps < kMaxNp)) {
            throw std::invalid_argument(
                "CohFDMT: fine FDMT delay range overflows the index type");
        }
        m_fine_dt_max = std::max<SizeType>(
            c.dt_step, checked_mul(static_cast<SizeType>(dt_steps), c.dt_step,
                                   "fine_dt_max"));
        if (m_fine_dt_max >
            static_cast<SizeType>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument(
                "CohFDMT: fine FDMT delay range exceeds 32-bit FDMT limit");
        }

        // Inter-channel shifts at every coarse trial: each channel centre's
        // lag behind the bottom band edge f_min (f_ref()), the reference the
        // fine FDMT stage uses too.
        const double f_ref = f_min;
        const double max_shift =
            std::nearbyint(disp_delay(static_cast<double>(m_dm_grid_coh.back()),
                                      f_ref, f_max) /
                           tsamp);
        if (!(max_shift < kMaxNp)) {
            throw std::invalid_argument(
                "CohFDMT: inter-channel dispersion shift overflows the index "
                "type");
        }
        m_shifts.resize(nshifts);
        for (SizeType k = 0; k < ncoh; ++k) {
            for (SizeType ch = 0; ch < m_nchans; ++ch) {
                const double f_c =
                    f_min + ((static_cast<double>(ch) + 0.5) * bw_chan);
                m_shifts[(k * m_nchans) + ch] =
                    static_cast<IndexType>(std::nearbyint(
                        disp_delay(static_cast<double>(m_dm_grid_coh[k]), f_ref,
                                   f_c) /
                        tsamp));
            }
        }
        // The FDMT window starts m_fdmt_margin samples before any valid
        // output reads (box-smearing lookback of the bottom channel plus tree
        // rounding), so its streaming history never reaches a cropped
        // output: no reset between coarse trials is needed.
        const double total_smear = disp_delay(1.0, f_min, f_max);
        const double smear_frac =
            total_smear > 0.0 ? smear_per_dm / total_smear : 0.0;
        m_fdmt_margin = static_cast<SizeType>(std::ceil(
                            static_cast<double>(m_fine_dt_max) * smear_frac)) +
                        4;
        const auto delta     = static_cast<IndexType>(m_fine_dt_max);
        const auto top_first = m_shifts[m_nchans - 1];
        const auto top_last  = m_shifts[(ncoh * m_nchans) - 1];
        // Earliest sample any row reads is D before the output sample; the
        // latest is E after it (negative residual rows on the first trial).
        m_max_delay     = static_cast<SizeType>(top_last + delta + 1);
        const auto lead = static_cast<SizeType>(
            std::max<IndexType>(0, delta - top_first) + 2);

        // Coherent filter margin: the chirp response of the bottom channel at
        // the largest coarse DM (its lower edge is the longer side) plus the
        // channel filter's ringing.
        const double f_bot_centre = f_min + (bw_chan / 2.0);
        const double tau_lo       = disp_delay(
            static_cast<double>(m_dm_grid_coh.back()), f_min, f_bot_centre);
        const double raw_lo = std::ceil(tau_lo / m_tbin);
        if (!(raw_lo < kMaxNp)) {
            throw std::invalid_argument(
                "CohFDMT: coherent filter overlap overflows the index type");
        }
        const SizeType ring =
            taper_ringing_length(static_cast<double>(c.filter_leakage));
        m_noverlap = ceil_to(
            checked_add(static_cast<SizeType>(raw_lo),
                        checked_mul(ring, m_n_p, "filter ringing"), "noverlap"),
            m_n_p);
        if (m_noverlap > std::numeric_limits<SizeType>::max() / 16) {
            throw std::invalid_argument(
                "CohFDMT: coherent filter overlap overflows the index type");
        }
        const SizeType novc = m_noverlap / m_n_p;

        choose_fft_lengths(novc);
        const SizeType lc = m_mbin - (2 * novc);
        const SizeType l  = checked_mul(lc, m_n_p, "FFT block step");
        choose_block(novc, lc, l, lead);

        // Fine FDMT over the aligned window [D - Delta - margin,
        // D + nout + Delta).
        static_cast<void>(checked_mul(
            checked_mul(m_nchans, fdmt_nsamps(), "waterfall samples"),
            sizeof(float), "waterfall bytes"));
        m_fdmt_plan.emplace(m_f_min, m_f_max, m_nchans, fdmt_nsamps(), m_tsamp,
                            delta, -delta, c.dt_step, "valid");
        const auto dt_grid = fdmt_plan().get_dt_grid_final();
        m_row_offsets.resize(dt_grid.size());
        for (SizeType r = 0; r < dt_grid.size(); ++r) {
            // Negative-dt rows are referenced to the top channel by the
            // FDMT; shift them back to the bottom-channel reference.
            m_row_offsets[r] =
                m_fine_dt_max + m_fdmt_margin +
                static_cast<SizeType>(std::max<IndexType>(0, -dt_grid[r]));
        }
        const auto fine_dms = fdmt_plan().get_dm_grid_final();
        m_dm_grid_final.resize(checked_mul(ncoh, fine_dms.size(), "DM rows"));
        for (SizeType k = 0; k < ncoh; ++k) {
            for (SizeType r = 0; r < fine_dms.size(); ++r) {
                m_dm_grid_final[(k * fine_dms.size()) + r] =
                    m_dm_grid_coh[k] + fine_dms[r];
            }
        }
        static_cast<void>(checked_mul(
            checked_mul(m_dm_grid_final.size(), m_nout, "output size"),
            sizeof(float), "output bytes"));
        m_taper = make_channel_taper(m_mbin);
    }

    void choose_fft_lengths(SizeType novc) {
        const auto& c = m_cfg;
        if (c.nbin != 0) {
            if (c.nbin % m_n_p != 0 || (c.nbin / m_n_p) % 2 != 0) {
                throw std::invalid_argument(fmt::format(
                    "CohFDMT: nbin={} must be an even multiple of n_p={}",
                    c.nbin, m_n_p));
            }
            m_mbin = c.nbin / m_n_p;
            if (m_mbin <= 2 * novc) {
                throw std::invalid_argument(fmt::format(
                    "CohFDMT: nbin={} too short for the coherent filter "
                    "margin: need nbin > {} (2 * noverlap)",
                    c.nbin, 2 * m_noverlap));
            }
        } else {
            // Cost per valid channel sample of the per-trial work (chirp,
            // inverse FFT, detection) ~ (log2(mbin) + 3) / useful fraction;
            // very long transforms leave the caches.
            constexpr SizeType kMaxAutoMbin = SizeType{1} << 20;
            m_mbin                          = 0;
            double best = std::numeric_limits<double>::max();
            for (SizeType m = 16; m <= kMaxAutoMbin; m *= 2) {
                if (m <= (2 * novc) + 1) {
                    continue;
                }
                const double useful = 1.0 - (2.0 * static_cast<double>(novc) /
                                             static_cast<double>(m));
                double cost =
                    (std::log2(static_cast<double>(m)) + 3.0) / useful;
                if (m > 8192) {
                    cost *= 1.25;
                }
                if (cost < best) {
                    best   = cost;
                    m_mbin = m;
                }
            }
            if (m_mbin == 0) {
                throw std::invalid_argument(fmt::format(
                    "CohFDMT: coherent filter overlap ({} channel samples, "
                    "noverlap={}) exceeds automatic mbin limit ({}); pass "
                    "nbin explicitly or reduce DM / channel bandwidth",
                    novc, m_noverlap, kMaxAutoMbin));
            }
        }
        m_nbin = checked_mul(m_n_p, m_mbin, "nbin");
    }

    void choose_block(SizeType novc, SizeType lc, SizeType l, SizeType lead) {
        const auto& c           = m_cfg;
        constexpr SizeType kPad = 8; // 64-byte FFT row alignment in ComplexType
        const SizeType raw_spec =
            checked_mul(checked_mul(c.nsub, m_nbin, "nsub * nbin"),
                        2 * sizeof(ComplexType), "spectrum slice");
        const SizeType padded_spec = checked_mul(
            checked_mul(c.nsub, ceil_to(m_nbin, kPad), "nsub * fstride"),
            2 * sizeof(ComplexType), "spectrum slice");
        const SizeType guard = checked_add(
            m_max_delay, lead, "sweep guard"); // msamp - nout >= guard
        bool capped = false; // auto block held to the spectrum cap
        if (c.block_nsamps != 0) {
            if (c.block_nsamps <= 2 * m_noverlap ||
                (c.block_nsamps - (2 * m_noverlap)) / l == 0) {
                throw std::invalid_argument(fmt::format(
                    "CohFDMT: block_nsamps={} shorter than one FFT block ({})",
                    c.block_nsamps,
                    checked_add(l, 2 * m_noverlap, "FFT block")));
            }
            m_nfft = (c.block_nsamps - (2 * m_noverlap)) / l;
        } else {
            // Aim for 4x as many valid samples as the block spends on the
            // sweep (80% of the forward transforms are useful; longer blocks
            // mainly help single-trial searches, where the forward transform
            // dominates) and at least 16 FFT blocks of output, within
            // kAutoSpectrumBytes of spectrum; never below the shortest valid
            // block.
            constexpr SizeType kAutoSpectrumBytes = SizeType{1} << 30U;
            const SizeType target                 = ceil_to(
                std::max({checked_mul(SizeType{4}, guard, "target samples"),
                          2 * m_fine_dt_max,
                          checked_mul(SizeType{16}, lc, "target samples")}),
                lc);
            const SizeType two_lc = checked_mul(SizeType{2}, lc, "2 * lc");
            const SizeType nfft_min =
                checked_add(guard, two_lc - 1, "nfft_min") / lc;
            const SizeType nfft_cap = kAutoSpectrumBytes / raw_spec;
            const SizeType nfft_want =
                checked_add(checked_add(target, guard, "nfft_want"), lc - 1,
                            "nfft_want") /
                lc;
            capped = nfft_cap < nfft_want;
            m_nfft = std::max(nfft_min, std::min(nfft_want, nfft_cap));
        }
        m_msamp                  = checked_mul(m_nfft, lc, "msamp");
        const SizeType min_msamp = checked_add(guard, lc, "min msamp");
        if (m_msamp < min_msamp) {
            const SizeType two_lc = checked_mul(SizeType{2}, lc, "2 * lc");
            const SizeType need_nfft =
                checked_add(guard, two_lc - 1, "need_nfft") / lc;
            throw std::invalid_argument(fmt::format(
                "CohFDMT: block too short for the dispersion sweep: "
                "block_nsamps={} gives {} channel samples, need >= {} "
                "(block_nsamps >= {})",
                c.block_nsamps, m_msamp, min_msamp,
                checked_add(checked_mul(need_nfft, l, "min block"),
                            2 * m_noverlap, "min block")));
        }
        m_nout         = ((m_msamp - guard) / lc) * lc;
        m_block_nsamps = checked_add(checked_mul(m_nfft, l, "block stride"),
                                     2 * m_noverlap, "block_nsamps");
        // Throws if one block's bytes or spectrum buffer overflow.
        static_cast<void>(
            utils::baseband_block_bytes(c.format, m_block_nsamps, c.nsub));
        static_cast<void>(checked_mul(m_nfft, padded_spec, "spectrum bytes"));
        static_cast<void>(novc);

        // Shortest block whose valid output (stride (nfft - g) l, g =
        // ceil(guard / lc)) is >= 80% of it (nfft l + 2 noverlap).
        const SizeType g = (guard + lc - 1) / lc;
        m_nfft_80        = (5 * g) + (((8 * m_noverlap) + l - 1) / l);
        if (capped && low_useful_fraction()) {
            const double spec_gib =
                (2.0 * static_cast<double>(m_nfft_80) *
                 static_cast<double>(m_cfg.nsub) * static_cast<double>(m_nbin) *
                 static_cast<double>(sizeof(ComplexType))) /
                static_cast<double>(SizeType{1} << 30U);
            logging::debug(
                "CohFDMT: the automatic block ({} raw samples) is held to the "
                "1 GiB spectrum target and only {:.1f}% of it is valid "
                "output; block_nsamps={} gives 80% ({:.1f} GiB of spectrum)",
                m_block_nsamps,
                100.0 * static_cast<double>(stride_nsamps()) /
                    static_cast<double>(m_block_nsamps),
                block_nsamps_80(), spec_gib);
        }
    }

    // Under half of the block is valid output.
    [[nodiscard]] bool low_useful_fraction() const noexcept {
        return 2 * stride_nsamps() < m_block_nsamps;
    }

    // block_nsamps of m_nfft_80 FFT blocks.
    [[nodiscard]] SizeType block_nsamps_80() const noexcept {
        return (m_nfft_80 * (m_mbin - (2 * (m_noverlap / m_n_p))) * m_n_p) +
               (2 * m_noverlap);
    }

    [[nodiscard]] SizeType spectrum_bytes(SizeType nfft) const noexcept {
        return SizeType{2} * nfft * m_cfg.nsub * m_nbin * sizeof(ComplexType);
    }
};

// --- Definitions for CohFDMTPlan ---
CohFDMTPlan::CohFDMTPlan(const CohFDMTConfig& config)
    : m_impl(std::make_unique<Impl>(config)) {}
CohFDMTPlan::~CohFDMTPlan()                                 = default;
CohFDMTPlan::CohFDMTPlan(CohFDMTPlan&&) noexcept            = default;
CohFDMTPlan& CohFDMTPlan::operator=(CohFDMTPlan&&) noexcept = default;
CohFDMTPlan::CohFDMTPlan(const CohFDMTPlan& other)
    : m_impl(std::make_unique<Impl>(*other.m_impl)) {}
CohFDMTPlan& CohFDMTPlan::operator=(const CohFDMTPlan& other) {
    if (this != &other) {
        m_impl = std::make_unique<Impl>(*other.m_impl);
    }
    return *this;
}

const CohFDMTConfig& CohFDMTPlan::get_config() const noexcept {
    return m_impl->config();
}
const BasebandFormat& CohFDMTPlan::get_format() const noexcept {
    return m_impl->config().format;
}
float CohFDMTPlan::get_f_center() const noexcept {
    return m_impl->config().f_center;
}
float CohFDMTPlan::get_bw_sub() const noexcept {
    return m_impl->config().bw_sub;
}
SizeType CohFDMTPlan::get_nsub() const noexcept {
    return m_impl->config().nsub;
}
const std::vector<SizeType>& CohFDMTPlan::get_subband_groups() const noexcept {
    return m_impl->groups();
}
float CohFDMTPlan::get_bw() const noexcept {
    return m_impl->f_max() - m_impl->f_min();
}
float CohFDMTPlan::get_f_min() const noexcept { return m_impl->f_min(); }
float CohFDMTPlan::get_f_max() const noexcept { return m_impl->f_max(); }
double CohFDMTPlan::get_tbin() const noexcept { return m_impl->tbin(); }
float CohFDMTPlan::get_dm_min() const noexcept {
    return m_impl->config().dm_min;
}
float CohFDMTPlan::get_dm_max() const noexcept {
    return m_impl->config().dm_max;
}
SizeType CohFDMTPlan::get_n_p() const noexcept { return m_impl->n_p(); }
SizeType CohFDMTPlan::get_nchans() const noexcept { return m_impl->nchans(); }
float CohFDMTPlan::get_bw_chan() const noexcept { return m_impl->bw_chan(); }
float CohFDMTPlan::get_tsamp() const noexcept { return m_impl->tsamp(); }
float CohFDMTPlan::get_f_ref() const noexcept { return m_impl->f_ref(); }
SizeType CohFDMTPlan::get_nbin() const noexcept { return m_impl->nbin(); }
SizeType CohFDMTPlan::get_mbin() const noexcept { return m_impl->mbin(); }
SizeType CohFDMTPlan::get_noverlap() const noexcept {
    return m_impl->noverlap();
}
SizeType CohFDMTPlan::get_nfft() const noexcept { return m_impl->nfft(); }
SizeType CohFDMTPlan::get_block_nsamps() const noexcept {
    return m_impl->block_nsamps();
}
SizeType CohFDMTPlan::get_stride_nsamps() const noexcept {
    return m_impl->stride_nsamps();
}
SizeType CohFDMTPlan::get_overlap_nsamps() const noexcept {
    return m_impl->block_nsamps() - m_impl->stride_nsamps();
}
SizeType CohFDMTPlan::get_msamp() const noexcept { return m_impl->msamp(); }
SizeType CohFDMTPlan::get_output_nsamps() const noexcept {
    return m_impl->nout();
}
double CohFDMTPlan::get_output_time_offset() const noexcept {
    return m_impl->output_time_offset();
}
SizeType CohFDMTPlan::get_input_size(SizeType igroup) const {
    return m_impl->input_size(igroup);
}
const std::vector<float>& CohFDMTPlan::get_dm_grid_coh() const noexcept {
    return m_impl->dm_grid_coh();
}
float CohFDMTPlan::get_dm_step_coh() const noexcept {
    return m_impl->dm_step_coh();
}
SizeType CohFDMTPlan::get_ndm_coh() const noexcept {
    return m_impl->dm_grid_coh().size();
}
SizeType CohFDMTPlan::get_ndm_fine() const noexcept {
    return m_impl->ndm_fine();
}
SizeType CohFDMTPlan::get_fine_dt_max() const noexcept {
    return m_impl->fine_dt_max();
}
const std::vector<float>& CohFDMTPlan::get_dm_grid_final() const noexcept {
    return m_impl->dm_grid_final();
}
SizeType CohFDMTPlan::get_ndm() const noexcept {
    return m_impl->dm_grid_final().size();
}
SizeType CohFDMTPlan::get_max_delay() const noexcept {
    return m_impl->max_delay();
}
SizeType CohFDMTPlan::get_fdmt_nsamps() const noexcept {
    return m_impl->fdmt_nsamps();
}
IndexType CohFDMTPlan::get_fdmt_window_start() const noexcept {
    return m_impl->fdmt_window_start();
}
std::span<const IndexType>
CohFDMTPlan::get_channel_shifts(SizeType idm_coh) const {
    return m_impl->channel_shifts(idm_coh);
}
const std::vector<SizeType>& CohFDMTPlan::get_row_offsets() const noexcept {
    return m_impl->row_offsets();
}
float CohFDMTPlan::get_intra_channel_smear() const noexcept {
    return m_impl->intra_channel_smear();
}
SizeType CohFDMTPlan::get_dmt_ndms() const noexcept {
    return m_impl->dm_grid_final().size();
}
SizeType CohFDMTPlan::get_dmt_nsamps() const noexcept { return m_impl->nout(); }
SizeType CohFDMTPlan::get_dmt_size() const noexcept {
    return m_impl->dmt_size();
}
SizeType CohFDMTPlan::get_buffer_size() const noexcept {
    return m_impl->dmt_size();
}
const std::vector<float>& CohFDMTPlan::get_channel_taper() const noexcept {
    return m_impl->taper();
}
std::vector<double> CohFDMTPlan::get_lag_correlation(SizeType max_lag) const {
    return m_impl->lag_correlation(max_lag);
}
std::vector<float>
CohFDMTPlan::get_effective_variance_grid(SizeType boxcar_width) const {
    return m_impl->variance_grid(boxcar_width);
}
std::vector<float>
CohFDMTPlan::get_effective_sigma_grid(SizeType boxcar_width) const {
    auto grid = m_impl->variance_grid(boxcar_width);
    for (auto& v : grid) {
        v = std::sqrt(v);
    }
    return grid;
}
std::vector<float> CohFDMTPlan::get_cumulative_count_grid() const {
    return m_impl->count_grid();
}
const FDMTPlan& CohFDMTPlan::get_fdmt_plan() const noexcept {
    return m_impl->fdmt_plan();
}
CohFDMTMemoryUsage CohFDMTPlan::get_memory_estimate() const noexcept {
    return m_impl->memory_estimate();
}
std::string CohFDMTPlan::summary() const { return m_impl->summary(); }

} // namespace dmt::plans
