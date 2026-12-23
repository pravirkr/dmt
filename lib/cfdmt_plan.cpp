#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <optional>
#include <span>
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
#include "dmt/boxcar_noise.hpp"
#include "dmt/cfdmt_common.hpp"
#include "dmt/dm_utils.hpp"
#include "dmt/fdmt_box_weights.hpp"
#include "dmt/logging.hpp"

namespace dmt::plans {

namespace {

constexpr double kHzPerMHz = 1.0E6;

// Automatic mbin: channel FFTs longer than kPreferredMaxMbin are weighted by
// kLongMbinCost per sample to prefer shorter shared-memory / cache-resident
// channel transforms when efficiency stays above the floor.
constexpr SizeType kPreferredMaxMbin = 4096;
constexpr double kLongMbinCost       = 3.4;

// Tail and optional head parent indices of one non-leaf FDMT tree coordinate
// (head == kNoHead when the coordinate has no head merge).
struct TreeEdge {
    static constexpr uint32_t kNoHead = UINT32_MAX;
    uint32_t tail;
    uint32_t head;
};

// Variance grids a plan has computed (CohFDMTPlan::Impl). A copy of the plan
// starts with an empty cache.
//
// Like BoxcarNoiseModel, leaf box lengths alternate across neighbouring
// channels, so the cache keeps a bottom-up FDMT tree histogram of (box length,
// live channel count) rather than per-row channel runs. The layout is built
// once; each distinct mask refills the counts in one bottom-up pass shared
// across every boxcar width.
struct VarianceCache {
    using LengthBin = algorithms::detail::BoxcarLengthBin;

    VarianceCache()  = default;
    ~VarianceCache() = default;
    VarianceCache(const VarianceCache& /*other*/) {}
    VarianceCache(VarianceCache&&) = delete;
    VarianceCache& operator=(const VarianceCache& /*other*/) { return *this; }
    VarianceCache& operator=(VarianceCache&&) = delete;

    std::mutex mutex;
    bool tree_ready{false};
    SizeType root{0};
    IndexType s_max{1};
    std::vector<uint8_t> s_used;
    std::vector<uint32_t> leaf_len;
    std::vector<uint32_t> leaf_chan;
    std::vector<std::vector<TreeEdge>> edges; // [l] for l = 1..root
    std::vector<std::vector<SizeType>> offsets;
    std::array<std::vector<LengthBin>, 2> below;
    std::vector<LengthBin> root_bins;
    bool hist_valid{false};
    std::vector<uint8_t> hist_mask; // empty = all-live, else 0/1 mask
    std::vector<double> lag_corr;   // cached lag_correlation up to max lag
    std::map<SizeType, std::vector<double>>
        width_terms; // per width: terms[s] = box_weight(s)^2 * channel_var(s)
    std::map<SizeType, std::vector<float>> all; // per boxcar width
    // Per boxcar width: the last live mask (0/1) and its grid.
    std::map<SizeType, std::pair<std::vector<uint8_t>, std::vector<float>>>
        masked;
};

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
// 1, so it is measured on a reference length and cached across plans.
SizeType taper_ringing_length(double leakage) {
    constexpr SizeType kRef = 1024;
    struct RefEnergy {
        std::array<double, (kRef / 2) + 1> energy{};
        double total{0.0};
    };
    static const RefEnergy kRefEnergy = [] {
        RefEnergy out;
        const auto taper = make_channel_taper(kRef);
        std::array<std::complex<double>, kRef> trig{};
        for (SizeType m = 0; m < kRef; ++m) {
            const double ang = 2.0 * std::numbers::pi * static_cast<double>(m) /
                               static_cast<double>(kRef);
            trig[m] = std::complex<double>(std::cos(ang), std::sin(ang));
        }
        for (SizeType t = 0; t <= kRef / 2; ++t) {
            std::complex<double> h{0.0, 0.0};
            for (SizeType b = 0; b < kRef; ++b) {
                h += static_cast<double>(taper[b]) * trig[(b * t) % kRef];
            }
            const double mult = (t == 0 || t == kRef / 2) ? 1.0 : 2.0;
            out.energy[t]     = mult * std::norm(h);
            out.total += out.energy[t];
        }
        return out;
    }();
    double tail = kRefEnergy.total;
    for (SizeType t = 0; t <= kRef / 2; ++t) {
        tail -= kRefEnergy.energy[t];
        if (tail < leakage * kRefEnergy.total) {
            return t + 1;
        }
    }
    return kRef / 2;
}

// Bit-exact shared lag-correlation cache keyed by mbin: the channel taper
// depends only on mbin, so lags [0, min(max_lag, mbin / 2)] are computed
// incrementally once per mbin using a precomputed trig table with the exact
// same angle expressions and summation order as direct DFT evaluation.
struct LagCorrEntry {
    std::mutex mutex;
    double inv_norm2{0.0};
    std::vector<double> w2;
    std::vector<std::complex<double>> trig;
    std::vector<double> r; // computed lags [0, r.size()), <= mbin / 2 + 1
};

std::vector<double> cached_lag_correlation(SizeType mbin,
                                           std::span<const float> taper,
                                           SizeType max_lag) {
    static std::mutex map_mutex;
    static std::map<SizeType, std::unique_ptr<LagCorrEntry>> entries;
    LagCorrEntry* entry = nullptr;
    {
        const std::scoped_lock lock(map_mutex);
        auto& slot = entries[mbin];
        if (!slot) {
            slot = std::make_unique<LagCorrEntry>();
        }
        entry = slot.get();
    }
    const std::scoped_lock lock(entry->mutex);
    if (entry->w2.empty()) {
        entry->w2.resize(mbin);
        double norm = 0.0;
        for (SizeType b = 0; b < mbin; ++b) {
            const double w = static_cast<double>(taper[b]);
            entry->w2[b]   = w * w;
            norm += entry->w2[b];
        }
        entry->inv_norm2 = 1.0 / (norm * norm);
        entry->trig.resize(mbin);
        for (SizeType m = 0; m < mbin; ++m) {
            const double ang = 2.0 * std::numbers::pi * static_cast<double>(m) /
                               static_cast<double>(mbin);
            entry->trig[m] = std::complex<double>(std::cos(ang), std::sin(ang));
        }
    }
    const SizeType lag_end = std::min(max_lag, mbin / 2);
    if (entry->r.size() <= lag_end) {
        const SizeType old_sz = entry->r.size();
        entry->r.resize(lag_end + 1, 0.0);
        const auto* w2_p    = entry->w2.data();
        const auto* trig_p  = entry->trig.data();
        const double inv_n2 = entry->inv_norm2;
        for (SizeType tau = old_sz; tau <= lag_end; ++tau) {
            std::complex<double> acc{0.0, 0.0};
            for (SizeType b = 0; b < mbin; ++b) {
                acc += w2_p[b] * trig_p[(b * tau) % mbin];
            }
            entry->r[tau] = std::norm(acc) * inv_n2;
        }
    }
    std::vector<double> out(max_lag + 1, 0.0);
    const SizeType copy_n = std::min(out.size(), entry->r.size());
    std::copy_n(entry->r.data(), copy_n, out.data());
    return out;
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
    explicit Impl(CohFDMTConfig config,
                  SizeType lead_nsamps   = 0,
                  SizeType max_base_nfft = std::numeric_limits<SizeType>::max(),
                  bool allow_prefer_short = true)
        : m_cfg(std::move(config)),
          m_lead(lead_nsamps),
          m_max_base_nfft(max_base_nfft),
          m_allow_prefer_short(allow_prefer_short) {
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
    /// The budget config() reports; the plan itself is unchanged.
    void set_max_memory_bytes(SizeType bytes) noexcept {
        m_cfg.max_memory_bytes = bytes;
    }
    float f_min() const noexcept { return m_f_min; }
    float f_max() const noexcept { return m_f_max; }
    double tbin() const noexcept { return m_tbin; }
    SizeType n_p() const noexcept { return m_n_p; }
    SizeType nchans() const noexcept { return m_nchans; }
    float bw_chan() const noexcept { return m_bw_chan; }
    std::vector<double> channel_frequencies() const {
        const double bw =
            static_cast<double>(m_cfg.bw_sub) * static_cast<double>(m_cfg.nsub);
        const double f_min = static_cast<double>(m_cfg.f_center) - (bw / 2.0);
        const double bw_chan =
            static_cast<double>(m_cfg.bw_sub) / static_cast<double>(m_n_p);
        std::vector<double> freqs(m_nchans);
        for (SizeType c = 0; c < m_nchans; ++c) {
            freqs[c] = f_min + ((static_cast<double>(c) + 0.5) * bw_chan);
        }
        return freqs;
    }
    double tsamp() const noexcept { return m_tsamp; }
    float f_ref() const noexcept { return m_f_min; }
    SizeType nbin() const noexcept { return m_nbin; }
    SizeType mbin() const noexcept { return m_mbin; }
    SizeType noverlap() const noexcept { return m_noverlap; }
    SizeType nfft() const noexcept { return m_nfft; }
    SizeType block_nsamps() const noexcept { return m_block_nsamps; }
    SizeType stride_nsamps() const noexcept { return m_nout * m_n_p; }
    SizeType msamp() const noexcept { return m_msamp; }
    // Output samples per block: the core (the stride) and the lead-in.
    SizeType nout() const noexcept { return m_nout + m_lead; }
    SizeType lead_nsamps() const noexcept { return m_lead; }
    // Share of the block that is stride, leaving out the FFT blocks an
    // automatic block adds for the lead-in (min_useful_fraction and the
    // mbin preference decide as without a lead-in).
    [[nodiscard]] double useful_fraction() const noexcept {
        const SizeType l = (m_mbin - (2 * (m_noverlap / m_n_p))) * m_n_p;
        return static_cast<double>(stride_nsamps()) /
               static_cast<double>(m_block_nsamps - (m_nfft_lead * l));
    }
    SizeType base_nfft() const noexcept { return m_nfft - m_nfft_lead; }
    SizeType min_base_nfft() const noexcept { return m_nfft_min; }
    SizeType floor_base_nfft() const noexcept { return m_nfft_floor; }
    bool used_mbin_preference() const noexcept { return m_used_mbin_pref; }
    double output_time_offset() const noexcept {
        return static_cast<double>(m_noverlap +
                                   ((m_max_delay + m_skew_top) * m_n_p)) *
               m_tbin;
    }
    const std::vector<SizeType>& read_offsets() const noexcept {
        return m_read_offsets;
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
        return nout() + (2 * m_fine_dt_max) + m_fdmt_margin;
    }
    IndexType fdmt_window_start() const noexcept {
        return static_cast<IndexType>(m_max_delay) -
               static_cast<IndexType>(m_fine_dt_max + m_fdmt_margin);
    }
    double dm(SizeType idm_coh, SizeType idm_fine) const {
        if (idm_coh >= m_dm_coh_d.size() || idm_fine >= m_dt_fine.size()) {
            throw std::out_of_range(fmt::format(
                "CohFDMTPlan: DM row ({}, {}) out of range [0, {}) x [0, {})",
                idm_coh, idm_fine, m_dm_coh_d.size(), m_dt_fine.size()));
        }
        return m_dm_coh_d[idm_coh] +
               (static_cast<double>(m_dt_fine[idm_fine]) * m_dm_per_dt);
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
    const std::vector<uint8_t>& row_owned() const noexcept { return m_owned; }
    float intra_channel_smear() const noexcept { return m_intra_smear; }
    SizeType dmt_size() const noexcept {
        return m_dm_grid_final.size() * nout();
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
        return cached_lag_correlation(m_mbin, m_taper, max_lag);
    }

    static std::vector<uint8_t> live_mask_key(std::span<const uint8_t> live,
                                              SizeType nchans) {
        if (!live.empty() && live.size() != nchans) {
            throw std::invalid_argument(fmt::format(
                "CohFDMTPlan: live mask has {} entries, expected {} (nchans)",
                live.size(), nchans));
        }
        std::vector<uint8_t> key;
        if (std::ranges::any_of(live, [](uint8_t v) { return v == 0; })) {
            key.resize(live.size());
            std::ranges::transform(live, key.begin(), [](uint8_t v) {
                return static_cast<uint8_t>(v != 0 ? 1 : 0);
            });
        }
        return key;
    }

    // variance_grid(), cached: the all-live grid per width, and per width
    // the last masked one (an all-live mask is the all-live grid).
    std::vector<float>
    cached_variance_grid(SizeType boxcar_width,
                         std::span<const uint8_t> live) const {
        if (boxcar_width == 0) {
            throw std::invalid_argument("boxcar_width must be greater than 0");
        }
        auto key    = live_mask_key(live, m_nchans);
        auto& cache = m_var_cache;
        const std::scoped_lock lock(cache.mutex);
        if (key.empty()) {
            auto it = cache.all.find(boxcar_width);
            if (it == cache.all.end()) {
                it = cache.all
                         .emplace(boxcar_width,
                                  variance_grid_locked(cache, boxcar_width, {}))
                         .first;
            }
            return it->second;
        }
        auto& last = cache.masked[boxcar_width];
        if (last.first != key) {
            last.second = variance_grid_locked(cache, boxcar_width, key);
            last.first  = std::move(key);
        }
        return last.second;
    }

    static std::vector<VarianceCache::LengthBin>&
    cache_bins(VarianceCache& cache, SizeType level) noexcept {
        return level == cache.root ? cache.root_bins : cache.below[level & 1U];
    }

    void ensure_tree_layout(VarianceCache& cache) const {
        if (cache.tree_ready) {
            return;
        }
        const auto& pc  = fdmt_plan().get_container();
        const auto root = fdmt_plan().get_niters();
        cache.root      = root;
        cache.offsets.resize(root + 1);
        cache.edges.resize(root + 1);
        SizeType below_max[2]{0, 0};
        IndexType s_max = 1;

        for (SizeType l = 0; l <= root; ++l) {
            const auto& coords = pc.coordinates[l];
            auto& off          = cache.offsets[l];
            auto& out          = cache_bins(cache, l);
            if (l == 0) {
                off.resize(coords.size() + 1);
                cache.leaf_len.resize(coords.size());
                cache.leaf_chan.resize(coords.size());
                out.resize(coords.size());
                for (SizeType i = 0; i < coords.size(); ++i) {
                    off[i]        = i;
                    const auto& c = coords[i];
                    const auto dt = pc.grids[0][c.i_sub].dt_grid[c.i_dt];
                    const auto s =
                        pc.level0_boxes.empty()
                            ? static_cast<IndexType>(std::abs(dt)) + 1
                            : static_cast<IndexType>(pc.level0_boxes[i].s) + 1;
                    s_max              = std::max(s_max, s);
                    const auto len     = static_cast<uint32_t>(s);
                    cache.leaf_len[i]  = len;
                    cache.leaf_chan[i] = static_cast<uint32_t>(c.i_sub);
                    out[i]             = {len, 1U};
                }
                off[coords.size()] = coords.size();
            } else {
                const SizeType prev = pc.state_shape[l - 1].nsamps;
                const auto& in      = cache_bins(cache, l - 1);
                const auto& in_off  = cache.offsets[l - 1];
                auto& edges         = cache.edges[l];
                edges.resize(coords.size());
                off.assign(coords.size() + 1, 0);
                for (SizeType i = 0; i < coords.size(); ++i) {
                    const auto& c = coords[i];
                    const auto a =
                        static_cast<uint32_t>(c.tail_buf_offset / prev);
                    const auto b =
                        c.i_coord_head != SIZE_MAX
                            ? static_cast<uint32_t>(c.head_buf_offset / prev)
                            : TreeEdge::kNoHead;
                    edges[i] = {a, b};
                    const std::span<const VarianceCache::LengthBin> sa{
                        in.data() + in_off[a], in.data() + in_off[a + 1]};
                    std::span<const VarianceCache::LengthBin> sb;
                    if (b != TreeEdge::kNoHead) {
                        sb = {in.data() + in_off[b], in.data() + in_off[b + 1]};
                    }
                    off[i + 1] =
                        algorithms::detail::merge_length_bins(sa, sb, nullptr);
                }
                for (SizeType i = 0; i < coords.size(); ++i) {
                    off[i + 1] += off[i];
                }
                out.resize(off.back());
                for (SizeType i = 0; i < coords.size(); ++i) {
                    const auto [a, b] = edges[i];
                    const std::span<const VarianceCache::LengthBin> sa{
                        in.data() + in_off[a], in.data() + in_off[a + 1]};
                    std::span<const VarianceCache::LengthBin> sb;
                    if (b != TreeEdge::kNoHead) {
                        sb = {in.data() + in_off[b], in.data() + in_off[b + 1]};
                    }
                    static_cast<void>(algorithms::detail::merge_length_bins(
                        sa, sb, out.data() + off[i]));
                }
            }
            if (l < root) {
                below_max[l & 1U] = std::max(below_max[l & 1U], out.size());
            }
        }
        cache.below[0].reserve(below_max[0]);
        cache.below[1].reserve(below_max[1]);
        cache.s_max = s_max;
        cache.s_used.assign(static_cast<SizeType>(s_max) + 1, 0);
        for (const uint32_t len : cache.leaf_len) {
            cache.s_used[len] = 1;
        }
        cache.hist_mask.clear();
        cache.hist_valid = true;
        cache.tree_ready = true;
    }

    static void fill_tree_locked(VarianceCache& cache,
                                 std::span<const uint8_t> key) {
        if (cache.hist_valid && std::ranges::equal(cache.hist_mask, key)) {
            return;
        }
        const SizeType root = cache.root;
        {
            auto& out        = cache_bins(cache, 0);
            const SizeType n = cache.leaf_len.size();
            out.resize(n);
            const uint32_t* lens  = cache.leaf_len.data();
            const uint32_t* chans = cache.leaf_chan.data();
            if (key.empty()) {
                for (SizeType i = 0; i < n; ++i) {
                    out[i] = {lens[i], 1U};
                }
            } else {
                const uint8_t* mask = key.data();
                for (SizeType i = 0; i < n; ++i) {
                    out[i] = {lens[i], mask[chans[i]] != 0 ? 1U : 0U};
                }
            }
        }
        for (SizeType l = 1; l <= root; ++l) {
            const auto& in     = cache_bins(cache, l - 1);
            const auto& in_off = cache.offsets[l - 1];
            const auto& off    = cache.offsets[l];
            const auto& edges  = cache.edges[l];
            auto& out          = cache_bins(cache, l);
            out.resize(off.back());
            const SizeType n = edges.size();
            for (SizeType i = 0; i < n; ++i) {
                const auto [a, b] = edges[i];
                const std::span<const VarianceCache::LengthBin> sa{
                    in.data() + in_off[a], in.data() + in_off[a + 1]};
                std::span<const VarianceCache::LengthBin> sb;
                if (b != TreeEdge::kNoHead) {
                    sb = {in.data() + in_off[b], in.data() + in_off[b + 1]};
                }
                static_cast<void>(algorithms::detail::merge_length_bins(
                    sa, sb, out.data() + off[i]));
            }
        }
        cache.hist_mask.assign(key.begin(), key.end());
        cache.hist_valid = true;
    }

    const std::vector<double>& ensure_width_terms(VarianceCache& cache,
                                                  SizeType boxcar_width) const {
        if (const auto it = cache.width_terms.find(boxcar_width);
            it != cache.width_terms.end()) {
            return it->second;
        }
        const auto w        = static_cast<IndexType>(boxcar_width);
        const auto need_lag = std::min<SizeType>(
            static_cast<SizeType>(cache.s_max + w), m_mbin / 2);
        if (cache.lag_corr.size() <= need_lag) {
            cache.lag_corr = lag_correlation(need_lag);
        }
        const auto& r      = cache.lag_corr;
        const auto r_limit = static_cast<IndexType>(r.size());
        std::vector<double> terms(static_cast<SizeType>(cache.s_max) + 1, 0.0);
        for (IndexType s = 1; s <= cache.s_max; ++s) {
            if (cache.s_used[static_cast<SizeType>(s)] == 0) {
                continue;
            }
            double v                = window_autocorr(s, w, 0);
            const IndexType tau_end = std::min<IndexType>(s + w - 1, r_limit);
            for (IndexType tau = 1; tau < tau_end; ++tau) {
                v += 2.0 * r[static_cast<SizeType>(tau)] *
                     window_autocorr(s, w, tau);
            }
            const double weight             = box_weight(s);
            terms[static_cast<SizeType>(s)] = weight * weight * v;
        }
        return cache.width_terms.emplace(boxcar_width, std::move(terms))
            .first->second;
    }

    std::vector<float>
    variance_grid_locked(VarianceCache& cache,
                         SizeType boxcar_width,
                         std::span<const uint8_t> key) const {
        ensure_tree_layout(cache);
        fill_tree_locked(cache, key);
        const auto& terms = ensure_width_terms(cache, boxcar_width);
        const auto nfine  = ndm_fine();
        const auto& off   = cache.offsets[cache.root];
        const auto& rb    = cache.root_bins;
        std::vector<float> fine(nfine);
        for (SizeType i = 0; i < nfine; ++i) {
            double var = 0.0;
            for (SizeType k = off[i]; k < off[i + 1]; ++k) {
                const auto& e = rb[k];
                if (e.count != 0) {
                    var += static_cast<double>(e.count) * terms[e.len];
                }
            }
            fine[i] = static_cast<float>(var);
        }
        return tile_fine(fine);
    }

    void fine_variance_matrix(std::span<const uint32_t> widths,
                              std::span<const uint32_t> row_indices,
                              std::span<const uint8_t> live,
                              std::span<double> out) const {
        const auto key   = live_mask_key(live, m_nchans);
        const auto nw    = widths.size();
        const auto nrows = row_indices.size();
        const auto nfine = ndm_fine();
        if (out.size() != nrows * nw) {
            throw std::logic_error(
                "CohFDMTPlan: fine variance matrix output size mismatch");
        }
        auto& cache = m_var_cache;
        const std::scoped_lock lock(cache.mutex);
        ensure_tree_layout(cache);
        fill_tree_locked(cache, key);
        std::vector<const double*> width_ptrs(nw);
        for (SizeType f = 0; f < nw; ++f) {
            width_ptrs[f] = ensure_width_terms(cache, widths[f]).data();
        }
        const auto& off = cache.offsets[cache.root];
        const auto& rb  = cache.root_bins;
        for (SizeType d = 0; d < nrows; ++d) {
            const SizeType r = row_indices[d];
            if (r >= nfine) {
                throw std::logic_error(
                    "CohFDMTBoxcar: plane row outside the fine grid");
            }
            const SizeType beg = off[r];
            const SizeType end = off[r + 1];
            double* dst        = out.data() + (d * nw);
            for (SizeType f = 0; f < nw; ++f) {
                const double* terms = width_ptrs[f];
                double var          = 0.0;
                for (SizeType k = beg; k < end; ++k) {
                    const auto& e = rb[k];
                    if (e.count != 0) {
                        var += static_cast<double>(e.count) * terms[e.len];
                    }
                }
                // Match get_effective_variance_grid() float rounding.
                dst[f] = static_cast<double>(static_cast<float>(var));
            }
        }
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
            (m_shifts.size() *
             (sizeof(IndexType) + sizeof(unsigned long long))) +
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
            nout(), m_max_delay);
        if (m_lead > 0) {
            out += fmt::format(
                "Lead-in: the first {} output samples repeat the previous "
                "block's last ({:.1f}% of the stride), for the boxcar search\n",
                m_lead,
                100.0 * static_cast<double>(m_lead) /
                    static_cast<double>(m_nout));
        }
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
    double m_tsamp{};
    SizeType m_nbin{};
    SizeType m_mbin{};
    SizeType m_noverlap{};
    SizeType m_nfft{};
    SizeType m_block_nsamps{};
    SizeType m_msamp{};
    SizeType m_nout{};      // output core per block (the stride / n_p)
    SizeType m_lead{};      // lead-in output samples per block (internal plans)
    SizeType m_nfft_lead{}; // FFT blocks the automatic block adds for it
    SizeType m_max_base_nfft{std::numeric_limits<SizeType>::max()};
    bool m_allow_prefer_short{true};
    bool m_used_mbin_pref{false};
    SizeType m_max_delay{};
    SizeType m_fine_dt_max{};
    SizeType m_fdmt_margin{};
    SizeType m_nfft_80{};  // FFT blocks for 80% valid output
    SizeType m_nfft_min{}; // shortest valid automatic block (FFT blocks)
    SizeType
        m_nfft_floor{}; // shortest auto base nfft clearing min_useful_fraction
    SizeType m_skew_top{}; // read lead of the top subband (channel samples)
    std::vector<SizeType> m_read_offsets; // input order, raw samples
    float m_dm_step_coh{};
    float m_intra_smear{};
    std::vector<float> m_dm_grid_coh;
    std::vector<float> m_dm_grid_final;
    std::vector<double> m_dm_coh_d;    // coarse trials before float rounding
    std::vector<IndexType> m_dt_fine;  // fine FDMT delay per fine row
    double m_dm_per_dt{};              // fine DM per sample of fine delay
    mutable VarianceCache m_var_cache; // get_effective_variance_grid()
    std::vector<IndexType> m_shifts;   // (ndm_coh, nchans)
    std::vector<SizeType> m_row_offsets;
    std::vector<uint8_t> m_owned; // get_row_owned()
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
        if (!finite(c.min_useful_fraction) || c.min_useful_fraction < 0.0F ||
            c.min_useful_fraction >= 1.0F) {
            throw std::invalid_argument(
                "CohFDMT: min_useful_fraction must be in [0, 1)");
        }
        if (!finite(c.min_notch_bw_frac) || c.min_notch_bw_frac < 0.0F ||
            c.min_notch_bw_frac > 1.0F) {
            throw std::invalid_argument(
                "CohFDMT: min_notch_bw_frac must be in [0, 1]");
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
        if (!utils::is_finite_bits(n_p_exact) || n_p_exact >= kMaxNp) {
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
        m_tsamp            = tsamp;

        // Coarse grid: residual intra-channel smearing of the bottom channel
        // at a window edge (half a step from the trial) <= smear_tol * tsamp.
        const double smear_per_dm = disp_delay(1.0, f_min, f_min + bw_chan);
        const double range =
            static_cast<double>(c.dm_max) - static_cast<double>(c.dm_min);
        double ncoh_exact = 1.0;
        if (range > 0.0 && smear_per_dm > 0.0) {
            const double step_max =
                2.0 * static_cast<double>(c.smear_tol) * tsamp / smear_per_dm;
            if (!utils::is_finite_bits(step_max) || step_max <= 0.0 ||
                range / kMaxNp >= step_max) {
                throw std::invalid_argument(
                    "CohFDMT: coarse DM trial count overflows the index type");
            }
            ncoh_exact = std::ceil((range / step_max) * (1.0 - 1.0E-9));
        }
        if (!utils::is_finite_bits(ncoh_exact) || ncoh_exact >= kMaxNp) {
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
        m_dm_coh_d.resize(ncoh);
        for (SizeType k = 0; k < ncoh; ++k) {
            m_dm_coh_d[k]    = static_cast<double>(c.dm_min) +
                               ((static_cast<double>(k) + 0.5) * step);
            m_dm_grid_coh[k] = static_cast<float>(m_dm_coh_d[k]);
        }
        m_dm_per_dt = tsamp / disp_delay(1.0, f_min, f_max);

        // Fine FDMT: dt in [-Delta, Delta] covers each window's half-width.
        const double dt_exact = disp_delay(step / 2.0, f_min, f_max) / tsamp;
        const auto dt_step    = static_cast<double>(c.dt_step);
        if (!utils::is_finite_bits(dt_exact) || dt_exact / dt_step >= kMaxNp) {
            throw std::invalid_argument(
                "CohFDMT: fine FDMT delay range overflows the index type");
        }
        const double dt_steps = std::ceil(dt_exact / dt_step);
        if (!utils::is_finite_bits(dt_steps) || dt_steps >= kMaxNp) {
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
            std::nearbyint(disp_delay(m_dm_coh_d.back(), f_ref, f_max) / tsamp);
        if (!utils::is_finite_bits(max_shift) || max_shift >= kMaxNp) {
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
                        disp_delay(m_dm_coh_d[k], f_ref, f_c) / tsamp));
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
        const auto delta = static_cast<IndexType>(m_fine_dt_max);
        SizeType lead    = 0;
        if (c.skewed_input) {
            lead = skew_shifts(f_min, f_max, tsamp, delta);
        } else {
            const auto top_first = m_shifts[m_nchans - 1];
            const auto top_last  = m_shifts[(ncoh * m_nchans) - 1];
            // Earliest sample any row reads is D before the output sample;
            // the latest is E after it (negative residual rows on the first
            // trial).
            m_max_delay = static_cast<SizeType>(top_last + delta + 1);
            lead        = static_cast<SizeType>(
                std::max<IndexType>(0, delta - top_first) + 2);
            m_read_offsets.assign(c.nsub, 0);
        }

        // Coherent filter margin: the chirp response of the bottom channel at
        // the largest coarse DM (its lower edge is the longer side) plus the
        // channel filter's ringing.
        const double f_bot_centre = f_min + (bw_chan / 2.0);
        const double tau_lo =
            disp_delay(m_dm_coh_d.back(), f_min, f_bot_centre);
        const double raw_lo = std::ceil(tau_lo / m_tbin);
        if (!utils::is_finite_bits(raw_lo) || raw_lo >= kMaxNp) {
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

        // An automatic nbin prefers channel FFTs of at most
        // kPreferredMaxMbin bins, but only when that plan's block, sized
        // within max_memory_bytes, still clears min_useful_fraction;
        // otherwise the plan keeps the choice without the preference.
        choose_fft_lengths(novc, false);
        const SizeType mbin_plain = m_mbin;
        if (c.nbin == 0 && m_allow_prefer_short) {
            choose_fft_lengths(novc, true);
        }
        bool sized = false;
        if (m_mbin != mbin_plain) {
            sized = size_block(novc, lead, delta, false);
            if (!sized) {
                choose_fft_lengths(novc, false);
            }
        }
        m_used_mbin_pref = sized;
        if (!sized) {
            size_block(novc, lead, delta, true);
        }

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
        m_dt_fine           = fdmt_plan().get_dt_grid_final();
        m_dm_grid_final.resize(checked_mul(ncoh, fine_dms.size(), "DM rows"));
        for (SizeType k = 0; k < ncoh; ++k) {
            for (SizeType r = 0; r < fine_dms.size(); ++r) {
                m_dm_grid_final[(k * fine_dms.size()) + r] =
                    static_cast<float>(dm(k, r));
            }
        }
        // Seam ownership: trial k owns delay dt when -h < dt <= h, h the
        // cell half-width in fine delay samples (trial 0 also dt = -h). One
        // h for every trial, so a DM is owned once and a tie goes to the
        // lower trial.
        const double half = (step / 2.0) / m_dm_per_dt;
        m_owned.resize(m_dm_grid_final.size());
        for (SizeType k = 0; k < ncoh; ++k) {
            for (SizeType r = 0; r < m_dt_fine.size(); ++r) {
                const auto dt = static_cast<double>(m_dt_fine[r]);
                const bool lo = k == 0 ? dt >= -half : dt > -half;
                m_owned[(k * m_dt_fine.size()) + r] =
                    static_cast<uint8_t>(lo && dt <= half ? 1 : 0);
            }
        }
        static_cast<void>(checked_mul(
            checked_mul(m_dm_grid_final.size(), nout(), "output size"),
            sizeof(float), "output bytes"));
        m_taper = make_channel_taper(m_mbin);
    }

    // Sizes the block for the current mbin and builds the fine FDMT plan.
    // The automatic block stays within max_memory_bytes: the plan's own
    // estimate (a lower bound of every engine's) must fit, so a block over
    // the budget is shortened and the fine FDMT plan rebuilt. strict: throws
    // when the budget or min_useful_fraction cannot be met. Otherwise returns
    // whether the block (automatic or given) is valid and clears
    // min_useful_fraction, without throwing.
    bool
    size_block(SizeType novc, SizeType lead, IndexType delta, bool strict) {
        const auto& c = m_cfg;
        if (!strict) {
            try {
                size_block(novc, lead, delta, true);
            } catch (const std::invalid_argument&) {
                return false;
            }
            return useful_fraction() >= c.min_useful_fraction;
        }
        const SizeType lc     = m_mbin - (2 * novc);
        const SizeType l      = checked_mul(lc, m_n_p, "FFT block step");
        const SizeType budget = c.max_memory_bytes;
        const bool automatic  = c.block_nsamps == 0;
        SizeType limit        = m_max_base_nfft;
        for (;;) {
            choose_block(lc, l, lead, limit);
            build_fdmt_plan(delta);
            if (budget == 0 || !automatic) {
                break;
            }
            const SizeType est = memory_estimate().total();
            if (est <= budget) {
                break;
            }
            const SizeType base = m_nfft - m_nfft_lead;
            if (base <= m_nfft_min) {
                throw MemoryBudgetError(
                    fmt::format(
                        "CohFDMT: the shortest valid block (block_nsamps={}) "
                        "needs {:.3f} GiB, over max_memory_bytes ({:.3f} GiB); "
                        "raise the budget or narrow the DM range",
                        m_block_nsamps, gib(est), gib(budget)),
                    est, budget);
            }
            // limit caps the block without the lead-in's FFT blocks.
            const auto scaled = static_cast<SizeType>(
                static_cast<double>(m_nfft) * static_cast<double>(budget) /
                static_cast<double>(est));
            const SizeType scaled_base =
                scaled > m_nfft_lead ? scaled - m_nfft_lead : 0;
            limit = std::max(m_nfft_min, std::min(base - 1, scaled_base));
        }
        if (automatic && useful_fraction() < c.min_useful_fraction) {
            // Held below the floor by the budget: name what the floor needs.
            const SizeType have_block = m_block_nsamps;
            const double have         = useful_fraction();
            choose_block(lc, l, lead, m_nfft_floor);
            build_fdmt_plan(delta);
            const SizeType floor_bytes = memory_estimate().total();
            throw MemoryBudgetError(
                fmt::format(
                    "CohFDMT: min_useful_fraction={} needs block_nsamps={} and "
                    "{:.3f} GiB (spectrum {:.3f} GiB), over max_memory_bytes "
                    "({:.3f} GiB), which allows {:.1f}% valid output "
                    "(block_nsamps={}); raise the budget, lower "
                    "min_useful_fraction or narrow the DM range",
                    c.min_useful_fraction, m_block_nsamps, gib(floor_bytes),
                    gib(spectrum_bytes(m_nfft)), gib(budget), 100.0 * have,
                    have_block),
                floor_bytes, budget);
        }
        return true;
    }

    // prefer_short: price channel FFTs longer than kPreferredMaxMbin by
    // kLongMbinCost (an automatic nbin only).
    void choose_fft_lengths(SizeType novc, bool prefer_short) {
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
                if (prefer_short && m > kPreferredMaxMbin) {
                    cost *= kLongMbinCost;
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

    // limit: largest automatic nfft (the memory budget's); an explicit
    // block_nsamps ignores it.
    void choose_block(SizeType lc, SizeType l, SizeType lead, SizeType limit) {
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
            capped       = nfft_cap < nfft_want;
            m_nfft       = std::max(nfft_min, std::min(nfft_want, nfft_cap));
            m_nfft_min   = nfft_min;
            m_nfft_floor = nfft_min;
            // Useful-fraction floor: (n - g) l / (n l + 2 noverlap) >= f
            // with g = ceil(guard / lc) FFT blocks spent on the sweep.
            const double f = static_cast<double>(c.min_useful_fraction);
            if (f > 0.0) {
                const SizeType g     = (guard + lc - 1) / lc;
                const auto useful_at = [&](SizeType n) {
                    return n <= g
                               ? 0.0
                               : static_cast<double>(n - g) *
                                     static_cast<double>(l) /
                                     ((static_cast<double>(n) *
                                       static_cast<double>(l)) +
                                      (2.0 * static_cast<double>(m_noverlap)));
                };
                const double exact =
                    ((static_cast<double>(g) * static_cast<double>(l)) +
                     (2.0 * f * static_cast<double>(m_noverlap))) /
                    (static_cast<double>(l) * (1.0 - f));
                if (!utils::is_finite_bits(exact) || exact >= 0x1p52) {
                    throw std::invalid_argument(
                        "CohFDMT: min_useful_fraction needs a block that "
                        "overflows the index type");
                }
                auto n = std::max<SizeType>(
                    g + 1, static_cast<SizeType>(std::ceil(exact)));
                while (useful_at(n) < f) {
                    ++n;
                }
                while (n > g + 1 && useful_at(n - 1) >= f) {
                    --n;
                }
                m_nfft_floor = std::max(nfft_min, n);
                m_nfft       = std::max(m_nfft, n);
            }
            m_nfft = std::max(nfft_min, std::min(m_nfft, limit));
        }
        // Lead-in: the automatic block adds FFT blocks for it and keeps
        // the stride chosen without it; an explicit block gives up stride.
        const bool automatic = c.block_nsamps == 0;
        m_nfft_lead          = automatic ? (m_lead + lc - 1) / lc : 0;
        const SizeType need =
            automatic ? guard : checked_add(guard, m_lead, "sweep guard");
        m_msamp                  = checked_mul(m_nfft, lc, "msamp");
        const SizeType min_msamp = checked_add(need, lc, "min msamp");
        if (m_msamp < min_msamp) {
            const SizeType two_lc = checked_mul(SizeType{2}, lc, "2 * lc");
            const SizeType need_nfft =
                checked_add(need, two_lc - 1, "need_nfft") / lc;
            throw std::invalid_argument(fmt::format(
                "CohFDMT: block too short for the dispersion sweep: "
                "block_nsamps={} gives {} channel samples, need >= {} "
                "(block_nsamps >= {})",
                c.block_nsamps, m_msamp, min_msamp,
                checked_add(checked_mul(need_nfft, l, "min block"),
                            2 * m_noverlap, "min block")));
        }
        m_nout         = ((m_msamp - need) / lc) * lc;
        m_nfft         = checked_add(m_nfft, m_nfft_lead, "nfft");
        m_msamp        = checked_mul(m_nfft, lc, "msamp");
        m_block_nsamps = checked_add(checked_mul(m_nfft, l, "block stride"),
                                     2 * m_noverlap, "block_nsamps");
        // Throws if one block's bytes or spectrum buffer overflow.
        static_cast<void>(
            utils::baseband_block_bytes(c.format, m_block_nsamps, c.nsub));
        static_cast<void>(checked_mul(m_nfft, padded_spec, "spectrum bytes"));

        // Shortest block whose valid output (stride (nfft - g) l, g =
        // ceil((guard + lead) / lc)) is >= 80% of it (nfft l + 2 noverlap).
        const SizeType g = (guard + m_lead + lc - 1) / lc;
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

    // Fine FDMT over the aligned window [D - Delta - margin,
    // D + nout + Delta).
    void build_fdmt_plan(IndexType delta) {
        static_cast<void>(checked_mul(
            checked_mul(m_nchans, fdmt_nsamps(), "waterfall samples"),
            sizeof(float), "waterfall bytes"));
        m_fdmt_plan.emplace(m_f_min, m_f_max, m_nchans, fdmt_nsamps(),
                            static_cast<float>(m_tsamp), delta, -delta,
                            m_cfg.dt_step, "valid");
    }

    // Skewed input: subband s (ascending frequency) is read d_s =
    // floor(delay(dm_min, f_min, f_lo_s) / tsamp) channel samples ahead of
    // the unskewed block start, so the shifts of its channels drop by d_s.
    // The subband's bottom edge and the floor keep every shift >= 0: its
    // channels lie above f_lo_s and every coarse trial above dm_min. Sets
    // m_max_delay, m_skew_top and m_read_offsets; returns the lead.
    SizeType
    skew_shifts(double f_min, double f_max, double tsamp, IndexType delta) {
        const auto& c     = m_cfg;
        const auto ncoh   = m_dm_grid_coh.size();
        const auto bw_sub = static_cast<double>(c.bw_sub);
        std::vector<IndexType> d(c.nsub);
        for (SizeType s = 0; s < c.nsub; ++s) {
            const double f_lo = f_min + (static_cast<double>(s) * bw_sub);
            d[s]              = static_cast<IndexType>(std::floor(
                disp_delay(static_cast<double>(c.dm_min), f_min, f_lo) /
                tsamp));
        }
        IndexType smax = 0;
        for (SizeType k = 0; k < ncoh; ++k) {
            for (SizeType ch = 0; ch < m_nchans; ++ch) {
                auto& s = m_shifts[(k * m_nchans) + ch];
                s -= d[ch / m_n_p];
                if (s < 0) {
                    throw std::logic_error(
                        "CohFDMT: negative shift under skewed input");
                }
                smax = std::max(smax, s);
            }
        }
        // Earliest sample any row reads is D before the output sample. The
        // latest: a row of residual delay -dt reads channel c up to dt * g_c
        // after it, g_c the channel's share of the band delay (taken at its
        // upper edge), less the channel's shift on the first trial.
        m_max_delay          = static_cast<SizeType>(smax + delta + 1);
        const double inv_lo2 = 1.0 / (f_min * f_min);
        const double band    = inv_lo2 - (1.0 / (f_max * f_max));
        const double bw_chan = bw_sub / static_cast<double>(m_n_p);
        IndexType ahead      = 0;
        for (SizeType ch = 0; ch < m_nchans; ++ch) {
            const double f_hi = f_min + (static_cast<double>(ch + 1) * bw_chan);
            const double g    = (inv_lo2 - (1.0 / (f_hi * f_hi))) / band;
            const auto reach  = static_cast<IndexType>(
                std::ceil(static_cast<double>(delta) * std::min(1.0, g)));
            ahead = std::max(ahead, reach - m_shifts[ch]);
        }
        const IndexType d_top = d[c.nsub - 1];
        m_skew_top            = static_cast<SizeType>(d_top);
        m_read_offsets.resize(c.nsub);
        for (SizeType i = 0; i < c.nsub; ++i) {
            // Input order: descending input lists the top subband first.
            const SizeType s  = c.format.descending ? c.nsub - 1 - i : i;
            m_read_offsets[i] = static_cast<SizeType>(d_top - d[s]) * m_n_p;
        }
        return static_cast<SizeType>(ahead) + 2;
    }

    static double gib(SizeType bytes) {
        return static_cast<double>(bytes) / static_cast<double>(1ULL << 30U);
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
CohFDMTPlan::CohFDMTPlan(const CohFDMTConfig& config,
                         SizeType lead_nsamps,
                         SizeType max_base_nfft,
                         bool allow_prefer_short)
    : m_impl(std::make_unique<Impl>(
          config, lead_nsamps, max_base_nfft, allow_prefer_short)) {}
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
std::vector<double> CohFDMTPlan::get_channel_frequencies() const {
    return m_impl->channel_frequencies();
}
double CohFDMTPlan::get_tsamp() const noexcept { return m_impl->tsamp(); }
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
SizeType CohFDMTPlan::get_lead_in_nsamps() const noexcept {
    return m_impl->lead_nsamps();
}
double CohFDMTPlan::get_useful_fraction() const noexcept {
    return m_impl->useful_fraction();
}
double CohFDMTPlan::get_output_time_offset() const noexcept {
    return m_impl->output_time_offset();
}
const std::vector<SizeType>&
CohFDMTPlan::get_subband_read_offsets() const noexcept {
    return m_impl->read_offsets();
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
double CohFDMTPlan::get_dm(SizeType idm_coh, SizeType idm_fine) const {
    return m_impl->dm(idm_coh, idm_fine);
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
const std::vector<uint8_t>& CohFDMTPlan::get_row_owned() const noexcept {
    return m_impl->row_owned();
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
CohFDMTPlan::get_effective_variance_grid(SizeType boxcar_width,
                                         std::span<const uint8_t> live) const {
    return m_impl->cached_variance_grid(boxcar_width, live);
}
std::vector<float>
CohFDMTPlan::get_effective_sigma_grid(SizeType boxcar_width,
                                      std::span<const uint8_t> live) const {
    auto grid = m_impl->cached_variance_grid(boxcar_width, live);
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

CohFDMTPlan detail::CohFDMTPlanAccess::make(const CohFDMTConfig& config,
                                            SizeType lead_nsamps,
                                            SizeType max_base_nfft,
                                            bool allow_prefer_short) {
    return CohFDMTPlan(config, lead_nsamps, max_base_nfft, allow_prefer_short);
}
CohFDMTPlan
detail::CohFDMTPlanAccess::make_unchecked(const CohFDMTConfig& config,
                                          SizeType lead_nsamps,
                                          SizeType max_base_nfft,
                                          bool allow_prefer_short) {
    CohFDMTConfig unbounded    = config;
    unbounded.max_memory_bytes = 0;
    auto plan = make(unbounded, lead_nsamps, max_base_nfft, allow_prefer_short);
    plan.m_impl->set_max_memory_bytes(config.max_memory_bytes);
    return plan;
}
SizeType
detail::CohFDMTPlanAccess::lead_nsamps(const CohFDMTPlan& plan) noexcept {
    return plan.m_impl->lead_nsamps();
}
SizeType
detail::CohFDMTPlanAccess::base_nfft(const CohFDMTPlan& plan) noexcept {
    return plan.m_impl->base_nfft();
}
SizeType
detail::CohFDMTPlanAccess::min_base_nfft(const CohFDMTPlan& plan) noexcept {
    return plan.m_impl->min_base_nfft();
}
SizeType
detail::CohFDMTPlanAccess::floor_base_nfft(const CohFDMTPlan& plan) noexcept {
    return plan.m_impl->floor_base_nfft();
}
bool detail::CohFDMTPlanAccess::used_mbin_preference(
    const CohFDMTPlan& plan) noexcept {
    return plan.m_impl->used_mbin_preference();
}
void detail::CohFDMTPlanAccess::fine_variance_matrix(
    const CohFDMTPlan& plan,
    std::span<const uint32_t> widths,
    std::span<const uint32_t> row_indices,
    std::span<const uint8_t> live,
    std::span<double> out) {
    plan.m_impl->fine_variance_matrix(widths, row_indices, live, out);
}

} // namespace dmt::plans
