#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/dm_grids.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/dm_utils.hpp"
#include "dmt/logging.hpp"

// DDMTPlan and the DM grid generators.

namespace dmt::plans {

namespace {

// Single source of truth for converting (dm, precomputed double rate, offset)
// into an integer sample delay. Non-inline callers live in this translation
// unit so CPU and GPU engines always see identical ties-to-even rounding.
[[nodiscard]] SizeType
delay_from_rate(double dm, double rate, SizeType offset) noexcept {
    const auto rel = static_cast<int64_t>(std::nearbyint(dm * rate));
    return static_cast<SizeType>(static_cast<int64_t>(offset) + rel);
}

} // namespace

class DDMTPlan::Impl {
public:
    Impl(float f_min,
         float f_max,
         SizeType nchans,
         float tsamp,
         float dm_max,
         float dm_step,
         float dm_min                       = 0.0F,
         SizeType nbits                     = 32,
         std::span<const uint8_t> kill_mask = {},
         std::optional<float> f_ref         = std::nullopt)
        : m_f_min(f_min),
          m_f_max(f_max),
          m_f_ref(f_ref.value_or(f_min)),
          m_nchans(nchans),
          m_tsamp(tsamp),
          m_nbits(nbits) {
        auto dm_arr = generate_dm_arr(dm_max, dm_step, dm_min);
        validate_inputs(dm_arr, kill_mask);
        configure_plan(std::move(dm_arr), kill_mask);
        logging::debug("DDMT: dm_max={}, dm_min={}, dm_step={}", dm_max, dm_min,
                       dm_step);
    }

    Impl(float f_min,
         float f_max,
         SizeType nchans,
         float tsamp,
         std::span<const float> dm_arr,
         SizeType nbits                     = 32,
         std::span<const uint8_t> kill_mask = {},
         std::optional<float> f_ref         = std::nullopt)
        : m_f_min(f_min),
          m_f_max(f_max),
          m_f_ref(f_ref.value_or(f_min)),
          m_nchans(nchans),
          m_tsamp(tsamp),
          m_nbits(nbits) {
        validate_inputs(dm_arr, kill_mask);
        configure_plan(std::vector<float>(dm_arr.begin(), dm_arr.end()),
                       kill_mask);
        logging::debug("DDMT: dm_count={}", m_container->dm_arr.size());
    }

    Impl(float f_min,
         float f_max,
         SizeType nchans,
         float tsamp,
         const LevinConfig& levin,
         SizeType nbits                     = 32,
         std::span<const uint8_t> kill_mask = {},
         std::optional<float> f_ref         = std::nullopt)
        : m_f_min(f_min),
          m_f_max(f_max),
          m_f_ref(f_ref.value_or(f_min)),
          m_nchans(nchans),
          m_tsamp(tsamp),
          m_nbits(nbits) {
        auto dm_arr =
            levin.piecewise_uniform
                ? utils::generate_levin_dm_grid_piecewise(
                      levin.dm_start, levin.dm_end, tsamp, levin.pulse_width,
                      f_min, f_max, nchans, levin.tol)
                : utils::generate_levin_dm_grid(levin.dm_start, levin.dm_end,
                                                tsamp, levin.pulse_width, f_min,
                                                f_max, nchans, levin.tol);
        validate_inputs(dm_arr, kill_mask);
        configure_plan(std::move(dm_arr), kill_mask);
        logging::debug("DDMT Levin: dm_start={}, dm_end={}, count={}",
                       levin.dm_start, levin.dm_end,
                       m_container->dm_arr.size());
    }

    ~Impl()                                = default;
    Impl(Impl&& other) noexcept            = default;
    Impl& operator=(Impl&& other) noexcept = default;
    // Copying shares immutable rates and container (copy-on-write in
    // set_kill_mask); the copy starts unsealed unless sealed by an engine.
    Impl(const Impl& other)
        : m_f_min(other.m_f_min),
          m_f_max(other.m_f_max),
          m_f_ref(other.m_f_ref),
          m_nchans(other.m_nchans),
          m_tsamp(other.m_tsamp),
          m_nbits(other.m_nbits),
          m_rates(other.m_rates),
          m_container(other.m_container),
          m_sealed(other.m_sealed) {}
    Impl& operator=(const Impl& other) = default;

    float get_f_min() const noexcept { return m_f_min; }
    float get_f_max() const noexcept { return m_f_max; }
    float get_f_ref() const noexcept { return m_f_ref; }
    SizeType get_time_offset() const noexcept {
        return m_container->time_offset;
    }
    SizeType get_max_delay() const noexcept { return m_container->max_delay; }
    SizeType get_nchans() const noexcept { return m_nchans; }
    float get_tsamp() const noexcept { return m_tsamp; }
    std::vector<float> get_dm_arr() const { return m_container->dm_arr; }
    const DDMTPlanContainer& get_container() const noexcept {
        return *m_container;
    }
    [[nodiscard]] std::vector<float> get_dm_grid() const {
        return m_container->dm_arr;
    }
    [[nodiscard]] std::vector<float> get_fractional_delay_table() const {
        return m_container->fractional_delay_table;
    }
    SizeType get_nbits() const noexcept { return m_nbits; }
    [[nodiscard]] std::vector<uint8_t> get_kill_mask() const {
        return m_container->kill_mask;
    }
    void seal() noexcept { m_sealed = true; }
    void set_kill_mask(std::span<const uint8_t> kill_mask) {
        if (m_sealed) {
            throw std::invalid_argument(
                "DDMTPlan: kill_mask cannot be changed after the plan is "
                "bound to an engine");
        }
        if (kill_mask.size() != m_nchans) {
            throw std::invalid_argument(
                fmt::format("DDMT: kill_mask size={} must equal nchans={}",
                            kill_mask.size(), m_nchans));
        }
        auto next = std::make_shared<DDMTPlanContainer>(*m_container);
        next->kill_mask.resize(kill_mask.size());
        for (SizeType i = 0; i < kill_mask.size(); ++i) {
            next->kill_mask[i] = kill_mask[i] == 0 ? 0 : 1;
        }
        m_container = std::move(next);
    }

    [[nodiscard]] SizeType delay(SizeType idm, SizeType chan) const {
        if (idm >= m_container->dm_arr.size() || chan >= m_nchans) {
            throw std::out_of_range(fmt::format(
                "DDMTPlan::delay: (idm={}, chan={}) out of bounds ({} x {})",
                idm, chan, m_container->dm_arr.size(), m_nchans));
        }
        return delay_from_rate(static_cast<double>(m_container->dm_arr[idm]),
                               (*m_rates)[chan], m_container->time_offset);
    }

    void fill_delays(SizeType idm0,
                     SizeType ndm,
                     SizeType c0,
                     SizeType nc,
                     std::span<int32_t> out) const {
        const auto total_dm = m_container->dm_arr.size();
        if (idm0 > total_dm || ndm > total_dm - idm0 || c0 > m_nchans ||
            nc > m_nchans - c0) {
            throw std::out_of_range(fmt::format(
                "DDMTPlan::fill_delays: range [{}+{}, {}+{}) out of bounds "
                "({} x {})",
                idm0, ndm, c0, nc, total_dm, m_nchans));
        }
        if (ndm > 0 && nc > 0 && out.size() < ndm * nc) {
            throw std::invalid_argument(fmt::format(
                "DDMTPlan::fill_delays: output span size {} < {} * {}",
                out.size(), ndm, nc));
        }
        constexpr auto kIntMax =
            static_cast<SizeType>(std::numeric_limits<int32_t>::max());
        if (m_container->max_delay > kIntMax) {
            throw std::overflow_error(fmt::format(
                "DDMTPlan::fill_delays: max_delay {} exceeds int32_t ({})",
                m_container->max_delay, kIntMax));
        }
        const auto offset = m_container->time_offset;
        const auto* dms   = m_container->dm_arr.data();
        const auto* rates = m_rates->data();
        for (SizeType d = 0; d < ndm; ++d) {
            const auto dm = static_cast<double>(dms[idm0 + d]);
            auto* row     = out.data() + (d * nc);
            for (SizeType j = 0; j < nc; ++j) {
                row[j] = static_cast<int32_t>(
                    delay_from_rate(dm, rates[c0 + j], offset));
            }
        }
    }

    void fill_delays_indexed(std::span<const SizeType> dm_indices,
                             std::span<const int> chans,
                             std::span<int32_t> out) const {
        const auto ndm = dm_indices.size();
        const auto nc  = chans.size();
        if (ndm > 0 && nc > 0 && out.size() < ndm * nc) {
            throw std::invalid_argument(fmt::format(
                "DDMTPlan::fill_delays_indexed: output span size {} < {} * {}",
                out.size(), ndm, nc));
        }
        constexpr auto kIntMax =
            static_cast<SizeType>(std::numeric_limits<int32_t>::max());
        if (m_container->max_delay > kIntMax) {
            throw std::overflow_error(fmt::format(
                "DDMTPlan::fill_delays_indexed: max_delay {} exceeds int32_t "
                "({})",
                m_container->max_delay, kIntMax));
        }
        const auto total_dm = m_container->dm_arr.size();
        for (const auto idm : dm_indices) {
            if (idm >= total_dm) {
                throw std::out_of_range(fmt::format(
                    "DDMTPlan::fill_delays_indexed: dm index {} >= {}", idm,
                    total_dm));
            }
        }
        for (const int c : chans) {
            if (c < 0 || static_cast<SizeType>(c) >= m_nchans) {
                throw std::out_of_range(fmt::format(
                    "DDMTPlan::fill_delays_indexed: channel {} out of [0, {})",
                    c, m_nchans));
            }
        }
        const auto offset = m_container->time_offset;
        const auto* dms   = m_container->dm_arr.data();
        const auto* rates = m_rates->data();
        for (SizeType d = 0; d < ndm; ++d) {
            const auto dm = static_cast<double>(dms[dm_indices[d]]);
            auto* row     = out.data() + (d * nc);
            for (SizeType j = 0; j < nc; ++j) {
                row[j] = static_cast<int32_t>(delay_from_rate(
                    dm, rates[static_cast<SizeType>(chans[j])], offset));
            }
        }
    }

    [[nodiscard]] std::vector<SizeType> compute_delay_table() const {
        const auto ndm    = m_container->dm_arr.size();
        const auto offset = m_container->time_offset;
        const auto* dms   = m_container->dm_arr.data();
        const auto* rates = m_rates->data();
        std::vector<SizeType> table(ndm * m_nchans);
        for (SizeType d = 0; d < ndm; ++d) {
            const auto dm = static_cast<double>(dms[d]);
            auto* row     = table.data() + (d * m_nchans);
            for (SizeType c = 0; c < m_nchans; ++c) {
                row[c] = delay_from_rate(dm, rates[c], offset);
            }
        }
        return table;
    }

    [[nodiscard]] float get_effective_variance() const noexcept {
        return static_cast<float>(count_active_chans());
    }
    [[nodiscard]] float get_effective_sigma() const noexcept {
        return std::sqrt(get_effective_variance());
    }
    [[nodiscard]] std::vector<float> get_effective_variance_grid() const {
        return std::vector<float>(m_container->dm_arr.size(),
                                  get_effective_variance());
    }
    [[nodiscard]] std::vector<float> get_effective_sigma_grid() const {
        return std::vector<float>(m_container->dm_arr.size(),
                                  get_effective_sigma());
    }

private:
    float m_f_min;
    float m_f_max;
    float m_f_ref;
    SizeType m_nchans;
    float m_tsamp;
    SizeType m_nbits;

    std::shared_ptr<const std::vector<double>> m_rates;
    std::shared_ptr<const DDMTPlanContainer> m_container;
    bool m_sealed{false};

    static void canonicalize_mask(std::vector<uint8_t>& mask) {
        for (auto& value : mask) {
            value = value == 0 ? uint8_t{0} : uint8_t{1};
        }
    }

    [[nodiscard]] SizeType count_active_chans() const noexcept {
        return static_cast<SizeType>(std::ranges::count(
            m_container->kill_mask, static_cast<uint8_t>(1)));
    }

    void validate_inputs(std::span<const float> dm_arr,
                         std::span<const uint8_t> kill_mask) const {
        if (!utils::is_finite_bits(m_f_min) ||
            !utils::is_finite_bits(m_f_max) ||
            !utils::is_finite_bits(m_tsamp)) {
            throw std::invalid_argument(
                "DDMT: f_min, f_max and tsamp must be finite");
        }
        if (!(m_f_min > 0.0F)) {
            throw std::invalid_argument(
                fmt::format("DDMT: f_min={} must be positive", m_f_min));
        }
        if (m_f_min >= m_f_max) {
            throw std::invalid_argument("f_min must be less than f_max");
        }
        if (!utils::is_finite_bits(m_f_ref) ||
            (m_f_ref != m_f_min && m_f_ref != m_f_max)) {
            throw std::invalid_argument(fmt::format(
                "DDMT: f_ref={} MHz must be either f_min={} or f_max={}",
                m_f_ref, m_f_min, m_f_max));
        }
        if (m_tsamp <= 0) {
            throw std::invalid_argument("tsamp must be greater than 0");
        }
        if (m_nchans <= 0) {
            throw std::invalid_argument("nchans must be greater than 0");
        }
        if (dm_arr.empty()) {
            throw std::invalid_argument("dm_arr must not be empty");
        }
        for (const float dm : dm_arr) {
            if (!utils::is_finite_bits(dm) || !(dm >= 0.0F)) {
                throw std::invalid_argument(
                    "DDMT: DM trials must be finite and >= 0");
            }
        }
        if (m_nbits != 1 && m_nbits != 2 && m_nbits != 4 && m_nbits != 8 &&
            m_nbits != 16 && m_nbits != 32) {
            throw std::invalid_argument(fmt::format(
                "DDMT: nbits={} must be one of 1, 2, 4, 8, 16, 32", m_nbits));
        }
        if (!kill_mask.empty() && kill_mask.size() != m_nchans) {
            throw std::invalid_argument(
                fmt::format("DDMT: kill_mask size={} must equal nchans={}",
                            kill_mask.size(), m_nchans));
        }
        if (m_nbits < 32) {
            // Worst case (no kill_mask applied yet): every channel at the
            // maximum representable value for nbits. The int32_t
            // accumulator used by the packed execute() path must not
            // overflow.
            const auto max_val = static_cast<double>((1U << m_nbits) - 1U);
            const auto max_sum = max_val * static_cast<double>(m_nchans);
            if (max_sum >
                static_cast<double>(std::numeric_limits<int32_t>::max())) {
                throw std::invalid_argument(fmt::format(
                    "DDMT: nbits={} with nchans={} can overflow the "
                    "int32_t accumulator (worst-case sum {})",
                    m_nbits, m_nchans, max_sum));
            }
        }
    }

    void configure_plan(std::vector<float> dm_arr,
                        std::span<const uint8_t> kill_mask) {
        auto c    = std::make_shared<DDMTPlanContainer>();
        c->nchans = m_nchans;
        c->dm_arr = std::move(dm_arr);
        c->nbits  = m_nbits;
        c->kill_mask =
            kill_mask.empty()
                ? std::vector<uint8_t>(m_nchans, 1)
                : std::vector<uint8_t>(kill_mask.begin(), kill_mask.end());
        canonicalize_mask(c->kill_mask);
        // Channel c is centred at f_min + (c + 1/2) df; output times refer
        // to f_ref (get_f_ref(), get_time_offset()).
        const double df =
            (static_cast<double>(m_f_max) - static_cast<double>(m_f_min)) /
            static_cast<double>(m_nchans);
        const auto f_ref = static_cast<double>(m_f_ref);
        c->time_offset   = utils::generate_delay_offset(
            c->dm_arr, m_nchans, m_f_min, df, m_tsamp, f_ref);
        auto rates = std::make_shared<std::vector<double>>(
            utils::generate_delay_rates(m_nchans, m_f_min, df, m_tsamp, f_ref));
        c->fractional_delay_table.resize(m_nchans);
        for (SizeType ch = 0; ch < m_nchans; ++ch) {
            c->fractional_delay_table[ch] = static_cast<float>((*rates)[ch]);
        }
        // Delay is monotone in DM (>= 0) and strictly decreasing in channel
        // index, so checking the four extreme corners validates every entry
        // and yields the exact max_delay in O(ndm + nchans).
        const auto [dm_lo, dm_hi] = std::ranges::minmax(c->dm_arr);
        const double r0           = rates->front();
        const double r1           = rates->back();
        const SizeType d00        = utils::compute_delay_checked(
            static_cast<double>(dm_lo), r0, c->time_offset);
        const SizeType d01 = utils::compute_delay_checked(
            static_cast<double>(dm_lo), r1, c->time_offset);
        const SizeType d10 = utils::compute_delay_checked(
            static_cast<double>(dm_hi), r0, c->time_offset);
        const SizeType d11 = utils::compute_delay_checked(
            static_cast<double>(dm_hi), r1, c->time_offset);
        c->max_delay = std::max({d00, d01, d10, d11});

        m_rates     = std::move(rates);
        m_container = std::move(c);
    }

    static std::vector<float>
    generate_dm_arr(float dm_max, float dm_step, float dm_min) {
        if (!utils::is_finite_bits(dm_min) || !utils::is_finite_bits(dm_max) ||
            !utils::is_finite_bits(dm_step)) {
            throw std::invalid_argument(
                "DDMT: dm_min, dm_max and dm_step must be finite");
        }
        if (dm_step <= 0.0F || dm_min > dm_max) {
            return {};
        }

        // Number of steps: floor((max - min) / step) + 1. The span is
        // computed in double so a non-finite or overflowing count is rejected
        // before it is cast to SizeType.
        const double steps = std::floor(
            (static_cast<double>(dm_max) - static_cast<double>(dm_min)) /
            static_cast<double>(dm_step));
        if (!(steps >= 0.0) ||
            steps >=
                static_cast<double>(std::numeric_limits<SizeType>::max())) {
            throw std::invalid_argument("DDMT: DM grid is too large");
        }
        const auto count = static_cast<SizeType>(steps) + 1;

        std::vector<float> dm_arr;
        dm_arr.reserve(count);

        for (SizeType i = 0; i < count; ++i) {
            dm_arr.push_back(dm_min + (static_cast<float>(i) * dm_step));
        }

        return dm_arr;
    }
};

// --- Definitions for DDMTPlan ---

DDMTPlan::DDMTPlan(float f_min,
                   float f_max,
                   SizeType nchans,
                   float tsamp,
                   float dm_max,
                   float dm_step,
                   float dm_min,
                   SizeType nbits,
                   std::span<const uint8_t> kill_mask,
                   std::optional<float> f_ref)
    : m_impl(std::make_unique<Impl>(f_min,
                                    f_max,
                                    nchans,
                                    tsamp,
                                    dm_max,
                                    dm_step,
                                    dm_min,
                                    nbits,
                                    kill_mask,
                                    f_ref)) {}

DDMTPlan::DDMTPlan(float f_min,
                   float f_max,
                   SizeType nchans,
                   float tsamp,
                   std::span<const float> dm_arr,
                   SizeType nbits,
                   std::span<const uint8_t> kill_mask,
                   std::optional<float> f_ref)
    : m_impl(std::make_unique<Impl>(
          f_min, f_max, nchans, tsamp, dm_arr, nbits, kill_mask, f_ref)) {}

DDMTPlan::DDMTPlan(float f_min,
                   float f_max,
                   SizeType nchans,
                   float tsamp,
                   const LevinConfig& levin,
                   SizeType nbits,
                   std::span<const uint8_t> kill_mask,
                   std::optional<float> f_ref)
    : m_impl(std::make_unique<Impl>(
          f_min, f_max, nchans, tsamp, levin, nbits, kill_mask, f_ref)) {}

DDMTPlan::~DDMTPlan()                              = default;
DDMTPlan::DDMTPlan(DDMTPlan&&) noexcept            = default;
DDMTPlan& DDMTPlan::operator=(DDMTPlan&&) noexcept = default;
DDMTPlan::DDMTPlan(const DDMTPlan& other)
    : m_impl(std::make_unique<Impl>(*other.m_impl)) {}

DDMTPlan& DDMTPlan::operator=(const DDMTPlan& other) {
    if (this != &other) {
        m_impl = std::make_unique<Impl>(*other.m_impl);
    }
    return *this;
}
float DDMTPlan::get_f_min() const noexcept { return m_impl->get_f_min(); }
float DDMTPlan::get_f_max() const noexcept { return m_impl->get_f_max(); }
float DDMTPlan::get_f_ref() const noexcept { return m_impl->get_f_ref(); }
SizeType DDMTPlan::get_nchans() const noexcept { return m_impl->get_nchans(); }
float DDMTPlan::get_tsamp() const noexcept { return m_impl->get_tsamp(); }
std::vector<float> DDMTPlan::get_dm_arr() const { return m_impl->get_dm_arr(); }
const DDMTPlanContainer& DDMTPlan::get_container() const noexcept {
    return m_impl->get_container();
}
std::vector<float> DDMTPlan::get_dm_grid() const {
    return m_impl->get_dm_grid();
}
SizeType DDMTPlan::get_time_offset() const noexcept {
    return m_impl->get_time_offset();
}
SizeType DDMTPlan::get_max_delay() const noexcept {
    return m_impl->get_max_delay();
}
SizeType DDMTPlan::delay(SizeType idm, SizeType chan) const {
    return m_impl->delay(idm, chan);
}
void DDMTPlan::fill_delays(SizeType idm0,
                           SizeType ndm,
                           SizeType c0,
                           SizeType nc,
                           std::span<int32_t> out) const {
    m_impl->fill_delays(idm0, ndm, c0, nc, out);
}
void DDMTPlan::fill_delays_indexed(std::span<const SizeType> dm_indices,
                                   std::span<const int> chans,
                                   std::span<int32_t> out) const {
    m_impl->fill_delays_indexed(dm_indices, chans, out);
}
std::vector<SizeType> DDMTPlan::compute_delay_table() const {
    return m_impl->compute_delay_table();
}
std::vector<float> DDMTPlan::get_fractional_delay_table() const {
    return m_impl->get_fractional_delay_table();
}
SizeType DDMTPlan::get_nbits() const noexcept { return m_impl->get_nbits(); }
std::vector<uint8_t> DDMTPlan::get_kill_mask() const {
    return m_impl->get_kill_mask();
}
std::string DDMTPlan::summary() const {
    const auto dms       = get_dm_arr();
    const auto max_delay = get_max_delay();
    const auto kill_mask = get_kill_mask();
    const auto n_masked  = static_cast<SizeType>(
        std::ranges::count(kill_mask, static_cast<uint8_t>(0)));
    const auto [dm_lo, dm_hi] =
        dms.empty() ? std::pair{0.0F, 0.0F}
                    : std::pair{std::ranges::min(dms), std::ranges::max(dms)};
    return fmt::format(
        "*** DDMT Plan Summary ***\n"
        "Band: {} - {} MHz, {} channels ({} masked), tsamp {} s\n"
        "Delays from channel centres, reference f_ref {} MHz, "
        "time offset {} samples\n"
        "DM trials: {} over [{}, {}] pc cm^-3, max delay {} samples\n"
        "Input: {}\n",
        get_f_min(), get_f_max(), get_nchans(), n_masked, get_tsamp(),
        get_f_ref(), get_time_offset(), dms.size(), dm_lo, dm_hi, max_delay,
        get_nbits() == 32 ? std::string("float32")
                          : fmt::format("packed {}-bit", get_nbits()));
}
void DDMTPlan::set_kill_mask(std::span<const uint8_t> kill_mask) {
    m_impl->set_kill_mask(kill_mask);
}
void DDMTPlan::seal() noexcept { m_impl->seal(); }
float DDMTPlan::get_effective_variance() const noexcept {
    return m_impl->get_effective_variance();
}
float DDMTPlan::get_effective_sigma() const noexcept {
    return m_impl->get_effective_sigma();
}
std::vector<float> DDMTPlan::get_effective_variance_grid() const {
    return m_impl->get_effective_variance_grid();
}
std::vector<float> DDMTPlan::get_effective_sigma_grid() const {
    return m_impl->get_effective_sigma_grid();
}
namespace {
// The public Levin grids are band grids: at least two channels, as the DM
// grid builders require (dm_grids.cpp validate_band).
void check_levin_nchans(SizeType nchans) {
    if (nchans < 2) {
        throw std::invalid_argument(fmt::format(
            "Levin DM grid: invalid nchans={} (must be >= 2)", nchans));
    }
}
} // namespace

std::vector<float> DDMTPlan::generate_levin_dm_grid(float dm_start,
                                                    float dm_end,
                                                    float tsamp,
                                                    float pulse_width,
                                                    float f_min,
                                                    float f_max,
                                                    SizeType nchans,
                                                    float tol) {
    check_levin_nchans(nchans);
    return utils::generate_levin_dm_grid(dm_start, dm_end, tsamp, pulse_width,
                                         f_min, f_max, nchans, tol);
}
std::vector<float>
DDMTPlan::generate_levin_dm_grid_piecewise(float dm_start,
                                           float dm_end,
                                           float tsamp,
                                           float pulse_width,
                                           float f_min,
                                           float f_max,
                                           SizeType nchans,
                                           float tol,
                                           SizeType min_run) {
    check_levin_nchans(nchans);
    return utils::generate_levin_dm_grid_piecewise(dm_start, dm_end, tsamp,
                                                   pulse_width, f_min, f_max,
                                                   nchans, tol, min_run);
}

} // namespace dmt::plans
