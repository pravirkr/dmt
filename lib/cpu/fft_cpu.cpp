#include "lib/internal/fft.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <fftw3.h>
#include <fmt/format.h>

#include "dmt/common/fft_config.hpp"

#include "lib/internal/logging.hpp"

namespace dmt::utils {

namespace {
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<std::size_t> g_fft_allocations{0};
} // namespace

void note_fft_allocation() noexcept {
    g_fft_allocations.fetch_add(1, std::memory_order_relaxed);
}

std::size_t fft_allocation_count() noexcept {
    return g_fft_allocations.load(std::memory_order_relaxed);
}

namespace {

std::mutex& fftw_planner_mutex() {
    static std::mutex mutex;
    return mutex;
}

// Initial planner effort: DMT_FFTW_PLANNER (estimate, measure, patient or
// exhaustive), else ESTIMATE.
fft::Planner planner_from_env() noexcept {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): no setenv in the library
    const char* env = std::getenv("DMT_FFTW_PLANNER");
    if (env == nullptr) {
        return fft::Planner::kEstimate;
    }
    std::string v(env);
    for (auto& ch : v) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (v == "measure") {
        return fft::Planner::kMeasure;
    }
    if (v == "patient") {
        return fft::Planner::kPatient;
    }
    if (v == "exhaustive") {
        return fft::Planner::kExhaustive;
    }
    return fft::Planner::kEstimate;
}

std::atomic<fft::Planner>& planner_setting() {
    static std::atomic<fft::Planner> planner{planner_from_env()};
    return planner;
}

// DMT_FFTW_WISDOM names a wisdom file: imported before the first plan and
// rewritten after every timed plan, so measured plans are paid for once per
// machine. Both run under the planner mutex.
const std::string& env_wisdom_path() {
    static const std::string kPath = [] {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once
        const char* env = std::getenv("DMT_FFTW_WISDOM");
        return env == nullptr ? std::string{} : std::string(env);
    }();
    return kPath;
}

void import_env_wisdom_locked() noexcept {
    static bool done = false;
    if (done) {
        return;
    }
    done             = true;
    const auto& path = env_wisdom_path();
    if (!path.empty()) {
        fftwf_import_wisdom_from_filename(path.c_str());
    }
}

void export_env_wisdom_locked(unsigned flags) noexcept {
    const auto& path = env_wisdom_path();
    if (!path.empty() && (flags & FFTW_ESTIMATE) == 0U) {
        fftwf_export_wisdom_to_filename(path.c_str());
    }
}

struct PlanDeleter {
    using pointer = fftwf_plan;
    void operator()(fftwf_plan plan) const noexcept {
        const std::scoped_lock lock(fftw_planner_mutex());
        fftwf_destroy_plan(plan);
    }
};
using FFTWPlan = std::unique_ptr<fftwf_plan_s, PlanDeleter>;

using FFTWBuffer = std::unique_ptr<float, decltype(&fftwf_free)>;

/// Scratch for the planner, which may overwrite it.
FFTWBuffer plan_scratch(SizeType floats) {
    FFTWBuffer buf(fftwf_alloc_real(std::max<SizeType>(floats, 1)),
                   &fftwf_free);
    if (!buf) {
        throw std::bad_alloc();
    }
    return buf;
}

bool is_c2c(FFTKind kind) noexcept {
    return kind == FFTKind::kC2CForward || kind == FFTKind::kC2CBackward;
}

/// `howmany` transforms of length n, rows idist and odist elements (real or
/// complex) apart; null on failure. C2C is in place, on `in`.
fftwf_plan plan_many(FFTKind kind,
                     int n,
                     int howmany,
                     float* in,
                     int idist,
                     float* out,
                     int odist,
                     unsigned flags) {
    auto* cin = reinterpret_cast<fftwf_complex*>(in);
    if (kind == FFTKind::kR2C) {
        return fftwf_plan_many_dft_r2c(1, &n, howmany, in, nullptr, 1, idist,
                                       reinterpret_cast<fftwf_complex*>(out),
                                       nullptr, 1, odist, flags);
    }
    if (kind == FFTKind::kC2R) {
        return fftwf_plan_many_dft_c2r(1, &n, howmany, cin, nullptr, 1, idist,
                                       out, nullptr, 1, odist, flags);
    }
    return fftwf_plan_many_dft(
        1, &n, howmany, cin, nullptr, 1, idist, cin, nullptr, 1, odist,
        kind == FFTKind::kC2CForward ? FFTW_FORWARD : FFTW_BACKWARD, flags);
}

int to_fftw_int(SizeType value, std::string_view what) {
    if (value > static_cast<SizeType>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            fmt::format("FFTWManager: {} exceeds FFTW int limit", what));
    }
    return static_cast<int>(value);
}

void check_extent(SizeType count, SizeType stride, std::string_view what) {
    const bool fits =
        stride == 0 || count <= (std::numeric_limits<SizeType>::max() / stride);
    if (!fits) {
        throw std::invalid_argument(
            fmt::format("FFTWManager: {} * batch overflows SizeType", what));
    }
}

struct Slice {
    SizeType offset{};
    SizeType count{};
    bool use_extra{};
};

Slice slice_for(int worker, SizeType base, SizeType n_extra) {
    const auto w = static_cast<SizeType>(worker);
    if (w < n_extra) {
        return Slice{
            .offset    = w * (base + 1),
            .count     = base + 1,
            .use_extra = true,
        };
    }
    return Slice{
        .offset    = (n_extra * (base + 1)) + ((w - n_extra) * base),
        .count     = base,
        .use_extra = false,
    };
}

} // namespace

class FFTWManager::Impl {
public:
    Impl(FFTKind kind, SizeType length, SizeType howmany, int nthreads)
        : m_kind(kind),
          m_length(length),
          m_howmany(howmany),
          m_n_complex(is_c2c(kind) ? length : (length / 2) + 1) {
        if (length == 0 || howmany == 0) {
            throw std::invalid_argument(
                fmt::format("FFTWManager: length and howmany must be positive: "
                            "length={}, howmany={}",
                            length, howmany));
        }
        check_extent(howmany, length, "length");
        if (!is_c2c(kind)) {
            check_extent(howmany, m_n_complex, "n_complex");
        }

        const int threads = std::max(1, nthreads);
        m_n_workers =
            static_cast<int>(std::min(static_cast<SizeType>(threads), howmany));
        m_base    = howmany / static_cast<SizeType>(m_n_workers);
        m_n_extra = howmany % static_cast<SizeType>(m_n_workers);

        if (m_n_extra > 0) {
            m_plan_extra = make_plan(m_base + 1);
        }
        m_plan_base = make_plan(m_base);
        logging::debug("FFTWManager: kind={} length={} howmany={} workers={} "
                       "base={} extra_workers={}",
                       static_cast<int>(kind), length, howmany, m_n_workers,
                       m_base, m_n_extra);
    }

    void execute(std::span<ComplexType> data) const {
        if (!is_c2c(m_kind)) {
            throw std::logic_error(
                "FFTWManager: execute(complex) requires a C2C plan");
        }
        const SizeType expected = m_howmany * m_length;
        if (data.size() != expected) {
            throw std::invalid_argument(
                fmt::format("FFTWManager: complex span size {} != {}",
                            data.size(), expected));
        }
        auto* ptr              = reinterpret_cast<fftwf_complex*>(data.data());
        const int n_workers    = m_n_workers;
        const SizeType base    = m_base;
        const SizeType n_extra = m_n_extra;
        const SizeType length  = m_length;
        fftwf_plan plan_base   = m_plan_base.get();
        fftwf_plan plan_extra  = m_plan_extra.get();
#pragma omp parallel for num_threads(n_workers) schedule(static) default(none) \
    shared(ptr, n_workers, base, n_extra, length, plan_base, plan_extra)
        for (int worker = 0; worker < n_workers; ++worker) {
            const Slice slice  = slice_for(worker, base, n_extra);
            fftwf_plan plan    = slice.use_extra ? plan_extra : plan_base;
            fftwf_complex* row = ptr + (slice.offset * length);
            fftwf_execute_dft(plan, row, row);
        }
    }

    void execute(std::span<float> real, std::span<ComplexType> freq) const {
        if (is_c2c(m_kind)) {
            throw std::logic_error("FFTWManager: execute(real, freq) requires "
                                   "an R2C or C2R plan");
        }
        const SizeType n_real    = m_howmany * m_length;
        const SizeType n_complex = m_howmany * m_n_complex;
        if (real.size() != n_real || freq.size() != n_complex) {
            throw std::invalid_argument(fmt::format(
                "FFTWManager: span sizes real={} freq={} != {} and {}",
                real.size(), freq.size(), n_real, n_complex));
        }
        auto* real_ptr         = real.data();
        auto* freq_ptr         = reinterpret_cast<fftwf_complex*>(freq.data());
        const int n_workers    = m_n_workers;
        const SizeType base    = m_base;
        const SizeType n_extra = m_n_extra;
        const SizeType length  = m_length;
        const SizeType n_freq  = m_n_complex;
        const bool forward     = m_kind == FFTKind::kR2C;
        fftwf_plan plan_base   = m_plan_base.get();
        fftwf_plan plan_extra  = m_plan_extra.get();
#pragma omp parallel for num_threads(n_workers) schedule(static) default(none) \
    shared(real_ptr, freq_ptr, n_workers, base, n_extra, length, n_freq,       \
               forward, plan_base, plan_extra)
        for (int worker = 0; worker < n_workers; ++worker) {
            const Slice slice       = slice_for(worker, base, n_extra);
            fftwf_plan plan         = slice.use_extra ? plan_extra : plan_base;
            float* real_row         = real_ptr + (slice.offset * length);
            fftwf_complex* freq_row = freq_ptr + (slice.offset * n_freq);
            if (forward) {
                fftwf_execute_dft_r2c(plan, real_row, freq_row);
            } else {
                fftwf_execute_dft_c2r(plan, freq_row, real_row);
            }
        }
    }

private:
    [[nodiscard]] FFTWPlan make_plan(SizeType howmany) const {
        const bool real_in   = m_kind == FFTKind::kR2C;
        const bool real_out  = m_kind == FFTKind::kC2R;
        const SizeType idist = real_in ? m_length : m_n_complex;
        const SizeType odist = real_out ? m_length : m_n_complex;
        const int n          = to_fftw_int(m_length, "length");
        const int hm         = to_fftw_int(howmany, "howmany");
        const auto in  = plan_scratch((real_in ? 1 : 2) * idist * howmany);
        const auto out = plan_scratch(
            is_c2c(m_kind) ? 0 : (real_out ? 1 : 2) * odist * howmany);
        FFTWPlan plan;
        {
            const std::scoped_lock lock(fftw_planner_mutex());
            // Caller slices and worker sub-batches have any alignment.
            const unsigned flags = fftw_planner_flags() | FFTW_UNALIGNED;
            import_env_wisdom_locked();
            plan.reset(plan_many(m_kind, n, hm, in.get(),
                                 static_cast<int>(idist), out.get(),
                                 static_cast<int>(odist), flags));
            export_env_wisdom_locked(flags);
        }
        if (!plan) {
            throw std::runtime_error(fmt::format(
                "FFTWManager: failed to create plan (kind={}, n={}, "
                "howmany={})",
                static_cast<int>(m_kind), m_length, howmany));
        }
        return plan;
    }

    FFTKind m_kind;
    SizeType m_length;
    SizeType m_howmany;
    SizeType m_n_complex;
    int m_n_workers{1};
    SizeType m_base{0};
    SizeType m_n_extra{0};
    FFTWPlan m_plan_base;
    FFTWPlan m_plan_extra;
};

FFTWManager::FFTWManager(FFTKind kind,
                         SizeType length,
                         SizeType howmany,
                         int nthreads)
    : m_impl(std::make_unique<Impl>(kind, length, howmany, nthreads)) {}
FFTWManager::~FFTWManager()                                       = default;
FFTWManager::FFTWManager(FFTWManager&& other) noexcept            = default;
FFTWManager& FFTWManager::operator=(FFTWManager&& other) noexcept = default;

void FFTWManager::execute(std::span<ComplexType> data) const {
    m_impl->execute(data);
}
void FFTWManager::execute(std::span<float> real,
                          std::span<ComplexType> freq) const {
    m_impl->execute(real, freq);
}

double r2c_cost_per_nlogn(SizeType n) {
    if (n < 2) {
        return 1.0;
    }
    static std::mutex cache_mu;
    static std::unordered_map<SizeType, double> cache;
    {
        const std::scoped_lock lock(cache_mu);
        if (const auto it = cache.find(n); it != cache.end()) {
            return it->second;
        }
    }
    const int ni = to_fftw_int(n, "length");
    // Planning scratch with FFTVector's alignment, not an FFTVector: memory
    // estimates call this, and fft_allocation_count() counts engine storage.
    const auto scratch = [](std::size_t bytes) {
        const std::size_t padded =
            (bytes + kFFTAlignment - 1) / kFFTAlignment * kFFTAlignment;
        // NOLINTNEXTLINE(cppcoreguidelines-owning-memory,cppcoreguidelines-no-malloc,hicpp-no-malloc)
        void* p = std::aligned_alloc(kFFTAlignment, padded);
        if (p == nullptr) {
            throw std::bad_alloc();
        }
        // NOLINTNEXTLINE(cppcoreguidelines-owning-memory,cppcoreguidelines-no-malloc,hicpp-no-malloc)
        return std::unique_ptr<void, decltype(&std::free)>(p, &std::free);
    };
    // Query an in-place 1D R2C plan (same pointer for in/out): engine plans
    // are always out-of-place, so imported out-of-place wisdom never changes
    // this deterministic cost model.
    const auto buf = scratch(((n / 2) + 1) * sizeof(ComplexType));
    fftwf_plan raw = nullptr;
    {
        const std::scoped_lock lock(fftw_planner_mutex());
        raw = fftwf_plan_dft_r2c_1d(ni, static_cast<float*>(buf.get()),
                                    static_cast<fftwf_complex*>(buf.get()),
                                    FFTW_ESTIMATE);
    }
    if (raw == nullptr) {
        return 1.0;
    }
    const FFTWPlan plan{raw}; // destroyed under its own lock
    const double nd   = static_cast<double>(n);
    const double cost = fftwf_estimate_cost(plan.get()) / (nd * std::log2(nd));
    {
        const std::scoped_lock lock(cache_mu);
        cache.emplace(n, cost);
    }
    return cost;
}

unsigned fftw_planner_flags() noexcept {
    switch (planner_setting().load(std::memory_order_relaxed)) {
    case fft::Planner::kMeasure:
        return FFTW_MEASURE;
    case fft::Planner::kPatient:
        return FFTW_PATIENT;
    case fft::Planner::kExhaustive:
        return FFTW_EXHAUSTIVE;
    case fft::Planner::kEstimate:
        break;
    }
    return FFTW_ESTIMATE;
}

class FFTWRowPlan::Impl {
public:
    Impl(FFTKind kind,
         SizeType length,
         SizeType howmany,
         SizeType in_dist,
         SizeType out_dist) {
        if (length == 0 || howmany == 0) {
            throw std::invalid_argument(
                "FFTWRowPlan: length and howmany must be positive");
        }
        const SizeType n_complex = is_c2c(kind) ? length : (length / 2) + 1;
        // Natural distances: real rows `length`, complex rows `n_complex`.
        const bool real_in  = kind == FFTKind::kR2C;
        const bool real_out = kind == FFTKind::kC2R;
        const SizeType idist =
            in_dist != 0 ? in_dist : (real_in ? length : n_complex);
        const SizeType odist =
            out_dist != 0 ? out_dist : (real_out ? length : n_complex);
        if (is_c2c(kind) && idist != odist) {
            throw std::invalid_argument(
                "FFTWRowPlan: C2C plans are in-place (in_dist == out_dist)");
        }
        check_extent(howmany, idist, "in_dist");
        check_extent(howmany, odist, "out_dist");
        const int n  = to_fftw_int(length, "length");
        const int hm = to_fftw_int(howmany, "howmany");
        const int id = to_fftw_int(idist, "in_dist");
        const int od = to_fftw_int(odist, "out_dist");

        // Plan on kFFTAlignment-aligned scratch so the plan's alignment
        // assumptions hold for every aligned array given to execute.
        const SizeType in_floats  = (real_in ? 1 : 2) * idist * howmany;
        const SizeType out_floats = (real_out ? 1 : 2) * odist * howmany;
        FFTVector<float> in_buf(in_floats);
        FFTVector<float> out_buf(is_c2c(kind) ? 0 : out_floats);
        const std::scoped_lock lock(fftw_planner_mutex());
        const unsigned flags = fftw_planner_flags();
        import_env_wisdom_locked();
        fftwf_plan raw = plan_many(kind, n, hm, in_buf.data(), id,
                                   out_buf.data(), od, flags);
        export_env_wisdom_locked(flags);
        if (raw == nullptr) {
            throw std::runtime_error(fmt::format(
                "FFTWRowPlan: failed to create plan (kind={}, n={}, "
                "howmany={})",
                static_cast<int>(kind), length, howmany));
        }
        m_plan = FFTWPlan{raw};
    }

    [[nodiscard]] fftwf_plan get() const noexcept { return m_plan.get(); }

private:
    FFTWPlan m_plan;
};

FFTWRowPlan::FFTWRowPlan(FFTKind kind,
                         SizeType length,
                         SizeType howmany,
                         SizeType in_dist,
                         SizeType out_dist)
    : m_impl(std::make_unique<Impl>(kind, length, howmany, in_dist, out_dist)) {
}
FFTWRowPlan::~FFTWRowPlan()                                       = default;
FFTWRowPlan::FFTWRowPlan(FFTWRowPlan&& other) noexcept            = default;
FFTWRowPlan& FFTWRowPlan::operator=(FFTWRowPlan&& other) noexcept = default;

void FFTWRowPlan::r2c(float* in, ComplexType* out) const noexcept {
    fftwf_execute_dft_r2c(m_impl->get(), in,
                          reinterpret_cast<fftwf_complex*>(out));
}
void FFTWRowPlan::c2r(ComplexType* in, float* out) const noexcept {
    fftwf_execute_dft_c2r(m_impl->get(), reinterpret_cast<fftwf_complex*>(in),
                          out);
}
void FFTWRowPlan::c2c(ComplexType* data) const noexcept {
    auto* p = reinterpret_cast<fftwf_complex*>(data);
    fftwf_execute_dft(m_impl->get(), p, p);
}

} // namespace dmt::utils

namespace dmt::fft {

void set_planner(Planner planner) noexcept {
    utils::planner_setting().store(planner, std::memory_order_relaxed);
}
Planner get_planner() noexcept {
    return utils::planner_setting().load(std::memory_order_relaxed);
}
bool import_wisdom(const std::string& path) {
    const std::scoped_lock lock(utils::fftw_planner_mutex());
    return fftwf_import_wisdom_from_filename(path.c_str()) != 0;
}
bool export_wisdom(const std::string& path) {
    const std::scoped_lock lock(utils::fftw_planner_mutex());
    return fftwf_export_wisdom_to_filename(path.c_str()) != 0;
}
void forget_wisdom() noexcept {
    const std::scoped_lock lock(utils::fftw_planner_mutex());
    fftwf_forget_wisdom();
}

} // namespace dmt::fft
