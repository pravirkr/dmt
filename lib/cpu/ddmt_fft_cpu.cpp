#include "dmt/algorithms/ddmt_fft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <omp.h>

#if defined(__AVX2__)
#include "dmt/x86_intrinsics.hpp"
#endif

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/ddmt_fft_common.hpp"
#include "dmt/engines.hpp"
#include "dmt/fft.hpp"
#include "dmt/fourier_history.hpp"
#include "dmt/logging.hpp"
#include "dmt/nufft.hpp"
#include "dmt/planned_vector.hpp"
#include "dmt/simd_math.hpp"
#include "dmt/time_major_transpose.hpp"

#include "fdmt_fft_cpu_kernels.hpp"
#include "packed_source_cpu.hpp"

// DDMT-FFT on the CPU.
//
// Every call dedisperses the retained history followed by the new block in
// one transform, or overlap-save segments when that would exceed the memory
// cap (ddmt_fft::plan_segments), and under tight budgets also slabs channels
// (linear accumulation in the time domain) and/or batches DM runs:
//
//   1. forward R2C of every active channel in the slab:
//      - pure brute force: tile-major split [tile][slab_na][re x 512, im x 512]
//      - NUFFT / hybrid:   bin-major split  [n_bins][2][slab_pad] (unit-stride
//                          across channels for SIMD prepare_points())
//   2. channel sum per bin: brute force (exact phase rotation) or NUFFT
//      (uniform DM runs), into interleaved DM rows scaled by 1/N
//      (out_spec [dm_batch][bins_stride])
//   3. inverse C2R of each DM batch, writing or accumulating the segment's
//      valid samples into the output buffer
//
// History is stored in a single circular ring per (beam, channel), compactly
// typed to the plan's bit width (uint8_t for <= 8-bit, uint16_t for 16-bit,
// float for 32-bit), eliminating double-buffering and old-sample copies.

namespace dmt::algorithms {

namespace {

using fft_cpu::copy_samples;
using fft_cpu::Source;
using utils::FFTVector;

constexpr int kBins               = 512; // bins per tile (pure brute)
constexpr SizeType kBinsFl        = 2 * kBins;
constexpr int kLanes              = 16;   // bins per rotation vector
constexpr SizeType kDmBlock       = 64;   // trials per brute work item
constexpr SizeType kChanGroup     = 4;    // channels per accumulator pass
constexpr int kNuBins             = 16;   // bins per NUFFT flush group
constexpr SizeType kBruteFwdBatch = 4;    // channel rows per brute forward task
constexpr SizeType kNufftFwdBatch = 16;   // channel rows per NUFFT forward task
constexpr SizeType kPrepBlock     = 1024; // L1 strip for prepare_points
constexpr SizeType kMinChSlab     = 64;   // channel slab floor under tight cap
constexpr SizeType kDmFlush       = 64;   // L1 tile height for ybuf -> out_spec
// Cap on the channel spectra of one segment (bytes).
constexpr SizeType kMaxSpectraBytes = SizeType{1} << 29;

static_assert(kBins % kLanes == 0, "kBins must be a multiple of kLanes");
static_assert(kBins % kNuBins == 0, "bins_stride must hold whole groups");
static_assert(kNufftFwdBatch == 16,
              "NUFFT forward transpose expects 16 channels");

constexpr SizeType align_up(SizeType n, SizeType a) noexcept {
    return ((n + a - 1) / a) * a;
}

inline void store_f32_16(float* __restrict__ dst,
                         const float* __restrict__ src,
                         bool non_temporal) noexcept {
#if defined(__AVX512F__)
    const __m512 v = _mm512_loadu_ps(src);
    if (non_temporal) {
        _mm512_stream_ps(dst, v);
    } else {
        _mm512_storeu_ps(dst, v);
    }
#elif defined(__AVX2__)
    const __m256 v0 = _mm256_loadu_ps(src);
    const __m256 v1 = _mm256_loadu_ps(src + 8);
    if (non_temporal) {
        _mm256_stream_ps(dst, v0);
        _mm256_stream_ps(dst + 8, v1);
    } else {
        _mm256_storeu_ps(dst, v0);
        _mm256_storeu_ps(dst + 8, v1);
    }
#else
    (void)non_temporal;
    std::copy_n(src, 16, dst);
#endif
}

inline void store_f32_8(float* __restrict__ dst,
                        const float* __restrict__ src,
                        bool non_temporal) noexcept {
#if defined(__AVX2__)
    const __m256 v = _mm256_loadu_ps(src);
    if (non_temporal) {
        _mm256_stream_ps(dst, v);
    } else {
        _mm256_storeu_ps(dst, v);
    }
#else
    (void)non_temporal;
    std::copy_n(src, 8, dst);
#endif
}

inline void store_cpx_16(ComplexType* __restrict__ dst,
                         const ComplexType* __restrict__ src,
                         bool non_temporal) noexcept {
    auto* df       = reinterpret_cast<float*>(dst);
    const auto* sf = reinterpret_cast<const float*>(src);
    for (int j = 0; j < 32; j += 8) {
        store_f32_8(df + j, sf + j, non_temporal);
    }
}

template <unsigned NB>
inline void unpack_range_u8(const uint8_t* row,
                            SizeType s0,
                            SizeType n,
                            uint8_t* out) noexcept {
    if constexpr (NB == 8) {
        std::memcpy(out, row + s0, n);
    } else {
        for (SizeType i = 0; i < n; ++i) {
            out[i] = static_cast<uint8_t>(
                bit_pack_utils::read_packed_sample<NB>(row, s0 + i));
        }
    }
}

inline void copy_to_u8(
    const Source& src, SizeType row, SizeType s0, SizeType n, uint8_t* out) {
    if (src.f != nullptr) {
        const float* in = src.f + (row * src.nsamps) + s0;
        for (SizeType i = 0; i < n; ++i) {
            const float v = std::clamp(in[i], 0.0F, 255.0F);
            out[i]        = static_cast<uint8_t>(std::lround(v));
        }
        return;
    }
    const uint8_t* r = src.p + (row * src.row_bytes);
    switch (src.nbits) {
    case 1:
        unpack_range_u8<1>(r, s0, n, out);
        break;
    case 2:
        unpack_range_u8<2>(r, s0, n, out);
        break;
    case 4:
        unpack_range_u8<4>(r, s0, n, out);
        break;
    case 8:
        unpack_range_u8<8>(r, s0, n, out);
        break;
    default:
        std::abort();
    }
}

inline void copy_to_u16(
    const Source& src, SizeType row, SizeType s0, SizeType n, uint16_t* out) {
    if (src.f != nullptr) {
        const float* in = src.f + (row * src.nsamps) + s0;
        for (SizeType i = 0; i < n; ++i) {
            const float v = std::clamp(in[i], 0.0F, 65535.0F);
            out[i]        = static_cast<uint16_t>(std::lround(v));
        }
        return;
    }
    const uint8_t* r = src.p + (row * src.row_bytes) + (s0 * 2);
    std::memcpy(out, r, n * sizeof(uint16_t));
}

struct Geometry {
    SizeType n_fft{};
    SizeType n_bins{};
    SizeType n_tiles{};
    SizeType bins_stride{};
    std::unique_ptr<utils::FFTWRowPlan> r2c;
    std::unique_ptr<utils::FFTWRowPlan> c2r;

    // Without plans: sizes only (estimate-only engines).
    Geometry(SizeType n, bool make_plans)
        : n_fft(n),
          n_bins((n / 2) + 1),
          n_tiles((n_bins + kBins - 1) / kBins),
          bins_stride(n_tiles * kBins) {
        if (make_plans) {
            r2c = std::make_unique<utils::FFTWRowPlan>(utils::FFTKind::kR2C, n);
            c2r = std::make_unique<utils::FFTWRowPlan>(utils::FFTKind::kC2R, n);
        }
    }
};

class DDMTFFTCpuEngine final : public detail::DDMTFFTEngine {
public:
    DDMTFFTCpuEngine(const plans::DDMTPlan& plan,
                     const detail::DDMTFFTEngineConfig& cfg)
        : m_plan(plan),
          m_nthreads(std::max(1, cfg.exec.nthreads)),
          m_nbeams(cfg.nbeams),
          m_opts(cfg.options),
          m_model(plan, cfg.options.guard, cfg.options.method),
          m_nchans(plan.get_nchans()),
          m_ndm(m_model.dm.size()),
          m_nact(m_model.active.size()),
          m_ctx(m_model.context()),
          m_hist_nbits(plan.get_nbits()) {
        m_deferred.defer(cfg.defer_allocation);
        m_hist_hash = detail::ddmt_fft_history_hash(
            m_plan, m_nbeams, m_model.guard, m_model.offset, m_model.max_delay,
            m_ctx);
        m_seg_n = ddmt_fft::max_segment_length(m_ctx, m_nact, kMaxSpectraBytes);
        if (cfg.max_segment > 0) {
            m_seg_n = std::min(m_seg_n, cfg.max_segment);
        }
        const SizeType hist_elems = m_nbeams * m_nchans * m_ctx;
        if (m_hist_nbits <= 8) {
            m_deferred.assign(m_hist_u8, hist_elems, uint8_t{0});
        } else if (m_hist_nbits == 16) {
            m_deferred.assign(m_hist_u16, hist_elems, uint16_t{0});
        } else {
            m_deferred.assign(m_hist, hist_elems, 0.0F);
        }
        reset_history();
        m_ws.resize(static_cast<SizeType>(m_nthreads));
        logging::debug("DDMTFFT cpu: method={} ndm={} active chans={} "
                       "max_tau={:.2f} guard={} segment={}",
                       to_string(m_opts.method), m_ndm, m_nact, m_model.max_tau,
                       m_model.guard, m_seg_n);
        // NUFFT runs (one plan per distinct run length); every other trial
        // is summed by brute force. Match GPU: when m_nact == 0, skip NUFFT.
        const bool nufft = m_opts.method == DDMTFFTMethod::kNUFFT && m_nact > 0;
        std::vector<bool> by_nufft(m_ndm, false);
        for (const auto& r : m_model.runs) {
            if (!nufft || !m_model.nufft_run(r, /*explicit_nufft=*/true)) {
                continue;
            }
            auto& plan_r = m_plans[r.count];
            if (!plan_r) {
                plan_r = std::make_unique<nufft::Type1Plan>(
                    r.count, m_opts.tolerance, !cfg.defer_allocation);
            }
            m_runs.push_back({r, plan_r.get()});
            std::fill_n(by_nufft.begin() + static_cast<std::ptrdiff_t>(r.begin),
                        r.count, true);
        }
        for (SizeType d = 0; d < m_ndm; ++d) {
            if (!by_nufft[d]) {
                m_brute_dms.push_back(static_cast<std::uint32_t>(d));
            }
        }
        m_natural_dm_cap = compute_natural_dm_cap();
        m_last_seg_n     = m_seg_n;
        m_last_ch_slab   = m_nact;
        m_last_dm_cap    = m_natural_dm_cap;
        logging::debug("DDMTFFT cpu: {} NUFFT run(s), {} brute-force trials",
                       m_runs.size(), m_brute_dms.size());
        size_thread_scratch();
        if (m_opts.max_memory_bytes > 0) {
            const SizeType base = memory_usage().total();
            if (base > m_opts.max_memory_bytes) {
                throw MemoryBudgetError(
                    fmt::format(
                        "DDMTFFT (cpu): base plan + history needs "
                        "{:.2f} GiB, over max_memory_bytes ({:.2f} GiB)",
                        static_cast<double>(base) / 1073741824.0,
                        static_cast<double>(m_opts.max_memory_bytes) /
                            1073741824.0),
                    base, m_opts.max_memory_bytes);
            }
        }
    }

    // ---- streaming model ----

    [[nodiscard]] SizeType
    get_output_nsamps(SizeType input_nsamps) const noexcept override {
        const auto total = m_hist_len + input_nsamps;
        return total > m_ctx ? total - m_ctx : 0;
    }

    // The stream is taken as zero before its first sample: a cold history
    // is `guard` zero samples of look-behind.
    void reset_history() noexcept override {
        if (!m_hist_u8.empty()) {
            const auto n = static_cast<std::int64_t>(m_hist_u8.size());
#pragma omp parallel for schedule(static) num_threads(m_nthreads) if (n > 65536)
            for (std::int64_t i = 0; i < n; ++i) {
                m_hist_u8[static_cast<SizeType>(i)] = 0;
            }
        } else if (!m_hist_u16.empty()) {
            const auto n = static_cast<std::int64_t>(m_hist_u16.size());
#pragma omp parallel for schedule(static) num_threads(m_nthreads) if (n > 65536)
            for (std::int64_t i = 0; i < n; ++i) {
                m_hist_u16[static_cast<SizeType>(i)] = 0;
            }
        } else if (!m_hist.empty()) {
            const auto n = static_cast<std::int64_t>(m_hist.size());
#pragma omp parallel for schedule(static) num_threads(m_nthreads) if (n > 65536)
            for (std::int64_t i = 0; i < n; ++i) {
                m_hist[static_cast<SizeType>(i)] = 0.0F;
            }
        }
        m_hist_head = 0;
        m_hist_len  = m_model.guard;
    }

    [[nodiscard]] SizeType history_state_size() const noexcept override {
        return m_ctx == 0 ? 0
                          : detail::kFourierHistHeaderFloats +
                                (m_nbeams * m_nchans * m_ctx);
    }
    [[nodiscard]] SizeType max_delay() const noexcept override {
        return m_model.max_delay;
    }
    [[nodiscard]] std::string_view method_used() const noexcept override {
        return detail::ddmt_fft_method_used(m_runs.size(), m_brute_dms.size());
    }
    [[nodiscard]] std::string selected_path() const override {
        std::string s = fmt::format("{} (seg_cap={}", method_used(), m_seg_n);
        if (m_last_seg_n < m_seg_n) {
            s += fmt::format(", n_fft={}", m_last_seg_n);
        }
        if (m_nact > 0 && m_last_ch_slab < m_nact) {
            s += fmt::format(", ch_slab={}/{}", m_last_ch_slab, m_nact);
        }
        if (m_natural_dm_cap > 0 && m_last_dm_cap < m_natural_dm_cap) {
            s += fmt::format(", dm_cap={}", m_last_dm_cap);
        }
        s += ")";
        return s;
    }
    [[nodiscard]] const std::vector<double>&
    dm_grid_final() const noexcept override {
        return m_model.dm;
    }

    [[nodiscard]] DDMTFFTMemoryUsage memory_usage() const noexcept override {
        SizeType plan =
            (m_model.dm.size() + m_model.rate.size()) * sizeof(double) +
            (m_model.active.size() + m_brute_dms.size()) *
                sizeof(std::uint32_t);
        for (const auto& [n, p] : m_plans) {
            plan += p->memory_bytes();
        }
        SizeType work = 0;
        for (const auto& w : m_ws) {
            work += (m_deferred.size(w.time) + m_deferred.size(w.acc) +
                     m_deferred.size(w.turns) + m_deferred.size(w.ph_re) +
                     m_deferred.size(w.ph_im) + m_deferred.size(w.nu_u) +
                     m_deferred.size(w.nu_ar) + m_deferred.size(w.nu_ai)) *
                        sizeof(float) +
                    m_deferred.size(w.nu_l0) * sizeof(std::int32_t) +
                    (m_deferred.size(w.batch) + m_deferred.size(w.nufft) +
                     m_deferred.size(w.nu_ybuf)) *
                        sizeof(ComplexType);
        }
        const SizeType hist = (m_deferred.size(m_hist_u8) * sizeof(uint8_t)) +
                              (m_deferred.size(m_hist_u16) * sizeof(uint16_t)) +
                              (m_deferred.size(m_hist) * sizeof(float));
        return {.plan      = plan,
                .history   = hist,
                .transform = m_deferred.size(m_spectra) * sizeof(float) +
                             m_deferred.size(m_out_spec) * sizeof(ComplexType),
                .workspace = work,
                .staging   = m_unpacked.capacity() * sizeof(float)};
    }

    [[nodiscard]] DDMTFFTMemoryEstimate estimate(SizeType nsamps) override {
        const SizeType guard = m_model.guard;
        if (nsamps == 0) {
            prepare_call(guard, 0);
        } else {
            const SizeType silent = (m_ctx - guard) / nsamps;
            if (silent > 0) {
                prepare_call(guard, nsamps); // the calls with no output
            }
            const SizeType first = guard + (silent * nsamps); // first output
            prepare_call(first, nsamps);
            if (first < m_ctx) {
                prepare_call(m_ctx, nsamps); // the first warm call
            }
        }
        const bool packed = m_plan.get_nbits() != 32;
        DDMTFFTMemoryEstimate e{};
        e.usage = memory_usage();
        e.time_major_staging =
            packed ? unpacked_size(nsamps) * sizeof(float) : 0;
        e.max_memory_bytes = m_opts.max_memory_bytes;
        e.selected_path    = selected_path();
        return e;
    }

    void save_history(std::span<float> out) const override {
        check_size(out.size(), history_state_size(), "save_history");
        if (out.empty()) {
            return;
        }
        detail::write_fourier_history_header(
            out.first(detail::kFourierHistHeaderFloats),
            detail::kDDMTFFTHistMagic, m_hist_hash, m_hist_len);
        auto payload = out.subspan(detail::kFourierHistHeaderFloats);
        std::ranges::fill(payload, 0.0F);
        const auto& kill = m_plan.get_container().kill_mask;
        for (SizeType b = 0; b < m_nbeams; ++b) {
            for (SizeType c = 0; c < m_nchans; ++c) {
                if (!kill.empty() && kill[c] == 0) {
                    continue;
                }
                const SizeType off = ((b * m_nchans) + c) * m_ctx;
                if (m_hist_len > 0) {
                    read_hist_row(off, 0, m_hist_len, payload.data() + off);
                }
            }
        }
    }

    void load_history(std::span<const float> in) override {
        check_size(in.size(), history_state_size(), "load_history");
        if (in.empty()) {
            m_hist_head = 0;
            m_hist_len  = 0;
            return;
        }
        const auto loaded_len =
            static_cast<SizeType>(detail::check_fourier_history_header(
                in.first(detail::kFourierHistHeaderFloats),
                detail::kDDMTFFTHistMagic, m_hist_hash, m_ctx, true,
                "DDMTFFT"));
        if (loaded_len < m_model.guard) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::load_history: history length {} is less than guard "
                "{}",
                loaded_len, m_model.guard));
        }
        const auto payload = in.subspan(detail::kFourierHistHeaderFloats);
        const auto n       = payload.size();
        if (m_hist_nbits <= 8) {
            for (SizeType i = 0; i < n; ++i) {
                const float v = std::clamp(payload[i], 0.0F, 255.0F);
                m_hist_u8[i]  = static_cast<uint8_t>(std::lround(v));
            }
        } else if (m_hist_nbits == 16) {
            for (SizeType i = 0; i < n; ++i) {
                const float v = std::clamp(payload[i], 0.0F, 65535.0F);
                m_hist_u16[i] = static_cast<uint16_t>(std::lround(v));
            }
        } else {
            std::ranges::copy(payload, m_hist.begin());
        }
        m_hist_head = 0;
        m_hist_len  = loaded_len;
    }

    // ---- execute ----

    void execute(std::span<const float> waterfall,
                 std::span<float> dmt) override {
        check_float("execute(float)");
        const auto rows = m_nbeams * m_nchans;
        if (waterfall.size() % rows != 0) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::execute: waterfall size {} is not a multiple of "
                "nbeams * nchans = {}",
                waterfall.size(), rows));
        }
        const auto nsamps = waterfall.size() / rows;
        check_size(dmt.size(), m_nbeams * m_ndm * get_output_nsamps(nsamps),
                   "execute (output)");
        core(Source{.f = waterfall.data(), .nsamps = nsamps}, dmt.data());
    }

    void execute(std::span<const uint8_t> waterfall_packed,
                 SizeType nsamps,
                 std::span<float> dmt) override {
        check_packed("execute(packed)");
        const auto nbits     = m_plan.get_nbits();
        const auto rows      = m_nbeams * m_nchans;
        const auto row_bytes = bit_pack_utils::packed_row_bytes(nsamps, nbits);
        check_size(waterfall_packed.size(), rows * row_bytes,
                   "execute (packed input)");
        check_size(dmt.size(), m_nbeams * m_ndm * get_output_nsamps(nsamps),
                   "execute (output)");
        core(Source{.p         = waterfall_packed.data(),
                    .row_bytes = row_bytes,
                    .nbits     = nbits,
                    .nsamps    = nsamps},
             dmt.data());
    }

    void execute_time_major(std::span<const uint8_t> filterbank_packed,
                            SizeType nsamps,
                            std::span<float> dmt) override {
        check_packed("execute_time_major");
        const auto nbits = m_plan.get_nbits();
        const auto samp_bytes =
            bit_pack_utils::packed_row_bytes(m_nchans, nbits);
        check_size(filterbank_packed.size(), m_nbeams * nsamps * samp_bytes,
                   "execute_time_major (input)");
        check_size(dmt.size(), m_nbeams * m_ndm * get_output_nsamps(nsamps),
                   "execute_time_major (output)");
        const auto call = prepare_call(m_hist_len, nsamps);
        m_unpacked.resize(unpacked_size(nsamps));
        const SizeType beam_bytes = nsamps * samp_bytes;
        const SizeType beam_out   = m_ndm * call.n_out;
        const Source src{.f = m_unpacked.data(), .nsamps = nsamps};
        for (SizeType b = 0; b < m_nbeams; ++b) {
            if (nsamps > 0) {
                bit_pack_utils::transpose_time_major_to_float(
                    filterbank_packed.data() + (b * beam_bytes), nbits, 1,
                    m_nchans, nsamps, samp_bytes, m_unpacked.data(),
                    m_nthreads);
            }
            core_beam(call, src, b, /*src_beam=*/0,
                      dmt.data() + (b * beam_out));
        }
        advance_history_meta(nsamps);
    }

    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        const SizeType elem = m_hist_nbits <= 8    ? sizeof(uint8_t)
                              : m_hist_nbits == 16 ? sizeof(uint16_t)
                                                   : sizeof(float);
        return m_nchans * m_ctx * elem;
    }
    [[nodiscard]] detail::BeamScalars
    default_beam_scalars() const noexcept override {
        detail::BeamScalars sc{};
        sc.words[0] = 0;
        sc.words[1] = static_cast<uint64_t>(m_model.guard);
        return sc;
    }
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override {
        return m_hist_hash;
    }
    void validate_beam_scalars(const detail::BeamScalars& sc) const override {
        const uint64_t head_bound =
            static_cast<uint64_t>(std::max<SizeType>(m_ctx, 1));
        if (sc.words[0] >= head_bound ||
            sc.words[1] < static_cast<uint64_t>(m_model.guard) ||
            sc.words[1] > static_cast<uint64_t>(m_ctx)) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::load_beam_state: invalid history scalars (head={}, "
                "len={}, guard={}, ctx={})",
                sc.words[0], sc.words[1], m_model.guard, m_ctx));
        }
    }
    void import_beam_state(const void* src,
                           const detail::BeamScalars& sc,
                           Stream /*s*/) override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            if (m_hist_nbits <= 8) {
                std::memcpy(m_hist_u8.data(), src, bytes);
            } else if (m_hist_nbits == 16) {
                std::memcpy(m_hist_u16.data(), src, bytes);
            } else {
                std::memcpy(m_hist.data(), src, bytes);
            }
        }
        m_hist_head = static_cast<SizeType>(sc.words[0]);
        m_hist_len  = static_cast<SizeType>(sc.words[1]);
    }
    void export_beam_state(void* dst,
                           detail::BeamScalars& sc,
                           Stream /*s*/) const override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            if (m_hist_nbits <= 8) {
                std::memcpy(dst, m_hist_u8.data(), bytes);
            } else if (m_hist_nbits == 16) {
                std::memcpy(dst, m_hist_u16.data(), bytes);
            } else {
                std::memcpy(dst, m_hist.data(), bytes);
            }
        }
        sc          = {};
        sc.words[0] = static_cast<uint64_t>(m_hist_head);
        sc.words[1] = static_cast<uint64_t>(m_hist_len);
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return Backend::kCPU;
    }

private:
    struct Workspace {
        FFTVector<float> time;        // one real row
        FFTVector<ComplexType> batch; // fwd_batch complex rows
        FFTVector<float> acc;         // kDmBlock tiles of kBinsFl (pure brute)
        FFTVector<float> turns;       // phase set-up (pure brute)
        FFTVector<float> ph_re;
        FFTVector<float> ph_im;
        FFTVector<ComplexType> nufft; // NUFFT scratch (see nufft.hpp)
        std::vector<std::int32_t> nu_l0;
        FFTVector<float> nu_u;
        FFTVector<float> nu_ar;
        FFTVector<float> nu_ai;
        FFTVector<ComplexType> nu_ybuf; // kNuBins * dm_cap (bin-major)
    };

    const plans::DDMTPlan& m_plan; // owned by the DDMTFFT facade
    int m_nthreads;
    SizeType m_nbeams;
    DDMTFFTOptions m_opts;
    ddmt_fft::DelayModel m_model;
    SizeType m_nchans;
    SizeType m_ndm;
    SizeType m_nact;
    SizeType m_ctx; // guard + max_delay
    SizeType m_hist_nbits;
    SizeType m_seg_n{};          // longest transform (default spectra cap)
    SizeType m_natural_dm_cap{}; // unconstrained max DM batch per inverse pass
    SizeType m_last_seg_n{};
    SizeType m_last_ch_slab{};
    SizeType m_last_dm_cap{};

    // Single circular history ring [beam][chan][ctx] typed by nbits.
    std::vector<uint8_t> m_hist_u8;
    std::vector<uint16_t> m_hist_u16;
    std::vector<float> m_hist;
    SizeType m_hist_head{0};
    SizeType m_hist_len{0};
    uint64_t m_hist_hash{0};
    std::vector<float> m_unpacked;

    std::map<SizeType, std::unique_ptr<Geometry>> m_geos;
    std::vector<SizeType> m_geo_lru;
    FFTVector<float> m_spectra; // tile-major (brute) or bin-major (nufft)
    FFTVector<ComplexType> m_out_spec; // [dm_cap][bins_stride]
    std::vector<Workspace> m_ws;
    struct NufftRun {
        ddmt_fft::UniformRun run;
        const nufft::Type1Plan* plan;
    };
    std::map<SizeType, std::unique_ptr<nufft::Type1Plan>> m_plans;
    std::vector<NufftRun> m_runs;           // trials summed by the NUFFT
    std::vector<std::uint32_t> m_brute_dms; // all other trials
    // Buffer sizes recorded, not allocated, in estimate-only engines.
    planned::HostPlan m_deferred;

    [[nodiscard]] SizeType unpacked_size(SizeType nsamps) const noexcept {
        return m_nchans * nsamps;
    }

    [[nodiscard]] SizeType compute_natural_dm_cap() const noexcept {
        if (m_runs.empty()) {
            return m_ndm;
        }
        SizeType cap = 0;
        for (const auto& r : m_runs) {
            cap = std::max(cap, r.run.count);
        }
        cap = std::max(cap, m_brute_dms.size());
        return cap;
    }

    [[nodiscard]] SizeType fwd_batch() const noexcept {
        return m_runs.empty() ? kBruteFwdBatch : kNufftFwdBatch;
    }

    [[nodiscard]] SizeType spectra_floats_for(SizeType n_fft,
                                              SizeType ch_slab) const noexcept {
        const SizeType nb = (n_fft / 2) + 1;
        if (m_runs.empty()) {
            const SizeType n_tiles = (nb + kBins - 1) / kBins;
            return n_tiles * ch_slab * kBinsFl;
        }
        const SizeType slab_pad = align_up(ch_slab, 16);
        return nb * 2 * slab_pad;
    }

    [[nodiscard]] static SizeType bins_stride_for(SizeType n_fft) noexcept {
        const SizeType nb      = (n_fft / 2) + 1;
        const SizeType n_tiles = (nb + kBins - 1) / kBins;
        return n_tiles * kBins;
    }

    // Per-thread scratch of fixed size, made up front for every thread (in
    // a static loop: each thread touches its own first).
    void size_thread_scratch() {
        const bool pure_brute = m_runs.empty() && !m_brute_dms.empty();
        const SizeType acc    = pure_brute ? kDmBlock * kBinsFl : 0;
        const SizeType nph =
            pure_brute ? kChanGroup * kDmBlock * (kLanes + 1) : SizeType{0};
        SizeType nu = 0;
        for (const auto& r : m_runs) {
            nu = std::max(nu, r.plan->scratch_size());
        }
        const auto nws = static_cast<std::int64_t>(m_ws.size());
        if (m_deferred.deferring()) {
            for (auto& w : m_ws) {
                size_scratch(w, acc, nph, nu);
            }
            return;
        }
        std::exception_ptr err;
#pragma omp parallel for schedule(static, 1) num_threads(m_nthreads)
        for (std::int64_t i = 0; i < nws; ++i) {
            try {
                size_scratch(m_ws[static_cast<SizeType>(i)], acc, nph, nu);
            } catch (...) {
#pragma omp critical
                {
                    if (!err) {
                        err = std::current_exception();
                    }
                }
            }
        }
        if (err) {
            std::rethrow_exception(err);
        }
    }
    void size_scratch(Workspace& w, SizeType acc, SizeType nph, SizeType nu) {
        if (acc > 0) {
            m_deferred.assign(w.acc, acc, 0.0F);
        }
        if (nph > 0) {
            m_deferred.assign(w.turns, nph, 0.0F);
            m_deferred.assign(w.ph_re, nph, 0.0F);
            m_deferred.assign(w.ph_im, nph, 0.0F);
        }
        if (nu > 0) {
            m_deferred.assign(w.nufft, nu, ComplexType{});
        }
    }

    void check_float(std::string_view what) const {
        if (m_plan.get_nbits() != 32) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::{}: plan nbits={} != 32; use the packed overload",
                what, m_plan.get_nbits()));
        }
    }
    void check_packed(std::string_view what) const {
        if (!bit_pack_utils::detail::is_packed_nbits(
                static_cast<unsigned>(m_plan.get_nbits()))) {
            throw std::invalid_argument(
                fmt::format("DDMTFFT::{}: plan nbits={} is not a packed width "
                            "(1,2,4,8,16); use the float overload",
                            what, m_plan.get_nbits()));
        }
    }
    static void
    check_size(SizeType got, SizeType expected, std::string_view what) {
        if (got != expected) {
            throw std::invalid_argument(
                fmt::format("DDMTFFT: {} buffer size mismatch: expected {}, "
                            "got {}",
                            what, expected, got));
        }
    }

    [[nodiscard]] Workspace& ws() {
        return m_ws[static_cast<SizeType>(omp_get_thread_num())];
    }

    const nufft::Type1Plan* ensure_nufft_plan(SizeType count) {
        auto it = m_plans.find(count);
        if (it == m_plans.end()) {
            auto p = std::make_unique<nufft::Type1Plan>(
                count, m_opts.tolerance, !m_deferred.deferring());
            it = m_plans.emplace(count, std::move(p)).first;
        }
        return it->second.get();
    }

    // Upper-bound extra plan bytes if sub-runs of dm_cap require new
    // Type1Plans.
    [[nodiscard]] SizeType
    extra_plan_bytes_for(SizeType dm_cap) const noexcept {
        if (m_runs.empty()) {
            return 0;
        }
        SizeType extra = 0;
        // Collect distinct sub-run counts not yet in m_plans (at most 2 per
        // run).
        std::vector<SizeType> seen;
        for (const auto& r : m_runs) {
            if (r.run.count <= dm_cap) {
                continue;
            }
            const SizeType full = dm_cap;
            const SizeType rem  = r.run.count % dm_cap;
            for (const SizeType cnt : {full, rem}) {
                if (cnt == 0 || m_plans.contains(cnt)) {
                    continue;
                }
                if (std::find(seen.begin(), seen.end(), cnt) == seen.end()) {
                    seen.push_back(cnt);
                    extra += nufft::Type1Plan::memory_bytes_for(
                        cnt, m_opts.tolerance);
                }
            }
        }
        return extra;
    }

    [[nodiscard]] SizeType projected_total_for(SizeType n_fft,
                                               SizeType ch_slab,
                                               SizeType dm_cap) const noexcept {
        const auto cur = memory_usage();
        const SizeType base =
            cur.plan + cur.history + extra_plan_bytes_for(dm_cap);
        const SizeType bs = bins_stride_for(n_fft);
        const SizeType spec_bytes =
            std::max(m_deferred.size(m_spectra),
                     spectra_floats_for(n_fft, ch_slab)) *
            sizeof(float);
        const SizeType out_bytes =
            std::max(m_deferred.size(m_out_spec), dm_cap * bs) *
            sizeof(ComplexType);
        SizeType work      = 0;
        const auto nt      = utils::fft_row_stride<float>(n_fft);
        const auto fb      = fwd_batch();
        const bool is_nu   = !m_runs.empty();
        const SizeType l0n = is_nu ? ch_slab : SizeType{0};
        const SizeType ybn =
            is_nu ? (static_cast<SizeType>(kNuBins) * dm_cap) : SizeType{0};
        for (const auto& w : m_ws) {
            work +=
                (std::max(m_deferred.size(w.time), nt) +
                 m_deferred.size(w.acc) + m_deferred.size(w.turns) +
                 m_deferred.size(w.ph_re) + m_deferred.size(w.ph_im) +
                 std::max(m_deferred.size(w.nu_u), l0n) +
                 std::max(m_deferred.size(w.nu_ar), l0n) +
                 std::max(m_deferred.size(w.nu_ai), l0n)) *
                    sizeof(float) +
                std::max(m_deferred.size(w.nu_l0), l0n) * sizeof(std::int32_t) +
                (std::max(m_deferred.size(w.batch), fb * bs) +
                 m_deferred.size(w.nufft) +
                 std::max(m_deferred.size(w.nu_ybuf), ybn)) *
                    sizeof(ComplexType);
        }
        return base + spec_bytes + out_bytes + work;
    }

    struct CallPlan {
        SizeType n_out{};
        ddmt_fft::Segmentation seg;
        SizeType ch_slab{};
        SizeType dm_cap{};
        Geometry* g{nullptr}; // null: nothing to transform
    };

    // Shrink (ch_slab, dm_cap) at fixed n_fft until under budget or at floor.
    bool shrink_slabs_for(SizeType n_fft,
                          SizeType& ch_slab,
                          SizeType& dm_cap) const noexcept {
        ch_slab               = m_nact;
        dm_cap                = m_natural_dm_cap;
        const SizeType budget = m_opts.max_memory_bytes;
        if (budget == 0 ||
            projected_total_for(n_fft, ch_slab, dm_cap) <= budget) {
            return true;
        }
        const SizeType min_ch = std::min(m_nact, kMinChSlab);
        const SizeType min_dm = m_runs.empty()
                                    ? std::min(m_natural_dm_cap, kDmBlock)
                                    : std::min(m_natural_dm_cap, SizeType{64});
        const SizeType bs     = bins_stride_for(n_fft);
        while (projected_total_for(n_fft, ch_slab, dm_cap) > budget) {
            const bool can_ch = ch_slab > min_ch;
            const bool can_dm = dm_cap > min_dm;
            if (!can_ch && !can_dm) {
                return false;
            }
            const SizeType spec_b =
                spectra_floats_for(n_fft, ch_slab) * sizeof(float);
            const SizeType out_b = dm_cap * bs * sizeof(ComplexType);
            bool shrink_ch       = false;
            if (can_ch && can_dm) {
                shrink_ch = spec_b >= out_b;
            } else {
                shrink_ch = can_ch;
            }
            if (shrink_ch) {
                const SizeType next_ch =
                    std::max(min_ch, align_up(ch_slab / 2, 16));
                if (next_ch >= ch_slab) {
                    ch_slab = min_ch;
                } else {
                    ch_slab = next_ch;
                }
            } else {
                if (m_runs.empty()) {
                    const SizeType next_dm =
                        std::max(min_dm, align_up(dm_cap / 2, kDmBlock));
                    dm_cap = next_dm >= dm_cap ? min_dm : next_dm;
                } else {
                    static constexpr SizeType kSteps[] = {4096, 2048, 1024, 512,
                                                          256,  128,  64};
                    SizeType next_dm                   = min_dm;
                    for (const SizeType cand : kSteps) {
                        if (cand < dm_cap && cand >= min_dm) {
                            next_dm = cand;
                            break;
                        }
                    }
                    if (next_dm >= dm_cap) {
                        dm_cap = min_dm;
                    } else {
                        dm_cap = next_dm;
                    }
                }
            }
        }
        return true;
    }

    void select_budgeted_plan(SizeType n_out, CallPlan& c) const {
        c.seg = ddmt_fft::plan_segments(n_out, m_ctx, m_seg_n);
        if (shrink_slabs_for(c.seg.n_fft, c.ch_slab, c.dm_cap)) {
            return;
        }
        // Still over budget: shrink segment length down to minimum legal hop.
        const SizeType n_min = utils::next_fft_size(m_ctx + 1);
        SizeType cap         = c.seg.n_fft;
        while (cap > n_min) {
            cap = std::max(n_min, (cap / 2) + (m_ctx / 2));
            if (cap >= c.seg.n_fft) {
                cap = n_min;
            }
            c.seg = ddmt_fft::plan_segments(n_out, m_ctx, cap);
            if (shrink_slabs_for(c.seg.n_fft, c.ch_slab, c.dm_cap)) {
                return;
            }
            if (c.seg.n_fft <= n_min) {
                break;
            }
        }
        const SizeType needed =
            projected_total_for(c.seg.n_fft, c.ch_slab, c.dm_cap);
        throw MemoryBudgetError(
            fmt::format("DDMTFFT (cpu): needs {:.2f} GiB (n_fft={}, "
                        "ch_slab={}, dm_cap={}), over max_memory_bytes "
                        "({:.2f} GiB)",
                        static_cast<double>(needed) / 1073741824.0, c.seg.n_fft,
                        c.ch_slab, c.dm_cap,
                        static_cast<double>(m_opts.max_memory_bytes) /
                            1073741824.0),
            needed, m_opts.max_memory_bytes);
    }

    Geometry& geometry(SizeType n, SizeType ch_slab, SizeType dm_cap) {
        constexpr SizeType kMaxGeometries = 4;
        auto it                           = m_geos.find(n);
        if (it != m_geos.end()) {
            if (const auto lru =
                    std::find(m_geo_lru.begin(), m_geo_lru.end(), n);
                lru != m_geo_lru.end()) {
                std::rotate(lru, lru + 1, m_geo_lru.end());
            }
        } else {
            if (m_geos.size() >= kMaxGeometries && !m_geo_lru.empty()) {
                m_geos.erase(m_geo_lru.front());
                m_geo_lru.erase(m_geo_lru.begin());
            }
            auto built = std::make_unique<Geometry>(n, !m_deferred.deferring());
            it         = m_geos.emplace(n, std::move(built)).first;
            m_geo_lru.push_back(n);
        }
        auto& g = it->second;
        if (!m_runs.empty()) {
            for (const auto& r : m_runs) {
                if (r.run.count > dm_cap) {
                    ensure_nufft_plan(dm_cap);
                    const SizeType rem = r.run.count % dm_cap;
                    if (rem > 0) {
                        ensure_nufft_plan(rem);
                    }
                }
            }
        }
        const auto spec_floats = spectra_floats_for(n, ch_slab);
        if (m_deferred.size(m_spectra) < spec_floats) {
            m_deferred.assign(m_spectra, spec_floats, 0.0F);
        }
        const auto out_elems = dm_cap * g->bins_stride;
        if (m_deferred.size(m_out_spec) < out_elems) {
            m_deferred.assign(m_out_spec, out_elems, ComplexType{});
        }
        const auto nt      = utils::fft_row_stride<float>(n);
        const auto fb      = fwd_batch();
        const bool is_nu   = !m_runs.empty();
        const SizeType l0n = is_nu ? ch_slab : SizeType{0};
        const SizeType ybn =
            is_nu ? (static_cast<SizeType>(kNuBins) * dm_cap) : SizeType{0};
        const auto grow_ws = [&](Workspace& w) {
            if (m_deferred.size(w.time) < nt) {
                m_deferred.assign(w.time, nt, 0.0F);
            }
            if (m_deferred.size(w.batch) < fb * g->bins_stride) {
                m_deferred.assign(w.batch, fb * g->bins_stride, ComplexType{});
            }
            if (is_nu) {
                if (m_deferred.size(w.nu_l0) < l0n) {
                    m_deferred.assign(w.nu_l0, l0n, std::int32_t{0});
                }
                if (m_deferred.size(w.nu_u) < l0n) {
                    m_deferred.assign(w.nu_u, l0n, 0.0F);
                }
                if (m_deferred.size(w.nu_ar) < l0n) {
                    m_deferred.assign(w.nu_ar, l0n, 0.0F);
                }
                if (m_deferred.size(w.nu_ai) < l0n) {
                    m_deferred.assign(w.nu_ai, l0n, 0.0F);
                }
                if (m_deferred.size(w.nu_ybuf) < ybn) {
                    m_deferred.assign(w.nu_ybuf, ybn, ComplexType{});
                }
            }
        };
        if (m_deferred.deferring()) {
            for (auto& w : m_ws) {
                grow_ws(w);
            }
        } else {
            const auto nws = static_cast<std::int64_t>(m_ws.size());
            std::exception_ptr err;
#pragma omp parallel for schedule(static, 1) num_threads(m_nthreads)
            for (std::int64_t i = 0; i < nws; ++i) {
                try {
                    grow_ws(m_ws[static_cast<SizeType>(i)]);
                } catch (...) {
#pragma omp critical
                    {
                        if (!err) {
                            err = std::current_exception();
                        }
                    }
                }
            }
            if (err) {
                std::rethrow_exception(err);
            }
        }
        m_last_seg_n   = n;
        m_last_ch_slab = ch_slab;
        m_last_dm_cap  = dm_cap;
        return *g;
    }

    // The transforms of one call on `hist_len` history samples (execute()
    // and estimate() alike).
    CallPlan prepare_call(SizeType hist_len, SizeType n_new) {
        const auto total = hist_len + n_new;
        CallPlan c{.n_out = total > m_ctx ? total - m_ctx : 0, .seg = {}};
        const bool work = m_ndm > 0 && m_nact > 0;
        // While the stream warms up, also prepare the steady-state
        // transform (n_new outputs per call) so the first warm call does not
        // pay for new FFT plans and first-touch of its buffers.
        if (work && hist_len < m_ctx && n_new > 0) {
            CallPlan warm{};
            select_budgeted_plan(n_new, warm);
            geometry(warm.seg.n_fft, warm.ch_slab, warm.dm_cap);
        }
        if (c.n_out > 0 && work) {
            select_budgeted_plan(c.n_out, c);
            c.g = &geometry(c.seg.n_fft, c.ch_slab, c.dm_cap);
        }
        return c;
    }

    void core_beam(const CallPlan& call,
                   const Source& data,
                   SizeType b,
                   SizeType src_beam,
                   float* beam_out) {
        const auto n_out = call.n_out;
        if (call.g != nullptr) {
            const auto& seg     = call.seg;
            auto& g             = *call.g;
            const auto hop      = seg.hop;
            const auto nseg     = seg.nseg;
            const auto ch_slab  = call.ch_slab;
            const auto dm_cap   = call.dm_cap;
            const auto slab_pad = align_up(ch_slab, 16);
            for (SizeType s = 0; s < nseg; ++s) {
                const auto p0  = s * hop;
                const auto cnt = std::min(hop, n_out - p0);
                for (SizeType slab_a0 = 0; slab_a0 < m_nact;
                     slab_a0 += ch_slab) {
                    const auto slab_na = std::min(ch_slab, m_nact - slab_a0);
                    const bool accum   = slab_a0 > 0;
                    if (m_runs.empty()) {
                        forward_brute(g, data, b, src_beam, p0, slab_a0,
                                      slab_na);
                        for (SizeType d0 = 0; d0 < m_brute_dms.size();
                             d0 += dm_cap) {
                            const auto nd =
                                std::min(dm_cap, m_brute_dms.size() - d0);
                            channel_sum_brute(g, slab_a0, slab_na, d0, nd);
                            inverse_indexed(g, beam_out, n_out, p0, cnt, d0, nd,
                                            accum);
                        }
                    } else {
                        forward_nufft(g, data, b, src_beam, p0, slab_a0,
                                      slab_na, slab_pad);
                        for (const auto& r : m_runs) {
                            for (SizeType off = 0; off < r.run.count;
                                 off += dm_cap) {
                                const auto sub_cnt =
                                    std::min(dm_cap, r.run.count - off);
                                const ddmt_fft::UniformRun sub_run{
                                    .begin = r.run.begin + off,
                                    .count = sub_cnt,
                                    .dm0 =
                                        r.run.dm0 +
                                        (r.run.ddm * static_cast<double>(off)),
                                    .ddm = r.run.ddm};
                                const auto* sub_plan =
                                    (sub_cnt == r.run.count)
                                        ? r.plan
                                        : m_plans.at(sub_cnt).get();
                                channel_sum_nufft_run(g, slab_a0, slab_na,
                                                      slab_pad, sub_run,
                                                      *sub_plan);
                                inverse_range(g, beam_out, n_out, p0, cnt,
                                              sub_run.begin, sub_run.count,
                                              accum);
                            }
                        }
                        if (!m_brute_dms.empty()) {
                            for (SizeType d0 = 0; d0 < m_brute_dms.size();
                                 d0 += dm_cap) {
                                const auto nd =
                                    std::min(dm_cap, m_brute_dms.size() - d0);
                                channel_sum_brute_binmajor(g, slab_a0, slab_na,
                                                           slab_pad, d0, nd);
                                inverse_indexed(g, beam_out, n_out, p0, cnt, d0,
                                                nd, accum);
                            }
                        }
                    }
                }
            }
        } else if (n_out > 0) {
            std::fill_n(beam_out, m_ndm * n_out, 0.0F);
        }
        update_history_beam(data, b, src_beam);
    }

    // One streaming step (all beams): combined = history ++ block.
    void core(const Source& data, float* out) {
        const auto call         = prepare_call(m_hist_len, data.nsamps);
        const SizeType beam_out = m_ndm * call.n_out;
        for (SizeType b = 0; b < m_nbeams; ++b) {
            core_beam(call, data, b, b, out + (b * beam_out));
        }
        advance_history_meta(data.nsamps);
    }

    // Read logical positions [pos, pos + len) from circular history of row off.
    void read_hist_row(SizeType off,
                       SizeType pos,
                       SizeType len,
                       float* __restrict__ dst) const noexcept {
        if (len == 0) {
            return;
        }
        const SizeType p0 = (m_hist_head + pos) % m_ctx;
        const SizeType n1 = std::min(len, m_ctx - p0);
        const SizeType n2 = len - n1;
        if (m_hist_nbits <= 8) {
            const uint8_t* h = m_hist_u8.data() + off;
#pragma omp simd
            for (SizeType i = 0; i < n1; ++i) {
                dst[i] = static_cast<float>(h[p0 + i]);
            }
#pragma omp simd
            for (SizeType i = 0; i < n2; ++i) {
                dst[n1 + i] = static_cast<float>(h[i]);
            }
        } else if (m_hist_nbits == 16) {
            const uint16_t* h = m_hist_u16.data() + off;
#pragma omp simd
            for (SizeType i = 0; i < n1; ++i) {
                dst[i] = static_cast<float>(h[p0 + i]);
            }
#pragma omp simd
            for (SizeType i = 0; i < n2; ++i) {
                dst[n1 + i] = static_cast<float>(h[i]);
            }
        } else {
            const float* h = m_hist.data() + off;
            std::copy_n(h + p0, n1, dst);
            if (n2 > 0) {
                std::copy_n(h, n2, dst + n1);
            }
        }
    }

    // Row of combined positions [p0, p0 + N) of beam b (history), src_beam
    // (input data), channel c.
    void fill_row(float* row,
                  SizeType n,
                  const Source& data,
                  SizeType b,
                  SizeType src_beam,
                  SizeType c,
                  SizeType p0) const {
        const SizeType hist_row = (b * m_nchans) + c;
        const SizeType data_row = (src_beam * m_nchans) + c;
        const SizeType total    = m_hist_len + data.nsamps;
        SizeType written        = 0;
        if (p0 < m_hist_len) {
            const SizeType hi_h = std::min(m_hist_len, p0 + n);
            const SizeType nh   = hi_h - p0;
            read_hist_row(hist_row * m_ctx, p0, nh, row);
            written = nh;
        }
        const SizeType lo_b = std::max(m_hist_len, p0);
        const SizeType hi_b = std::min(total, p0 + n);
        if (lo_b < hi_b) {
            const SizeType nb = hi_b - lo_b;
            copy_samples(data, data_row, lo_b - m_hist_len, nb,
                         row + (lo_b - p0));
            written = (lo_b - p0) + nb;
        }
        if (written < n) {
            std::fill_n(row + written, n - written, 0.0F);
        }
    }

    // Forward R2C for pure brute force: [tile][slab_na][re x 512, im x 512].
    void forward_brute(Geometry& g,
                       const Source& data,
                       SizeType b,
                       SizeType src_beam,
                       SizeType p0,
                       SizeType slab_a0,
                       SizeType slab_na) {
        const bool use_nt  = (g.n_tiles * slab_na * kBinsFl * sizeof(float)) >
                             fft_cpu::kStreamStoreBytes;
        const auto nblocks = static_cast<std::int64_t>(
            (slab_na + kBruteFwdBatch - 1) / kBruteFwdBatch);
#pragma omp parallel num_threads(m_nthreads)
        {
#pragma omp for schedule(static) nowait
            for (std::int64_t bi = 0; bi < nblocks; ++bi) {
                auto& w       = ws();
                const auto a0 = static_cast<SizeType>(bi) * kBruteFwdBatch;
                const auto na = std::min(kBruteFwdBatch, slab_na - a0);
                for (SizeType i = 0; i < na; ++i) {
                    fill_row(w.time.data(), g.n_fft, data, b, src_beam,
                             m_model.active[slab_a0 + a0 + i], p0);
                    g.r2c->r2c(w.time.data(),
                               w.batch.data() + (i * g.bins_stride));
                }
                float* dst = m_spectra.data() + (a0 * kBinsFl);
                for (SizeType t = 0; t < g.n_tiles; ++t) {
                    float* d = dst + (t * slab_na * kBinsFl);
                    for (SizeType i = 0; i < na; ++i) {
                        fft_cpu::stream_split<kBins>(
                            d + (i * kBinsFl),
                            w.batch.data() + (i * g.bins_stride) + (t * kBins),
                            use_nt);
                    }
                }
            }
            if (use_nt) {
                fft_cpu::stream_fence();
            }
        }
    }

    // Forward R2C for NUFFT / hybrid: bin-major split [n_bins][2][slab_pad].
    // Channels are transformed in L3-resident batches of 16, transposed 16x8 in
    // L1, and written in 64-byte full-cache-line aligned bursts (NT-stored when
    // > LLC) so write-combining buffers flush whole lines without partial-line
    // evictions.
    void forward_nufft(Geometry& g,
                       const Source& data,
                       SizeType b,
                       SizeType src_beam,
                       SizeType p0,
                       SizeType slab_a0,
                       SizeType slab_na,
                       SizeType slab_pad) {
        const SizeType row_stride = 2 * slab_pad;
        const bool use_nt         = (g.n_bins * row_stride * sizeof(float)) >
                                    fft_cpu::kStreamStoreBytes;
        const auto nblocks        = static_cast<std::int64_t>(
            (slab_na + kNufftFwdBatch - 1) / kNufftFwdBatch);
#pragma omp parallel num_threads(m_nthreads)
        {
#pragma omp for schedule(static) nowait
            for (std::int64_t bi = 0; bi < nblocks; ++bi) {
                auto& w       = ws();
                const auto a0 = static_cast<SizeType>(bi) * kNufftFwdBatch;
                const auto na = std::min(kNufftFwdBatch, slab_na - a0);
                for (SizeType i = 0; i < na; ++i) {
                    fill_row(w.time.data(), g.n_fft, data, b, src_beam,
                             m_model.active[slab_a0 + a0 + i], p0);
                    g.r2c->r2c(w.time.data(),
                               w.batch.data() + (i * g.bins_stride));
                }
                if (na == kNufftFwdBatch) {
                    alignas(64) float tr_re[8][16];
                    alignas(64) float tr_im[8][16];
                    SizeType k = 0;
                    for (; k + 8 <= g.n_bins; k += 8) {
                        for (SizeType i = 0; i < 16; ++i) {
                            const ComplexType* src =
                                w.batch.data() + (i * g.bins_stride) + k;
                            for (SizeType j = 0; j < 8; ++j) {
                                tr_re[j][i] = src[j].real();
                                tr_im[j][i] = src[j].imag();
                            }
                        }
                        for (SizeType j = 0; j < 8; ++j) {
                            float* base =
                                m_spectra.data() + ((k + j) * row_stride) + a0;
                            store_f32_16(base, tr_re[j], use_nt);
                            store_f32_16(base + slab_pad, tr_im[j], use_nt);
                        }
                    }
                    for (; k < g.n_bins; ++k) {
                        alignas(64) float r16[16];
                        alignas(64) float i16[16];
                        for (SizeType i = 0; i < 16; ++i) {
                            const auto v = w.batch[(i * g.bins_stride) + k];
                            r16[i]       = v.real();
                            i16[i]       = v.imag();
                        }
                        float* base = m_spectra.data() + (k * row_stride) + a0;
                        store_f32_16(base, r16, use_nt);
                        store_f32_16(base + slab_pad, i16, use_nt);
                    }
                } else {
                    for (SizeType k = 0; k < g.n_bins; ++k) {
                        float* base = m_spectra.data() + (k * row_stride) + a0;
                        float* bim  = base + slab_pad;
                        for (SizeType i = 0; i < na; ++i) {
                            const auto v = w.batch[(i * g.bins_stride) + k];
                            base[i]      = v.real();
                            bim[i]       = v.imag();
                        }
                    }
                }
            }
            if (use_nt) {
                fft_cpu::stream_fence();
            }
        }
    }

    // ---- pure brute force (512-bin tiles) ----

    void channel_sum_brute(Geometry& g,
                           SizeType slab_a0,
                           SizeType slab_na,
                           SizeType dm_i0,
                           SizeType nd_all) {
        const auto nblk    = (nd_all + kDmBlock - 1) / kDmBlock;
        const auto items   = static_cast<std::int64_t>(g.n_tiles * nblk);
        const double inv_n = 1.0 / static_cast<double>(g.n_fft);
        const bool use_nt  = (nd_all * g.bins_stride * sizeof(ComplexType)) >
                             fft_cpu::kStreamStoreBytes;
#pragma omp parallel num_threads(m_nthreads)
        {
#pragma omp for schedule(dynamic, 1) nowait
            for (std::int64_t it = 0; it < items; ++it) {
                const auto t = static_cast<SizeType>(it) / nblk;
                const auto k = static_cast<SizeType>(it) % nblk;
                brute_item(ws(), g, t, slab_a0, slab_na, dm_i0, k * kDmBlock,
                           nd_all, inv_n, use_nt);
            }
            if (use_nt) {
                fft_cpu::stream_fence();
            }
        }
    }

    void brute_item(Workspace& w,
                    const Geometry& g,
                    SizeType tile,
                    SizeType slab_a0,
                    SizeType slab_na,
                    SizeType dm_i0,
                    SizeType local_i0,
                    SizeType nd_all,
                    double inv_n,
                    bool use_nt) {
        const auto nd            = std::min(kDmBlock, nd_all - local_i0);
        const std::uint32_t* dms = m_brute_dms.data() + dm_i0 + local_i0;
        const auto k0            = tile * kBins;
        float* acc               = w.acc.data();
        std::fill_n(acc, nd * kBinsFl, 0.0F);
        const float* spec = m_spectra.data() + (tile * slab_na * kBinsFl);

        for (SizeType a0 = 0; a0 < slab_na; a0 += kChanGroup) {
            const auto na = std::min(kChanGroup, slab_na - a0);
            setup_phases(w, slab_a0 + a0, na, dms, nd, k0, inv_n);
            const float* x[kChanGroup];
            for (SizeType i = 0; i < kChanGroup; ++i) {
                x[i] = spec + ((a0 + std::min(i, na - 1)) * kBinsFl);
            }
            for (SizeType d = 0; d < nd; ++d) {
                accumulate(acc + (d * kBinsFl), x, na, w, d);
            }
        }
        const auto scale = static_cast<float>(inv_n);
        for (SizeType d = 0; d < nd; ++d) {
            float* a = acc + (d * kBinsFl);
#pragma omp simd
            for (SizeType j = 0; j < kBinsFl; ++j) {
                a[j] *= scale;
            }
            fft_cpu::stream_interleaved<kBins>(
                m_out_spec.data() + ((local_i0 + d) * g.bins_stride) + k0, a,
                use_nt);
        }
    }

    void setup_phases(Workspace& w,
                      SizeType a0,
                      SizeType na,
                      const std::uint32_t* dms,
                      SizeType nd,
                      SizeType k0,
                      double inv_n) const {
        constexpr SizeType kPer = kLanes + 1;
        float* turns            = w.turns.data();
        for (SizeType i = 0; i < na; ++i) {
            const double rate = m_model.rate[m_model.active[a0 + i]];
            for (SizeType d = 0; d < nd; ++d) {
                const double a = m_model.dm[dms[d]] * rate * inv_n;
                float* u       = turns + (((i * kDmBlock) + d) * kPer);
#pragma omp simd
                for (SizeType v = 0; v < static_cast<SizeType>(kLanes); ++v) {
                    u[v] = static_cast<float>(
                        simd::wrap_turns(a * static_cast<double>(k0 + v)));
                }
                u[kLanes] = static_cast<float>(
                    simd::wrap_turns(a * static_cast<double>(kLanes)));
            }
        }
        const auto n = na * kDmBlock * kPer;
        float* s     = w.ph_im.data();
        float* c     = w.ph_re.data();
#pragma omp simd
        for (SizeType j = 0; j < n; ++j) {
            simd::sincos_turns(turns[j], s[j], c[j]);
        }
    }

    static void accumulate(float* __restrict__ acc,
                           const float* const* x,
                           SizeType na,
                           const Workspace& w,
                           SizeType d) {
        constexpr SizeType kPer = kLanes + 1;
        float pr[kChanGroup][kLanes];
        float pi[kChanGroup][kLanes];
        float rr[kChanGroup];
        float ri[kChanGroup];
        for (SizeType i = 0; i < kChanGroup; ++i) {
            const bool on = i < na;
            const auto o  = ((i * kDmBlock) + d) * kPer;
            for (int v = 0; v < kLanes; ++v) {
                pr[i][v] = on ? w.ph_re[o + v] : 0.0F;
                pi[i][v] = on ? w.ph_im[o + v] : 0.0F;
            }
            rr[i] = on ? w.ph_re[o + kLanes] : 1.0F;
            ri[i] = on ? w.ph_im[o + kLanes] : 0.0F;
        }
        float* __restrict__ yr = acc;
        float* __restrict__ yi = acc + kBins;
#if defined(__AVX512F__)
        if constexpr (kLanes == 16 && kChanGroup == 4) {
            accumulate_avx512(yr, yi, x, pr, pi, rr, ri);
            return;
        }
#endif
        for (int s = 0; s < kBins; s += kLanes) {
#pragma omp simd
            for (int v = 0; v < kLanes; ++v) {
                const int j = s + v;
                float ar    = yr[j];
                float ai    = yi[j];
#pragma GCC unroll 4
                for (SizeType i = 0; i < kChanGroup; ++i) {
                    const float xr = x[i][j];
                    const float xi = x[i][kBins + j];
                    const float p  = pr[i][v];
                    const float q  = pi[i][v];
                    ar += (xr * p) - (xi * q);
                    ai += (xr * q) + (xi * p);
                    pr[i][v] = (p * rr[i]) - (q * ri[i]);
                    pi[i][v] = (p * ri[i]) + (q * rr[i]);
                }
                yr[j] = ar;
                yi[j] = ai;
            }
        }
    }

#if defined(__AVX512F__)
    static void accumulate_avx512(float* __restrict__ yr,
                                  float* __restrict__ yi,
                                  const float* const* x,
                                  const float (&pr0)[kChanGroup][kLanes],
                                  const float (&pi0)[kChanGroup][kLanes],
                                  const float (&rr0)[kChanGroup],
                                  const float (&ri0)[kChanGroup]) {
        __m512 pr[kChanGroup];
        __m512 pi[kChanGroup];
        __m512 rr[kChanGroup];
        __m512 ri[kChanGroup];
        for (SizeType i = 0; i < kChanGroup; ++i) {
            pr[i] = _mm512_loadu_ps(pr0[i]);
            pi[i] = _mm512_loadu_ps(pi0[i]);
            rr[i] = _mm512_set1_ps(rr0[i]);
            ri[i] = _mm512_set1_ps(ri0[i]);
        }
        const float* x0 = x[0];
        const float* x1 = x[1];
        const float* x2 = x[2];
        const float* x3 = x[3];
        for (int s = 0; s < kBins; s += 16) {
            __m512 ar0      = _mm512_loadu_ps(yr + s);
            __m512 ai0      = _mm512_loadu_ps(yi + s);
            __m512 ar1      = _mm512_setzero_ps();
            __m512 ai1      = _mm512_setzero_ps();
            const auto term = [&](const float* xc, int i, __m512& ar,
                                  __m512& ai) {
                const __m512 xr = _mm512_loadu_ps(xc + s);
                const __m512 xi = _mm512_loadu_ps(xc + kBins + s);
                ar              = _mm512_fmadd_ps(xr, pr[i], ar);
                ai              = _mm512_fmadd_ps(xr, pi[i], ai);
                ar              = _mm512_fnmadd_ps(xi, pi[i], ar);
                ai              = _mm512_fmadd_ps(xi, pr[i], ai);
                const __m512 np =
                    _mm512_fmsub_ps(pr[i], rr[i], _mm512_mul_ps(pi[i], ri[i]));
                pi[i] =
                    _mm512_fmadd_ps(pr[i], ri[i], _mm512_mul_ps(pi[i], rr[i]));
                pr[i] = np;
            };
            term(x0, 0, ar0, ai0);
            term(x1, 1, ar1, ai1);
            term(x2, 2, ar0, ai0);
            term(x3, 3, ar1, ai1);
            _mm512_storeu_ps(yr + s, _mm512_add_ps(ar0, ar1));
            _mm512_storeu_ps(yi + s, _mm512_add_ps(ai0, ai1));
        }
    }
#endif

    // ---- brute-force trials in hybrid (bin-major spectra) mode ----

    void channel_sum_brute_binmajor(Geometry& g,
                                    SizeType slab_a0,
                                    SizeType slab_na,
                                    SizeType slab_pad,
                                    SizeType dm_i0,
                                    SizeType nd) {
        const double inv_n        = 1.0 / static_cast<double>(g.n_fft);
        const auto scale          = static_cast<float>(inv_n);
        const SizeType row_stride = 2 * slab_pad;
        std::vector<double> rates(slab_na);
        for (SizeType a = 0; a < slab_na; ++a) {
            rates[a] = m_model.rate[m_model.active[slab_a0 + a]] * inv_n;
        }
        const auto nbins = static_cast<std::int64_t>(g.n_bins);
#pragma omp parallel num_threads(m_nthreads)
        {
            float turns[kPrepBlock];
            float sv[kPrepBlock];
            float cv[kPrepBlock];
#pragma omp for schedule(dynamic, 16)
            for (std::int64_t ki = 0; ki < nbins; ++ki) {
                const auto k    = static_cast<SizeType>(ki);
                const double kk = static_cast<double>(k);
                const float* re = m_spectra.data() + (k * row_stride);
                const float* im = re + slab_pad;
                for (SizeType d = 0; d < nd; ++d) {
                    const double kdm = kk * m_model.dm[m_brute_dms[dm_i0 + d]];
                    float sr         = 0.0F;
                    float si         = 0.0F;
                    for (SizeType a0 = 0; a0 < slab_na; a0 += kPrepBlock) {
                        const SizeType n = std::min(kPrepBlock, slab_na - a0);
                        const double* rp = rates.data() + a0;
#pragma omp simd
                        for (SizeType i = 0; i < n; ++i) {
                            turns[i] = static_cast<float>(
                                simd::wrap_turns(kdm * rp[i]));
                        }
                        const float* re_p = re + a0;
                        const float* im_p = im + a0;
#pragma omp simd reduction(+ : sr, si)
                        for (SizeType i = 0; i < n; ++i) {
                            simd::sincos_turns(turns[i], sv[i], cv[i]);
                            const float xr = re_p[i];
                            const float xi = im_p[i];
                            sr += (xr * cv[i]) - (xi * sv[i]);
                            si += (xr * sv[i]) + (xi * cv[i]);
                        }
                    }
                    m_out_spec[(d * g.bins_stride) + k] =
                        ComplexType{sr * scale, si * scale};
                }
            }
        }
    }

    // ---- NUFFT (uniform DM sub-run on bin-major split spectra) ----

    void channel_sum_nufft_run(Geometry& g,
                               SizeType slab_a0,
                               SizeType slab_na,
                               SizeType slab_pad,
                               const ddmt_fft::UniformRun& run,
                               const nufft::Type1Plan& plan) {
        const double inv_n        = 1.0 / static_cast<double>(g.n_fft);
        const auto scale          = static_cast<float>(inv_n);
        const SizeType row_stride = 2 * slab_pad;
        const SizeType dm_cnt     = run.count;
        const auto groups         = static_cast<std::int64_t>(
            (g.n_bins + static_cast<SizeType>(kNuBins) - 1) /
            static_cast<SizeType>(kNuBins));
        const bool use_nt = (dm_cnt * g.bins_stride * sizeof(ComplexType)) >
                            fft_cpu::kStreamStoreBytes;
        const double shift =
            run.dm0 + (static_cast<double>(plan.half()) * run.ddm);
        std::vector<double> xr(slab_na);
        std::vector<double> sr(slab_na);
        for (SizeType a = 0; a < slab_na; ++a) {
            const double rt = m_model.rate[m_model.active[slab_a0 + a]] * inv_n;
            xr[a]           = run.ddm * rt;
            sr[a]           = shift * rt;
        }
        const auto loc = plan.locator();
#pragma omp parallel num_threads(m_nthreads)
        {
            auto& w = ws();
            ComplexType tile[kDmFlush][kNuBins];
            const std::span<const std::int32_t> l0_s(w.nu_l0.data(), slab_na);
            const std::span<const float> u_s(w.nu_u.data(), slab_na);
            const std::span<const float> ar_s(w.nu_ar.data(), slab_na);
            const std::span<const float> ai_s(w.nu_ai.data(), slab_na);
#pragma omp for schedule(dynamic, 1) nowait
            for (std::int64_t gi = 0; gi < groups; ++gi) {
                const auto k0 =
                    static_cast<SizeType>(gi) * static_cast<SizeType>(kNuBins);
                const auto nk =
                    std::min(static_cast<SizeType>(kNuBins), g.n_bins - k0);
                // Bin-major ybuf[b * dm_cnt + d]: unit-stride write of y_s!
                for (SizeType b = 0; b < nk; ++b) {
                    const SizeType k = k0 + b;
                    const float* re  = m_spectra.data() + (k * row_stride);
                    const float* im  = re + slab_pad;
                    prepare_points(re, im, slab_na, static_cast<double>(k),
                                   xr.data(), sr.data(), loc, w.nu_l0.data(),
                                   w.nu_u.data(), w.nu_ar.data(),
                                   w.nu_ai.data());
                    plan.execute_points(
                        l0_s, u_s, ar_s, ai_s,
                        std::span<ComplexType>(w.nu_ybuf.data() + (b * dm_cnt),
                                               dm_cnt),
                        w.nufft, scale);
                }
                // L1-tiled transpose (kDmFlush x kNuBins) + aligned flush.
                const bool full_grp = nk == static_cast<SizeType>(kNuBins);
                for (SizeType d0 = 0; d0 < dm_cnt; d0 += kDmFlush) {
                    const SizeType nd = std::min(kDmFlush, dm_cnt - d0);
                    for (SizeType b = 0; b < nk; ++b) {
                        const ComplexType* src =
                            w.nu_ybuf.data() + (b * dm_cnt) + d0;
                        for (SizeType i = 0; i < nd; ++i) {
                            tile[i][b] = src[i];
                        }
                    }
                    if (full_grp) {
                        for (SizeType i = 0; i < nd; ++i) {
                            store_cpx_16(
                                &m_out_spec[((d0 + i) * g.bins_stride) + k0],
                                tile[i], use_nt);
                        }
                    } else {
                        for (SizeType i = 0; i < nd; ++i) {
                            std::copy_n(
                                tile[i], nk,
                                &m_out_spec[((d0 + i) * g.bins_stride) + k0]);
                        }
                    }
                }
            }
            if (use_nt) {
                fft_cpu::stream_fence();
            }
        }
    }

    // Unit-stride prepare_points: L1-tiled split of Pass 1 (FP64 locate +
    // wrap_turns) and Pass 2 (full-width FP32 sincos_turns + complex mul).
    static void prepare_points(const float* __restrict__ re,
                               const float* __restrict__ im,
                               SizeType slab_na,
                               double kk,
                               const double* __restrict__ xr,
                               const double* __restrict__ sr,
                               nufft::Type1Plan::Locator loc,
                               std::int32_t* __restrict__ l0,
                               float* __restrict__ u,
                               float* __restrict__ ar,
                               float* __restrict__ ai) noexcept {
        float turns[kPrepBlock];
        for (SizeType a0 = 0; a0 < slab_na; a0 += kPrepBlock) {
            const auto n =
                static_cast<std::int64_t>(std::min(kPrepBlock, slab_na - a0));
            const double* xrp = xr + a0;
            const double* srp = sr + a0;
            std::int32_t* l0p = l0 + a0;
            float* up         = u + a0;
#pragma omp simd
            for (std::int64_t i = 0; i < n; ++i) {
                nufft::locate(kk * xrp[i], loc, l0p[i], up[i]);
                turns[i] = static_cast<float>(simd::wrap_turns(kk * srp[i]));
            }
            const float* rep = re + a0;
            const float* imp = im + a0;
            float* arp       = ar + a0;
            float* aip       = ai + a0;
#pragma omp simd
            for (std::int64_t i = 0; i < n; ++i) {
                float s = 0.0F;
                float c = 0.0F;
                simd::sincos_turns(turns[i], s, c);
                const float xre = rep[i];
                const float xim = imp[i];
                arp[i]          = (xre * c) - (xim * s);
                aip[i]          = (xre * s) + (xim * c);
            }
        }
    }

    // Inverse C2R of contiguous DM rows [dm_begin, dm_begin + nd) from
    // m_out_spec[0..nd), writing or accumulating [out_start, out_start + cnt).
    void inverse_range(Geometry& g,
                       float* out,
                       SizeType n_out,
                       SizeType p0,
                       SizeType cnt,
                       SizeType dm_begin,
                       SizeType nd,
                       bool accumulate) {
        const auto nd_i = static_cast<std::int64_t>(nd);
        const auto g0   = m_model.out_start();
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t di = 0; di < nd_i; ++di) {
            const auto local_d = static_cast<SizeType>(di);
            const auto d       = dm_begin + local_d;
            float* row         = ws().time.data();
            g.c2r->c2r(&m_out_spec[local_d * g.bins_stride], row);
            float* dst       = out + (d * n_out) + p0;
            const float* src = row + g0;
            if (accumulate) {
#pragma omp simd
                for (SizeType j = 0; j < cnt; ++j) {
                    dst[j] += src[j];
                }
            } else {
                std::copy_n(src, cnt, dst);
            }
        }
    }

    // Inverse C2R of indexed brute DM rows m_brute_dms[dm_i0..dm_i0+nd).
    void inverse_indexed(Geometry& g,
                         float* out,
                         SizeType n_out,
                         SizeType p0,
                         SizeType cnt,
                         SizeType dm_i0,
                         SizeType nd,
                         bool accumulate) {
        const auto nd_i = static_cast<std::int64_t>(nd);
        const auto g0   = m_model.out_start();
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t di = 0; di < nd_i; ++di) {
            const auto local_d = static_cast<SizeType>(di);
            const auto d       = m_brute_dms[dm_i0 + local_d];
            float* row         = ws().time.data();
            g.c2r->c2r(&m_out_spec[local_d * g.bins_stride], row);
            float* dst       = out + (d * n_out) + p0;
            const float* src = row + g0;
            if (accumulate) {
#pragma omp simd
                for (SizeType j = 0; j < cnt; ++j) {
                    dst[j] += src[j];
                }
            } else {
                std::copy_n(src, cnt, dst);
            }
        }
    }

    void advance_history_meta(SizeType n_new) noexcept {
        if (m_ctx == 0 || n_new == 0) {
            return;
        }
        const auto total   = m_hist_len + n_new;
        const auto new_len = std::min(total, m_ctx);
        if (n_new >= m_ctx) {
            m_hist_head = 0;
            m_hist_len  = m_ctx;
            return;
        }
        const SizeType keep = new_len - n_new;
        const SizeType drop = m_hist_len - keep;
        m_hist_head         = (m_hist_head + drop) % m_ctx;
        m_hist_len          = new_len;
    }

    // In-place circular ring update for one beam.
    void
    update_history_beam(const Source& data, SizeType beam, SizeType src_beam) {
        const auto n_new = data.nsamps;
        if (m_ctx == 0 || n_new == 0) {
            return;
        }
        const auto total   = m_hist_len + n_new;
        const auto new_len = std::min(total, m_ctx);
        const auto nc      = static_cast<std::int64_t>(m_nchans);
        if (n_new >= m_ctx) {
            const SizeType src_off = n_new - m_ctx;
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
            for (std::int64_t ci = 0; ci < nc; ++ci) {
                const auto c  = static_cast<SizeType>(ci);
                const auto hr = (beam * m_nchans) + c;
                const auto dr = (src_beam * m_nchans) + c;
                if (m_hist_nbits <= 8) {
                    copy_to_u8(data, dr, src_off, m_ctx,
                               m_hist_u8.data() + (hr * m_ctx));
                } else if (m_hist_nbits == 16) {
                    copy_to_u16(data, dr, src_off, m_ctx,
                                m_hist_u16.data() + (hr * m_ctx));
                } else {
                    copy_samples(data, dr, src_off, m_ctx,
                                 m_hist.data() + (hr * m_ctx));
                }
            }
            return;
        }
        const SizeType keep      = new_len - n_new;
        const SizeType drop      = m_hist_len - keep;
        const SizeType new_head  = (m_hist_head + drop) % m_ctx;
        const SizeType write_pos = (new_head + keep) % m_ctx;
        const SizeType n1        = std::min(n_new, m_ctx - write_pos);
        const SizeType n2        = n_new - n1;
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t ci = 0; ci < nc; ++ci) {
            const auto c   = static_cast<SizeType>(ci);
            const auto hr  = (beam * m_nchans) + c;
            const auto dr  = (src_beam * m_nchans) + c;
            const auto off = hr * m_ctx;
            if (m_hist_nbits <= 8) {
                uint8_t* h = m_hist_u8.data() + off;
                copy_to_u8(data, dr, 0, n1, h + write_pos);
                if (n2 > 0) {
                    copy_to_u8(data, dr, n1, n2, h);
                }
            } else if (m_hist_nbits == 16) {
                uint16_t* h = m_hist_u16.data() + off;
                copy_to_u16(data, dr, 0, n1, h + write_pos);
                if (n2 > 0) {
                    copy_to_u16(data, dr, n1, n2, h);
                }
            } else {
                float* h = m_hist.data() + off;
                copy_samples(data, dr, 0, n1, h + write_pos);
                if (n2 > 0) {
                    copy_samples(data, dr, n1, n2, h);
                }
            }
        }
    }
};

} // namespace

std::unique_ptr<detail::DDMTFFTEngine>
detail::make_ddmt_fft_cpu(const plans::DDMTPlan& plan,
                          const detail::DDMTFFTEngineConfig& cfg) {
    return std::make_unique<DDMTFFTCpuEngine>(plan, cfg);
}

} // namespace dmt::algorithms
