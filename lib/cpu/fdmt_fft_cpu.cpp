#include "dmt/algorithms/fdmt_fft.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <omp.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/dm_utils.hpp"
#include "dmt/engines.hpp"
#include "dmt/fdmt_fft_common.hpp"
#include "dmt/fdmt_fft_tree.hpp"
#include "dmt/fdmt_tree.hpp"
#include "dmt/fft.hpp"
#include "dmt/fourier_history.hpp"
#include "dmt/logging.hpp"
#include "dmt/modes.hpp"
#include "dmt/planned_vector.hpp"
#include "dmt/simd_math.hpp"
#include "dmt/time_major_transpose.hpp"

#include "fdmt_fft_cpu_kernels.hpp"
#include "packed_source_cpu.hpp"

// FDMT-FFT on the CPU.
//
// In the Fourier domain every tree merge is `out[k] = tail[k] + head[k] *
// W^(delay * k)` with W = exp(-2 pi i / N): each frequency bin k runs the
// same tree independently of the others. execute() exploits this by cutting
// the spectrum into tiles of kTile bins and running the whole tree for one
// tile at a time out of per-thread, cache-resident buffers:
//
//   1. forward R2C of every channel row, scattered tile-major in split
//      layout (spectra [tile][nchans][re, im]: a tile's input is one stream)
//   2. per tile: levels 1..F depth-first per group of 2^F channels (level 0
//      formed on the fly), levels F+1..M tile-wide, root rows streamed to the
//      inverse input                              (out_spec [ndms][bins])
//   3. inverse C2R of every DM row, trimmed into the output
//
// The phasors of a tile, W^(s * (k0 + j)) = W^(s * k0) * W^(s * j), come
// from the exact twiddle table W^m (m = s * k0 mod N) times a small shared
// table W^(s * j), j < kTile: no (shift x bins) table is stored. 1/N is
// folded into the level-0 windows, so the inverse needs no scaling.
//
// Long blocks are transformed in overlap-save segments of a length chosen
// for FFT speed (Geometry, choose_segment()), so the transform length and
// the working set do not grow with nsamps. The segmented result equals the
// single-transform one: both are the linear convolution on the kept samples.
//
// The stepper (reset/advance/view/finalize) needs every level of the whole
// block, so it keeps level-by-level full-width state at the plan's FFT
// length, allocated on first use.

namespace dmt::algorithms {

namespace {

using fft_cpu::cmadd;
using fft_cpu::cmadd_level1;
using fft_cpu::cmul;
using fft_cpu::copy_samples;
using fft_cpu::copy_tile;
using fft_cpu::cscale;
using fft_cpu::Source;
using utils::FFTVector;

// Bins per tile: 64 bins = 4 AVX-512 (8 AVX2, 16 NEON) vectors per component.
// Cuts forward/root scatter TLB misses 4x and amortises per-op 16-lane
// fractional anchor sincos across 4 register-resident vector steps.
constexpr int kTile        = 64;
constexpr SizeType kTileFl = 2 * kTile;
// Largest per-group level slice (tree nodes) kept in L2 scratch by the
// depth-first lower levels: 512 * 64 bins * 8 B = 256 KB per buffer (fits in
// every modern CPU's L2 cache and fuses 3 extra tree levels on wide plans).
constexpr SizeType kMaxSlice = 512;
// Channels per forward-FFT task (see forward()): their rows stay in L2.
constexpr SizeType kFwdBatch = 8;

inline std::uint64_t phase_inc_u64(double shift, SizeType n_fft) noexcept {
    const double t = simd::wrap_turns(-shift / static_cast<double>(n_fft));
    constexpr double kScale = 18446744073709551616.0; // 2^64
    const double scaled     = std::nearbyint(t * kScale);
    if (scaled <= -9223372036854775808.0) {
        return std::uint64_t{1} << 63U;
    }
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(scaled));
}

// Compute 16-lane anchor phasor W^(s * (k0 + j)) via exact uint64 wrap for k0
// truncated to pure 32-bit integer turns inside the SIMD loop, then fuse
// 4x16-bin complex multiply-add with register-resident w16 rotation.
inline void cmadd_frac(float* __restrict__ out,
                       const float* __restrict__ tail,
                       const float* __restrict__ head,
                       std::uint64_t inc,
                       ComplexType w16,
                       SizeType k0) noexcept {
    constexpr float kTurnScale32 = 2.3283064365386963e-10F; // 2^-32
    const std::uint64_t base     = static_cast<std::uint64_t>(k0) * inc;
    const auto b32               = static_cast<std::uint32_t>(base >> 32U);
    const auto i32 =
        static_cast<std::uint32_t>((inc + (std::uint64_t{1} << 31U)) >> 32U);
    alignas(64) float pr[16];
    alignas(64) float pi[16];
#pragma omp simd
    for (int j = 0; j < 16; ++j) {
        const auto ph = static_cast<std::int32_t>(
            b32 + (static_cast<std::uint32_t>(j) * i32));
        simd::sincos_turns(static_cast<float>(ph) * kTurnScale32, pi[j], pr[j]);
    }
    const float wr = w16.real();
    const float wi = w16.imag();
#pragma GCC unroll 4
    for (int s = 0; s < kTile; s += 16) {
#pragma omp simd
        for (int j = 0; j < 16; ++j) {
            const int idx    = s + j;
            const float hr   = head[idx];
            const float hi   = head[kTile + idx];
            const float cr   = pr[j];
            const float ci   = pi[j];
            out[idx]         = tail[idx] + ((hr * cr) - (hi * ci));
            out[kTile + idx] = tail[kTile + idx] + ((hr * ci) + (hi * cr));
        }
        if (s + 16 < kTile) {
#pragma omp simd
            for (int j = 0; j < 16; ++j) {
                const float cr = pr[j];
                const float ci = pi[j];
                pr[j]          = (cr * wr) - (ci * wi);
                pi[j]          = (cr * wi) + (ci * wr);
            }
        }
    }
}

inline void cmadd_level1_frac(float* __restrict__ out,
                              const float* __restrict__ xt,
                              const float* __restrict__ wt,
                              const float* __restrict__ xh,
                              const float* __restrict__ wh,
                              std::uint64_t inc,
                              ComplexType w16,
                              SizeType k0) noexcept {
    constexpr float kTurnScale32 = 2.3283064365386963e-10F; // 2^-32
    const std::uint64_t base     = static_cast<std::uint64_t>(k0) * inc;
    const auto b32               = static_cast<std::uint32_t>(base >> 32U);
    const auto i32 =
        static_cast<std::uint32_t>((inc + (std::uint64_t{1} << 31U)) >> 32U);
    alignas(64) float pr[16];
    alignas(64) float pi[16];
#pragma omp simd
    for (int j = 0; j < 16; ++j) {
        const auto ph = static_cast<std::int32_t>(
            b32 + (static_cast<std::uint32_t>(j) * i32));
        simd::sincos_turns(static_cast<float>(ph) * kTurnScale32, pi[j], pr[j]);
    }
    const float wr = w16.real();
    const float wi = w16.imag();
#pragma GCC unroll 4
    for (int s = 0; s < kTile; s += 16) {
#pragma omp simd
        for (int j = 0; j < 16; ++j) {
            const int idx = s + j;
            const float tr =
                (xt[idx] * wt[idx]) - (xt[kTile + idx] * wt[kTile + idx]);
            const float ti =
                (xt[idx] * wt[kTile + idx]) + (xt[kTile + idx] * wt[idx]);
            const float hr =
                (xh[idx] * wh[idx]) - (xh[kTile + idx] * wh[kTile + idx]);
            const float hi =
                (xh[idx] * wh[kTile + idx]) + (xh[kTile + idx] * wh[idx]);
            const float cr   = pr[j];
            const float ci   = pi[j];
            out[idx]         = tr + ((hr * cr) - (hi * ci));
            out[kTile + idx] = ti + ((hr * ci) + (hi * cr));
        }
        if (s + 16 < kTile) {
#pragma omp simd
            for (int j = 0; j < 16; ++j) {
                const float cr = pr[j];
                const float ci = pi[j];
                pr[j]          = (cr * wr) - (ci * wi);
                pi[j]          = (cr * wi) + (ci * wr);
            }
        }
    }
}

// Slides the overlap window of one channel (row `row` of `src`) forward by
// the block.
void advance_overlap_window(const Source& src,
                            SizeType row,
                            float* __restrict__ hist,
                            SizeType capacity) noexcept {
    const auto nsamps = src.nsamps;
    if (capacity == 0) {
        return;
    }
    if (nsamps >= capacity) {
        copy_samples(src, row, nsamps - capacity, capacity, hist);
    } else {
        std::copy(hist + nsamps, hist + capacity, hist);
        copy_samples(src, row, 0, nsamps, hist + capacity - nsamps);
    }
}

struct Level0Node {
    std::uint32_t chan;
    std::uint32_t shift;
};
struct MergeOp {
    std::uint32_t cur;
    std::uint32_t tail;
    std::uint32_t head;
    std::uint32_t delay;
};
struct CopyOp {
    std::uint32_t cur;
    std::uint32_t tail;
};
struct LevelOps {
    std::vector<MergeOp> sum;
    std::vector<CopyOp> copy;
};

using fdmt_fft::to_u32;

// One transform length: sizes, exact twiddles and FFTW row plans.
struct Geometry {
    SizeType n_fft{};
    SizeType n_bins{};
    SizeType n_tiles{};
    SizeType bins_stride{};
    FFTVector<ComplexType> twiddle; // W^m, m in [0, N), W = exp(-2 pi i / N)
    std::unique_ptr<utils::FFTWRowPlan> r2c;
    std::unique_ptr<utils::FFTWRowPlan> c2r;

    // Without build: sizes only (a deferred construction); build() makes
    // the twiddles and plans.
    Geometry(SizeType n, bool build_now)
        : n_fft(n),
          n_bins((n / 2) + 1),
          n_tiles((n_bins + kTile - 1) / kTile),
          bins_stride(n_tiles * kTile) {
        if (build_now) {
            build();
        }
    }
    explicit Geometry(SizeType n) : Geometry(n, true) {}

    void build() {
        if (r2c) {
            return;
        }
        // Twiddles in double, so every phasor is correctly rounded.
        twiddle.resize(n_fft);
        const double step =
            -2.0 * std::numbers::pi / static_cast<double>(n_fft);
        for (SizeType m = 0; m < n_fft; ++m) {
            const double a = step * static_cast<double>(m);
            twiddle[m]     = ComplexType(static_cast<float>(std::cos(a)),
                                         static_cast<float>(std::sin(a)));
        }
        r2c = std::make_unique<utils::FFTWRowPlan>(utils::FFTKind::kR2C, n_fft);
        c2r = std::make_unique<utils::FFTWRowPlan>(utils::FFTKind::kC2R, n_fft);
    }
    // Bytes of the twiddle table, built or not.
    [[nodiscard]] SizeType twiddle_bytes() const noexcept {
        return n_fft * sizeof(ComplexType);
    }
};

class FDMTFFTCpuEngine final : public detail::FDMTFFTEngine {
public:
    FDMTFFTCpuEngine(const plans::FDMTPlan& plan,
                     const detail::FDMTFFTEngineConfig& cfg)
        : m_nchans(plan.get_nchans()),
          m_nsamps(plan.get_nsamps()),
          m_nbeams(cfg.nbeams),
          m_nthreads(std::max(1, cfg.exec.nthreads)),
          m_tree_threads(
              cfg.max_slab_bins > 0
                  ? std::min(
                        std::max(1, cfg.exec.nthreads),
                        std::max(1, static_cast<int>(cfg.max_slab_bins / 16)))
                  : std::max(1, cfg.exec.nthreads)),
          m_use_box_smearing(cfg.use_box_smearing),
          m_mode(cfg.mode),
          m_frac(cfg.fractional_delays),
          m_kill(cfg.kill_mask),
          m_max_segment(cfg.max_segment),
          m_max_dm_batch(cfg.max_dm_batch),
          m_search(cfg.search),
          m_search_nbits(cfg.search_nbits),
          m_search_mean(cfg.search_mean),
          m_plan(&plan) {
        // Deferred: the working buffers are sized, not allocated, until
        // allocate() (the plan tables are built).
        m_deferred.defer(cfg.defer_allocation);
        initialize();
        m_allocated = !cfg.defer_allocation;
    }

    void allocate() override {
        if (m_allocated) {
            return;
        }
        const auto planned = memory_usage();
        m_deferred.materialize();
        parallel_first_touch();
        m_geo->build();
        fill_tables();
        const auto got = memory_usage();
        if (got.plan != planned.plan || got.state != planned.state ||
            got.history != planned.history ||
            got.workspace != planned.workspace) {
            throw std::logic_error(
                "FDMTFFT (cpu): allocation differs from the planned sizes");
        }
        m_allocated = true;
    }

    void execute(std::span<const float> waterfall,
                 std::span<float> dmt) override {
        check_previous_block_finished();
        check_buffers(waterfall.size(), dmt, "execute");
        run(float_source(waterfall), dmt);
    }

    void execute(std::span<const uint8_t> packed,
                 SizeType nbits,
                 bool time_major,
                 std::span<float> dmt) override {
        check_previous_block_finished();
        if (!time_major) {
            const auto src = packed_source(packed, nbits, "execute");
            check_buffers(m_nbeams * m_nchans * m_nsamps, dmt, "execute");
            run(src, dmt);
            return;
        }
        check_nbits(nbits, "execute_time_major");
        const auto samp_bytes =
            bit_pack_utils::packed_row_bytes(m_nchans, nbits);
        if (packed.size() != m_nbeams * m_nsamps * samp_bytes) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::execute_time_major: expected {} bytes, got {}",
                m_nbeams * m_nsamps * samp_bytes, packed.size()));
        }
        check_buffers(m_nbeams * m_nchans * m_nsamps, dmt,
                      "execute_time_major");
        m_unpacked.resize(m_nchans * m_nsamps);
        const SizeType beam_bytes = m_nsamps * samp_bytes;
        const auto src            = float_source(m_unpacked);
        for (SizeType b = 0; b < m_nbeams; ++b) {
            bit_pack_utils::transpose_time_major_to_float(
                packed.data() + (b * beam_bytes), nbits, 1, m_nchans, m_nsamps,
                samp_bytes, m_unpacked.data(), m_nthreads);
            run_beam(b, src, /*src_beam=*/0,
                     dmt.data() + (b * m_ndms * m_nsamps_out));
        }
    }

    void reset(std::span<const float> waterfall,
               std::span<float> dmt) override {
        check_previous_block_finished();
        check_buffers(waterfall.size(), dmt, "reset");
        start_stepper(float_source(waterfall), dmt);
    }

    // One beam's segment of DM rows at a time goes to the sink, which scores
    // it while the rows are still warm; no DM-time plane is written.
    void execute_search(std::span<const float> waterfall,
                        detail::FDMTSearchSink& sink) override {
        if (m_mode != FDMTMode::kValid) {
            throw std::logic_error("FDMTFFT: search requires valid mode");
        }
        if (waterfall.size() != m_nbeams * m_nchans * m_nsamps) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::execute_search: expected {} samples, got {}",
                m_nbeams * m_nchans * m_nsamps, waterfall.size()));
        }
        const auto src = float_source(waterfall);
        run_search_source(src, sink);
    }

    void execute_search(std::span<const uint8_t> packed,
                        SizeType nbits,
                        detail::FDMTSearchSink& sink) override {
        if (m_mode != FDMTMode::kValid) {
            throw std::logic_error("FDMTFFT: search requires valid mode");
        }
        check_nbits(nbits, "execute_search");
        const auto row_bytes =
            bit_pack_utils::packed_row_bytes(m_nsamps, nbits);
        if (packed.size() != m_nbeams * m_nchans * row_bytes) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::execute_search: expected {} packed bytes, got {}",
                m_nbeams * m_nchans * row_bytes, packed.size()));
        }
        const Source src{.p         = packed.data(),
                         .row_bytes = row_bytes,
                         .nbits     = nbits,
                         .nsamps    = m_nsamps,
                         .n_valid   = m_valid_nsamps,
                         .bias      = m_search_mean};
        run_search_source(src, sink);
    }

    [[nodiscard]] SizeType search_nbits() const noexcept override {
        return m_search ? m_search_nbits : SizeType{32};
    }

    [[nodiscard]] bool search_zero_supported() const noexcept override {
        return true;
    }

    void execute_search_zero(detail::FDMTSearchSink& sink) override {
        if (m_mode != FDMTMode::kValid) {
            throw std::logic_error("FDMTFFT: search requires valid mode");
        }
        const SizeType saved = m_valid_nsamps;
        struct Guard {
            SizeType& slot;
            SizeType prev;
            ~Guard() { slot = prev; }
        } guard{m_valid_nsamps, saved};
        m_valid_nsamps = 0;
        const Source zero_src{.f = nullptr, .nsamps = m_nsamps, .n_valid = 0};
        run_search_source(zero_src, sink);
    }

    [[nodiscard]] std::string selected_path() const override {
        if (m_dm_batch < m_ndms) {
            return fmt::format("fft-{} (seg={}, dm_batch={})",
                               m_frac ? "frac" : "int", m_seg_hop, m_dm_batch);
        }
        return fmt::format("fft-{} (seg={})", m_frac ? "frac" : "int",
                           m_seg_hop);
    }

    void run_search_source(const Source& src, detail::FDMTSearchSink& sink) {
        const auto latency = m_geom.latency;
        m_search_rows.resize(m_dm_batch * m_seg_hop);
        for (SizeType b = 0; b < m_nbeams; ++b) {
            for (SizeType seg = 0; seg < m_nseg; ++seg) {
                const auto o0  = seg * m_seg_hop;
                const auto cnt = std::min(m_seg_hop, m_nsamps_out - o0);
                const auto pos = m_search_pos + o0;
                const auto drop =
                    pos < latency
                        ? std::min(cnt, static_cast<SizeType>(latency - pos))
                        : SizeType{0};
                if (drop == cnt) {
                    continue; // all before stream sample 0
                }
                forward(src, b, seg);
                for (SizeType dm0 = 0; dm0 < m_ndms; dm0 += m_dm_batch) {
                    const SizeType nd = std::min(m_dm_batch, m_ndms - dm0);
                    run_tiles(dm0, nd);
                    inverse_rows(drop, cnt - drop, nd);
                    const detail::FDMTSearchInput input{
                        .state             = m_search_rows.data(),
                        .row_stride        = m_seg_hop,
                        .beam_stride       = 0,
                        .nsamps            = cnt - drop,
                        .sample_begin      = pos + drop - latency,
                        .materialized_root = true,
                        .beam_begin        = b,
                        .beam_count        = 1,
                        .row_begin         = dm0,
                        .row_count         = nd,
                    };
                    sink.consume(m_plan->get_niters(), input);
                }
            }
            update_overlap(src, b);
        }
        if (compact_overlap() && m_overlap_len > 0 && m_nsamps > 0) {
            m_overlap_head = m_nsamps >= m_overlap_len
                                 ? SizeType{0}
                                 : (m_overlap_head + m_nsamps) % m_overlap_len;
            const SizeType n_val = std::min(m_nsamps, src.n_valid);
            if (n_val < m_nsamps) {
                m_eof_pos = std::min(m_eof_pos, m_search_pos + n_val);
            }
        }
        m_search_pos += m_nsamps;
    }
    void reset_search_history(Stream /*stream*/) override { reset_history(); }
    [[nodiscard]] SizeType segment_nsamps() const noexcept override {
        return m_seg_hop;
    }
    void set_valid_nsamps(SizeType n_valid) noexcept override {
        m_valid_nsamps = n_valid;
    }
    [[nodiscard]] FDMTMemoryUsage memory_usage() const noexcept override {
        SizeType work = (m_deferred.size(m_search_rows) + m_unpacked.size() +
                         m_view_time.size()) *
                        sizeof(float);
        for (const auto& w : m_ws) {
            work += (m_deferred.size(w.time) + m_deferred.size(w.q) +
                     m_deferred.size(w.w0) + m_deferred.size(w.buf_a) +
                     m_deferred.size(w.buf_b) + m_deferred.size(w.s0) +
                     m_deferred.size(w.s1)) *
                        sizeof(float) +
                    (m_deferred.size(w.cplx) + m_deferred.size(w.batch)) *
                        sizeof(ComplexType);
        }
        return {.plan  = (m_deferred.size(m_r_table) * sizeof(float)) +
                         (m_deferred.size(m_frac_inc) * sizeof(std::uint64_t)) +
                         (m_deferred.size(m_frac_w16) * sizeof(ComplexType)) +
                         (m_frac_s.size() * sizeof(double)) +
                         (m_geo ? m_geo->twiddle_bytes() : 0) +
                         (m_step_geo ? m_step_geo->twiddle_bytes() : 0),
                .state = (m_deferred.size(m_spectra) + m_step_overlap.size()) *
                             sizeof(float) +
                         (m_deferred.size(m_out_spec) + m_step_spectra.size() +
                          m_state_a.size() + m_state_b.size()) *
                             sizeof(ComplexType),
                .history = (m_deferred.size(m_overlap) * sizeof(float)) +
                           (m_deferred.size(m_overlap_u8) * sizeof(uint8_t)) +
                           (m_deferred.size(m_overlap_u16) * sizeof(uint16_t)),
                .workspace = work,
                .output    = m_nbeams * m_plan->get_dmt_size() * sizeof(float)};
    }

    void reset(std::span<const uint8_t> packed,
               SizeType nbits,
               std::span<float> dmt) override {
        check_previous_block_finished();
        const auto src = packed_source(packed, nbits, "reset");
        check_buffers(m_nbeams * m_nchans * m_nsamps, dmt, "reset");
        start_stepper(src, dmt);
    }

    void advance(SizeType levels, Stream /*stream*/) override {
        require_stepper();
        const auto total_lvl = total_levels();
        while (levels > 0 && m_current_level < total_lvl - 1) {
            const SizeType next_level = m_current_level + 1;
            for (SizeType b = 0; b < m_nbeams; ++b) {
                step_merge(m_state_in + (b * m_state_stride),
                           m_state_out + (b * m_state_stride), next_level);
            }
            std::swap(m_state_in, m_state_out);
            m_current_level = next_level;
            m_view_valid    = false;
            --levels;
        }
    }

    void advance_until_remaining(SizeType remaining_levels,
                                 Stream stream) override {
        require_stepper();
        const auto total_lvl = total_levels();
        if (remaining_levels >= total_lvl) {
            return;
        }
        const SizeType target_level = total_lvl - 1 - remaining_levels;
        if (target_level > m_current_level) {
            advance(target_level - m_current_level, stream);
        }
    }

    [[nodiscard]] std::span<const float> view_level_data() const override {
        require_stepper();
        materialize_view();
        const auto& shape =
            m_plan->get_container().state_shape[m_current_level];
        return {m_view_time.data(), shape.ncoords * view_nsamps()};
    }

    [[nodiscard]] FDMTSubbandView
    view_subband(SizeType subband_idx) const override {
        require_stepper();
        materialize_view();
        const auto& plan_c = m_plan->get_container();
        const auto nsubs   = plan_c.grids[m_current_level].size();
        if (subband_idx >= nsubs) {
            throw std::out_of_range(fmt::format(
                "FDMTFFT: Subband index {} out of range ({} subbands)",
                subband_idx, nsubs));
        }
        const auto& grid    = plan_c.grids[m_current_level][subband_idx];
        const auto nsamps_v = view_nsamps();
        const auto offset   = grid.coord_offset * nsamps_v;
        const auto count    = grid.ndt * nsamps_v;
        return FDMTSubbandView{
            .data = std::span<const float>(m_view_time.data() + offset, count),
            .subband_idx = subband_idx,
            .ndt         = grid.ndt,
            .nsamps      = nsamps_v,
            .f_start     = grid.f_start,
            .f_end       = grid.f_end,
            .dt_grid     = std::span<const IndexType>(grid.dt_grid.data(),
                                                      grid.dt_grid.size()),
            .chan_begin  = grid.chan_begin,
            .chan_end    = grid.chan_end,
            .staggered   = grid.staggered,
        };
    }

    [[nodiscard]] SizeType current_level() const noexcept override {
        return m_current_level;
    }
    [[nodiscard]] SizeType total_levels() const noexcept {
        return m_plan->get_niters() + 1;
    }
    [[nodiscard]] SizeType num_subbands() const override {
        require_stepper();
        return m_plan->get_container().grids[m_current_level].size();
    }
    [[nodiscard]] bool is_finished() const noexcept override {
        return m_is_initialized && (m_current_level >= total_levels() - 1);
    }

    void finalize(Stream stream) override {
        require_stepper();
        if (!is_finished()) {
            advance_until_remaining(0, stream);
        }
        for (SizeType b = 0; b < m_nbeams; ++b) {
            step_inverse(m_state_in + (b * m_state_stride), m_ndms,
                         m_single_skip, m_nsamps_out,
                         m_dmt_target_ptr + (b * m_ndms * m_nsamps_out));
        }
        if (m_mode == FDMTMode::kValid) {
            // The block's history, taken at reset(): the caller's input
            // need not outlive reset().
            std::ranges::copy(m_step_overlap, m_overlap.begin());
        }
        m_is_initialized = false;
        m_view_valid     = false;
    }

    void reset_history() noexcept override {
        std::ranges::fill(m_overlap, 0.0F);
        std::ranges::fill(m_overlap_u8, uint8_t{0});
        std::ranges::fill(m_overlap_u16, uint16_t{0});
        m_overlap_head = 0;
        m_search_pos   = 0;
        m_eof_pos      = std::numeric_limits<uint64_t>::max();
        // Abandons any unfinished stepper block along with its stream.
        m_is_initialized = false;
        m_view_valid     = false;
    }

    [[nodiscard]] SizeType history_state_size() const noexcept override {
        return m_overlap_len == 0
                   ? 0
                   : detail::kFourierHistHeaderFloats + m_overlap.size();
    }
    void save_history(std::span<float> out) const override {
        check_previous_block_finished();
        check_history(out.size(), "save_history");
        if (out.empty()) {
            return;
        }
        detail::write_fourier_history_header(
            out.first(detail::kFourierHistHeaderFloats),
            detail::kFDMTFFTHistMagic, m_hist_hash, 0);
        auto payload = out.subspan(detail::kFourierHistHeaderFloats);
        if (m_kill.empty()) {
            std::ranges::copy(m_overlap, payload.begin());
            return;
        }
        for (SizeType b = 0; b < m_nbeams; ++b) {
            for (SizeType c = 0; c < m_nchans; ++c) {
                const SizeType off = ((b * m_nchans) + c) * m_overlap_len;
                if (m_kill[c] == 0) {
                    std::fill_n(payload.data() + off, m_overlap_len, 0.0F);
                } else {
                    std::copy_n(m_overlap.data() + off, m_overlap_len,
                                payload.data() + off);
                }
            }
        }
    }
    void load_history(std::span<const float> in) override {
        check_history(in.size(), "load_history");
        if (in.empty()) {
            m_is_initialized = false;
            m_view_valid     = false;
            return;
        }
        static_cast<void>(detail::check_fourier_history_header(
            in.first(detail::kFourierHistHeaderFloats),
            detail::kFDMTFFTHistMagic, m_hist_hash, 0, true, "FDMTFFT"));
        const auto payload = in.subspan(detail::kFourierHistHeaderFloats);
        std::ranges::copy(payload, m_overlap.begin());
        m_search_pos     = 0;
        m_is_initialized = false;
        m_view_valid     = false;
    }

    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        const SizeType elem =
            compact_overlap()
                ? (m_search_nbits <= 8 ? sizeof(uint8_t) : sizeof(uint16_t))
                : sizeof(float);
        return m_nchans * m_overlap_len * elem;
    }
    [[nodiscard]] detail::BeamScalars
    default_beam_scalars() const noexcept override {
        detail::BeamScalars sc{};
        sc.words[0] = 0;
        sc.words[1] = 0;
        sc.words[2] = std::numeric_limits<uint64_t>::max();
        return sc;
    }
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override {
        return m_hist_hash;
    }
    void validate_beam_scalars(const detail::BeamScalars& sc) const override {
        const uint64_t head_bound =
            static_cast<uint64_t>(std::max<SizeType>(m_overlap_len, 1));
        if (sc.words[0] >= head_bound) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::load_beam_state: invalid history head {} (overlap "
                "{})",
                sc.words[0], m_overlap_len));
        }
    }
    void import_beam_state(const void* src,
                           const detail::BeamScalars& sc,
                           Stream /*s*/) override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            if (compact_overlap()) {
                if (m_search_nbits <= 8) {
                    std::memcpy(m_overlap_u8.data(), src, bytes);
                } else {
                    std::memcpy(m_overlap_u16.data(), src, bytes);
                }
            } else {
                std::memcpy(m_overlap.data(), src, bytes);
                if (const auto h = static_cast<SizeType>(sc.words[0]); h != 0) {
                    if (h >= m_overlap_len) {
                        throw std::invalid_argument(
                            "FDMTFFT: beam state has an invalid history head");
                    }
                    for (SizeType c = 0; c < m_nchans; ++c) {
                        float* p = m_overlap.data() + (c * m_overlap_len);
                        std::rotate(p, p + h, p + m_overlap_len);
                    }
                }
            }
        }
        m_overlap_head = compact_overlap() ? static_cast<SizeType>(sc.words[0])
                                           : SizeType{0};
        m_search_pos   = sc.words[1];
        m_eof_pos      = sc.words[2];
        m_is_initialized = false;
        m_view_valid     = false;
    }
    void export_beam_state(void* dst,
                           detail::BeamScalars& sc,
                           Stream /*s*/) const override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            if (compact_overlap()) {
                if (m_search_nbits <= 8) {
                    std::memcpy(dst, m_overlap_u8.data(), bytes);
                } else {
                    std::memcpy(dst, m_overlap_u16.data(), bytes);
                }
            } else {
                std::memcpy(dst, m_overlap.data(), bytes);
            }
        }
        sc          = {};
        sc.words[0] = static_cast<uint64_t>(m_overlap_head);
        sc.words[1] = m_search_pos;
        sc.words[2] = m_eof_pos;
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return Backend::kCPU;
    }

private:
    // Per-thread scratch. The tile buffers are split-layout rows of kTileFl
    // floats.
    struct Workspace {
        FFTVector<float> time;        // one real row (longest transform)
        FFTVector<ComplexType> cplx;  // one complex row (widest spectrum)
        FFTVector<ComplexType> batch; // kFwdBatch complex rows (execute)
        FFTVector<float> q;           // phasors, (max_s + 1) tiles
        FFTVector<float> w0;          // level-0 windows, (dt0_max + 1) tiles
        FFTVector<float> buf_a;       // upper tree state, m_upper_max tiles
        FFTVector<float> buf_b;       // upper tree state, m_upper_max tiles
        FFTVector<float> s0;          // group-local state, m_slice_max tiles
        FFTVector<float> s1;          // group-local state, m_slice_max tiles
    };

    SizeType m_nchans;
    SizeType m_nsamps;
    SizeType m_nbeams;
    int m_nthreads;
    int m_tree_threads;
    bool m_use_box_smearing;
    std::vector<float> m_box_wf; // level-0 box-mean weights by |dt|
    // chan_dm plans: the distinct level-0 windows, which
    // Level0Node::shift indexes (empty: shift = |dt|).
    std::vector<plans::FDMTLevel0Box> m_l0_win;
    FDMTMode m_mode;
    bool m_frac;                 // exact merge delays
    std::vector<uint8_t> m_kill; // per channel, 1 = keep (empty: all)
    SizeType m_max_segment;      // transform length cap (0: none)
    SizeType m_max_dm_batch{0};  // DM batch cap (0: all DMs at once)
    SizeType m_dm_batch{1};      // active DM batch width
    bool m_search;               // allocate the search rows up front
    SizeType m_search_nbits{32}; // packed bit depth for fused boxcar search
    float m_search_mean{0.0F};   // mean subtracted from packed search codes
    uint64_t m_eof_pos{std::numeric_limits<uint64_t>::max()};
    // Samples per row that are data (execute_tail()); later ones read zero.
    SizeType m_valid_nsamps{std::numeric_limits<SizeType>::max()};

    const plans::FDMTPlan* m_plan; // owned by the FDMTFFT facade
    fdmt_fft::Geometry m_geom;     // single-transform geometry
    SizeType m_q_max{};            // largest integer shift in the Q table
    // Fractional delays: MergeOp::delay is an op id into these.
    std::vector<double> m_frac_s;          // exact shift per merge op
    std::vector<std::uint64_t> m_frac_inc; // -s / N in 2^-64 turns
    std::vector<ComplexType> m_frac_w16;   // W^(16 * s) per merge op
    SizeType m_ndms{};
    SizeType m_max_s{};
    SizeType m_dt0_max{};
    SizeType m_max_coords{};
    SizeType m_overlap_len{};
    uint64_t m_hist_hash{0};
    SizeType m_nsamps_out{};
    uint64_t m_search_pos{};          // execute_search(): stream position
    std::vector<float> m_search_rows; // execute_search(): one segment
    // Single-transform geometry (the plan's FFT length): the window is the
    // mode's window, output sample o is transform sample m_single_skip + o.
    SizeType m_single_skip{};

    // Segments of execute(). The virtual input of a beam and channel is
    // v = [zeros(m_seg_zeros) | overlap (valid) | block | zeros...]; segment
    // j transforms v[j * m_seg_hop, j * m_seg_hop + N) and yields output
    // samples [j * m_seg_hop, (j + 1) * m_seg_hop) from transform sample
    // m_seg_skip on (m_seg_skip - m_seg_zeros == m_single_skip). One segment
    // is the single-transform case.
    SizeType m_nseg{1};
    SizeType m_seg_hop{};
    SizeType m_seg_skip{};
    SizeType m_seg_zeros{};
    std::unique_ptr<Geometry> m_geo; // execute()'s transform length

    std::vector<Level0Node> m_level0;
    std::vector<LevelOps> m_levels; // index 1..niters (global node indices)
    // Depth-first lower tree: levels 1..m_fuse run one level-m_fuse subband
    // (a group of 2^m_fuse channels) at a time. m_groups[g][l - 1] holds the
    // ops of level l for group g with group-local node indices (levels
    // < m_fuse) or global ones (level m_fuse, and level-0 nodes at l = 1).
    SizeType m_fuse{1};
    SizeType m_slice_max{1};
    SizeType m_upper_max{1};
    std::vector<std::vector<LevelOps>> m_groups;
    FFTVector<float> m_r_table; // W^(s * j), (max_s + 1) tiles
    // Tile-major split layout [n_tiles][nchans][kTileFl]: one tile's input
    // is a single stream.
    FFTVector<float> m_spectra;
    // Interleaved DM rows [dm_batch][bins_stride], the inverse FFT's input.
    FFTVector<ComplexType> m_out_spec;
    std::vector<float> m_overlap;
    std::vector<uint8_t> m_overlap_u8;
    std::vector<uint16_t> m_overlap_u16;
    SizeType m_overlap_head{0};
    std::vector<float> m_unpacked; // time-major input, channel-major
    std::vector<Workspace> m_ws;
    /// Working buffers a deferred construction sized for allocate().
    planned::HostPlan m_deferred;
    bool m_allocated{false};

    // Stepper state (lazy), at the plan's FFT length.
    std::unique_ptr<Geometry> m_step_geo;
    FFTVector<ComplexType> m_step_spectra; // [nchans][bins_stride]
    SizeType m_state_stride{};
    std::vector<ComplexType> m_state_a;
    std::vector<ComplexType> m_state_b;
    mutable std::vector<float> m_view_time;
    // The overlap history after the stepper's block (valid mode), computed
    // at reset() and committed by finalize().
    std::vector<float> m_step_overlap;
    float* m_dmt_target_ptr{nullptr};
    ComplexType* m_state_in{nullptr};
    ComplexType* m_state_out{nullptr};
    SizeType m_current_level{0};
    bool m_is_initialized{false};
    mutable bool m_view_valid{false};

    void initialize() {
        const auto& plan_c = m_plan->get_container();
        m_ndms             = m_plan->get_dmt_ndms();
        m_dm_batch         = (m_max_dm_batch > 0 && m_max_dm_batch < m_ndms)
                                 ? m_max_dm_batch
                                 : m_ndms;
        m_max_s            = m_plan->get_max_shift();
        m_dt0_max          = plan_c.state_shape[0].dt_max;
        // Level-0 box-mean weights w(s + 1) * 2^-b by |dt| = s, the FDMT's
        // own (fdmt_box_weights.hpp), so both transforms agree.
        {
            const auto weights = m_plan->get_box_weights();
            const float unit   = std::ldexp(
                1.0F, -static_cast<int>(m_plan->get_box_fraction_bits()));
            m_box_wf.resize(weights.size());
            for (SizeType i = 0; i < weights.size(); ++i) {
                m_box_wf[i] = static_cast<float>(weights[i]) * unit;
            }
        }
        m_geom        = fdmt_fft::make_geometry(*m_plan, m_mode, m_frac,
                                                m_use_box_smearing);
        m_overlap_len = m_geom.overlap;
        m_hist_hash   = detail::fdmt_fft_history_hash(
            *m_plan, m_nbeams, m_use_box_smearing, m_frac, m_geom.overlap,
            m_geom.guard, m_geom.latency);
        m_nsamps_out  = m_plan->get_dmt_nsamps();
        m_single_skip = m_geom.skip;
        if (m_mode == FDMTMode::kValid && m_nsamps_out != m_nsamps) {
            throw std::logic_error("FDMTFFT: valid mode expects nsamps output");
        }
        if (m_single_skip + m_nsamps_out > m_geom.n_fft) {
            throw std::logic_error("FDMTFFT: output exceeds the FFT length");
        }

        build_tree_ops();
        // Merges read the Q table only with integer delays; the level-0
        // windows always do.
        m_q_max = m_frac ? m_dt0_max : m_max_s;
        choose_segment();
        logging::debug("FDMTFFT cpu: transform length {} x {} segment(s) "
                       "(single {}), tree group level {}, fractional {}",
                       m_seg_len, m_nseg, m_geom.n_fft, m_fuse, m_frac);
        // Deferred: sizes only; allocate() builds the twiddles, the plans
        // and the tables.
        m_geo = std::make_unique<Geometry>(m_seg_len, !m_deferred.deferring());
        const auto& g = *m_geo;
        m_deferred.assign(m_r_table, (m_q_max + 1) * kTileFl, 0.0F);
        if (m_frac) {
            m_deferred.assign(m_frac_inc, m_frac_s.size(), std::uint64_t{0});
            m_deferred.assign(m_frac_w16, m_frac_s.size(), ComplexType{});
        }
        if (!m_deferred.deferring()) {
            fill_tables();
        }
        m_deferred.assign(m_spectra, g.n_tiles * m_nchans * kTileFl, 0.0F);
        m_deferred.assign(m_out_spec, m_dm_batch * g.bins_stride,
                          ComplexType{});
        if (m_mode == FDMTMode::kValid) {
            const SizeType ov_elems = m_nbeams * m_nchans * m_overlap_len;
            if (m_search && m_search_nbits <= 8) {
                m_deferred.assign(m_overlap_u8, ov_elems, uint8_t{0});
            } else if (m_search && m_search_nbits == 16) {
                m_deferred.assign(m_overlap_u16, ov_elems, uint16_t{0});
            } else {
                m_deferred.assign(m_overlap, ov_elems, 0.0F);
            }
        }
        if (m_search && m_mode == FDMTMode::kValid) {
            // One segment of DM-batch rows for execute_search(); counted by
            // memory_usage() from construction (the boxcar's budget).
            m_deferred.assign(m_search_rows, m_dm_batch * m_seg_hop, 0.0F);
        }

        // Pad bins [n_bins, bins_stride) of the per-thread rows are never
        // written by FFTW and stay zero; tiles read them harmlessly.
        m_ws.resize(static_cast<SizeType>(m_nthreads));
        for (SizeType ti = 0; ti < m_ws.size(); ++ti) {
            auto& ws = m_ws[ti];
            m_deferred.assign(ws.time, utils::fft_row_stride<float>(g.n_fft),
                              0.0F);
            m_deferred.assign(ws.cplx, g.bins_stride, ComplexType{});
            m_deferred.assign(ws.batch, kFwdBatch * g.bins_stride,
                              ComplexType{});
            if (static_cast<int>(ti) < m_tree_threads) {
                m_deferred.assign(ws.q, (m_q_max + 1) * kTileFl, 0.0F);
                m_deferred.assign(
                    ws.w0,
                    (m_l0_win.empty() ? m_dt0_max + 1 : m_l0_win.size()) *
                        kTileFl,
                    0.0F);
                m_deferred.assign(ws.buf_a, m_upper_max * kTileFl, 0.0F);
                m_deferred.assign(ws.buf_b, m_upper_max * kTileFl, 0.0F);
                m_deferred.assign(ws.s0, m_slice_max * kTileFl, 0.0F);
                m_deferred.assign(ws.s1, m_slice_max * kTileFl, 0.0F);
            }
        }
        if (!m_deferred.deferring()) {
            parallel_first_touch();
        }
    }

    void parallel_first_touch() {
        if (m_nthreads <= 1) {
            return;
        }
        if (!m_spectra.empty()) {
            const auto n = static_cast<std::int64_t>(m_spectra.size());
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
            for (std::int64_t i = 0; i < n; i += 1024) {
                m_spectra[static_cast<SizeType>(i)] = 0.0F;
            }
        }
        if (!m_out_spec.empty()) {
            const auto n = static_cast<std::int64_t>(m_out_spec.size());
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
            for (std::int64_t i = 0; i < n; i += 512) {
                m_out_spec[static_cast<SizeType>(i)] = ComplexType{};
            }
        }
        if (!m_overlap.empty()) {
            const auto n = static_cast<std::int64_t>(m_overlap.size());
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
            for (std::int64_t i = 0; i < n; i += 1024) {
                m_overlap[static_cast<SizeType>(i)] = 0.0F;
            }
        } else if (!m_overlap_u8.empty()) {
            const auto n = static_cast<std::int64_t>(m_overlap_u8.size());
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
            for (std::int64_t i = 0; i < n; i += 4096) {
                m_overlap_u8[static_cast<SizeType>(i)] = 0;
            }
        } else if (!m_overlap_u16.empty()) {
            const auto n = static_cast<std::int64_t>(m_overlap_u16.size());
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
            for (std::int64_t i = 0; i < n; i += 2048) {
                m_overlap_u16[static_cast<SizeType>(i)] = 0;
            }
        }
    }

    SizeType m_seg_len{};

    // The phasor tables of execute()'s transform length (built geometry).
    void fill_tables() {
        const auto& g = *m_geo;
        for (SizeType s = 0; s <= m_q_max; ++s) {
            float* r = &m_r_table[s * kTileFl];
            for (SizeType j = 0; j < static_cast<SizeType>(kTile); ++j) {
                const auto w = g.twiddle[(s * j) % g.n_fft];
                r[j]         = w.real();
                r[kTile + j] = w.imag();
            }
        }
        // Per merge: exact wrapping 2^-64-turn increment and 16-bin step.
        const double inv_n = 1.0 / static_cast<double>(g.n_fft);
        for (SizeType op = 0; op < m_frac_inc.size(); ++op) {
            m_frac_inc[op]   = phase_inc_u64(m_frac_s[op], g.n_fft);
            const double a16 = -2.0 * std::numbers::pi *
                               simd::wrap_turns(m_frac_s[op] * 16.0 * inv_n);
            m_frac_w16[op]   = ComplexType(static_cast<float>(std::cos(a16)),
                                           static_cast<float>(std::sin(a16)));
        }
    }

    // Picks execute()'s transform length (fdmt_fft::choose_segments(), the
    // rule every engine shares).
    void choose_segment() {
        SizeType nodes = m_level0.size();
        for (const auto& l : m_levels) {
            nodes += l.sum.size() + l.copy.size();
        }
        const auto seg =
            fdmt_fft::choose_segments(m_geom, m_mode, m_nsamps_out, nodes,
                                      m_nchans, m_ndms, m_max_segment);
        m_seg_len   = seg.n_fft;
        m_nseg      = seg.nseg;
        m_seg_hop   = seg.hop;
        m_seg_skip  = seg.skip;
        m_seg_zeros = seg.zeros;
    }

    void build_tree_ops() {
        const auto& plan_c = m_plan->get_container();
        const auto niters  = m_plan->get_niters();
        m_level0.assign(plan_c.state_shape[0].ncoords, Level0Node{});
        for (SizeType c = 0; c < plan_c.grids[0].size(); ++c) {
            const auto& g = plan_c.grids[0][c];
            for (SizeType i = 0; i < g.ndt; ++i) {
                const auto s = static_cast<SizeType>(std::abs(g.dt_grid[i]));
                m_level0[g.coord_offset + i] = {to_u32(c), to_u32(s)};
            }
        }
        {
            // chan_dm plan: nodes index the distinct windows.
            auto wins = fdmt_fft::level0_windows(plan_c, m_use_box_smearing);
            m_l0_win  = std::move(wins.win);
            for (SizeType i = 0; i < wins.node_win.size(); ++i) {
                m_level0[i].shift = wins.node_win[i];
            }
        }
        m_levels.assign(niters + 1, LevelOps{});
        m_frac_s.clear();
        const auto frac =
            m_frac ? fdmt_fft::fractional_delays(*m_plan, m_use_box_smearing)
                   : fdmt_fft::FractionalDelays{};
        for (SizeType l = 1; l <= niters; ++l) {
            auto& ops        = m_levels[l];
            const auto& sums = plan_c.coordinates_sum[l];
            for (SizeType i = 0; i < sums.size(); ++i) {
                const auto& c = sums[i];
                // With fractional delays `delay` is the op id into m_frac_s.
                const auto delay = m_frac ? m_frac_s.size() : c.delay;
                if (m_frac) {
                    m_frac_s.push_back(frac.shift[l][i]);
                }
                ops.sum.push_back({
                    .cur   = to_u32(index_of(c.buf_offset, c.nsamps)),
                    .tail  = to_u32(index_of(c.tail_buf_offset, c.tail_nsamps)),
                    .head  = to_u32(index_of(c.head_buf_offset, c.head_nsamps)),
                    .delay = to_u32(delay),
                });
            }
            for (const auto& c : plan_c.coordinates_copy[l]) {
                ops.copy.push_back({
                    .cur  = to_u32(index_of(c.buf_offset, c.nsamps)),
                    .tail = to_u32(index_of(c.tail_buf_offset, c.tail_nsamps)),
                });
            }
        }
        if (plan_c.state_shape[niters].ncoords != m_ndms) {
            throw std::logic_error("FDMTFFT: root coordinates != DM trials");
        }
        m_max_coords = 0;
        for (SizeType l = 0; l <= niters; ++l) {
            m_max_coords =
                std::max(m_max_coords, plan_c.state_shape[l].ncoords);
        }
        build_groups();
    }

    // First node index of level-l subband `sub` (or the level's node count
    // past the last subband).
    [[nodiscard]] SizeType node_base(SizeType l, SizeType sub) const {
        const auto& plan_c = m_plan->get_container();
        const auto& grids  = plan_c.grids[l];
        return sub < grids.size() ? grids[sub].coord_offset
                                  : plan_c.state_shape[l].ncoords;
    }

    // Largest group slice of levels 1..f-1 when grouping at level f.
    [[nodiscard]] SizeType slice_for(SizeType f) const {
        const auto& shapes = m_plan->get_container().state_shape;
        SizeType worst     = 0;
        for (SizeType g = 0; g < shapes[f].nchans; ++g) {
            for (SizeType l = 1; l < f; ++l) {
                const auto [lo, hi] =
                    detail::fdmt_group_coords(m_plan->get_container(), f, g, l);
                worst = std::max(worst, hi - lo);
            }
        }
        return worst;
    }

    void build_groups() {
        const auto& plan_c = m_plan->get_container();
        const auto niters  = m_plan->get_niters();
        // Group level: the one that minimises the tile-wide (upper) buffers
        // while the group slices stay L1-sized.
        SizeType best_f     = 1;
        SizeType best_upper = std::numeric_limits<SizeType>::max();
        // Staggered subbands cross groups: group below the lowest of them.
        // Level 1 is always allowed: at the group level and at level 0 nodes
        // are global, so a staggered merge of two channels needs no group.
        const SizeType deepest =
            std::max<SizeType>(1, m_plan->get_max_fuse_levels());
        // Keep L2-resident slices (<= kMaxSlice) when upper state is already
        // modest; for huge high-DM plans where upper >> kMaxSlice, search all
        // legal fuse depths to minimise total per-thread scratch (upper + sl).
        SizeType best_cost = std::numeric_limits<SizeType>::max();
        for (SizeType f = 1; f <= deepest; ++f) {
            const SizeType sl = f > 1 ? slice_for(f) : SizeType{1};
            // Prefer slice <= kMaxSlice unless upper is much larger (> 8192).
            if (f > 1 && sl > kMaxSlice && best_upper <= 8192) {
                break;
            }
            SizeType upper = 0;
            for (SizeType l = f; l <= niters; ++l) {
                upper = std::max(upper, plan_c.state_shape[l].ncoords);
            }
            const SizeType cost = upper + sl;
            if (cost < best_cost) {
                best_cost  = cost;
                best_upper = upper;
                best_f     = f;
            }
        }
        m_fuse      = best_f;
        m_upper_max = std::max<SizeType>(best_upper, 1);
        m_slice_max = std::max<SizeType>(slice_for(m_fuse), 1);

        const auto ngroups = plan_c.state_shape[m_fuse].nchans;
        m_groups.assign(ngroups, std::vector<LevelOps>(m_fuse));
        for (SizeType l = 1; l <= m_fuse; ++l) {
            const auto& grids = plan_c.grids[l];
            // Owning group of each level-l node.
            std::vector<std::uint32_t> group_of(plan_c.state_shape[l].ncoords);
            for (SizeType g = 0; g < ngroups; ++g) {
                const auto [first, last] =
                    detail::fdmt_group_subbands(plan_c, m_fuse, g, l);
                for (SizeType sub = first; sub < last; ++sub) {
                    for (SizeType i = 0; i < grids[sub].ndt; ++i) {
                        group_of[grids[sub].coord_offset + i] = to_u32(g);
                    }
                }
            }
            const auto local = [&](SizeType level, SizeType node,
                                   SizeType g) -> std::uint32_t {
                if (level == 0 || level == m_fuse) {
                    return to_u32(node); // level-0 node / global level-F node
                }
                const auto lo = node_base(
                    level, detail::fdmt_group_subbands(plan_c, m_fuse, g, level)
                               .first);
                if (node < lo || node - lo >= m_slice_max) {
                    throw std::logic_error("FDMTFFT: node outside its group");
                }
                return to_u32(node - lo);
            };
            for (const auto& op : m_levels[l].sum) {
                const auto g = group_of[op.cur];
                m_groups[g][l - 1].sum.push_back({
                    .cur   = local(l, op.cur, g),
                    .tail  = local(l - 1, op.tail, g),
                    .head  = local(l - 1, op.head, g),
                    .delay = op.delay,
                });
            }
            for (const auto& op : m_levels[l].copy) {
                const auto g = group_of[op.cur];
                m_groups[g][l - 1].copy.push_back({
                    .cur  = local(l, op.cur, g),
                    .tail = local(l - 1, op.tail, g),
                });
            }
        }
    }

    static SizeType index_of(SizeType buf_offset, SizeType nsamps) {
        assert(nsamps != 0 && "FDMTFFT: nsamps must be non-zero");
        return buf_offset / nsamps;
    }

    void check_buffers(SizeType in_size,
                       std::span<float> dmt,
                       std::string_view what) const {
        const auto total_in  = m_nbeams * m_nchans * m_nsamps;
        const auto total_out = m_nbeams * m_ndms * m_nsamps_out;
        if (in_size != total_in) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::{}: expected waterfall size {}, got {}",
                            what, total_in, in_size));
        }
        if (dmt.size() < total_out) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::{}: dmt buffer size {} must be >= {}",
                            what, dmt.size(), total_out));
        }
    }

    static void check_nbits(SizeType nbits, std::string_view what) {
        if (nbits != 1 && nbits != 2 && nbits != 4 && nbits != 8 &&
            nbits != 16) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::{}: nbits must be 1, 2, 4, 8 or 16, got {}", what,
                nbits));
        }
    }

    void check_history(SizeType size, std::string_view what) const {
        if (size != history_state_size()) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::{}: expected {} floats, got {}", what,
                            history_state_size(), size));
        }
    }

    [[nodiscard]] Source float_source(std::span<const float> wf) const {
        return {.f = wf.data(), .nsamps = m_nsamps, .n_valid = m_valid_nsamps};
    }

    [[nodiscard]] Source packed_source(std::span<const uint8_t> packed,
                                       SizeType nbits,
                                       std::string_view what) const {
        check_nbits(nbits, what);
        const auto row_bytes =
            bit_pack_utils::packed_row_bytes(m_nsamps, nbits);
        if (packed.size() != m_nbeams * m_nchans * row_bytes) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::{}: expected {} packed bytes, got {}", what,
                m_nbeams * m_nchans * row_bytes, packed.size()));
        }
        return {.p         = packed.data(),
                .row_bytes = row_bytes,
                .nbits     = nbits,
                .nsamps    = m_nsamps,
                .n_valid   = m_valid_nsamps};
    }

    [[nodiscard]] bool killed(SizeType c) const noexcept {
        return !m_kill.empty() && m_kill[c] == 0;
    }

    void
    run_beam(SizeType b, const Source& src, SizeType src_beam, float* out) {
        for (SizeType seg = 0; seg < m_nseg; ++seg) {
            forward(src, b, seg, src_beam);
            for (SizeType dm0 = 0; dm0 < m_ndms; dm0 += m_dm_batch) {
                const SizeType nd = std::min(m_dm_batch, m_ndms - dm0);
                run_tiles(dm0, nd);
                inverse(out, seg, dm0, nd);
            }
        }
        if (m_mode == FDMTMode::kValid) {
            update_overlap(src, b, src_beam);
        }
    }

    void run(const Source& src, std::span<float> dmt) {
        for (SizeType b = 0; b < m_nbeams; ++b) {
            run_beam(b, src, b, dmt.data() + (b * m_ndms * m_nsamps_out));
        }
    }

    void start_stepper(const Source& src, std::span<float> dmt) {
        ensure_stepper_state();
        m_dmt_target_ptr = dmt.data();
        m_current_level  = 0;
        m_state_in       = m_state_a.data();
        m_state_out      = m_state_b.data();
        m_view_valid     = false;

        // Every beam is transformed (same as the CPU FDMT). Views still expose
        // beam 0 only.
        for (SizeType b = 0; b < m_nbeams; ++b) {
            step_forward(src, b);
            step_level0(m_state_in + (b * m_state_stride));
        }
        if (m_mode == FDMTMode::kValid) {
            // The forward transforms above read the old history; the new
            // one is copied out of the block now, so finalize() does not
            // read the caller's buffer again.
            std::ranges::copy(m_overlap, m_step_overlap.begin());
            for (SizeType b = 0; b < m_nbeams; ++b) {
                advance_overlap(src, b, m_step_overlap);
            }
        }
        m_is_initialized = true;
    }

    // mode='valid' keeps one block's history across calls: a stepper run
    // that was reset() but not finalize()d would lose it.
    void check_previous_block_finished() const {
        if (m_mode == FDMTMode::kValid && m_is_initialized) {
            throw std::logic_error(fmt::format(
                "FDMTFFT: the previous block's stepper run stopped at level "
                "{} of {}. In mode='valid' every block must be finalized "
                "before the next reset()/execute(), or its cross-block "
                "history is lost. Call finalize(), or reset_history() to "
                "abandon the stream.",
                m_current_level, total_levels() - 1));
        }
    }

    [[nodiscard]] Workspace& ws() {
        return m_ws[static_cast<SizeType>(omp_get_thread_num())];
    }
    [[nodiscard]] const Workspace& ws() const {
        return m_ws[static_cast<SizeType>(omp_get_thread_num())];
    }

    [[nodiscard]] bool compact_overlap() const noexcept {
        return m_search && m_search_nbits < 32;
    }

    [[nodiscard]] const float* overlap_row(SizeType beam, SizeType c) const {
        return m_overlap.data() + (((beam * m_nchans) + c) * m_overlap_len);
    }

    template <typename Elem>
    void read_compact_overlap_typed(const Elem* __restrict__ h,
                                    SizeType k0,
                                    SizeType len,
                                    float* __restrict__ dst) const noexcept {
        const SizeType lov = m_overlap_len;
        const float bias   = m_search_mean;
        const auto base_t  = static_cast<std::int64_t>(m_search_pos) -
                             static_cast<std::int64_t>(lov) +
                             static_cast<std::int64_t>(k0);
        const auto slen    = static_cast<std::int64_t>(len);
        const auto lo_s    = std::clamp<std::int64_t>(-base_t, 0, slen);
        const auto eof_s =
            m_eof_pos >= static_cast<uint64_t>(
                             std::numeric_limits<std::int64_t>::max())
                ? slen
                : std::clamp<std::int64_t>(
                      static_cast<std::int64_t>(m_eof_pos) - base_t, lo_s,
                      slen);
        const auto lo = static_cast<SizeType>(lo_s);
        const auto hi = static_cast<SizeType>(eof_s);
        if (lo > 0) {
            std::fill_n(dst, lo, 0.0F);
        }
        if (hi < len) {
            std::fill_n(dst + hi, len - hi, 0.0F);
        }
        if (lo < hi) {
            const SizeType count = hi - lo;
            const SizeType p     = (m_overlap_head + k0 + lo) % lov;
            const SizeType n1    = std::min(count, lov - p);
            float* out1          = dst + lo;
            const Elem* in1      = h + p;
#pragma omp simd
            for (SizeType i = 0; i < n1; ++i) {
                out1[i] = static_cast<float>(in1[i]) - bias;
            }
            const SizeType n2 = count - n1;
            if (n2 > 0) {
                float* out2 = out1 + n1;
#pragma omp simd
                for (SizeType i = 0; i < n2; ++i) {
                    out2[i] = static_cast<float>(h[i]) - bias;
                }
            }
        }
    }

    void read_compact_overlap(SizeType src_row,
                              SizeType k0,
                              SizeType len,
                              float* __restrict__ dst) const noexcept {
        const SizeType off = src_row * m_overlap_len;
        if (m_search_nbits <= 8) {
            read_compact_overlap_typed(m_overlap_u8.data() + off, k0, len, dst);
        } else {
            read_compact_overlap_typed(m_overlap_u16.data() + off, k0, len,
                                       dst);
        }
    }

    // Transform input of segment `seg` of one channel: the samples
    // [seg * hop, seg * hop + N) of v = [zeros(z) | overlap | block | 0...].
    void fill_segment(float* row,
                      const Source& src,
                      SizeType src_row,
                      const float* ov,
                      SizeType seg) const {
        const auto n   = m_geo->n_fft;
        const auto lov = (m_mode == FDMTMode::kValid) ? m_overlap_len : 0;
        const auto z   = m_seg_zeros;
        const auto p0  = seg * m_seg_hop;
        if (killed(src_row % m_nchans)) {
            std::fill_n(row, n, 0.0F);
            return;
        }
        // Only zero the regions outside [z, z + lov + nsamps) instead of
        // double-writing the entire row before copying overlap + block.
        const auto data_lo = std::clamp(z, p0, p0 + n) - p0;
        const auto data_hi = std::clamp(z + lov + m_nsamps, p0, p0 + n) - p0;
        if (data_lo > 0) {
            std::fill_n(row, data_lo, 0.0F);
        }
        if (data_hi < n) {
            std::fill_n(row + data_hi, n - data_hi, 0.0F);
        }
        if (lov > 0) {
            const auto lo = std::max(z, p0);
            const auto hi = std::min(z + lov, p0 + n);
            if (lo < hi) {
                if (compact_overlap()) {
                    read_compact_overlap(src_row, lo - z, hi - lo,
                                         row + (lo - p0));
                } else {
                    std::copy_n(ov + (lo - z), hi - lo, row + (lo - p0));
                }
            }
        }
        // Block samples v[z + lov, z + lov + nsamps).
        const auto begin = z + lov;
        const auto lo    = std::max(begin, p0);
        const auto hi    = std::min(begin + m_nsamps, p0 + n);
        if (lo < hi) {
            copy_samples(src, src_row, lo - begin, hi - lo, row + (lo - p0));
        }
    }

    // Channel rows of one beam and segment -> m_spectra. kFwdBatch
    // consecutive channels per task, so each tile receives one contiguous
    // run of kFwdBatch * kTile bins.
    void forward(const Source& src,
                 SizeType beam,
                 SizeType seg,
                 SizeType src_beam = SIZE_MAX) {
        const SizeType sb = src_beam == SIZE_MAX ? beam : src_beam;
        const auto& g     = *m_geo;
        const auto nblocks =
            static_cast<std::int64_t>((m_nchans + kFwdBatch - 1) / kFwdBatch);
#pragma omp parallel num_threads(m_nthreads)
        {
#pragma omp for schedule(static) nowait
            for (std::int64_t bi = 0; bi < nblocks; ++bi) {
                auto& w       = ws();
                const auto c0 = static_cast<SizeType>(bi) * kFwdBatch;
                const auto nc = std::min(kFwdBatch, m_nchans - c0);
                for (SizeType i = 0; i < nc; ++i) {
                    const auto c = c0 + i;
                    fill_segment(w.time.data(), src, (sb * m_nchans) + c,
                                 (m_overlap_len > 0 && !compact_overlap())
                                     ? overlap_row(beam, c)
                                     : nullptr,
                                 seg);
                    g.r2c->r2c(w.time.data(),
                               w.batch.data() + (i * g.bins_stride));
                }
                float* dst    = m_spectra.data() + (c0 * kTileFl);
                const bool nt = m_spectra.size() * sizeof(float) >
                                fft_cpu::kStreamStoreBytes;
                for (SizeType t = 0; t < g.n_tiles; ++t) {
                    float* d = dst + (t * m_nchans * kTileFl);
                    for (SizeType i = 0; i < nc; ++i) {
                        fft_cpu::stream_split<kTile>(
                            d + (i * kTileFl),
                            w.batch.data() + (i * g.bins_stride) + (t * kTile),
                            nt);
                    }
                }
            }
            fft_cpu::stream_fence();
        }
    }

    template <typename T>
    void write_compact_span(const Source& src,
                            SizeType src_row,
                            SizeType s0,
                            SizeType len,
                            T* dst) const noexcept {
        if (len == 0) {
            return;
        }
        const SizeType n_val = std::min(src.nsamps, src.n_valid);
        const SizeType keep  = s0 < n_val ? std::min(len, n_val - s0) : 0;
        if (keep < len) {
            std::fill_n(dst + keep, len - keep, T{0});
        }
        if (keep == 0 || src.p == nullptr) {
            std::fill_n(dst, keep, T{0});
            return;
        }
        const uint8_t* r = src.p + (src_row * src.row_bytes);
        if constexpr (sizeof(T) == 2) {
            std::memcpy(dst, r + (s0 * 2), keep * sizeof(uint16_t));
        } else {
            switch (src.nbits) {
            case 1:
                for (SizeType i = 0; i < keep; ++i) {
                    dst[i] = static_cast<uint8_t>(
                        bit_pack_utils::read_packed_sample<1>(r, s0 + i));
                }
                break;
            case 2:
                for (SizeType i = 0; i < keep; ++i) {
                    dst[i] = static_cast<uint8_t>(
                        bit_pack_utils::read_packed_sample<2>(r, s0 + i));
                }
                break;
            case 4:
                for (SizeType i = 0; i < keep; ++i) {
                    dst[i] = static_cast<uint8_t>(
                        bit_pack_utils::read_packed_sample<4>(r, s0 + i));
                }
                break;
            case 8:
                std::memcpy(dst, r + s0, keep);
                break;
            default:
                std::abort();
            }
        }
    }

    void update_overlap(const Source& src,
                        SizeType beam,
                        SizeType src_beam = SIZE_MAX) {
        const SizeType sb = src_beam == SIZE_MAX ? beam : src_beam;
        if (m_overlap_len == 0) {
            return;
        }
        if (!compact_overlap()) {
            advance_overlap(src, beam, m_overlap, sb);
            return;
        }
        const SizeType lov     = m_overlap_len;
        const SizeType count   = std::min(m_nsamps, lov);
        const SizeType src_off = m_nsamps >= lov ? (m_nsamps - lov) : 0;
        const SizeType wstart  = m_nsamps >= lov ? 0 : m_overlap_head;
        const SizeType n1      = std::min(count, lov - wstart);
        const SizeType n2      = count - n1;
        const auto nchans      = static_cast<std::int64_t>(m_nchans);
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t ci = 0; ci < nchans; ++ci) {
            const auto c       = static_cast<SizeType>(ci);
            const auto src_row = (sb * m_nchans) + c;
            const auto off     = ((beam * m_nchans) + c) * lov;
            if (m_search_nbits <= 8) {
                uint8_t* h = m_overlap_u8.data() + off;
                write_compact_span(src, src_row, src_off, n1, h + wstart);
                write_compact_span(src, src_row, src_off + n1, n2, h);
            } else {
                uint16_t* h = m_overlap_u16.data() + off;
                write_compact_span(src, src_row, src_off, n1, h + wstart);
                write_compact_span(src, src_row, src_off + n1, n2, h);
            }
        }
    }

    // Shifts one beam's block into `overlap` (m_overlap's layout).
    void advance_overlap(const Source& src,
                         SizeType beam,
                         std::vector<float>& overlap,
                         SizeType src_beam = SIZE_MAX) const {
        const SizeType sb = src_beam == SIZE_MAX ? beam : src_beam;
        if (m_overlap_len == 0) {
            return;
        }
        const auto nchans = static_cast<std::int64_t>(m_nchans);
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t ci = 0; ci < nchans; ++ci) {
            const auto c = static_cast<SizeType>(ci);
            float* ov    = &overlap[((beam * m_nchans) + c) * m_overlap_len];
            advance_overlap_window(src, (sb * m_nchans) + c, ov, m_overlap_len);
        }
    }

    // Phasor tiles W^(s * (k0 + j)) for s <= max_s and the level-0 windows
    // (box sums of them when smearing), scaled by 1/N.
    void build_tile_tables(Workspace& w, SizeType k0) const {
        const auto& g   = *m_geo;
        float* q        = w.q.data();
        SizeType m      = 0; // s * k0 mod N
        const auto step = k0 % g.n_fft;
        for (SizeType s = 0; s <= m_q_max; ++s) {
            cscale<kTile>(q + (s * kTileFl), g.twiddle[m],
                          &m_r_table[s * kTileFl]);
            m += step;
            if (m >= g.n_fft) {
                m -= g.n_fft;
            }
        }
        const float norm = 1.0F / static_cast<float>(g.n_fft);
        if (!m_l0_win.empty()) {
            // chan_dm plan: window u sums the phasors of shifts lag .. lag
            // + s (one shift without box smearing), times the box mean.
            for (SizeType u = 0; u < m_l0_win.size(); ++u) {
                const auto& b = m_l0_win[u];
                float* out    = w.w0.data() + (u * kTileFl);
                const auto s  = static_cast<SizeType>(b.s);
                const float scale =
                    m_use_box_smearing ? norm * m_box_wf[s] : norm;
                float sum[kTileFl]{};
                for (SizeType d = 0; d <= s; ++d) {
                    const float* qs =
                        q + ((static_cast<SizeType>(b.lag) + d) * kTileFl);
                    for (SizeType j = 0; j < kTileFl; ++j) {
                        sum[j] += qs[j];
                    }
                }
                for (SizeType j = 0; j < kTileFl; ++j) {
                    out[j] = sum[j] * scale;
                }
            }
            return;
        }
        float acc[kTileFl]{};
        for (SizeType s = 0; s <= m_dt0_max; ++s) {
            const float* qs = q + (s * kTileFl);
            float* out      = w.w0.data() + (s * kTileFl);
            // Box smearing: the box sum times its box-mean weight.
            const float scale = norm * m_box_wf[s];
            for (SizeType j = 0; j < kTileFl; ++j) {
                acc[j] += qs[j];
                out[j] = m_use_box_smearing ? acc[j] * scale : qs[j] * norm;
            }
        }
    }

    void run_tiles(SizeType dm_begin, SizeType dm_count) {
        const auto n_tiles = static_cast<std::int64_t>(m_geo->n_tiles);
#pragma omp parallel num_threads(m_tree_threads)
        {
#pragma omp for schedule(dynamic, 4) nowait
            for (std::int64_t t = 0; t < n_tiles; ++t) {
                run_tile(ws(), static_cast<SizeType>(t) * kTile, dm_begin,
                         dm_count);
            }
            fft_cpu::stream_fence();
        }
    }

    void
    run_tile(Workspace& w, SizeType k0, SizeType dm_begin, SizeType dm_count) {
        if (m_frac) {
            run_tile_impl<true>(w, k0, dm_begin, dm_count);
        } else {
            run_tile_impl<false>(w, k0, dm_begin, dm_count);
        }
    }

    template <bool FRAC>
    void run_tile_impl(Workspace& w,
                       SizeType k0,
                       SizeType dm_begin,
                       SizeType dm_count) {
        const auto& g = *m_geo;
        build_tile_tables(w, k0);
        const float* q  = w.q.data();
        const float* w0 = w.w0.data();
        const float* spec =
            m_spectra.data() + ((k0 / kTile) * m_nchans * kTileFl);
        float* upper_in  = w.buf_a.data();
        float* upper_out = w.buf_b.data();

        // Lower levels, depth-first: one group of 2^m_fuse channels at a
        // time through L1/L2 scratch; level m_fuse lands in upper_in.
        for (const auto& group : m_groups) {
            float* prev = w.s0.data();
            float* cur  = w.s1.data();
            for (SizeType l = 1; l <= m_fuse; ++l) {
                const auto& ops = group[l - 1];
                float* dst      = (l == m_fuse) ? upper_in : cur;
                if (l == 1) {
                    run_level1<FRAC>(ops, spec, w0, q, k0, dst);
                } else {
                    run_merges<FRAC>(ops, prev, dst, q, k0);
                }
                std::swap(prev, cur);
            }
        }
        for (SizeType l = m_fuse + 1; l < m_levels.size(); ++l) {
            run_merges<FRAC>(m_levels[l], upper_in, upper_out, q, k0);
            std::swap(upper_in, upper_out);
        }
        ComplexType* dst = m_out_spec.data() + k0;
        const bool nt    = m_out_spec.size() * sizeof(ComplexType) >
                           fft_cpu::kStreamStoreBytes;
        for (SizeType i = 0; i < dm_count; ++i) {
            fft_cpu::stream_interleaved<kTile>(
                dst + (i * g.bins_stride),
                upper_in + ((dm_begin + i) * kTileFl), nt);
        }
    }

    // Level 1 straight from the spectra: level-0 nodes are formed on the fly
    // (spectrum tile times its window).
    template <bool FRAC>
    void run_level1(const LevelOps& ops,
                    const float* spec,
                    const float* w0,
                    const float* q,
                    SizeType k0,
                    float* out) const {
        if constexpr (FRAC) {
            for (const auto& op : ops.sum) {
                const auto& t = m_level0[op.tail];
                const auto& h = m_level0[op.head];
                cmadd_level1_frac(
                    out + (op.cur * kTileFl), spec + (t.chan * kTileFl),
                    w0 + (t.shift * kTileFl), spec + (h.chan * kTileFl),
                    w0 + (h.shift * kTileFl), m_frac_inc[op.delay],
                    m_frac_w16[op.delay], k0);
            }
        } else {
            (void)k0;
            for (const auto& op : ops.sum) {
                const auto& t = m_level0[op.tail];
                const auto& h = m_level0[op.head];
                cmadd_level1<kTile>(
                    out + (op.cur * kTileFl), spec + (t.chan * kTileFl),
                    w0 + (t.shift * kTileFl), spec + (h.chan * kTileFl),
                    w0 + (h.shift * kTileFl), q + (op.delay * kTileFl));
            }
        }
        for (const auto& op : ops.copy) {
            const auto& t = m_level0[op.tail];
            cmul<kTile>(out + (op.cur * kTileFl), spec + (t.chan * kTileFl),
                        w0 + (t.shift * kTileFl));
        }
    }

    template <bool FRAC>
    void run_merges(const LevelOps& ops,
                    const float* in,
                    float* out,
                    const float* q,
                    SizeType k0) const noexcept {
        if constexpr (FRAC) {
            for (const auto& op : ops.sum) {
                cmadd_frac(out + (op.cur * kTileFl), in + (op.tail * kTileFl),
                           in + (op.head * kTileFl), m_frac_inc[op.delay],
                           m_frac_w16[op.delay], k0);
            }
        } else {
            (void)k0;
            for (const auto& op : ops.sum) {
                cmadd<kTile>(out + (op.cur * kTileFl), in + (op.tail * kTileFl),
                             in + (op.head * kTileFl),
                             q + (op.delay * kTileFl));
            }
        }
        for (const auto& op : ops.copy) {
            copy_tile<kTile>(out + (op.cur * kTileFl),
                             in + (op.tail * kTileFl));
        }
    }

    // DM rows of m_out_spec -> time domain; segment `seg` fills output
    // samples [seg * hop, min((seg + 1) * hop, nsamps_out)).
    // execute_search(): rows of `cnt` samples from output sample `drop` of
    // the segment into m_search_rows (row stride m_seg_hop).
    void inverse_rows(SizeType drop, SizeType cnt, SizeType dm_count) {
        const auto& g = *m_geo;
        const auto nd = static_cast<std::int64_t>(dm_count);
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t di = 0; di < nd; ++di) {
            const auto i = static_cast<SizeType>(di);
            float* row   = ws().time.data();
            g.c2r->c2r(&m_out_spec[i * g.bins_stride], row);
            std::copy_n(row + m_seg_skip + drop, cnt,
                        m_search_rows.data() + (i * m_seg_hop));
        }
    }

    void inverse(float* dmt_ptr,
                 SizeType seg,
                 SizeType dm_begin,
                 SizeType dm_count) {
        const auto& g  = *m_geo;
        const auto o0  = seg * m_seg_hop;
        const auto cnt = std::min(m_seg_hop, m_nsamps_out - o0);
        const auto nd  = static_cast<std::int64_t>(dm_count);
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t di = 0; di < nd; ++di) {
            const auto i  = static_cast<SizeType>(di);
            const auto dm = dm_begin + i;
            float* row    = ws().time.data();
            g.c2r->c2r(&m_out_spec[i * g.bins_stride], row);
            std::copy_n(row + m_seg_skip, cnt,
                        dmt_ptr + (dm * m_nsamps_out) + o0);
        }
    }

    // ---- stepper (full width, level by level, plan FFT length) ----

    void ensure_stepper_state() {
        if (m_step_geo) {
            return;
        }
        auto geo      = std::make_unique<Geometry>(m_geom.n_fft);
        const auto& g = *geo;
        m_step_spectra.assign(m_nchans * g.bins_stride, ComplexType{});
        m_state_stride = m_max_coords * g.n_bins;
        m_state_a.assign(m_nbeams * m_state_stride, ComplexType{});
        m_state_b.assign(m_nbeams * m_state_stride, ComplexType{});
        if (m_mode == FDMTMode::kValid) {
            m_step_overlap.assign(m_overlap.size(), 0.0F);
        }
        for (auto& ws : m_ws) {
            const auto nt = utils::fft_row_stride<float>(g.n_fft);
            if (ws.time.size() < nt) {
                ws.time.assign(nt, 0.0F);
            }
            if (ws.cplx.size() < g.bins_stride) {
                ws.cplx.assign(g.bins_stride, ComplexType{});
            }
        }
        m_step_geo = std::move(geo);
    }

    // Channel rows of one beam -> m_step_spectra (single transform window).
    void step_forward(const Source& src, SizeType beam) {
        const auto& g     = *m_step_geo;
        const auto nchans = static_cast<std::int64_t>(m_nchans);
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t ci = 0; ci < nchans; ++ci) {
            const auto c = static_cast<SizeType>(ci);
            float* row   = ws().time.data();
            SizeType pos = 0;
            std::fill_n(row, g.n_fft, 0.0F);
            if (!killed(c)) {
                if (m_mode == FDMTMode::kValid && m_overlap_len > 0) {
                    std::copy_n(overlap_row(beam, c), m_overlap_len, row);
                    pos = m_overlap_len;
                }
                copy_samples(src, (beam * m_nchans) + c, 0, m_nsamps,
                             row + pos);
            }
            g.r2c->r2c(row, &m_step_spectra[c * g.bins_stride]);
        }
    }

    // Phasor row of merge op `delay` (integer shift, or op id with
    // fractional delays), k < n_bins.
    void merge_phasor_row(std::uint32_t delay, ComplexType* row) const {
        if (!m_frac) {
            phasor_row(delay, row);
            return;
        }
        // exp(-2 pi i s k / N) by a double-precision recurrence, re-anchored
        // exactly every 256 bins.
        const auto& g   = *m_step_geo;
        const double s  = m_frac_s[delay];
        const double nd = static_cast<double>(g.n_fft);
        const auto at   = [&](SizeType k) {
            const double a = -2.0 * std::numbers::pi *
                             simd::wrap_turns(s * static_cast<double>(k) / nd);
            return std::complex<double>(std::cos(a), std::sin(a));
        };
        const auto step = at(1);
        std::complex<double> p;
        for (SizeType k = 0; k < g.n_bins; ++k) {
            p      = (k % 256 == 0) ? at(k) : p * step;
            row[k] = ComplexType(static_cast<float>(p.real()),
                                 static_cast<float>(p.imag()));
        }
    }

    // Phasor row W^(s * k), k < n_bins (exact twiddle lookups).
    void phasor_row(SizeType s, ComplexType* row) const noexcept {
        const auto& g = *m_step_geo;
        SizeType m    = 0;
        for (SizeType k = 0; k < g.n_bins; ++k) {
            row[k] = g.twiddle[m];
            m += s;
            if (m >= g.n_fft) {
                m -= g.n_fft;
            }
        }
    }

    void step_level0(ComplexType* state) {
        const auto& g    = *m_step_geo;
        const auto n     = static_cast<std::int64_t>(m_level0.size());
        const float norm = 1.0F / static_cast<float>(g.n_fft);
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t i = 0; i < n; ++i) {
            const auto& node = m_level0[static_cast<SizeType>(i)];
            ComplexType* win = ws().cplx.data();
            // Window: W^(s k) (no smearing) or sum_{u <= s} W^(u k).
            auto s = static_cast<SizeType>(node.shift);
            if (!m_l0_win.empty()) {
                // chan_dm plan: sum_{u = lag .. lag + s} W^(u k).
                const auto& b = m_l0_win[s];
                s             = static_cast<SizeType>(b.s);
                std::fill_n(win, g.n_bins, ComplexType{});
                for (SizeType d = 0; d <= s; ++d) {
                    const SizeType u = static_cast<SizeType>(b.lag) + d;
                    SizeType m       = 0;
                    for (SizeType k = 0; k < g.n_bins; ++k) {
                        win[k] += g.twiddle[m];
                        m += u;
                        while (m >= g.n_fft) {
                            m -= g.n_fft;
                        }
                    }
                }
            } else if (m_use_box_smearing) {
                std::fill_n(win, g.n_bins, ComplexType{});
                for (SizeType u = 0; u <= s; ++u) {
                    SizeType m = 0;
                    for (SizeType k = 0; k < g.n_bins; ++k) {
                        win[k] += g.twiddle[m];
                        m += u;
                        if (m >= g.n_fft) {
                            m -= g.n_fft;
                        }
                    }
                }
            } else {
                phasor_row(s, win);
            }
            const ComplexType* spec =
                &m_step_spectra[node.chan * g.bins_stride];
            ComplexType* out  = state + (static_cast<SizeType>(i) * g.n_bins);
            const float scale = m_use_box_smearing ? norm * m_box_wf[s] : norm;
            for (SizeType k = 0; k < g.n_bins; ++k) {
                out[k] = spec[k] * win[k] * scale;
            }
        }
    }

    void step_merge(const ComplexType* in, ComplexType* out, SizeType level) {
        const auto nb     = m_step_geo->n_bins;
        const auto& ops   = m_levels[level];
        const auto n_sum  = static_cast<std::int64_t>(ops.sum.size());
        const auto n_copy = static_cast<std::int64_t>(ops.copy.size());
#pragma omp parallel num_threads(m_nthreads)
        {
            ComplexType* p = ws().cplx.data();
#pragma omp for schedule(static) nowait
            for (std::int64_t i = 0; i < n_sum; ++i) {
                const auto& op = ops.sum[static_cast<SizeType>(i)];
                merge_phasor_row(op.delay, p);
                const ComplexType* tail = in + (op.tail * nb);
                const ComplexType* head = in + (op.head * nb);
                ComplexType* dst        = out + (op.cur * nb);
                for (SizeType k = 0; k < nb; ++k) {
                    dst[k] = tail[k] + (head[k] * p[k]);
                }
            }
#pragma omp for schedule(static)
            for (std::int64_t i = 0; i < n_copy; ++i) {
                const auto& op = ops.copy[static_cast<SizeType>(i)];
                std::copy_n(in + (op.tail * nb), nb, out + (op.cur * nb));
            }
        }
    }

    // Inverse of `nrows` state rows (left intact), keeping [skip, skip +
    // count) of each into dst rows of count samples (zero past the
    // transform).
    void step_inverse(const ComplexType* rows,
                      SizeType nrows,
                      SizeType skip,
                      SizeType count,
                      float* dst) const {
        const auto& g = *m_step_geo;
        const auto n  = static_cast<std::int64_t>(nrows);
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
        for (std::int64_t ri = 0; ri < n; ++ri) {
            const auto r = static_cast<SizeType>(ri);
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): scratch
            auto& w = const_cast<Workspace&>(ws());
            std::copy_n(rows + (r * g.n_bins), g.n_bins, w.cplx.data());
            g.c2r->c2r(w.cplx.data(), w.time.data());
            const auto ncopy =
                (g.n_fft > skip) ? std::min(count, g.n_fft - skip) : 0;
            std::copy_n(w.time.data() + skip, ncopy, dst + (r * count));
            std::fill(dst + (r * count) + ncopy, dst + ((r + 1) * count), 0.0F);
        }
    }

    [[nodiscard]] SizeType view_nsamps() const {
        if (m_mode == FDMTMode::kFull) {
            return m_plan->get_container().state_shape[m_current_level].nsamps;
        }
        return m_nsamps;
    }

    void materialize_view() const {
        if (m_view_valid) {
            return;
        }
        const auto& shape =
            m_plan->get_container().state_shape[m_current_level];
        const auto nsamps_v = view_nsamps();
        m_view_time.assign(shape.ncoords * nsamps_v, 0.0F);
        step_inverse(m_state_in, shape.ncoords, m_single_skip, nsamps_v,
                     m_view_time.data());
        m_view_valid = true;
    }

    void require_stepper() const {
        if (!m_is_initialized) {
            throw std::logic_error(
                "FDMTFFT: Stepper is not initialized. Call reset() first.");
        }
    }
};

} // namespace

std::unique_ptr<detail::FDMTFFTEngine>
detail::make_fdmt_fft_cpu(const plans::FDMTPlan& plan,
                          const detail::FDMTFFTEngineConfig& cfg) {
    return std::make_unique<FDMTFFTCpuEngine>(plan, cfg);
}

} // namespace dmt::algorithms
