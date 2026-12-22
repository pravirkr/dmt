#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <fmt/format.h>
#include <omp.h>

#if defined(__AVX__)
#include "dmt/x86_intrinsics.hpp"
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <array>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/fdmt_box_weights.hpp"
#include "dmt/fdmt_cpu_mem.hpp"
#include "dmt/fdmt_direct.hpp"
#include "dmt/fdmt_history.hpp"
#include "dmt/fdmt_search.hpp"
#include "dmt/fdmt_skew_windows.hpp"
#include "dmt/fdmt_tree.hpp"

// Skewed-window streaming FDMT (CPU prototype, mode "valid").
//
// The tree engine streams by keeping, at every merge, the last `delay`
// samples of its head input (plan tree_history_size = sum of delays). Here
// no level above K keeps a per-merge history. Instead every row r of a level
// l >= K is computed, for an output chunk [T, T + n), over its own skewed
// time window
//
//     [T - s_hi(r), T + n - s_lo(r))
//
// where s_lo / s_hi are the smallest / largest accumulated head delay from r
// to the root over the trials that read it (compute_skew_windows). A parent
// at its own window then finds its children inside theirs, so a chunk needs
// nothing of the past except the window overlap, spread(r) = s_hi - s_lo,
// which the row keeps as a short ring: each chunk computes exactly n new
// samples per row and carries the last spread(r) over.
//
// Rows below K cannot be mixed with this: a level-K row evaluated in the
// past needs its children in the past, and the spread of a level-0 row (one
// channel at one box length, read by every trial) is about dt_max. So
// levels 0..K-1 are never materialised. A level-K row is the sum of its
// leaves (channel, box length, accumulated delay; fdmt_direct.hpp) read from
// the running sum of each channel over a raw-input ring of the last
// max_r(s_hi(r) + leaf extent) + chunk samples, which can be evaluated at
// any time inside the ring (the CUDA direct path does this for a chunk's
// own time range; here the window is the row's skewed one).
//
// Exactness. Levels 0..K are summed in integer arithmetic (uint32 running
// sums, exact box sums, the plan's box-mean recipes for packed input), and
// converted once to float at level K, so for packed input and for float
// input holding integers (a filterbank) level K equals the tree's bit for
// bit, and the merges above are the tree's own additions in the tree's own
// operand order, so the output is bit-identical to the streaming tree
// engine for any chunk length. Non-integer float input is summed in double
// running sums and agrees within float rounding (as the GPU direct path).

namespace dmt::algorithms::detail {

/// A skewed-window layout whose compact tables would overflow their 32-bit
/// offsets (FDMTSkewCpu::plan_buffers): that (chunk, leaf) candidate does not
/// exist, so the path chooser skips it. Its own type, so the chooser catches
/// nothing else.
class SkewLayoutTooLarge : public std::length_error {
public:
    using std::length_error::length_error;
};

/// Automatic group-fusion materialization level F >= level.
inline SizeType auto_skew_fuse_level(const plans::FDMTPlan& plan,
                                     const FDMTSkewWindows& w,
                                     SizeType level,
                                     SizeType chunk,
                                     int nthreads,
                                     SizeType fuse = 0) noexcept {
    const auto& pc      = plan.get_container();
    const SizeType root = plan.get_niters();
    const SizeType cap =
        std::min(root - 1, std::max(level, plan.get_max_fuse_levels()));
    if (fuse >= level && fuse <= cap) {
        return fuse;
    }
    const SizeType nt         = static_cast<SizeType>(std::max(1, nthreads));
    const SizeType min_groups = std::max<SizeType>(2 * nt, 8);
    // Smooth scale-invariant fusion cap: fuse up to level 8 while average
    // per-row ring spread stays within a quarter of the chunk length (avoiding
    // any 512 MiB step-function cliff between DM regimes and capping halo
    // work).
    constexpr SizeType kMaxF      = 8;
    constexpr SizeType kSpreadMul = 4;
    SizeType best                 = level;
    for (SizeType f = level + 1; f <= std::min(cap, kMaxF); ++f) {
        if (pc.state_shape[f].nchans < min_groups) {
            break;
        }
        const auto st = w.stats(f - 1);
        if (st.sum_spread * kSpreadMul > st.used * chunk) {
            break;
        }
        best = f;
    }
    return best;
}

/// Automatic leaf level k_leaf in [1, level] for local windows up to
/// `fuse_ring`. Steps down to k_leaf = 1 only when the local group spread fits
/// the L2 time-tile threshold (max_spread <= 128), else keeps at least level 3.
inline SizeType auto_skew_leaf_level(const plans::FDMTPlan& plan,
                                     const FDMTSkewWindows& w,
                                     SizeType level,
                                     SizeType fuse_ring,
                                     SizeType chunk) noexcept {
    if (fuse_ring <= level) {
        return level;
    }
    for (SizeType k = 1; k < level; ++k) {
        const auto lw = compute_local_skew_windows(plan, w, k, fuse_ring);
        const auto st = lw.stats(k);
        if (st.max_spread <= 128 && st.sum_spread * 2 <= st.used * chunk) {
            return k;
        }
    }
    return level;
}

/// The leaf level of an engine: `leaf` when given (capped at the fusion
/// ring level), else auto_skew_leaf_level().
inline SizeType skew_leaf_level(const plans::FDMTPlan& plan,
                                const FDMTSkewWindows& w,
                                SizeType level,
                                SizeType fuse_ring,
                                SizeType chunk,
                                SizeType leaf) noexcept {
    if (leaf != 0) {
        return std::min(leaf, fuse_ring);
    }
    return auto_skew_leaf_level(plan, w, level, fuse_ring, chunk);
}

/// 2 MiB-aligned hugepage-backed array zero-filled in parallel across threads.
/**
 * @brief Streaming FDMT on skewed windows (see the file comment). Valid
 * mode only; float or packed (1, 2, 4, 8, 16 bit) input, one beam.
 */
class FDMTSkewCpu {
public:
    /// `nbits` 32: float input (a 4-byte ring); 1, 2, 4, 8 or 16: packed
    /// input of that width (a 1- or 2-byte ring, integer running sums).
    /// `level` places the fusion level F (automatic from it unless `fuse`
    /// is given); `leaf` (1..F) is the leaf level K evaluated from the raw
    /// ring, 0 for the automatic choice (auto_skew_leaf_level, <= level).
    FDMTSkewCpu(const plans::FDMTPlan& plan,
                bool use_box_smearing,
                int nthreads,
                SizeType chunk_nsamps,
                SizeType level        = 4,
                SizeType nbits        = 32,
                SizeType fuse         = 0,
                bool search_int       = false,
                bool search_u32       = true,
                SizeType search_depth = 0,
                SizeType leaf         = 0,
                bool defer_allocation = false,
                SizeType nbeams       = 1)
        : m_plan(plan),
          m_smear(use_box_smearing),
          m_nthreads(std::max(1, nthreads)),
          m_nbeams(std::max<SizeType>(1, nbeams)),
          m_coarse_beams(m_nthreads > 1 &&
                         m_nbeams >= static_cast<SizeType>(m_nthreads)),
          m_state_slots(m_coarse_beams ? static_cast<SizeType>(m_nthreads)
                                       : SizeType{1}),
          m_fuse(level),
          m_level(level),
          m_root(plan.get_niters()),
          m_nchans(plan.get_nchans()),
          m_nsamps(plan.get_nsamps()),
          m_chunk(std::min(chunk_nsamps == 0 ? plan.get_nsamps() : chunk_nsamps,
                           plan.get_nsamps())),
          m_search_int(nbits != 32 && search_int),
          m_search_u32(search_u32),
          m_state_elem((!m_search_int || m_search_u32) ? sizeof(float)
                                                       : sizeof(uint64_t)) {
        if (plan.get_mode() != "valid") {
            throw std::invalid_argument("FDMT skew: mode must be 'valid'");
        }
        if (m_chunk == 0) {
            throw std::invalid_argument("FDMT skew: chunk must be > 0");
        }
        if (nbits != 32) {
            if (!bit_pack_utils::detail::is_packed_nbits(
                    static_cast<unsigned>(nbits))) {
                throw std::invalid_argument(
                    "FDMT skew: nbits must be 1, 2, 4, 8, 16 or 32");
            }
            m_nbits     = nbits;
            m_ring_elem = nbits == 16 ? 2 : 1;
        }
        if (search_depth > plan.get_subband_depth()) {
            throw std::invalid_argument(
                fmt::format("FDMT skew: search depth {} exceeds the plan's "
                            "subband depth {}",
                            search_depth, plan.get_subband_depth()));
        }
        m_win         = compute_skew_windows(plan, 1, search_depth);
        m_search_from = m_win.search_from;
        m_fuse =
            auto_skew_fuse_level(plan, m_win, level, m_chunk, m_nthreads, fuse);
        m_level   = skew_leaf_level(plan, m_win, level, m_fuse, m_chunk, leaf);
        m_loc_win = compute_local_skew_windows(plan, m_win, m_level, m_fuse);
        build_tables();
        plan_buffers();
        if (!defer_allocation) {
            allocate();
        }
    }

    /// Allocates the working buffers sized at construction (a no-op once
    /// done). An engine built with defer_allocation reports its
    /// memory_usage() without them until this is called.
    void allocate() {
        if (m_allocated) {
            return;
        }
        const SizeType elem_scale = m_state_elem / sizeof(float);
        m_state.assign(m_state_slots * (m_half0_len + m_half1_len) * elem_scale,
                       m_nthreads);
        m_ring_f.assign(m_nbeams * m_ring_f_floats, m_nthreads);
        if (m_nbits != 32) {
            m_ring.assign(m_nbeams * m_chan_ring_off[m_nchans] * m_ring_elem,
                          m_nthreads);
        }
        m_scratch.assign(static_cast<SizeType>(m_nthreads) *
                             m_thread_scratch_bytes,
                         m_nthreads);
        // The sizes planned at construction are what memory_usage() reports.
        if (m_scratch.size() != m_mem.stripes ||
            m_state.size() * sizeof(float) != m_mem.state ||
            m_ring_f.size() * sizeof(float) != m_mem.rings ||
            (m_nbits != 32 && m_ring.size() != m_mem.ring)) {
            throw std::logic_error(
                "FDMT skew: allocation differs from the planned sizes");
        }
        m_allocated = true;
    }

    void set_valid_nsamps(SizeType n_valid) noexcept {
        m_valid_nsamps = n_valid;
    }

    void execute(std::span<const float> waterfall,
                 std::span<float> dmt,
                 SizeType n_valid = std::numeric_limits<SizeType>::max()) {
        check_sizes(waterfall.size(), m_nbeams * m_nchans * m_nsamps,
                    dmt.size());
        if (m_nbits != 32) {
            throw std::invalid_argument(
                "FDMT skew: this engine was built for packed input");
        }
        run(Input{.f32       = waterfall.data(),
                  .ring_elem = sizeof(float),
                  .n_valid   = std::min({n_valid, m_valid_nsamps, m_nsamps})},
            dmt.data());
    }

    void execute(std::span<const uint8_t> packed,
                 SizeType nbits,
                 std::span<float> dmt,
                 SizeType n_valid = std::numeric_limits<SizeType>::max()) {
        if (m_nbits != 32 && nbits != m_nbits) {
            throw std::invalid_argument(fmt::format(
                "FDMT skew: built for {}-bit input, got {}", m_nbits, nbits));
        }
        if (!bit_pack_utils::detail::is_packed_nbits(
                static_cast<unsigned>(nbits))) {
            throw std::invalid_argument(
                fmt::format("FDMT skew: unsupported nbits={}", nbits));
        }
        const auto row_bytes =
            bit_pack_utils::packed_row_bytes(m_nsamps, nbits);
        check_sizes(packed.size(), m_nbeams * m_nchans * row_bytes, dmt.size());
        run(Input{.packed    = packed.data(),
                  .row_bytes = row_bytes,
                  .nbits     = nbits,
                  .ring_elem = nbits == 16 ? SizeType{2} : SizeType{1},
                  .n_valid   = std::min({n_valid, m_valid_nsamps, m_nsamps})},
            dmt.data());
    }

    void
    execute_search(std::span<const float> waterfall,
                   FDMTSearchSink& sink,
                   SizeType n_valid = std::numeric_limits<SizeType>::max()) {
        if (waterfall.size() != m_nbeams * m_nchans * m_nsamps) {
            throw std::invalid_argument(
                fmt::format("FDMT skew: input size {} != {}", waterfall.size(),
                            m_nbeams * m_nchans * m_nsamps));
        }
        if (m_nbits != 32) {
            throw std::invalid_argument(
                "FDMT skew: this engine was built for packed input");
        }
        run_search(
            Input{.f32       = waterfall.data(),
                  .ring_elem = sizeof(float),
                  .n_valid   = std::min({n_valid, m_valid_nsamps, m_nsamps}),
                  .keep      = m_search_keep,
                  .fill      = m_search_fill},
            sink);
    }

    void
    execute_search(std::span<const uint8_t> packed,
                   SizeType nbits,
                   FDMTSearchSink& sink,
                   SizeType n_valid = std::numeric_limits<SizeType>::max()) {
        if (nbits != m_nbits || nbits == 32) {
            throw std::invalid_argument(fmt::format(
                "FDMT skew: built for {}-bit input, got {}", m_nbits, nbits));
        }
        const auto row_bytes =
            bit_pack_utils::packed_row_bytes(m_nsamps, nbits);
        if (packed.size() != m_nbeams * m_nchans * row_bytes) {
            throw std::invalid_argument(
                fmt::format("FDMT skew: input size {} != {}", packed.size(),
                            m_nbeams * m_nchans * row_bytes));
        }
        run_search(
            Input{.packed    = packed.data(),
                  .row_bytes = row_bytes,
                  .nbits     = nbits,
                  .ring_elem = m_ring_elem,
                  .n_valid   = std::min({n_valid, m_valid_nsamps, m_nsamps}),
                  .keep      = m_search_keep,
                  .fill      = m_search_fill},
            sink);
    }

    void set_search_keep(const uint8_t* keep, float fill) noexcept {
        m_search_keep = keep;
        m_search_fill = fill;
    }

    /// One block of zero input (FDMTBoxcar::drain() padding), searched as
    /// execute_search() would search an all-zero block of the engine's
    /// input type, without reading or staging one.
    void execute_search_zero(FDMTSearchSink& sink) {
        // Never dereferenced: `zero` writes the ring directly. They only
        // select the float or packed path, as a real block would.
        static constexpr float kNoFloat    = 0.0F;
        static constexpr uint8_t kNoPacked = 0;
        if (m_nbits == 32) {
            run_search(Input{.f32       = &kNoFloat,
                             .ring_elem = sizeof(float),
                             .zero      = true},
                       sink);
        } else {
            run_search(Input{.packed    = &kNoPacked,
                             .nbits     = m_nbits,
                             .ring_elem = m_ring_elem,
                             .zero      = true},
                       sink);
        }
    }

    [[nodiscard]] SizeType beam_state_bytes() const noexcept {
        const SizeType ring_cap_elem =
            m_nbits == 32 ? sizeof(float) : m_ring_elem;
        const SizeType ring_bytes   = m_chan_ring_off[m_nchans] * ring_cap_elem;
        const SizeType ring_f_bytes = m_ring_f_floats * sizeof(float);
        return ring_bytes + ring_f_bytes;
    }

    [[nodiscard]] uint64_t beam_layout_hash() const noexcept {
        return layout_hash();
    }

    void validate_beam_scalars(uint64_t saved_elem) const {
        const SizeType ring_cap_elem =
            m_nbits == 32 ? sizeof(float) : m_ring_elem;
        const bool ok_val = (saved_elem == 0 || saved_elem == 1 ||
                             saved_elem == 2 || saved_elem == 4);
        if (!ok_val || saved_elem > static_cast<uint64_t>(ring_cap_elem)) {
            throw std::invalid_argument(fmt::format(
                "FDMT::load_beam_state: invalid skewed ring element size {} "
                "(max {})",
                saved_elem, ring_cap_elem));
        }
    }

    void import_beam_state(const void* src,
                           uint64_t stream_pos,
                           uint64_t nonint_until,
                           uint64_t nonpacked_until,
                           uint64_t saved_elem) {
        const SizeType ring_cap_elem =
            m_nbits == 32 ? sizeof(float) : m_ring_elem;
        const SizeType ring_cap_bytes =
            m_chan_ring_off[m_nchans] * ring_cap_elem;
        const SizeType ring_f_bytes = m_ring_f_floats * sizeof(float);
        const auto* p               = static_cast<const std::byte*>(src);
        if (saved_elem == 0) {
            std::fill(m_ring.begin(), m_ring.end(), std::byte{0});
        } else {
            const auto need = static_cast<SizeType>(saved_elem);
            if (m_ring.empty()) {
                alloc_ring(need);
            } else if (need != m_ring_elem) {
                alloc_ring(need);
            }
            const SizeType copy_bytes = m_chan_ring_off[m_nchans] * need;
            if (copy_bytes > 0) {
                std::memcpy(m_ring.data(), p, copy_bytes);
            }
        }
        if (ring_f_bytes > 0) {
            std::memcpy(m_ring_f.data(), p + ring_cap_bytes, ring_f_bytes);
        }
        m_stream_pos      = stream_pos;
        m_nonint_until    = nonint_until;
        m_nonpacked_until = nonpacked_until;
        m_valid_nsamps    = std::numeric_limits<SizeType>::max();
    }

    void export_beam_state(void* dst,
                           uint64_t& stream_pos,
                           uint64_t& nonint_until,
                           uint64_t& nonpacked_until,
                           uint64_t& saved_elem) const {
        const SizeType ring_cap_elem =
            m_nbits == 32 ? sizeof(float) : m_ring_elem;
        const SizeType ring_cap_bytes =
            m_chan_ring_off[m_nchans] * ring_cap_elem;
        const SizeType ring_f_bytes = m_ring_f_floats * sizeof(float);
        auto* p                     = static_cast<std::byte*>(dst);
        if (m_ring.empty()) {
            if (ring_cap_bytes > 0) {
                std::memset(p, 0, ring_cap_bytes);
            }
            saved_elem = 0;
        } else {
            const SizeType used_bytes = m_chan_ring_off[m_nchans] * m_ring_elem;
            if (used_bytes > 0) {
                std::memcpy(p, m_ring.data(), used_bytes);
            }
            if (used_bytes < ring_cap_bytes) {
                std::memset(p + used_bytes, 0, ring_cap_bytes - used_bytes);
            }
            saved_elem = static_cast<uint64_t>(m_ring_elem);
        }
        if (ring_f_bytes > 0) {
            std::memcpy(p + ring_cap_bytes, m_ring_f.data(), ring_f_bytes);
        }
        stream_pos      = m_stream_pos;
        nonint_until    = m_nonint_until;
        nonpacked_until = m_nonpacked_until;
    }

    void reset_history() noexcept {
        std::fill(m_ring.begin(), m_ring.end(), std::byte{0});
        std::fill(m_ring_f.begin(), m_ring_f.end(), 0.0F);
        m_stream_pos      = 0;
        m_nonint_until    = 0;
        m_nonpacked_until = 0;
        m_valid_nsamps    = std::numeric_limits<SizeType>::max();
    }

    // ---- streaming history save/load ------------------------------------
    //
    // Layout (floats): a header of kHistHeader words holding small integers
    // exactly (16-bit pieces: magic, version, layout hash, stream position,
    // samples until non-integer input has left every channel's reach, ring
    // format), then the channels' causal rings in slot order, then the
    // level-F carry ring as stored. The ring is saved in its own sample
    // width: a float ring (float input seen) as one float per sample; an
    // 8- or 16-bit ring (only packed input so far) as those bits packed
    // into exact 24-bit integers, one per float word (8-bit: three samples
    // per word, a third of the float layout). The size therefore follows
    // the input: history_state_size() is the compact size while the ring is
    // narrow and the float size once it holds float input (or before any
    // input on an engine built for float). load_history() accepts either
    // layout from an engine with the same skewed-window layout (plan,
    // chunk, leaf and fusion levels); anything else throws.

    static constexpr SizeType kHistHeader = 16;

    [[nodiscard]] SizeType history_state_size() const noexcept {
        return history_size_for(m_ring_elem);
    }

    void save_history(std::span<float> out) const {
        if (out.size() != history_state_size()) {
            throw std::invalid_argument(fmt::format(
                "FDMT::save_history: Invalid output size. Expected {}, got {}",
                history_state_size(), out.size()));
        }
        std::fill_n(out.begin(), kHistHeader, 0.0F);
        detail::put16(out, 0, kHistMagic, 1);
        detail::put16(out, 1, kHistVersion, 1);
        detail::put16(out, 2, layout_hash(), 4);
        detail::put16(out, 6, m_stream_pos, 4);
        detail::put16(
            out, 10,
            m_nonint_until > m_stream_pos ? m_nonint_until - m_stream_pos : 0,
            4);
        detail::put16(out, 14, m_ring_elem, 1);
        float* ring          = out.data() + kHistHeader;
        const SizeType tot   = m_nbeams * m_chan_ring_off[m_nchans];
        const SizeType words = hist_ring_words(m_ring_elem);
        if (m_ring.empty()) {
            std::fill_n(ring, words, 0.0F);
        } else if (m_ring_elem != sizeof(float)) {
            ring_dispatch(m_ring_elem, [&](auto tag) {
                using T = decltype(tag);
                pack_history(reinterpret_cast<const T*>(m_ring.data()), ring);
            });
        } else {
            const auto* src = reinterpret_cast<const float*>(m_ring.data());
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
            for (SizeType i = 0; i < tot; ++i) {
                ring[i] = src[i];
            }
        }
        std::copy(m_ring_f.begin(), m_ring_f.end(), ring + words);
    }

    void load_history(std::span<const float> in) {
        constexpr const char* kBadSkewHeader =
            "FDMT::load_history: not a skewed-window history";
        if (in.size() < kHistHeader ||
            detail::get16(in, 0, 1, kBadSkewHeader) != kHistMagic ||
            detail::get16(in, 1, 1, kBadSkewHeader) != kHistVersion) {
            throw std::invalid_argument(
                "FDMT::load_history: not a skewed-window history (it was "
                "saved by a different engine path)");
        }
        uint64_t elem = detail::get16(in, 14, 1, kBadSkewHeader);
        if (elem == 0) { // written before the format word: a float ring
            elem = sizeof(float);
        }
        if (elem != 1 && elem != 2 && elem != sizeof(float)) {
            throw std::invalid_argument(
                "FDMT::load_history: unknown skewed-window ring format");
        }
        if (in.size() != history_size_for(elem)) {
            throw std::invalid_argument(fmt::format(
                "FDMT::load_history: Invalid input size. Expected {}, got {}",
                history_size_for(elem), in.size()));
        }
        if (detail::get16(in, 2, 4, kBadSkewHeader) != layout_hash()) {
            throw std::invalid_argument(
                "FDMT::load_history: the history was saved by an engine with "
                "a different skewed-window layout (plan, chunk_nsamps or "
                "fusion depth)");
        }
        const uint64_t pos   = detail::get16(in, 6, 4, kBadSkewHeader);
        const uint64_t rem   = detail::get16(in, 10, 4, kBadSkewHeader);
        const float* ring    = in.data() + kHistHeader;
        const SizeType tot   = m_nbeams * m_chan_ring_off[m_nchans];
        const SizeType words = hist_ring_words(elem);
        // The ring type that holds every saved sample: the saved width for
        // a packed ring; for a float ring, the narrowest type holding its
        // samples exactly (a packed stream saved by a float ring stays
        // packed). Never narrower than the current ring.
        SizeType need = elem;
        if (elem != sizeof(float)) {
            bool exact = true;
#pragma omp parallel for num_threads(m_nthreads) schedule(static)              \
    reduction(&& : exact)
            for (SizeType i = 0; i < words; ++i) {
                const float v = ring[i];
                exact = exact && utils::is_finite_bits(v) && v >= 0.0F &&
                        v < kHistWordRange && v == std::floor(v);
            }
            if (!exact) {
                throw std::invalid_argument(
                    "FDMT::load_history: a packed ring word is not a 24-bit "
                    "integer (the buffer was altered)");
            }
        } else {
            float lo  = 0.0F;
            float hi  = 0.0F;
            bool ints = true;
#pragma omp parallel for num_threads(m_nthreads) schedule(static)              \
    reduction(min : lo) reduction(max : hi) reduction(&& : ints)
            for (SizeType i = 0; i < tot; ++i) {
                const float v = ring[i];
                const bool ok = utils::is_finite_bits(v);
                ints          = ints && ok && v == std::nearbyint(v);
                if (ok) {
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
            if (ints && lo >= 0.0F && hi <= 255.0F) {
                need = 1;
            } else if (ints && lo >= 0.0F && hi <= 65535.0F) {
                need = 2;
            }
        }
        if (m_ring.empty()) { // float-built, before any input
            alloc_ring(need);
        } else if (need > m_ring_elem) {
            if (m_nbits != 32) {
                throw std::invalid_argument(
                    "FDMT::load_history: the history holds samples this "
                    "packed-input engine cannot represent");
            }
            widen_ring(need);
        }
        ring_dispatch(m_ring_elem, [&](auto tag) {
            using T   = decltype(tag);
            auto* dst = reinterpret_cast<T*>(m_ring.data());
            if (elem == 1) {
                unpack_history<uint8_t>(ring, dst);
            } else if (elem == 2) {
                unpack_history<uint16_t>(ring, dst);
            } else {
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
                for (SizeType i = 0; i < tot; ++i) {
                    dst[i] = static_cast<T>(ring[i]);
                }
            }
        });
        std::copy_n(ring + words, m_ring_f.size(), m_ring_f.begin());
        m_stream_pos   = pos;
        m_nonint_until = pos + rem;
        m_nonpacked_until =
            (elem != sizeof(float) || need <= 2) ? pos : (pos + max_reach());
    }

    /// Bytes the engine allocates (the output is the caller's).
    struct Memory {
        SizeType ring{0};    ///< raw input ring
        SizeType stripes{0}; ///< per-thread running-sum + fused group scratch
        SizeType state{0};   ///< the two global level halves (levels >= F)
        SizeType rings{0};   ///< per-row window overlap ring at level F
        [[nodiscard]] SizeType total() const noexcept {
            return ring + stripes + state + rings;
        }
    };
    [[nodiscard]] Memory memory_usage() const noexcept { return m_mem; }
    [[nodiscard]] SizeType plan_bytes() const noexcept {
        SizeType ops = 0;
        for (const auto& v : m_ops) {
            ops += v.size() * sizeof(Op);
        }
        return ops + (m_leaves.size() * sizeof(Leaf)) +
               (m_subs.size() * sizeof(KSub)) +
               (m_box_w.size() * sizeof(float)) +
               (m_box_round.size() * sizeof(FDMTBoxRound));
    }
    [[nodiscard]] const FDMTSkewWindows& windows() const noexcept {
        return m_win;
    }
    [[nodiscard]] SizeType ring_nsamps() const noexcept { return m_ring_len; }
    [[nodiscard]] SizeType get_chunk_nsamps() const noexcept { return m_chunk; }
    [[nodiscard]] SizeType get_fuse_level() const noexcept { return m_fuse; }
    [[nodiscard]] SizeType get_leaf_level() const noexcept { return m_level; }
    /// Largest lag of a searched row (subband search; 0 without one).
    [[nodiscard]] uint64_t max_emit_lag() const noexcept {
        uint64_t lag = 0;
        for (const auto& level : m_emit_lag) {
            for (const auto l : level) {
                lag = std::max(lag, l);
            }
        }
        return lag;
    }

    std::string summary() const {
        std::string s = fmt::format(
            "FDMTSkewCpu: level {} (fuse {}) of {}, chunk {}, ring {} samples "
            "x {} channels ({} B/sample), {} threads\n",
            m_level, m_fuse, m_root, m_chunk, m_ring_len, m_nchans, m_ring_elem,
            m_nthreads);
        for (SizeType l = m_level; l <= m_root; ++l) {
            const auto st = m_win.stats(l);
            s += fmt::format("  level {:2d}: rows {:8d} used {:8d} spread "
                             "max {:7d} mean {:9.1f}\n",
                             l, st.rows, st.used, st.max_spread,
                             st.used != 0 ? static_cast<double>(st.sum_spread) /
                                                static_cast<double>(st.used)
                                          : 0.0);
        }
        s += fmt::format("  memory: ring {:.1f} MiB, stripes {:.1f} MiB, "
                         "state {:.1f} MiB, rings {:.1f} MiB, total {:.1f} "
                         "MiB\n",
                         mib(m_mem.ring), mib(m_mem.stripes), mib(m_mem.state),
                         mib(m_mem.rings), mib(m_mem.total()));
        return s;
    }

private:
    struct Input {
        const float* f32{nullptr};
        const uint8_t* packed{nullptr};
        SizeType row_bytes{0};
        SizeType nbits{32};
        SizeType ring_elem{sizeof(float)};
        /// Valid samples per channel row (< m_nsamps on a short final block).
        SizeType n_valid{std::numeric_limits<SizeType>::max()};
        /// All-zero block: f32/packed only select the path, never read.
        bool zero{false};
        /// Optional per-channel flag: 0=zero, 1=read, 2=fill.
        const uint8_t* keep{nullptr};
        /// Packed fill code when keep[c] == 2.
        float fill{0.0F};
    };

    static constexpr uint32_t kOpNone = UINT32_MAX;

    /// One level-K leaf, resolved to stripe offsets relative to the row's
    /// first computed sample: box sum = P[i + a] - P[i + b].
    struct Leaf {
        int32_t a;
        int32_t b;
        int32_t s; ///< box length - 1 (recipe index)
        float w;
    };
    struct KRow {
        uint32_t row;
        uint32_t out;          ///< offset in local scratch (or half(K) if F==K)
        uint32_t ring_off;     ///< offset in m_ring_f (kOpNone if F > K)
        uint32_t spread;       ///< carried in m_ring_f (0 if F > K)
        uint32_t local_spread; ///< extra samples computed by row_k
        int32_t s_start;       ///< stream time origin T - s_start of row_k
        uint32_t leaf_lo, leaf_hi;
    };
    struct StripeSpan {
        int64_t j0;     ///< start index relative to T - m_chan_reach[c]
        SizeType len;   ///< number of ring samples to sum
        SizeType p_off; ///< destination offset in channel stripe p
    };
    struct KSub {
        int32_t c0;
        int32_t nc;
        std::vector<KRow> rows;
        std::vector<StripeSpan> spans;
    };
    /// A merge (or copy) at a level above K.
    struct Op {
        uint32_t out;
        uint32_t tail;
        uint32_t head;         ///< kOpNone: copy
        uint32_t ring_off;     ///< offset in m_ring_f (only at l == F)
        uint32_t spread;       ///< carried in m_ring_f (only at l == F)
        uint32_t local_spread; ///< extra samples computed by the merge
        uint32_t row{0};       ///< coordinate index (used at l == m_root)
    };
    struct FusedGroup {
        SizeType sub_lo{0};
        SizeType sub_hi{0};
        std::vector<SizeType> op_lo; ///< indexed by l in [0, m_fuse]
        std::vector<SizeType> op_hi;
    };
    struct GroupBatch {
        SizeType g_lo{0};
        SizeType g_hi{0};
        SizeType a_off{0};
        SizeType b_off{0};
        bool a_in_out_tail{false};
        bool b_in_out_tail{false};
        bool in_l3{false};
    };

    static double mib(SizeType b) noexcept {
        return static_cast<double>(b) / (1024.0 * 1024.0);
    }

    void check_sizes(SizeType in, SizeType in_expected, SizeType out) const {
        if (in != in_expected) {
            throw std::invalid_argument(
                fmt::format("FDMT skew: input size {} != {}", in, in_expected));
        }
        if (out < m_nbeams * m_plan.get_dmt_size()) {
            throw std::invalid_argument(
                fmt::format("FDMT skew: output size {} < {}", out,
                            m_nbeams * m_plan.get_dmt_size()));
        }
    }

    void build_tables() {
        const auto& pc = m_plan.get_container();
        // Box-mean weights (float) and recipes (packed).
        if (m_smear) {
            auto tables = make_fdmt_box_tables(
                m_plan.get_box_weights(), m_plan.get_box_fraction_bits(),
                m_plan.get_box_mean_bits(), m_search_int);
            m_int_unit  = tables.int_unit;
            m_box_w     = std::move(tables.w_f32);
            m_box_round = std::move(tables.round);
            const SizeType box_max =
                (pc.level0_boxes.empty() ? pc.state_shape[0].dt_max
                                         : pc.level0_max_box_s) +
                1;
            for (const SizeType b : {1, 2, 4, 8, 16}) {
                const SizeType maxval = (SizeType{1} << b) - 1;
                m_prod_u32_by_nbits[b] =
                    m_search_int ? m_search_u32
                                 : box_round_fits_u32(maxval, box_max);
            }
            if (m_nbits < 32) {
                m_prod_u32 = m_prod_u32_by_nbits[m_nbits];
            }
        } else {
            m_int_unit = 1.0F;
            m_prod_u32 = !m_search_int || m_search_u32;
            m_prod_u32_by_nbits.fill(m_prod_u32);
        }
        const auto direct =
            build_fdmt_direct_plan(m_plan, m_level, m_smear, m_box_w);

        const SizeType k      = m_level;
        const SizeType f      = m_fuse;
        const SizeType f_ring = m_fuse;
        m_row_off.assign(m_root + 1, {});
        m_level_len.assign(m_root + 1, 0);
        for (SizeType l = k; l < m_root; ++l) {
            m_row_off[l].assign(pc.state_shape[l].ncoords, SIZE_MAX);
        }

        // Global state offsets for levels f .. root - 1.
        for (SizeType l = f; l < m_root; ++l) {
            const auto n = pc.state_shape[l].ncoords;
            SizeType off = 0;
            for (SizeType r = 0; r < n; ++r) {
                if (!m_win.used(l, r)) {
                    continue;
                }
                m_row_off[l][r] = off;
                off += m_win.spread(l, r) + m_chunk;
            }
            m_level_len[l] = off;
        }

        // Subband search: where each searched row's emitted samples start in
        // its level's window (index 0 is stream sample T - s_hi), and its lag.
        m_emit_off.assign(m_root, {});
        m_emit_lag.assign(m_root, {});
        for (SizeType l = m_search_from; l < m_root; ++l) {
            if (l <= f) {
                throw std::logic_error(
                    "FDMT skew: searched level inside the fused levels");
            }
            const auto n = pc.state_shape[l].ncoords;
            m_emit_off[l].assign(n, 0);
            m_emit_lag[l].assign(n, 0);
            for (SizeType r = 0; r < n; ++r) {
                if (!m_win.used(l, r)) {
                    throw std::logic_error("FDMT skew: unplaced search row");
                }
                const auto lag   = m_win.lag[l][r];
                m_emit_off[l][r] = m_row_off[l][r] + (m_win.s_hi[l][r] - lag);
                m_emit_lag[l][r] = lag;
            }
        }

        // Overlap ring at level f_ring only (zero rings at all other levels).
        {
            const auto n = pc.state_shape[f_ring].ncoords;
            m_ring_f_off.assign(n, SIZE_MAX);
            SizeType off = 0;
            for (SizeType r = 0; r < n; ++r) {
                if (!m_win.used(f_ring, r)) {
                    continue;
                }
                m_ring_f_off[r] = off;
                off += m_win.spread(f_ring, r);
            }
            m_ring_f_floats = off * (m_state_elem / sizeof(float));
        }

        // Local scratch row offsets for levels k .. f - 1 per fused group.
        m_need_back_max    = 0;
        m_sub_stripe_elems = 0;
        m_chan_reach.assign(m_nchans, 0);
        constexpr int64_t kMaxStripeSpan = 16384;
        constexpr SizeType kMaxSubRows   = 1024;
        std::vector<SizeType> sub_ksub_off(direct.subs.size() + 1, 0);
        for (SizeType s_idx = 0; s_idx < direct.subs.size(); ++s_idx) {
            sub_ksub_off[s_idx] = m_subs.size();
            const auto& sub     = direct.subs[s_idx];
            std::vector<KRow> all_rows;
            int64_t sub_need_back = 0;
            for (int32_t i = 0; i < sub.nrows; ++i) {
                const auto row = static_cast<SizeType>(sub.row0 + i);
                if (!m_loc_win.used(k, row)) {
                    continue;
                }
                const auto s_hi = static_cast<int64_t>(m_loc_win.s_hi[k][row]);
                const auto lo   = direct.leaf_off[row];
                const auto hi   = direct.leaf_off[row + 1];
                int64_t ext     = 0;
                for (auto m = lo; m < hi; ++m) {
                    const auto& lf   = direct.leaves[static_cast<SizeType>(m)];
                    const int64_t le = static_cast<int64_t>(lf.shift + lf.s);
                    ext              = std::max(ext, le);
                    const auto c     = static_cast<SizeType>(sub.c0 + lf.c);
                    m_chan_reach[c]  = std::max(m_chan_reach[c], s_hi + le);
                }
                sub_need_back           = std::max(sub_need_back, s_hi + ext);
                const bool at_f         = (f_ring == k);
                const SizeType carry_sp = at_f ? m_win.spread(k, row) : 0;
                const SizeType loc_sp   = at_f ? 0 : m_loc_win.spread(k, row);
                all_rows.push_back(
                    {.row      = static_cast<uint32_t>(row),
                     .out      = 0,
                     .ring_off = at_f ? static_cast<uint32_t>(m_ring_f_off[row])
                                      : kOpNone,
                     .spread   = static_cast<uint32_t>(carry_sp),
                     .local_spread = static_cast<uint32_t>(loc_sp),
                     .s_start      = static_cast<int32_t>(s_hi),
                     .leaf_lo      = 0,
                     .leaf_hi      = 0});
            }
            m_need_back_max = std::max(m_need_back_max, sub_need_back);
            std::vector<int64_t> min_j(static_cast<SizeType>(sub.nc),
                                       INT64_MAX);
            std::vector<int64_t> max_j(static_cast<SizeType>(sub.nc), 0);
            SizeType r_begin      = 0;
            const auto flush_ksub = [&](SizeType r_end) {
                KSub ks{
                    .c0   = sub.c0,
                    .nc   = sub.nc,
                    .rows = std::vector<KRow>(
                        all_rows.begin() + static_cast<std::ptrdiff_t>(r_begin),
                        all_rows.begin() + static_cast<std::ptrdiff_t>(r_end)),
                    .spans =
                        std::vector<StripeSpan>(static_cast<SizeType>(sub.nc)),
                };
                SizeType p_off = 0;
                for (int32_t ci = 0; ci < sub.nc; ++ci) {
                    const auto uci = static_cast<SizeType>(ci);
                    if (min_j[uci] > max_j[uci]) {
                        ks.spans[uci] = {.j0 = 0, .len = 0, .p_off = p_off};
                        continue;
                    }
                    const auto len =
                        static_cast<SizeType>(max_j[uci] - min_j[uci]);
                    ks.spans[uci] = {
                        .j0 = min_j[uci], .len = len, .p_off = p_off};
                    p_off += len + 1;
                }
                m_sub_stripe_elems = std::max(m_sub_stripe_elems, p_off);
                for (auto& kr : ks.rows) {
                    kr.leaf_lo    = static_cast<uint32_t>(m_leaves.size());
                    const auto lo = direct.leaf_off[kr.row];
                    const auto hi = direct.leaf_off[kr.row + 1];
                    for (auto m = lo; m < hi; ++m) {
                        const auto& lf =
                            direct.leaves[static_cast<SizeType>(m)];
                        const auto c = static_cast<SizeType>(sub.c0 + lf.c);
                        const int64_t a =
                            m_chan_reach[c] - kr.s_start - lf.shift + 1;
                        const int64_t b = a - lf.s - 1;
                        const auto& sp  = ks.spans[static_cast<SizeType>(lf.c)];
                        const int64_t comp_b =
                            static_cast<int64_t>(sp.p_off) + (b - sp.j0);
                        const int64_t comp_a = comp_b + lf.s + 1;
                        m_leaves.push_back({.a = static_cast<int32_t>(comp_a),
                                            .b = static_cast<int32_t>(comp_b),
                                            .s = lf.s,
                                            .w = lf.w});
                    }
                    kr.leaf_hi = static_cast<uint32_t>(m_leaves.size());
                }
                m_subs.push_back(std::move(ks));
                std::fill(min_j.begin(), min_j.end(), INT64_MAX);
                std::fill(max_j.begin(), max_j.end(), int64_t{0});
                r_begin = r_end;
            };
            for (SizeType ri = 0; ri < all_rows.size(); ++ri) {
                const auto& kr = all_rows[ri];
                const auto lo  = direct.leaf_off[kr.row];
                const auto hi  = direct.leaf_off[kr.row + 1];
                const auto rlen =
                    static_cast<int64_t>(m_chunk + kr.local_spread);
                const int64_t limit =
                    std::max<int64_t>(kMaxStripeSpan, rlen + 4096);
                bool split = (ri - r_begin >= kMaxSubRows);
                if (ri > r_begin && !split) {
                    for (auto m = lo; m < hi; ++m) {
                        const auto& lf =
                            direct.leaves[static_cast<SizeType>(m)];
                        const auto c = static_cast<SizeType>(sub.c0 + lf.c);
                        const int64_t a =
                            m_chan_reach[c] - kr.s_start - lf.shift + 1;
                        const int64_t b = a - lf.s - 1;
                        const auto uci  = static_cast<SizeType>(lf.c);
                        if (std::max(max_j[uci], a - 1 + rlen) -
                                std::min(min_j[uci], b) >
                            limit) {
                            split = true;
                            break;
                        }
                    }
                }
                if (split) {
                    flush_ksub(ri);
                }
                for (auto m = lo; m < hi; ++m) {
                    const auto& lf = direct.leaves[static_cast<SizeType>(m)];
                    const auto c   = static_cast<SizeType>(sub.c0 + lf.c);
                    const int64_t a =
                        m_chan_reach[c] - kr.s_start - lf.shift + 1;
                    const int64_t b = a - lf.s - 1;
                    if (b < 0) {
                        throw std::logic_error("FDMT skew: leaf before ring");
                    }
                    const auto uci = static_cast<SizeType>(lf.c);
                    min_j[uci]     = std::min(min_j[uci], b);
                    max_j[uci]     = std::max(max_j[uci], a - 1 + rlen);
                }
            }
            if (r_begin < all_rows.size() || all_rows.empty()) {
                flush_ksub(all_rows.size());
            }
        }
        sub_ksub_off[direct.subs.size()] = m_subs.size();

        const SizeType stripe_elem = m_ring_elem == sizeof(float) ? 8 : 4;
        const SizeType one_sub_stripe_bytes = m_sub_stripe_elems * stripe_elem;
        SizeType max_loc_sp                 = 0;
        for (SizeType l = k; l < f_ring; ++l) {
            max_loc_sp = std::max(max_loc_sp, m_loc_win.stats(l).max_spread);
        }
        if (f > k && f_ring == f && m_chunk > 512 && max_loc_sp <= 128 &&
            one_sub_stripe_bytes <= (SizeType{512} << 10)) {
            m_tile        = 512;
            m_stripe_subs = SizeType{1} << (f - k);
        } else {
            m_tile        = m_chunk;
            m_stripe_subs = 1;
        }

        m_half0_len = 0;
        m_half1_len = 0;
        for (SizeType l = f; l < m_root; ++l) {
            if (l % 2 == 0) {
                m_half0_len = std::max(m_half0_len, m_level_len[l]);
            } else {
                m_half1_len = std::max(m_half1_len, m_level_len[l]);
            }
        }
        const SizeType root_chunk_len =
            pc.state_shape[m_root].ncoords * m_chunk;
        if (m_root % 2 == 0) {
            m_half0_len = std::max(m_half0_len, root_chunk_len);
        } else {
            m_half1_len = std::max(m_half1_len, root_chunk_len);
        }

        m_half0_len = ((m_half0_len + 15) / 16) * 16;
        m_half1_len = ((m_half1_len + 15) / 16) * 16;

        m_group_a_elems = 0;
        m_group_b_elems = 0;
        m_group_in_idle = false;
        m_group_batches.clear();
        if (f > k) {
            const SizeType ngroups = pc.state_shape[f].nchans;
            std::vector<SizeType> need_a(ngroups, 0);
            std::vector<SizeType> need_b(ngroups, 0);
            std::vector<SizeType> out_end(ngroups, 0);
            for (SizeType g = 0; g < ngroups; ++g) {
                const auto [fcb, fce] = fdmt_group_coords(pc, f, g, f);
                SizeType f_end        = (g > 0) ? out_end[g - 1] : SizeType{0};
                for (SizeType r = fcb; r < fce; ++r) {
                    if (m_win.used(f, r)) {
                        f_end = m_row_off[f][r] + m_win.spread(f, r) + m_chunk;
                    }
                }
                out_end[g] = f_end;
                for (SizeType l = k; l < f; ++l) {
                    const auto [cb, ce] = fdmt_group_coords(pc, f, g, l);
                    SizeType off        = 0;
                    for (SizeType r = cb; r < ce; ++r) {
                        const bool used = (l < f_ring) ? m_loc_win.used(l, r)
                                                       : m_win.used(l, r);
                        if (used) {
                            const SizeType sp = (l < f_ring)
                                                    ? m_loc_win.spread(l, r)
                                                    : m_win.spread(l, r);
                            off += sp + m_tile;
                        }
                    }
                    if ((l - k) % 2 == 0) {
                        need_a[g] = std::max(need_a[g], off);
                    } else {
                        need_b[g] = std::max(need_b[g], off);
                    }
                }
                m_group_a_elems = std::max(m_group_a_elems, need_a[g]);
                m_group_b_elems = std::max(m_group_b_elems, need_b[g]);
            }
            m_group_a_bytes = ((m_group_a_elems * m_state_elem) + 63) / 64 * 64;
            m_group_b_bytes = ((m_group_b_elems * m_state_elem) + 63) / 64 * 64;
            const SizeType group_bytes = m_group_a_bytes + m_group_b_bytes;
            const SizeType nt          = static_cast<SizeType>(m_nthreads);
            const SizeType out_cap = (f % 2 == 0) ? m_half0_len : m_half1_len;
            SizeType idle_cap = ((f + 1) % 2 == 0) ? m_half0_len : m_half1_len;
            constexpr SizeType kIdleGroupThreshold = SizeType{64} << 20;
            constexpr SizeType kIdleGroupMax       = SizeType{768} << 20;
            m_group_in_idle =
                (nt * group_bytes > kIdleGroupThreshold) &&
                (nt * group_bytes <=
                 std::max(idle_cap * m_state_elem, kIdleGroupMax));
            if (m_group_in_idle) {
                const SizeType need_idle = (nt * group_bytes) / m_state_elem;
                if ((f + 1) % 2 == 0) {
                    m_half0_len = std::max(m_half0_len, need_idle);
                } else {
                    m_half1_len = std::max(m_half1_len, need_idle);
                }
            }
            constexpr SizeType kSharedGroupThreshold = SizeType{256} << 20;
            m_shared_group = !m_group_in_idle && (m_tile == m_chunk) &&
                             ((nt * group_bytes > kSharedGroupThreshold) ||
                              (group_bytes > (SizeType{64} << 20)));
            std::vector<SizeType> base_a(ngroups, 0);
            std::vector<SizeType> base_b(ngroups, 0);
            if (m_shared_group) {
                for (SizeType g = 0; g < ngroups; ++g) {
                    const bool fit_idle   = (need_a[g] + need_b[g] <= idle_cap);
                    const bool fit_b_tail = (need_a[g] <= idle_cap) &&
                                            (out_end[g] + need_b[g] <= out_cap);
                    const bool fit_a_tail = (need_b[g] <= idle_cap) &&
                                            (out_end[g] + need_a[g] <= out_cap);
                    if (!fit_idle && !fit_b_tail && !fit_a_tail) {
                        idle_cap = std::max(idle_cap, need_a[g] + need_b[g]);
                    }
                }
                if ((f + 1) % 2 == 0) {
                    m_half0_len = std::max(m_half0_len, idle_cap);
                } else {
                    m_half1_len = std::max(m_half1_len, idle_cap);
                }
                constexpr SizeType kL3BatchBytes = SizeType{24} << 20;
                const SizeType l3_cap            = kL3BatchBytes / m_state_elem;
                const auto can_fit = [&](SizeType end_f, SizeType sa,
                                         SizeType sb) {
                    return (sa + sb <= idle_cap) ||
                           (sa <= idle_cap && end_f + sb <= out_cap) ||
                           (sb <= idle_cap && end_f + sa <= out_cap);
                };
                const auto push_batch = [&](SizeType lo, SizeType hi,
                                            SizeType sa, SizeType sb) {
                    GroupBatch gb{};
                    gb.g_lo              = lo;
                    gb.g_hi              = hi;
                    gb.in_l3             = (sa + sb <= l3_cap);
                    const SizeType end_f = out_end[hi - 1];
                    if (sa + sb <= idle_cap) {
                        gb.a_off = 0;
                        gb.b_off = sa;
                    } else if (sa <= idle_cap && end_f + sb <= out_cap) {
                        gb.a_off         = 0;
                        gb.b_off         = out_cap - sb;
                        gb.b_in_out_tail = true;
                    } else {
                        gb.a_off         = out_cap - sa;
                        gb.b_off         = 0;
                        gb.a_in_out_tail = true;
                    }
                    m_group_batches.push_back(gb);
                };
                SizeType g_lo  = 0;
                SizeType sum_a = 0;
                SizeType sum_b = 0;
                for (SizeType g = 0; g < ngroups; ++g) {
                    if (g > g_lo && !can_fit(out_end[g], sum_a + need_a[g],
                                             sum_b + need_b[g])) {
                        push_batch(g_lo, g, sum_a, sum_b);
                        g_lo  = g;
                        sum_a = 0;
                        sum_b = 0;
                    }
                    base_a[g] = sum_a;
                    base_b[g] = sum_b;
                    sum_a += need_a[g];
                    sum_b += need_b[g];
                }
                if (g_lo < ngroups) {
                    push_batch(g_lo, ngroups, sum_a, sum_b);
                }
            }
            for (SizeType g = 0; g < ngroups; ++g) {
                for (SizeType l = k; l < f; ++l) {
                    const auto [cb, ce] = fdmt_group_coords(pc, f, g, l);
                    SizeType off = ((l - k) % 2 == 0) ? base_a[g] : base_b[g];
                    for (SizeType r = cb; r < ce; ++r) {
                        const bool used = (l < f_ring) ? m_loc_win.used(l, r)
                                                       : m_win.used(l, r);
                        if (!used) {
                            continue;
                        }
                        m_row_off[l][r]   = off;
                        const SizeType sp = (l < f_ring)
                                                ? m_loc_win.spread(l, r)
                                                : m_win.spread(l, r);
                        off += sp + m_tile;
                    }
                }
            }
        } else {
            m_group_a_bytes = 0;
            m_group_b_bytes = 0;
            m_shared_group  = false;
        }
        for (auto& ks : m_subs) {
            for (auto& kr : ks.rows) {
                kr.out =
                    static_cast<uint32_t>(m_row_off[k][kr.row] + kr.spread);
            }
        }
        m_ring_len = static_cast<SizeType>(m_need_back_max) + m_chunk;
        m_chan_ring_len.resize(m_nchans);
        m_chan_ring_off.resize(m_nchans + 1);
        m_chan_ring_off[0] = 0;
        for (SizeType c = 0; c < m_nchans; ++c) {
            m_chan_ring_len[c] =
                static_cast<SizeType>(m_chan_reach[c]) + m_chunk;
            m_chan_ring_off[c + 1] = m_chan_ring_off[c] + m_chan_ring_len[c];
        }

        // Build fused groups for levels K .. F, and ops for K+1 .. root.
        m_ops.assign(m_root + 1, {});
        if (f == k) {
            m_groups.resize(m_subs.size());
            for (SizeType g = 0; g < m_subs.size(); ++g) {
                m_groups[g].sub_lo = g;
                m_groups[g].sub_hi = g + 1;
            }
        } else {
            const SizeType ngroups = pc.state_shape[f].nchans;
            m_groups.resize(ngroups);
            for (SizeType g = 0; g < ngroups; ++g) {
                auto& fg                = m_groups[g];
                const auto [s_lo, s_hi] = fdmt_group_subbands(pc, f, g, k);
                fg.sub_lo               = sub_ksub_off[s_lo];
                fg.sub_hi               = sub_ksub_off[s_hi];
                fg.op_lo.assign(f + 1, 0);
                fg.op_hi.assign(f + 1, 0);
                for (SizeType l = k + 1; l <= f; ++l) {
                    fg.op_lo[l]          = m_ops[l].size();
                    const auto stride_in = pc.state_shape[l - 1].nsamps;
                    const auto [cb, ce]  = fdmt_group_coords(pc, f, g, l);
                    const bool at_ring   = (l == f_ring);
                    const bool post_ring = (l > f_ring);
                    for (SizeType r = cb; r < ce; ++r) {
                        const bool used =
                            post_ring ? m_win.used(l, r) : m_loc_win.used(l, r);
                        if (!used) {
                            continue;
                        }
                        const auto& c = pc.coordinates[l][r];
                        const auto s_ref =
                            post_ring ? m_win.s_hi[l][r] : m_loc_win.s_hi[l][r];
                        const auto& prev_shi = post_ring
                                                   ? m_win.s_hi[l - 1]
                                                   : m_loc_win.s_hi[l - 1];
                        const auto t         = c.tail_buf_offset / stride_in;
                        Op op{};
                        op.spread = static_cast<uint32_t>(
                            at_ring ? m_win.spread(l, r) : 0);
                        op.local_spread = static_cast<uint32_t>(
                            post_ring ? m_win.spread(l, r)
                                      : (at_ring ? 0 : m_loc_win.spread(l, r)));
                        op.out =
                            static_cast<uint32_t>(m_row_off[l][r] + op.spread);
                        op.ring_off =
                            at_ring ? static_cast<uint32_t>(m_ring_f_off[r])
                                    : kOpNone;
                        if (prev_shi[t] < s_ref) {
                            throw std::logic_error("FDMT skew: local tail");
                        }
                        op.tail = static_cast<uint32_t>(m_row_off[l - 1][t] +
                                                        (prev_shi[t] - s_ref));
                        if (c.head_buf_offset == SIZE_MAX) {
                            op.head = kOpNone;
                        } else {
                            const auto h = c.head_buf_offset / stride_in;
                            if (prev_shi[h] < s_ref + c.delay) {
                                throw std::logic_error("FDMT skew: local head");
                            }
                            op.head = static_cast<uint32_t>(
                                m_row_off[l - 1][h] +
                                (prev_shi[h] - s_ref - c.delay));
                        }
                        m_ops[l].push_back(op);
                    }
                    fg.op_hi[l] = m_ops[l].size();
                }
            }
        }

        // Tile mode keeps one running-sum stripe per level-K subband of a
        // group; a subband split (row or span limits) adds subbands, so size
        // the stripes for the largest group rather than 2^(F-K).
        if (m_stripe_subs > 1) {
            for (const auto& fg : m_groups) {
                m_stripe_subs = std::max(m_stripe_subs, fg.sub_hi - fg.sub_lo);
            }
        }

        // Global levels F+1 .. root: compute full window n + spread(l, row),
        // no overlap rings needed.
        for (SizeType l = f + 1; l <= m_root; ++l) {
            const auto stride_in = pc.state_shape[l - 1].nsamps;
            for (const auto& c : pc.coordinates[l]) {
                const auto row = c.buf_offset / pc.state_shape[l].nsamps;
                if (!m_win.used(l, row)) {
                    continue;
                }
                const auto s_hi = m_win.s_hi[l][row];
                const auto t    = c.tail_buf_offset / stride_in;
                Op op{};
                op.out =
                    l == m_root ? 0U : static_cast<uint32_t>(m_row_off[l][row]);
                op.ring_off     = kOpNone;
                op.spread       = 0;
                op.local_spread = static_cast<uint32_t>(
                    l == m_root ? 0 : m_win.spread(l, row));
                op.row = static_cast<uint32_t>(row);
                if (m_win.s_hi[l - 1][t] < s_hi) {
                    throw std::logic_error("FDMT skew: tail window");
                }
                op.tail = static_cast<uint32_t>(m_row_off[l - 1][t] +
                                                (m_win.s_hi[l - 1][t] - s_hi));
                if (c.head_buf_offset == SIZE_MAX) {
                    op.head = kOpNone;
                } else {
                    const auto h = c.head_buf_offset / stride_in;
                    if (m_win.s_hi[l - 1][h] < s_hi + c.delay) {
                        throw std::logic_error("FDMT skew: head window");
                    }
                    op.head = static_cast<uint32_t>(
                        m_row_off[l - 1][h] +
                        (m_win.s_hi[l - 1][h] - s_hi - c.delay));
                }
                m_ops[l].push_back(op);
            }
        }
    }

    /// Sizes every working buffer (memory_usage()) without allocating.
    void plan_buffers() {
        // The compact tables (Op, KRow, Leaf) hold 32-bit offsets.
        constexpr SizeType kU32 = UINT32_MAX;
        if (m_half0_len > kU32 || m_half1_len > kU32 ||
            m_ring_f_floats > kU32 || m_group_a_elems > kU32 ||
            m_group_b_elems > kU32 ||
            m_stripe_subs * m_sub_stripe_elems >
                static_cast<SizeType>(INT32_MAX)) {
            throw SkewLayoutTooLarge(
                "FDMT skew: plan too large for 32-bit table offsets");
        }
        // Sized for 8-byte (double) running sums whatever the ring's type:
        // a packed ring widened to float by non-integer input switches
        // level K to double sums (level_k_for) without reallocating.
        constexpr SizeType kStripeElem = sizeof(double);
        m_stripe_bytes =
            ((m_stripe_subs * m_sub_stripe_elems * kStripeElem) + 63) / 64 * 64;
        const SizeType group_bytes = m_group_a_bytes + m_group_b_bytes;
        const SizeType nt          = static_cast<SizeType>(m_nthreads);
        if (m_shared_group || m_group_in_idle) {
            m_thread_scratch_bytes = m_stripe_bytes;
        } else {
            m_thread_scratch_bytes = m_stripe_bytes + group_bytes;
        }
        const SizeType elem_scale = m_state_elem / sizeof(float);
        // The float ring of float-built engines is allocated by the first
        // execute() (ensure_ring); it is counted here all the same.
        m_mem.ring    = m_nbeams * m_chan_ring_off[m_nchans] * m_ring_elem;
        m_mem.stripes = nt * m_thread_scratch_bytes;
        m_mem.state = m_state_slots * (m_half0_len + m_half1_len) * elem_scale *
                      sizeof(float);
        m_mem.rings = m_nbeams * m_ring_f_floats * sizeof(float);
        m_stream_pos = 0;
    }

    /// Calls f(T{}) with the ring's sample type for element size `elem`.
    template <typename F> static void ring_dispatch(SizeType elem, F&& f) {
        if (elem == sizeof(float)) {
            f(float{});
        } else if (elem == 2) {
            f(uint16_t{});
        } else {
            f(uint8_t{});
        }
    }

    void alloc_ring(SizeType elem) {
        m_ring_elem = elem;
        m_ring.assign(m_nbeams * m_chan_ring_off[m_nchans] * elem, m_nthreads);
        m_mem.ring = m_ring.size();
    }

    /// Re-types the ring to a wider sample type, keeping every sample (and
    /// so the stream history) in place.
    void widen_ring(SizeType elem) {
        const SizeType tot = m_nbeams * m_chan_ring_off[m_nchans];
        FDMTLargeArray<std::byte> wide;
        wide.assign(tot * elem, m_nthreads);
        ring_dispatch(m_ring_elem, [&](auto from_tag) {
            using From      = decltype(from_tag);
            const auto* src = reinterpret_cast<const From*>(m_ring.data());
            ring_dispatch(elem, [&](auto to_tag) {
                using To  = decltype(to_tag);
                auto* dst = reinterpret_cast<To*>(wide.data());
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
                for (SizeType i = 0; i < tot; ++i) {
                    dst[i] = static_cast<To>(src[i]);
                }
            });
        });
        m_ring.swap(wide);
        m_ring_elem = elem;
        m_mem.ring  = m_ring.size();
    }

    /// The ring holds the input's samples exactly: allocated on first use
    /// with the input's sample type, widened (never reset) when a wider
    /// input type arrives; narrower input is converted on write. The stream
    /// history survives any change of input type.
    void ensure_ring(SizeType ring_elem) {
        if (m_ring.empty()) {
            alloc_ring(ring_elem);
        } else if (ring_elem > m_ring_elem) {
            widen_ring(ring_elem);
        }
    }

    static constexpr uint64_t kHistMagic   = kFDMTSkewHistMagic; // "SK"
    static constexpr uint64_t kHistVersion = 1;
    /// A packed history word holds an exact integer below 2^24.
    static constexpr float kHistWordRange = 16777216.0F;

    /// Saved ring words for a ring of `elem`-byte samples: one float per
    /// sample for a float ring; for 8- and 16-bit rings, groups of three
    /// samples packed into one (8-bit) or two (16-bit) 24-bit words.
    [[nodiscard]] SizeType hist_ring_words(SizeType elem) const noexcept {
        const SizeType tot = m_nbeams * m_chan_ring_off[m_nchans];
        if (elem == sizeof(float)) {
            return tot;
        }
        return ((tot + 2) / 3) * elem;
    }
    [[nodiscard]] SizeType history_size_for(SizeType elem) const noexcept {
        return kHistHeader + hist_ring_words(elem) +
               (m_nbeams * m_ring_f_floats);
    }

    template <typename T>
    void pack_history(const T* src, float* words) const noexcept {
        constexpr SizeType kBits = 8 * sizeof(T);
        constexpr SizeType kW    = sizeof(T); // words per group of three
        const SizeType tot       = m_nbeams * m_chan_ring_off[m_nchans];
        const SizeType ng        = (tot + 2) / 3;
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
        for (SizeType q = 0; q < ng; ++q) {
            const SizeType i0 = q * 3;
            const SizeType m  = std::min<SizeType>(3, tot - i0);
            uint64_t v        = 0;
            for (SizeType j = 0; j < m; ++j) {
                v |= static_cast<uint64_t>(src[i0 + j]) << (kBits * j);
            }
            for (SizeType k = 0; k < kW; ++k) {
                words[(q * kW) + k] =
                    static_cast<float>((v >> (24 * k)) & 0xFFFFFFU);
            }
        }
    }

    /// Unpacks `S`-wide saved samples into a ring of type T (S or wider).
    template <typename S, typename T>
    void unpack_history(const float* words, T* dst) const noexcept {
        constexpr SizeType kBits = 8 * sizeof(S);
        constexpr SizeType kW    = sizeof(S);
        constexpr uint64_t kMask = (uint64_t{1} << kBits) - 1;
        const SizeType tot       = m_nbeams * m_chan_ring_off[m_nchans];
        const SizeType ng        = (tot + 2) / 3;
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
        for (SizeType q = 0; q < ng; ++q) {
            uint64_t v = 0;
            for (SizeType k = 0; k < kW; ++k) {
                v |= static_cast<uint64_t>(words[(q * kW) + k]) << (24 * k);
            }
            const SizeType i0 = q * 3;
            const SizeType m  = std::min<SizeType>(3, tot - i0);
            for (SizeType j = 0; j < m; ++j) {
                dst[i0 + j] = static_cast<T>((v >> (kBits * j)) & kMask);
            }
        }
    }

    /// Identifies the saved-history layout: everything that sizes or
    /// places the causal rings and the level-F carry ring.
    [[nodiscard]] uint64_t layout_hash() const noexcept {
        uint64_t h     = 1469598103934665603ULL;
        const auto mix = [&](uint64_t v) {
            for (int i = 0; i < 8; ++i) {
                h = (h ^ ((v >> (8 * i)) & 0xFFU)) * 1099511628211ULL;
            }
        };
        mix(m_nchans);
        mix(m_level);
        mix(m_fuse);
        mix(m_fuse); // historical ring-level slot (keeps saved hashes stable)
        mix(m_chunk);
        mix(m_search_from);
        mix(m_smear ? 1 : 0);
        if (const double cd = m_plan.get_chan_dm(); cd != 0.0) {
            mix(std::bit_cast<uint64_t>(cd)); // other level-0 boxes
        }
        mix(m_state_elem);
        mix(m_ring_f_floats);
        if (m_nbeams > 1) {
            mix(m_nbeams);
        }
        for (SizeType c = 0; c < m_nchans; ++c) {
            mix(m_chan_ring_len[c]);
        }
        for (const auto off : m_ring_f_off) {
            mix(off);
        }
        return h;
    }

    /// Samples back from the current position that any channel reads.
    [[nodiscard]] SizeType max_reach() const noexcept {
        int64_t r = 0;
        for (const auto v : m_chan_reach) {
            r = std::max(r, v);
        }
        return static_cast<SizeType>(r);
    }

    /// Float input takes the exact integer running sums only when the block
    /// and every ring sample a row can still read are integers: non-integer
    /// input stays within reach for max_reach() samples after it ends.
    /// Packed input into a float ring likewise stays on double sums while
    /// any negative, fractional or > 65535 float sample remains in reach.
    struct BlockKind {
        bool int_block{false}; ///< float block of exact small integers
        bool u16_block{false}; ///< float block of exact integers in [0, 65535]
        bool int_sums{false};  ///< ... and no non-integer history in reach
    };
    [[nodiscard]] BlockKind block_kind(const Input& in) const noexcept {
        BlockKind k;
        if (in.f32 != nullptr) {
            // Zeros are exact integers, as scan_float_block() finds them.
            if (in.zero) {
                k.int_block = true;
                k.u16_block = true;
            } else {
                const auto scan =
                    scan_float_block(in.f32, std::min(in.n_valid, m_nsamps));
                k.int_block = scan.signed_int;
                k.u16_block = scan.unsigned_u16;
            }
            k.int_sums = k.int_block && m_stream_pos >= m_nonint_until;
        }
        return k;
    }
    void end_block(const Input& in, const BlockKind& k) noexcept {
        if (in.f32 != nullptr) {
            if (!k.int_block) {
                m_nonint_until = m_stream_pos + max_reach();
            }
            if (!k.u16_block) {
                m_nonpacked_until = m_stream_pos + max_reach();
            }
        }
    }

    // ---- execution -------------------------------------------------------

    void run(const Input& in, float* dmt) {
        ensure_ring(in.ring_elem);
        if (in.packed != nullptr && m_smear) {
            m_prod_u32 = m_prod_u32_by_nbits[in.nbits];
        }
        // Float input holding integers (a filterbank) takes the exact
        // integer running sums of the packed path, at half the stripe
        // bytes; anything else takes double sums.
        const BlockKind kind    = block_kind(in);
        const SizeType dmt_beam = m_plan.get_dmt_size();
        const SizeType pos0     = m_stream_pos;
        const auto run_beam     = [&](SizeType beam, SizeType slot,
                                      int inner_threads, int scratch_slot) {
            Input bin = in;
            if (bin.f32 != nullptr) {
                bin.f32 += beam * m_nchans * m_nsamps;
            }
            if (bin.packed != nullptr) {
                bin.packed += beam * m_nchans * bin.row_bytes;
            }
            if (bin.keep != nullptr) {
                bin.keep += beam * m_nchans;
            }
            float* dmt_b = dmt + (beam * dmt_beam);
            SizeType pos = pos0;
            for (SizeType t0 = 0; t0 < m_nsamps; t0 += m_chunk) {
                const SizeType n = std::min(m_chunk, m_nsamps - t0);
                write_ring(beam, bin, t0, n, pos, inner_threads, scratch_slot);
                level_k_for<float>(beam, slot, bin, kind, n, pos, inner_threads,
                                   scratch_slot);
                for (SizeType l = m_fuse + 1; l <= m_root; ++l) {
                    merge_level<float>(slot, l, n, dmt_b, t0, inner_threads);
                }
                pos += n;
            }
        };
        const SizeType nt  = static_cast<SizeType>(m_nthreads);
        const SizeType rem = m_nbeams % nt;
        const SizeType nc =
            m_coarse_beams ? ((2 * rem >= nt) ? m_nbeams : (m_nbeams - rem))
                           : 0;
        if (nc > 0) {
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
            for (SizeType beam = 0; beam < nc; ++beam) {
                const int tid = omp_get_thread_num();
                run_beam(beam, static_cast<SizeType>(tid), 1, tid);
            }
        }
        for (SizeType beam = nc; beam < m_nbeams; ++beam) {
            run_beam(beam, 0, m_nthreads, -1);
        }
        m_stream_pos = pos0 + m_nsamps;
        end_block(in, kind);
    }

    /// Level-K evaluation for the ring's sample type and this block's input:
    /// packed input takes the integer running sums and the rounded packed
    /// box means whatever the ring type; float input (always a float ring)
    /// takes integer sums when exact (BlockKind), else double sums.
    template <typename StateT>
    void level_k_for(SizeType beam,
                     SizeType slot,
                     const Input& in,
                     const BlockKind& kind,
                     SizeType n,
                     SizeType stream_pos,
                     int inner_threads,
                     int scratch_slot) {
        if (m_ring_elem == sizeof(float)) {
            if constexpr (std::is_same_v<StateT, float>) {
                if (in.packed != nullptr && stream_pos >= m_nonpacked_until) {
                    level_k<float, uint32_t, true, float>(
                        beam, slot, n, stream_pos, inner_threads, scratch_slot);
                } else if (in.packed == nullptr && kind.int_sums) {
                    level_k<float, uint32_t, false, float>(
                        beam, slot, n, stream_pos, inner_threads, scratch_slot);
                } else {
                    level_k<float, double, false, float>(
                        beam, slot, n, stream_pos, inner_threads, scratch_slot);
                }
            } else {
                throw std::logic_error(
                    "FDMT skew: integer search needs a packed ring");
            }
        } else if (m_ring_elem == 2) {
            level_k<uint16_t, uint32_t, true, StateT>(
                beam, slot, n, stream_pos, inner_threads, scratch_slot);
        } else {
            level_k<uint8_t, uint32_t, true, StateT>(
                beam, slot, n, stream_pos, inner_threads, scratch_slot);
        }
    }

    void run_search(const Input& in, FDMTSearchSink& sink) {
        ensure_ring(in.ring_elem);
        if (in.packed != nullptr && m_smear) {
            m_prod_u32 = m_prod_u32_by_nbits[in.nbits];
        }
        const BlockKind kind = block_kind(in);
        const SizeType pos0  = m_stream_pos;
        const auto run_beam  = [&](SizeType beam, SizeType slot,
                                   int inner_threads, int scratch_slot) {
            Input bin = in;
            if (!bin.zero) {
                if (bin.f32 != nullptr) {
                    bin.f32 += beam * m_nchans * m_nsamps;
                }
                if (bin.packed != nullptr) {
                    bin.packed += beam * m_nchans * bin.row_bytes;
                }
                if (bin.keep != nullptr) {
                    bin.keep += beam * m_nchans;
                }
            }
            SizeType pos = pos0;
            for (SizeType t0 = 0; t0 < m_nsamps; t0 += m_chunk) {
                const SizeType n = std::min(m_chunk, m_nsamps - t0);
                write_ring(beam, bin, t0, n, pos, inner_threads, scratch_slot);
                if (!m_search_int) {
                    level_k_for<float>(beam, slot, bin, kind, n, pos,
                                       inner_threads, scratch_slot);
                    for (SizeType l = m_fuse + 1; l <= m_root; ++l) {
                        merge_level<float>(slot, l, n, nullptr, 0,
                                           inner_threads);
                        if (l >= m_search_from && l < m_root) {
                            consume_level(sink, l, n, pos, beam, scratch_slot,
                                          {.state = half<float>(l, slot)});
                        }
                    }
                    sink.consume(m_root, {.state = half<float>(m_root, slot),
                                          .row_stride        = m_chunk,
                                          .beam_stride       = 0,
                                          .nsamps            = n,
                                          .sample_begin      = pos,
                                          .materialized_root = true,
                                          .beam_begin        = beam,
                                          .beam_count        = 1,
                                          .scratch_slot      = scratch_slot});
                } else if (m_search_u32) {
                    level_k_for<uint32_t>(beam, slot, bin, kind, n, pos,
                                          inner_threads, scratch_slot);
                    for (SizeType l = m_fuse + 1; l <= m_root; ++l) {
                        merge_level<uint32_t>(slot, l, n, nullptr, 0,
                                              inner_threads);
                        if (l >= m_search_from && l < m_root) {
                            consume_level(
                                sink, l, n, pos, beam, scratch_slot,
                                {.integer32_state = half<uint32_t>(l, slot)});
                        }
                    }
                    sink.consume(m_root, {.row_stride        = m_chunk,
                                          .beam_stride       = 0,
                                          .nsamps            = n,
                                          .sample_begin      = pos,
                                          .materialized_root = true,
                                          .beam_begin        = beam,
                                          .beam_count        = 1,
                                          .integer32_state =
                                              half<uint32_t>(m_root, slot),
                                          .scratch_slot = scratch_slot});
                } else {
                    level_k_for<uint64_t>(beam, slot, bin, kind, n, pos,
                                          inner_threads, scratch_slot);
                    for (SizeType l = m_fuse + 1; l <= m_root; ++l) {
                        merge_level<uint64_t>(slot, l, n, nullptr, 0,
                                              inner_threads);
                        if (l >= m_search_from && l < m_root) {
                            consume_level(
                                sink, l, n, pos, beam, scratch_slot,
                                {.integer_state = half<uint64_t>(l, slot)});
                        }
                    }
                    sink.consume(m_root,
                                 {.row_stride        = m_chunk,
                                  .beam_stride       = 0,
                                  .nsamps            = n,
                                  .sample_begin      = pos,
                                  .materialized_root = true,
                                  .beam_begin        = beam,
                                  .beam_count        = 1,
                                  .integer_state = half<uint64_t>(m_root, slot),
                                  .scratch_slot  = scratch_slot});
                }
                pos += n;
            }
        };
        const SizeType nt  = static_cast<SizeType>(m_nthreads);
        const SizeType rem = m_nbeams % nt;
        const SizeType nc =
            m_coarse_beams ? ((2 * rem >= nt) ? m_nbeams : (m_nbeams - rem))
                           : 0;
        if (nc > 0) {
#pragma omp parallel for num_threads(m_nthreads) schedule(static)
            for (SizeType beam = 0; beam < nc; ++beam) {
                const int tid = omp_get_thread_num();
                run_beam(beam, static_cast<SizeType>(tid), 1, tid);
            }
        }
        for (SizeType beam = nc; beam < m_nbeams; ++beam) {
            run_beam(beam, 0, m_nthreads, -1);
        }
        m_stream_pos = pos0 + m_nsamps;
        end_block(in, kind);
    }

    /// Hands searched level l (lagged rows, see compute_skew_windows) to the
    /// sink. The merge timing of the levels above it counts as merges.
    void consume_level(FDMTSearchSink& sink,
                       SizeType l,
                       SizeType n,
                       SizeType stream_pos,
                       SizeType beam,
                       int scratch_slot,
                       FDMTSearchInput in) {
        in.row_stride        = m_chunk;
        in.beam_stride       = 0;
        in.nsamps            = n;
        in.sample_begin      = stream_pos;
        in.materialized_root = true;
        in.beam_begin        = beam;
        in.beam_count        = 1;
        in.row_offset        = m_emit_off[l].data();
        in.row_lag           = m_emit_lag[l].data();
        in.scratch_slot      = scratch_slot;
        sink.consume(l, in);
    }

    /// Checks whether every valid sample [0, n_valid) of each channel row is:
    /// - `signed_int`: a finite integer small enough for every level-0 box sum
    ///   to stay below 2^31 (|x| < 2^31 / L_max);
    /// - `unsigned_u16`: a finite integer in [0, 65535] safe for a subsequent
    ///   packed block's unsigned uint32_t running sums.
    struct FloatScan {
        bool signed_int{true};
        bool unsigned_u16{true};
    };
    [[nodiscard]] FloatScan scan_float_block(const float* wf,
                                             SizeType n_valid) const noexcept {
        if (n_valid == 0) {
            return {};
        }
        const auto& pc    = m_plan.get_container();
        const auto l_max  = static_cast<float>((pc.level0_boxes.empty()
                                                    ? pc.state_shape[0].dt_max
                                                    : pc.level0_max_box_s) +
                                               1);
        const float bound = 2147483648.0F / l_max;
        bool ok_int       = true;
        bool ok_u16       = true;
        if (n_valid >= m_nsamps) {
            const SizeType n = m_nbeams * m_nchans * m_nsamps;
#pragma omp parallel for num_threads(m_nthreads) schedule(static)              \
    reduction(&& : ok_int) reduction(&& : ok_u16)
            for (SizeType i = 0; i < n; ++i) {
                const float v = wf[i];
                const bool is_it =
                    utils::is_finite_bits(v) && v == std::nearbyint(v);
                ok_int = ok_int && is_it && std::fabs(v) < bound;
                ok_u16 = ok_u16 && is_it && v >= 0.0F && v <= 65535.0F;
            }
            return {.signed_int = ok_int, .unsigned_u16 = ok_u16};
        }
        const SizeType total_rows = m_nbeams * m_nchans;
#pragma omp parallel for num_threads(m_nthreads) schedule(static)              \
    reduction(&& : ok_int) reduction(&& : ok_u16)
        for (SizeType c = 0; c < total_rows; ++c) {
            const float* row = wf + (c * m_nsamps);
            bool row_int     = true;
            bool row_u16     = true;
            for (SizeType t = 0; t < n_valid; ++t) {
                const float v = row[t];
                const bool is_it =
                    utils::is_finite_bits(v) && v == std::nearbyint(v);
                row_int = row_int && is_it && std::fabs(v) < bound;
                row_u16 = row_u16 && is_it && v >= 0.0F && v <= 65535.0F;
            }
            ok_int = ok_int && row_int;
            ok_u16 = ok_u16 && row_u16;
        }
        return {.signed_int = ok_int, .unsigned_u16 = ok_u16};
    }

    template <typename StateT = float>
    [[nodiscard]] StateT* half(SizeType l, SizeType slot = 0) noexcept {
        return reinterpret_cast<StateT*>(m_state.data()) +
               (slot * (m_half0_len + m_half1_len)) +
               ((l % 2 == 0) ? 0 : m_half0_len);
    }

    /// Writes samples [t0, t0 + n) of every channel at stream times
    /// [stream_pos, stream_pos + n) of its causal ring; samples at or
    /// after in.n_valid (short-tail padding) are zero-filled without reading
    /// the caller's padding.
    /// The input is converted to the ring's sample type, which is never
    /// narrower than the input's (ensure_ring()).
    void write_ring(SizeType beam,
                    const Input& in,
                    SizeType t0,
                    SizeType n,
                    SizeType stream_pos,
                    int inner_threads,
                    int scratch_slot) {
        ring_dispatch(m_ring_elem, [&](auto tag) {
            using T = decltype(tag);
            if (in.f32 == nullptr && n * sizeof(T) > m_thread_scratch_bytes) {
                throw std::logic_error("FDMT skew: unpack scratch too small");
            }
            auto* ring = reinterpret_cast<T*>(m_ring.data()) +
                         (beam * m_chan_ring_off[m_nchans]);
            const SizeType valid =
                t0 < in.n_valid ? std::min(n, in.n_valid - t0) : SizeType{0};
            const auto zero_span = [](T* dst, SizeType W, SizeType pos,
                                      SizeType cnt) {
                const SizeType first = std::min(cnt, W - pos);
                std::memset(dst + pos, 0, first * sizeof(T));
                std::memset(dst, 0, (cnt - first) * sizeof(T));
            };
            if (in.zero || valid == 0) {
                // The bytes of a copied zero block (float +0.0, code 0).
#pragma omp parallel for if (inner_threads > 1) num_threads(inner_threads)     \
    schedule(static)
                for (SizeType c = 0; c < m_nchans; ++c) {
                    const SizeType W = m_chan_ring_len[c];
                    zero_span(ring + m_chan_ring_off[c], W, stream_pos % W, n);
                }
                return;
            }
#pragma omp parallel for if (inner_threads > 1) num_threads(inner_threads)     \
    schedule(static)
            for (SizeType c = 0; c < m_nchans; ++c) {
                const SizeType W     = m_chan_ring_len[c];
                const SizeType pos   = stream_pos % W;
                T* dst               = ring + m_chan_ring_off[c];
                const SizeType first = std::min(valid, W - pos);
                const uint8_t k =
                    (in.keep != nullptr) ? in.keep[c] : uint8_t{1};
                if (k == 0) {
                    zero_span(dst, W, pos, n);
                    continue;
                }
                if (k == 2) {
                    const auto v = static_cast<T>(in.fill);
                    std::fill_n(dst + pos, first, v);
                    std::fill_n(dst, valid - first, v);
                    if (valid < n) {
                        zero_span(dst, W, (pos + valid) % W, n - valid);
                    }
                    continue;
                }
                if (in.f32 != nullptr) {
                    if constexpr (std::is_same_v<T, float>) {
                        const T* src = in.f32 + (c * m_nsamps) + t0;
                        std::memcpy(dst + pos, src, first * sizeof(T));
                        std::memcpy(dst, src + first,
                                    (valid - first) * sizeof(T));
                    }
                } else {
                    const uint8_t* prow =
                        in.packed + (c * in.row_bytes) + ((t0 * in.nbits) / 8);
                    if (first == valid) {
                        // Contiguous span: unpack directly into the ring.
                        bit_pack_utils::unpack_row(prow, in.nbits, valid,
                                                   dst + pos);
                    } else if (((first * in.nbits) & 7U) == 0U) {
                        // Byte-aligned wrap: unpack both halves directly.
                        bit_pack_utils::unpack_row(prow, in.nbits, first,
                                                   dst + pos);
                        bit_pack_utils::unpack_row(
                            prow + ((first * in.nbits) / 8), in.nbits,
                            valid - first, dst);
                    } else {
                        const auto tid =
                            scratch_slot >= 0
                                ? static_cast<SizeType>(scratch_slot)
                                : static_cast<SizeType>(omp_get_thread_num());
                        auto* tid_scratch = reinterpret_cast<T*>(
                            m_scratch.data() + (tid * m_thread_scratch_bytes));
                        bit_pack_utils::unpack_row(prow, in.nbits, valid,
                                                   tid_scratch);
                        std::memcpy(dst + pos, tid_scratch, first * sizeof(T));
                        std::memcpy(dst, tid_scratch + first,
                                    (valid - first) * sizeof(T));
                    }
                }
                if (valid < n) {
                    zero_span(dst, W, (pos + valid) % W, n - valid);
                }
            }
        });
    }

    /// Fused group evaluation (levels K .. F): per group, evaluate each
    /// level-K subband from its channel running sums, then merge K+1 .. F
    /// inside group scratch, writing only level F to global state.
    template <typename RingT,
              typename AccT,
              bool Packed,
              typename StateT = float>
    void level_k(SizeType beam,
                 SizeType slot,
                 SizeType n,
                 SizeType stream_pos,
                 int inner_threads,
                 int scratch_slot) {
        StateT* out_f   = half<StateT>(m_fuse, slot);
        StateT* rings_f = reinterpret_cast<StateT*>(m_ring_f.data() +
                                                    (beam * m_ring_f_floats));
        const auto* ring_b = reinterpret_cast<const RingT*>(m_ring.data()) +
                             (beam * m_chan_ring_off[m_nchans]);
        const int64_t T    = static_cast<int64_t>(stream_pos);
        const bool fused   = (m_fuse > m_level);

        const auto build_stripes = [&](SizeType s, AccT* P) {
            const auto& sub = m_subs[s];
            if (sub.rows.empty()) {
                return;
            }
            for (int32_t ci = 0; ci < sub.nc; ++ci) {
                const auto c          = static_cast<SizeType>(sub.c0 + ci);
                const int64_t rch     = m_chan_reach[c];
                const int64_t j_limit = rch + static_cast<int64_t>(n);
                const SizeType W      = m_chan_ring_len[c];
                const auto* x         = ring_b + m_chan_ring_off[c];
                const auto& sp        = sub.spans[static_cast<SizeType>(ci)];
                if (sp.len == 0 || sp.j0 >= j_limit) {
                    continue;
                }
                const int64_t len = std::min<int64_t>(
                    static_cast<int64_t>(sp.len), j_limit - sp.j0);
                AccT* ps  = P + sp.p_off;
                ps[0]     = AccT{0};
                int64_t t = T - rch + sp.j0;
                int64_t j = 0;
                AccT acc{0};
                while (j < len) {
                    const SizeType slot =
                        static_cast<SizeType>(((t % static_cast<int64_t>(W)) +
                                               static_cast<int64_t>(W)) %
                                              static_cast<int64_t>(W));
                    const int64_t run = std::min<int64_t>(
                        len - j, static_cast<int64_t>(W - slot));
                    const RingT* xs = x + slot;
                    AccT* dst       = ps + j + 1;
                    int64_t m       = 0;
#if defined(__AVX512F__)
                    if constexpr (std::is_same_v<AccT, uint32_t>) {
                        const __m512i zero  = _mm512_setzero_si512();
                        const __m512i bcast = _mm512_set1_epi32(15);
                        __m512i carry =
                            _mm512_set1_epi32(static_cast<int32_t>(acc));
                        for (; m + 16 <= run; m += 16) {
                            __m512i v;
                            if constexpr (std::is_same_v<RingT, uint8_t>) {
                                v = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                    reinterpret_cast<const __m128i*>(xs + m)));
                            } else if constexpr (std::is_same_v<RingT,
                                                                uint16_t>) {
                                v = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(xs + m)));
                            } else {
                                v = _mm512_cvttps_epi32(
                                    _mm512_loadu_ps(xs + m));
                            }
                            v = _mm512_add_epi32(
                                v, _mm512_alignr_epi32(v, zero, 15));
                            v = _mm512_add_epi32(
                                v, _mm512_alignr_epi32(v, zero, 14));
                            v = _mm512_add_epi32(
                                v, _mm512_alignr_epi32(v, zero, 12));
                            v = _mm512_add_epi32(
                                v, _mm512_alignr_epi32(v, zero, 8));
                            v = _mm512_add_epi32(v, carry);
                            _mm512_storeu_si512(
                                reinterpret_cast<__m512i*>(dst + m), v);
                            carry = _mm512_permutexvar_epi32(bcast, v);
                        }
                        acc = static_cast<uint32_t>(
                            _mm_cvtsi128_si32(_mm512_castsi512_si128(carry)));
                    } else if constexpr (std::is_same_v<AccT, double> &&
                                         std::is_same_v<RingT, float>) {
                        const __m512i zero  = _mm512_setzero_si512();
                        const __m512i bcast = _mm512_set1_epi64(7);
                        __m512d carry       = _mm512_set1_pd(acc);
                        for (; m + 8 <= run; m += 8) {
                            __m512d v =
                                _mm512_cvtps_pd(_mm256_loadu_ps(xs + m));
                            v = _mm512_add_pd(
                                v, _mm512_castsi512_pd(_mm512_alignr_epi64(
                                       _mm512_castpd_si512(v), zero, 7)));
                            v = _mm512_add_pd(
                                v, _mm512_castsi512_pd(_mm512_alignr_epi64(
                                       _mm512_castpd_si512(v), zero, 6)));
                            v = _mm512_add_pd(
                                v, _mm512_castsi512_pd(_mm512_alignr_epi64(
                                       _mm512_castpd_si512(v), zero, 4)));
                            v = _mm512_add_pd(v, carry);
                            _mm512_storeu_pd(dst + m, v);
                            carry = _mm512_permutexvar_pd(bcast, v);
                        }
                        acc = _mm512_cvtsd_f64(carry);
                    }
#elif defined(__AVX2__)
                    // Same in-register scans at 8 (uint32_t) and 4 (double)
                    // lanes: the integer prefix is exact (mod 2^32, as the
                    // scalar loop), the double one differs from the serial
                    // sum only in rounding order.
                    if constexpr (std::is_same_v<AccT, uint32_t>) {
                        const __m256i zero  = _mm256_setzero_si256();
                        const __m256i lane3 = _mm256_set1_epi32(3);
                        const __m256i lane7 = _mm256_set1_epi32(7);
                        __m256i carry =
                            _mm256_set1_epi32(static_cast<int32_t>(acc));
                        for (; m + 8 <= run; m += 8) {
                            __m256i v;
                            if constexpr (std::is_same_v<RingT, uint8_t>) {
                                v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                    reinterpret_cast<const __m128i*>(xs + m)));
                            } else if constexpr (std::is_same_v<RingT,
                                                                uint16_t>) {
                                v = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                                    reinterpret_cast<const __m128i*>(xs + m)));
                            } else {
                                v = _mm256_cvttps_epi32(
                                    _mm256_loadu_ps(xs + m));
                            }
                            // Scan within each 128-bit half, then add the
                            // low half's total to the high half.
                            v = _mm256_add_epi32(v, _mm256_slli_si256(v, 4));
                            v = _mm256_add_epi32(v, _mm256_slli_si256(v, 8));
                            v = _mm256_add_epi32(
                                v,
                                _mm256_blend_epi32(
                                    zero, _mm256_permutevar8x32_epi32(v, lane3),
                                    0xF0));
                            v = _mm256_add_epi32(v, carry);
                            _mm256_storeu_si256(
                                reinterpret_cast<__m256i*>(dst + m), v);
                            carry = _mm256_permutevar8x32_epi32(v, lane7);
                        }
                        acc = static_cast<uint32_t>(
                            _mm_cvtsi128_si32(_mm256_castsi256_si128(carry)));
                    } else if constexpr (std::is_same_v<AccT, double> &&
                                         std::is_same_v<RingT, float>) {
                        const __m256d zero = _mm256_setzero_pd();
                        __m256d carry      = _mm256_set1_pd(acc);
                        for (; m + 4 <= run; m += 4) {
                            __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(xs + m));
                            // [0, v0, v1, v2], then [0, 0, v0, v1].
                            v = _mm256_add_pd(
                                v,
                                _mm256_blend_pd(zero,
                                                _mm256_permute4x64_pd(
                                                    v, _MM_SHUFFLE(2, 1, 0, 0)),
                                                0xE));
                            v = _mm256_add_pd(
                                v,
                                _mm256_blend_pd(zero,
                                                _mm256_permute4x64_pd(
                                                    v, _MM_SHUFFLE(1, 0, 0, 0)),
                                                0xC));
                            v = _mm256_add_pd(v, carry);
                            _mm256_storeu_pd(dst + m, v);
                            carry = _mm256_permute4x64_pd(
                                v, _MM_SHUFFLE(3, 3, 3, 3));
                        }
                        acc = _mm256_cvtsd_f64(carry);
                    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
                    // NEON: the same scans at 4 (uint32_t) and 2 (double)
                    // lanes.
                    if constexpr (std::is_same_v<AccT, uint32_t>) {
                        const uint32x4_t zero = vdupq_n_u32(0);
                        uint32x4_t carry      = vdupq_n_u32(acc);
                        const auto scan4      = [&](uint32x4_t v) {
                            v     = vaddq_u32(v, vextq_u32(zero, v, 3));
                            v     = vaddq_u32(v, vextq_u32(zero, v, 2));
                            v     = vaddq_u32(v, carry);
                            carry = vdupq_laneq_u32(v, 3);
                            return v;
                        };
                        for (; m + 8 <= run; m += 8) {
                            uint32x4_t lo;
                            uint32x4_t hi;
                            if constexpr (std::is_same_v<RingT, uint8_t>) {
                                const uint16x8_t h = vmovl_u8(vld1_u8(xs + m));
                                lo                 = vmovl_u16(vget_low_u16(h));
                                hi = vmovl_u16(vget_high_u16(h));
                            } else if constexpr (std::is_same_v<RingT,
                                                                uint16_t>) {
                                const uint16x8_t h = vld1q_u16(xs + m);
                                lo                 = vmovl_u16(vget_low_u16(h));
                                hi = vmovl_u16(vget_high_u16(h));
                            } else {
                                lo = vreinterpretq_u32_s32(
                                    vcvtq_s32_f32(vld1q_f32(xs + m)));
                                hi = vreinterpretq_u32_s32(
                                    vcvtq_s32_f32(vld1q_f32(xs + m + 4)));
                            }
                            vst1q_u32(dst + m, scan4(lo));
                            vst1q_u32(dst + m + 4, scan4(hi));
                        }
                        acc = vgetq_lane_u32(carry, 0);
                    } else if constexpr (std::is_same_v<AccT, double> &&
                                         std::is_same_v<RingT, float>) {
                        const float64x2_t zero = vdupq_n_f64(0.0);
                        float64x2_t carry      = vdupq_n_f64(acc);
                        const auto scan2       = [&](float64x2_t v) {
                            v     = vaddq_f64(v, vextq_f64(zero, v, 1));
                            v     = vaddq_f64(v, carry);
                            carry = vdupq_laneq_f64(v, 1);
                            return v;
                        };
                        for (; m + 4 <= run; m += 4) {
                            const float32x4_t f = vld1q_f32(xs + m);
                            vst1q_f64(dst + m,
                                      scan2(vcvt_f64_f32(vget_low_f32(f))));
                            vst1q_f64(dst + m + 2, scan2(vcvt_high_f64_f32(f)));
                        }
                        acc = vgetq_lane_f64(carry, 0);
                    }
#endif
                    for (; m < run; ++m) {
                        acc += to_acc<AccT>(xs[m]);
                        dst[m] = acc;
                    }
                    j += run;
                    t += run;
                }
            }
        };

        const auto eval_op_tile = [&](const Op& op, const StateT* in,
                                      StateT* out, SizeType m) {
            const StateT* __restrict__ tail = in + op.tail;
            if (op.head == kOpNone) {
                std::copy_n(tail, m, out);
            } else {
                const StateT* __restrict__ head = in + op.head;
#pragma omp simd
                for (SizeType i = 0; i < m; ++i) {
                    out[i] = tail[i] + head[i];
                }
            }
        };

        if (m_shared_group) {
            StateT* idle_half = half<StateT>(m_fuse + 1, slot);
#pragma omp parallel if (inner_threads > 1) num_threads(inner_threads)
            {
                const auto tid =
                    scratch_slot >= 0
                        ? static_cast<SizeType>(scratch_slot)
                        : static_cast<SizeType>(omp_get_thread_num());
                auto* P = reinterpret_cast<AccT*>(
                    m_scratch.data() + (tid * m_thread_scratch_bytes));
                for (const auto& batch : m_group_batches) {
                    StateT* grp_a         = batch.a_in_out_tail
                                                ? (out_f + batch.a_off)
                                                : (idle_half + batch.a_off);
                    StateT* grp_b         = batch.b_in_out_tail
                                                ? (out_f + batch.b_off)
                                                : (idle_half + batch.b_off);
                    const SizeType sub_lo = m_groups[batch.g_lo].sub_lo;
                    const SizeType sub_hi = m_groups[batch.g_hi - 1].sub_hi;
#pragma omp for schedule(dynamic, 1)
                    for (SizeType s = sub_lo; s < sub_hi; ++s) {
                        build_stripes(s, P);
                        for (const auto& kr : m_subs[s].rows) {
                            row_k<AccT, Packed, StateT>(
                                P, kr, n + kr.local_spread, grp_a + kr.out);
                        }
                    }
                    for (SizeType l = m_level + 1; l <= m_fuse; ++l) {
                        const StateT* in =
                            ((l - 1 - m_level) % 2 == 0) ? grp_a : grp_b;
                        StateT* dst_half  = (l == m_fuse)              ? out_f
                                            : ((l - m_level) % 2 == 0) ? grp_a
                                                                       : grp_b;
                        const bool at_f   = (l == m_fuse);
                        const bool stream = !at_f && !batch.in_l3;
                        const auto* ops   = m_ops[l].data();
                        const SizeType lo = m_groups[batch.g_lo].op_lo[l];
                        const SizeType hi = m_groups[batch.g_hi - 1].op_hi[l];
#pragma omp for schedule(static) nowait
                        for (SizeType k = lo; k < hi; ++k) {
                            const Op& op = ops[k];
                            StateT* out  = dst_half + op.out;
                            if (op.spread > 0) {
                                std::copy_n(rings_f + op.ring_off, op.spread,
                                            out - op.spread);
                            }
                            const SizeType m = n + op.local_spread;
                            const StateT* __restrict__ tail = in + op.tail;
                            if (op.head == kOpNone) {
                                std::copy_n(tail, m, out);
                            } else if (stream) {
                                fdmt_stream_add(tail, in + op.head, out, m);
                            } else {
                                eval_op_tile(op, in, out, m);
                            }
                            if (op.spread > 0) {
                                std::copy_n(out - op.spread + n, op.spread,
                                            rings_f + op.ring_off);
                            }
                        }
                        // Each thread fences its own non-temporal stores
                        // before the barrier that publishes them.
                        if (stream) {
                            fdmt_stream_fence();
                        }
#pragma omp barrier
                    }
                }
            }
        } else {
#pragma omp parallel for if (inner_threads > 1) num_threads(inner_threads)     \
    schedule(dynamic, 1)
            for (SizeType g = 0; g < m_groups.size(); ++g) {
                const auto& fg = m_groups[g];
                const auto tid =
                    scratch_slot >= 0
                        ? static_cast<SizeType>(scratch_slot)
                        : static_cast<SizeType>(omp_get_thread_num());
                std::byte* scratch =
                    m_scratch.data() + (tid * m_thread_scratch_bytes);
                auto* P                 = reinterpret_cast<AccT*>(scratch);
                const SizeType idle_idx = inner_threads > 1 ? tid : SizeType{0};
                std::byte* grp_base =
                    m_group_in_idle
                        ? (reinterpret_cast<std::byte*>(
                               half<StateT>(m_fuse + 1, slot)) +
                           (idle_idx * (m_group_a_bytes + m_group_b_bytes)))
                        : (scratch + m_stripe_bytes);
                auto* grp_a = reinterpret_cast<StateT*>(grp_base);
                auto* grp_b =
                    reinterpret_cast<StateT*>(grp_base + m_group_a_bytes);

                // Pre-copy level-F carry-in before the tile loop.
                if (fused) {
                    const auto* ops_f = m_ops[m_fuse].data();
                    for (SizeType k = fg.op_lo[m_fuse]; k < fg.op_hi[m_fuse];
                         ++k) {
                        const Op& op = ops_f[k];
                        if (op.spread > 0) {
                            std::copy_n(rings_f + op.ring_off, op.spread,
                                        out_f + op.out - op.spread);
                        }
                    }
                } else {
                    for (SizeType s = fg.sub_lo; s < fg.sub_hi; ++s) {
                        for (const auto& kr : m_subs[s].rows) {
                            if (kr.spread > 0) {
                                std::copy_n(rings_f + kr.ring_off, kr.spread,
                                            out_f + kr.out - kr.spread);
                            }
                        }
                    }
                }

                for (SizeType ts = 0; ts < n; ts += m_tile) {
                    const SizeType tn = std::min(m_tile, n - ts);
                    for (SizeType s = fg.sub_lo; s < fg.sub_hi; ++s) {
                        AccT* P_sub =
                            (m_stripe_subs > 1)
                                ? (P + ((s - fg.sub_lo) * m_sub_stripe_elems))
                                : P;
                        if (ts == 0) {
                            build_stripes(s, P_sub);
                        }
                        for (const auto& kr : m_subs[s].rows) {
                            StateT* dst = fused ? (grp_a + kr.out)
                                                : (out_f + kr.out + ts);
                            row_k<AccT, Packed, StateT>(
                                P_sub + ts, kr, tn + kr.local_spread, dst);
                        }
                    }
                    if (fused) {
                        for (SizeType l = m_level + 1; l <= m_fuse; ++l) {
                            const StateT* in =
                                ((l - 1 - m_level) % 2 == 0) ? grp_a : grp_b;
                            const bool at_f = (l == m_fuse);
                            StateT* dst_half =
                                at_f ? out_f
                                     : (((l - m_level) % 2 == 0) ? grp_a
                                                                 : grp_b);
                            const auto* ops   = m_ops[l].data();
                            const SizeType hi = fg.op_hi[l];
                            for (SizeType k = fg.op_lo[l]; k < hi; ++k) {
                                const Op& op = ops[k];
                                StateT* out  = at_f ? (dst_half + op.out + ts)
                                                    : (dst_half + op.out);
                                eval_op_tile(op, in, out, tn + op.local_spread);
                            }
                        }
                    }
                }

                // Post-copy level-F carry-out after the tile loop.
                if (fused) {
                    const auto* ops_f = m_ops[m_fuse].data();
                    for (SizeType k = fg.op_lo[m_fuse]; k < fg.op_hi[m_fuse];
                         ++k) {
                        const Op& op = ops_f[k];
                        if (op.spread > 0) {
                            std::copy_n(out_f + op.out - op.spread + n,
                                        op.spread, rings_f + op.ring_off);
                        }
                    }
                } else {
                    for (SizeType s = fg.sub_lo; s < fg.sub_hi; ++s) {
                        for (const auto& kr : m_subs[s].rows) {
                            if (kr.spread > 0) {
                                std::copy_n(out_f + kr.out - kr.spread + n,
                                            kr.spread, rings_f + kr.ring_off);
                            }
                        }
                    }
                }
            }
        }
    }

    /// A ring sample as a running-sum term: integer-valued float to the
    /// wrapping unsigned sum through int32 (negative values included).
    template <typename AccT, typename RingT>
    static AccT to_acc(RingT x) noexcept {
        if constexpr (std::is_same_v<RingT, float> &&
                      std::is_same_v<AccT, uint32_t>) {
            return static_cast<uint32_t>(static_cast<int32_t>(x));
        } else {
            return static_cast<AccT>(x);
        }
    }

    /// The box sum of a leaf from its running-sum difference, as float.
    template <typename AccT> static float box_sum(AccT a, AccT b) noexcept {
        if constexpr (std::is_same_v<AccT, uint32_t>) {
            return static_cast<float>(static_cast<int32_t>(a - b));
        } else {
            return static_cast<float>(a - b);
        }
    }

    template <typename AccT, bool Packed, typename StateT = float>
    void row_k(const AccT* P,
               const KRow& kr,
               SizeType len,
               StateT* __restrict__ out) const noexcept {
        const Leaf* leaves = m_leaves.data() + kr.leaf_lo;
        const SizeType nl  = kr.leaf_hi - kr.leaf_lo;
        if constexpr (!Packed) {
            if constexpr (std::is_same_v<StateT, float>) {
                if (nl == 2) {
                    const Leaf& lf0 = leaves[0];
                    const Leaf& lf1 = leaves[1];
                    const AccT* pa0 = P + static_cast<SizeType>(lf0.a);
                    const AccT* pb0 = P + static_cast<SizeType>(lf0.b);
                    const AccT* pa1 = P + static_cast<SizeType>(lf1.a);
                    const AccT* pb1 = P + static_cast<SizeType>(lf1.b);
                    const float w0  = lf0.w;
                    const float w1  = lf1.w;
#pragma omp simd
                    for (SizeType i = 0; i < len; ++i) {
                        out[i] = (box_sum<AccT>(pa0[i], pb0[i]) * w0) +
                                 (box_sum<AccT>(pa1[i], pb1[i]) * w1);
                    }
                    return;
                }
                if (nl == 1) {
                    const Leaf& lf0 = leaves[0];
                    const AccT* pa0 = P + static_cast<SizeType>(lf0.a);
                    const AccT* pb0 = P + static_cast<SizeType>(lf0.b);
                    const float w0  = lf0.w;
#pragma omp simd
                    for (SizeType i = 0; i < len; ++i) {
                        out[i] = box_sum<AccT>(pa0[i], pb0[i]) * w0;
                    }
                    return;
                }
            }
        } else {
            const float unit   = m_int_unit;
            const auto store32 = [&](uint32_t v) -> StateT {
                if constexpr (std::is_integral_v<StateT>) {
                    return static_cast<StateT>(v);
                } else {
                    return static_cast<float>(v) * unit;
                }
            };
            const auto store = [&](uint64_t v) -> StateT {
                if constexpr (std::is_integral_v<StateT>) {
                    return static_cast<StateT>(v);
                } else {
                    return static_cast<float>(v) * unit;
                }
            };
            if (nl == 2) {
                const Leaf& lf0 = leaves[0];
                const Leaf& lf1 = leaves[1];
                const AccT* pa0 = P + static_cast<SizeType>(lf0.a);
                const AccT* pb0 = P + static_cast<SizeType>(lf0.b);
                const AccT* pa1 = P + static_cast<SizeType>(lf1.a);
                const AccT* pb1 = P + static_cast<SizeType>(lf1.b);
                if (m_prod_u32) {
                    if (m_smear) {
                        const FDMTBoxRound r0 =
                            m_box_round[static_cast<SizeType>(lf0.s)];
                        const FDMTBoxRound r1 =
                            m_box_round[static_cast<SizeType>(lf1.s)];
                        if constexpr (std::is_integral_v<StateT>) {
                            const uint32_t m0 = r0.mul;
                            const uint32_t m1 = r1.mul;
#pragma omp simd
                            for (SizeType i = 0; i < len; ++i) {
                                const auto s0 = static_cast<uint32_t>(
                                    static_cast<AccT>(pa0[i] - pb0[i]));
                                const auto s1 = static_cast<uint32_t>(
                                    static_cast<AccT>(pa1[i] - pb1[i]));
                                out[i] = store32((s0 * m0) + (s1 * m1));
                            }
                        } else {
#pragma omp simd
                            for (SizeType i = 0; i < len; ++i) {
                                const auto s0 = static_cast<uint32_t>(
                                    static_cast<AccT>(pa0[i] - pb0[i]));
                                const auto s1 = static_cast<uint32_t>(
                                    static_cast<AccT>(pa1[i] - pb1[i]));
                                out[i] =
                                    store32(box_round_apply<uint32_t>(s0, r0) +
                                            box_round_apply<uint32_t>(s1, r1));
                            }
                        }
                    } else {
#pragma omp simd
                        for (SizeType i = 0; i < len; ++i) {
                            const uint32_t v =
                                static_cast<uint32_t>(
                                    static_cast<AccT>(pa0[i] - pb0[i])) +
                                static_cast<uint32_t>(
                                    static_cast<AccT>(pa1[i] - pb1[i]));
                            out[i] = store32(v);
                        }
                    }
                    return;
                }
                if (m_smear) {
                    const FDMTBoxRound r0 =
                        m_box_round[static_cast<SizeType>(lf0.s)];
                    const FDMTBoxRound r1 =
                        m_box_round[static_cast<SizeType>(lf1.s)];
#pragma omp simd
                    for (SizeType i = 0; i < len; ++i) {
                        const auto s0 = static_cast<uint64_t>(
                            static_cast<AccT>(pa0[i] - pb0[i]));
                        const auto s1 = static_cast<uint64_t>(
                            static_cast<AccT>(pa1[i] - pb1[i]));
                        const uint64_t v = box_round_apply<uint64_t>(s0, r0) +
                                           box_round_apply<uint64_t>(s1, r1);
                        out[i]           = store(v);
                    }
                } else {
#pragma omp simd
                    for (SizeType i = 0; i < len; ++i) {
                        const uint64_t v =
                            static_cast<uint64_t>(
                                static_cast<AccT>(pa0[i] - pb0[i])) +
                            static_cast<uint64_t>(
                                static_cast<AccT>(pa1[i] - pb1[i]));
                        out[i] = store(v);
                    }
                }
                return;
            }
            if (nl == 1) {
                const Leaf& lf0 = leaves[0];
                const AccT* pa0 = P + static_cast<SizeType>(lf0.a);
                const AccT* pb0 = P + static_cast<SizeType>(lf0.b);
                if (m_prod_u32) {
                    if (m_smear) {
                        const FDMTBoxRound r0 =
                            m_box_round[static_cast<SizeType>(lf0.s)];
                        if constexpr (std::is_integral_v<StateT>) {
                            const uint32_t m0 = r0.mul;
#pragma omp simd
                            for (SizeType i = 0; i < len; ++i) {
                                const auto s0 = static_cast<uint32_t>(
                                    static_cast<AccT>(pa0[i] - pb0[i]));
                                out[i] = store32(s0 * m0);
                            }
                        } else {
#pragma omp simd
                            for (SizeType i = 0; i < len; ++i) {
                                const auto s0 = static_cast<uint32_t>(
                                    static_cast<AccT>(pa0[i] - pb0[i]));
                                out[i] =
                                    store32(box_round_apply<uint32_t>(s0, r0));
                            }
                        }
                    } else {
#pragma omp simd
                        for (SizeType i = 0; i < len; ++i) {
                            const auto v = static_cast<uint32_t>(
                                static_cast<AccT>(pa0[i] - pb0[i]));
                            out[i] = store32(v);
                        }
                    }
                    return;
                }
                if (m_smear) {
                    const FDMTBoxRound r0 =
                        m_box_round[static_cast<SizeType>(lf0.s)];
#pragma omp simd
                    for (SizeType i = 0; i < len; ++i) {
                        const auto s0 = static_cast<uint64_t>(
                            static_cast<AccT>(pa0[i] - pb0[i]));
                        const uint64_t v = box_round_apply<uint64_t>(s0, r0);
                        out[i]           = store(v);
                    }
                } else {
#pragma omp simd
                    for (SizeType i = 0; i < len; ++i) {
                        const uint64_t v = static_cast<uint64_t>(
                            static_cast<AccT>(pa0[i] - pb0[i]));
                        out[i] = store(v);
                    }
                }
                return;
            }
        }
        constexpr SizeType kTile = 32;
        const auto eval_tile     = [&](SizeType i0, SizeType b) {
            if constexpr (!Packed) {
                if constexpr (std::is_same_v<StateT, float>) {
                    alignas(64) float acc[kTile]{};
                    for (SizeType m = 0; m < nl; ++m) {
                        const Leaf& lf = leaves[m];
                        const AccT* pa = P + static_cast<SizeType>(lf.a) + i0;
                        const AccT* pb = P + static_cast<SizeType>(lf.b) + i0;
                        const float w  = lf.w;
#pragma omp simd
                        for (SizeType k = 0; k < b; ++k) {
                            acc[k] += box_sum<AccT>(pa[k], pb[k]) * w;
                        }
                    }
                    std::copy_n(acc, b, out + i0);
                }
            } else {
                const float unit = m_int_unit;
                if (m_prod_u32) {
                    alignas(64) uint32_t acc[kTile]{};
                    for (SizeType m = 0; m < nl; ++m) {
                        const Leaf& lf = leaves[m];
                        const AccT* pa = P + static_cast<SizeType>(lf.a) + i0;
                        const AccT* pb = P + static_cast<SizeType>(lf.b) + i0;
                        if (m_smear) {
                            const FDMTBoxRound r =
                                m_box_round[static_cast<SizeType>(lf.s)];
                            if constexpr (std::is_integral_v<StateT>) {
                                const uint32_t mul = r.mul;
#pragma omp simd
                                for (SizeType k = 0; k < b; ++k) {
                                    const auto sum = static_cast<uint32_t>(
                                        static_cast<AccT>(pa[k] - pb[k]));
                                    acc[k] += sum * mul;
                                }
                            } else {
#pragma omp simd
                                for (SizeType k = 0; k < b; ++k) {
                                    const auto sum = static_cast<uint32_t>(
                                        static_cast<AccT>(pa[k] - pb[k]));
                                    acc[k] += box_round_apply<uint32_t>(sum, r);
                                }
                            }
                        } else {
#pragma omp simd
                            for (SizeType k = 0; k < b; ++k) {
                                acc[k] += static_cast<uint32_t>(
                                    static_cast<AccT>(pa[k] - pb[k]));
                            }
                        }
                    }
#pragma omp simd
                    for (SizeType k = 0; k < b; ++k) {
                        if constexpr (std::is_integral_v<StateT>) {
                            out[i0 + k] = static_cast<StateT>(acc[k]);
                        } else {
                            out[i0 + k] = static_cast<float>(acc[k]) * unit;
                        }
                    }
                } else {
                    alignas(64) uint64_t acc[kTile]{};
                    for (SizeType m = 0; m < nl; ++m) {
                        const Leaf& lf = leaves[m];
                        const AccT* pa = P + static_cast<SizeType>(lf.a) + i0;
                        const AccT* pb = P + static_cast<SizeType>(lf.b) + i0;
                        if (m_smear) {
                            const FDMTBoxRound r =
                                m_box_round[static_cast<SizeType>(lf.s)];
                            if constexpr (std::is_integral_v<StateT>) {
                                const auto mul = static_cast<uint64_t>(r.mul);
#pragma omp simd
                                for (SizeType k = 0; k < b; ++k) {
                                    const auto sum = static_cast<uint64_t>(
                                        static_cast<AccT>(pa[k] - pb[k]));
                                    acc[k] += sum * mul;
                                }
                            } else {
#pragma omp simd
                                for (SizeType k = 0; k < b; ++k) {
                                    const auto sum = static_cast<uint64_t>(
                                        static_cast<AccT>(pa[k] - pb[k]));
                                    acc[k] += box_round_apply<uint64_t>(sum, r);
                                }
                            }
                        } else {
#pragma omp simd
                            for (SizeType k = 0; k < b; ++k) {
                                acc[k] += static_cast<uint64_t>(
                                    static_cast<AccT>(pa[k] - pb[k]));
                            }
                        }
                    }
#pragma omp simd
                    for (SizeType k = 0; k < b; ++k) {
                        if constexpr (std::is_integral_v<StateT>) {
                            out[i0 + k] = static_cast<StateT>(acc[k]);
                        } else {
                            out[i0 + k] = static_cast<float>(acc[k]) * unit;
                        }
                    }
                }
            }
        };
        SizeType i0 = 0;
        for (; i0 + kTile <= len; i0 += kTile) {
            eval_tile(i0, kTile);
        }
        if (i0 < len) {
            eval_tile(i0, len - i0);
        }
    }

    template <typename StateT = float>
    void merge_level(SizeType slot,
                     SizeType l,
                     SizeType n,
                     StateT* dmt,
                     SizeType t0,
                     int inner_threads) {
        const StateT* in      = half<StateT>(l - 1, slot);
        const bool is_root    = (l == m_root);
        const bool search_out = (is_root && dmt == nullptr);
        StateT* out_half =
            (is_root && dmt != nullptr) ? dmt + t0 : half<StateT>(l, slot);
        const auto& ops = m_ops[l];
#pragma omp parallel if (inner_threads > 1) num_threads(inner_threads)
        {
#pragma omp for schedule(static) nowait
            for (SizeType k = 0; k < ops.size(); ++k) {
                const Op& op = ops[k];
                StateT* __restrict__ out =
                    is_root
                        ? (out_half + (static_cast<SizeType>(op.row) *
                                       (dmt != nullptr ? m_nsamps : m_chunk)))
                        : (out_half + op.out);
                const SizeType m                = n + op.local_spread;
                const StateT* __restrict__ tail = in + op.tail;
                if (op.head == kOpNone) {
                    std::copy_n(tail, m, out);
                } else if (search_out) {
                    const StateT* __restrict__ head = in + op.head;
#pragma omp simd
                    for (SizeType i = 0; i < m; ++i) {
                        out[i] = tail[i] + head[i];
                    }
                } else {
                    const StateT* __restrict__ head = in + op.head;
                    fdmt_stream_add(tail, head, out, m);
                }
            }
            if (!search_out) {
                fdmt_stream_fence();
            }
        }
    }

    const plans::FDMTPlan& m_plan;
    bool m_smear;
    int m_nthreads;
    SizeType m_nbeams{1};
    bool m_coarse_beams{false};
    SizeType m_state_slots{1};
    SizeType m_fuse;
    SizeType m_level;
    SizeType m_root;
    SizeType m_nchans;
    SizeType m_nsamps;
    SizeType m_chunk;
    SizeType m_search_from{0}; ///< first searched level (m_root: none)
    std::vector<std::vector<SizeType>> m_emit_off; ///< [l][row], searched l
    std::vector<std::vector<uint64_t>> m_emit_lag; ///< [l][row], searched l
    bool m_search_int{false};
    bool m_search_u32{true};
    SizeType m_state_elem{sizeof(float)};
    SizeType m_nbits{32};
    SizeType m_ring_elem{sizeof(float)};
    SizeType m_nonint_until{0};    ///< stream position (see BlockKind)
    SizeType m_nonpacked_until{0}; ///< stream position (float->packed guard)
    FDMTSkewWindows m_win;
    FDMTSkewWindows m_loc_win;

    float m_int_unit{1.0F};
    bool m_prod_u32{false};
    std::array<bool, 17> m_prod_u32_by_nbits{};
    std::vector<float> m_box_w;
    std::vector<FDMTBoxRound> m_box_round;

    std::vector<KSub> m_subs;
    std::vector<FusedGroup> m_groups;
    std::vector<GroupBatch> m_group_batches;
    std::vector<Leaf> m_leaves;
    int64_t m_need_back_max{0};
    SizeType m_ring_len{0};
    std::vector<int64_t> m_chan_reach;
    std::vector<SizeType> m_chan_ring_len;
    std::vector<SizeType> m_chan_ring_off;

    std::vector<std::vector<SizeType>> m_row_off; ///< per level, per row
    std::vector<SizeType> m_level_len;
    std::vector<SizeType> m_ring_f_off;
    FDMTLargeArray<float> m_ring_f;
    SizeType m_ring_f_floats{0}; ///< m_ring_f's planned size
    std::vector<std::vector<Op>> m_ops;

    SizeType m_tile{0};
    SizeType m_stripe_subs{1};
    SizeType m_sub_stripe_elems{0};
    SizeType m_half0_len{0};
    SizeType m_half1_len{0};
    SizeType m_group_a_elems{0};
    SizeType m_group_b_elems{0};
    bool m_shared_group{false};
    bool m_group_in_idle{false};
    FDMTLargeArray<float> m_state;
    FDMTLargeArray<std::byte> m_ring;
    FDMTLargeArray<std::byte> m_scratch;
    SizeType m_stripe_bytes{0};
    SizeType m_group_a_bytes{0};
    SizeType m_group_b_bytes{0};
    SizeType m_thread_scratch_bytes{0};
    SizeType m_stream_pos{0};
    SizeType m_valid_nsamps{std::numeric_limits<SizeType>::max()};
    const uint8_t* m_search_keep{nullptr};
    float m_search_fill{0.0F};
    Memory m_mem;
    bool m_allocated{false};
};

} // namespace dmt::algorithms::detail
