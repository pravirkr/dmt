#pragma once

// FDMTBoxcar per-call kill masks: plans, masks and packed streams, and two
// checks against the direct reference, shared by the CPU and GPU tests.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "dmt/algorithms/fdmt_boxcar.hpp"

#include "fdmt_boxcar_reference.hpp"
#include "test_helpers.hpp"

namespace boxcar_test {

using Masks = std::vector<std::vector<uint8_t>>;

/// How a block with an empty mask is searched: by the overload without a mask,
/// by that overload for the first block only (an empty span after it), or
/// always with an empty span.
enum class EmptyMask { kOverload, kOverloadFirst, kSpan };

/// Block k of a stream with masks[k]: one execute() call on host input, or on
/// device input with a stream.
template <typename Input, typename... Stream>
auto execute_masked(FDMTBoxcar& search,
                    const Input& block,
                    const Masks& masks,
                    SizeType k,
                    EmptyMask empty,
                    Stream... stream) {
    if (masks[k].empty() && (empty == EmptyMask::kOverload ||
                             (empty == EmptyMask::kOverloadFirst && k == 0))) {
        return search.execute(block, stream...);
    }
    return search.execute(block, std::span<const uint8_t>(masks[k]), stream...);
}

/// The candidates of host `blocks` with per-block masks, ended by flush() or,
/// with `drain`, by drain(). With `overflowed`, calls may overflow: it records
/// which ones did.
template <typename T>
std::vector<RawCandidate> run(FDMTBoxcar& search,
                              const std::vector<std::vector<T>>& blocks,
                              const Masks& masks,
                              bool drain      = false,
                              EmptyMask empty = EmptyMask::kOverload,
                              std::vector<bool>* overflowed = nullptr) {
    std::vector<RawCandidate> out;
    const auto add = [&](CandidateResultView view) {
        if (overflowed == nullptr) {
            append(out, view);
            return;
        }
        overflowed->push_back(view.overflowed());
        out.insert(out.end(), view.candidates.begin(), view.candidates.end());
    };
    for (SizeType k = 0; k < blocks.size(); ++k) {
        add(execute_masked(search, std::span<const T>(blocks[k]), masks, k,
                           empty));
    }
    add(drain ? search.drain() : search.flush());
    return out;
}

/// 32 channels, by default 400 samples per block; supports up to ~120 samples,
/// so a per-call mask fits with boxcars up to 37 (S + W - 1 <= 400).
inline plans::FDMTPlan mask_plan(SizeType depth, SizeType nsamps = 400) {
    return {700,     1200,   32,
            nsamps,  0.001F, std::vector<IndexType>{0, 3, 9, 20, 41, 77, 120},
            "valid", depth};
}

inline BoxcarConfig mask_config(PeakFindingMode mode,
                                SizeType max_boxcar = 37) {
    BoxcarConfig cfg;
    cfg.max_boxcar       = max_boxcar;
    cfg.wtsp             = 1.5F;
    cfg.detect_thresh    = 2.7F;
    cfg.peak_mode        = mode;
    cfg.max_candidates   = 1U << 20;
    cfg.max_cands_per_dm = 0;
    return cfg;
}

/// Live channels hold any value in 1..200, killed ones 0.
inline std::vector<uint8_t>
random_mask(SizeType n, unsigned seed, double killed) {
    std::mt19937 gen(seed);
    std::bernoulli_distribution kill(killed);
    std::vector<uint8_t> m(n);
    for (auto& v : m) {
        v = kill(gen) ? 0 : static_cast<uint8_t>(1 + (gen() % 200));
    }
    return m;
}

/// Eight masks that kill, revive and swap channels: a repeated one, an omitted
/// one, a wholly killed block and an all-ones one. With `first_empty`, the
/// first is omitted too: per-call masks then start in mid-stream.
inline Masks mask_list(bool first_empty = false) {
    return {first_empty ? std::vector<uint8_t>{} : random_mask(32, 11, 0.2),
            random_mask(32, 11, 0.2),
            random_mask(32, 12, 0.5),
            {},
            std::vector<uint8_t>(32, 0),
            random_mask(32, 13, 0.1),
            std::vector<uint8_t>(32, 1),
            random_mask(32, 14, 0.6)};
}

/// The masks that mask_runs() draws from by default: killing, reviving and
/// swapping channels, an omitted mask.
inline Masks mask_pool() {
    return {random_mask(32, 21, 0.2),
            random_mask(32, 22, 0.5),
            {},
            random_mask(32, 23, 0.1),
            std::vector<uint8_t>(32, 0)};
}

/// Per-block masks for `n` blocks: runs of 1..`max_run` blocks drawn from
/// `pool`.
inline Masks mask_runs(SizeType n,
                       SizeType max_run,
                       unsigned seed,
                       const Masks& pool = mask_pool()) {
    std::mt19937 gen(seed);
    Masks out;
    while (out.size() < n) {
        const auto& m        = pool[gen() % pool.size()];
        const SizeType run_n = 1 + (gen() % max_run);
        for (SizeType i = 0; i < run_n && out.size() < n; ++i) {
            out.push_back(m);
        }
    }
    return out;
}

/// The stream of `blocks` (one beam, nchans rows of `ns` samples each) cut
/// into blocks of `short_ns` samples (the tail that fills no block dropped).
inline std::vector<std::vector<float>>
reblock(const std::vector<std::vector<float>>& blocks,
        SizeType nchans,
        SizeType ns,
        SizeType short_ns) {
    const SizeType total = blocks.size() * ns;
    std::vector<std::vector<float>> out(total / short_ns,
                                        std::vector<float>(nchans * short_ns));
    for (SizeType t = 0; t < (total / short_ns) * short_ns; ++t) {
        for (SizeType c = 0; c < nchans; ++c) {
            out[t / short_ns][(c * short_ns) + (t % short_ns)] =
                blocks[t / ns][(c * ns) + (t % ns)];
        }
    }
    return out;
}

/// A packed depth with the code of zero input and the codes per unit input.
struct Depth {
    SizeType nbits;
    uint32_t mean;
    float scale;
};
inline constexpr Depth kDepth8{8, 128, 10.0F};

/// Codes of a float stream (round(mean + scale x), clamped to the depth),
/// packed per row, and the same codes minus the mean as float32: the float
/// engine on the latter is the packed engine's exact counterpart (killed
/// channels read the mean code there, zero here).
struct PackedStream {
    std::vector<std::vector<uint8_t>> packed;
    std::vector<std::vector<float>> centred;
};
inline PackedStream pack_stream(const std::vector<std::vector<float>>& input,
                                SizeType rows,
                                SizeType ns,
                                Depth d) {
    const auto mean = static_cast<float>(d.mean);
    const auto top  = static_cast<float>(test::max_sample_value(d.nbits));
    PackedStream out;
    for (const auto& block : input) {
        std::vector<uint32_t> codes(rows * ns);
        std::vector<float> centred(rows * ns);
        for (SizeType i = 0; i < codes.size(); ++i) {
            const float v = std::round(mean + (d.scale * block[i]));
            codes[i]      = static_cast<uint32_t>(std::clamp(v, 0.0F, top));
            centred[i]    = static_cast<float>(codes[i]) - mean;
        }
        out.packed.push_back(test::pack_rows(codes, rows, ns, d.nbits));
        out.centred.push_back(std::move(centred));
    }
    return out;
}

/// Masks that change every block (inside the dispersion sweep and the boxcars
/// of the pulses at every block boundary), alone and ANDed with a constructor
/// mask, match the direct reference, ended by flush() and by drain() (which
/// pads with the last mask). Then other_input(search, input, masks, expected)
/// may search the same stream another way.
template <typename OtherInput>
void check_masks_every_block(const Exec& exec,
                             EmptyMask empty,
                             const OtherInput& other_input) {
    const auto masks = mask_list();
    for (const SizeType depth : {SizeType{0}, SizeType{2}}) {
        const auto plan  = mask_plan(depth);
        const auto input = waterfalls(plan, 1, masks.size());
        for (const bool with_ctor : {false, true}) {
            const auto ctor =
                with_ctor ? random_mask(32, 99, 0.25) : std::vector<uint8_t>{};
            for (const auto mode :
                 {PeakFindingMode::kContiguousPeakPerWidth,
                  PeakFindingMode::kContiguousPeakAcrossWidths,
                  PeakFindingMode::kAllAboveThreshold}) {
                for (const bool trap : {false, true}) {
                    DYNAMIC_SECTION("depth " << depth << " ctor " << with_ctor
                                             << " mode "
                                             << static_cast<int>(mode)
                                             << " trapezoid " << trap) {
                        auto cfg            = mask_config(mode);
                        cfg.use_trapezoid   = trap;
                        const auto expected = masked_reference(
                            plan, cfg, true, input, ctor, masks);
                        REQUIRE(expected.candidates.size() > 50);
                        for (const SizeType chunk :
                             {SizeType{64}, plan.get_nsamps()}) {
                            FDMTBoxcar search(plan, cfg, true, exec, 1,
                                              algorithms::kFDMTAutoFuse, chunk,
                                              algorithms::kFDMTDefaultMaxMemory,
                                              ctor);
                            compare(run(search, input, masks, false, empty),
                                    expected.candidates);
                            search.reset_history();
                            compare(run(search, input, masks, true, empty),
                                    expected.candidates);
                            other_input(search, input, masks,
                                        expected.candidates);
                        }
                    }
                }
            }
        }
    }
}

/// Blocks shorter than the largest support + max_boxcar - 1 (157): a window
/// reaches back over several blocks and uses the history mask (its block's
/// channels and every channel live in its reach). Masks of `pool` change in
/// runs of 1-6 blocks; the stream is the same 800 samples for every block
/// length. Search latency 0 (no catch-all).
inline void check_masks_short_blocks(const Exec& exec,
                                     const std::vector<SizeType>& block_nsamps,
                                     const std::vector<bool>& with_ctors,
                                     const std::vector<PeakFindingMode>& modes,
                                     EmptyMask empty,
                                     const Masks& pool) {
    const auto stream = waterfalls(mask_plan(0), 1, 2);
    for (const SizeType depth : {SizeType{0}, SizeType{2}}) {
        for (const SizeType ns : block_nsamps) {
            const auto plan  = mask_plan(depth, ns);
            const auto input = reblock(stream, 32, 400, ns);
            const auto masks = mask_runs(input.size(), 6, 7, pool);
            for (const bool with_ctor : with_ctors) {
                const auto ctor = with_ctor ? random_mask(32, 99, 0.25)
                                            : std::vector<uint8_t>{};
                for (const auto mode : modes) {
                    DYNAMIC_SECTION("depth " << depth << " block " << ns
                                             << " ctor " << with_ctor
                                             << " mode "
                                             << static_cast<int>(mode)) {
                        const auto cfg      = mask_config(mode);
                        const auto expected = masked_reference(
                            plan, cfg, true, input, ctor, masks);
                        REQUIRE(expected.candidates.size() > 20);
                        FDMTBoxcar search(
                            plan, cfg, true, exec, 1, algorithms::kFDMTAutoFuse,
                            0, algorithms::kFDMTDefaultMaxMemory, ctor);
                        REQUIRE(search.get_search_latency() == 0);
                        compare(run(search, input, masks, false, empty),
                                expected.candidates);
                        search.reset_history();
                        compare(run(search, input, masks, true, empty),
                                expected.candidates);
                    }
                }
            }
        }
    }
}

} // namespace boxcar_test
