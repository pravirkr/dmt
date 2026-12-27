#pragma once

// FDMTFFTBoxcar packed input, drain(tail), drain() memory and
// estimate_minimum_memory(), shared by the CPU and GPU tests.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/fdmt_fft_boxcar.hpp"

#include "fdmt_boxcar_reference.hpp"
#include "test_helpers.hpp"
#include "test_random.hpp"

namespace boxcar_test {

/// Blocks of (beams, nchans, nsamps) integer codes (noise of `sigma` around
/// `mean`, a pulse at the block boundaries) as codes, packed rows and the
/// float values code - mean.
struct PackedBlocks {
    std::vector<std::vector<uint32_t>> codes;
    std::vector<std::vector<uint8_t>> packed;
    std::vector<std::vector<float>> floats;
};

inline PackedBlocks packed_blocks(const dmt::plans::FDMTPlan& plan,
                                  dmt::SizeType blocks,
                                  dmt::SizeType nbits,
                                  float mean,
                                  float sigma,
                                  dmt::SizeType beams = 1) {
    using dmt::SizeType;
    const SizeType rows   = beams * plan.get_nchans();
    const SizeType nsamps = plan.get_nsamps();
    const auto top = static_cast<float>(dmt::test::max_sample_value(nbits));
    PackedBlocks out;
    for (SizeType k = 0; k < blocks; ++k) {
        const auto noise =
            dmt::test_random::normal<float>(rows * nsamps, 7 + k);
        std::vector<uint32_t> codes(rows * nsamps);
        std::vector<float> values(rows * nsamps);
        for (SizeType i = 0; i < codes.size(); ++i) {
            const SizeType t  = i % nsamps;
            const float pulse = (t < 5 || t > nsamps - 7) ? 2.0F * sigma : 0.0F;
            const float v     = std::clamp(
                std::round(mean + (sigma * noise[i]) + pulse), 0.0F, top);
            codes[i]  = static_cast<uint32_t>(v);
            values[i] = v - mean;
        }
        out.packed.push_back(dmt::test::pack_rows(codes, rows, nsamps, nbits));
        out.codes.push_back(std::move(codes));
        out.floats.push_back(std::move(values));
    }
    return out;
}

/// Packed input is searched as float input of code - input_mean: the same
/// candidates bit for bit, through the stream, a short tail (odd, so a byte
/// mixes data and garbage padding) and the drain, with and without a kill
/// mask, on one and two beams. A stream of codes equal to input_mean finds
/// nothing.
inline void check_packed(const dmt::Exec& exec) {
    using namespace dmt; // NOLINT(google-build-using-namespace)
    using algorithms::FDMTFFTBoxcar;
    const plans::FDMTPlan plan(1100.0F, 1500.0F, 16, 512, 0.001F,
                               std::vector<IndexType>{0, 6, 15, 31});
    struct Width {
        SizeType nbits;
        float mean;
        float sigma;
        SizeType beams;
    };
    for (const auto& w : {Width{8, 100.0F, 8.0F, 1}, Width{4, 7.0F, 2.0F, 1},
                          Width{16, 30000.0F, 300.0F, 1},
                          Width{2, 1.5F, 0.8F, 1}, Width{8, 100.0F, 8.0F, 2}}) {
        for (const bool kill : {false, true}) {
            INFO("nbits " << w.nbits << " beams " << w.beams << " kill "
                          << kill);
            std::vector<uint8_t> mask;
            if (kill) {
                mask.assign(plan.get_nchans(), 1);
                mask[5] = 0;
            }
            BoxcarConfig fcfg;
            fcfg.max_boxcar    = 16;
            fcfg.detect_thresh = 4.0F;
            fcfg.noise_sigma   = w.sigma;
            BoxcarConfig pcfg  = fcfg;
            pcfg.input_nbits   = w.nbits;
            pcfg.input_mean    = w.mean;
            FDMTFFTBoxcar f(plan, fcfg, true, exec, w.beams, true,
                            algorithms::kFDMTDefaultMaxMemory, mask);
            FDMTFFTBoxcar p(plan, pcfg, true, exec, w.beams, true,
                            algorithms::kFDMTDefaultMaxMemory, mask);
            CHECK(p.get_config().input_nbits == w.nbits);
            // Packed blocks are fused directly (`code - mean`) into the FFT
            // fill without allocating an unpacked float32 copy of the block:
            // packed staging is zero and budgeted memory never exceeds float32.
            const SizeType rows = w.beams * plan.get_nchans();
            CHECK(p.get_memory_usage().staging == 0);
            CHECK(p.get_memory_usage().budgeted() <
                  f.get_memory_usage().budgeted());
            const auto in =
                packed_blocks(plan, 4, w.nbits, w.mean, w.sigma, w.beams);
            std::vector<RawCandidate> a;
            std::vector<RawCandidate> b;
            for (SizeType k = 0; k < 3; ++k) {
                append(a, f.execute(in.floats[k]));
                append(b, p.execute(std::span<const uint8_t>(in.packed[k])));
            }
            // The tail: 201 samples of data, garbage after.
            constexpr SizeType kTail = 201;
            auto ftail               = in.floats[3];
            auto codes               = in.codes[3];
            const auto top =
                static_cast<uint32_t>(test::max_sample_value(w.nbits));
            for (SizeType r = 0; r < rows; ++r) {
                for (SizeType t = kTail; t < plan.get_nsamps(); ++t) {
                    ftail[(r * plan.get_nsamps()) + t] = 500.0F;
                    codes[(r * plan.get_nsamps()) + t] = top;
                }
            }
            const auto ptail =
                test::pack_rows(codes, rows, plan.get_nsamps(), w.nbits);
            append(a, f.drain(std::span<const float>(ftail), kTail));
            append(b, p.drain(std::span<const uint8_t>(ptail), kTail));
            REQUIRE(a.size() > 4);
            compare_exact(b, a);
            CHECK(p.get_searched_nsamps() == (3 * plan.get_nsamps()) + kTail);
            CHECK_THROWS_AS(p.execute(in.floats[0]), std::logic_error);
        }
        BoxcarConfig cfg;
        cfg.max_boxcar    = 16;
        cfg.detect_thresh = 4.0F;
        cfg.noise_sigma   = w.sigma;
        cfg.input_nbits   = w.nbits;
        cfg.input_mean    = w.mean;
        FDMTFFTBoxcar flat(plan, cfg, true, exec);
        const std::vector<uint32_t> codes(plan.get_nchans() * plan.get_nsamps(),
                                          static_cast<uint32_t>(w.mean));
        const auto block = test::pack_rows(codes, plan.get_nchans(),
                                           plan.get_nsamps(), w.nbits);
        SizeType found   = 0;
        for (int k = 0; k < 3; ++k) {
            found +=
                flat.execute(std::span<const uint8_t>(block)).emitted_count;
        }
        found += flat.drain().emitted_count;
        CHECK(found == 0);
        // Float calls on a packed config (and the reverse) are rejected.
        FDMTFFTBoxcar fresh(plan, cfg, true, exec);
        CHECK_THROWS_AS(fresh.execute(std::vector<float>(codes.size())),
                        std::invalid_argument);
        cfg.input_nbits = 32;
        cfg.input_mean  = 0.0F;
        FDMTFFTBoxcar as_float(plan, cfg, true, exec);
        CHECK_THROWS_AS(as_float.execute(std::span<const uint8_t>(block)),
                        std::invalid_argument);
    }
    BoxcarConfig bad;
    bad.max_boxcar  = 16;
    bad.input_nbits = 3;
    CHECK_THROWS_AS(FDMTFFTBoxcar(plan, bad, true, exec),
                    std::invalid_argument);
    bad.input_nbits = 8;
    bad.input_mean  = 300.0F;
    CHECK_THROWS_AS(FDMTFFTBoxcar(plan, bad, true, exec),
                    std::invalid_argument);
    dmt::test::set_float_bits(bad.input_mean, 0x7FC00000U);
    CHECK_THROWS_AS(FDMTFFTBoxcar(plan, bad, true, exec),
                    std::invalid_argument);
}

/// drain(tail, n_tail) equals the stream continued with the tail's data and
/// zero blocks, on every endpoint before the end, whatever the padding holds.
inline void check_drain_tail(const dmt::Exec& exec) {
    using namespace dmt; // NOLINT(google-build-using-namespace)
    using algorithms::FDMTFFTBoxcar;
    const plans::FDMTPlan plan(700, 1200, 7, 733, 0.001F,
                               std::vector<IndexType>{0, 4, 17, 40, 97});
    const auto input         = waterfalls(plan, 1, 3);
    constexpr SizeType kTail = 301;
    const uint64_t n_end     = (2 * plan.get_nsamps()) + kTail;
    BoxcarConfig cfg;
    cfg.max_boxcar       = 37;
    cfg.wtsp             = 1;
    cfg.detect_thresh    = 2.0F;
    cfg.peak_mode        = PeakFindingMode::kAllAboveThreshold;
    cfg.max_candidates   = 500000;
    cfg.max_cands_per_dm = 0;
    auto zero_padded     = input[2];
    auto garbage         = input[2];
    for (SizeType c = 0; c < plan.get_nchans(); ++c) {
        for (SizeType t = kTail; t < plan.get_nsamps(); ++t) {
            zero_padded[(c * plan.get_nsamps()) + t] = 0.0F;
            garbage[(c * plan.get_nsamps()) + t]     = 1.0E3F;
        }
    }
    for (const bool frac : {true, false}) {
        INFO("frac " << frac);
        FDMTFFTBoxcar search(plan, cfg, true, exec, 1, frac);
        CHECK(search.get_search_latency() == search.get_output_latency());
        std::vector<RawCandidate> drained;
        append(drained, search.execute(input[0]));
        append(drained, search.execute(input[1]));
        const auto last = search.drain(std::span<const float>(garbage), kTail);
        append(drained, last);
        CHECK(last.input_sample_begin == n_end);
        CHECK(search.get_searched_nsamps() == n_end);
        for (const auto& c : drained) {
            REQUIRE(c.end_sample < n_end);
        }
        CHECK_THROWS_AS(search.execute(input[0]), std::logic_error);
        CHECK_THROWS_AS(search.drain(std::span<const float>(garbage), kTail),
                        std::logic_error);

        FDMTFFTBoxcar longer(plan, cfg, true, exec, 1, frac);
        std::vector<RawCandidate> expected;
        append(expected, longer.execute(input[0]));
        append(expected, longer.execute(input[1]));
        append(expected, longer.execute(zero_padded));
        const std::vector<float> zeros(zero_padded.size(), 0.0F);
        append(expected, longer.execute(zeros));
        append(expected, longer.flush());
        std::erase_if(expected, [&](const RawCandidate& c) {
            return c.end_sample >= n_end;
        });
        compare(drained, expected);

        search.reset_history();
        CHECK_THROWS_AS(search.drain(std::span<const float>(garbage), 0),
                        std::invalid_argument);
        CHECK_THROWS_AS(search.drain(std::span<const float>(garbage),
                                     plan.get_nsamps() + 1),
                        std::invalid_argument);
    }
}

/// drain() on packed input allocates nothing.
inline void check_drain_memory(const dmt::Exec& exec) {
    using namespace dmt; // NOLINT(google-build-using-namespace)
    using algorithms::FDMTFFTBoxcar;
    const plans::FDMTPlan plan(1000.0F, 1500.0F, 32, 512, 0.001F, 64);
    BoxcarConfig cfg;
    cfg.max_boxcar  = 8;
    cfg.input_nbits = 8;
    cfg.input_mean  = 127.5F;
    FDMTFFTBoxcar search(plan, cfg, true, exec);
    const std::vector<uint8_t> block(32 * 512, 128);
    (void)search.execute(std::span<const uint8_t>(block));
    const auto before = search.get_memory_usage();
    (void)search.drain();
    const auto after = search.get_memory_usage();
    CHECK(after.total() == before.total());
    CHECK(after.budgeted() == before.budgeted());
}

/// estimate_minimum_memory(): the smallest budget builds (with the
/// estimate's segment), one byte less does not. Built there, a drain(tail)
/// past the first segment ignores the tail's padding, float and packed.
inline void check_minimum_memory(const dmt::Exec& exec) {
    using namespace dmt; // NOLINT(google-build-using-namespace)
    using algorithms::FDMTFFTBoxcar;
    const plans::FDMTPlan plan(1000.0F, 1500.0F, 64, 4096, 0.001F, 80);
    BoxcarConfig cfg;
    cfg.max_boxcar      = 32;
    BoxcarConfig packed = cfg;
    packed.input_nbits  = 2;
    packed.input_mean   = 1.5F;
    for (const auto& c : {cfg, packed}) {
        INFO("nbits " << c.input_nbits);
        const auto e =
            FDMTFFTBoxcar::estimate_minimum_memory(plan, c, true, exec);
        const auto open = FDMTFFTBoxcar::estimate_memory(plan, c, true, exec);
        CHECK(e.usage.budgeted() <= e.max_memory_bytes);
        CHECK(e.chunk_nsamps < open.chunk_nsamps);
        const FDMTFFTBoxcar f(plan, c, true, exec, 1, true, e.max_memory_bytes);
        CHECK(f.get_chunk_nsamps() == e.chunk_nsamps);
        CHECK(f.get_memory_usage().budgeted() == e.usage.budgeted());
        CHECK_THROWS_AS(FDMTFFTBoxcar::estimate_memory(plan, c, true, exec, 1,
                                                       true,
                                                       e.max_memory_bytes - 1),
                        std::invalid_argument);

        const SizeType n_tail =
            std::min(e.chunk_nsamps + 77, plan.get_nsamps() - 1);
        REQUIRE(n_tail > e.chunk_nsamps);
        const auto in    = packed_blocks(plan, 2, 2, 1.5F, 0.8F);
        BoxcarConfig dc  = c;
        dc.detect_thresh = 3.0F;
        dc.noise_sigma   = 0.8F;
        std::vector<std::vector<RawCandidate>> found;
        for (const bool garbage : {false, true}) {
            FDMTFFTBoxcar s(plan, dc, true, exec, 1, true, e.max_memory_bytes);
            std::vector<RawCandidate> got;
            if (dc.input_nbits == 32) {
                auto tail = in.floats[1];
                for (SizeType r = 0; r < plan.get_nchans(); ++r) {
                    std::fill_n(
                        tail.begin() + static_cast<std::ptrdiff_t>(
                                           (r * plan.get_nsamps()) + n_tail),
                        plan.get_nsamps() - n_tail, garbage ? 1.0E3F : 0.0F);
                }
                append(got, s.execute(in.floats[0]));
                append(got, s.drain(std::span<const float>(tail), n_tail));
            } else {
                auto codes = in.codes[1];
                for (SizeType r = 0; r < plan.get_nchans(); ++r) {
                    std::fill_n(codes.begin() +
                                    static_cast<std::ptrdiff_t>(
                                        (r * plan.get_nsamps()) + n_tail),
                                plan.get_nsamps() - n_tail, garbage ? 3U : 0U);
                }
                const auto tail = test::pack_rows(codes, plan.get_nchans(),
                                                  plan.get_nsamps(), 2);
                append(got, s.execute(std::span<const uint8_t>(in.packed[0])));
                append(got, s.drain(std::span<const uint8_t>(tail), n_tail));
            }
            found.push_back(std::move(got));
        }
        REQUIRE(found[0].size() > 4);
        compare_exact(found[1], found[0]);
    }
}

} // namespace boxcar_test
