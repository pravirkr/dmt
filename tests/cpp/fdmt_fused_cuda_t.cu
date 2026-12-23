#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>
#include <thrust/device_vector.h>

#include "dmt/algorithms/fdmt.hpp"

#include "test_gpu_compat.cuh"
#include "test_helpers.hpp"

// FDMT level fusion (the fuse_levels constructor parameter). The fused
// kernel does the same float additions as the level-by-level kernels, so fused
// vs unfused on the GPU is bit-exact for any input; against FDMT the input
// is integer-valued, which keeps every sum exact under fast-math. Packed
// input with box smearing rounds the box means (fdmt_box_weights.hpp), so
// its reference is the CPU engine on the same packed input.

namespace dmt {

using algorithms::FDMT;
using algorithms::kFDMTAutoFuse;

namespace {

constexpr float kFMin  = 1000.0F;
constexpr float kFMax  = 1500.0F;
constexpr float kTsamp = 0.001F;
// fuse_levels / int_tree of the original level-by-level float path.
constexpr SizeType kUnfused = 0;
constexpr bool kFloatTree   = false;

std::vector<float> random_floats(SizeType n, unsigned seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis;
    std::vector<float> v(n);
    for (auto& x : v) {
        x = dis(gen);
    }
    return v;
}

template <typename Fdmt>
std::vector<float> run(Fdmt& fdmt, const std::vector<float>& wf) {
    std::vector<float> dmt(fdmt.get_nbeams() * fdmt.get_plan().get_dmt_size(),
                           -777.0F);
    fdmt.execute(std::span<const float>(wf), std::span<float>(dmt));
    return dmt;
}

template <typename Fdmt>
std::vector<float> run_2bit(Fdmt& fdmt, const std::vector<uint8_t>& wf) {
    std::vector<float> dmt(fdmt.get_nbeams() * fdmt.get_plan().get_dmt_size(),
                           -777.0F);
    fdmt.execute(std::span<const uint8_t>(wf), 2, std::span<float>(dmt));
    return dmt;
}

// Leading dmt_size values of every beam (dmt_size apart), concatenated.
template <typename Fdmt>
std::vector<float> beams(const Fdmt& fdmt, const std::vector<float>& dmt) {
    const auto stride = fdmt.get_plan().get_dmt_size();
    const auto n      = fdmt.get_plan().get_dmt_size();
    std::vector<float> out;
    for (SizeType b = 0; b < fdmt.get_nbeams(); ++b) {
        out.insert(out.end(),
                   dmt.begin() + static_cast<std::ptrdiff_t>(b * stride),
                   dmt.begin() + static_cast<std::ptrdiff_t>((b * stride) + n));
    }
    return out;
}

} // namespace

TEST_CASE("FDMT fused levels are bit-exact with the unfused kernels",
          "[fdmt_gpu][gpu]") {
    struct Case {
        SizeType nchans;
        SizeType nsamps;
        IndexType dt_max;
        IndexType dt_min;
    };
    const std::vector<Case> cases = {
        {64, 256, 48, 0},    // even tree
        {37, 100, 40, 0},    // odd channel counts -> copy sub-bands
        {64, 256, 32, -32},  // symmetric DM range
        {32, 128, -4, -40},  // purely negative
        {16, 128, 90, 60},   // wide level-0 boxes
        {4, 64, 8, 0},       // fewer levels than the requested depth
        {1024, 1500, 256, 0} // several tiles per row
    };
    for (const auto& c : cases) {
        for (const std::string mode : {"full", "roll", "valid"}) {
            for (const bool smearing : {true, false}) {
                DYNAMIC_SECTION("nchans=" << c.nchans << " dt=[" << c.dt_min
                                          << "," << c.dt_max << "] mode="
                                          << mode << " smearing=" << smearing) {
                    const auto wf =
                        random_floats(2 * c.nchans * c.nsamps,
                                      static_cast<unsigned>(c.nchans));
                    FDMT ref(kFMin, kFMax, c.nchans, c.nsamps, kTsamp, c.dt_max,
                             c.dt_min, 1, smearing, mode, test::gpu_exec(), 2,
                             kUnfused);
                    REQUIRE(ref.get_fuse_levels() == 0);
                    const auto expected = beams(ref, run(ref, wf));
                    for (const SizeType fuse :
                         {SizeType{1}, SizeType{2}, SizeType{3}, SizeType{5},
                          kFDMTAutoFuse}) {
                        FDMT gpu(kFMin, kFMax, c.nchans, c.nsamps, kTsamp,
                                 c.dt_max, c.dt_min, 1, smearing, mode,
                                 test::gpu_exec(), 2, fuse);
                        INFO("fuse=" << fuse
                                     << " effective=" << gpu.get_fuse_levels());
                        const auto got = beams(gpu, run(gpu, wf));
                        if (fuse == kFDMTAutoFuse && mode == "valid") {
                            // Automatic fusion may compute the low levels
                            // directly from running sums (fdmt_direct.hpp):
                            // equal within float rounding.
                            float scale = 0.0F;
                            for (const float v : expected) {
                                scale = std::max(scale, std::abs(v));
                            }
                            REQUIRE_THAT(
                                got, Catch::Matchers::Approx(expected).margin(
                                         1e-5 * scale));
                        } else {
                            REQUIRE_THAT(got,
                                         Catch::Matchers::Equals(expected));
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("FDMT fused packed int tree matches FDMT", "[fdmt_gpu][gpu]") {
    for (const std::string mode : {"full", "roll", "valid"}) {
        for (const bool smearing : {true, false}) {
            DYNAMIC_SECTION("mode=" << mode << " smearing=" << smearing) {
                const SizeType nchans = 256;
                const SizeType nsamps = 300;
                const auto wf = test::random_packed(nchans, nsamps, 2, 5);
                // Packed reference: the CPU float tree on the same packed
                // input (bit-exact); float input within the rounding bound
                // with box smearing, exactly without (separate engines: a
                // valid-mode execute() continues the stream).
                FDMT cpu(kFMin, kFMax, nchans, nsamps, kTsamp, 64, 0, 1,
                         smearing, mode, Exec::cpu(1), 1, kUnfused, kFloatTree);
                FDMT cpu_f32(kFMin, kFMax, nchans, nsamps, kTsamp, 64, 0, 1,
                             smearing, mode, Exec::cpu(1), 1, kUnfused,
                             kFloatTree);
                const auto expected = beams(cpu, run_2bit(cpu, wf.packed));
                const auto expected_f32 =
                    beams(cpu_f32, run(cpu_f32, wf.values));
                if (smearing) {
                    test::require_packed_near(expected, expected_f32,
                                              cpu.get_plan(), 1);
                } else {
                    REQUIRE_THAT(expected,
                                 Catch::Matchers::Equals(expected_f32));
                }
                for (const SizeType fuse :
                     {SizeType{2}, SizeType{4}, kFDMTAutoFuse}) {
                    FDMT gpu(kFMin, kFMax, nchans, nsamps, kTsamp, 64, 0, 1,
                             smearing, mode, test::gpu_exec(), 1, fuse, true);
                    REQUIRE_THAT(beams(gpu, run_2bit(gpu, wf.packed)),
                                 Catch::Matchers::Equals(expected));
                }
            }
        }
    }
}

TEST_CASE("FDMT fused valid-mode streaming matches FDMT", "[fdmt_gpu][gpu]") {
    // Blocks shorter than the fused levels' delays exercise the history
    // shift written by the first tile. One stream alternates between a fused
    // and an unfused engine through save_history()/load_history().
    const SizeType nchans = 32;
    const SizeType nbeams = 2;
    for (const SizeType block : {4, 16, 64, 700}) {
        for (const bool smearing : {true, false}) {
            DYNAMIC_SECTION("block=" << block << " smearing=" << smearing) {
                FDMT cpu(kFMin, kFMax, nchans, block, kTsamp, 48, -8, 1,
                         smearing, "valid", Exec::cpu(1), nbeams, kUnfused,
                         kFloatTree);
                FDMT fused(kFMin, kFMax, nchans, block, kTsamp, 48, -8, 1,
                           smearing, "valid", test::gpu_exec(), nbeams, 3);
                FDMT unfused(kFMin, kFMax, nchans, block, kTsamp, 48, -8, 1,
                             smearing, "valid", test::gpu_exec(), nbeams,
                             kUnfused);
                thrust::device_vector<float> hist(fused.history_state_size(),
                                                  0.0F);
                const DeviceSpan<float> hist_out(
                    thrust::raw_pointer_cast(hist.data()), hist.size());
                const DeviceSpan<const float> hist_in(
                    thrust::raw_pointer_cast(hist.data()), hist.size());
                // A cold stream's history (with its header), for the first
                // load; the fused and unfused engines share the layout.
                fused.save_history(hist_out);
                for (SizeType b = 0; b < 8; ++b) {
                    FDMT& gpu = (b % 3 == 2) ? unfused : fused;
                    const auto wf =
                        test::random_packed(nbeams * nchans, block, 2,
                                            static_cast<unsigned>(80 + b));
                    gpu.load_history(hist_in);
                    const auto got = beams(gpu, run_2bit(gpu, wf.packed));
                    gpu.save_history(hist_out);
                    cudaDeviceSynchronize();
                    REQUIRE_THAT(got, Catch::Matchers::Equals(beams(
                                          cpu, run_2bit(cpu, wf.packed))));
                }
            }
        }
    }
}

TEST_CASE("FDMT direct low levels stream exactly like the tree",
          "[fdmt_gpu][gpu]") {
    // Many delays per channel: the tile fusion stops short of depth 3, so
    // automatic fusion computes levels 0..3 from running sums
    // (fdmt_direct.hpp). Integer-valued input keeps every sum exact, so the
    // stream must equal the CPU tree bit for bit -- across direct chunks,
    // tree chunks of an unfused engine and the stepper, handed over through
    // save_history()/load_history() (which rebuilds the levels' histories,
    // and after which the window refills).
    const SizeType nchans  = 64;
    const SizeType nbeams  = 2;
    const IndexType dt_max = 1200;
    for (const SizeType block : {SizeType{1500}, SizeType{300}}) {
        for (const SizeType chunk : {SizeType{0}, SizeType{256}}) {
            DYNAMIC_SECTION("block=" << block << " chunk=" << chunk) {
                const auto make = [&](Exec exec, SizeType fuse, SizeType c) {
                    return FDMT(kFMin, kFMax, nchans, block, kTsamp, dt_max, 0,
                                1, true, "valid", exec, nbeams, fuse,
                                kFloatTree, c);
                };
                FDMT cpu     = make(Exec::cpu(), kUnfused, 0);
                FDMT direct  = make(test::gpu_exec(), kFDMTAutoFuse, chunk);
                FDMT tree    = make(test::gpu_exec(), kUnfused, chunk);
                FDMT stepper = make(test::gpu_exec(), kFDMTAutoFuse, block);
                REQUIRE(make(test::gpu_exec(), 3, chunk).get_fuse_levels() < 3);
                REQUIRE(direct.get_fuse_levels() == 3);
                thrust::device_vector<float> hist(direct.history_state_size(),
                                                  0.0F);
                const DeviceSpan<float> hist_out(
                    thrust::raw_pointer_cast(hist.data()), hist.size());
                const DeviceSpan<const float> hist_in(
                    thrust::raw_pointer_cast(hist.data()), hist.size());
                direct.save_history(hist_out); // a cold stream's history
                std::mt19937 gen(7 + static_cast<unsigned>(block + chunk));
                std::uniform_int_distribution<int> dis(0, 7);
                for (SizeType b = 0; b < 12; ++b) {
                    INFO("block " << b);
                    std::vector<float> wf(nbeams * nchans * block);
                    for (auto& v : wf) {
                        v = static_cast<float>(dis(gen));
                    }
                    const auto expected = beams(cpu, run(cpu, wf));
                    std::vector<float> got;
                    if (b % 4 == 3) {
                        tree.load_history(hist_in);
                        got = beams(tree, run(tree, wf));
                        tree.save_history(hist_out);
                    } else if (b % 6 == 5) {
                        // The stepper runs the tree on the direct engine's
                        // own (rebuilt) histories.
                        stepper.load_history(hist_in);
                        thrust::device_vector<float> d_wf(wf.begin(), wf.end());
                        thrust::device_vector<float> d_dmt(
                            nbeams * stepper.get_plan().get_dmt_size());
                        stepper.reset(
                            DeviceSpan<const float>(
                                thrust::raw_pointer_cast(d_wf.data()),
                                d_wf.size()),
                            DeviceSpan<float>(
                                thrust::raw_pointer_cast(d_dmt.data()),
                                d_dmt.size()));
                        stepper.advance_until_remaining(0);
                        stepper.finalize();
                        std::vector<float> h(d_dmt.size());
                        thrust::copy(d_dmt.begin(), d_dmt.end(), h.begin());
                        got = beams(stepper, h);
                        stepper.save_history(hist_out);
                    } else {
                        // Consecutive direct blocks run from the engine's
                        // own state; reload only after another engine ran.
                        if (b % 4 == 0 || b % 6 == 0) {
                            direct.load_history(hist_in);
                        }
                        got = beams(direct, run(direct, wf));
                        direct.save_history(hist_out);
                    }
                    cudaDeviceSynchronize();
                    REQUIRE_THAT(got, Catch::Matchers::Equals(expected));
                }
            }
        }
    }
}

TEST_CASE("FDMT direct levels wrap 16-bit running sums exactly",
          "[fdmt_gpu][gpu]") {
    // A direct chunk of a whole 66560-sample block plus its 1200-sample
    // window, of 16-bit codes near 65535: the uint32 running sums wrap
    // modulo 2^32, and their differences (every box) stay exact. Sums
    // above 2^24 units round in float, as on the tree.
    const SizeType nchans  = 64;
    const SizeType block   = 66560;
    const IndexType dt_max = 1200;
    const auto make        = [&](Exec exec, SizeType fuse, SizeType c) {
        return FDMT(kFMin, kFMax, nchans, block, kTsamp, dt_max, 0, 1, true,
                    "valid", exec, 1, fuse, true, c);
    };
    FDMT cpu    = make(Exec::cpu(), kUnfused, 0);
    FDMT direct = make(test::gpu_exec(), kFDMTAutoFuse, block);
    REQUIRE(direct.get_fuse_levels() == 3);
    REQUIRE(direct.get_chunk_nsamps() == block);
    std::mt19937 gen(11);
    // Even the smallest code keeps every running sum above 2^32.
    constexpr int kMinCode = 64000;
    REQUIRE(static_cast<uint64_t>(kMinCode) *
                (block + static_cast<SizeType>(dt_max)) >
            (uint64_t{1} << 32U));
    std::uniform_int_distribution<int> code(kMinCode, 65535);
    for (SizeType b = 0; b < 2; ++b) {
        INFO("block " << b);
        std::vector<uint8_t> wf(nchans * block * 2);
        for (SizeType i = 0; i < nchans * block; ++i) {
            const auto v    = static_cast<uint16_t>(code(gen));
            wf[2 * i]       = static_cast<uint8_t>(v & 0xFFU);
            wf[(2 * i) + 1] = static_cast<uint8_t>(v >> 8U);
        }
        std::vector<float> want(cpu.get_plan().get_dmt_size());
        std::vector<float> got(direct.get_plan().get_dmt_size(), -777.0F);
        cpu.execute(std::span<const uint8_t>(wf), 16, std::span<float>(want));
        direct.execute(std::span<const uint8_t>(wf), 16, std::span<float>(got));
        float scale = 0.0F;
        for (const float v : want) {
            scale = std::max(scale, std::abs(v));
        }
        REQUIRE_THAT(got, Catch::Matchers::Approx(want).margin(1e-5 * scale));
    }
}

TEST_CASE("FDMT direct low levels take packed input like the tree",
          "[fdmt_gpu][gpu]") {
    // The plan of the test above, with packed input on the default
    // int_tree levels: level 3 is the exact integer sum of the leaves'
    // rounded box means (fdmt_box_weights.hpp), stored in level 3's type.
    // Below 2^24 integer units every float sum of the tree is exact too, so
    // 1/2/4-bit streams equal the tree bit for bit -- the CPU tree across
    // direct chunks, tree chunks and the stepper (handed over through
    // save_history()/load_history(), which rebuilds the levels' histories
    // with the rounded box means), and a GPU tree engine streaming alone.
    // 8/16-bit sums may exceed 2^24 units: equal within float rounding.
    const SizeType nchans  = 64;
    const SizeType nbeams  = 2;
    const IndexType dt_max = 1200;
    for (const SizeType nbits : {1, 2, 4, 8, 16}) {
        for (const SizeType block : {SizeType{1500}, SizeType{300}}) {
            for (const SizeType chunk : {SizeType{0}, SizeType{256}}) {
                for (const bool smearing : {true, false}) {
                    DYNAMIC_SECTION("nbits=" << nbits << " block=" << block
                                             << " chunk=" << chunk
                                             << " smearing=" << smearing) {
                        const auto make = [&](Exec exec, SizeType fuse,
                                              SizeType c) {
                            return FDMT(kFMin, kFMax, nchans, block, kTsamp,
                                        dt_max, 0, 1, smearing, "valid", exec,
                                        nbeams, fuse, true, c);
                        };
                        FDMT cpu = make(Exec::cpu(), kUnfused, 0);
                        FDMT direct =
                            make(test::gpu_exec(), kFDMTAutoFuse, chunk);
                        FDMT tree     = make(test::gpu_exec(), kUnfused, chunk);
                        FDMT gpu_tree = make(test::gpu_exec(), kUnfused, chunk);
                        FDMT stepper =
                            make(test::gpu_exec(), kFDMTAutoFuse, block);
                        const bool exact = nbits <= 4;
                        REQUIRE(direct.get_fuse_levels() == 3);
                        thrust::device_vector<float> hist(
                            direct.history_state_size(), 0.0F);
                        const DeviceSpan<float> hist_out(
                            thrust::raw_pointer_cast(hist.data()), hist.size());
                        const DeviceSpan<const float> hist_in(
                            thrust::raw_pointer_cast(hist.data()), hist.size());
                        direct.save_history(hist_out); // a cold stream
                        const auto run_packed =
                            [&](FDMT& f, const std::vector<uint8_t>& wf) {
                                std::vector<float> dmt(
                                    nbeams * f.get_plan().get_dmt_size(),
                                    -777.0F);
                                f.execute(std::span<const uint8_t>(wf), nbits,
                                          std::span<float>(dmt));
                                return beams(f, dmt);
                            };
                        const auto check = [&](const std::vector<float>& got,
                                               const std::vector<float>& ref) {
                            if (exact) {
                                REQUIRE_THAT(got, Catch::Matchers::Equals(ref));
                                return;
                            }
                            float scale = 0.0F;
                            for (const float v : ref) {
                                scale = std::max(scale, std::abs(v));
                            }
                            REQUIRE_THAT(got,
                                         Catch::Matchers::Approx(ref).margin(
                                             1e-5 * scale));
                        };
                        for (SizeType b = 0; b < 12; ++b) {
                            INFO("block " << b);
                            const auto wf = test::random_packed(
                                nbeams * nchans, block, nbits,
                                static_cast<unsigned>(31 + b + block + chunk +
                                                      nbits));
                            const auto expected = run_packed(cpu, wf.packed);
                            std::vector<float> got;
                            if (b % 4 == 3) {
                                tree.load_history(hist_in);
                                got = run_packed(tree, wf.packed);
                                tree.save_history(hist_out);
                            } else if (b % 6 == 5) {
                                // The stepper runs the tree on the direct
                                // engine's own (rebuilt) histories.
                                stepper.load_history(hist_in);
                                thrust::device_vector<uint8_t> d_wf(
                                    wf.packed.begin(), wf.packed.end());
                                thrust::device_vector<float> d_dmt(
                                    nbeams * stepper.get_plan().get_dmt_size());
                                stepper.reset(
                                    DeviceSpan<const uint8_t>(
                                        thrust::raw_pointer_cast(d_wf.data()),
                                        d_wf.size()),
                                    nbits,
                                    DeviceSpan<float>(
                                        thrust::raw_pointer_cast(d_dmt.data()),
                                        d_dmt.size()));
                                stepper.advance_until_remaining(0);
                                stepper.finalize();
                                std::vector<float> h(d_dmt.size());
                                thrust::copy(d_dmt.begin(), d_dmt.end(),
                                             h.begin());
                                got = beams(stepper, h);
                                stepper.save_history(hist_out);
                            } else {
                                // Consecutive direct blocks run from the
                                // engine's own state; reload only after
                                // another engine ran.
                                if (b % 4 == 0 || b % 6 == 0) {
                                    direct.load_history(hist_in);
                                }
                                got = run_packed(direct, wf.packed);
                                direct.save_history(hist_out);
                            }
                            cudaDeviceSynchronize();
                            check(got, expected);
                            REQUIRE_THAT(run_packed(gpu_tree, wf.packed),
                                         Catch::Matchers::Equals(expected));
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("FDMT direct low levels packed host history reload",
          "[fdmt_gpu][gpu]") {
    const SizeType nchans  = 64;
    const SizeType nbeams  = 2;
    const IndexType dt_max = 1200;
    const SizeType block   = 1500;
    for (const SizeType nbits : {SizeType{1}, SizeType{2}, SizeType{4}}) {
        DYNAMIC_SECTION("nbits=" << nbits) {
            const auto make = [&](Exec exec, SizeType fuse) {
                return FDMT(kFMin, kFMax, nchans, block, kTsamp, dt_max, 0, 1,
                            true, "valid", exec, nbeams, fuse, true, 0);
            };
            FDMT cpu    = make(Exec::cpu(), kUnfused);
            FDMT direct = make(test::gpu_exec(), kFDMTAutoFuse);
            FDMT tree   = make(test::gpu_exec(), kUnfused);
            REQUIRE(direct.get_fuse_levels() == 3);
            std::vector<float> hist(direct.history_state_size(), 0.0F);
            direct.save_history(std::span<float>(hist));
            const auto run_packed = [&](FDMT& f,
                                        const std::vector<uint8_t>& wf) {
                std::vector<float> dmt(nbeams * f.get_plan().get_dmt_size(),
                                       -777.0F);
                f.execute(std::span<const uint8_t>(wf), nbits,
                          std::span<float>(dmt));
                return beams(f, dmt);
            };
            for (SizeType b = 0; b < 8; ++b) {
                INFO("block " << b);
                const auto wf =
                    test::random_packed(nbeams * nchans, block, nbits,
                                        static_cast<unsigned>(91 + b + nbits));
                const auto expected = run_packed(cpu, wf.packed);
                std::vector<float> got;
                if (b % 3 == 2) {
                    tree.load_history(std::span<const float>(hist));
                    got = run_packed(tree, wf.packed);
                    tree.save_history(std::span<float>(hist));
                } else {
                    if (b % 3 == 0) {
                        direct.load_history(std::span<const float>(hist));
                    }
                    got = run_packed(direct, wf.packed);
                    direct.save_history(std::span<float>(hist));
                }
                REQUIRE_THAT(got, Catch::Matchers::Equals(expected));
            }
        }
    }
}

TEST_CASE("FDMT multi-beam unskewed direct path keeps per-beam history",
          "[fdmt_gpu][gpu]") {
    const SizeType nchans  = 64;
    const SizeType nbeams  = 2;
    const IndexType dt_max = 1200;
    const SizeType block   = 1500;
    for (const SizeType nbits : {SizeType{4}, SizeType{8}}) {
        for (const bool smearing : {false, true}) {
            DYNAMIC_SECTION("nbits=" << nbits << " smearing=" << smearing) {
                const auto make = [&](Exec exec, SizeType fuse) {
                    return FDMT(kFMin, kFMax, nchans, block, kTsamp, dt_max, 0,
                                1, smearing, "valid", exec, nbeams, fuse, true,
                                block);
                };
                FDMT cpu    = make(Exec::cpu(), kUnfused);
                FDMT direct = make(test::gpu_exec(), kFDMTAutoFuse);
                FDMT tree   = make(test::gpu_exec(), kUnfused);
                REQUIRE(direct.get_fuse_levels() == 3);

                const SizeType dsz = nbeams * cpu.get_plan().get_dmt_size();
                std::vector<float> wf_f(nbeams * nchans * block);
                for (SizeType b = 0; b < nbeams; ++b) {
                    for (SizeType i = 0; i < nchans * block; ++i) {
                        wf_f[(b * nchans * block) + i] =
                            static_cast<float>(500 + (b * 200) + (i % 17));
                    }
                }
                const auto wf_a =
                    test::random_packed(nbeams * nchans, block, nbits, 101);
                const auto wf_b =
                    test::random_packed(nbeams * nchans, block, nbits, 202);
                const auto wf_c =
                    test::random_packed(nbeams * nchans, block, nbits, 303);

                std::vector<float> out_cpu(dsz), out_gpu(dsz);
                cpu.execute(wf_f, out_cpu);
                direct.execute(wf_f, out_gpu);
                cpu.execute(std::span<const uint8_t>(wf_a.packed), nbits,
                            out_cpu);
                direct.execute(std::span<const uint8_t>(wf_a.packed), nbits,
                               out_gpu);
                cpu.execute(std::span<const uint8_t>(wf_b.packed), nbits,
                            out_cpu);
                direct.execute(std::span<const uint8_t>(wf_b.packed), nbits,
                               out_gpu);

                std::vector<float> hist(direct.history_state_size());
                direct.save_history(std::span<float>(hist));
                tree.load_history(std::span<const float>(hist));

                cpu.execute(std::span<const uint8_t>(wf_c.packed), nbits,
                            out_cpu);
                tree.execute(std::span<const uint8_t>(wf_c.packed), nbits,
                             out_gpu);
                const auto got = beams(tree, out_gpu);
                const auto ref = beams(cpu, out_cpu);
                REQUIRE(got.size() == ref.size());
                const float margin = 0.5F * static_cast<float>(nchans);
                for (SizeType i = 0; i < got.size(); ++i) {
                    INFO("i=" << i << " got=" << got[i] << " ref=" << ref[i]);
                    REQUIRE(std::abs(got[i] - ref[i]) <= margin);
                }
            }
        }
    }
}

TEST_CASE("FDMT fusion depth resolution and memory usage", "[fdmt_gpu][gpu]") {
    const auto make = [](SizeType fuse) {
        return FDMT(704.0F, 1216.0F, 4096, 2048, 0.00008192F, 2048, 0, 1, true,
                    "valid", test::gpu_exec(), 1, fuse);
    };
    // Default: automatic, and a realistic band fuses at least one level.
    auto automatic    = make(kFDMTAutoFuse);
    const auto niters = automatic.get_plan().get_niters();
    CHECK(automatic.get_fuse_levels() >= 1);
    CHECK(automatic.get_fuse_levels() <= niters);
    CHECK(automatic.get_int_tree());
    CHECK(make(0).get_fuse_levels() == 0);
    CHECK(make(2).get_fuse_levels() == 2);
    const auto deep = make(99);
    CHECK(deep.get_fuse_levels() >= 1);
    CHECK(deep.get_fuse_levels() <= 8);

    // The state is two halves of the largest level below the root (the
    // root goes straight to the output, which is exactly dmt_size). The
    // level-0 history and the fused levels' tree history are double-buffered
    // FIFOs; the levels above share one in-place ring.
    const auto mem  = automatic.get_memory_usage();
    const auto& pln = automatic.get_plan();
    REQUIRE(automatic.get_chunk_nsamps() == pln.get_nsamps());
    SizeType largest = 0;
    for (SizeType l = 0; l < pln.get_niters(); ++l) {
        largest =
            std::max(largest, pln.get_container().state_shape[l].nelements);
    }
    CHECK(mem.state == 2 * largest * sizeof(float));
    SizeType fused_tree = 0;
    for (SizeType l = 1; l <= automatic.get_fuse_levels(); ++l) {
        for (const auto& c : pln.get_container().coordinates_sum[l]) {
            fused_tree += c.delay;
        }
    }
    CHECK(mem.history == (2 * pln.get_history_size() + fused_tree +
                          pln.get_tree_history_size()) *
                             sizeof(float));
    CHECK(mem.output == pln.get_dmt_size() * sizeof(float));
    CHECK(mem.plan > 0);
    CHECK(mem.workspace > 0);                         // fused tables
    CHECK(make(0).get_memory_usage().workspace == 0); // no fusion

    // The stepper stays unfused and inspectable.
    const SizeType nchans = 64;
    const SizeType nsamps = 256;
    FDMT small(kFMin, kFMax, nchans, nsamps, kTsamp, 32, 0, 1, true, "valid",
               test::gpu_exec(), 1, 3);
    const auto wf = random_floats(nchans * nsamps, 3);
    thrust::device_vector<float> d_wf(wf.begin(), wf.end());
    thrust::device_vector<float> d_dmt(small.get_plan().get_dmt_size());
    small.reset(DeviceSpan<const float>(thrust::raw_pointer_cast(d_wf.data()),
                                        d_wf.size()),
                DeviceSpan<float>(thrust::raw_pointer_cast(d_dmt.data()),
                                  d_dmt.size()));
    REQUIRE(small.current_level() == 0);
    REQUIRE_NOTHROW(small.view_level_data_device());
    small.finalize();
}

TEST_CASE("FDMT estimate_memory equals the constructed instance (gpu)",
          "[fdmt_gpu][gpu][budget]") {
    const auto gpu = test::gpu_exec();
    struct Case {
        plans::FDMTPlan plan;
        SizeType fuse;
        SizeType chunk;
        SizeType budget;
    };
    const SizeType big = algorithms::kFDMTDefaultMaxMemory;
    const plans::FDMTPlan budget_plan(1100.0F, 1714.0F, 1152, 4096, 455.6e-6F,
                                      2700);
    const SizeType half_budget =
        FDMT::estimate_memory(budget_plan, true, gpu, 2).usage.total() / 2;
    const std::vector<Case> cases{
        {plans::FDMTPlan(1000.0F, 1500.0F, 256, 2048, 0.001F, 400),
         kFDMTAutoFuse, 0, big},
        {plans::FDMTPlan(1000.0F, 1500.0F, 256, 2048, 0.001F, 400), kUnfused,
         256, big},
        {plans::FDMTPlan(1000.0F, 1500.0F, 256, 2048, 0.001F, 400, 0, 1,
                         "full"),
         kFDMTAutoFuse, 0, big},
        // Direct levels and a budget-chosen chunk.
        {budget_plan, kFDMTAutoFuse, 0, half_budget},
        // A subband plan (skewed direct levels and windowed top).
        {plans::FDMTPlan(1100.0F, 1714.0F, 1152, 4096, 455.6e-6F, 2700, 0, 1,
                         "valid", 2),
         kFDMTAutoFuse, 0, big},
    };
    for (const auto& c : cases) {
        INFO("nchans " << c.plan.get_nchans() << " fuse " << c.fuse << " chunk "
                       << c.chunk << " budget " << c.budget);
        const auto e = FDMT::estimate_memory(c.plan, true, gpu, 2, c.fuse, true,
                                             c.chunk, c.budget);
        FDMT f(c.plan, true, gpu, 2, c.fuse, true, c.chunk, c.budget);
        const auto got = f.get_memory_usage();
        CHECK(e.usage.plan == got.plan);
        CHECK(e.usage.state == got.state);
        CHECK(e.usage.history == got.history);
        CHECK(e.usage.workspace == got.workspace);
        CHECK(e.usage.output == got.output);
        CHECK(e.usage.pinned == 0);
        CHECK(got.pinned == 0);
        CHECK(e.chunk_nsamps == f.get_chunk_nsamps());
        if (c.plan.get_mode() == std::string_view("valid")) {
            // The first host call stages what host_staging / host_pinned say.
            std::vector<float> in(2 * c.plan.get_nchans() *
                                  c.plan.get_nsamps());
            std::vector<float> out(2 * c.plan.get_dmt_size());
            f.execute(std::span<const float>(in), std::span<float>(out));
            CHECK(f.get_memory_usage().total() == got.total() + e.host_staging);
            CHECK(f.get_memory_usage().pinned == e.host_pinned);
            // save_history() and load_history() must not allocate extra
            // history buffers mid-stream.
            std::vector<float> hist(f.history_state_size());
            f.save_history(hist);
            f.load_history(hist);
            CHECK(f.get_memory_usage().history == got.history);
        }
    }
    SECTION("nothing is allocated") {
        // 2^16 beams (hundreds of GB of state and history): sized, never
        // allocated (an allocation would throw).
        const plans::FDMTPlan plan(1000.0F, 1500.0F, 256, 2048, 0.001F, 400);
        const SizeType beams = SizeType{1} << 16;
        const auto e         = FDMT::estimate_memory(
            plan, true, gpu, beams, kFDMTAutoFuse, true, 0, SIZE_MAX / 2);
        CHECK(e.usage.history + e.usage.state >
              beams * plan.get_nchans() * sizeof(float));
        CHECK(e.usage.total() > (SizeType{100} << 30));
    }
    SECTION("a configuration the device cannot hold fails before allocating") {
        // The same hundreds of GB under a budget that admits them: the
        // free-memory check throws (std::bad_alloc, Python MemoryError)
        // with the budget advice, before any buffer is allocated.
        const plans::FDMTPlan plan(1000.0F, 1500.0F, 256, 2048, 0.001F, 400);
        CHECK_THROWS_MATCHES(
            FDMT(plan, true, gpu, SizeType{1} << 16, kFDMTAutoFuse, true, 0,
                 SIZE_MAX / 2),
            std::bad_alloc,
            Catch::Matchers::MessageMatches(
                Catch::Matchers::StartsWith(
                    "FDMT (" +
                    std::string(to_string(test::gpu_exec().backend)) +
                    "): this configuration needs") &&
                Catch::Matchers::ContainsSubstring(
                    "is free on the device (nothing allocated)") &&
                Catch::Matchers::ContainsSubstring("max_memory_bytes") &&
                !Catch::Matchers::ContainsSubstring("nsamps")));
    }
}

TEST_CASE("FDMT 16-bit packed level-0 boxes above 2^32 sum in 64 bits",
          "[fdmt_gpu][gpu]") {
    // At dt_max = 131074 across 100..200 MHz (nchans = 2), channel 0's
    // level-0 box reaches 97093 >= 65538 samples: constant 16-bit code 65535
    // exceeds 2^32 in the level-0 box sum across "full", "valid", and "roll".
    constexpr SizeType kNchans = 2;
    constexpr SizeType kNsamps = 131076;
    constexpr IndexType kDtMin = 131073;
    constexpr IndexType kDtMax = 131074;
    const std::vector<uint8_t> wf(kNchans * kNsamps * sizeof(uint16_t), 0xFFU);
    for (const char* mode : {"full", "valid", "roll"}) {
        DYNAMIC_SECTION("mode=" << mode) {
            FDMT cpu(100.0F, 200.0F, kNchans, kNsamps, 1e-4F, kDtMax, kDtMin, 1,
                     true, mode, Exec::cpu(1), 1, kUnfused, true, 0);
            FDMT gpu(100.0F, 200.0F, kNchans, kNsamps, 1e-4F, kDtMax, kDtMin, 1,
                     true, mode, test::gpu_exec(), 1, kFDMTAutoFuse, true, 0);
            REQUIRE(cpu.get_plan().get_box_weights().size() >= 65538);
            std::vector<float> want(cpu.get_plan().get_dmt_size(), -777.0F);
            std::vector<float> got(gpu.get_plan().get_dmt_size(), -777.0F);
            cpu.execute(std::span<const uint8_t>(wf), 16,
                        std::span<float>(want));
            gpu.execute(std::span<const uint8_t>(wf), 16,
                        std::span<float>(got));
            // At sample kDtMax of the kDtMax trial, both channels hold full
            // boxes of constant 65535. Each writes the dyadic box mean
            // 65535 * L * weights[L - 1] * 2^-B (fdmt_box_weights.hpp), not
            // 65535: the weight is within 1/8 of 1/L by design.
            const auto& plan    = cpu.get_plan();
            const auto weights  = plan.get_box_weights();
            const auto smearing = plan.get_smearing_grid_final();
            const double w_unit = std::ldexp(
                1.0, -static_cast<int>(plan.get_box_fraction_bits()));
            double expected = 0.0;
            for (SizeType c = 0; c < kNchans; ++c) {
                const auto s = static_cast<SizeType>(smearing[kNchans + c]);
                REQUIRE(s < weights.size());
                expected += 65535.0 * static_cast<double>(s + 1) *
                            static_cast<double>(weights[s]) * w_unit;
            }
            const SizeType stride = plan.get_dmt_nsamps();
            CHECK_THAT(static_cast<double>(
                           want[stride + static_cast<SizeType>(kDtMax)]),
                       Catch::Matchers::WithinRel(expected, 1e-5));
            REQUIRE_THAT(got, Catch::Matchers::Equals(want));
        }
    }
}

TEST_CASE("FDMT GPU DirectFloat2 TwoSum canary and DC-offset float32 parity",
          "[fdmt_gpu][gpu]") {
    // Wide fractional bandwidth + high dt_max activates GPU direct/skewed
    // float32 running sums (DirectFloat2 + Sterbenz 3-op box differences).
    const plans::FDMTPlan plan(700.0F, 1400.0F, 128, 512, 0.001F, 600, 0, 1,
                               "valid");
    FDMT cpu(plan, true, Exec::cpu(1), 1, kFDMTAutoFuse, true, 0);
    FDMT gpu(plan, true, test::gpu_exec(), 1, kFDMTAutoFuse, true, 0);
    REQUIRE(gpu.direct_levels() > 0);
    const SizeType n = plan.get_nchans() * plan.get_nsamps();

    SECTION("TwoSum(2^24, 1) precision canary") {
        // Sample 0 is 2^24; samples 1..nsamps-1 are 1.0F. Uncompensated float32
        // running sums drop every +1.0F after 2^24, giving 0 for all boxes
        // after sample 0; guarded TwoSum preserves exact integer sums.
        std::vector<float> wf(n, 1.0F);
        for (SizeType c = 0; c < plan.get_nchans(); ++c) {
            wf[c * plan.get_nsamps()] = 16777216.0F;
        }
        const auto want = run(cpu, wf);
        const auto got  = run(gpu, wf);
        for (SizeType i = 0; i < want.size(); ++i) {
            REQUIRE(test::finite_bits(got[i]));
            CHECK_THAT(static_cast<double>(got[i]),
                       Catch::Matchers::WithinAbs(static_cast<double>(want[i]),
                                                  1e-2) ||
                           Catch::Matchers::WithinRel(
                               static_cast<double>(want[i]), 1e-5));
        }
        // Check a sample strictly past sample 0 (box must be > 0, not 0).
        const SizeType mid = plan.get_dmt_nsamps() / 2;
        CHECK(got[mid] > 100.0F);
    }

    SECTION("large DC offset plus signal matches CPU") {
        auto wf = random_floats(n, 123);
        for (float& x : wf) {
            x = 1.0e6F + (0.25F * x);
        }
        const auto want = run(cpu, wf);
        const auto got  = run(gpu, wf);
        for (SizeType i = 0; i < want.size(); ++i) {
            REQUIRE(test::finite_bits(got[i]));
            CHECK_THAT(
                static_cast<double>(got[i]),
                Catch::Matchers::WithinRel(static_cast<double>(want[i]), 1e-5));
        }
    }

    SECTION("alternating large values match CPU") {
        std::vector<float> wf(n, 0.0F);
        for (SizeType c = 0; c < plan.get_nchans(); ++c) {
            for (SizeType t = 0; t < plan.get_nsamps(); ++t) {
                wf[(c * plan.get_nsamps()) + t] =
                    ((t & 1U) == 0U ? 1.0e4F : -1.0e4F) +
                    static_cast<float>(c & 7U);
            }
        }
        const auto want = run(cpu, wf);
        const auto got  = run(gpu, wf);
        for (SizeType i = 0; i < want.size(); ++i) {
            REQUIRE(test::finite_bits(got[i]));
            CHECK_THAT(static_cast<double>(got[i]),
                       Catch::Matchers::WithinAbs(static_cast<double>(want[i]),
                                                  1e-2) ||
                           Catch::Matchers::WithinRel(
                               static_cast<double>(want[i]), 1e-5));
        }
    }
}

TEST_CASE("FDMT GPU skewed execute_tail ignores NaN and Inf padding",
          "[fdmt_gpu][gpu]") {
    const plans::FDMTPlan plan(700.0F, 1400.0F, 128, 512, 0.001F, 600, 0, 1,
                               "valid");
    const auto gpu_exec = test::gpu_exec();
    const auto min_est  = FDMT::estimate_minimum_memory(plan, true, gpu_exec);
    FDMT clean(plan, true, gpu_exec, 1, kFDMTAutoFuse, true, 0,
               min_est.max_memory_bytes);
    FDMT dirty(plan, true, gpu_exec, 1, kFDMTAutoFuse, true, 0,
               min_est.max_memory_bytes);
    REQUIRE(clean.selected_path().find("skewed") != std::string::npos);

    const SizeType n      = plan.get_nchans() * plan.get_nsamps();
    const SizeType n_tail = 137;
    const auto b0         = random_floats(n, 11);
    const auto b1         = random_floats(n, 22);
    auto tail_clean       = random_floats(n, 33);
    auto tail_dirty       = tail_clean;
    for (SizeType c = 0; c < plan.get_nchans(); ++c) {
        for (SizeType t = n_tail; t < plan.get_nsamps(); ++t) {
            const SizeType idx = (c * plan.get_nsamps()) + t;
            tail_clean[idx]    = 0.0F;
            if (t % 3 == 0) {
                test::set_float_bits(tail_dirty[idx], 0x7FC00000U); // qNaN
            } else if (t % 3 == 1) {
                test::set_float_bits(tail_dirty[idx], 0x7F800000U); // +Inf
            } else {
                tail_dirty[idx] = 0.5F;
            }
        }
    }
    (void)run(clean, b0);
    (void)run(clean, b1);
    (void)run(dirty, b0);
    (void)run(dirty, b1);
    std::vector<float> out_clean(plan.get_dmt_size(), -999.0F);
    std::vector<float> out_dirty(plan.get_dmt_size(), -999.0F);
    clean.execute_tail(std::span<const float>(tail_clean), n_tail,
                       std::span<float>(out_clean));
    dirty.execute_tail(std::span<const float>(tail_dirty), n_tail,
                       std::span<float>(out_dirty));
    const SizeType stride = plan.get_dmt_nsamps();
    for (SizeType d = 0; d < plan.get_dmt_ndms(); ++d) {
        for (SizeType t = 0; t < n_tail; ++t) {
            const float a = out_clean[(d * stride) + t];
            const float b = out_dirty[(d * stride) + t];
            REQUIRE(test::finite_bits(b));
            REQUIRE(std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b));
        }
    }
}

TEST_CASE("FDMT GPU skewed load_history rejects different dm_grid with same "
          "shape",
          "[fdmt_gpu][gpu]") {
    const std::vector<float> dm_a{0.0F, 50.0F, 150.0F, 300.0F, 500.0F, 600.0F};
    const std::vector<float> dm_b{0.0F, 55.0F, 155.0F, 305.0F, 505.0F, 600.0F};
    const plans::FDMTPlan plan_a(700.0F, 1400.0F, 128, 512, 0.001F, dm_a,
                                 "valid");
    const plans::FDMTPlan plan_b(700.0F, 1400.0F, 128, 512, 0.001F, dm_b,
                                 "valid");
    const auto gpu_exec = test::gpu_exec();
    const auto min_a    = FDMT::estimate_minimum_memory(plan_a, true, gpu_exec);
    const auto min_b    = FDMT::estimate_minimum_memory(plan_b, true, gpu_exec);
    FDMT fa(plan_a, true, gpu_exec, 1, kFDMTAutoFuse, true, 0,
            min_a.max_memory_bytes);
    FDMT fb(plan_b, true, gpu_exec, 1, kFDMTAutoFuse, true, 0,
            min_b.max_memory_bytes);
    REQUIRE(fa.selected_path().find("skewed") != std::string::npos);
    REQUIRE(fb.selected_path().find("skewed") != std::string::npos);
    const auto wf = random_floats(plan_a.get_nchans() * plan_a.get_nsamps(), 5);
    (void)run(fa, wf);
    std::vector<float> hist(fa.history_state_size(), 0.0F);
    fa.save_history(std::span<float>(hist));
    CHECK_THROWS_AS(fb.load_history(std::span<const float>(hist)),
                    std::invalid_argument);
}

TEST_CASE("FDMT estimate_minimum_memory and path observability on CPU and GPU",
          "[fdmt_gpu][gpu]") {
    const plans::FDMTPlan plan(700.0F, 1400.0F, 128, 512, 0.001F, 600, 0, 1,
                               "valid");
    for (const Exec& ex : {Exec::cpu(1), test::gpu_exec()}) {
        const auto min_est = FDMT::estimate_minimum_memory(plan, true, ex);
        CHECK(min_est.max_memory_bytes == min_est.usage.total());
        CHECK(min_est.max_memory_bytes > 0);
        CHECK_FALSE(min_est.selected_path.empty());
        FDMT eng(plan, true, ex, 1, kFDMTAutoFuse, true, 0,
                 min_est.max_memory_bytes);
        CHECK(eng.get_memory_usage().total() == min_est.usage.total());
        CHECK(eng.selected_path() == min_est.selected_path);
        CHECK(eng.direct_levels() <= plan.get_niters());
        CHECK(eng.get_max_memory_bytes() == min_est.max_memory_bytes);
        CHECK(eng.summary().find("Path: " + eng.selected_path()) !=
              std::string::npos);
        CHECK_THROWS_AS(FDMT(plan, true, ex, 1, kFDMTAutoFuse, true, 0,
                             min_est.max_memory_bytes - 1),
                        MemoryBudgetError);
    }
}

TEST_CASE("FDMT GPU load_history forgets earlier non-integer float input",
          "[fdmt_gpu][gpu]") {
    // Integer-valued float blocks followed by packed ones must round their
    // box means as in a fresh engine, whatever ran before load_history().
    const SizeType nchans = 64;
    const SizeType block  = 256;
    const auto make       = [&] {
        return FDMT(kFMin, kFMax, nchans, block, kTsamp, 1200, 0, 1, true,
                    "valid", test::gpu_exec());
    };
    for (const bool device : {false, true}) {
        CAPTURE(device);
        FDMT used  = make();
        FDMT fresh = make();
        REQUIRE(used.direct_levels() > 0);
        std::vector<float> hist(fresh.history_state_size(), 0.0F);
        fresh.save_history(std::span<float>(hist));
        (void)run(used, random_floats(nchans * block, 5));
        const thrust::device_vector<float> d_hist(hist.begin(), hist.end());
        for (FDMT* f : {&used, &fresh}) {
            if (device) {
                f->load_history(DeviceSpan<const float>(
                    thrust::raw_pointer_cast(d_hist.data()), d_hist.size()));
            } else {
                f->load_history(std::span<const float>(hist));
            }
        }
        for (unsigned b = 0; b < 16; ++b) {
            CAPTURE(b);
            const auto wf     = test::random_packed(nchans, block, 2, 300 + b);
            const bool packed = b >= 10;
            const auto got =
                packed ? run_2bit(used, wf.packed) : run(used, wf.values);
            const auto want =
                packed ? run_2bit(fresh, wf.packed) : run(fresh, wf.values);
            REQUIRE_THAT(got, Catch::Matchers::Equals(want));
        }
    }
}

TEST_CASE("FDMT GPU larger budgets build wherever a smaller one does",
          "[fdmt_gpu][gpu][budget]") {
    // A sparse, long delay grid over few channels: the per-trial top ring is
    // between 2 and 4 GiB, and the engine that uses it needs over 10 GiB.
    std::vector<IndexType> dt_grid;
    for (IndexType dt = 0; dt <= 100000; dt += 50) {
        dt_grid.push_back(dt);
    }
    constexpr SizeType kNsamps = 16384;
    const plans::FDMTPlan plan(300.0F, 600.0F, 256, kNsamps, 0.001F, dt_grid,
                               "valid");
    for (const SizeType gib :
         {SizeType{8}, SizeType{9}, SizeType{10}, SizeType{12}}) {
        CAPTURE(gib);
        const SizeType budget = gib << 30;
        algorithms::FDMTMemoryEstimate est;
        REQUIRE_NOTHROW(
            est = FDMT::estimate_memory(plan, true, test::gpu_exec(), 8,
                                        kFDMTAutoFuse, true, kNsamps, budget));
        CHECK(est.usage.total() <= budget);
        CHECK(est.chunk_nsamps == kNsamps);
    }
}

TEST_CASE("FDMT stepper_state matches total growth on multi-beam device reset",
          "[fdmt_gpu][gpu]") {
    const plans::FDMTPlan plan(1000.0F, 1500.0F, 64, 512, 0.001F, 64, 0, 1,
                               "valid");
    const auto gpu = test::gpu_exec();
    const auto est =
        FDMT::estimate_memory(plan, true, gpu, 4, kFDMTAutoFuse, true, 512);
    REQUIRE(est.selected_path.find("skewed") == std::string::npos);
    REQUIRE(est.chunk_nsamps == 512);
    REQUIRE(est.stepper_state > 0);
    FDMT eng(plan, true, gpu, 4, kFDMTAutoFuse, true, 512);
    const SizeType before = eng.get_memory_usage().total();
    thrust::device_vector<float> d_wf(4 * plan.get_nchans() * plan.get_nsamps(),
                                      0.0F);
    thrust::device_vector<float> d_dmt(4 * plan.get_dmt_size(), 0.0F);
    eng.reset(DeviceSpan<const float>(thrust::raw_pointer_cast(d_wf.data()),
                                      d_wf.size()),
              DeviceSpan<float>(thrust::raw_pointer_cast(d_dmt.data()),
                                d_dmt.size()));
    const SizeType after = eng.get_memory_usage().total();
    CHECK(after - before == est.stepper_state);
    eng.advance_until_remaining(0);
    eng.finalize();
}

} // namespace dmt
