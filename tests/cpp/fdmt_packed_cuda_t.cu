#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>
#include <thrust/device_vector.h>

#include "dmt/algorithms/fdmt.hpp"

#include "test_gpu_compat.cuh"
#include "test_gpu_utils.cuh"
#include "test_helpers.hpp"

// FDMT packed low-bit input and narrow-integer tree (the int_tree
// constructor parameter, on by default). Integer-valued input keeps every
// partial sum an exact integer below 2^24, which stays exact under any float
// reassociation (Release builds use fast-math), so packed comparisons here
// are bit-exact -- including CUDA vs CPU. With box smearing, packed input
// rounds each box mean to a few fractional bits (fdmt_box_weights.hpp), so
// it matches float input with the same values only within that rounding
// (exactly without box smearing).

namespace dmt {

using algorithms::FDMT;
using algorithms::kFDMTAutoFuse;
using test::kFMax;
using test::kFMin;
using test::kTsamp;

TEST_CASE("FDMT packed input matches float input and the CPU",
          "[fdmt_gpu][gpu]") {
    struct Case {
        SizeType nchans;
        SizeType nsamps;
        IndexType dt_max;
        IndexType dt_min;
        SizeType nbeams;
    };
    const std::vector<Case> cases = {
        {64, 203, 40, 0, 1},  {37, 128, 24, -24, 1}, {256, 128, 64, 0, 1},
        {16, 128, 90, 60, 1}, {64, 128, 32, 0, 3},   {256, 300, 64, 0, 1}};
    for (const auto& c : cases) {
        for (const SizeType nbits : {1, 2, 4, 8, 16}) {
            for (const std::string mode : {"full", "roll", "valid"}) {
                for (const bool smearing : {true, false}) {
                    DYNAMIC_SECTION("nchans="
                                    << c.nchans << " nsamps=" << c.nsamps
                                    << " nbeams=" << c.nbeams
                                    << " nbits=" << nbits << " mode=" << mode
                                    << " smearing=" << smearing) {
                        const auto wf = test::random_packed(
                            c.nbeams * c.nchans, c.nsamps, nbits, 17 + nbits);
                        const auto make = [&](Exec exec, SizeType fuse,
                                              bool int_tree) {
                            return FDMT(kFMin, kFMax, c.nchans, c.nsamps,
                                        kTsamp, c.dt_max, c.dt_min, 1, smearing,
                                        mode, exec, c.nbeams, fuse, int_tree);
                        };
                        FDMT gpu_float =
                            make(test::gpu_exec(), kFDMTAutoFuse, true);
                        const auto expected =
                            test::run_fdmt(gpu_float, wf.values);
                        FDMT cpu_plain = make(Exec::cpu(1), 0, false);
                        const auto plain =
                            test::run_fdmt(cpu_plain, wf.packed, nbits);
                        for (const bool int_tree : {false, true}) {
                            for (const SizeType fuse :
                                 {kFDMTAutoFuse, SizeType{2}, SizeType{4}}) {
                                if (fuse != kFDMTAutoFuse && nbits != 2) {
                                    continue; // fixed depths: 2 bits only
                                }
                                INFO("int_tree=" << int_tree
                                                 << " fuse=" << fuse);
                                FDMT gpu =
                                    make(test::gpu_exec(), fuse, int_tree);
                                const auto got =
                                    test::run_fdmt(gpu, wf.packed, nbits);
                                if (smearing) {
                                    test::require_packed_near(got, expected,
                                                              gpu.get_plan(),
                                                              c.nbeams);
                                } else {
                                    test::require_exact(got, expected);
                                }
                                // The CPU's plain float tree, and its engine
                                // of the same options.
                                test::require_exact(got, plain);
                                FDMT cpu = make(Exec::cpu(1), fuse, int_tree);
                                test::require_exact(
                                    got, test::run_fdmt(cpu, wf.packed, nbits));
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("FDMT short-block streaming matches the CPU", "[fdmt_gpu][gpu]") {
    // Blocks smaller than the delay exercise the multi-block history (level 0
    // from the input samples, tree levels from integer or float state), also
    // with odd channel counts and with negative delays of two beams. The
    // stream stays in one engine: no save_history() or load_history().
    struct Case {
        SizeType nchans;
        SizeType block;
        IndexType dt_max;
        IndexType dt_min;
        SizeType nbeams;
    };
    const std::vector<Case> cases = {{64, 16, 48, 0, 1},
                                     {64, 64, 48, 0, 1},
                                     {24, 8, 40, 0, 1},
                                     {8, 4, 8, -8, 2}};
    for (const auto& c : cases) {
        for (const SizeType nbits : {32, 1, 2, 4, 8, 16}) {
            DYNAMIC_SECTION("nchans=" << c.nchans << " block=" << c.block
                                      << " nbits=" << nbits) {
                const auto make = [&](Exec exec) {
                    return FDMT(kFMin, kFMax, c.nchans, c.block, kTsamp,
                                c.dt_max, c.dt_min, 1, true, "valid", exec,
                                c.nbeams);
                };
                FDMT gpu       = make(test::gpu_exec());
                FDMT cpu       = make(Exec::cpu(1));
                const auto run = [&](FDMT& f, const test::PackedWaterfall& wf) {
                    return nbits == 32 ? test::run_fdmt(f, wf.values)
                                       : test::run_fdmt(f, wf.packed, nbits);
                };
                for (SizeType b = 0; b < 16; ++b) {
                    INFO("block " << b);
                    // Float input holds 4-bit values: every sum is exact.
                    const auto wf = test::random_packed(
                        c.nbeams * c.nchans, c.block, nbits == 32 ? 4 : nbits,
                        static_cast<unsigned>(90 + b));
                    test::require_exact(run(gpu, wf), run(cpu, wf));
                }
            }
        }
    }
}

TEST_CASE("FDMT packed device-memory execute and stepper", "[fdmt_gpu][gpu]") {
    const SizeType nchans = 64;
    const SizeType nsamps = 128;
    const SizeType nbits  = 1;
    const auto wf         = test::random_packed(nchans, nsamps, nbits, 3);
    FDMT ref(kFMin, kFMax, nchans, nsamps, kTsamp, 32, 0, 1, false, "full",
             test::gpu_exec());
    const auto expected = test::run_fdmt(ref, wf.values);

    FDMT gpu(kFMin, kFMax, nchans, nsamps, kTsamp, 32, 0, 1, false, "full",
             test::gpu_exec());
    thrust::device_vector<uint8_t> wf_d(wf.packed.begin(), wf.packed.end());
    thrust::device_vector<float> dmt_d(gpu.get_plan().get_dmt_size(), 0.0F);
    const auto wf_span  = test::dcspan(wf_d);
    const auto dmt_span = test::dspan(dmt_d);

    gpu.execute(wf_span, nbits, dmt_span);
    cudaDeviceSynchronize();
    test::require_exact(test::to_host(dmt_d), expected);

    // Stepper: 1-bit, no smearing -> level 0 is uint8 and not inspectable;
    // the root is float.
    gpu.reset(wf_span, nbits, dmt_span);
    REQUIRE_THROWS_AS(gpu.view_level_data_device(), std::logic_error);
    gpu.advance_until_remaining(0);
    REQUIRE_NOTHROW(gpu.view_level_data_device());
    gpu.finalize();
    cudaDeviceSynchronize();
    test::require_exact(test::to_host(dmt_d), expected);

    // Validation.
    REQUIRE_THROWS_AS(gpu.execute(wf_span, 3, dmt_span), std::invalid_argument);
    REQUIRE_THROWS_AS(gpu.execute(wf_span, 2, dmt_span), std::invalid_argument);
}

TEST_CASE("FDMT rejects per-beam extents beyond 32-bit indexing",
          "[fdmt_gpu][gpu]") {
    const Exec exec = test::gpu_exec();
    // The device plan holds per-beam offsets as int32. This block's output
    // (and waterfall) is ~2e10 elements per beam -- the tree state is
    // auto-chunked -- so construction must fail cleanly (before any device
    // allocation) instead of wrapping indices.
    const float f_min = 704.0F;
    const float f_max = 1216.0F;
    const float tsamp = 0.00008192F;
    const auto nsamps = SizeType{1} << 23;
    const auto plan_sz =
        plans::FDMTPlan(f_min, f_max, 4096, nsamps, tsamp, 2048).get_dmt_size();
    REQUIRE(plan_sz > static_cast<SizeType>(INT32_MAX));
    REQUIRE_THROWS_AS(FDMT(f_min, f_max, 4096, nsamps, tsamp, 2048, 0, 1, true,
                           "valid", exec),
                      std::invalid_argument);
}

} // namespace dmt
