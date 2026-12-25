#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/algorithms/fdmt.hpp"
#include "dmt/algorithms/fdmt_fft.hpp"

#include "dmt/engines.hpp"
#include "dmt/gpu_compat.cuh"

#include "fdmt_fft_stepper_cases.hpp"
#include "fft_estimate_cases.hpp"
#include "summary_cases.hpp"
#include "test_helpers.hpp"

// Robustness and parity of the GPU Fourier engines against the CPU ones:
// modes, grids, stepper, streams, history, packed input, kill masks,
// segmentation and edge cases.

namespace dmt {

using algorithms::DDMT;
using algorithms::DDMTFFT;
using algorithms::DDMTFFTMethod;
using algorithms::DDMTFFTOptions;
using algorithms::FDMT;
using algorithms::FDMTFFT;

namespace {

constexpr float kFMin        = 1100.0F;
constexpr float kFMax        = 1500.0F;
constexpr float kTsamp       = 0.001F;
constexpr SizeType kNoBudget = std::numeric_limits<SizeType>::max();

std::vector<float> noise(SizeType n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = dist(rng);
    }
    return v;
}

double max_rel(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double diff = 0.0;
    double ref  = 0.0;
    for (SizeType i = 0; i < a.size(); ++i) {
        diff = std::max(diff, static_cast<double>(std::abs(a[i] - b[i])));
        ref  = std::max(ref, static_cast<double>(std::abs(b[i])));
    }
    return ref > 0.0 ? diff / ref : diff;
}

template <typename T>
std::vector<T> to_host(const thrust::device_vector<T>& d) {
    std::vector<T> h(d.size());
    thrust::copy(d.begin(), d.end(), h.begin());
    return h;
}

template <typename T> DeviceSpan<T> dspan(thrust::device_vector<T>& d) {
    return {thrust::raw_pointer_cast(d.data()), d.size()};
}
template <typename T>
DeviceSpan<const T> dcspan(const thrust::device_vector<T>& d) {
    return {thrust::raw_pointer_cast(d.data()), d.size()};
}

// A non-blocking stream (no implicit ordering with the legacy stream).
struct NonBlockingStream {
    cudaStream_t s{nullptr};
    NonBlockingStream() {
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    }
    ~NonBlockingStream() { cudaStreamDestroy(s); }
    NonBlockingStream(const NonBlockingStream&)            = delete;
    NonBlockingStream& operator=(const NonBlockingStream&) = delete;
    NonBlockingStream(NonBlockingStream&&)                 = delete;
    NonBlockingStream& operator=(NonBlockingStream&&)      = delete;
    [[nodiscard]] Stream stream() const { return Stream{s}; }
};

void CUDART_CB hold_stream_cb(void* /*user_data*/) {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
}

// Saves on one stream, held back by a host callback, and loads the same
// buffer on another without a synchronisation in between.
template <typename Engine> void check_save_then_load_streams(Engine& eng) {
    const NonBlockingStream s1;
    const NonBlockingStream s2;
    std::vector<float> want(eng.history_state_size());
    eng.save_history(std::span<float>(want));
    thrust::device_vector<float> hist(eng.history_state_size(), 0.0F);
    REQUIRE(cudaLaunchHostFunc(s1.s, hold_stream_cb, nullptr) == cudaSuccess);
    eng.save_history(dspan(hist), s1.stream());
    REQUIRE_NOTHROW(eng.load_history(dcspan(hist), s2.stream()));
    REQUIRE(cudaStreamSynchronize(s2.s) == cudaSuccess);
    std::vector<float> got(eng.history_state_size());
    eng.save_history(std::span<float>(got));
    CHECK(got == want);
}

} // namespace

TEST_CASE("GPU load_history on one stream waits for a save on another",
          "[ddmt_gpu][ddmt_fft_gpu][fdmt_fft_gpu][gpu]") {
    const SizeType nch = 32;
    const SizeType ns  = 512;
    const auto wf      = noise(nch * ns, 77);
    SECTION("DDMT") {
        DDMT eng(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F,
                 test::gpu_exec());
        std::vector<float> out(eng.get_plan().get_dm_arr().size() *
                               eng.get_output_nsamps(ns));
        eng.execute(wf, out);
        check_save_then_load_streams(eng);
    }
    SECTION("DDMTFFT") {
        DDMTFFT eng(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F,
                    test::gpu_exec());
        std::vector<float> out(eng.get_plan().get_dm_arr().size() *
                               eng.get_output_nsamps(ns));
        eng.execute(wf, out);
        check_save_then_load_streams(eng);
    }
    SECTION("FDMTFFT") {
        FDMTFFT eng(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, "valid",
                    test::gpu_exec());
        std::vector<float> out(eng.get_plan().get_dmt_size());
        eng.execute(wf, out);
        check_save_then_load_streams(eng);
    }
}

// ---------------------------------------------------------------------------
// FDMTFFT
// ---------------------------------------------------------------------------

TEST_CASE("FDMTFFT GPU integer mode reproduces FDMT",
          "[fdmt_fft_gpu][gpu][parity]") {
    const SizeType nch = 64;
    const SizeType ns  = 512;
    for (const auto* mode : {"roll", "valid"}) {
        CAPTURE(mode);
        FDMT fdmt(kFMin, kFMax, nch, ns, kTsamp, 64, 0, 1, true, mode);
        FDMTFFT gpu(kFMin, kFMax, nch, ns, kTsamp, 64, 0, 1, true, mode,
                    test::gpu_exec(), 1, false);
        const auto n = fdmt.get_plan().get_dmt_size();
        std::vector<float> a(n); // compact output: dmt_size suffices
        std::vector<float> b(n);
        for (unsigned blk = 0; blk < 3; ++blk) {
            const auto wf = noise(nch * ns, 50 + blk);
            fdmt.execute(wf, a);
            gpu.execute(wf, b);
            CHECK(max_rel(b, a) < 1e-5);
        }
    }
}

TEST_CASE("FDMTFFT GPU matches CPU on varied grids and plans",
          "[fdmt_fft_gpu][gpu][parity]") {
    struct Case {
        SizeType nchans;
        IndexType dt_max;
        IndexType dt_min;
        bool box;
        const char* mode;
    };
    // Odd channel counts (copy nodes), negative delays, no box smearing,
    // and a plan big enough for several tree stages.
    const std::vector<Case> cases{
        {24, 40, 0, true, "valid"},   {48, 64, -16, true, "valid"},
        {64, 48, 0, false, "full"},   {37, 32, 0, true, "roll"},
        {512, 256, 0, true, "valid"},
    };
    for (const auto& c : cases) {
        for (const bool frac : {true, false}) {
            CAPTURE(c.nchans, c.dt_max, c.dt_min, c.box, c.mode, frac);
            const SizeType ns = 1024;
            FDMTFFT cpu(kFMin, kFMax, c.nchans, ns, kTsamp, c.dt_max, c.dt_min,
                        1, c.box, c.mode, Exec::cpu(), 1, frac);
            FDMTFFT gpu(kFMin, kFMax, c.nchans, ns, kTsamp, c.dt_max, c.dt_min,
                        1, c.box, c.mode, test::gpu_exec(), 1, frac);
            const auto n = cpu.get_plan().get_dmt_size();
            std::vector<float> a(n);
            std::vector<float> b(n);
            for (unsigned blk = 0; blk < 2; ++blk) {
                const auto wf = noise(c.nchans * ns, 60 + blk);
                cpu.execute(wf, a);
                gpu.execute(wf, b);
                CHECK(max_rel(b, a) < 2e-5);
            }
        }
    }
    // Custom DM grid.
    const std::vector<float> dms{0.0F, 1.5F, 3.0F, 7.0F, 12.0F, 20.0F};
    FDMTFFT cpu(kFMin, kFMax, 32, 1024, kTsamp, dms, true, "valid");
    FDMTFFT gpu(kFMin, kFMax, 32, 1024, kTsamp, dms, true, "valid",
                test::gpu_exec());
    std::vector<float> a(cpu.get_plan().get_dmt_size());
    std::vector<float> b(a.size());
    const auto wf = noise(32 * 1024, 7);
    cpu.execute(wf, a);
    gpu.execute(wf, b);
    CHECK(max_rel(b, a) < 2e-5);
}

TEST_CASE("FDMTFFT GPU stepper and level views match the CPU",
          "[fdmt_fft_gpu][gpu][parity]") {
    const SizeType nch = 32;
    const SizeType ns  = 512;
    for (const auto* mode : {"valid", "full", "roll"}) {
        for (const bool frac : {true, false}) {
            CAPTURE(mode, frac);
            FDMTFFT cpu(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, mode,
                        Exec::cpu(), 2, frac);
            FDMTFFT gpu(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, mode,
                        test::gpu_exec(), 2, frac);
            FDMTFFT gpu_exec(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true,
                             mode, test::gpu_exec(), 2, frac);
            const auto n = 2 * cpu.get_plan().get_dmt_size();
            for (unsigned blk = 0; blk < 2; ++blk) { // valid: history
                const auto wf = noise(2 * nch * ns, 70 + blk);
                std::vector<float> a(n);
                std::vector<float> b(n);
                std::vector<float> e(n);
                cpu.reset(wf, a);
                gpu.reset(wf, b);
                while (!cpu.is_finished()) {
                    const auto va = cpu.view_level_data();
                    const auto vb = gpu.view_level_data();
                    REQUIRE(va.size() == vb.size());
                    CHECK(max_rel({vb.begin(), vb.end()},
                                  {va.begin(), va.end()}) < 2e-5);
                    const auto sa = cpu.view_subband(0);
                    const auto sb = gpu.view_subband(0);
                    CHECK(sa.ndt == sb.ndt);
                    CHECK(sa.nsamps == sb.nsamps);
                    CHECK(sa.chan_begin == sb.chan_begin);
                    CHECK(sa.chan_end == sb.chan_end);
                    CHECK(sa.staggered == sb.staggered);
                    cpu.advance();
                    gpu.advance();
                }
                cpu.finalize();
                gpu.finalize();
                gpu_exec.execute(wf, e);
                CHECK(max_rel(b, a) < 2e-5);
                CHECK(max_rel(e, b) < 2e-5);
            }
        }
    }
}

TEST_CASE("FDMTFFT GPU streams like one long call",
          "[fdmt_fft_gpu][gpu][parity]") {
    // Fractional valid mode: output lags by the guard; blocks of one stream
    // equal a single long block (to the sinc truncation).
    const SizeType nch  = 32;
    const SizeType blk  = 1024;
    const SizeType nblk = 4;
    const auto long_wf  = noise(nch * blk * nblk, 90);
    FDMTFFT one(kFMin, kFMax, nch, blk * nblk, kTsamp, 40, 0, 1, true, "valid",
                test::gpu_exec());
    FDMTFFT stream(kFMin, kFMax, nch, blk, kTsamp, 40, 0, 1, true, "valid",
                   test::gpu_exec());
    FDMTFFT cpu_stream(kFMin, kFMax, nch, blk, kTsamp, 40, 0, 1, true, "valid",
                       Exec::cpu());
    std::vector<float> cpu_out(one.get_plan().get_dmt_ndms() * blk);
    REQUIRE(stream.get_output_latency() == one.get_output_latency());
    const auto ndm = one.get_plan().get_dmt_ndms();
    std::vector<float> ref(ndm * blk * nblk);
    one.execute(long_wf, ref);
    std::vector<float> got(ndm * blk * nblk);
    std::vector<float> out(ndm * blk);
    std::vector<float> wf(nch * blk);
    for (SizeType b = 0; b < nblk; ++b) {
        for (SizeType c = 0; c < nch; ++c) {
            std::copy_n(long_wf.begin() + static_cast<std::ptrdiff_t>(
                                              (c * blk * nblk) + (b * blk)),
                        blk, wf.begin() + static_cast<std::ptrdiff_t>(c * blk));
        }
        stream.execute(wf, out);
        cpu_stream.execute(wf, cpu_out);
        CHECK(max_rel(out, cpu_out) < 2e-5);
        for (SizeType d = 0; d < ndm; ++d) {
            std::copy_n(out.begin() + static_cast<std::ptrdiff_t>(d * blk), blk,
                        got.begin() + static_cast<std::ptrdiff_t>(
                                          (d * blk * nblk) + (b * blk)));
        }
    }
    // Guard-level sinc truncation at the block edges (the same on the CPU).
    CHECK(max_rel(got, ref) < 2e-2);
}

TEST_CASE("FDMTFFT GPU streams, history and stepper interleaving",
          "[fdmt_fft_gpu][gpu][parity]") {
    const SizeType nch = 32;
    const SizeType ns  = 512;
    const NonBlockingStream nb;
    FDMTFFT cpu(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, "valid",
                Exec::cpu());
    FDMTFFT gpu(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, "valid",
                test::gpu_exec());
    const auto n = cpu.get_plan().get_dmt_size();
    std::vector<float> a(n);
    // Mixed host and device calls on a non-blocking stream.
    for (unsigned blk = 0; blk < 4; ++blk) {
        const auto wf = noise(nch * ns, 100 + blk);
        cpu.execute(wf, a);
        if (blk % 2 == 0) {
            std::vector<float> b(n);
            gpu.execute(wf, b);
            CHECK(max_rel(b, a) < 2e-5);
        } else {
            thrust::device_vector<float> in(wf.begin(), wf.end());
            thrust::device_vector<float> out(n, 0.0F);
            gpu.execute(dcspan(in), dspan(out), nb.stream());
            cudaStreamSynchronize(nb.s);
            CHECK(max_rel(to_host(out), a) < 2e-5);
        }
    }
    // Device save/load history round trip, then reset_history.
    thrust::device_vector<float> hist(gpu.history_state_size());
    gpu.save_history(dspan(hist), nb.stream());
    FDMTFFT other(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, "valid",
                  test::gpu_exec());
    other.load_history(dcspan(hist), nb.stream());
    cudaStreamSynchronize(nb.s);
    const auto wf = noise(nch * ns, 120);
    std::vector<float> x(n);
    std::vector<float> y(n);
    gpu.execute(wf, x);
    other.execute(wf, y);
    CHECK(x == y);
    FDMTFFT fresh(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, "valid",
                  test::gpu_exec());
    gpu.reset_history();
    fresh.execute(wf, x);
    gpu.execute(wf, y);
    CHECK(x == y);

    // execute() in the middle of a stepper run leaves the stepper intact.
    std::vector<float> step(n);
    std::vector<float> ref(n);
    std::vector<float> junk(n);
    FDMTFFT s1(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, "roll",
               test::gpu_exec());
    FDMTFFT s2(kFMin, kFMax, nch, ns, kTsamp, 40, 0, 1, true, "roll",
               test::gpu_exec());
    s1.execute(wf, ref);
    s2.reset(wf, step);
    s2.advance(2);
    s2.execute(noise(nch * ns, 121), junk);
    s2.finalize();
    CHECK(max_rel(step, ref) < 1e-6);
}

TEST_CASE("FDMTFFT GPU valid-mode stepper keeps its history and guards "
          "unfinished blocks",
          "[fdmt_fft_gpu][gpu]") {
    test::check_fdmt_fft_valid_stepper(test::gpu_exec());
}

TEST_CASE("FDMTFFT GPU packed, time-major, kill mask and history",
          "[fdmt_fft_gpu][gpu][parity]") {
    const SizeType nch = 64;
    const SizeType ns  = 1024;
    std::vector<uint8_t> mask(nch, 1);
    mask[2]  = 0;
    mask[40] = 0;
    for (const SizeType nbits : {1, 4, 8, 16}) {
        CAPTURE(nbits);
        std::mt19937 rng(static_cast<unsigned>(nbits));
        std::uniform_int_distribution<uint32_t> val(
            0, (nbits == 16) ? 65535U : ((1U << nbits) - 1U));
        std::vector<uint32_t> vals(2 * nch * ns);
        for (auto& v : vals) {
            v = val(rng);
        }
        std::vector<uint32_t> tm(vals.size());
        for (SizeType b = 0; b < 2; ++b) {
            for (SizeType c = 0; c < nch; ++c) {
                for (SizeType t = 0; t < ns; ++t) {
                    tm[(((b * ns) + t) * nch) + c] =
                        vals[(((b * nch) + c) * ns) + t];
                }
            }
        }
        const auto packed    = test::pack_rows(vals, 2 * nch, ns, nbits);
        const auto tm_packed = test::pack_rows(tm, 2 * ns, nch, nbits);
        FDMTFFT cpu(kFMin, kFMax, nch, ns, kTsamp, 48, 0, 1, true, "valid",
                    Exec::cpu(), 2, true, mask);
        FDMTFFT gpu(kFMin, kFMax, nch, ns, kTsamp, 48, 0, 1, true, "valid",
                    test::gpu_exec(), 2, true, mask);
        FDMTFFT gpu_tm(kFMin, kFMax, nch, ns, kTsamp, 48, 0, 1, true, "valid",
                       test::gpu_exec(), 2, true, mask);
        FDMTFFT gpu_dev(kFMin, kFMax, nch, ns, kTsamp, 48, 0, 1, true, "valid",
                        test::gpu_exec(), 2, true, mask);
        const auto n = 2 * cpu.get_plan().get_dmt_size();
        std::vector<float> a(n);
        std::vector<float> b(n);
        std::vector<float> c(n);
        thrust::device_vector<uint8_t> in(packed.begin(), packed.end());
        thrust::device_vector<float> out(n, 0.0F);
        for (int blk = 0; blk < 2; ++blk) {
            cpu.execute(packed, nbits, a);
            gpu.execute(packed, nbits, b);
            gpu_tm.execute_time_major(tm_packed, nbits, c);
            gpu_dev.execute(dcspan(in), nbits, dspan(out));
            cudaDeviceSynchronize();
            CHECK(max_rel(b, a) < 2e-5);
            CHECK(max_rel(c, a) < 2e-5);
            CHECK(max_rel(to_host(out), a) < 2e-5);
        }
        // Histories share one layout across backends.
        std::vector<float> ha(cpu.history_state_size());
        std::vector<float> hb(gpu.history_state_size());
        cpu.save_history(ha);
        gpu.save_history(hb);
        CHECK(ha == hb);
    }
}

TEST_CASE("FDMTFFT GPU forced segments match the CPU",
          "[fdmt_fft_gpu][gpu][parity]") {
    const SizeType nch = 32;
    const SizeType ns  = 8192;
    for (const auto* mode : {"valid", "full"}) {
        for (const bool frac : {true, false}) {
            CAPTURE(mode, frac);
            const plans::FDMTPlan plan(kFMin, kFMax, nch, ns, kTsamp, 48, 0, 1,
                                       mode);
            const auto fdmt_mode = std::string_view(mode) == "valid"
                                       ? FDMTMode::kValid
                                       : FDMTMode::kFull;
            const algorithms::detail::FDMTFFTEngineConfig base{
                .use_box_smearing  = true,
                .mode              = fdmt_mode,
                .nbeams            = 1,
                .exec              = Exec::cpu(),
                .fractional_delays = frac,
                .max_segment       = 1024};
            auto gpu_cfg   = base;
            gpu_cfg.exec   = test::gpu_exec();
            const auto cpu = algorithms::detail::make_fdmt_fft_cpu(plan, base);
            const auto gpu =
                algorithms::detail::make_fdmt_fft_gpu(plan, gpu_cfg);
            const auto n = plan.get_dmt_size();
            std::vector<float> a(n);
            std::vector<float> b(n);
            for (unsigned blk = 0; blk < 2; ++blk) {
                const auto wf = noise(nch * ns, 130 + blk);
                cpu->execute(wf, a);
                gpu->execute(wf, b);
                CHECK(max_rel(b, a) < 2e-5);
            }
        }
    }
}

TEST_CASE("FDMTFFT GPU rejects bad arguments", "[fdmt_fft_gpu][gpu]") {
    FDMTFFT gpu(kFMin, kFMax, 32, 256, kTsamp, 32, 0, 1, true, "valid",
                test::gpu_exec());
    std::vector<float> out(gpu.get_plan().get_dmt_size());
    std::vector<float> small(10);
    std::vector<uint8_t> bytes(32 * 256);
    CHECK_THROWS_AS(gpu.execute(small, out), std::invalid_argument);
    CHECK_THROWS_AS(gpu.execute(bytes, 3, out), std::invalid_argument);
    CHECK_THROWS_AS(gpu.execute(bytes, 4, out), std::invalid_argument);
    CHECK_THROWS_AS(gpu.advance(), std::logic_error);
    std::vector<float> hist(gpu.history_state_size() + 1);
    CHECK_THROWS_AS(gpu.load_history(hist), std::invalid_argument);
    CHECK_THROWS_AS(FDMTFFT(kFMin, kFMax, 32, 256, kTsamp, 32, 0, 1, true,
                            "valid", test::gpu_exec(), 0),
                    std::invalid_argument);
}

// ---------------------------------------------------------------------------
// DDMTFFT
// ---------------------------------------------------------------------------

TEST_CASE("DDMTFFT GPU edge cases", "[ddmt_fft_gpu][gpu][parity]") {
    const SizeType nch = 32;
    SECTION("all channels masked") {
        const std::vector<uint8_t> mask(nch, 0);
        DDMTFFT gpu(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F,
                    test::gpu_exec(), 32, mask);
        const auto ns = SizeType{1000};
        const auto n =
            gpu.get_plan().get_dm_arr().size() * gpu.get_output_nsamps(ns);
        std::vector<float> out(n, 1.0F);
        gpu.execute(noise(nch * ns, 1), out);
        CHECK(std::ranges::all_of(out, [](float v) { return v == 0.0F; }));
    }
    SECTION("short blocks, changing lengths (plan cache eviction)") {
        for (const auto method :
             {DDMTFFTMethod::kBrute, DDMTFFTMethod::kNUFFT}) {
            CAPTURE(algorithms::to_string(method));
            const DDMTFFTOptions opts{.method = method, .guard = 16};
            DDMTFFT cpu(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F,
                        Exec::cpu(), 32, {}, 1, opts);
            DDMTFFT gpu(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F,
                        test::gpu_exec(), 32, {}, 1, opts);
            const auto ndm = cpu.get_plan().get_dm_arr().size();
            unsigned seed  = 200;
            for (const SizeType ns :
                 {10, 30, 700, 1100, 1700, 2600, 3100, 900}) {
                CAPTURE(ns);
                REQUIRE(gpu.get_output_nsamps(ns) == cpu.get_output_nsamps(ns));
                const auto n = ndm * cpu.get_output_nsamps(ns);
                std::vector<float> a(n);
                std::vector<float> b(n);
                const auto wf = noise(nch * ns, seed++);
                cpu.execute(wf, a);
                gpu.execute(wf, b);
                if (n > 0) {
                    CHECK(max_rel(b, a) < 2e-5);
                }
            }
        }
    }
}

TEST_CASE("DDMTFFT GPU NUFFT accuracy follows the tolerance",
          "[ddmt_fft_gpu][gpu]") {
    const SizeType nch = 64;
    const SizeType ns  = 2048;
    const auto wf      = noise(nch * ns, 300);
    DDMTFFT brute(kFMin, kFMax, nch, kTsamp, 40.0F, 0.25F, 0.0F,
                  test::gpu_exec(), 32, {}, 1,
                  DDMTFFTOptions{.method = DDMTFFTMethod::kBrute});
    const auto n =
        brute.get_plan().get_dm_arr().size() * brute.get_output_nsamps(ns);
    std::vector<float> ref(n);
    brute.execute(wf, ref);
    for (const double tol : {1e-7, 1e-5, 1e-3}) {
        CAPTURE(tol);
        DDMTFFT nu(
            kFMin, kFMax, nch, kTsamp, 40.0F, 0.25F, 0.0F, test::gpu_exec(), 32,
            {}, 1,
            DDMTFFTOptions{.method = DDMTFFTMethod::kNUFFT, .tolerance = tol});
        std::vector<float> got(n);
        nu.execute(wf, got);
        // Relative to the output scale (~ sum |a| per bin); the float
        // pipeline floor is ~1e-6.
        CHECK(max_rel(got, ref) < std::max(20.0 * tol, 5e-6));
    }
}

TEST_CASE("DDMTFFT GPU large uniform run and forced segments",
          "[ddmt_fft_gpu][gpu][parity]") {
    // 5000 trials: the GPU transforms the run as sub-runs (shared memory),
    // still reported as one NUFFT.
    const SizeType nch = 16;
    const SizeType ns  = 3000;
    const DDMTFFTOptions opts{.method = DDMTFFTMethod::kNUFFT};
    DDMTFFT cpu(kFMin, kFMax, nch, kTsamp, 50.0F, 0.01F, 0.0F, Exec::cpu(), 32,
                {}, 1, opts);
    DDMTFFT gpu(kFMin, kFMax, nch, kTsamp, 50.0F, 0.01F, 0.0F, test::gpu_exec(),
                32, {}, 1, opts);
    CHECK(gpu.method_used() == cpu.method_used());
    const auto n =
        cpu.get_plan().get_dm_arr().size() * cpu.get_output_nsamps(ns);
    std::vector<float> a(n);
    std::vector<float> b(n);
    const auto wf = noise(nch * ns, 400);
    cpu.execute(wf, a);
    gpu.execute(wf, b);
    CHECK(max_rel(b, a) < 2e-5);

    const plans::DDMTPlan plan_s(kFMin, kFMax, 32, kTsamp, 20.0F, 0.5F, 0.0F);
    const algorithms::detail::DDMTFFTEngineConfig seg_cpu{
        .nbeams      = 1,
        .exec        = Exec::cpu(),
        .options     = {.method = DDMTFFTMethod::kNUFFT},
        .max_segment = 1024};
    auto seg_gpu     = seg_cpu;
    seg_gpu.exec     = test::gpu_exec();
    const auto cpu_s = algorithms::detail::make_ddmt_fft_cpu(plan_s, seg_cpu);
    const auto gpu_s = algorithms::detail::make_ddmt_fft_gpu(plan_s, seg_gpu);
    const auto ns2   = SizeType{6000};
    const auto n2 = plan_s.get_dm_arr().size() * cpu_s->get_output_nsamps(ns2);
    std::vector<float> c(n2);
    std::vector<float> d(n2);
    const auto wf2 = noise(32 * ns2, 401);
    cpu_s->execute(wf2, c);
    gpu_s->execute(wf2, d);
    CHECK(max_rel(d, c) < 2e-5);
}

TEST_CASE("DDMTFFT GPU device input, device history and streams",
          "[ddmt_fft_gpu][gpu][parity]") {
    const SizeType nch = 32;
    const SizeType ns  = 1500;
    const NonBlockingStream nb;
    DDMTFFT cpu(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F, Exec::cpu(), 32,
                {}, 2);
    DDMTFFT gpu(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F, test::gpu_exec(),
                32, {}, 2);
    const auto ndm = cpu.get_plan().get_dm_arr().size();
    for (unsigned blk = 0; blk < 3; ++blk) {
        const auto wf = noise(2 * nch * ns, 500 + blk);
        const auto n  = 2 * ndm * cpu.get_output_nsamps(ns);
        std::vector<float> a(n);
        cpu.execute(wf, a);
        thrust::device_vector<float> in(wf.begin(), wf.end());
        thrust::device_vector<float> out(n, 0.0F);
        gpu.execute(dcspan(in), dspan(out), nb.stream());
        cudaStreamSynchronize(nb.s);
        CHECK(max_rel(to_host(out), a) < 2e-5);
    }
    thrust::device_vector<float> hist(gpu.history_state_size());
    gpu.save_history(dspan(hist), nb.stream());
    DDMTFFT other(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F,
                  test::gpu_exec(), 32, {}, 2);
    other.load_history(dcspan(hist), nb.stream());
    cudaStreamSynchronize(nb.s);
    const auto wf = noise(2 * nch * ns, 510);
    const auto n  = 2 * ndm * gpu.get_output_nsamps(ns);
    std::vector<float> x(n);
    std::vector<float> y(n);
    gpu.execute(wf, x);
    other.execute(wf, y);
    CHECK(x == y);
}

TEST_CASE("DDMTFFT GPU packed 1 and 4 bits, time-major with beams",
          "[ddmt_fft_gpu][gpu][parity]") {
    const SizeType nch = 32;
    const SizeType ns  = 1200;
    for (const SizeType nbits : {1, 4}) {
        CAPTURE(nbits);
        std::mt19937 rng(static_cast<unsigned>(nbits) + 7);
        std::uniform_int_distribution<uint32_t> val(0, (1U << nbits) - 1U);
        std::vector<uint32_t> vals(2 * nch * ns);
        for (auto& v : vals) {
            v = val(rng);
        }
        std::vector<uint32_t> tm(vals.size());
        for (SizeType b = 0; b < 2; ++b) {
            for (SizeType c = 0; c < nch; ++c) {
                for (SizeType t = 0; t < ns; ++t) {
                    tm[(((b * ns) + t) * nch) + c] =
                        vals[(((b * nch) + c) * ns) + t];
                }
            }
        }
        const auto packed    = test::pack_rows(vals, 2 * nch, ns, nbits);
        const auto tm_packed = test::pack_rows(tm, 2 * ns, nch, nbits);
        DDMTFFT cpu(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F, Exec::cpu(),
                    nbits, {}, 2);
        DDMTFFT gpu(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F,
                    test::gpu_exec(), nbits, {}, 2);
        DDMTFFT gpu_tm(kFMin, kFMax, nch, kTsamp, 20.0F, 0.5F, 0.0F,
                       test::gpu_exec(), nbits, {}, 2);
        const auto n =
            2 * cpu.get_plan().get_dm_arr().size() * cpu.get_output_nsamps(ns);
        std::vector<float> a(n);
        std::vector<float> b(n);
        std::vector<float> c(n);
        cpu.execute(packed, ns, a);
        gpu.execute(packed, ns, b);
        gpu_tm.execute_time_major(tm_packed, ns, c);
        CHECK(max_rel(b, a) < 2e-5);
        CHECK(max_rel(c, a) < 2e-5);
    }
}

TEST_CASE("FDMTFFT valid streaming nsamps < dt_max",
          "[fdmt_fft_gpu][gpu][parity]") {
    const float f_min   = 1000.0F;
    const float f_max   = 1500.0F;
    const size_t nchans = 8;
    const size_t nsamps = 4;
    const float tsamp   = 0.001F;
    const size_t dt_max = 12;

    FDMTFFT fdmt_cpu(f_min, f_max, nchans, nsamps, tsamp, dt_max, 0, 1, true,
                     "valid");
    FDMTFFT fdmt_cuda(f_min, f_max, nchans, nsamps, tsamp, dt_max, 0, 1, true,
                      "valid", test::gpu_exec());
    fdmt_cpu.reset_history();
    fdmt_cuda.reset_history();
    const auto n = fdmt_cpu.get_plan().get_dmt_size();
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> dist(0.5F, 2.0F);
    for (int blk = 0; blk < 4; ++blk) {
        std::vector<float> wf(nchans * nsamps);
        for (auto& v : wf) {
            v = dist(rng);
        }
        std::vector<float> dmt_cpu(n, 0.0F);
        std::vector<float> dmt_cuda(n, 0.0F);
        fdmt_cpu.execute(wf, dmt_cpu);
        fdmt_cuda.execute(wf, dmt_cuda);
        REQUIRE_THAT(dmt_cuda, Catch::Matchers::Approx(dmt_cpu).margin(0.1));
    }
}

TEST_CASE("Engine summaries name the plan, backend and memory (gpu)",
          "[fdmt_fft_gpu][gpu]") {
    test::summary::check_summaries(test::gpu_exec());
}

TEST_CASE("FDMTFFT GPU max_memory_bytes shortens the segments",
          "[fdmt_fft_gpu][gpu][budget]") {
    fft_estimate::check_budget(test::gpu_exec());
}

TEST_CASE("FDMTFFT GPU execute_tail ends the stream", "[fdmt_fft_gpu][gpu]") {
    const auto gpu = test::gpu_exec();
    fft_estimate::check_tail(gpu);
    SECTION("device memory: the padding reads as zero") {
        const plans::FDMTPlan plan(kFMin, kFMax, 64, 1024, kTsamp, 48);
        FDMTFFT a(plan, true, gpu);
        FDMTFFT b(plan, true, gpu);
        auto tail        = noise(64 * 1024, 9);
        auto zero_padded = tail;
        for (SizeType c = 0; c < 64; ++c) {
            for (SizeType t = 200; t < 1024; ++t) {
                tail[(c * 1024) + t]        = -3.0E3F;
                zero_padded[(c * 1024) + t] = 0.0F;
            }
        }
        thrust::device_vector<float> d_tail(tail.begin(), tail.end());
        thrust::device_vector<float> d_zero(zero_padded.begin(),
                                            zero_padded.end());
        thrust::device_vector<float> out_a(plan.get_dmt_size());
        thrust::device_vector<float> out_b(plan.get_dmt_size());
        a.execute_tail(dcspan(d_tail), 200, dspan(out_a));
        b.execute(dcspan(d_zero), dspan(out_b));
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(to_host(out_a) == to_host(out_b));
        CHECK_THROWS_AS(a.execute(dcspan(d_zero), dspan(out_a)),
                        std::logic_error);
        // reset_history() clears the tail EOF position so a new stream matches
        // a fresh engine.
        a.reset_history();
        b.reset_history();
        const auto fresh = noise(64 * 1024, 17);
        thrust::device_vector<float> d_fresh(fresh.begin(), fresh.end());
        a.execute(dcspan(d_fresh), dspan(out_a));
        b.execute(dcspan(d_fresh), dspan(out_b));
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(to_host(out_a) == to_host(out_b));
    }
}

TEST_CASE("FDMTFFT estimate_memory equals the constructed instance (gpu)",
          "[fdmt_fft_gpu][gpu][budget]") {
    const auto gpu = test::gpu_exec();
    fft_estimate::check_all(gpu);
    SECTION("device calls allocate nothing; host calls add host_staging") {
        const plans::FDMTPlan plan(1000.0F, 1500.0F, 64, 1024, 0.001F, 80);
        const auto e = FDMTFFT::estimate_memory(plan, true, gpu, 2);
        FDMTFFT f(plan, true, gpu, 2);
        const auto total = f.get_memory_usage().total();
        thrust::device_vector<float> in(2 * 64 * 1024, 1.0F);
        thrust::device_vector<float> out(2 * plan.get_dmt_size());
        f.execute(DeviceSpan<const float>(thrust::raw_pointer_cast(in.data()),
                                          in.size()),
                  DeviceSpan<float>(thrust::raw_pointer_cast(out.data()),
                                    out.size()));
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(f.get_memory_usage().total() == total);
        CHECK(f.get_memory_usage().pinned == 0);
        std::vector<float> in_h(in.size(), 1.0F);
        std::vector<float> out_h(out.size());
        f.execute(std::span<const float>(in_h), std::span<float>(out_h));
        CHECK(f.get_memory_usage().total() == total + e.host_staging);
        CHECK(f.get_memory_usage().pinned == e.host_pinned);
        // A device time-major call on packed input adds device_staging.
        thrust::device_vector<uint8_t> packed(2 * 1024 * 64, 1);
        f.execute_time_major(
            DeviceSpan<const uint8_t>(thrust::raw_pointer_cast(packed.data()),
                                      packed.size()),
            8,
            DeviceSpan<float>(thrust::raw_pointer_cast(out.data()),
                              out.size()));
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(f.get_memory_usage().total() ==
              total + e.host_staging + e.device_staging);
    }
    SECTION("nothing is allocated") {
        // 2^18 beams in valid mode: >100 GiB of history alone, sized without
        // allocating under no budget.
        const SizeType beams = SizeType{1} << 18;
        const auto e         = FDMTFFT::estimate_memory(
            plans::FDMTPlan(1000.0F, 1500.0F, 256, 4096, 0.001F, 400), true,
            gpu, beams, true, {}, kNoBudget);
        INFO("state " << e.usage.state << " history " << e.usage.history
                      << " workspace " << e.usage.workspace);
        CHECK(e.usage.total() > (SizeType{100} << 30));
    }
    SECTION("a configuration the device cannot hold fails clearly") {
        // >100 GiB of valid-mode history and oversize full-mode transform
        // buffers under no budget: the free-memory check fails before anything
        // is allocated (std::bad_alloc / Python MemoryError).
        CHECK_THROWS_AS(FDMTFFT(1000.0F, 1500.0F, 256, 4096, 0.001F, 400, 0, 1,
                                true, "valid", gpu, SizeType{1} << 18, true, {},
                                kNoBudget),
                        std::bad_alloc);
        CHECK_THROWS_WITH(
            FDMTFFT(1000.0F, 1500.0F, 256, 4096, 0.001F, 400, 0, 1, true,
                    "valid", gpu, SizeType{1} << 18, true, {}, kNoBudget),
            Catch::Matchers::ContainsSubstring("this configuration needs") &&
                Catch::Matchers::ContainsSubstring(
                    "is free on the device (nothing allocated)") &&
                Catch::Matchers::ContainsSubstring("estimate_memory()"));
        // Oversize full-mode configuration (no history, >128 GiB spectrum:
        // dt_max forces n_fft >= 2^23 even with overlap-save segmentation).
        const std::vector<IndexType> huge_dt{0, 4'000'000};
        CHECK_THROWS_AS(FDMTFFT(1000.0F, 1500.0F, 4096, 4096, 0.001F, huge_dt,
                                true, "full", gpu, 1, true, {}, kNoBudget),
                        std::bad_alloc);
        CHECK_THROWS_WITH(
            FDMTFFT(1000.0F, 1500.0F, 4096, 4096, 0.001F, huge_dt, true, "full",
                    gpu, 1, true, {}, kNoBudget),
            Catch::Matchers::ContainsSubstring("this configuration needs") &&
                Catch::Matchers::ContainsSubstring(
                    "is free on the device (nothing allocated)") &&
                Catch::Matchers::ContainsSubstring("estimate_memory()"));
    }
}

TEST_CASE("FDMTFFT (gpu) multi-stream stepper and deferred reset_history",
          "[fdmt_fft_cuda][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto exec       = test::gpu_exec();
    const Device dev      = {.backend = exec.backend, .id = exec.device};
    const SizeType nchans = 32;
    const SizeType nsamps = 256;
    const IndexType dt    = 32;
    const plans::FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 0.001F, dt);

    cudaStream_t s_a = nullptr;
    cudaStream_t s_b = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&s_a, cudaStreamNonBlocking) ==
            cudaSuccess);
    REQUIRE(cudaStreamCreateWithFlags(&s_b, cudaStreamNonBlocking) ==
            cudaSuccess);

    std::vector<float> wf0(nchans * nsamps);
    std::vector<float> wf1(nchans * nsamps);
    for (SizeType i = 0; i < wf0.size(); ++i) {
        wf0[i] = static_cast<float>((i % 11) + 1) * 0.25F;
        wf1[i] = static_cast<float>(((i * 3) % 13) + 1) * 0.25F;
    }
    const SizeType out_n = plan.get_dmt_size();
    std::vector<float> ref0(out_n);
    std::vector<float> ref1(out_n);
    {
        FDMTFFT ref(plan, true, exec);
        ref.execute(wf0, ref0);
        ref.execute(wf1, ref1);
    }

    const thrust::device_vector<float> d_wf0(wf0.begin(), wf0.end());
    const thrust::device_vector<float> d_wf1(wf1.begin(), wf1.end());
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    // Device stepper across two non-blocking streams + view + follow-up block.
    {
        FDMTFFT eng(plan, true, exec);
        thrust::device_vector<float> d_out0(out_n);
        thrust::device_vector<float> d_out1(out_n);
        eng.reset(
            DeviceSpan<const float>(thrust::raw_pointer_cast(d_wf0.data()),
                                    d_wf0.size(), dev),
            DeviceSpan<float>(thrust::raw_pointer_cast(d_out0.data()),
                              d_out0.size(), dev),
            Stream{s_a});
        eng.advance(1, Stream{s_b});
        const auto view = eng.view_level_data();
        CHECK(!view.empty());
        eng.advance(1, Stream{s_a});
        eng.finalize(Stream{s_b});
        // Immediate execute on s_a depends on finalize's update_history on s_b.
        eng.execute(
            DeviceSpan<const float>(thrust::raw_pointer_cast(d_wf1.data()),
                                    d_wf1.size(), dev),
            DeviceSpan<float>(thrust::raw_pointer_cast(d_out1.data()),
                              d_out1.size(), dev),
            Stream{s_a});
        REQUIRE(cudaStreamSynchronize(s_a) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(s_b) == cudaSuccess);

        std::vector<float> got0(out_n);
        std::vector<float> got1(out_n);
        thrust::copy(d_out0.begin(), d_out0.end(), got0.begin());
        thrust::copy(d_out1.begin(), d_out1.end(), got1.begin());
        for (SizeType i = 0; i < out_n; ++i) {
            CHECK(got0[i] == Catch::Approx(ref0[i]).margin(1e-4F));
            CHECK(got1[i] == Catch::Approx(ref1[i]).margin(1e-4F));
        }

        // Deferred reset_history() produces valid header + zero payload.
        eng.reset_history();
        std::vector<float> h_zero(eng.history_state_size(), 1.0F);
        eng.save_history(std::span<float>(h_zero));
        REQUIRE(h_zero.size() > 16);
        CHECK(std::all_of(h_zero.begin() + 16, h_zero.end(),
                          [](float v) { return v == 0.0F; }));
        thrust::device_vector<float> d_hist(eng.history_state_size(), 1.0F);
        eng.save_history(
            DeviceSpan<float>(thrust::raw_pointer_cast(d_hist.data()),
                              d_hist.size(), dev),
            Stream{s_b});
        REQUIRE(cudaStreamSynchronize(s_b) == cudaSuccess);
        std::vector<float> h_dev_zero(eng.history_state_size());
        thrust::copy(d_hist.begin(), d_hist.end(), h_dev_zero.begin());
        CHECK(h_dev_zero == h_zero);

        std::vector<float> cold(out_n);
        eng.execute(wf0, cold);
        for (SizeType i = 0; i < out_n; ++i) {
            CHECK(cold[i] == Catch::Approx(ref0[i]).margin(1e-4F));
        }
    }

    // Host stepper finalized on a custom non-blocking stream.
    {
        FDMTFFT eng(plan, true, exec);
        std::vector<float> got0(out_n, 0.0F);
        std::vector<float> got1(out_n, 0.0F);
        eng.reset(wf0, got0);
        eng.advance(1, Stream{s_a});
        eng.finalize(Stream{s_b});
        eng.execute(wf1, got1);
        for (SizeType i = 0; i < out_n; ++i) {
            CHECK(got0[i] == Catch::Approx(ref0[i]).margin(1e-4F));
            CHECK(got1[i] == Catch::Approx(ref1[i]).margin(1e-4F));
        }
    }

    REQUIRE(cudaStreamDestroy(s_a) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(s_b) == cudaSuccess);
}

TEST_CASE("FDMTFFT GPU memory_usage().output reports output buffer size",
          "[fdmt_fft_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const plans::FDMTPlan plan(kFMin, kFMax, 32, 256, kTsamp, 32);
    const SizeType nbeams = 2;
    const FDMTFFT f(plan, true, test::gpu_exec(), nbeams);
    const auto mem = f.get_memory_usage();
    CHECK(mem.output == nbeams * plan.get_dmt_size() * sizeof(float));
    const auto est =
        FDMTFFT::estimate_memory(plan, true, test::gpu_exec(), nbeams);
    CHECK(est.usage.output == mem.output);
}

TEST_CASE("FDMTFFT and DDMTFFT GPU execute_time_major(DeviceSpan) match host",
          "[fdmt_fft_gpu][ddmt_fft_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto gpu         = test::gpu_exec();
    const SizeType nchans  = 32;
    const SizeType nsamps  = 256;
    const SizeType nbits   = 8;
    const SizeType nbeams  = 2;
    const SizeType tm_size = nbeams * nsamps * nchans;
    std::vector<uint8_t> packed(tm_size);
    for (SizeType i = 0; i < tm_size; ++i) {
        packed[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFU);
    }
    thrust::device_vector<uint8_t> d_packed(packed.begin(), packed.end());
    const DeviceSpan<const uint8_t> d_in(
        thrust::raw_pointer_cast(d_packed.data()), d_packed.size());

    {
        const plans::FDMTPlan plan(kFMin, kFMax, nchans, nsamps, kTsamp, 32);
        FDMTFFT host_eng(plan, true, gpu, nbeams);
        FDMTFFT dev_eng(plan, true, gpu, nbeams);
        std::vector<float> host_out(nbeams * plan.get_dmt_size());
        host_eng.execute_time_major(packed, nbits, host_out);

        thrust::device_vector<float> d_out(host_out.size(), 0.0F);
        dev_eng.execute_time_major(
            d_in, nbits,
            DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()),
                              d_out.size()));
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = to_host(d_out);
        CHECK(got == host_out);
    }

    {
        const std::vector<float> dms = {0.0F, 5.0F, 12.0F, 20.0F};
        const plans::DDMTPlan plan(kFMin, kFMax, nchans, kTsamp, dms, nbits);
        DDMTFFT host_eng(plan, gpu, nbeams);
        DDMTFFT dev_eng(plan, gpu, nbeams);
        const SizeType out_n =
            nbeams * dms.size() * host_eng.get_output_nsamps(nsamps);
        std::vector<float> host_out(out_n);
        host_eng.execute_time_major(packed, nsamps, host_out);

        thrust::device_vector<float> d_out(out_n, 0.0F);
        dev_eng.execute_time_major(
            d_in, nsamps,
            DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()),
                              d_out.size()));
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = to_host(d_out);
        CHECK(got == host_out);
    }
}

TEST_CASE("FDMTFFT GPU level view recovers after failed allocation",
          "[fdmt_fft_gpu][gpu][oom]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const Exec exec = test::gpu_exec();
    const plans::FDMTPlan plan(1100.0F, 1500.0F, 256, 16384, 1e-3F, 256, 0, 1,
                               "valid");
    const SizeType wf_n  = plan.get_nchans() * plan.get_nsamps();
    const SizeType out_n = plan.get_dmt_size();
    std::vector<float> wf(wf_n);
    for (SizeType i = 0; i < wf_n; ++i) {
        wf[i] = static_cast<float>((i * 17) % 13) * 0.1F;
    }
    const thrust::device_vector<float> d_wf(wf.begin(), wf.end());
    thrust::device_vector<float> d_out(out_n, 0.0F);
    thrust::device_vector<float> d_out_ref(out_n, 0.0F);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    FDMTFFT ref(plan, true, exec);
    ref.reset(DeviceSpan<const float>(thrust::raw_pointer_cast(d_wf.data()),
                                      d_wf.size()),
              DeviceSpan<float>(thrust::raw_pointer_cast(d_out_ref.data()),
                                d_out_ref.size()));
    const auto ref_view_span = ref.view_level_data();
    const std::vector<float> ref_view(ref_view_span.begin(),
                                      ref_view_span.end());
    ref.advance_until_remaining(0);
    ref.finalize();

    FDMTFFT eng(plan, true, exec);
    eng.reset(DeviceSpan<const float>(thrust::raw_pointer_cast(d_wf.data()),
                                      d_wf.size()),
              DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()),
                                d_out.size()));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    // Exhaust device VRAM down to ~40 MiB free so CUFFTManager + m_view_spec
    // can allocate while m_view_time.reserve() fails with OOM.
    struct VramFiller {
        std::vector<void*> ptrs;
        ~VramFiller() { free_all(); }
        void free_all() noexcept {
            for (void* p : ptrs) {
                cudaFree(p);
            }
            ptrs.clear();
            (void)cudaGetLastError();
        }
    } filler;
    constexpr SizeType kTargetFree = SizeType{40} << 20;
    for (SizeType chunk = SizeType{1} << 30; chunk >= (SizeType{4} << 20);
         chunk /= 2) {
        for (;;) {
            std::size_t free_b  = 0;
            std::size_t total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
                free_b <= kTargetFree + chunk) {
                break;
            }
            void* p = nullptr;
            if (cudaMalloc(&p, chunk) != cudaSuccess) {
                (void)cudaGetLastError();
                break;
            }
            filler.ptrs.push_back(p);
        }
    }
    REQUIRE_THROWS(eng.view_level_data());
    filler.free_all();

    const auto got_view_span = eng.view_level_data();
    REQUIRE(got_view_span.size() == ref_view.size());
    const std::vector<float> got_view(got_view_span.begin(),
                                      got_view_span.end());
    REQUIRE(got_view == ref_view);
}

} // namespace dmt
