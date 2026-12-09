#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/utils/simulate.hpp"

#include "dmt/cfdmt_common.hpp"
#include "dmt/engines.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"

#include "cfdmt_behaviour.hpp"
#include "cfdmt_estimate_cases.hpp"
#include "cfdmt_mask_behaviour.hpp"
#include "test_helpers.hpp"

namespace dmt {

using algorithms::CohFDMT;
using algorithms::detail::CohFDMTCoherentPath;
using algorithms::detail::CohFDMTEngineConfig;
using test::cfdmt::small_config;

namespace {

// Noise plus a dispersed pulse, quantised into @p cfg's format.
std::vector<uint8_t> make_block(const CohFDMTConfig& cfg, SizeType n) {
    const plans::CohFDMTPlan plan(cfg);
    const double dm =
        plan.get_dm_grid_coh()[std::min<SizeType>(2, plan.get_ndm_coh() - 1)];
    const double t_ref = plan.get_output_time_offset() +
                         (100.0 * static_cast<double>(plan.get_tsamp()));
    const utils::BasebandPulse pulse{
        .dm        = dm,
        .t_arrival = t_ref - (kDispConst * dm /
                              (static_cast<double>(plan.get_f_ref()) *
                               static_cast<double>(plan.get_f_ref()))),
        .fluence   = 1.0E7};
    const auto v =
        utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub, n,
                                 std::span(&pulse, 1), 4.0F, 5, 1);
    return utils::pack_baseband(v, cfg.nsub, n, cfg.format, 1.0F);
}

// Relative agreement: |gpu - cpu| <= rel * max|cpu| everywhere.
void require_close(const std::vector<float>& gpu,
                   const std::vector<float>& cpu,
                   double rel) {
    REQUIRE(gpu.size() == cpu.size());
    double scale = 0.0;
    for (const float x : cpu) {
        scale = std::max(scale, static_cast<double>(std::abs(x)));
    }
    double worst = 0.0;
    for (SizeType i = 0; i < cpu.size(); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(gpu[i] - cpu[i])));
    }
    INFO("max |gpu - cpu| / max |cpu| = " << worst / scale);
    CHECK(worst <= rel * scale);
}

std::vector<float> run_cpu(const CohFDMTConfig& cfg,
                           const std::vector<uint8_t>& in) {
    const CohFDMT cpu(cfg, Exec::cpu());
    std::vector<float> out(cpu.get_dmt_size());
    cpu.execute<uint8_t>(std::span<const uint8_t>(in), out);
    return out;
}

// One engine with a pinned coherent-stage path (host memory).
std::vector<float> run_engine(const CohFDMTConfig& cfg,
                              const std::vector<uint8_t>& in,
                              CohFDMTCoherentPath path,
                              SizeType work_bytes = 0) {
    const plans::CohFDMTPlan plan(cfg);
    const auto engine = algorithms::detail::make_cfdmt_gpu(
        plan, CohFDMTEngineConfig{.exec          = test::gpu_exec(),
                                  .coherent_path = path,
                                  .work_bytes    = work_bytes,
                                  .kill_mask     = {}});
    std::vector<float> out(plan.get_dmt_size());
    const std::span<const uint8_t> group(in);
    engine->execute(std::span(&group, 1), out, CohFDMTMask{}, {});
    return out;
}

// Coarse-trial-rich variant of the small search: 16 coarse trials.
CohFDMTConfig many_trials_config() {
    auto c   = small_config();
    c.dm_max = 13.0F;
    return c;
}

} // namespace

// --- The CPU behaviour suite (cfdmt_behaviour.hpp) on the GPU ---

TEST_CASE("CohFDMT (gpu) recovers an injected dispersed impulse",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_impulse_recovery(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) fractional-delay ramp keeps sub-sample impulses",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_phase_ramp(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) execute_tail searches a zero-padded last block",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_tail(test::gpu_exec());
    test::cfdmt::check_tail_statistics(test::gpu_exec());
    test::cfdmt::check_tail_skewed(test::gpu_exec());
    // Device memory gives the host result.
    auto cfg      = small_config();
    cfg.normalize = false;
    const CohFDMT gpu(cfg, test::gpu_exec());
    const auto& plan   = gpu.get_plan();
    const auto n_valid = (plan.get_block_nsamps() / 2) + 37;
    const auto v = test::cfdmt::tail_stream(plan, plan.get_block_nsamps());
    const auto bytes =
        test::cfdmt::pack_block(plan, v, test::cfdmt::scale_for(v));
    std::vector<float> want(gpu.get_dmt_size());
    const auto n_out = gpu.execute_tail<uint8_t>(
        std::span<const uint8_t>(bytes), n_valid, want);
    thrust::device_vector<uint8_t> d_in(bytes.begin(), bytes.end());
    thrust::device_vector<float> d_out(gpu.get_dmt_size());
    CHECK(gpu.execute_tail<uint8_t>(
              DeviceSpan<const uint8_t>(thrust::raw_pointer_cast(d_in.data()),
                                        d_in.size()),
              n_valid,
              DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()),
                                d_out.size())) == n_out);
    const thrust::host_vector<float> got(d_out);
    CHECK(std::equal(got.begin(), got.end(), want.begin()));
}

TEST_CASE("CohFDMT (gpu) allocates host staging on the first host call",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto cfg = small_config();
    const auto est = CohFDMT::estimate_memory(cfg, test::gpu_exec());
    const CohFDMT gpu(cfg, test::gpu_exec());
    const auto& plan = gpu.get_plan();
    const SizeType staging =
        plan.get_input_size(0) + (plan.get_dmt_size() * sizeof(float));
    CHECK(est.host_staging == staging);
    const auto built = gpu.get_memory_usage();
    CHECK(built.host_staging == staging);
    CHECK(built.workspace == est.workspace);
    // Device calls never allocate it.
    const std::vector<uint8_t> bytes(gpu.get_input_size(), 0);
    thrust::device_vector<uint8_t> d_in(bytes.begin(), bytes.end());
    thrust::device_vector<float> d_out(gpu.get_dmt_size());
    gpu.execute<uint8_t>(
        DeviceSpan<const uint8_t>(thrust::raw_pointer_cast(d_in.data()),
                                  d_in.size()),
        DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()),
                          d_out.size()));
    gpu_utils::check_gpu_call(cudaDeviceSynchronize(), "sync");
    const auto device_only = gpu.get_memory_usage();
    CHECK(device_only.host_staging == staging);
    CHECK(device_only.workspace == est.workspace);
    // The first host call allocates it, in the workspace from then on.
    std::vector<float> out(gpu.get_dmt_size());
    gpu.execute<uint8_t>(std::span<const uint8_t>(bytes), out);
    const auto host = gpu.get_memory_usage();
    CHECK(host.host_staging == 0);
    CHECK(host.workspace == est.workspace + staging);
    CHECK(host.total() == est.total() + staging);
}

TEST_CASE("CohFDMT (gpu) complex float input equals int8 input",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_complex_float_input(test::gpu_exec());
    // Device memory gives the host result.
    auto cfg         = small_config();
    cfg.format.nbits = 32;
    const CohFDMT gpu(cfg, test::gpu_exec());
    const auto& plan = gpu.get_plan();
    const auto v     = test::cfdmt::tail_stream(plan, plan.get_block_nsamps());
    std::vector<std::complex<float>> cf(gpu.get_input_size() / 8);
    const auto bytes = test::cfdmt::pack_block(plan, v, 0.01F);
    std::memcpy(cf.data(), bytes.data(), bytes.size());
    std::vector<float> want(gpu.get_dmt_size());
    gpu.execute<std::complex<float>>(std::span<const std::complex<float>>(cf),
                                     want);
    thrust::device_vector<std::complex<float>> d_in(cf.begin(), cf.end());
    thrust::device_vector<float> d_out(gpu.get_dmt_size());
    gpu.execute<std::complex<float>>(
        DeviceSpan<const std::complex<float>>(
            thrust::raw_pointer_cast(d_in.data()), d_in.size()),
        DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()),
                          d_out.size()));
    const thrust::host_vector<float> got(d_out);
    CHECK(std::equal(got.begin(), got.end(), want.begin()));
}

TEST_CASE("CohFDMT (gpu) impulse response does not depend on position",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_position_independence(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) skipback blocks tile one long block",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_skipback_tiling(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) normalised noise matches the variance grid",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_noise_statistics(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) output is independent of layout, encoding and "
          "grouping",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_layout_independence(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) reads descending and lower-sideband subbands",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_sideband_and_order(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) 4-bit input and dt_step recover the pulse",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_4bit_dt_step(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) execute validates buffers", "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_validation(test::gpu_exec());
    const CohFDMT gpu(small_config(), test::gpu_exec());
    thrust::device_vector<uint8_t> d_in(gpu.get_input_size());
    thrust::device_vector<float> d_out(gpu.get_dmt_size());
    const DeviceSpan<const uint8_t> din(thrust::raw_pointer_cast(d_in.data()),
                                        d_in.size());
    const DeviceSpan<float> dout(thrust::raw_pointer_cast(d_out.data()),
                                 d_out.size());
    CHECK_THROWS_AS(gpu.execute<uint8_t>(din.subspan(0, din.size() - 4), dout),
                    std::invalid_argument);
    CHECK_THROWS_AS(gpu.execute<uint8_t>(din, dout.subspan(0, dout.size() - 1)),
                    std::invalid_argument);
    const std::array<DeviceSpan<const uint8_t>, 2> two{din, din};
    CHECK_THROWS_AS(gpu.execute<uint8_t>(
                        std::span<const DeviceSpan<const uint8_t>>(two), dout),
                    std::invalid_argument);
}

TEST_CASE("CohFDMT (gpu) trimmed filter margin matches a 1e-6 margin",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_filter_leakage(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) n_p = 1 with a 1026-point channel FFT",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_np1_odd_fft_length(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) single DM (dm_min == dm_max)", "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_single_dm(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) 2-bit input recovers the pulse", "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_2bit(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) smear_tol sets the coarse grid", "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_smear_tol(test::gpu_exec());
}

// --- CPU parity ---

TEST_CASE("CohFDMT (gpu) skewed input matches unskewed input",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    for (const float dm_min : {0.0F, 10.0F}) {
        test::cfdmt::check_skewed_equivalence(test::gpu_exec(), 1, false,
                                              dm_min);
    }
    test::cfdmt::check_skewed_equivalence(test::gpu_exec(), 2, true, 10.0F);
}

TEST_CASE("CohFDMT (gpu) skewed input recovers a pulse at DM 500",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_skewed_high_dm(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) useful-fraction floor and memory budget",
          "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    test::cfdmt::check_useful_floor_and_budget(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) host execute matches the CPU engine",
          "[cfdmt_gpu][gpu][parity]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto order     = GENERATE(std::string("FTPRI"), std::string("PRITF"),
                                    std::string("TFPRI"));
    const auto nbits     = GENERATE(SizeType{8}, SizeType{4}, SizeType{2});
    const auto normalize = GENERATE(true, false);
    const auto dt_step   = GENERATE(SizeType{1}, SizeType{4});
    auto cfg             = small_config();
    cfg.format.order     = order;
    cfg.format.nbits     = nbits;
    cfg.normalize        = normalize;
    cfg.dt_step          = dt_step;
    CAPTURE(order, nbits, normalize, dt_step);
    const CohFDMT gpu(cfg, test::gpu_exec());
    const auto in  = make_block(cfg, gpu.get_block_nsamps());
    const auto cpu = run_cpu(cfg, in);
    std::vector<float> out(gpu.get_dmt_size());
    gpu.execute<uint8_t>(std::span<const uint8_t>(in), out);
    require_close(out, cpu, 1.0E-4);
    // Stateless: a second call gives the same result.
    std::vector<float> again(gpu.get_dmt_size());
    gpu.execute<uint8_t>(std::span<const uint8_t>(in), again);
    CHECK(again == out);
    CHECK(gpu.get_memory_usage().total() > 0);
}

TEST_CASE("CohFDMT (gpu) matches the CPU with many coarse trials",
          "[cfdmt_gpu][gpu][parity]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto cfg = many_trials_config();
    const CohFDMT gpu(cfg, test::gpu_exec());
    REQUIRE(gpu.get_plan().get_ndm_coh() >= 10);
    const auto in = make_block(cfg, gpu.get_block_nsamps());
    std::vector<float> out(gpu.get_dmt_size());
    gpu.execute<uint8_t>(std::span<const uint8_t>(in), out);
    require_close(out, run_cpu(cfg, in), 1.0E-4);
}

// --- Coherent-stage implementations ---

TEST_CASE("CohFDMT (gpu) fused and cuFFT coherent stages agree",
          "[cfdmt_gpu][gpu][parity]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto cfg = many_trials_config();
    const plans::CohFDMTPlan plan(cfg);
    const auto in    = make_block(cfg, plan.get_block_nsamps());
    const auto cpu   = run_cpu(cfg, in);
    const auto fused = run_engine(cfg, in, CohFDMTCoherentPath::kFused);
    const auto cufft = run_engine(cfg, in, CohFDMTCoherentPath::kCuFFT);
    require_close(fused, cpu, 1.0E-4);
    require_close(cufft, cpu, 1.0E-4);
    require_close(fused, cufft, 1.0E-5);
    // The front end runs subbands in chunks of 24 MiB / (2 nfft nbin 8 B)
    // (lib/cuda/cfdmt_cuda.cu, kFrontEndChunkBytes): this plan must leave a
    // partial last chunk.
    const SizeType per = std::clamp<SizeType>(
        (SizeType{24} << 20U) / (2 * plan.get_nfft() * plan.get_nbin() * 8), 1,
        plan.get_nsub());
    CAPTURE(per, plan.get_nsub());
    REQUIRE(plan.get_nsub() % per != 0);
    SECTION("cuFFT path in channel chunks") {
        // A work buffer of a few channels forces several chunks per trial.
        const auto nwin =
            ((plan.get_fdmt_nsamps() +
              (plan.get_mbin() - (2 * plan.get_noverlap() / plan.get_n_p())) -
              1) /
             (plan.get_mbin() - (2 * plan.get_noverlap() / plan.get_n_p()))) +
            1;
        const SizeType per_chan = nwin * 2 * plan.get_mbin() * 8;
        const auto chunked = run_engine(cfg, in, CohFDMTCoherentPath::kCuFFT,
                                        (5 * per_chan) + 7);
        // Chunks of 5 channels leave a partial last chunk.
        REQUIRE(plan.get_nchans() % 5 != 0);
        CHECK(chunked == cufft);
        require_close(chunked, cpu, 1.0E-4);
    }
}

TEST_CASE("CohFDMT (gpu) fused kernel at every channel FFT length",
          "[cfdmt_gpu][gpu][parity]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto log2n = GENERATE(range(4, 13));
    // Short margins (high frequency, tiny DM range, loose filter margin) so
    // that even 16-bin channel FFTs are valid.
    CohFDMTConfig cfg{.f_center       = 1400.0F,
                      .bw_sub         = 1.0F,
                      .nsub           = 8,
                      .t_p            = 4.0E-6F,
                      .dm_min         = 0.0F,
                      .dm_max         = 0.05F,
                      .filter_leakage = 0.05F,
                      .format         = BasebandFormat{.order = "FTPRI"}};
    const plans::CohFDMTPlan base(cfg);
    cfg.nbin = base.get_n_p() * (SizeType{1} << log2n);
    CAPTURE(cfg.nbin, log2n);
    bool valid = true;
    try {
        const plans::CohFDMTPlan probe(cfg);
    } catch (const std::invalid_argument&) {
        valid = false; // shorter than the coherent filter margin
    }
    if (!valid) {
        SKIP("mbin 2^" << log2n << " below the filter margin");
    }
    const plans::CohFDMTPlan plan(cfg);
    const auto in    = make_block(cfg, plan.get_block_nsamps());
    const auto fused = run_engine(cfg, in, CohFDMTCoherentPath::kFused);
    require_close(fused, run_cpu(cfg, in), 1.0E-4);
}

TEST_CASE("CohFDMT (gpu) falls back to cuFFT for non-power-of-two channels",
          "[cfdmt_gpu][gpu][parity]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    auto cfg = small_config();
    const plans::CohFDMTPlan base(cfg);
    cfg.nbin = base.get_n_p() * 3 * base.get_mbin() / 2;
    const plans::CohFDMTPlan plan(cfg);
    REQUIRE((plan.get_mbin() & (plan.get_mbin() - 1)) != 0);
    CHECK_THROWS_AS(run_engine(cfg, {}, CohFDMTCoherentPath::kFused),
                    std::invalid_argument);
    const auto in = make_block(cfg, plan.get_block_nsamps());
    const CohFDMT gpu(cfg, test::gpu_exec()); // automatic: cuFFT path
    std::vector<float> out(gpu.get_dmt_size());
    gpu.execute<uint8_t>(std::span<const uint8_t>(in), out);
    require_close(out, run_cpu(cfg, in), 1.0E-4);
}

TEST_CASE("CohFDMT (gpu) masked and notched blocks match the CPU engine",
          "[cfdmt_gpu][gpu][parity][mask]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    // Fused (mbin power of two) and cuFFT (1.5 x mbin) coherent paths.
    const auto cufft     = GENERATE(false, true);
    const auto normalize = GENERATE(true, false);
    auto cfg             = small_config();
    cfg.normalize        = normalize;
    if (cufft) {
        const plans::CohFDMTPlan base(cfg);
        cfg.nbin = base.get_n_p() * 3 * base.get_mbin() / 2;
    }
    CAPTURE(cufft, normalize);
    const plans::CohFDMTPlan plan(cfg);
    std::vector<uint8_t> kill(plan.get_nchans(), 1);
    kill[3]  = 0;
    kill[40] = 0;
    std::vector<uint8_t> call(plan.get_nchans(), 1);
    call[17] = 0;
    // One narrow range, one across a subband edge, one overlapping it.
    const double f0 = plan.get_f_min();
    const std::array<FreqRange, 3> notch{{{f0 + 2.31, f0 + 2.33},
                                          {f0 + 5.98, f0 + 6.03},
                                          {f0 + 2.32, f0 + 2.36}}};
    const CohFDMTMask mask{.channel = call, .notch = notch};
    auto in = make_block(cfg, plan.get_block_nsamps());
    // Subband 11 silent: dead with normalize.
    const auto per = in.size() / cfg.nsub;
    std::fill_n(in.begin() + static_cast<std::ptrdiff_t>(11 * per), per,
                uint8_t{0});
    const CohFDMT cpu(cfg, Exec::cpu(), kill);
    const CohFDMT gpu(cfg, test::gpu_exec(), kill);
    std::vector<float> a(cpu.get_dmt_size());
    std::vector<float> b(gpu.get_dmt_size());
    cpu.execute<uint8_t>(std::span<const uint8_t>(in), a, mask);
    gpu.execute<uint8_t>(std::span<const uint8_t>(in), b, mask);
    require_close(b, a, 1.0E-4);
    const auto sa = cpu.get_block_stats();
    const auto sb = gpu.get_block_stats();
    CHECK(sa.live == sb.live);
    CHECK(sa.nlive == sb.nlive);
    CHECK(sa.clip_count == sb.clip_count);
    REQUIRE(sa.power.size() == sb.power.size());
    for (SizeType i = 0; i < sa.power.size(); ++i) {
        CHECK(sb.power[i] == Catch::Approx(sa.power[i]).epsilon(1.0E-6));
        CHECK(sb.dc_mean[i].real() ==
              Catch::Approx(sa.dc_mean[i].real()).margin(1.0E-5));
        CHECK(sb.dc_mean[i].imag() ==
              Catch::Approx(sa.dc_mean[i].imag()).margin(1.0E-5));
    }
    REQUIRE(sa.channel_power.size() == sb.channel_power.size());
    for (SizeType i = 0; i < sa.channel_power.size(); ++i) {
        CHECK(
            sb.channel_power[i] ==
            Catch::Approx(sa.channel_power[i]).epsilon(1.0E-4).margin(1.0E-6));
    }
}

// --- Device memory, groups and streams ---

TEST_CASE("CohFDMT (gpu) device and multi-group execute match the host path",
          "[cfdmt_gpu][gpu][parity]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    auto cfg           = small_config();
    cfg.subband_groups = {6, 10};
    const CohFDMT gpu(cfg, test::gpu_exec());
    const auto n    = gpu.get_block_nsamps();
    auto one        = small_config();
    const auto full = make_block(one, n);
    // FTPRI is subband-major: the groups are consecutive byte ranges.
    const SizeType split = gpu.get_input_size(0);
    const std::vector<uint8_t> g0(
        full.begin(), full.begin() + static_cast<std::ptrdiff_t>(split));
    const std::vector<uint8_t> g1(
        full.begin() + static_cast<std::ptrdiff_t>(split), full.end());

    const CohFDMT host_ref(one, test::gpu_exec());
    std::vector<float> want(host_ref.get_dmt_size());
    host_ref.execute<uint8_t>(std::span<const uint8_t>(full), want);

    const std::array<std::span<const uint8_t>, 2> h_groups{
        std::span<const uint8_t>(g0), std::span<const uint8_t>(g1)};
    std::vector<float> got_host(gpu.get_dmt_size());
    gpu.execute<uint8_t>(std::span<const std::span<const uint8_t>>(h_groups),
                         got_host);
    CHECK(got_host == want);

    // Device groups inside larger buffers (non-zero offsets).
    constexpr SizeType kPad = 37;
    thrust::device_vector<uint8_t> d0(g0.size() + kPad);
    thrust::device_vector<uint8_t> d1(g1.size() + (2 * kPad));
    thrust::copy(g0.begin(), g0.end(), d0.begin() + kPad);
    thrust::copy(g1.begin(), g1.end(), d1.begin() + (2 * kPad));
    const std::array<DeviceSpan<const uint8_t>, 2> d_groups{
        DeviceSpan<const uint8_t>(thrust::raw_pointer_cast(d0.data()),
                                  d0.size())
            .subspan(kPad, g0.size()),
        DeviceSpan<const uint8_t>(thrust::raw_pointer_cast(d1.data()),
                                  d1.size())
            .subspan(2 * kPad, g1.size())};
    thrust::device_vector<float> d_out(gpu.get_dmt_size() + 3);
    gpu.execute<uint8_t>(
        std::span<const DeviceSpan<const uint8_t>>(d_groups),
        DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()), d_out.size())
            .subspan(3, gpu.get_dmt_size()));
    cudaDeviceSynchronize();
    const thrust::host_vector<float> h_out = d_out;
    CHECK(std::vector<float>(h_out.begin() + 3, h_out.end()) == want);
}

TEST_CASE("CohFDMT (gpu) skewed device groups match the host path",
          "[cfdmt_gpu][gpu][parity]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    // One subband per group, each read from its own offset, as from a file.
    auto cfg           = small_config();
    cfg.skewed_input   = true;
    cfg.subband_groups = std::vector<SizeType>(cfg.nsub, 1);
    const CohFDMT gpu(cfg, test::gpu_exec());
    const auto& plan = gpu.get_plan();
    const auto& off  = plan.get_subband_read_offsets();
    const auto total = *std::ranges::max_element(off) + plan.get_block_nsamps();
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            total, {}, 8.0F, 5, 1);
    std::vector<std::vector<uint8_t>> h(cfg.nsub);
    std::vector<thrust::device_vector<uint8_t>> d(cfg.nsub);
    std::vector<std::span<const uint8_t>> h_groups;
    std::vector<DeviceSpan<const uint8_t>> d_groups;
    for (SizeType i = 0; i < cfg.nsub; ++i) {
        h[i] = utils::pack_baseband(v, cfg.nsub, total, cfg.format, 1.0F, i, 1,
                                    off[i], plan.get_block_nsamps());
        d[i] = h[i];
        h_groups.emplace_back(h[i]);
        d_groups.emplace_back(thrust::raw_pointer_cast(d[i].data()),
                              d[i].size());
    }
    std::vector<float> want(gpu.get_dmt_size());
    gpu.execute<uint8_t>(std::span<const std::span<const uint8_t>>(h_groups),
                         want);
    thrust::device_vector<float> d_out(gpu.get_dmt_size());
    gpu.execute<uint8_t>(
        std::span<const DeviceSpan<const uint8_t>>(d_groups),
        DeviceSpan<float>(thrust::raw_pointer_cast(d_out.data()),
                          d_out.size()));
    cudaDeviceSynchronize();
    const thrust::host_vector<float> h_out = d_out;
    CHECK(std::vector<float>(h_out.begin(), h_out.end()) == want);
}

TEST_CASE("CohFDMT (gpu) device execute on user streams", "[cfdmt_gpu][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto cfg = small_config();
    const CohFDMT a(cfg, test::gpu_exec());
    const CohFDMT b(cfg, test::gpu_exec());
    const auto in = make_block(cfg, a.get_block_nsamps());
    std::vector<float> want(a.get_dmt_size());
    a.execute<uint8_t>(std::span<const uint8_t>(in), want);

    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) ==
            cudaSuccess);
    REQUIRE(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) ==
            cudaSuccess);
    const thrust::device_vector<uint8_t> d_in(in.begin(), in.end());
    const DeviceSpan<const uint8_t> din(thrust::raw_pointer_cast(d_in.data()),
                                        d_in.size());
    const auto n = a.get_dmt_size();
    thrust::device_vector<float> d_out(4 * n);
    const DeviceSpan<float> dout(thrust::raw_pointer_cast(d_out.data()),
                                 d_out.size());
    // Two engines at once on two streams, then one engine on both streams
    // back to back (its buffers are shared: the second call must wait).
    a.execute<uint8_t>(din, dout.subspan(0, n), Stream{s1});
    b.execute<uint8_t>(din, dout.subspan(n, n), Stream{s2});
    a.execute<uint8_t>(din, dout.subspan(2 * n, n), Stream{s2});
    a.execute<uint8_t>(din, dout.subspan(3 * n, n), Stream{s1});
    REQUIRE(cudaStreamSynchronize(s1) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s2) == cudaSuccess);
    const thrust::host_vector<float> h = d_out;
    for (SizeType i = 0; i < 4; ++i) {
        CAPTURE(i);
        CHECK(std::vector<float>(h.begin() + static_cast<std::ptrdiff_t>(i * n),
                                 h.begin() + static_cast<std::ptrdiff_t>(
                                                 (i + 1) * n)) == want);
    }
    // A host call right after device calls on another stream.
    std::vector<float> host_again(n);
    a.execute<uint8_t>(din, dout.subspan(0, n), Stream{s1});
    a.execute<uint8_t>(std::span<const uint8_t>(in), host_again);
    CHECK(host_again == want);
    REQUIRE(cudaStreamSynchronize(s1) == cudaSuccess);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
}

// --- 64-bit indexing: ~40 GB of device memory, hidden; run it with
// dmt_tests "[cfdmt_gpu_large]" ---

TEST_CASE("CohFDMT (gpu) spectrum beyond 2^31 elements",
          "[.][cfdmt_gpu_large]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    // 32 x 1 MHz, t_p 4 us, DM 0-0.2, a block of ~1.1 * 2^31 spectrum
    // elements (~19 GB of spectrum, a 4.7 GB input block).
    CohFDMTConfig cfg{.f_center = 1400.0F,
                      .bw_sub   = 1.0F,
                      .nsub     = 32,
                      .t_p      = 4.0E-6F,
                      .dm_min   = 0.0F,
                      .dm_max   = 0.2F,
                      .format   = BasebandFormat{.order = "FTPRI"}};
    cfg.block_nsamps     = ((SizeType{9} << 28U) / (2 * cfg.nsub));
    cfg.max_memory_bytes = 0; // over the default budget by design
    const plans::CohFDMTPlan plan(cfg);
    const auto spec_elems =
        SizeType{2} * plan.get_nsub() * plan.get_nfft() * plan.get_nbin();
    INFO(plan.summary());
    REQUIRE(spec_elems > (SizeType{1} << 31U));
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    REQUIRE(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
    const double need = static_cast<double>(plan.get_memory_estimate().total() +
                                            plan.get_input_size(0));
    if (need > 0.95 * static_cast<double>(free_bytes)) {
        SKIP("needs " << need / 1.0737e9 << " GB of device memory");
    }
    // Raw impulse (DM 0) in every subband near the end of the block.
    const auto nout   = plan.get_output_nsamps();
    const auto n_p    = plan.get_n_p();
    const SizeType j  = nout - 10;
    const SizeType s0 = static_cast<SizeType>(std::llround(
                            plan.get_output_time_offset() / plan.get_tbin())) +
                        (j * n_p);
    std::vector<uint8_t> in(plan.get_input_size(0), 0);
    const SizeType per_sub = 4 * plan.get_block_nsamps(); // FTPRI int8
    for (SizeType s = 0; s < cfg.nsub; ++s) {
        in[(s * per_sub) + (4 * s0)]     = 100; // pol 0 real
        in[(s * per_sub) + (4 * s0) + 2] = 100; // pol 1 real
    }
    cfg.normalize = false;
    const CohFDMT gpu(cfg, test::gpu_exec());
    std::vector<float> out(gpu.get_dmt_size());
    gpu.execute<uint8_t>(std::span<const uint8_t>(in), out);
    const auto it    = std::ranges::max_element(out);
    const auto idx   = static_cast<SizeType>(std::distance(out.begin(), it));
    const auto& grid = plan.get_dm_grid_final();
    CHECK(std::abs(grid[idx / nout]) <= std::abs(grid[1] - grid[0]));
    CHECK(std::abs(static_cast<double>(idx % nout) - static_cast<double>(j)) <=
          1.0);
}

TEST_CASE("CohFDMT (gpu) estimate_memory equals the constructed instance",
          "[cfdmt_gpu][gpu][budget]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    cfdmt_estimate::check_all(test::gpu_exec());
    // The estimate allocates nothing: a configuration larger in all than
    // the device is sized (an estimate that allocated it would fail). It is
    // never built: no single buffer of it exceeds the device, so building
    // would hold tens of GiB before failing.
    // A device buffer made outside the engine's own deferral scope would
    // defer into this outer list instead of allocating: none may.
    gpu_utils::PendingList stray;
    plans::CohFDMTMemoryUsage e{};
    {
        const gpu_utils::DeferScope outer(&stray);
        e = CohFDMT::estimate_memory(cfdmt_estimate::beyond_device_config(),
                                     test::gpu_exec());
    }
    CHECK(stray.registered() == 0);
    const auto& props = gpu_utils::device_properties(test::gpu_exec().device);
    if (e.total() <= props.totalGlobalMem) {
        SKIP("device larger than the probe (" << props.totalGlobalMem
                                              << " bytes)");
    }
    CHECK(e.total() > props.totalGlobalMem);
}

TEST_CASE("CohFDMT (gpu) deferred engines allocate what they planned",
          "[cfdmt_gpu][gpu][budget]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    // Both coherent paths: a deferred engine plans the direct engine's
    // memory, and once allocated computes the same output.
    const auto cfg = many_trials_config();
    const plans::CohFDMTPlan plan(cfg);
    const auto in = make_block(cfg, plan.get_block_nsamps());
    for (const auto path :
         {CohFDMTCoherentPath::kFused, CohFDMTCoherentPath::kCuFFT}) {
        INFO("cuFFT " << (path == CohFDMTCoherentPath::kCuFFT));
        const CohFDMTEngineConfig direct_cfg{
            .exec = test::gpu_exec(), .coherent_path = path, .kill_mask = {}};
        auto deferred_cfg             = direct_cfg;
        deferred_cfg.defer_allocation = true;
        const auto direct =
            algorithms::detail::make_cfdmt_gpu(plan, direct_cfg);
        const auto deferred =
            algorithms::detail::make_cfdmt_gpu(plan, deferred_cfg);
        cfdmt_estimate::check_usage(deferred->memory_usage(),
                                    direct->memory_usage());
        deferred->allocate();
        cfdmt_estimate::check_usage(deferred->memory_usage(),
                                    direct->memory_usage());
        std::vector<float> a(plan.get_dmt_size());
        std::vector<float> b(plan.get_dmt_size());
        const std::span<const uint8_t> group(in);
        direct->execute(std::span(&group, 1), a, CohFDMTMask{}, {});
        deferred->execute(std::span(&group, 1), b, CohFDMTMask{}, {});
        CHECK(a == b);
    }
}

TEST_CASE("CohFDMT (gpu) noise with a quarter of the channels killed matches "
          "the live grid",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_kill_quarter(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) equalises unequal polarisations",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_pol_equalisation(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) dead channels and an all-zero block",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_dead_channels(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) per-call mask equals the constructor mask",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_call_mask_matches_ctor(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) correlated polarisations keep unit variance",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_correlated_pols(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) notch removes a tone and keeps the noise model",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_notch(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) notch is the same under lower sideband and "
          "descending order",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_notch_sideband_and_order(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) block statistics count the raw samples",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_block_stats_counts(test::gpu_exec());
}

TEST_CASE("CohFDMT (gpu) notch sliver auto-kill, remove_dc, stats and "
          "estimate_plan",
          "[cfdmt][gpu][mask]") {
    test::cfdmt::check_notch_sliver_autokill(test::gpu_exec());
    test::cfdmt::check_remove_dc(test::gpu_exec());
    test::cfdmt::check_pre_execute_stats_and_validation(test::gpu_exec());
    test::cfdmt::check_estimate_plan_and_tsamp(test::gpu_exec());
}

// GPU twin of "CohFDMT engine steps equal execute": prepare() of host or
// device groups, then trial_device(k) in any order, gives execute()'s rows
// bit for bit.
TEST_CASE("CohFDMT (gpu) engine steps equal execute", "[cfdmt][gpu][step]") {
    auto cfg         = small_config();
    cfg.skewed_input = true;
    const auto p     = plans::detail::CohFDMTPlanAccess::make(cfg, 63);
    const auto exec  = test::gpu_exec();
    auto engine      = algorithms::detail::make_cfdmt_gpu(
        p, CohFDMTEngineConfig{.exec = exec});
    const auto total = p.get_block_nsamps() + 4096;
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            total, {}, 8.0F, 5, 1);
    const auto bytes =
        utils::pack_baseband(v, p.get_nsub(), total, p.get_format(), 1.0F, 0, 0,
                             0, p.get_block_nsamps());
    const std::span<const uint8_t> group(bytes);

    CHECK_THROWS_AS(static_cast<void>(engine->trial_device(0, Stream{})),
                    std::logic_error);
    std::vector<float> dense(p.get_dmt_size());
    engine->execute(std::span(&group, 1), dense, CohFDMTMask{}, {});
    CHECK_THROWS_AS(static_cast<void>(engine->trial(0)), std::invalid_argument);

    cudaStream_t s = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) ==
            cudaSuccess);
    const thrust::device_vector<uint8_t> d_bytes(bytes.begin(), bytes.end());
    const Device dev{.backend = exec.backend, .id = exec.device};
    const DeviceSpan<const uint8_t> d_group{
        thrust::raw_pointer_cast(d_bytes.data()), d_bytes.size(), dev};

    const auto nfine = p.get_ndm_fine();
    const auto nout  = p.get_output_nsamps();
    const auto nf    = p.get_fdmt_nsamps();
    const auto& offs = p.get_row_offsets();
    std::vector<float> rows(nfine * nf);
    // As CohFDMTBoxcar runs it: stepwise, without the dense output buffer.
    auto step_engine = algorithms::detail::make_cfdmt_gpu(
        p, CohFDMTEngineConfig{.exec = exec, .stepwise = true});
    REQUIRE(step_engine->search_row_offsets() != nullptr);
    for (const auto& [eng, device_input] :
         {std::pair{engine.get(), false}, std::pair{engine.get(), true},
          std::pair{step_engine.get(), false},
          std::pair{step_engine.get(), true}}) {
        CAPTURE(eng == step_engine.get(), device_input);
        if (device_input) {
            eng->prepare(std::span(&d_group, 1), CohFDMTMask{}, {}, Stream{s});
        } else {
            eng->prepare(std::span(&group, 1), CohFDMTMask{}, {});
        }
        bool equal = true;
        for (SizeType k = p.get_ndm_coh(); k-- > 0;) {
            const auto d_rows = eng->trial_device(k, Stream{s});
            REQUIRE(d_rows.size() == nfine * nf);
            REQUIRE(cudaMemcpyAsync(rows.data(), d_rows.data(),
                                    rows.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, s) == cudaSuccess);
            REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
            for (SizeType r = 0; r < nfine; ++r) {
                equal =
                    equal &&
                    std::equal(rows.begin() + static_cast<std::ptrdiff_t>(
                                                  (r * nf) + offs[r]),
                               rows.begin() + static_cast<std::ptrdiff_t>(
                                                  (r * nf) + offs[r] + nout),
                               dense.begin() + static_cast<std::ptrdiff_t>(
                                                   ((k * nfine) + r) * nout));
            }
        }
        CHECK(equal);
    }
    CHECK_THROWS_AS(
        static_cast<void>(engine->trial_device(p.get_ndm_coh(), Stream{s})),
        std::out_of_range);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    cudaStreamDestroy(s);
}

} // namespace dmt
