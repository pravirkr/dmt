#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/baseband_filterbank.hpp"
#include "dmt/utils/simulate.hpp"

#include "baseband_filterbank_behaviour.hpp"
#include "baseband_gpu_cases.cuh"
#include "test_helpers.hpp"

namespace dmt {

using algorithms::BasebandFilterbank;

namespace {

/// GPU against CPU within 1e-5 of the larger of 1 and the largest output.
void check_gpu_matches_cpu(const BasebandFilterbankConfig& cfg,
                           const std::vector<ComplexType>& voltages) {
    test::baseband_gpu::check_gpu_matches_cpu<BasebandFilterbank, float>(
        cfg, voltages, 1.0E-5, /*abs_tol=*/0.0);
}

/// The chunked cuFFT path holds a scratch spectrum; the fused kernels none.
bool uses_cufft(const BasebandFilterbankConfig& cfg) {
    return BasebandFilterbank::estimate_memory(cfg, test::gpu_exec())
               .workspace >= (SizeType{32} << 20);
}

} // namespace

TEST_CASE("BasebandFilterbank GPU behaviour", "[baseband_filterbank][gpu]") {
    test::filterbank::run_shared_behaviour(test::gpu_exec());
}

TEST_CASE("BasebandFilterbank GPU matches CPU across formats and regimes",
          "[baseband_filterbank][gpu]") {
    (void)test::gpu_exec(); // skips without a device
    SECTION("formats, orders, per_pol, non-power-of-two n_v and groups") {
        constexpr SizeType kNsub   = 6;
        constexpr SizeType kNsamps = 300;
        const auto v = utils::simulate_baseband(1400.0F, 4.0F, kNsub, kNsamps,
                                                {}, 8.0F, 31, 1);

        for (const auto& fmt : test::baseband_gpu::parity_formats()) {
            for (const bool per_pol : {false, true}) {
                BasebandFilterbankConfig cfg{
                    .f_center       = 1400.0F,
                    .bw_sub         = 4.0F,
                    .nsub           = kNsub,
                    .block_nsamps   = kNsamps,
                    .n_v            = 20, // non-power-of-two
                    .tscrunch       = 5,
                    .per_pol        = per_pol,
                    .format         = fmt,
                    .subband_groups = fmt.nbits == 32
                                          ? std::vector<SizeType>{}
                                          : std::vector<SizeType>{2, 4}};
                check_gpu_matches_cpu(cfg, v);
            }
        }
    }

    SECTION("subband chunks with a remainder") {
        // n_v = 3840 (not a power of two: cuFFT) -> max_frames 1092; 300
        // frames -> chunks of 1092 / 300 = 3 subbands, so nsub 4 runs 3 + 1
        // (groups {1, 3}).
        constexpr SizeType kNsub   = 4;
        constexpr SizeType kNv     = 3840;
        constexpr SizeType kNsamps = kNv + (299 * (kNv / 2));
        const auto v = utils::simulate_baseband(1400.0F, 4.0F, kNsub, kNsamps,
                                                {}, 6.0F, 59, 1);
        for (const bool per_pol : {false, true}) {
            const BasebandFilterbankConfig cfg{.f_center     = 1400.0F,
                                               .bw_sub       = 4.0F,
                                               .nsub         = kNsub,
                                               .block_nsamps = kNsamps,
                                               .n_v          = kNv,
                                               .tscrunch     = 1,
                                               .per_pol      = per_pol,
                                               .format       = BasebandFormat{},
                                               .subband_groups = {1, 3}};
            CHECK(uses_cufft(cfg));
            check_gpu_matches_cpu(cfg, v);
        }
    }

    SECTION("row-chunking and frame-chunking regimes (>64 MiB scratch cap)") {
        // n_v = 3840 -> max_frames = 64 MiB / (2 * 3840 * 8) = 1092 frames;
        // 1200 frames need two chunks.
        constexpr SizeType kNsub   = 1;
        constexpr SizeType kNv     = 3840;
        constexpr SizeType kNsamps = kNv + (1199 * (kNv / 2));
        const auto v = utils::simulate_baseband(1400.0F, 4.0F, kNsub, kNsamps,
                                                {}, 6.0F, 53, 1);

        // Regime 2 (kRow): tscrunch=100 <= 1092 < frames_used=1200, 10 + 2
        // rows.
        BasebandFilterbankConfig cfg_row{.f_center     = 1400.0F,
                                         .bw_sub       = 4.0F,
                                         .nsub         = kNsub,
                                         .block_nsamps = kNsamps,
                                         .n_v          = kNv,
                                         .tscrunch     = 100,
                                         .per_pol      = true,
                                         .format       = BasebandFormat{}};
        CHECK(uses_cufft(cfg_row));
        check_gpu_matches_cpu(cfg_row, v);

        // Regime 3 (kFrame): tscrunch=0 (1200) > max_frames (1092); fewer
        // than 4096 cells take the wide detect kernel.
        auto cfg_frame     = cfg_row;
        cfg_frame.tscrunch = 0;
        cfg_frame.per_pol  = false;
        CHECK(uses_cufft(cfg_frame));
        check_gpu_matches_cpu(cfg_frame, v);

        // Memory stays bounded near 64 MiB scratch even for huge block.
        const auto est =
            BasebandFilterbank::estimate_memory(cfg_frame, test::gpu_exec());
        CHECK(est.workspace < (SizeType{128} << 20));
    }
}

TEST_CASE("BasebandFilterbank GPU device spans, streams and host staging",
          "[baseband_filterbank][gpu]") {
    const BasebandFilterbankConfig cfg{.f_center     = 1400.0F,
                                       .bw_sub       = 4.0F,
                                       .nsub         = 6,
                                       .block_nsamps = 512,
                                       .n_v          = 32,
                                       .tscrunch     = 4,
                                       .per_pol      = true,
                                       .format =
                                           BasebandFormat{.descending = true},
                                       .subband_groups = {2, 4}};
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            cfg.block_nsamps, {}, 7.0F, 91, 1);
    test::baseband_gpu::check_device_groups_streams_staging<BasebandFilterbank,
                                                            float>(
        cfg, v, 1.0E-5, /*abs_tol=*/0.0);
}

} // namespace dmt
