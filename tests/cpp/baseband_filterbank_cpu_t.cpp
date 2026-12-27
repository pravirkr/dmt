#include <catch2/catch_test_macros.hpp>

#include "baseband_filterbank_behaviour.hpp"
#include "test_helpers.hpp"

namespace dmt {

TEST_CASE("BasebandFilterbank CPU behaviour", "[baseband_filterbank][cpu]") {
    test::filterbank::run_shared_behaviour(Exec::cpu(1));
}

TEST_CASE("BasebandFilterbank CPU signed 8-bit n_v=8 matches the reference",
          "[baseband_filterbank][cpu]") {
    // tscrunch 17: two SIMD batches of 8 frames and one frame left over.
    auto cfg             = test::filterbank::small_config();
    cfg.n_v              = 8;
    cfg.tscrunch         = 17;
    cfg.format.order     = "FTPRI";
    cfg.format.nbits     = 8;
    cfg.format.is_signed = true;
    auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                      cfg.block_nsamps, {}, 20.0F, 23, 1);
    // The reference sees the 8-bit levels.
    for (auto& x : v) {
        x = {std::clamp(std::round(x.real()), -128.0F, 127.0F),
             std::clamp(std::round(x.imag()), -128.0F, 127.0F)};
    }
    const auto raw =
        utils::pack_baseband(v, cfg.nsub, cfg.block_nsamps, cfg.format, 1.0F);
    for (const bool per_pol : {false, true}) {
        CAPTURE(per_pol);
        cfg.per_pol = per_pol;
        const algorithms::BasebandFilterbank fb(cfg, Exec::cpu(1));
        std::vector<float> got(fb.get_output_size());
        fb.execute<uint8_t>(raw, got);
        test::require_close<float>(
            got, test::filterbank::reference_filterbank(v, cfg), 1.0E-5);
    }
}

TEST_CASE("BasebandFilterbank CPU splits one long row between threads",
          "[baseband_filterbank][cpu]") {
    // One output row and two threads: the frames are split, and the second
    // chunk ends in a partial FFT batch.
    auto cfg         = test::filterbank::small_config();
    cfg.nsub         = 1;
    cfg.tscrunch     = 0;
    cfg.block_nsamps = 16 + (60 * 8);
    const auto v = utils::simulate_baseband(cfg.f_center, cfg.bw_sub, cfg.nsub,
                                            cfg.block_nsamps, {}, 6.0F, 29, 1);
    const auto raw =
        utils::pack_baseband(v, cfg.nsub, cfg.block_nsamps, cfg.format, 1.0F);
    const algorithms::BasebandFilterbank one(cfg, Exec::cpu(1));
    const algorithms::BasebandFilterbank two(cfg, Exec::cpu(2));
    REQUIRE(one.get_nframes() == 61);
    std::vector<float> want(one.get_output_size());
    std::vector<float> got(two.get_output_size());
    one.execute<uint8_t>(raw, want);
    two.execute<uint8_t>(raw, got);
    test::require_close<float>(got, want, 1.0E-6);
}

TEST_CASE("BasebandFilterbank CPU large n_v=4096 line view",
          "[baseband_filterbank][cpu]") {
    constexpr SizeType kNsub    = 2;
    constexpr SizeType kNv      = 4096;
    constexpr SizeType kNsamps  = 16384; // 7 overlapping frames
    constexpr SizeType kSub     = 1;
    constexpr SizeType kTargetU = (kNv / 2) - 137;
    constexpr SizeType kCh      = (kSub * kNv) + kTargetU;
    constexpr double kFreqBin   = (static_cast<double>(kTargetU) + 0.5) -
                                  (0.5 * static_cast<double>(kNv));

    std::vector<ComplexType> v(2 * kNsub * kNsamps, ComplexType{0.0F, 0.0F});
    for (SizeType n = 0; n < kNsamps; ++n) {
        const double ang = 2.0 * std::numbers::pi * kFreqBin *
                           static_cast<double>(n) / static_cast<double>(kNv);
        v[(kSub * kNsamps) + n] = {static_cast<float>(20.0 * std::cos(ang)),
                                   static_cast<float>(20.0 * std::sin(ang))};
    }

    BasebandFilterbankConfig cfg{.f_center     = 1400.0F,
                                 .bw_sub       = 2.9296875F,
                                 .nsub         = kNsub,
                                 .block_nsamps = kNsamps,
                                 .n_v          = kNv,
                                 .tscrunch     = 0,
                                 .per_pol      = false,
                                 .format =
                                     BasebandFormat{.order          = "FTPRI",
                                                    .nbits          = 8,
                                                    .is_signed      = true,
                                                    .descending     = true,
                                                    .lower_sideband = true},
                                 .subband_groups = {}};
    const auto raw = utils::pack_baseband(v, kNsub, kNsamps, cfg.format, 1.0F);

    const algorithms::BasebandFilterbank fb(cfg, Exec::cpu(1));
    REQUIRE(fb.get_output_nsamps() == 1);
    REQUIRE(fb.get_nframes() == 7);
    REQUIRE(fb.get_tscrunch() == 7);
    std::vector<float> out(fb.get_output_size());
    fb.execute<uint8_t>(raw, out);

    const auto peak = static_cast<SizeType>(
        std::max_element(out.begin(), out.end()) - out.begin());
    CHECK(peak == kCh);
    CHECK(out[peak] > 200.0F);
}

} // namespace dmt
