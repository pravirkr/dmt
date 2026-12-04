#include <catch2/catch_test_macros.hpp>

#include "baseband_filterbank_behaviour.hpp"

namespace dmt {

TEST_CASE("BasebandFilterbank CPU behaviour", "[baseband_filterbank][cpu]") {
    test::filterbank::run_shared_behaviour(Exec::cpu(1));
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
