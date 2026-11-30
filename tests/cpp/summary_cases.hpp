#pragma once

// summary() of the FDMTFFT, DDMT, SDMT, DDMTFFT and CohFDMT engines, shared
// by the CPU and GPU tests: the plan's summary, then the engine's line with
// its backend, threads or device, and its memory.

#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/algorithms/fdmt_fft.hpp"
#include "dmt/algorithms/sdmt.hpp"
#include "dmt/common/backend.hpp"

namespace dmt::test::summary {

inline void check_engine(const std::string& text,
                         const std::string& plan_header,
                         const std::string& engine,
                         const Exec& exec) {
    using Catch::Matchers::ContainsSubstring;
    INFO(text);
    CHECK_THAT(text, ContainsSubstring(plan_header));
    CHECK_THAT(text, ContainsSubstring("*** " + engine + " (" +
                                       std::string(to_string(exec.backend)) +
                                       ") ***"));
    CHECK_THAT(
        text, ContainsSubstring(exec.backend == Backend::kCPU
                                    ? std::string("threads")
                                    : "device " + std::to_string(exec.device)));
    CHECK_THAT(text, ContainsSubstring("Memory: "));
}

inline void check_summaries(const Exec& exec) {
    const algorithms::FDMTFFT fft(1100.0F, 1500.0F, 64, 1024, 0.001F, 48, 0, 1,
                                  true, "valid", exec);
    check_engine(fft.summary(), "*** FDMT Plan Summary ***", "FDMTFFT", exec);
    CHECK_THAT(fft.summary(), Catch::Matchers::ContainsSubstring(
                                  "fractional delays, 1 segment(s) of 1024 "
                                  "output samples, latency 64"));
    const algorithms::DDMT ddmt(1100.0F, 1500.0F, 64, 0.001F, 50.0F, 1.0F, 0.0F,
                                exec);
    check_engine(ddmt.summary(), "*** DDMT Plan Summary ***", "DDMT", exec);
    const algorithms::SDMT sdmt(1100.0F, 1500.0F, 64, 0.001F, 50.0F, 1.0F, 0.0F,
                                exec);
    check_engine(sdmt.summary(), "*** DDMT Plan Summary ***", "SDMT", exec);
    const algorithms::DDMTFFT ddmt_fft(1100.0F, 1500.0F, 64, 0.001F, 50.0F,
                                       1.0F, 0.0F, exec);
    check_engine(ddmt_fft.summary(), "*** DDMT Plan Summary ***", "DDMTFFT",
                 exec);
    const algorithms::CohFDMT coh(
        CohFDMTConfig{.f_center = 400.0F,
                      .bw_sub   = 1.0F,
                      .nsub     = 16,
                      .t_p      = 4.0E-6F,
                      .dm_min   = 10.0F,
                      .dm_max   = 11.0F,
                      .format   = BasebandFormat{.order = "FTPRI"}},
        exec);
    check_engine(coh.summary(), "*** CohFDMT Plan Summary ***", "CohFDMT",
                 exec);
}

} // namespace dmt::test::summary
