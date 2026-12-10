#include <span>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "dmt/fft.hpp"

namespace dmt {

using utils::FFTKind;
using utils::FFTWManager;

TEST_CASE("FFTWManager C2C forward then backward recovers scaled input",
          "[fft][cpu]") {
    const SizeType length  = 16;
    const SizeType howmany = 5;
    const int nthreads     = 1;

    FFTWManager forward(FFTKind::kC2CForward, length, howmany, nthreads);
    FFTWManager backward(FFTKind::kC2CBackward, length, howmany, nthreads);

    std::vector<ComplexType> data(length * howmany);
    for (SizeType i = 0; i < data.size(); ++i) {
        data[i] = ComplexType(static_cast<float>(i + 1), 0.25F);
    }
    const auto original = data;

    forward.execute(data);
    backward.execute(data);

    for (SizeType i = 0; i < data.size(); ++i) {
        CHECK(data[i].real() ==
              Catch::Approx(original[i].real() * static_cast<float>(length))
                  .margin(1e-3F));
        CHECK(data[i].imag() ==
              Catch::Approx(original[i].imag() * static_cast<float>(length))
                  .margin(1e-3F));
    }
}

TEST_CASE("FFTWManager R2C then C2R recovers scaled input", "[fft][cpu]") {
    const SizeType length    = 32;
    const SizeType howmany   = 7;
    const SizeType n_complex = (length / 2) + 1;
    const int nthreads       = 1;

    FFTWManager forward(FFTKind::kR2C, length, howmany, nthreads);
    FFTWManager backward(FFTKind::kC2R, length, howmany, nthreads);

    std::vector<float> real(length * howmany);
    std::vector<ComplexType> freq(howmany * n_complex);
    for (SizeType i = 0; i < real.size(); ++i) {
        real[i] = static_cast<float>(i + 1);
    }
    const auto original = real;

    forward.execute(real, freq);
    backward.execute(real, freq);

    for (SizeType i = 0; i < real.size(); ++i) {
        CHECK(real[i] == Catch::Approx(original[i] * static_cast<float>(length))
                             .margin(1e-2F));
    }
}

TEST_CASE("FFTWManager rejects a mismatched buffer and the wrong execute",
          "[fft][cpu]") {
    FFTWManager plan(FFTKind::kC2CForward, 8, 2, 1);
    std::vector<ComplexType> data(8, ComplexType(1.0F, 0.0F));
    std::vector<float> real(16, 1.0F);
    CHECK_THROWS_AS(plan.execute(data), std::invalid_argument);
    CHECK_THROWS_AS(plan.execute(real, data), std::logic_error);
    CHECK_THROWS_AS(FFTWManager(FFTKind::kR2C, 0, 4, 1), std::invalid_argument);
}

TEST_CASE("FFTWManager handles unaligned subspans and multi-threaded odd "
          "offsets",
          "[fft][cpu]") {
    // nthreads=2 sets the two-worker split; OMP_THREAD_LIMIT=1 (test presets)
    // runs both workers on one thread. Under FFTW_ESTIMATE, length=32,
    // howmany=6, nthreads=2 gives n_complex=17, so worker 1 starts at byte
    // offset 3 * 17 * 8 = 408 (408 % 16 == 8). Passing subspan(1) further
    // forces odd 4-byte (float) and 8-byte (complex) base alignments for C2C,
    // R2C and C2R.
    const SizeType length    = 32;
    const SizeType howmany   = 6;
    const SizeType n_complex = (length / 2) + 1;

    for (const int nthreads : {1, 2}) {
        FFTWManager c2c_fwd(FFTKind::kC2CForward, length, howmany, nthreads);
        FFTWManager c2c_bwd(FFTKind::kC2CBackward, length, howmany, nthreads);
        std::vector<ComplexType> cbuf((length * howmany) + 3);
        auto cslice = std::span<ComplexType>(cbuf).subspan(1, length * howmany);
        for (SizeType i = 0; i < cslice.size(); ++i) {
            cslice[i] = ComplexType(static_cast<float>((i % 13) + 1), -0.5F);
        }
        const std::vector<ComplexType> c_orig(cslice.begin(), cslice.end());
        c2c_fwd.execute(cslice);
        c2c_bwd.execute(cslice);
        for (SizeType i = 0; i < cslice.size(); ++i) {
            CHECK(cslice[i].real() ==
                  Catch::Approx(c_orig[i].real() * static_cast<float>(length))
                      .margin(1e-2F));
            CHECK(cslice[i].imag() ==
                  Catch::Approx(c_orig[i].imag() * static_cast<float>(length))
                      .margin(1e-2F));
        }

        FFTWManager r2c(FFTKind::kR2C, length, howmany, nthreads);
        FFTWManager c2r(FFTKind::kC2R, length, howmany, nthreads);
        std::vector<float> rbuf((length * howmany) + 3);
        std::vector<ComplexType> fbuf((n_complex * howmany) + 3);
        auto rslice = std::span<float>(rbuf).subspan(1, length * howmany);
        auto fslice =
            std::span<ComplexType>(fbuf).subspan(1, n_complex * howmany);
        for (SizeType i = 0; i < rslice.size(); ++i) {
            rslice[i] = static_cast<float>((i % 19) + 1);
        }
        const std::vector<float> r_orig(rslice.begin(), rslice.end());
        r2c.execute(rslice, fslice);
        c2r.execute(rslice, fslice);
        for (SizeType i = 0; i < rslice.size(); ++i) {
            CHECK(rslice[i] ==
                  Catch::Approx(r_orig[i] * static_cast<float>(length))
                      .margin(1e-2F));
        }
    }
}

} // namespace dmt
