#include "dmt/unpacker_cuda.cuh"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include "dmt/utils/simulate.hpp"

#include "dmt/gpu_compat.cuh"
#include "dmt/unpacker.hpp"

#include "test_helpers.hpp"

namespace dmt {

using utils::BasebandUnpackerCPU;
using utils::BasebandUnpackerCUDA;

TEST_CASE("BasebandUnpackerCUDA matches BasebandUnpackerCPU",
          "[unpacker][gpu][parity]") {
    const SizeType nbin     = 64;
    const SizeType nfft     = 3;
    const SizeType noverlap = 8;
    const SizeType nsub     = 5;
    const SizeType nsamps   = (nfft * (nbin - (2 * noverlap))) + (2 * noverlap);
    const auto order     = GENERATE(std::string("FTPRI"), std::string("PRITF"),
                                    std::string("TFPRI"), std::string("RITFP"));
    const auto nbits     = GENERATE(SizeType{8}, SizeType{4}, SizeType{2});
    const auto is_signed = GENERATE(true, false);
    const BasebandFormat format{
        .order = order, .nbits = nbits, .is_signed = is_signed};
    CAPTURE(order, nbits, is_signed);
    std::mt19937 rng(3);
    std::vector<ComplexType> v(2 * nsub * nsamps);
    for (auto& x : v) {
        x = {static_cast<float>(static_cast<int>(rng() % 15) - 7),
             static_cast<float>(static_cast<int>(rng() % 15) - 7)};
    }
    const std::vector<SizeType> groups{2, 3};
    const auto g0 = utils::pack_baseband(v, nsub, nsamps, format, 1.0F, 0, 2);
    const auto g1 = utils::pack_baseband(v, nsub, nsamps, format, 1.0F, 2, 3);

    const BasebandUnpackerCPU cpu(format, groups, nbin, nfft, noverlap);
    std::vector<ComplexType> want(cpu.output_size());
    const std::array<std::span<const uint8_t>, 2> h_groups{
        std::span<const uint8_t>(g0), std::span<const uint8_t>(g1)};
    cpu.execute(h_groups, want);

    BasebandUnpackerCUDA gpu(format, groups, nbin, nfft, noverlap);
    thrust::device_vector<uint8_t> d0(g0.begin(), g0.end());
    thrust::device_vector<uint8_t> d1(g1.begin(), g1.end());
    const std::array<cuda::std::span<const uint8_t>, 2> d_groups{
        cuda::std::span<const uint8_t>(thrust::raw_pointer_cast(d0.data()),
                                       d0.size()),
        cuda::std::span<const uint8_t>(thrust::raw_pointer_cast(d1.data()),
                                       d1.size())};
    thrust::device_vector<ComplexTypeGPU> d_out(gpu.output_size());
    gpu.execute(d_groups,
                cuda::std::span<ComplexTypeGPU>(
                    thrust::raw_pointer_cast(d_out.data()), d_out.size()));
    const thrust::host_vector<ComplexTypeGPU> got = d_out;
    REQUIRE(got.size() == want.size());
    for (SizeType i = 0; i < want.size(); ++i) {
        if (got[i].real() != want[i].real() ||
            got[i].imag() != want[i].imag()) {
            FAIL("mismatch at element " << i);
        }
    }
}

// Every byte value at every position: the full code range of each bit depth
// (8-bit -128..127 and 0..255, every 4- and 2-bit code in both nibble or
// crumb positions), both bit orders, descending order, lower sideband and a
// custom 2-bit level table, the GPU equal to the CPU bit for bit.
TEST_CASE("BasebandUnpackerCUDA matches the CPU over the full code range",
          "[unpacker][gpu][parity]") {
    const SizeType nbin     = 64;
    const SizeType nfft     = 3;
    const SizeType noverlap = 8;
    const SizeType nsub     = 5;
    const auto order      = GENERATE(std::string("FTPRI"), std::string("PRITF"),
                                     std::string("RITFP"));
    const auto nbits      = GENERATE(SizeType{8}, SizeType{4}, SizeType{2});
    const auto is_signed  = GENERATE(true, false);
    const auto msb_first  = GENERATE(true, false);
    const auto descending = GENERATE(false, true);
    const auto lsb        = GENERATE(false, true);
    if (nbits == 8 && !msb_first) {
        return; // bit order has no meaning for whole-byte codes
    }
    BasebandFormat format{.order          = order,
                          .nbits          = nbits,
                          .is_signed      = is_signed,
                          .msb_first      = msb_first,
                          .descending     = descending,
                          .lower_sideband = lsb};
    if (nbits == 2 && !is_signed) {
        format.levels_2bit = {-2.0F, -0.5F, 0.5F, 2.0F};
    }
    CAPTURE(order, nbits, is_signed, msb_first, descending, lsb);
    const std::vector<SizeType> groups{2, 3};

    const BasebandUnpackerCPU cpu(format, groups, nbin, nfft, noverlap);
    BasebandUnpackerCUDA gpu(format, groups, nbin, nfft, noverlap);
    std::array<std::vector<uint8_t>, 2> bytes;
    for (SizeType g = 0; g < 2; ++g) {
        REQUIRE(cpu.input_size(g) == gpu.input_size(g));
        REQUIRE(cpu.input_size(g) >= 256);
        bytes[g].resize(cpu.input_size(g));
        for (SizeType i = 0; i < bytes[g].size(); ++i) {
            bytes[g][i] = static_cast<uint8_t>(((i * 37) + (g * 101)) & 0xFFU);
        }
    }
    std::vector<ComplexType> want(cpu.output_size());
    const std::array<std::span<const uint8_t>, 2> h_groups{
        std::span<const uint8_t>(bytes[0]), std::span<const uint8_t>(bytes[1])};
    cpu.execute(h_groups, want);

    thrust::device_vector<uint8_t> d0(bytes[0].begin(), bytes[0].end());
    thrust::device_vector<uint8_t> d1(bytes[1].begin(), bytes[1].end());
    const std::array<cuda::std::span<const uint8_t>, 2> d_groups{
        cuda::std::span<const uint8_t>(thrust::raw_pointer_cast(d0.data()),
                                       d0.size()),
        cuda::std::span<const uint8_t>(thrust::raw_pointer_cast(d1.data()),
                                       d1.size())};
    thrust::device_vector<ComplexTypeGPU> d_out(gpu.output_size());
    gpu.execute(d_groups,
                cuda::std::span<ComplexTypeGPU>(
                    thrust::raw_pointer_cast(d_out.data()), d_out.size()));
    const thrust::host_vector<ComplexTypeGPU> got = d_out;
    REQUIRE(got.size() == want.size());
    SizeType mismatches = 0;
    for (SizeType i = 0; i < want.size(); ++i) {
        mismatches +=
            (got[i].real() != want[i].real() || got[i].imag() != want[i].imag())
                ? 1
                : 0;
    }
    CHECK(mismatches == 0);
}

TEST_CASE("BasebandUnpackerCUDA subband ranges equal one full unpack",
          "[unpacker][gpu]") {
    const SizeType nbin = 64, nfft = 3, noverlap = 8, nsub = 5;
    const SizeType nsamps = (nfft * (nbin - (2 * noverlap))) + (2 * noverlap);
    const BasebandFormat format{.order = "PRITF", .nbits = 4};
    std::mt19937 rng(5);
    std::vector<ComplexType> v(2 * nsub * nsamps);
    for (auto& x : v) {
        x = {static_cast<float>(static_cast<int>(rng() % 15) - 7),
             static_cast<float>(static_cast<int>(rng() % 15) - 7)};
    }
    const auto g = utils::pack_baseband(v, nsub, nsamps, format, 1.0F);
    const std::vector<SizeType> groups{nsub};
    BasebandUnpackerCUDA gpu(format, groups, nbin, nfft, noverlap);
    thrust::device_vector<uint8_t> d(g.begin(), g.end());
    const cuda::std::span<const uint8_t> dg(thrust::raw_pointer_cast(d.data()),
                                            d.size());
    thrust::device_vector<ComplexTypeGPU> whole(gpu.output_size());
    thrust::device_vector<ComplexTypeGPU> parts(gpu.output_size());
    gpu.execute(std::span(&dg, 1),
                cuda::std::span<ComplexTypeGPU>(
                    thrust::raw_pointer_cast(whole.data()), whole.size()));
    const cuda::std::span<ComplexTypeGPU> out(
        thrust::raw_pointer_cast(parts.data()), parts.size());
    gpu.prepare(std::span(&dg, 1));
    gpu.unpack(out, 3, 5);
    gpu.unpack(out, 0, 1);
    gpu.unpack(out, 1, 3);
    gpu.unpack(out, 2, 2); // empty range
    CHECK_THROWS_AS(gpu.unpack(out, 4, 6), std::invalid_argument);
    const thrust::host_vector<ComplexTypeGPU> a = whole;
    const thrust::host_vector<ComplexTypeGPU> b = parts;
    for (SizeType i = 0; i < a.size(); ++i) {
        if (a[i].real() != b[i].real() || a[i].imag() != b[i].imag()) {
            FAIL("mismatch at element " << i);
        }
    }
}

TEST_CASE("BasebandUnpackerCUDA stats match CPU on tail, partial unpack, and "
          "nbits=32 non-finite sanitization",
          "[unpacker][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const SizeType nsub     = 4;
    const SizeType nbin     = 128;
    const SizeType nfft     = 3;
    const SizeType noverlap = 16;
    const SizeType step     = nbin - (2 * noverlap);
    const SizeType nsamps   = ((nfft - 1) * step) + nbin;

    // Complex float32 (nbits=32) with injected NaN/Inf + tail truncation.
    const BasebandFormat fmt{.order = "FTPRI", .nbits = 32};
    std::vector<ComplexType> raw(nsub * nsamps * 2);
    std::mt19937 rng(99);
    for (auto& z : raw) {
        z = {static_cast<float>(static_cast<int>(rng() % 9) - 4),
             static_cast<float>(static_cast<int>(rng() % 9) - 4)};
    }
    // Inject non-finite elements inside valid region of subband 1 & 2.
    {
        auto* p1 =
            reinterpret_cast<float*>(&raw[(1 * nsamps * 2) + (5 * 2) + 0]);
        test::set_float_bits(p1[0], 0x7FC00000U); // quiet NaN
        p1[1] = 2.0F;
        auto* p2 =
            reinterpret_cast<float*>(&raw[(2 * nsamps * 2) + (12 * 2) + 1]);
        test::set_float_bits(p2[0], 0xFF800000U); // -Inf
        test::set_float_bits(p2[1], 0x7F800000U); // +Inf
    }

    const std::vector<SizeType> groups{nsub};
    const std::vector<SizeType> valid{nsamps, nsamps - 20, nsamps - 40, nsamps};
    const auto* raw_bytes = reinterpret_cast<const uint8_t*>(raw.data());
    const SizeType nbytes = raw.size() * sizeof(ComplexType);
    const std::span<const uint8_t> hspan(raw_bytes, nbytes);

    BasebandUnpackerCPU cpu(fmt, groups, nbin, nfft, noverlap);
    std::vector<ComplexType> cpu_out(cpu.output_size());
    std::vector<utils::BasebandRawStats> cpu_stats(nsub);
    cpu.validate(std::span(&hspan, 1));
    for (SizeType s = 0; s < nsub; ++s) {
        for (SizeType j = 0; j < nfft; ++j) {
            ComplexType* p0 = cpu_out.data() + (((s * nfft) + j) * 2 * nbin);
            cpu.unpack_block(std::span(&hspan, 1), s, j, p0, p0 + nbin,
                             &cpu_stats[s], valid[s]);
        }
    }

    BasebandUnpackerCUDA gpu(fmt, groups, nbin, nfft, noverlap);
    thrust::device_vector<uint8_t> d_in(raw_bytes, raw_bytes + nbytes);
    const cuda::std::span<const uint8_t> dspan(
        thrust::raw_pointer_cast(d_in.data()), d_in.size());
    thrust::device_vector<ComplexTypeGPU> d_out(gpu.output_size());
    const cuda::std::span<ComplexTypeGPU> dout(
        thrust::raw_pointer_cast(d_out.data()), d_out.size());
    gpu.prepare(std::span(&dspan, 1), nullptr, valid);
    // Partial subband unpack in two disjoint chunks.
    gpu.unpack(dout, 0, 2);
    gpu.unpack(dout, 2, nsub);
    const double* d_stats = gpu.stats(nullptr);
    std::vector<double> h_stats(nsub * 8);
    REQUIRE(cudaMemcpy(h_stats.data(), d_stats, h_stats.size() * sizeof(double),
                       cudaMemcpyDeviceToHost) == cudaSuccess);

    const thrust::host_vector<ComplexTypeGPU> got = d_out;
    for (SizeType i = 0; i < cpu_out.size(); ++i) {
        CHECK(test::finite_bits(got[i].real()));
        CHECK(test::finite_bits(got[i].imag()));
        CHECK(got[i].real() == Catch::Approx(cpu_out[i].real()).margin(1e-6F));
        CHECK(got[i].imag() == Catch::Approx(cpu_out[i].imag()).margin(1e-6F));
    }
    for (SizeType s = 0; s < nsub; ++s) {
        CHECK(static_cast<uint64_t>(h_stats[(s * 8) + 0]) ==
              cpu_stats[s].clips[0]);
        CHECK(static_cast<uint64_t>(h_stats[(s * 8) + 1]) ==
              cpu_stats[s].clips[1]);
        CHECK(h_stats[(s * 8) + 6] ==
              Catch::Approx(cpu_stats[s].power[0]).epsilon(1e-5));
        CHECK(h_stats[(s * 8) + 7] ==
              Catch::Approx(cpu_stats[s].power[1]).epsilon(1e-5));
    }
    // Verify non-finite elements were sanitized and counted as clips.
    CHECK(cpu_stats[1].clips[0] == 1);
    CHECK(cpu_stats[2].clips[1] == 2);
}

} // namespace dmt
