#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/dmt.hpp"

#include "beam_state_cases.hpp"
#include "test_gpu_compat.cuh"
#include "test_gpu_utils.cuh"
#include "test_helpers.hpp"

namespace {

using dmt::Backend;
using dmt::BeamState;
using dmt::BeamStorage;
using dmt::BoxcarConfig;
using dmt::Device;
using dmt::DeviceSpan;
using dmt::Exec;
using dmt::RawCandidate;
using dmt::SizeType;
using dmt::algorithms::DDMT;
using dmt::algorithms::DDMTFFT;
using dmt::algorithms::FDMT;
using dmt::algorithms::FDMTBoxcar;
using dmt::algorithms::FDMTFFT;
using dmt::algorithms::FDMTFFTBoxcar;
using dmt::algorithms::SDMT;
using dmt::plans::DDMTPlan;
using dmt::plans::FDMTPlan;

namespace cases = dmt::test::beam_state_cases;
using dmt::test::beam_state_cases::make_noise;
using dmt::test::beam_state_cases::slice_beam;

bool same_candidates(std::span<const RawCandidate> a_in,
                     std::span<const RawCandidate> b_in) {
    return dmt::test::beam_state_cases::same_candidates(a_in, b_in,
                                                        /*sort_first=*/true);
}

template <typename T> struct DevBuf {
    T* ptr{nullptr};
    SizeType count{0};
    explicit DevBuf(SizeType n) : count(n) {
        if (n > 0) {
            REQUIRE(cudaMalloc(&ptr, n * sizeof(T)) == cudaSuccess);
        }
    }
    ~DevBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&)            = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void copy_from(std::span<const T> h) {
        REQUIRE(h.size() == count);
        if (count > 0) {
            REQUIRE(cudaMemcpy(ptr, h.data(), count * sizeof(T),
                               cudaMemcpyHostToDevice) == cudaSuccess);
        }
    }
    std::vector<T> copy_to_host() const {
        std::vector<T> h(count);
        if (count > 0) {
            REQUIRE(cudaMemcpy(h.data(), ptr, count * sizeof(T),
                               cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        return h;
    }
    DeviceSpan<T> span() noexcept {
        const auto gx = dmt::test::gpu_exec();
        return DeviceSpan<T>(ptr, count, Device{gx.backend, gx.device});
    }
    DeviceSpan<const T> cspan() const noexcept {
        const auto gx = dmt::test::gpu_exec();
        return DeviceSpan<const T>(ptr, count, Device{gx.backend, gx.device});
    }
};

/// HostTimeMajorCalls on device memory.
struct DeviceTimeMajorCalls {
    template <typename Out, typename Engine, typename... State>
    static std::vector<Out> one(Engine& eng,
                                const std::vector<uint8_t>& in,
                                SizeType arg,
                                SizeType elems,
                                State&... state) {
        DevBuf<uint8_t> d_in(in.size());
        DevBuf<Out> d_out(elems);
        d_in.copy_from(in);
        eng.execute_time_major(d_in.cspan(), arg, d_out.span(), state...);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        return d_out.copy_to_host();
    }
    template <typename Out, typename Engine>
    static std::vector<Out> batch(Engine& eng,
                                  const std::vector<uint8_t>& in,
                                  SizeType arg,
                                  SizeType elems,
                                  std::span<BeamState* const> states) {
        DevBuf<uint8_t> d_in(in.size());
        DevBuf<Out> d_out(elems);
        d_in.copy_from(in);
        eng.execute_batch_time_major(d_in.cspan(), arg, d_out.span(), states);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        return d_out.copy_to_host();
    }
};

} // namespace

TEST_CASE("BeamState GPU all 7 intensity engines mixed storage parity",
          "[beam_state][gpu]") {
    const auto gexec                   = dmt::test::gpu_exec();
    constexpr SizeType kNchans         = 32;
    constexpr SizeType kNsamps         = 256;
    constexpr SizeType kBeams          = 6;
    const BeamStorage storages[kBeams] = {
        BeamStorage::kDevice,     BeamStorage::kPinnedHost, BeamStorage::kHost,
        BeamStorage::kPinnedHost, BeamStorage::kDevice,     BeamStorage::kHost,
    };

    SECTION(
        "DDMT and SDMT GPU mixed storage + device spans + estimate parity") {
        const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F);
        const SizeType ndm = plan.get_container().dm_arr.size();

        auto run_ddmt_kind = [&](auto make_eng, auto est_fn) {
            auto shared    = make_eng(1);
            const auto est = est_fn();
            REQUIRE(est.beam_state_bytes == shared.beam_state_bytes());
            REQUIRE(est.beam_swap_slots_bytes == 2 * shared.beam_state_bytes());

            std::vector<BeamState> states;
            std::vector<decltype(make_eng(1))> solos;
            for (SizeType b = 0; b < kBeams; ++b) {
                states.push_back(shared.create_beam_state(storages[b]));
                REQUIRE(states.back().storage() == storages[b]);
                solos.push_back(make_eng(1));
            }
            std::vector<BeamState*> ptrs;
            for (auto& s : states) {
                ptrs.push_back(&s);
            }

            // Block 0: host spans; Block 1: device spans.
            for (uint32_t blk = 0; blk < 2; ++blk) {
                const auto wf =
                    make_noise(kBeams * kNchans * kNsamps, 2000 + blk);
                const SizeType nout =
                    shared.get_output_nsamps(*ptrs[0], kNsamps);
                std::vector<float> got(kBeams * ndm * nout, 0.0F);
                if (blk == 0) {
                    shared.execute_batch(wf, got, ptrs);
                } else {
                    DevBuf<float> d_in(wf.size());
                    DevBuf<float> d_out(got.size());
                    d_in.copy_from(wf);
                    shared.execute_batch(d_in.cspan(), d_out.span(), ptrs);
                    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
                    got = d_out.copy_to_host();
                }
                for (SizeType b = 0; b < kBeams; ++b) {
                    std::vector<float> ref(ndm * nout, 0.0F);
                    solos[b].execute(slice_beam(wf, b, kNchans * kNsamps), ref);
                    REQUIRE(slice_beam(got, b, ndm * nout) == ref);
                }
            }
        };

        run_ddmt_kind(
            [&](SizeType nb) { return DDMT(plan, gexec, nb); },
            [&] { return DDMT::estimate_memory(plan, kNsamps, gexec, 1); });
        run_ddmt_kind(
            [&](SizeType nb) { return SDMT(plan, gexec, nb); },
            [&] { return SDMT::estimate_memory(plan, kNsamps, gexec, 1); });
    }

    SECTION("DDMTFFT GPU mixed storage parity + CPU<->GPU save/load") {
        const DDMTPlan plan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F);
        const SizeType ndm = plan.get_container().dm_arr.size();
        DDMTFFT shared(plan, gexec, 1);
        const auto est = DDMTFFT::estimate_memory(plan, kNsamps, gexec, 1);
        REQUIRE(est.beam_state_bytes == shared.beam_state_bytes());
        REQUIRE(est.beam_swap_slots_bytes == 2 * shared.beam_state_bytes());

        std::vector<BeamState> states;
        std::vector<DDMTFFT> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            states.push_back(shared.create_beam_state(storages[b]));
            solos.emplace_back(plan, gexec, 1);
        }
        std::vector<BeamState*> ptrs;
        for (auto& s : states) {
            ptrs.push_back(&s);
        }

        for (uint32_t blk = 0; blk < 2; ++blk) {
            const auto wf       = make_noise(kBeams * 16 * kNsamps, 2100 + blk);
            const SizeType nout = shared.get_output_nsamps(*ptrs[0], kNsamps);
            std::vector<float> got(kBeams * ndm * nout, 0.0F);
            shared.execute_batch(wf, got, ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                std::vector<float> ref(ndm * nout, 0.0F);
                solos[b].execute(slice_beam(wf, b, 16 * kNsamps), ref);
                REQUIRE(slice_beam(got, b, ndm * nout) == ref);
            }
        }

        // Cross-backend save/load: GPU BeamState -> CPU DDMTFFT -> block 3.
        const auto blob = states[0].save();
        DDMTFFT cpu_eng(plan, Exec::cpu(), 1);
        auto cpu_state       = cpu_eng.load_beam_state(blob);
        const auto wf3       = make_noise(16 * kNsamps, 2199);
        const SizeType nout3 = shared.get_output_nsamps(states[0], kNsamps);
        std::vector<float> got_gpu(ndm * nout3, 0.0F);
        std::vector<float> got_cpu(ndm * nout3, 0.0F);
        BeamState* p_gpu = &states[0];
        BeamState* p_cpu = &cpu_state;
        shared.execute_batch(wf3, got_gpu,
                             std::span<BeamState* const>(&p_gpu, 1));
        cpu_eng.execute_batch(wf3, got_cpu,
                              std::span<BeamState* const>(&p_cpu, 1));
        for (SizeType i = 0; i < got_gpu.size(); ++i) {
            REQUIRE(std::abs(got_gpu[i] - got_cpu[i]) < 5e-3F);
        }
    }

    SECTION("FDMT and FDMTFFT GPU mixed storage parity") {
        const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                            "valid");
        const SizeType dmt_sz = plan.get_dmt_size();

        auto test_fdmt = [&](auto make_eng, auto est_fn) {
            auto shared    = make_eng();
            const auto est = est_fn();
            REQUIRE(est.beam_state_bytes == shared.beam_state_bytes());
            REQUIRE(est.beam_swap_slots_bytes == 2 * shared.beam_state_bytes());

            std::vector<BeamState> states;
            std::vector<decltype(make_eng())> solos;
            for (SizeType b = 0; b < kBeams; ++b) {
                states.push_back(shared.create_beam_state(storages[b]));
                solos.push_back(make_eng());
            }
            std::vector<BeamState*> ptrs;
            for (auto& s : states) {
                ptrs.push_back(&s);
            }
            for (uint32_t blk = 0; blk < 2; ++blk) {
                const auto wf =
                    make_noise(kBeams * kNchans * kNsamps, 2200 + blk);
                std::vector<float> got(kBeams * dmt_sz, 0.0F);
                if (blk == 0) {
                    shared.execute_batch(wf, got, ptrs);
                } else {
                    DevBuf<float> d_in(wf.size());
                    DevBuf<float> d_out(got.size());
                    d_in.copy_from(wf);
                    shared.execute_batch(d_in.cspan(), d_out.span(), ptrs);
                    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
                    got = d_out.copy_to_host();
                }
                for (SizeType b = 0; b < kBeams; ++b) {
                    std::vector<float> ref(dmt_sz, 0.0F);
                    solos[b].execute(slice_beam(wf, b, kNchans * kNsamps), ref);
                    REQUIRE(slice_beam(got, b, dmt_sz) == ref);
                }
            }
        };

        test_fdmt([&] { return FDMT(plan, true, gexec, 1); },
                  [&] { return FDMT::estimate_memory(plan, true, gexec, 1); });
        test_fdmt([&] { return FDMTFFT(plan, true, gexec, 1, true); },
                  [&] {
                      return FDMTFFT::estimate_memory(plan, true, gexec, 1,
                                                      true);
                  });
    }

    SECTION("FDMTBoxcar GPU mixed storage + per-call kill masks + drain") {
        const FDMTPlan plan(1200.0F, 1500.0F, kNchans, 512, 1e-3F, 64, 0, 1,
                            "valid");
        BoxcarConfig cfg{};
        cfg.max_boxcar     = 16;
        cfg.wtsp           = 1.5F;
        cfg.detect_thresh  = 5.5F;
        cfg.per_call_masks = true;

        FDMTBoxcar shared(plan, cfg, true, gexec, 1);
        const auto est = FDMTBoxcar::estimate_memory(plan, cfg, true, gexec, 1);
        REQUIRE(est.beam_state_bytes == shared.beam_state_bytes());
        REQUIRE(est.beam_swap_slots_bytes == 2 * shared.beam_state_bytes());

        std::vector<BeamState> states;
        std::vector<FDMTBoxcar> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            states.push_back(shared.create_beam_state(storages[b]));
            solos.emplace_back(plan, cfg, true, gexec, 1);
        }
        std::vector<BeamState*> ptrs;
        for (auto& s : states) {
            ptrs.push_back(&s);
        }

        for (uint32_t blk = 0; blk < 2; ++blk) {
            auto wf = make_noise(kBeams * kNchans * 512, 2300 + blk);
            std::vector<uint8_t> masks(kBeams * kNchans, 1);
            for (SizeType b = 0; b < kBeams; ++b) {
                auto sl = slice_beam(wf, b, kNchans * 512);
                dmt::algorithms::add_frb_track(sl, plan, 5 + (b * 4), 2.8F,
                                               140 + static_cast<int>(b * 15),
                                               4);
                std::copy(sl.begin(), sl.end(),
                          wf.begin() +
                              static_cast<std::ptrdiff_t>(b * kNchans * 512));
                masks[(b * kNchans) + ((blk + b) % kNchans)] = 0;
            }
            if (blk == 0) {
                shared.execute_batch(wf, ptrs, masks);
            } else {
                DevBuf<float> d_in(wf.size());
                d_in.copy_from(wf);
                shared.execute_batch(d_in.cspan(), ptrs, masks);
            }
            for (SizeType b = 0; b < kBeams; ++b) {
                const auto ref = solos[b].execute(
                    slice_beam(wf, b, kNchans * 512),
                    std::span<const uint8_t>(masks.data() + (b * kNchans),
                                             kNchans));
                REQUIRE(states[b].result() != nullptr);
                REQUIRE(same_candidates(states[b].result()->candidates,
                                        ref.candidates));
            }
        }

        // Save pinned-host state from beam 1, restore into kDevice, and drain.
        const auto saved1 = states[1].save();
        auto reloaded1   = shared.load_beam_state(saved1, BeamStorage::kDevice);
        const auto tail  = make_noise(kNchans * 512, 2399);
        const auto got_d = shared.drain(tail, 180, reloaded1);
        const auto ref_d = solos[1].drain(tail, 180);
        REQUIRE(same_candidates(got_d.candidates, ref_d.candidates));
        REQUIRE(reloaded1.ended());
    }

    SECTION("FDMTFFTBoxcar GPU mixed storage + drain") {
        const FDMTPlan plan(1200.0F, 1500.0F, 16, 512, 1e-3F, 32, 0, 1,
                            "valid");
        BoxcarConfig cfg{};
        cfg.max_boxcar    = 16;
        cfg.detect_thresh = 5.5F;

        FDMTFFTBoxcar shared(plan, cfg, true, gexec, 1, true);
        const auto est =
            FDMTFFTBoxcar::estimate_memory(plan, cfg, true, gexec, 1, true);
        REQUIRE(est.beam_state_bytes == shared.beam_state_bytes());
        REQUIRE(est.beam_swap_slots_bytes == 2 * shared.beam_state_bytes());

        std::vector<BeamState> states;
        std::vector<FDMTFFTBoxcar> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            states.push_back(shared.create_beam_state(storages[b]));
            solos.emplace_back(plan, cfg, true, gexec, 1, true);
        }
        std::vector<BeamState*> ptrs;
        for (auto& s : states) {
            ptrs.push_back(&s);
        }
        auto wf = make_noise(kBeams * 16 * 512, 2400);
        for (SizeType b = 0; b < kBeams; ++b) {
            auto sl = slice_beam(wf, b, 16 * 512);
            dmt::algorithms::add_frb_track(sl, plan, 3 + (b * 3), 3.0F, 160, 4);
            std::copy(sl.begin(), sl.end(),
                      wf.begin() + static_cast<std::ptrdiff_t>(b * 16 * 512));
        }
        shared.execute_batch(wf, ptrs);
        for (SizeType b = 0; b < kBeams; ++b) {
            const auto ref = solos[b].execute(slice_beam(wf, b, 16 * 512));
            REQUIRE(states[b].result() != nullptr);
            REQUIRE(same_candidates(states[b].result()->candidates,
                                    ref.candidates));
            const auto gd = shared.drain(states[b]);
            const auto rd = solos[b].drain();
            REQUIRE(same_candidates(gd.candidates, rd.candidates));
        }
    }
}

TEST_CASE("GPU multibeam nbeams=4 parity across SDMT, FDMTFFT, DDMTFFT",
          "[multibeam][gpu]") {
    const auto gexec           = dmt::test::gpu_exec();
    constexpr SizeType kB      = 4;
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;

    // Two blocks through make_eng(kB) equal kB engines of one beam each.
    // out_elems(eng): the outputs per beam of its next call.
    const auto check_vs_solos = [&](const auto& make_eng, SizeType nchans,
                                    const auto& out_elems, uint32_t seed) {
        auto multi = make_eng(kB);
        std::vector<decltype(make_eng(1))> solos;
        for (SizeType b = 0; b < kB; ++b) {
            solos.push_back(make_eng(1));
        }
        for (uint32_t blk = 0; blk < 2; ++blk) {
            const auto wf    = make_noise(kB * nchans * kNsamps, seed + blk);
            const SizeType n = out_elems(multi);
            std::vector<float> got(kB * n, 0.0F);
            multi.execute(wf, got);
            for (SizeType b = 0; b < kB; ++b) {
                std::vector<float> ref(n, 0.0F);
                solos[b].execute(slice_beam(wf, b, nchans * kNsamps), ref);
                REQUIRE(slice_beam(got, b, n) == ref);
            }
        }
    };
    const auto ddmt_elems = [&](const auto& eng) {
        return eng.get_plan().get_dm_arr().size() *
               eng.get_output_nsamps(kNsamps);
    };

    SECTION("SDMT GPU nbeams=4 matches 4 solo engines") {
        const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F);
        check_vs_solos([&](SizeType nb) { return SDMT(plan, gexec, nb); },
                       kNchans, ddmt_elems, 3000);
    }

    SECTION("FDMTFFT GPU nbeams=4 matches 4 solo engines") {
        const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                            "valid");
        check_vs_solos(
            [&](SizeType nb) { return FDMTFFT(plan, true, gexec, nb, true); },
            kNchans, [&](const auto&) { return plan.get_dmt_size(); }, 3100);
    }

    SECTION("DDMTFFT GPU nbeams=4 matches 4 solo engines") {
        const DDMTPlan plan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F);
        check_vs_solos([&](SizeType nb) { return DDMTFFT(plan, gexec, nb); },
                       16, ddmt_elems, 3200);
    }
}

namespace {
__global__ void reg_busy_wait_kernel(uint64_t cycles, volatile uint64_t* sink) {
    const uint64_t t0 = clock64();
    uint64_t acc      = 0;
    while (clock64() - t0 < cycles) {
        acc += 1;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *sink = acc;
    }
}
} // namespace

TEST_CASE("BeamState GPU packed inputs, time-major DDMT, subband FDMTBoxcar, "
          "and execute_tail",
          "[beam_state][gpu][packed]") {
    const auto gexec           = dmt::test::gpu_exec();
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;

    SECTION("4-bit SDMT and 16-bit DDMT packed BeamState parity on GPU") {
        cases::check_packed_ddmt(gexec, 9100);
    }

    SECTION("4-bit FDMT, 4-bit FDMTFFT, and 16-bit FDMTFFT packed BeamState "
            "and execute_tail on GPU") {
        // execute_tail(state) on device spans.
        const auto device_tail = [](const FDMTPlan& plan, auto& fresh,
                                    BeamState& state, auto& solo) {
            const SizeType dsz = plan.get_dmt_size();
            const auto tail    = make_noise(kNchans * kNsamps, 9298);
            DevBuf<float> d_tail(tail.size());
            DevBuf<float> d_out(dsz);
            d_tail.copy_from(tail);
            std::vector<float> ref_t(dsz, 0.0F);
            fresh.execute_tail(d_tail.cspan(), 77, d_out.span(), state);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            solo.execute_tail(tail, 77, ref_t);
            REQUIRE(d_out.copy_to_host() == ref_t);
            REQUIRE(state.ended());
            std::vector<float> got(dsz);
            REQUIRE_THROWS_AS(fresh.execute(tail, got, state),
                              std::logic_error);
        };
        cases::check_packed_fdmt(gexec, 9200, device_tail);
    }

    SECTION("4-bit DDMTFFT packed BeamState parity on GPU") {
        cases::check_packed_ddmt_fft(gexec, 9300);
    }

    SECTION("4-bit FDMTFFTBoxcar packed BeamState parity on GPU") {
        cases::check_packed_fdmt_fft_boxcar(gexec, 9400);
    }

    SECTION("Time-major batches match per-beam calls") {
        cases::check_time_major_batches<cases::HostTimeMajorCalls>(gexec);
        cases::check_time_major_batches<DeviceTimeMajorCalls>(gexec);
    }

    SECTION("FDMTBoxcar subband_depth=2 BeamState parity on GPU") {
        cases::check_subband_boxcar(gexec, 9600);
    }
}

TEST_CASE("BeamState skewed-path GPU parity", "[beam_state][gpu]") {
    const Exec exec = dmt::test::gpu_exec();
    SECTION("FDMT") { dmt::test::beam_state_cases::check_skewed_fdmt(exec); }
    SECTION("FDMTBoxcar") {
        dmt::test::beam_state_cases::check_skewed_boxcar(exec);
    }
}

TEST_CASE("BeamState and streaming regressions (GPU)",
          "[beam_state][regression][gpu]") {
    const auto gexec = dmt::test::gpu_exec();
    const Device dev{gexec.backend, gexec.device};
    namespace test = dmt::test;

    SECTION("DDMT and SDMT 16-bit odd-aligned device input on warm stream") {
        const DDMTPlan plan(1000.0F, 1500.0F, 16, 1e-3F, 60.0F, 5.0F, 0.0F, 16);
        const SizeType ndm    = plan.get_dm_arr().size();
        const SizeType nsamps = 64;
        for (const bool use_sdmt : {false, true}) {
            DDMT cpu_d(plan, Exec::cpu(1));
            SDMT cpu_s(plan, Exec::cpu(1));
            DDMT gpu_d(plan, gexec);
            SDMT gpu_s(plan, gexec);
            for (int blk = 0; blk < 4; ++blk) {
                auto pw = test::random_packed(16, nsamps, 16, 100U + blk);
                std::vector<uint8_t> h_pad(1 + pw.packed.size(), 0xA5U);
                std::copy(pw.packed.begin(), pw.packed.end(),
                          h_pad.begin() + 1);
                DevBuf<uint8_t> d_pad(h_pad.size());
                d_pad.copy_from(h_pad);
                const uint8_t* odd_ptr = d_pad.ptr + 1;
                REQUIRE((reinterpret_cast<std::uintptr_t>(odd_ptr) & 1U) == 1U);
                const SizeType nout = use_sdmt
                                          ? cpu_s.get_output_nsamps(nsamps)
                                          : cpu_d.get_output_nsamps(nsamps);
                std::vector<int32_t> ref(ndm * nout, 0);
                if (use_sdmt) {
                    cpu_s.execute(std::span<const uint8_t>(pw.packed), nsamps,
                                  ref);
                } else {
                    cpu_d.execute(std::span<const uint8_t>(pw.packed), nsamps,
                                  ref);
                }
                DevBuf<int32_t> d_out(std::max<SizeType>(1, ndm * nout));
                DeviceSpan<const uint8_t> din(odd_ptr, pw.packed.size(), dev);
                DeviceSpan<int32_t> dout(d_out.ptr, ndm * nout, dev);
                if (use_sdmt) {
                    gpu_s.execute(din, nsamps, dout);
                } else {
                    gpu_d.execute(din, nsamps, dout);
                }
                REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
                if (nout > 0) {
                    auto got = d_out.copy_to_host();
                    got.resize(ndm * nout);
                    REQUIRE(got == ref);
                }
            }
        }
    }

    SECTION("DDMTFFT zero-output host call from pinned buffer and stream "
            "handoff") {
        const SizeType nchans = 256;
        const SizeType nsamps = 2048;
        const DDMTPlan plan_f(700.0F, 1500.0F, nchans, 1e-4F, 120.0F, 20.0F,
                              0.0F, 32);
        const DDMTPlan plan_u8(700.0F, 1500.0F, nchans, 1e-4F, 120.0F, 20.0F,
                               0.0F, 8);
        const SizeType ndm = plan_f.get_dm_arr().size();
        DevBuf<uint64_t> d_sink(1);
        constexpr uint64_t kDelay = 20'000'000ULL;

        DDMTFFT eng(plan_f, gexec);
        DDMTFFT ref_eng(plan_f, gexec);
        REQUIRE(eng.get_output_nsamps(nsamps) == 0);
        auto b0 = make_noise(nchans * nsamps, 301);
        auto b1 = make_noise(nchans * nsamps, 302);
        auto b2 = make_noise(nchans * nsamps, 303);
        std::vector<float> r0, r1, r2;
        ref_eng.execute(b0, r0);
        r1.resize(ndm * ref_eng.get_output_nsamps(nsamps));
        ref_eng.execute(b1, r1);
        r2.resize(ndm * ref_eng.get_output_nsamps(nsamps));
        ref_eng.execute(b2, r2);

        float* pin = nullptr;
        REQUIRE(cudaHostAlloc(&pin, b0.size() * sizeof(float),
                              cudaHostAllocDefault) == cudaSuccess);
        for (int rep = 0; rep < 5; ++rep) {
            eng.reset_history();
            std::memcpy(pin, b0.data(), b0.size() * sizeof(float));
            reg_busy_wait_kernel<<<1, 1, 0, nullptr>>>(kDelay, d_sink.ptr);
            std::vector<float> o0;
            eng.execute(std::span<const float>(pin, b0.size()), o0);
            std::fill(pin, pin + b0.size(), 9999.0F);
            std::vector<float> o1(ndm * eng.get_output_nsamps(nsamps));
            eng.execute(b1, o1);
            std::vector<float> o2(ndm * eng.get_output_nsamps(nsamps));
            eng.execute(b2, o2);
            REQUIRE(o1 == r1);
            REQUIRE(o2 == r2);
        }
        (void)cudaFreeHost(pin);

        // Zero-output packed host call -> non-blocking device call
        DDMTFFT eng8(plan_u8, gexec);
        DDMTFFT ref8(plan_u8, gexec);
        auto p0 = test::random_packed(nchans, nsamps, 8, 311).packed;
        auto p1 = test::random_packed(nchans, nsamps * 4, 8, 312).packed;
        std::vector<float> r8_0, r8_1;
        ref8.execute(std::span<const uint8_t>(p0), nsamps, r8_0);
        r8_1.resize(ndm * ref8.get_output_nsamps(nsamps * 4));
        ref8.execute(std::span<const uint8_t>(p1), nsamps * 4, r8_1);
        DevBuf<uint8_t> d_p1(p1.size());
        d_p1.copy_from(p1);
        DevBuf<float> d_o1(r8_1.size());
        const test::NonBlockingStream nbs;
        reg_busy_wait_kernel<<<1, 1, 0, nullptr>>>(kDelay, d_sink.ptr);
        std::vector<float> tmp8;
        eng8.execute(std::span<const uint8_t>(p0), nsamps, tmp8);
        eng8.execute(d_p1.cspan(), nsamps * 4, d_o1.span(), nbs.stream());
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        REQUIRE(d_o1.copy_to_host() == r8_1);
    }

    SECTION("BeamState two non-blocking streams + save/reset/load sync across "
            "engines") {
        DevBuf<uint64_t> d_sink(1);
        constexpr uint64_t kDelay = 25'000'000ULL;
        const test::NonBlockingStream s1;
        const test::NonBlockingStream s2;

        const FDMTPlan fplan(1000.0F, 1500.0F, 256, 8192, 1e-3F, 512, 0, 1,
                             "valid");
        constexpr int kBlks = 4;

        // Two states of one engine on two streams, then save(),
        // reset_history() and load_beam_state() right after an asynchronous
        // call. out_elems(eng, state...): the outputs of the next call.
        // head_wait delays s1 before the first call.
        const auto test_two_streams = [&](const auto& make_eng,
                                          SizeType in_elems,
                                          const auto& out_elems, uint32_t seed,
                                          bool head_wait) {
            auto shared = make_eng();
            auto soloA  = make_eng();
            auto soloB  = make_eng();
            auto stA    = shared.create_beam_state(BeamStorage::kDevice);
            auto stB    = shared.create_beam_state(BeamStorage::kDevice);

            std::vector<std::unique_ptr<DevBuf<float>>> inA, inB, outA, outB;
            std::vector<std::vector<float>> refA, refB;
            for (int i = 0; i < kBlks; ++i) {
                auto hA = make_noise(in_elems, seed + (2 * i));
                auto hB = make_noise(in_elems, seed + (2 * i) + 1);
                inA.push_back(std::make_unique<DevBuf<float>>(hA.size()));
                inB.push_back(std::make_unique<DevBuf<float>>(hB.size()));
                inA.back()->copy_from(hA);
                inB.back()->copy_from(hB);
                std::vector<float> rA(out_elems(soloA)), rB(out_elems(soloB));
                outA.push_back(std::make_unique<DevBuf<float>>(
                    std::max<SizeType>(1, rA.size())));
                outB.push_back(std::make_unique<DevBuf<float>>(
                    std::max<SizeType>(1, rB.size())));
                soloA.execute(hA, rA);
                soloB.execute(hB, rB);
                refA.push_back(std::move(rA));
                refB.push_back(std::move(rB));
            }
            const auto launch = [&](const DevBuf<float>& in,
                                    const DevBuf<float>& out, BeamState& state,
                                    const test::NonBlockingStream& s) {
                shared.execute(
                    in.cspan(),
                    DeviceSpan<float>(out.ptr, out_elems(shared, state), dev),
                    state, s.stream());
            };
            const auto matches = [](const DevBuf<float>& out,
                                    const std::vector<float>& ref) {
                auto got = out.copy_to_host();
                got.resize(ref.size());
                return got == ref;
            };
            const auto busy_wait = [&] {
                reg_busy_wait_kernel<<<1, 1, 0, s1.s>>>(kDelay, d_sink.ptr);
            };

            // Without a head wait s1 and s2 start together, so that the
            // streams overlap in the engine's shared workspace and history
            // buffers.
            if (head_wait) {
                busy_wait();
            }
            for (int i = 0; i < kBlks; ++i) {
                launch(*inA[i], *outA[i], stA, s1);
                launch(*inB[i], *outB[i], stB, s2);
            }
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            for (int i = 0; i < kBlks; ++i) {
                const bool eqA = matches(*outA[i], refA[i]);
                const bool eqB = matches(*outB[i], refB[i]);
                REQUIRE(eqA);
                REQUIRE(eqB);
            }

            // save() immediately after async device call on non-blocking stream
            auto st_ref = shared.create_beam_state(BeamStorage::kDevice);
            launch(*inA[0], *outA[0], st_ref, s1);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            const auto ref_blob = st_ref.save();

            auto st_live = shared.create_beam_state(BeamStorage::kDevice);
            busy_wait();
            launch(*inA[0], *outA[0], st_live, s1);
            const auto live_blob = st_live.save();
            REQUIRE(live_blob == ref_blob);

            // reset_history(state) immediately after async device call on s1
            auto st_zero = shared.create_beam_state(BeamStorage::kDevice);
            const auto zero_blob = st_zero.save();
            auto st_rst = shared.create_beam_state(BeamStorage::kDevice);
            busy_wait();
            launch(*inA[0], *outA[0], st_rst, s1);
            shared.reset_history(st_rst);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            REQUIRE(st_rst.save() == zero_blob);

            // load_beam_state() immediately after async device call on s1
            auto st_bg = shared.create_beam_state(BeamStorage::kDevice);
            busy_wait();
            launch(*inA[0], *outA[0], st_bg, s1);
            auto st_loaded =
                shared.load_beam_state(ref_blob, BeamStorage::kDevice);
            launch(*inA[1], *outA[1], st_loaded, s2);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            const bool eq0 = matches(*outA[0], refA[0]);
            const bool eq1 = matches(*outA[1], refA[1]);
            REQUIRE(eq0);
            REQUIRE(eq1);
        };
        const auto fdmt_elems = [&](const auto&...) {
            return fplan.get_dmt_size();
        };

        SECTION("FDMT") {
            test_two_streams([&] { return FDMT(fplan, true, gexec, 1); },
                             256 * 8192, fdmt_elems, 4000, false);
        }
        SECTION("FDMTFFT") {
            test_two_streams(
                [&] { return FDMTFFT(fplan, true, gexec, 1, true); },
                256 * 8192, fdmt_elems, 4100, false);
        }

        SECTION("DDMTFFT") {
            // Its calls are short: only the wait keeps s1 busy as s2 starts.
            const DDMTPlan dplan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F);
            const SizeType ndm    = dplan.get_dm_arr().size();
            const SizeType nsamps = 256;
            test_two_streams(
                [&] { return DDMTFFT(dplan, gexec, 1); }, 16 * nsamps,
                [&](const auto& eng, const auto&... state) {
                    return ndm * eng.get_output_nsamps(state..., nsamps);
                },
                4200, true);
        }

        SECTION("FDMTBoxcar") {
            const FDMTPlan bplan(1200.0F, 1500.0F, 32, 512, 1e-3F, 64, 0, 1,
                                 "valid");
            BoxcarConfig bcfg{};
            bcfg.max_boxcar    = 16;
            bcfg.wtsp          = 1.5F;
            bcfg.detect_thresh = 5.0F;
            auto make_burst    = [&](uint32_t seed, SizeType dm, int pos) {
                auto wf = make_noise(32 * 512, seed);
                dmt::algorithms::add_frb_track(wf, bplan, dm, 3.0F, pos, 4);
                return wf;
            };
            const auto h0 = make_burst(4300, 10, 508);
            const auto h1 = make_burst(4301, 10, 200);
            const auto h2 = make_burst(4302, 22, 160);
            DevBuf<float> d0(h0.size()), d1(h1.size()), d2(h2.size());
            d0.copy_from(h0);
            d1.copy_from(h1);
            d2.copy_from(h2);

            auto copy_cands = [](dmt::CandidateResultView v) {
                return std::vector<RawCandidate>(v.candidates.begin(),
                                                 v.candidates.end());
            };

            // Async legacy two-stream ordering (s1 delayed -> s2 must wait)
            FDMTBoxcar async_eng(bplan, bcfg, true, gexec, 1);
            FDMTBoxcar async_ref(bplan, bcfg, true, gexec, 1);
            const auto ref_b0 = copy_cands(async_ref.execute(h0));
            const auto ref_b1 = copy_cands(async_ref.execute(h1));
            const auto ref_fl = copy_cands(async_ref.flush());
            REQUIRE(!ref_b0.empty());
            REQUIRE(!ref_b1.empty());

            reg_busy_wait_kernel<<<1, 1, 0, s1.s>>>(kDelay, d_sink.ptr);
            static_cast<void>(async_eng.execute(d0.cspan(), s1.stream()));
            static_cast<void>(async_eng.execute(d1.cspan(), s2.stream()));
            const auto got_b1 = copy_cands(async_eng.copy_result(s2.stream()));
            const auto got_fl = copy_cands(async_eng.flush());
            REQUIRE(same_candidates(got_b1, ref_b1));
            REQUIRE(same_candidates(got_fl, ref_fl));

            // BeamState two-stream + save/reset/load sync
            FDMTBoxcar shared(bplan, bcfg, true, gexec, 1);
            FDMTBoxcar soloA(bplan, bcfg, true, gexec, 1);
            FDMTBoxcar soloB(bplan, bcfg, true, gexec, 1);
            auto stA = shared.create_beam_state(BeamStorage::kDevice);
            auto stB = shared.create_beam_state(BeamStorage::kDevice);

            const auto rA0 = copy_cands(soloA.execute(h0));
            const auto rA1 = copy_cands(soloA.execute(h1));
            const auto rB0 = copy_cands(soloB.execute(h2));
            const auto rB1 = copy_cands(soloB.execute(h0));
            REQUIRE(same_candidates(
                shared.execute(d0.cspan(), stA, {}, s1.stream()).candidates,
                rA0));
            REQUIRE(same_candidates(
                shared.execute(d2.cspan(), stB, {}, s2.stream()).candidates,
                rB0));
            const auto blobA = stA.save();
            REQUIRE(same_candidates(
                shared.execute(d1.cspan(), stA, {}, s1.stream()).candidates,
                rA1));
            REQUIRE(same_candidates(
                shared.execute(d0.cspan(), stB, {}, s2.stream()).candidates,
                rB1));

            const auto zero_blob =
                shared.create_beam_state(BeamStorage::kDevice).save();
            auto st_rst = shared.create_beam_state(BeamStorage::kDevice);
            static_cast<void>(
                shared.execute(d0.cspan(), st_rst, {}, s1.stream()));
            shared.reset_history(st_rst);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            REQUIRE(st_rst.save() == zero_blob);

            auto st_loaded =
                shared.load_beam_state(blobA, BeamStorage::kDevice);
            REQUIRE(same_candidates(
                shared.execute(d1.cspan(), st_loaded, {}, s2.stream())
                    .candidates,
                rA1));
        }
    }

    SECTION("GPU FDMTBoxcar packed 4/8-bit BeamState unmasked->masked and "
            "reload") {
        cases::check_mask_change(
            gexec, 6200, {BeamStorage::kDevice, BeamStorage::kPinnedHost});
    }

    SECTION("GPU FDMT mixed-width narrowing matches float reference") {
        cases::check_mixed_width_narrowing(gexec);
    }

    SECTION("GPU FDMT BeamState preserves width record across beams and "
            "save/load") {
        cases::check_width_record(gexec, BeamStorage::kDevice, {13, 23});
    }

    SECTION("GPU BeamState, history, stepper, and DDMT checks") {

        // GPU FDMTBoxcar and FDMTFFTBoxcar layout_id rejects ctor mask and DM
        // grid mismatches
        {
            const FDMTPlan p1(1200.0F, 1500.0F, 32, 256, 1e-3F, 32, 0, 1,
                              "valid");
            const FDMTPlan p_dm(1200.0F, 1500.0F, 32, 256, 1e-3F, 40, 0, 1,
                                "valid");
            BoxcarConfig bcfg{};
            bcfg.max_boxcar    = 16;
            bcfg.detect_thresh = 6.0F;
            std::vector<uint8_t> kill(32, 1);
            kill[5] = 0;

            FDMTBoxcar b_base(p1, bcfg, true, gexec, 1);
            const auto b_blob =
                b_base.create_beam_state(BeamStorage::kDevice).save();
            FDMTBoxcar b_mask(p1, bcfg, true, gexec, 1,
                              dmt::algorithms::kFDMTAutoFuse, 0,
                              dmt::algorithms::kFDMTDefaultMaxMemory, kill);
            FDMTBoxcar b_dm(p_dm, bcfg, true, gexec, 1);
            REQUIRE_THROWS_AS(
                b_mask.load_beam_state(b_blob, BeamStorage::kDevice),
                std::invalid_argument);
            REQUIRE_THROWS_AS(
                b_dm.load_beam_state(b_blob, BeamStorage::kDevice),
                std::invalid_argument);

            FDMTFFTBoxcar f_base(p1, bcfg, true, gexec, 1);
            const auto f_blob =
                f_base.create_beam_state(BeamStorage::kDevice).save();
            FDMTFFTBoxcar f_mask(p1, bcfg, true, gexec, 1, true,
                                 dmt::algorithms::kFDMTDefaultMaxMemory, kill);
            FDMTFFTBoxcar f_dm(p_dm, bcfg, true, gexec, 1);
            REQUIRE_THROWS_AS(
                f_mask.load_beam_state(f_blob, BeamStorage::kDevice),
                std::invalid_argument);
            REQUIRE_THROWS_AS(
                f_dm.load_beam_state(f_blob, BeamStorage::kDevice),
                std::invalid_argument);
        }

        // GPU FDMT fuse_levels 0/2/3 distinct layout_id
        {
            const FDMTPlan plan(1000.0F, 1500.0F, 32, 1024, 1e-3F, 64, 0, 1,
                                "valid");
            FDMT e0(plan, true, gexec, 1, 0);
            FDMT e2(plan, true, gexec, 1, 2);
            FDMT e3(plan, true, gexec, 1, 3);
            auto s0 = e0.create_beam_state(BeamStorage::kDevice);
            auto s2 = e2.create_beam_state(BeamStorage::kDevice);
            auto s3 = e3.create_beam_state(BeamStorage::kDevice);
            REQUIRE(s0.layout_id() != s2.layout_id());
            REQUIRE(s2.layout_id() != s3.layout_id());
            REQUIRE_THROWS_AS(
                e0.load_beam_state(s2.save(), BeamStorage::kDevice),
                std::invalid_argument);
        }

        // FDMTFFT GPU->CPU BeamState rotation + reserved header words[6..9]
        {
            const FDMTPlan plan(1000.0F, 1500.0F, 16, 512, 1e-3F, 1200, 0, 1,
                                "valid");
            FDMTFFT gpu(plan, true, gexec, 1, true);
            FDMTFFT cpu(plan, true, Exec::cpu(1), 1, true);
            const SizeType dsz = plan.get_dmt_size();
            auto st_g          = gpu.create_beam_state(BeamStorage::kDevice);
            std::vector<float> o_g(dsz), o_c(dsz);
            for (int b = 0; b < 3; ++b) {
                auto wf = make_noise(16 * 512, 10010 + b);
                gpu.execute(wf, o_g, st_g);
            }
            const auto blob = st_g.save();
            auto st_c       = cpu.load_beam_state(blob, BeamStorage::kHost);
            auto wf_next    = make_noise(16 * 512, 10099);
            gpu.execute(wf_next, o_g, st_g);
            cpu.execute(wf_next, o_c, st_c);
            for (SizeType i = 0; i < dsz; ++i) {
                REQUIRE(std::abs(o_g[i] - o_c[i]) < 1e-2F);
            }

            // GPU save_history / load_history reserved header check
            gpu.reset_history();
            gpu.execute(wf_next, o_g);
            std::vector<float> h(gpu.history_state_size());
            gpu.save_history(h);
            for (SizeType k = 6; k <= 9; ++k) {
                REQUIRE(h[k] == 0.0F);
            }
            auto bad = h;
            bad[6]   = 1.0F;
            REQUIRE_THROWS_AS(gpu.load_history(bad), std::invalid_argument);
        }

        // GPU FDMT host stepper tail preservation & multi-beam budget
        {
            const FDMTPlan plan(1000.0F, 1500.0F, 32, 256, 1e-3F, 32, 0, 1,
                                "valid");
            const SizeType dsz = plan.get_dmt_size();
            FDMT eng(plan, true, gexec, 1, dmt::algorithms::kFDMTAutoFuse, true,
                     256);
            auto wf = make_noise(32 * 256, 11001);
            std::vector<float> dmt(dsz + 256, 7.0F);
            eng.reset(wf, dmt);
            eng.finalize();
            for (SizeType i = dsz; i < dsz + 256; ++i) {
                REQUIRE(dmt[i] == 7.0F);
            }

            cases::check_multibeam_stepper_budget(gexec, 12001);
        }

        // GPU DDMT/SDMT estimate_minimum_memory & staging outside budget
        {
            const DDMTPlan plan(1000.0F, 1500.0F, 128, 1e-3F, 100.0F, 5.0F,
                                0.0F, 8);
            const SizeType nsamps = 8192;
            const auto min_d =
                DDMT::estimate_minimum_memory(plan, nsamps, gexec, 4);
            const auto min_s =
                SDMT::estimate_minimum_memory(plan, nsamps, gexec, 4);
            REQUIRE(!min_d.selected_path.empty());
            REQUIRE(!min_s.selected_path.empty());
            REQUIRE_NOTHROW(DDMT::estimate_memory(plan, nsamps, gexec, 4, 0,
                                                  min_d.usage.total()));
            REQUIRE_THROWS_AS(DDMT(plan, gexec, 4, min_d.usage.total() - 1),
                              dmt::MemoryBudgetError);

            const SizeType budget = min_d.usage.total() + (SizeType{32} << 20);
            DDMT eng(plan, gexec, 4, budget);
            auto pw = test::random_packed(4 * 128, nsamps, 8, 13001).packed;
            DevBuf<uint8_t> d_in(pw.size());
            d_in.copy_from(pw);
            const SizeType ndm = plan.get_dm_arr().size();
            std::vector<int32_t> h_out(4 * ndm * nsamps);
            DevBuf<int32_t> d_out(4 * ndm * nsamps);

            const SizeType n1 = eng.get_output_nsamps(nsamps);
            eng.execute_time_major(
                d_in.cspan(), nsamps,
                DeviceSpan<int32_t>(d_out.ptr, 4 * ndm * n1, dev));
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            REQUIRE(eng.get_memory_usage().total() <= budget);

            const SizeType n2 = eng.get_output_nsamps(nsamps);
            eng.execute(std::span<const uint8_t>(pw), nsamps,
                        std::span<int32_t>(h_out.data(), 4 * ndm * n2));
            REQUIRE(eng.get_memory_usage().total() <= budget);

            const SizeType n3 = eng.get_output_nsamps(nsamps);
            eng.execute_time_major(
                std::span<const uint8_t>(pw), nsamps,
                std::span<int32_t>(h_out.data(), 4 * ndm * n3));
            REQUIRE(eng.get_memory_usage().total() <= budget);
        }

        // GPU CohFDMT & CohFDMTBoxcar explicit block_nsamps + auto nbin
        cases::check_coherent_minimum_memory(gexec);
    }
}
