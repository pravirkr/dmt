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
    if (!dmt::test::gpu_device_available()) {
        SKIP("no GPU device");
    }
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
    if (!dmt::test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto gexec           = dmt::test::gpu_exec();
    constexpr SizeType kB      = 4;
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;

    SECTION("SDMT GPU nbeams=4 matches 4 solo engines") {
        const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F);
        const SizeType ndm = plan.get_container().dm_arr.size();
        SDMT multi(plan, gexec, kB);
        std::vector<SDMT> solos;
        for (SizeType b = 0; b < kB; ++b) {
            solos.emplace_back(plan, gexec, 1);
        }
        for (uint32_t blk = 0; blk < 2; ++blk) {
            const auto wf   = make_noise(kB * kNchans * kNsamps, 3000 + blk);
            const auto nout = multi.get_output_nsamps(kNsamps);
            std::vector<float> got(kB * ndm * nout, 0.0F);
            multi.execute(wf, got);
            for (SizeType b = 0; b < kB; ++b) {
                std::vector<float> ref(ndm * nout, 0.0F);
                solos[b].execute(slice_beam(wf, b, kNchans * kNsamps), ref);
                REQUIRE(slice_beam(got, b, ndm * nout) == ref);
            }
        }
    }

    SECTION("FDMTFFT GPU nbeams=4 matches 4 solo engines") {
        const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                            "valid");
        const SizeType dmt_sz = plan.get_dmt_size();
        FDMTFFT multi(plan, true, gexec, kB, true);
        std::vector<FDMTFFT> solos;
        for (SizeType b = 0; b < kB; ++b) {
            solos.emplace_back(plan, true, gexec, 1, true);
        }
        for (uint32_t blk = 0; blk < 2; ++blk) {
            const auto wf = make_noise(kB * kNchans * kNsamps, 3100 + blk);
            std::vector<float> got(kB * dmt_sz, 0.0F);
            multi.execute(wf, got);
            for (SizeType b = 0; b < kB; ++b) {
                std::vector<float> ref(dmt_sz, 0.0F);
                solos[b].execute(slice_beam(wf, b, kNchans * kNsamps), ref);
                REQUIRE(slice_beam(got, b, dmt_sz) == ref);
            }
        }
    }

    SECTION("DDMTFFT GPU nbeams=4 matches 4 solo engines") {
        const DDMTPlan plan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F);
        const SizeType ndm = plan.get_container().dm_arr.size();
        DDMTFFT multi(plan, gexec, kB);
        std::vector<DDMTFFT> solos;
        for (SizeType b = 0; b < kB; ++b) {
            solos.emplace_back(plan, gexec, 1);
        }
        for (uint32_t blk = 0; blk < 2; ++blk) {
            const auto wf   = make_noise(kB * 16 * kNsamps, 3200 + blk);
            const auto nout = multi.get_output_nsamps(kNsamps);
            std::vector<float> got(kB * ndm * nout, 0.0F);
            multi.execute(wf, got);
            for (SizeType b = 0; b < kB; ++b) {
                std::vector<float> ref(ndm * nout, 0.0F);
                solos[b].execute(slice_beam(wf, b, 16 * kNsamps), ref);
                REQUIRE(slice_beam(got, b, ndm * nout) == ref);
            }
        }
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
    if (!dmt::test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto gexec           = dmt::test::gpu_exec();
    namespace test             = dmt::test;
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;
    constexpr SizeType kBeams  = 3;

    auto pack_batches = [](SizeType nbeams, SizeType nchans, SizeType nsamps,
                           SizeType nbits, uint32_t seed) {
        std::vector<std::vector<uint8_t>> per_beam(nbeams);
        std::vector<uint8_t> flat;
        for (SizeType b = 0; b < nbeams; ++b) {
            per_beam[b] =
                test::random_packed(nchans, nsamps, nbits, seed + b).packed;
            flat.insert(flat.end(), per_beam[b].begin(), per_beam[b].end());
        }
        return std::pair{std::move(per_beam), std::move(flat)};
    };

    SECTION("4-bit SDMT and 16-bit DDMT packed BeamState parity on GPU") {
        auto run_ddmt_packed = [&](auto make_eng, SizeType nbits) {
            const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F,
                                0.0F, nbits);
            const SizeType ndm = plan.get_dm_arr().size();
            auto shared        = make_eng(plan);
            auto states        = shared.create_beam_states(kBeams);
            std::vector<decltype(make_eng(plan))> solos;
            for (SizeType b = 0; b < kBeams; ++b) {
                solos.push_back(make_eng(plan));
            }
            std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
            for (uint32_t blk = 0; blk < 2; ++blk) {
                auto [per_beam, flat] = pack_batches(kBeams, kNchans, kNsamps,
                                                     nbits, 9100 + (blk * 10));
                const SizeType nout =
                    shared.get_output_nsamps(states[0], kNsamps);
                std::vector<int32_t> got(kBeams * ndm * nout, 0);
                shared.execute_batch(std::span<const uint8_t>(flat), kNsamps,
                                     got, ptrs);
                for (SizeType b = 0; b < kBeams; ++b) {
                    std::vector<int32_t> ref(ndm * nout, 0);
                    solos[b].execute(std::span<const uint8_t>(per_beam[b]),
                                     kNsamps, ref);
                    REQUIRE(slice_beam(got, b, ndm * nout) == ref);
                }
            }
            const auto blob = states[1].save();
            auto fresh      = make_eng(plan);
            auto st1        = fresh.load_beam_state(blob);
            auto next =
                test::random_packed(kNchans, kNsamps, nbits, 9199).packed;
            const SizeType nout = fresh.get_output_nsamps(st1, kNsamps);
            std::vector<int32_t> got(ndm * nout, 0), ref(ndm * nout, 0);
            fresh.execute(std::span<const uint8_t>(next), kNsamps, got, st1);
            solos[1].execute(std::span<const uint8_t>(next), kNsamps, ref);
            REQUIRE(got == ref);
        };
        run_ddmt_packed([&](const DDMTPlan& p) { return SDMT(p, gexec, 1); },
                        4);
        run_ddmt_packed([&](const DDMTPlan& p) { return DDMT(p, gexec, 1); },
                        16);
    }

    SECTION("4-bit FDMT, 4-bit FDMTFFT, and 16-bit FDMTFFT packed BeamState "
            "and execute_tail on GPU") {
        const FDMTPlan plan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64, 0, 1,
                            "valid");
        const SizeType dsz   = plan.get_dmt_size();
        auto run_fdmt_packed = [&](auto make_eng, SizeType nbits) {
            auto shared = make_eng();
            auto states = shared.create_beam_states(kBeams);
            std::vector<decltype(make_eng())> solos;
            for (SizeType b = 0; b < kBeams; ++b) {
                solos.push_back(make_eng());
            }
            std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
            for (uint32_t blk = 0; blk < 2; ++blk) {
                auto [per_beam, flat] = pack_batches(kBeams, kNchans, kNsamps,
                                                     nbits, 9200 + (blk * 10));
                std::vector<float> got(kBeams * dsz, 0.0F);
                shared.execute_batch(std::span<const uint8_t>(flat), nbits, got,
                                     ptrs);
                for (SizeType b = 0; b < kBeams; ++b) {
                    std::vector<float> ref(dsz, 0.0F);
                    solos[b].execute(std::span<const uint8_t>(per_beam[b]),
                                     nbits, ref);
                    REQUIRE(slice_beam(got, b, dsz) == ref);
                }
            }
            const auto blob = states[2].save();
            auto fresh      = make_eng();
            auto st2        = fresh.load_beam_state(blob);
            auto next =
                test::random_packed(kNchans, kNsamps, nbits, 9299).packed;
            std::vector<float> got(dsz, 0.0F), ref(dsz, 0.0F);
            fresh.execute(std::span<const uint8_t>(next), nbits, got, st2);
            solos[2].execute(std::span<const uint8_t>(next), nbits, ref);
            REQUIRE(got == ref);

            // GPU execute_tail(state) on device spans.
            const auto tail = make_noise(kNchans * kNsamps, 9298);
            DevBuf<float> d_tail(tail.size());
            DevBuf<float> d_out(dsz);
            d_tail.copy_from(tail);
            std::vector<float> ref_t(dsz, 0.0F);
            fresh.execute_tail(d_tail.cspan(), 77, d_out.span(), st2);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            solos[2].execute_tail(tail, 77, ref_t);
            REQUIRE(d_out.copy_to_host() == ref_t);
            REQUIRE(st2.ended());
            REQUIRE_THROWS_AS(fresh.execute(tail, got, st2), std::logic_error);
        };
        run_fdmt_packed([&] { return FDMT(plan, true, gexec, 1); }, 4);
        run_fdmt_packed([&] { return FDMTFFT(plan, true, gexec, 1, true); }, 4);
        run_fdmt_packed([&] { return FDMTFFT(plan, true, gexec, 1, true); },
                        16);
    }

    SECTION("4-bit DDMTFFT packed BeamState parity on GPU") {
        const DDMTPlan plan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F, 0.0F, 4);
        const SizeType ndm = plan.get_dm_arr().size();
        DDMTFFT shared(plan, gexec, 1);
        auto states = shared.create_beam_states(kBeams);
        std::vector<DDMTFFT> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.emplace_back(plan, gexec, 1);
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        for (uint32_t blk = 0; blk < 2; ++blk) {
            auto [per_beam, flat] =
                pack_batches(kBeams, 16, kNsamps, 4, 9300 + (blk * 10));
            const SizeType nout = shared.get_output_nsamps(states[0], kNsamps);
            std::vector<float> got(kBeams * ndm * nout, 0.0F);
            shared.execute_batch(std::span<const uint8_t>(flat), kNsamps, got,
                                 ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                std::vector<float> ref(ndm * nout, 0.0F);
                solos[b].execute(std::span<const uint8_t>(per_beam[b]), kNsamps,
                                 ref);
                REQUIRE(slice_beam(got, b, ndm * nout) == ref);
            }
        }
        const auto blob = states[0].save();
        DDMTFFT fresh(plan, gexec, 1);
        auto st0            = fresh.load_beam_state(blob);
        auto next           = test::random_packed(16, kNsamps, 4, 9399).packed;
        const SizeType nout = fresh.get_output_nsamps(st0, kNsamps);
        std::vector<float> got(ndm * nout, 0.0F), ref(ndm * nout, 0.0F);
        fresh.execute(std::span<const uint8_t>(next), kNsamps, got, st0);
        solos[0].execute(std::span<const uint8_t>(next), kNsamps, ref);
        REQUIRE(got == ref);
    }

    SECTION("4-bit FDMTFFTBoxcar packed BeamState parity on GPU") {
        const FDMTPlan plan(1200.0F, 1500.0F, 16, 512, 1e-3F, 32, 0, 1,
                            "valid");
        BoxcarConfig cfg{};
        cfg.max_boxcar    = 16;
        cfg.detect_thresh = 5.0F;
        cfg.input_nbits   = 4;
        cfg.input_mean    = 7.0F;
        cfg.noise_sigma   = 2.0F;
        FDMTFFTBoxcar shared(plan, cfg, true, gexec, 1, true);
        auto states = shared.create_beam_states(kBeams);
        std::vector<FDMTFFTBoxcar> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.emplace_back(plan, cfg, true, gexec, 1, true);
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        auto make_burst_packed = [&](uint32_t seed, SizeType dm) {
            auto wf = make_noise(16 * 512, seed);
            for (float& v : wf) {
                v *= cfg.noise_sigma;
            }
            dmt::algorithms::add_frb_track(wf, plan, dm, 3.0F * cfg.noise_sigma,
                                           180, 4);
            std::vector<uint32_t> codes(wf.size());
            for (SizeType i = 0; i < wf.size(); ++i) {
                codes[i] = static_cast<uint32_t>(std::clamp(
                    std::round(cfg.input_mean + wf[i]), 0.0F, 15.0F));
            }
            return test::pack_rows(codes, 16, 512, 4);
        };
        for (uint32_t blk = 0; blk < 2; ++blk) {
            std::vector<std::vector<uint8_t>> per_beam(kBeams);
            std::vector<uint8_t> flat;
            for (SizeType b = 0; b < kBeams; ++b) {
                per_beam[b] =
                    make_burst_packed(9400 + (blk * 10) + b, 4 + (b * 4));
                flat.insert(flat.end(), per_beam[b].begin(), per_beam[b].end());
            }
            shared.execute_batch(std::span<const uint8_t>(flat), ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                const auto ref =
                    solos[b].execute(std::span<const uint8_t>(per_beam[b]));
                REQUIRE(!ref.candidates.empty());
                REQUIRE(same_candidates(states[b].result()->candidates,
                                        ref.candidates));
            }
        }
        const auto blob = states[1].save();
        FDMTFFTBoxcar fresh(plan, cfg, true, gexec, 1, true);
        auto st1       = fresh.load_beam_state(blob);
        const auto nxt = make_burst_packed(9499, 8);
        const auto g1  = fresh.execute(std::span<const uint8_t>(nxt), st1);
        const auto r1  = solos[1].execute(std::span<const uint8_t>(nxt));
        REQUIRE(same_candidates(g1.candidates, r1.candidates));
        REQUIRE(same_candidates(fresh.drain(st1).candidates,
                                solos[1].drain().candidates));
    }

    SECTION("Time-major batches match per-beam calls") {
        const auto run = [&]<typename Calls>() {
            const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F,
                                0.0F, 8);
            const DDMTPlan plan4(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F, 0.0F,
                                 4);
            const FDMTPlan fplan(1200.0F, 1500.0F, kNchans, kNsamps, 1e-3F, 64,
                                 0, 1, "valid");
            const auto ddmt_elems = [&](const auto& eng, const BeamState& st) {
                return eng.get_plan().get_dm_arr().size() *
                       eng.get_output_nsamps(st, kNsamps);
            };
            using test::beam_state_cases::check_time_major_batch;
            check_time_major_batch<int32_t, Calls>(
                [&] { return DDMT(plan, gexec, 1); }, ddmt_elems, kNchans,
                kNsamps, 8, kNsamps);
            check_time_major_batch<int32_t, Calls>(
                [&] { return SDMT(plan, gexec, 1); }, ddmt_elems, kNchans,
                kNsamps, 8, kNsamps);
            check_time_major_batch<float, Calls>(
                [&] { return DDMTFFT(plan4, gexec, 1); }, ddmt_elems, 16,
                kNsamps, 4, kNsamps);
            for (const SizeType nbits : {SizeType{4}, SizeType{16}}) {
                check_time_major_batch<float, Calls>(
                    [&] { return FDMTFFT(fplan, true, gexec, 1, true); },
                    [&](const auto&, const auto&) {
                        return fplan.get_dmt_size();
                    },
                    kNchans, kNsamps, nbits, nbits);
            }
        };
        run.template operator()<test::beam_state_cases::HostTimeMajorCalls>();
        run.template operator()<DeviceTimeMajorCalls>();
    }

    SECTION("FDMTBoxcar subband_depth=2 BeamState parity on GPU") {
        const FDMTPlan plan(1200.0F, 1500.0F, kNchans, 512, 1e-3F, 64, 0, 1,
                            "valid", 2);
        BoxcarConfig cfg{};
        cfg.max_boxcar    = 16;
        cfg.detect_thresh = 5.5F;
        FDMTBoxcar shared(plan, cfg, true, gexec, 1);
        auto states = shared.create_beam_states(kBeams);
        std::vector<FDMTBoxcar> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            solos.emplace_back(plan, cfg, true, gexec, 1);
        }
        std::vector<BeamState*> ptrs{&states[0], &states[1], &states[2]};
        for (uint32_t blk = 0; blk < 2; ++blk) {
            auto wf = make_noise(kBeams * kNchans * 512, 9600 + blk);
            for (SizeType b = 0; b < kBeams; ++b) {
                auto sl = slice_beam(wf, b, kNchans * 512);
                dmt::algorithms::add_frb_track(sl, plan, 6 + (b * 5), 3.0F, 160,
                                               4);
                std::copy(sl.begin(), sl.end(),
                          wf.begin() +
                              static_cast<std::ptrdiff_t>(b * kNchans * 512));
            }
            shared.execute_batch(wf, ptrs);
            for (SizeType b = 0; b < kBeams; ++b) {
                const auto ref =
                    solos[b].execute(slice_beam(wf, b, kNchans * 512));
                REQUIRE(!ref.candidates.empty());
                REQUIRE(same_candidates(states[b].result()->candidates,
                                        ref.candidates));
            }
        }
        const auto blob = states[1].save();
        FDMTBoxcar fresh(plan, cfg, true, gexec, 1);
        auto st1       = fresh.load_beam_state(blob);
        const auto nxt = make_noise(kNchans * 512, 9699);
        const auto g1  = fresh.execute(nxt, st1);
        const auto r1  = solos[1].execute(nxt);
        REQUIRE(same_candidates(g1.candidates, r1.candidates));
        REQUIRE(same_candidates(fresh.drain(st1).candidates,
                                solos[1].drain().candidates));
    }
}

TEST_CASE("BeamState skewed-path GPU parity", "[beam_state][gpu]") {
    if (!dmt::test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    SECTION("FDMT") {
        dmt::test::beam_state_cases::check_skewed_fdmt(dmt::test::gpu_exec());
    }
    SECTION("FDMTBoxcar") {
        dmt::test::beam_state_cases::check_skewed_boxcar(dmt::test::gpu_exec());
    }
}

TEST_CASE("BeamState and streaming regressions (GPU)",
          "[beam_state][regression][gpu]") {
    if (!dmt::test::gpu_device_available()) {
        SKIP("no GPU device");
    }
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
        cudaStream_t nbs = nullptr;
        REQUIRE(cudaStreamCreateWithFlags(&nbs, cudaStreamNonBlocking) ==
                cudaSuccess);
        reg_busy_wait_kernel<<<1, 1, 0, nullptr>>>(kDelay, d_sink.ptr);
        std::vector<float> tmp8;
        eng8.execute(std::span<const uint8_t>(p0), nsamps, tmp8);
        eng8.execute(d_p1.cspan(), nsamps * 4, d_o1.span(), dmt::Stream{nbs});
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        REQUIRE(d_o1.copy_to_host() == r8_1);
        (void)cudaStreamDestroy(nbs);
    }

    SECTION("BeamState two non-blocking streams + save/reset/load sync across "
            "engines") {
        DevBuf<uint64_t> d_sink(1);
        constexpr uint64_t kDelay = 25'000'000ULL;
        cudaStream_t s1           = nullptr;
        cudaStream_t s2           = nullptr;
        REQUIRE(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) ==
                cudaSuccess);
        REQUIRE(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) ==
                cudaSuccess);

        const FDMTPlan fplan(1000.0F, 1500.0F, 256, 8192, 1e-3F, 512, 0, 1,
                             "valid");
        const SizeType fdsz = fplan.get_dmt_size();
        constexpr int kBlks = 4;

        auto test_fdmt_family = [&](auto make_eng, uint32_t seed_base) {
            auto shared = make_eng();
            auto soloA  = make_eng();
            auto soloB  = make_eng();
            auto stA    = shared.create_beam_state(BeamStorage::kDevice);
            auto stB    = shared.create_beam_state(BeamStorage::kDevice);

            std::vector<std::unique_ptr<DevBuf<float>>> inA, inB, outA, outB;
            std::vector<std::vector<float>> refA, refB;
            for (int i = 0; i < kBlks; ++i) {
                auto hA = make_noise(256 * 8192, seed_base + (2 * i));
                auto hB = make_noise(256 * 8192, seed_base + (2 * i) + 1);
                inA.push_back(std::make_unique<DevBuf<float>>(hA.size()));
                inB.push_back(std::make_unique<DevBuf<float>>(hB.size()));
                inA.back()->copy_from(hA);
                inB.back()->copy_from(hB);
                outA.push_back(std::make_unique<DevBuf<float>>(fdsz));
                outB.push_back(std::make_unique<DevBuf<float>>(fdsz));
                std::vector<float> rA(fdsz), rB(fdsz);
                soloA.execute(hA, rA);
                soloB.execute(hB, rB);
                refA.push_back(std::move(rA));
                refB.push_back(std::move(rB));
            }
            // Launch s1 and s2 concurrently without a long head-of-line sleep
            // so both streams overlap in shared GPU workspace/history buffers.
            for (int i = 0; i < kBlks; ++i) {
                shared.execute(inA[i]->cspan(), outA[i]->span(), stA,
                               dmt::Stream{s1});
                shared.execute(inB[i]->cspan(), outB[i]->span(), stB,
                               dmt::Stream{s2});
            }
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            for (int i = 0; i < kBlks; ++i) {
                const bool eqA = (outA[i]->copy_to_host() == refA[i]);
                const bool eqB = (outB[i]->copy_to_host() == refB[i]);
                REQUIRE(eqA);
                REQUIRE(eqB);
            }

            // save() immediately after async device call on non-blocking stream
            auto st_ref = shared.create_beam_state(BeamStorage::kDevice);
            shared.execute(inA[0]->cspan(), outA[0]->span(), st_ref,
                           dmt::Stream{s1});
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            const auto ref_blob = st_ref.save();

            auto st_live = shared.create_beam_state(BeamStorage::kDevice);
            reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
            shared.execute(inA[0]->cspan(), outA[0]->span(), st_live,
                           dmt::Stream{s1});
            const auto live_blob = st_live.save();
            REQUIRE(live_blob == ref_blob);

            // reset_history(state) immediately after async device call on s1
            auto st_zero = shared.create_beam_state(BeamStorage::kDevice);
            const auto zero_blob = st_zero.save();
            auto st_rst = shared.create_beam_state(BeamStorage::kDevice);
            reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
            shared.execute(inA[0]->cspan(), outA[0]->span(), st_rst,
                           dmt::Stream{s1});
            shared.reset_history(st_rst);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            REQUIRE(st_rst.save() == zero_blob);

            // load_beam_state() immediately after async device call on s1
            auto st_bg = shared.create_beam_state(BeamStorage::kDevice);
            reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
            shared.execute(inA[0]->cspan(), outA[0]->span(), st_bg,
                           dmt::Stream{s1});
            auto st_loaded =
                shared.load_beam_state(ref_blob, BeamStorage::kDevice);
            shared.execute(inA[1]->cspan(), outA[1]->span(), st_loaded,
                           dmt::Stream{s2});
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            const bool eq0 = (outA[0]->copy_to_host() == refA[0]);
            const bool eq1 = (outA[1]->copy_to_host() == refA[1]);
            REQUIRE(eq0);
            REQUIRE(eq1);
        };

        SECTION("FDMT") {
            test_fdmt_family([&] { return FDMT(fplan, true, gexec, 1); }, 4000);
        }
        SECTION("FDMTFFT") {
            test_fdmt_family(
                [&] { return FDMTFFT(fplan, true, gexec, 1, true); }, 4100);
        }

        SECTION("DDMTFFT") {
            const DDMTPlan dplan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F);
            const SizeType ndm    = dplan.get_dm_arr().size();
            const SizeType nsamps = 256;
            DDMTFFT shared(dplan, gexec, 1);
            DDMTFFT soloA(dplan, gexec, 1);
            DDMTFFT soloB(dplan, gexec, 1);
            auto stA = shared.create_beam_state(BeamStorage::kDevice);
            auto stB = shared.create_beam_state(BeamStorage::kDevice);

            std::vector<std::unique_ptr<DevBuf<float>>> inA, inB, outA, outB;
            std::vector<std::vector<float>> refA, refB;
            for (int i = 0; i < kBlks; ++i) {
                auto hA = make_noise(16 * nsamps, 4200 + (2 * i));
                auto hB = make_noise(16 * nsamps, 4201 + (2 * i));
                inA.push_back(std::make_unique<DevBuf<float>>(hA.size()));
                inB.push_back(std::make_unique<DevBuf<float>>(hB.size()));
                inA.back()->copy_from(hA);
                inB.back()->copy_from(hB);
                const SizeType nout = soloA.get_output_nsamps(nsamps);
                outA.push_back(std::make_unique<DevBuf<float>>(
                    std::max<SizeType>(1, ndm * nout)));
                outB.push_back(std::make_unique<DevBuf<float>>(
                    std::max<SizeType>(1, ndm * nout)));
                std::vector<float> rA(ndm * nout), rB(ndm * nout);
                soloA.execute(hA, rA);
                soloB.execute(hB, rB);
                refA.push_back(std::move(rA));
                refB.push_back(std::move(rB));
            }
            reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
            for (int i = 0; i < kBlks; ++i) {
                const SizeType noutA =
                    shared.get_output_nsamps(stA, nsamps) * ndm;
                const SizeType noutB =
                    shared.get_output_nsamps(stB, nsamps) * ndm;
                shared.execute(inA[i]->cspan(),
                               DeviceSpan<float>(outA[i]->ptr, noutA, dev), stA,
                               dmt::Stream{s1});
                shared.execute(inB[i]->cspan(),
                               DeviceSpan<float>(outB[i]->ptr, noutB, dev), stB,
                               dmt::Stream{s2});
            }
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            for (int i = 0; i < kBlks; ++i) {
                auto gA = outA[i]->copy_to_host();
                gA.resize(refA[i].size());
                auto gB = outB[i]->copy_to_host();
                gB.resize(refB[i].size());
                const bool eqA = (gA == refA[i]);
                const bool eqB = (gB == refB[i]);
                REQUIRE(eqA);
                REQUIRE(eqB);
            }

            // save(), reset_history(state), load_beam_state() after async s1
            auto st_ref       = shared.create_beam_state(BeamStorage::kDevice);
            const SizeType n0 = shared.get_output_nsamps(st_ref, nsamps) * ndm;
            shared.execute(inA[0]->cspan(),
                           DeviceSpan<float>(outA[0]->ptr, n0, dev), st_ref,
                           dmt::Stream{s1});
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            const auto ref_blob = st_ref.save();

            auto st_live = shared.create_beam_state(BeamStorage::kDevice);
            reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
            shared.execute(inA[0]->cspan(),
                           DeviceSpan<float>(outA[0]->ptr, n0, dev), st_live,
                           dmt::Stream{s1});
            REQUIRE(st_live.save() == ref_blob);

            const auto zero_blob =
                shared.create_beam_state(BeamStorage::kDevice).save();
            auto st_rst = shared.create_beam_state(BeamStorage::kDevice);
            reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
            shared.execute(inA[0]->cspan(),
                           DeviceSpan<float>(outA[0]->ptr, n0, dev), st_rst,
                           dmt::Stream{s1});
            shared.reset_history(st_rst);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            REQUIRE(st_rst.save() == zero_blob);

            auto st_bg = shared.create_beam_state(BeamStorage::kDevice);
            reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
            shared.execute(inA[0]->cspan(),
                           DeviceSpan<float>(outA[0]->ptr, n0, dev), st_bg,
                           dmt::Stream{s1});
            auto st_loaded =
                shared.load_beam_state(ref_blob, BeamStorage::kDevice);
            const SizeType n1 =
                shared.get_output_nsamps(st_loaded, nsamps) * ndm;
            shared.execute(inA[1]->cspan(),
                           DeviceSpan<float>(outA[1]->ptr, n1, dev), st_loaded,
                           dmt::Stream{s2});
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            auto g1 = outA[1]->copy_to_host();
            g1.resize(refA[1].size());
            const bool eq1 = (g1 == refA[1]);
            REQUIRE(eq1);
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

            reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
            static_cast<void>(async_eng.execute(d0.cspan(), dmt::Stream{s1}));
            static_cast<void>(async_eng.execute(d1.cspan(), dmt::Stream{s2}));
            const auto got_b1 =
                copy_cands(async_eng.copy_result(dmt::Stream{s2}));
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
                shared.execute(d0.cspan(), stA, {}, dmt::Stream{s1}).candidates,
                rA0));
            REQUIRE(same_candidates(
                shared.execute(d2.cspan(), stB, {}, dmt::Stream{s2}).candidates,
                rB0));
            const auto blobA = stA.save();
            REQUIRE(same_candidates(
                shared.execute(d1.cspan(), stA, {}, dmt::Stream{s1}).candidates,
                rA1));
            REQUIRE(same_candidates(
                shared.execute(d0.cspan(), stB, {}, dmt::Stream{s2}).candidates,
                rB1));

            const auto zero_blob =
                shared.create_beam_state(BeamStorage::kDevice).save();
            auto st_rst = shared.create_beam_state(BeamStorage::kDevice);
            static_cast<void>(
                shared.execute(d0.cspan(), st_rst, {}, dmt::Stream{s1}));
            shared.reset_history(st_rst);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            REQUIRE(st_rst.save() == zero_blob);

            auto st_loaded =
                shared.load_beam_state(blobA, BeamStorage::kDevice);
            REQUIRE(same_candidates(
                shared.execute(d1.cspan(), st_loaded, {}, dmt::Stream{s2})
                    .candidates,
                rA1));
        }

        (void)cudaStreamDestroy(s1);
        (void)cudaStreamDestroy(s2);
    }

    SECTION("GPU FDMTBoxcar packed 4/8-bit BeamState unmasked->masked and "
            "reload") {
        const FDMTPlan plan(1200.0F, 1500.0F, 32, 512, 1e-3F, 64, 0, 1,
                            "valid");
        constexpr SizeType kNchans = 32;
        constexpr SizeType kNsamps = 512;
        constexpr SizeType kBeams  = 3;
        for (const SizeType nbits : {SizeType{4}, SizeType{8}}) {
            const float mean  = (nbits == 4) ? 7.0F : 100.0F;
            const float sigma = (nbits == 4) ? 2.0F : 8.0F;
            const auto top = static_cast<float>(test::max_sample_value(nbits));
            BoxcarConfig cfg{};
            cfg.max_boxcar     = 16;
            cfg.wtsp           = 1.5F;
            cfg.detect_thresh  = 5.0F;
            cfg.input_nbits    = nbits;
            cfg.input_mean     = mean;
            cfg.noise_sigma    = sigma;
            cfg.per_call_masks = false;

            std::vector<std::vector<uint8_t>> b0_b(kBeams), b1_b(kBeams);
            std::vector<uint8_t> b0_all, b1_all;
            for (SizeType b = 0; b < kBeams; ++b) {
                auto n0 = make_noise(kNchans * kNsamps, 6200 + b);
                auto n1 = make_noise(kNchans * kNsamps, 6300 + b);
                for (float& v : n0) {
                    v *= sigma;
                }
                for (float& v : n1) {
                    v *= sigma;
                }
                for (SizeType c = 0; c < kNchans; ++c) {
                    for (SizeType t = 508; t < kNsamps; ++t) {
                        n0[(c * kNsamps) + t] += 2.5F * sigma;
                    }
                    for (SizeType t = 0; t < 2; ++t) {
                        n1[(c * kNsamps) + t] += 1.5F * sigma;
                    }
                }
                auto quant = [&](const std::vector<float>& f) {
                    std::vector<uint32_t> codes(f.size());
                    for (SizeType i = 0; i < f.size(); ++i) {
                        codes[i] = static_cast<uint32_t>(
                            std::clamp(std::round(mean + f[i]), 0.0F, top));
                    }
                    return test::pack_rows(codes, kNchans, kNsamps, nbits);
                };
                b0_b[b] = quant(n0);
                b1_b[b] = quant(n1);
                b0_all.insert(b0_all.end(), b0_b[b].begin(), b0_b[b].end());
                b1_all.insert(b1_all.end(), b1_b[b].begin(), b1_b[b].end());
            }
            std::vector<uint8_t> masks(kBeams * kNchans, 1);
            for (SizeType b = 0; b < kBeams; ++b) {
                masks[(b * kNchans) + b] = 0;
            }
            std::vector<std::vector<RawCandidate>> ref_all(kBeams);
            for (SizeType b = 0; b < kBeams; ++b) {
                FDMTBoxcar solo(plan, cfg, true, gexec, 1);
                // A result view lasts until the next call: copy each one.
                const auto keep = [&](const dmt::CandidateResultView& r) {
                    ref_all[b].insert(ref_all[b].end(), r.candidates.begin(),
                                      r.candidates.end());
                };
                keep(solo.execute(std::span<const uint8_t>(b0_b[b])));
                keep(solo.execute(std::span<const uint8_t>(b1_b[b]),
                                  std::span<const uint8_t>(
                                      masks.data() + (b * kNchans), kNchans)));
                keep(solo.drain());
            }
            for (const auto stor :
                 {BeamStorage::kDevice, BeamStorage::kPinnedHost}) {
                FDMTBoxcar shared(plan, cfg, true, gexec, 1);
                auto states = shared.create_beam_states(kBeams, stor);
                std::vector<BeamState*> ptrs;
                for (auto& s : states) {
                    ptrs.push_back(&s);
                }
                std::vector<std::vector<RawCandidate>> got_all(kBeams);
                shared.execute_batch(std::span<const uint8_t>(b0_all), ptrs);
                for (SizeType b = 0; b < kBeams; ++b) {
                    const auto& c = states[b].result()->candidates;
                    got_all[b].insert(got_all[b].end(), c.begin(), c.end());
                }
                shared.execute_batch(std::span<const uint8_t>(b1_all), ptrs,
                                     masks);
                for (SizeType b = 0; b < kBeams; ++b) {
                    const auto& c = states[b].result()->candidates;
                    got_all[b].insert(got_all[b].end(), c.begin(), c.end());
                    auto rd = shared.drain(states[b]);
                    got_all[b].insert(got_all[b].end(), rd.candidates.begin(),
                                      rd.candidates.end());
                    REQUIRE(!ref_all[b].empty());
                    REQUIRE(same_candidates(got_all[b], ref_all[b]));
                }

                // Save masked packed state mid-pulse, load into fresh engine
                if (nbits == 8) {
                    std::vector<uint8_t> half_mask(kNchans, 1);
                    for (SizeType c = kNchans / 2; c < kNchans; ++c) {
                        half_mask[c] = 0;
                    }
                    FDMTBoxcar eng_ref(plan, cfg, true, gexec, 1);
                    auto st_ref = eng_ref.create_beam_state(stor);
                    std::vector<RawCandidate> ref_r;
                    auto app = [](std::vector<RawCandidate>& dst,
                                  dmt::CandidateResultView v) {
                        dst.insert(dst.end(), v.candidates.begin(),
                                   v.candidates.end());
                    };
                    app(ref_r,
                        eng_ref.execute(std::span<const uint8_t>(b0_b[0]),
                                        st_ref, half_mask));
                    app(ref_r,
                        eng_ref.execute(std::span<const uint8_t>(b1_b[0]),
                                        st_ref, half_mask));
                    app(ref_r, eng_ref.drain(st_ref));

                    FDMTBoxcar eng_a(plan, cfg, true, gexec, 1);
                    auto st_a = eng_a.create_beam_state(stor);
                    std::vector<RawCandidate> got_r;
                    app(got_r, eng_a.execute(std::span<const uint8_t>(b0_b[0]),
                                             st_a, half_mask));
                    const auto blob = st_a.save();

                    FDMTBoxcar eng_b(plan, cfg, true, gexec, 1);
                    auto st_b = eng_b.load_beam_state(blob, stor);
                    app(got_r, eng_b.execute(std::span<const uint8_t>(b1_b[0]),
                                             st_b, half_mask));
                    app(got_r, eng_b.drain(st_b));
                    REQUIRE(!ref_r.empty());
                    REQUIRE(same_candidates(got_r, ref_r));
                }
            }
        }
    }

    SECTION("GPU FDMT mixed-width narrowing matches float reference") {
        const SizeType nchans = 32;
        const SizeType nsamps = 256;
        const float bound     = (0.5F * static_cast<float>(nchans)) + 1.0F;
        for (const float chan_dm : {0.0F, 20.0F}) {
            const FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 1e-3F, 64, 0,
                                1, "valid", 0, chan_dm);
            const SizeType dsz = plan.get_dmt_size();
            for (const SizeType fuse :
                 {SizeType{0}, dmt::algorithms::kFDMTAutoFuse}) {
                for (const bool int_tree : {true, false}) {
                    DYNAMIC_SECTION("chan_dm=" << chan_dm << " fuse=" << fuse
                                               << " int_tree=" << int_tree) {
                        FDMT eng(plan, true, gexec, 1, fuse, int_tree);
                        FDMT ref(plan, true, gexec, 1, 0, false);
                        std::vector<float> got(dsz), want(dsz);
                        const auto check_bound = [&]() {
                            for (SizeType i = 0; i < dsz; ++i) {
                                INFO("i=" << i << " got=" << got[i]
                                          << " want=" << want[i]);
                                REQUIRE(std::abs(got[i] - want[i]) <= bound);
                            }
                        };
                        const std::vector<float> wf_f0(nchans * nsamps, 0.0F);
                        const std::vector<uint8_t> wf_u8_0(nchans * nsamps, 0);

                        // 1. 8-bit 200, then 1-bit 0
                        eng.reset_history();
                        ref.reset_history();
                        const std::vector<uint8_t> wf_u8_200(nchans * nsamps,
                                                             200);
                        const std::vector<float> wf_f_200(nchans * nsamps,
                                                          200.0F);
                        const std::vector<uint8_t> wf_u1_0(
                            nchans * test::packed_row_bytes(nsamps, 1), 0);
                        eng.execute(std::span<const uint8_t>(wf_u8_200), 8,
                                    got);
                        ref.execute(wf_f_200, want);
                        eng.execute(std::span<const uint8_t>(wf_u1_0), 1, got);
                        ref.execute(wf_f0, want);
                        check_bound();

                        // 2. float 5000, then 8-bit 0
                        eng.reset_history();
                        ref.reset_history();
                        const std::vector<float> wf_f_5000(nchans * nsamps,
                                                           5000.0F);
                        eng.execute(wf_f_5000, got);
                        ref.execute(wf_f_5000, want);
                        eng.execute(std::span<const uint8_t>(wf_u8_0), 8, got);
                        ref.execute(wf_f0, want);
                        check_bound();

                        // 3. 16-bit 60000, then 8-bit 0
                        eng.reset_history();
                        ref.reset_history();
                        std::vector<uint8_t> wf_u16_60k(
                            nchans * test::packed_row_bytes(nsamps, 16), 0);
                        for (SizeType i = 0; i < nchans * nsamps; ++i) {
                            const uint16_t v  = 60000U;
                            wf_u16_60k[2 * i] = static_cast<uint8_t>(v & 0xFFU);
                            wf_u16_60k[(2 * i) + 1] =
                                static_cast<uint8_t>(v >> 8U);
                        }
                        const std::vector<float> wf_f_60k(nchans * nsamps,
                                                          60000.0F);
                        eng.execute(std::span<const uint8_t>(wf_u16_60k), 16,
                                    got);
                        ref.execute(wf_f_60k, want);
                        eng.execute(std::span<const uint8_t>(wf_u8_0), 8, got);
                        ref.execute(wf_f0, want);
                        check_bound();

                        // 4. float -1000, then 8-bit 0
                        eng.reset_history();
                        ref.reset_history();
                        const std::vector<float> wf_f_neg(nchans * nsamps,
                                                          -1000.0F);
                        eng.execute(wf_f_neg, got);
                        ref.execute(wf_f_neg, want);
                        eng.execute(std::span<const uint8_t>(wf_u8_0), 8, got);
                        ref.execute(wf_f0, want);
                        check_bound();
                    }
                }
            }
        }
    }

    SECTION("GPU FDMT BeamState preserves width record across beams and "
            "save/load") {
        const SizeType nchans = 32;
        const SizeType nsamps = 256;
        const FDMTPlan plan(1000.0F, 1500.0F, nchans, nsamps, 1e-3F, 64, 0, 1,
                            "valid");
        const SizeType dsz = plan.get_dmt_size();
        const float bound  = (0.5F * static_cast<float>(nchans)) + 1.0F;
        const std::vector<uint8_t> wf_u8_200(nchans * nsamps, 200);
        const std::vector<float> wf_f_200(nchans * nsamps, 200.0F);
        const std::vector<uint8_t> wf_u1_0(
            nchans * test::packed_row_bytes(nsamps, 1), 0);
        const std::vector<uint8_t> wf_u1_1(
            nchans * test::packed_row_bytes(nsamps, 1), 0xFFU);
        const std::vector<float> wf_f_1000(nchans * nsamps, 1000.0F);
        const std::vector<uint8_t> wf_u8_0(nchans * nsamps, 0);
        const std::vector<float> wf_f_0(nchans * nsamps, 0.0F);

        for (const SizeType fuse :
             {SizeType{0}, dmt::algorithms::kFDMTAutoFuse}) {
            DYNAMIC_SECTION("fuse=" << fuse) {
                FDMT shared(plan, true, gexec, 1, fuse, true);
                FDMT solo_a(plan, true, gexec, 1, fuse, true);
                FDMT ref_f(plan, true, gexec, 1, 0, false);

                // Case 1: Beam A 8-bit 200 -> Beam B 1-bit -> Beam A 1-bit 0
                auto st_a = shared.create_beam_state(BeamStorage::kDevice);
                auto st_b = shared.create_beam_state(BeamStorage::kDevice);
                std::vector<float> out_a(dsz), out_b(dsz), out_solo(dsz),
                    out_ref(dsz);
                shared.execute(std::span<const uint8_t>(wf_u8_200), 8, out_a,
                               st_a);
                solo_a.execute(std::span<const uint8_t>(wf_u8_200), 8,
                               out_solo);
                ref_f.execute(wf_f_200, out_ref);
                shared.execute(std::span<const uint8_t>(wf_u1_1), 1, out_b,
                               st_b);
                const auto blob_a = st_a.save();

                shared.execute(std::span<const uint8_t>(wf_u1_0), 1, out_a,
                               st_a);
                solo_a.execute(std::span<const uint8_t>(wf_u1_0), 1, out_solo);
                ref_f.execute(wf_f_0, out_ref);
                REQUIRE_THAT(out_a, Catch::Matchers::Equals(out_solo));
                for (SizeType i = 0; i < dsz; ++i) {
                    REQUIRE(std::abs(out_a[i] - out_ref[i]) <= bound);
                }

                // Reload into fresh engine and finish second block
                FDMT fresh(plan, true, gexec, 1, fuse, true);
                auto st_reloaded =
                    fresh.load_beam_state(blob_a, BeamStorage::kDevice);
                std::vector<float> out_reloaded(dsz);
                fresh.execute(std::span<const uint8_t>(wf_u1_0), 1,
                              out_reloaded, st_reloaded);
                REQUIRE_THAT(out_reloaded, Catch::Matchers::Equals(out_solo));

                // Corrupted width word 13 and direct_nbits word 23 (2^40) must
                // throw
                const uint64_t bogus = uint64_t{1} << 40U;
                for (const SizeType word_idx : {SizeType{13}, SizeType{23}}) {
                    auto bad_blob = blob_a;
                    std::memcpy(bad_blob.data() + 64 +
                                    (word_idx * sizeof(uint64_t)),
                                &bogus, sizeof(bogus));
                    dmt::test::beam_state_cases::reseal(bad_blob);
                    REQUIRE_THROWS_AS(
                        fresh.load_beam_state(bad_blob, BeamStorage::kDevice),
                        std::invalid_argument);
                }

                // Case 2: Beam A float 1000 -> Beam B 1-bit -> Beam A 8-bit 0
                shared.reset_history(st_a);
                solo_a.reset_history();
                ref_f.reset_history();
                shared.execute(wf_f_1000, out_a, st_a);
                solo_a.execute(wf_f_1000, out_solo);
                ref_f.execute(wf_f_1000, out_ref);
                shared.execute(std::span<const uint8_t>(wf_u1_1), 1, out_b,
                               st_b);
                const auto blob_f = st_a.save();

                shared.execute(std::span<const uint8_t>(wf_u8_0), 8, out_a,
                               st_a);
                solo_a.execute(std::span<const uint8_t>(wf_u8_0), 8, out_solo);
                ref_f.execute(wf_f_0, out_ref);
                REQUIRE_THAT(out_a, Catch::Matchers::Equals(out_solo));
                for (SizeType i = 0; i < dsz; ++i) {
                    REQUIRE(std::abs(out_a[i] - out_ref[i]) <= bound);
                }

                auto st_rf =
                    fresh.load_beam_state(blob_f, BeamStorage::kDevice);
                fresh.execute(std::span<const uint8_t>(wf_u8_0), 8,
                              out_reloaded, st_rf);
                REQUIRE_THAT(out_reloaded, Catch::Matchers::Equals(out_solo));
            }
        }

        // FDMTBoxcar save/load after two blocks must not throw (word clash
        // guard)
        BoxcarConfig bcfg{};
        bcfg.max_boxcar    = 8;
        bcfg.detect_thresh = 6.0F;
        bcfg.input_nbits   = 8;
        bcfg.input_mean    = 128.0F;
        bcfg.noise_sigma   = 16.0F;
        FDMTBoxcar bc(plan, bcfg, true, gexec, 1);
        auto b_st = bc.create_beam_state(BeamStorage::kDevice);
        (void)bc.execute(std::span<const uint8_t>(wf_u8_200), b_st);
        (void)bc.execute(std::span<const uint8_t>(wf_u8_0), b_st);
        const auto bc_blob = b_st.save();
        FDMTBoxcar bc2(plan, bcfg, true, gexec, 1);
        REQUIRE_NOTHROW(bc2.load_beam_state(bc_blob, BeamStorage::kDevice));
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

            const FDMTPlan plan4(1000.0F, 1500.0F, 64, 1024, 1e-3F, 64, 0, 1,
                                 "valid");
            const auto est4 = FDMT::estimate_memory(
                plan4, true, gexec, 4, dmt::algorithms::kFDMTAutoFuse, true,
                1024);
            const SizeType b4 = est4.usage.total();
            FDMT eng4(plan4, true, gexec, 4, dmt::algorithms::kFDMTAutoFuse,
                      true, 1024, b4);
            auto wf4 = make_noise(4 * 64 * 1024, 12001);
            std::vector<float> dmt4(4 * plan4.get_dmt_size(), 0.0F);
            bool threw = false;
            try {
                eng4.reset(wf4, dmt4);
                eng4.finalize();
            } catch (const dmt::MemoryBudgetError&) {
                threw = true;
            }
            REQUIRE((threw || eng4.get_memory_usage().total() <= b4));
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
        {
            dmt::CohFDMTConfig cfg{};
            cfg.f_center     = 1350.0F;
            cfg.bw_sub       = 2.9296875F;
            cfg.nsub         = 16;
            cfg.t_p          = 4.0F / (2.9296875e6F);
            cfg.dm_min       = 500.0F;
            cfg.dm_max       = 510.0F;
            cfg.block_nsamps = SizeType{1} << 20;
            cfg.nbin         = 0;
            const auto min_c =
                dmt::algorithms::CohFDMT::estimate_minimum_memory(cfg, gexec);
            auto c2             = cfg;
            c2.max_memory_bytes = min_c.total();
            REQUIRE_NOTHROW(dmt::algorithms::CohFDMT(c2, gexec));

            dmt::CohFDMTBoxcarConfig bcfg{};
            bcfg.cfdmt                = cfg;
            bcfg.boxcar.max_boxcar    = 32;
            bcfg.boxcar.detect_thresh = 6.0F;
            const auto min_b =
                dmt::algorithms::CohFDMTBoxcar::estimate_minimum_memory(bcfg,
                                                                        gexec);
            auto b2                   = bcfg;
            b2.cfdmt.max_memory_bytes = min_b.budgeted();
            REQUIRE_NOTHROW(dmt::algorithms::CohFDMTBoxcar(b2, gexec));
        }
    }
}
