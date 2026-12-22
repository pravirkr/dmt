#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/dmt.hpp"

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

std::vector<float> make_noise(SizeType n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

std::vector<float>
slice_beam(const std::vector<float>& all, SizeType beam, SizeType beam_elems) {
    return {all.begin() + static_cast<std::ptrdiff_t>(beam * beam_elems),
            all.begin() + static_cast<std::ptrdiff_t>((beam + 1) * beam_elems)};
}

bool same_candidates(std::span<const RawCandidate> a_in,
                     std::span<const RawCandidate> b_in) {
    if (a_in.size() != b_in.size()) {
        return false;
    }
    std::vector<RawCandidate> a(a_in.begin(), a_in.end());
    std::vector<RawCandidate> b(b_in.begin(), b_in.end());
    auto cmp = [](const RawCandidate& x, const RawCandidate& y) {
        return std::tie(x.beam_idx, x.subband_level, x.subband_idx, x.dm_idx,
                        x.filter_idx, x.peak_sample, x.begin_sample,
                        x.end_sample, x.flags) <
               std::tie(y.beam_idx, y.subband_level, y.subband_idx, y.dm_idx,
                        y.filter_idx, y.peak_sample, y.begin_sample,
                        y.end_sample, y.flags);
    };
    std::sort(a.begin(), a.end(), cmp);
    std::sort(b.begin(), b.end(), cmp);
    for (SizeType i = 0; i < a.size(); ++i) {
        if (a[i].peak_sample != b[i].peak_sample ||
            a[i].begin_sample != b[i].begin_sample ||
            a[i].end_sample != b[i].end_sample || a[i].dm_idx != b[i].dm_idx ||
            a[i].filter_idx != b[i].filter_idx || a[i].width != b[i].width ||
            a[i].beam_idx != b[i].beam_idx ||
            a[i].subband_level != b[i].subband_level ||
            a[i].subband_idx != b[i].subband_idx || a[i].flags != b[i].flags ||
            std::memcmp(&a[i].snr, &b[i].snr, sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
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

TEST_CASE("Pre-merge review regressions (GPU: P0-1..6, P1-1..10, P2-1/8/12/13)",
          "[beam_state][regression][gpu]") {
    if (!dmt::test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const auto gexec = dmt::test::gpu_exec();
    const Device dev{gexec.backend, gexec.device};
    namespace test = dmt::test;

    SECTION(
        "P0-6: DDMT and SDMT 16-bit odd-aligned device input on warm stream") {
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

    SECTION("P0-4: DDMTFFT zero-output host call from pinned buffer and stream "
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

    SECTION("P0-5 & P1-1: BeamState two non-blocking streams + "
            "save/reset/create sync") {
        DevBuf<uint64_t> d_sink(1);
        constexpr uint64_t kDelay = 25'000'000ULL;
        cudaStream_t s1           = nullptr;
        cudaStream_t s2           = nullptr;
        REQUIRE(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) ==
                cudaSuccess);
        REQUIRE(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) ==
                cudaSuccess);

        const FDMTPlan plan(1200.0F, 1500.0F, 32, 512, 1e-3F, 64, 0, 1,
                            "valid");
        const SizeType dsz = plan.get_dmt_size();
        FDMT shared(plan, true, gexec, 1);
        FDMT soloA(plan, true, gexec, 1);
        FDMT soloB(plan, true, gexec, 1);
        auto stA = shared.create_beam_state(BeamStorage::kDevice);
        auto stB = shared.create_beam_state(BeamStorage::kDevice);

        constexpr int kBlks = 6;
        std::vector<std::unique_ptr<DevBuf<float>>> inA, inB, outA, outB;
        std::vector<std::vector<float>> refA, refB;
        for (int i = 0; i < kBlks; ++i) {
            auto hA = make_noise(32 * 512, 4000 + (2 * i));
            auto hB = make_noise(32 * 512, 4001 + (2 * i));
            inA.push_back(std::make_unique<DevBuf<float>>(hA.size()));
            inB.push_back(std::make_unique<DevBuf<float>>(hB.size()));
            inA.back()->copy_from(hA);
            inB.back()->copy_from(hB);
            outA.push_back(std::make_unique<DevBuf<float>>(dsz));
            outB.push_back(std::make_unique<DevBuf<float>>(dsz));
            std::vector<float> rA(dsz), rB(dsz);
            soloA.execute(hA, rA);
            soloB.execute(hB, rB);
            refA.push_back(std::move(rA));
            refB.push_back(std::move(rB));
        }
        reg_busy_wait_kernel<<<1, 1, 0, s1>>>(kDelay, d_sink.ptr);
        for (int i = 0; i < kBlks; ++i) {
            shared.execute(inA[i]->cspan(), outA[i]->span(), stA,
                           dmt::Stream{s1});
            shared.execute(inB[i]->cspan(), outB[i]->span(), stB,
                           dmt::Stream{s2});
        }
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        for (int i = 0; i < kBlks; ++i) {
            REQUIRE(outA[i]->copy_to_host() == refA[i]);
            REQUIRE(outB[i]->copy_to_host() == refB[i]);
        }

        // P1-1: save() immediately after async device call on non-blocking
        // stream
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

        (void)cudaStreamDestroy(s1);
        (void)cudaStreamDestroy(s2);
    }

    SECTION("P0-1 & P0-2: GPU FDMTBoxcar packed 4/8-bit BeamState "
            "unmasked->masked and reload") {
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
                auto r0 = solo.execute(std::span<const uint8_t>(b0_b[b]));
                auto r1 =
                    solo.execute(std::span<const uint8_t>(b1_b[b]),
                                 std::span<const uint8_t>(
                                     masks.data() + (b * kNchans), kNchans));
                auto rd = solo.drain();
                ref_all[b].insert(ref_all[b].end(), r0.candidates.begin(),
                                  r0.candidates.end());
                ref_all[b].insert(ref_all[b].end(), r1.candidates.begin(),
                                  r1.candidates.end());
                ref_all[b].insert(ref_all[b].end(), rd.candidates.begin(),
                                  rd.candidates.end());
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
                    REQUIRE(same_candidates(got_all[b], ref_all[b]));
                }
            }
        }
    }

    SECTION("P0-3, P1-3, P1-4, P1-6, P1-7, P1-8, P1-10, P2-8 (GPU)") {
        // P0-3 GPU FDMT int_tree narrowing
        {
            const FDMTPlan plan(1000.0F, 1500.0F, 32, 256, 1e-3F, 64, 0, 1,
                                "valid");
            const SizeType dsz = plan.get_dmt_size();
            for (const SizeType fuse :
                 {SizeType{0}, dmt::algorithms::kFDMTAutoFuse}) {
                FDMT eng_int(plan, true, gexec, 1, fuse, true);
                FDMT eng_flt(plan, true, gexec, 1, fuse, false);
                std::vector<float> o_int(dsz), o_flt(dsz);
                std::vector<float> wf_f(32 * 256, 1000.0F);
                std::vector<uint8_t> wf_u8(32 * 256, 0);
                eng_int.execute(wf_f, o_int);
                eng_flt.execute(wf_f, o_flt);
                eng_int.execute(std::span<const uint8_t>(wf_u8), 8, o_int);
                eng_flt.execute(std::span<const uint8_t>(wf_u8), 8, o_flt);
                for (SizeType i = 0; i < dsz; ++i) {
                    REQUIRE(std::abs(o_int[i] - o_flt[i]) <= 16.0F);
                }
                eng_int.reset_history();
                eng_flt.reset_history();
                std::vector<uint8_t> wf_u8_hi(32 * 256, 200);
                std::vector<uint8_t> wf_u1(32 * test::packed_row_bytes(256, 1),
                                           0);
                eng_int.execute(std::span<const uint8_t>(wf_u8_hi), 8, o_int);
                eng_flt.execute(std::span<const uint8_t>(wf_u8_hi), 8, o_flt);
                eng_int.execute(std::span<const uint8_t>(wf_u1), 1, o_int);
                eng_flt.execute(std::span<const uint8_t>(wf_u1), 1, o_flt);
                for (SizeType i = 0; i < dsz; ++i) {
                    REQUIRE(std::abs(o_int[i] - o_flt[i]) <= 16.0F);
                }
            }
        }

        // P1-3: GPU FDMT fuse_levels 0/2/3 distinct layout_id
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

        // P1-4 & P2-8: FDMTFFT GPU->CPU BeamState rotation + reserved header
        // words[6..9]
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

            // P2-8 GPU save_history / load_history reserved header check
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

        // P1-6 & P1-7: GPU FDMT host stepper tail preservation & multi-beam
        // budget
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

        // P1-8 & P2-12: GPU DDMT/SDMT estimate_minimum_memory & staging outside
        // budget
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

        // P1-10: GPU CohFDMT & CohFDMTBoxcar explicit block_nsamps + auto nbin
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
