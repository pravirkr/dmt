#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>

#include "dmt/dmt.hpp"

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
        return DeviceSpan<T>(ptr, count, Device{Backend::kCUDA, 0});
    }
    DeviceSpan<const T> cspan() const noexcept {
        return DeviceSpan<const T>(ptr, count, Device{Backend::kCUDA, 0});
    }
};

} // namespace

TEST_CASE("BeamState GPU all 7 intensity engines mixed storage parity",
          "[beam_state][gpu]") {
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
            [&](SizeType nb) { return DDMT(plan, Exec::cuda(0), nb); },
            [&] {
                return DDMT::estimate_memory(plan, kNsamps, Exec::cuda(0), 1);
            });
        run_ddmt_kind(
            [&](SizeType nb) { return SDMT(plan, Exec::cuda(0), nb); },
            [&] {
                return SDMT::estimate_memory(plan, kNsamps, Exec::cuda(0), 1);
            });
    }

    SECTION("DDMTFFT GPU mixed storage parity + CPU<->GPU save/load") {
        const DDMTPlan plan(1200.0F, 1500.0F, 16, 1e-3F, 20.0F, 2.0F);
        const SizeType ndm = plan.get_container().dm_arr.size();
        DDMTFFT shared(plan, Exec::cuda(0), 1);
        const auto est =
            DDMTFFT::estimate_memory(plan, kNsamps, Exec::cuda(0), 1);
        REQUIRE(est.beam_state_bytes == shared.beam_state_bytes());
        REQUIRE(est.beam_swap_slots_bytes == 2 * shared.beam_state_bytes());

        std::vector<BeamState> states;
        std::vector<DDMTFFT> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            states.push_back(shared.create_beam_state(storages[b]));
            solos.emplace_back(plan, Exec::cuda(0), 1);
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

        test_fdmt([&] { return FDMT(plan, true, Exec::cuda(0), 1); },
                  [&] {
                      return FDMT::estimate_memory(plan, true, Exec::cuda(0),
                                                   1);
                  });
        test_fdmt([&] { return FDMTFFT(plan, true, Exec::cuda(0), 1, true); },
                  [&] {
                      return FDMTFFT::estimate_memory(plan, true, Exec::cuda(0),
                                                      1, true);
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

        FDMTBoxcar shared(plan, cfg, true, Exec::cuda(0), 1);
        const auto est =
            FDMTBoxcar::estimate_memory(plan, cfg, true, Exec::cuda(0), 1);
        REQUIRE(est.beam_state_bytes == shared.beam_state_bytes());
        REQUIRE(est.beam_swap_slots_bytes == 2 * shared.beam_state_bytes());

        std::vector<BeamState> states;
        std::vector<FDMTBoxcar> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            states.push_back(shared.create_beam_state(storages[b]));
            solos.emplace_back(plan, cfg, true, Exec::cuda(0), 1);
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

        FDMTFFTBoxcar shared(plan, cfg, true, Exec::cuda(0), 1, true);
        const auto est = FDMTFFTBoxcar::estimate_memory(plan, cfg, true,
                                                        Exec::cuda(0), 1, true);
        REQUIRE(est.beam_state_bytes == shared.beam_state_bytes());
        REQUIRE(est.beam_swap_slots_bytes == 2 * shared.beam_state_bytes());

        std::vector<BeamState> states;
        std::vector<FDMTFFTBoxcar> solos;
        for (SizeType b = 0; b < kBeams; ++b) {
            states.push_back(shared.create_beam_state(storages[b]));
            solos.emplace_back(plan, cfg, true, Exec::cuda(0), 1, true);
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
    constexpr SizeType kB      = 4;
    constexpr SizeType kNchans = 32;
    constexpr SizeType kNsamps = 256;

    SECTION("SDMT GPU nbeams=4 matches 4 solo engines") {
        const DDMTPlan plan(1200.0F, 1500.0F, kNchans, 1e-3F, 40.0F, 4.0F);
        const SizeType ndm = plan.get_container().dm_arr.size();
        SDMT multi(plan, Exec::cuda(0), kB);
        std::vector<SDMT> solos;
        for (SizeType b = 0; b < kB; ++b) {
            solos.emplace_back(plan, Exec::cuda(0), 1);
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
        FDMTFFT multi(plan, true, Exec::cuda(0), kB, true);
        std::vector<FDMTFFT> solos;
        for (SizeType b = 0; b < kB; ++b) {
            solos.emplace_back(plan, true, Exec::cuda(0), 1, true);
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
        DDMTFFT multi(plan, Exec::cuda(0), kB);
        std::vector<DDMTFFT> solos;
        for (SizeType b = 0; b < kB; ++b) {
            solos.emplace_back(plan, Exec::cuda(0), 1);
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
