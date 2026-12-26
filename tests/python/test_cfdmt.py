import numpy as np
import pytest

import dmtlib
from dmtlib import BasebandFormat, CohFDMT, CohFDMTConfig, CohFDMTPlan

K_DISP = 1.0 / 2.41e-4  # dmt's dispersion constant (kDispConst)


def small_config(**kw: object) -> CohFDMTConfig:
    """16 x 1 MHz at 392-408 MHz, t_p = 4 us, DM 10-11: five coarse trials."""
    return CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, **kw)


def pulse_voltages(
    plan: CohFDMTPlan, dm: float, j0: float, noise: float = 0.0
) -> np.ndarray:
    """One block of voltages whose pulse lands on output sample j0."""
    t_ref = plan.output_time_offset + j0 * plan.tsamp
    t_inf = t_ref - K_DISP * dm / plan.f_ref**2
    return dmtlib.simulate_baseband(
        plan.f_center,
        plan.bw_sub,
        plan.nsub,
        plan.block_nsamps,
        [(dm, t_inf, 1.0e6, 0.0)],
        noise,
        7,
        1,
    )


def quantise(v: np.ndarray, fmt: BasebandFormat, peak: float = 100.0) -> np.ndarray:
    scale = peak / max(np.abs(v.real).max(), np.abs(v.imag).max())
    return dmtlib.pack_baseband(v, fmt, scale)


class TestPlan:
    def test_geometry(self) -> None:
        plan = CohFDMTPlan(small_config())
        assert plan.n_p == 4
        assert plan.nchans == 64
        assert plan.tsamp == pytest.approx(4.0e-6)
        assert plan.ndm_coh > 1
        assert plan.stride_nsamps + plan.overlap_nsamps == plan.block_nsamps
        assert plan.stride_nsamps == plan.output_nsamps * plan.n_p
        assert plan.dmt_size == plan.ndm * plan.output_nsamps
        assert plan.input_size() == 4 * plan.block_nsamps * plan.nsub
        assert plan.intra_channel_smear <= 1.0
        assert plan.lead_in_nsamps == 0
        freqs = plan.channel_frequencies
        assert freqs.dtype == np.float64
        assert freqs.shape == (plan.nchans,)
        np.testing.assert_allclose(
            freqs,
            plan.f_min + (np.arange(plan.nchans) + 0.5) * plan.bw_chan,
            rtol=1e-12,
        )

    def test_coarse_windows_tile_the_range(self) -> None:
        plan = CohFDMTPlan(small_config())
        coh = plan.dm_grid_coh
        step = plan.dm_step_coh
        assert coh[0] - step / 2 == pytest.approx(10.0)
        assert coh[-1] + step / 2 == pytest.approx(11.0)
        np.testing.assert_allclose(np.diff(coh), step, rtol=1e-4)

    def test_get_dm_in_double(self) -> None:
        plan = CohFDMTPlan(small_config())
        grid = plan.dm_grid_final
        for k in (0, plan.ndm_coh // 2, plan.ndm_coh - 1):
            for r in (0, plan.ndm_fine // 2, plan.ndm_fine - 1):
                dm = plan.get_dm(k, r)
                assert isinstance(dm, float)
                assert dm == pytest.approx(float(grid[k * plan.ndm_fine + r]), rel=1e-6)
        with pytest.raises(IndexError):
            plan.get_dm(plan.ndm_coh, 0)
        with pytest.raises(IndexError):
            plan.get_dm(0, plan.ndm_fine)

    def test_multi_subband_grid_is_coarser_than_single_band_rule(self) -> None:
        # GUPPI node, DM 0-500: the single-band rule with the subband tbin
        # over-partitions by ~nsub / 2.
        plan = CohFDMTPlan(
            CohFDMTConfig(1406.25, 1500.0 / 512.0, 64, 10.0e-6, 0.0, 500.0)
        )
        delay = K_DISP * 500.0 * (plan.f_min**-2 - plan.f_max**-2)
        old = np.ceil(delay * plan.tbin / (2 * 1e-5**2))
        assert old / plan.ndm_coh > 16

    def test_variance_grids(self) -> None:
        plan = CohFDMTPlan(small_config())
        var = plan.get_effective_variance_grid()
        var16 = plan.get_effective_variance_grid(16)
        assert var.shape == (plan.ndm,)
        # Box means weight each channel's box of L samples by ~1/L: the
        # white-noise floor sum_c w_c**2 L_c lies between nchans/L_max and
        # nchans; the DC gain sum_c w_c L_c is ~nchans.
        assert np.all(var > 0)
        assert np.all(var <= plan.nchans * 1.01)
        cnt = plan.get_cumulative_count_grid()
        np.testing.assert_allclose(cnt, plan.nchans, rtol=1 / 8)
        assert np.all(var16 > 16 * var)
        np.testing.assert_allclose(plan.get_effective_sigma_grid() ** 2, var, rtol=1e-6)
        assert plan.get_lag_correlation(2)[0] == pytest.approx(1.0)

    def test_filter_leakage_sets_the_overlap(self) -> None:
        tight = CohFDMTPlan(small_config(filter_leakage=1e-6))
        default = CohFDMTPlan(small_config())
        assert small_config().filter_leakage == pytest.approx(1e-4)
        assert default.noverlap < tight.noverlap
        assert default.noverlap % default.n_p == 0

    @pytest.mark.parametrize(
        "kw",
        [
            {"nsub": 0},
            {"dm_max": 5.0},
            {"format": BasebandFormat("PRIT")},
            {"format": BasebandFormat(nbits=16)},
            {"subband_groups": [4, 4]},
            {"block_nsamps": 1000},
            {"filter_leakage": 0.0},
            {"filter_leakage": 1.0},
            {"min_useful_fraction": 1.0},
            {"min_useful_fraction": -0.1},
        ],
    )
    def test_invalid_configs_raise(self, kw: dict) -> None:
        cfg = small_config()
        for k, v in kw.items():
            setattr(cfg, k, v)
        with pytest.raises(ValueError):
            CohFDMTPlan(cfg)

    def test_single_channel_is_rejected_clearly(self) -> None:
        # One subband of one channel (n_p = 1): a CohFDMT error, not the
        # fine FDMT's.
        cfg = CohFDMTConfig(400.0, 1.0, 1, 1.0e-6, 10.0, 11.0)
        with pytest.raises(ValueError, match=r"^CohFDMT: nsub \* n_p = 1"):
            CohFDMTPlan(cfg)

    def test_single_dm_gives_three_rows(self) -> None:
        plan = CohFDMTPlan(CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.5, 10.5))
        assert plan.ndm_coh == 1
        assert plan.ndm == 3
        dms = plan.dm_grid_final
        assert dms[0] < 10.5 == dms[1] < dms[2]

    def test_smear_tol_sets_the_coarse_grid(self) -> None:
        base = CohFDMTPlan(small_config())
        tight = CohFDMTPlan(small_config(smear_tol=0.5))
        loose = CohFDMTPlan(small_config(smear_tol=2.0))
        assert tight.intra_channel_smear <= 0.5
        assert loose.intra_channel_smear <= 2.0
        assert tight.ndm_coh > base.ndm_coh > loose.ndm_coh


class TestSkewedInput:
    def test_read_offsets_remove_the_delay_at_dm_min(self) -> None:
        cfg = small_config(skewed_input=True, subband_groups=[1] * 16)
        assert cfg.skewed_input
        assert cfg.min_useful_fraction == pytest.approx(0.25)
        assert cfg.max_memory_bytes == 10 << 30
        plan = CohFDMTPlan(cfg)
        off = plan.subband_read_offsets.astype(np.int64)
        assert off.shape == (16,)
        assert off[-1] == 0
        assert np.all(np.diff(off) <= 0)
        assert np.all(off % plan.n_p == 0)
        # The bottom subband follows the top by about the delay at dm_min.
        delay = K_DISP * 10.0 * (plan.f_min**-2 - (plan.f_max - 1.0) ** -2)
        assert off[0] * plan.tbin == pytest.approx(delay, abs=2 * plan.tsamp)
        # The block now covers the sweep of 1 pc/cc instead of 11.
        assert plan.max_delay < CohFDMTPlan(small_config()).max_delay / 5
        assert np.all(CohFDMTPlan(small_config()).subband_read_offsets == 0)

    def test_floor_and_budget(self) -> None:
        plan = CohFDMTPlan(small_config(min_useful_fraction=0.9))
        assert plan.stride_nsamps >= 0.9 * plan.block_nsamps
        budget = CohFDMTPlan(small_config()).memory_estimate().total
        with pytest.raises(ValueError, match=r"min_useful_fraction=0\.9 needs"):
            CohFDMTPlan(small_config(min_useful_fraction=0.9, max_memory_bytes=budget))
        with pytest.raises(ValueError, match="max_memory_bytes"):
            CohFDMT(small_config(block_nsamps=1 << 18, max_memory_bytes=1 << 20))


class TestExecute:
    @pytest.mark.parametrize("where", ["centre", "edge"])
    def test_recovers_dispersed_impulse(self, where: str) -> None:
        coh = CohFDMT(small_config(normalize=False), 1)
        plan = coh.plan
        c = plan.dm_grid_coh
        dm = c[2] if where == "centre" else c[1] + 0.49 * plan.dm_step_coh
        j0 = 200.0
        v = pulse_voltages(plan, dm, j0)
        out = coh.execute(quantise(v, plan.format))
        assert out.shape == (plan.ndm, plan.output_nsamps)
        row, t = np.unravel_index(np.argmax(out), out.shape)
        fine = plan.dm_grid_final[1] - plan.dm_grid_final[0]
        assert abs(plan.dm_grid_final[row] - dm) <= 1.5 * fine
        assert abs(t - j0) <= 1

    def test_normalised_noise_matches_variance_grid(self) -> None:
        coh = CohFDMT(small_config(block_nsamps=1 << 18), 1)
        plan = coh.plan
        v = dmtlib.simulate_baseband(
            plan.f_center, plan.bw_sub, plan.nsub, plan.block_nsamps, [], 16.0, 3, 1
        )
        out = coh.execute(dmtlib.pack_baseband(v, plan.format, 1.0))
        ratio = out.var(axis=1) / plan.get_effective_variance_grid()
        assert ratio.mean() == pytest.approx(1.0, abs=0.02)
        assert abs(out.mean()) < 0.05 * np.sqrt(
            plan.get_effective_variance_grid().mean()
        )

    def test_skipback_blocks_tile_one_long_block(self) -> None:
        cfg = small_config(normalize=False)
        small = CohFDMT(cfg, 1)
        p = small.plan
        nb = 3
        total = p.block_nsamps + (nb - 1) * p.stride_nsamps
        big = CohFDMT(small_config(normalize=False, block_nsamps=total), 1)
        assert big.plan.output_nsamps == nb * p.output_nsamps
        v = dmtlib.simulate_baseband(p.f_center, p.bw_sub, p.nsub, total, [], 8.0, 5, 1)
        whole = big.execute(dmtlib.pack_baseband(v, p.format, 1.0))
        parts = [
            small.execute(
                dmtlib.pack_baseband(
                    v,
                    p.format,
                    1.0,
                    t_begin=b * p.stride_nsamps,
                    t_count=p.block_nsamps,
                )
            )
            for b in range(nb)
        ]
        np.testing.assert_allclose(
            np.concatenate(parts, axis=1), whole, atol=1e-5 * np.abs(whole).max()
        )

    def test_complex64_input_equals_int8(self) -> None:
        cfg8 = small_config()
        plan = CohFDMTPlan(cfg8)
        v = pulse_voltages(plan, plan.dm_grid_coh[1], 150.0, noise=0.5)
        codes = quantise(v, cfg8.format, peak=50.0)
        # Same element order, RI innermost: one complex64 per (re, im) pair.
        samples = codes.view(np.int8).astype(np.float32).view(np.complex64)
        coh32 = CohFDMT(small_config(format=BasebandFormat(nbits=32)), 1)
        coh8 = CohFDMT(cfg8, 1)
        assert samples.size * 8 == coh32.input_size()
        want = coh8.execute(codes)
        np.testing.assert_allclose(
            coh32.execute(samples), want, rtol=0, atol=1e-6 * np.abs(want).max()
        )
        n_valid = plan.block_nsamps // 2 + 37
        got_t, n32 = coh32.execute_tail(samples, n_valid)
        want_t, n8 = coh8.execute_tail(codes, n_valid)
        assert n32 == n8
        np.testing.assert_allclose(
            got_t, want_t, rtol=0, atol=1e-6 * np.abs(want_t).max()
        )
        with pytest.raises(ValueError, match="complex"):
            coh32.execute(codes)
        with pytest.raises(ValueError, match="byte"):
            coh8.execute(samples)
        with pytest.raises(TypeError, match="complex64"):
            coh32.execute(samples.view(np.float64))

    def test_execute_tail_searches_the_data_only(self) -> None:
        cfg = small_config(normalize=False)
        coh = CohFDMT(cfg, 1)
        plan = coh.plan
        v = pulse_voltages(plan, plan.dm_grid_coh[1], 150.0, noise=0.5)
        scale = 50.0 / np.abs(v).max()
        data = dmtlib.pack_baseband(v, cfg.format, scale)
        whole, n = coh.execute_tail(data, plan.block_nsamps)
        assert n == plan.output_nsamps
        np.testing.assert_array_equal(whole, coh.execute(data))
        # Samples from n_valid on are searched as zeros.
        n_valid = plan.block_nsamps // 2 + 37
        cut = v.copy()
        cut[..., n_valid:] = 0
        want = coh.execute(dmtlib.pack_baseband(cut, cfg.format, scale))
        out = np.empty(coh.dmt_size, dtype=np.float32)
        got, n = coh.execute_tail(data, n_valid, out=out)
        assert 0 < n < plan.output_nsamps
        assert got.shape == (plan.ndm, plan.output_nsamps)
        assert np.shares_memory(got, out)
        np.testing.assert_array_equal(got, want)
        with pytest.raises(ValueError, match="n_valid"):
            coh.execute_tail(data, 0)
        with pytest.raises(ValueError, match="n_valid"):
            coh.execute_tail(data, plan.block_nsamps + 1)

    def test_layouts_encodings_and_groups_agree(self) -> None:
        base = small_config()
        plan = CohFDMTPlan(base)
        v = pulse_voltages(plan, plan.dm_grid_coh[1], 150.0, noise=0.5)
        scale = 50.0 / np.abs(v).max()
        ref = CohFDMT(base, 1).execute(dmtlib.pack_baseband(v, base.format, scale))
        for order in ("PRITF", "TFPRI"):
            for signed in (True, False):
                fmt = BasebandFormat(order, is_signed=signed)
                got = CohFDMT(small_config(format=fmt), 1).execute(
                    dmtlib.pack_baseband(v, fmt, scale)
                )
                np.testing.assert_array_equal(got, ref)
        grouped = CohFDMT(small_config(subband_groups=[6, 10]), 1)
        groups = [
            dmtlib.pack_baseband(v, base.format, scale, sub_begin=0, sub_count=6),
            dmtlib.pack_baseband(v, base.format, scale, sub_begin=6, sub_count=10),
        ]
        np.testing.assert_array_equal(grouped.execute(groups), ref)

    @pytest.mark.parametrize(
        "kw",
        [
            {"dm_min": 10.5, "dm_max": 10.5},
            {"format": BasebandFormat(nbits=2)},
            {"smear_tol": 0.5},
            {"smear_tol": 2.0},
        ],
        ids=["single_dm", "2bit", "smear_tol_0.5", "smear_tol_2"],
    )
    def test_edge_configs_recover_the_pulse(self, kw: dict) -> None:
        cfg = small_config()
        for k, v in kw.items():
            setattr(cfg, k, v)
        coh = CohFDMT(cfg, 1)
        plan = coh.plan
        dm = float(plan.dm_grid_coh[plan.ndm_coh // 2])
        j0 = 120.0
        if cfg.format.nbits == 2:
            # Four levels: a pulse of ~3 counts in unit noise.
            v = pulse_voltages(plan, dm, j0)
            scale = 3.0 / max(np.abs(v.real).max(), np.abs(v.imag).max())
            noise = dmtlib.simulate_baseband(
                plan.f_center,
                plan.bw_sub,
                plan.nsub,
                plan.block_nsamps,
                [],
                1.0 / scale,
                5,
                1,
            )
            data = dmtlib.pack_baseband(v + noise, plan.format, scale)
        else:
            data = quantise(pulse_voltages(plan, dm, j0), plan.format)
        out = coh.execute(data)
        row, t = np.unravel_index(np.argmax(out), out.shape)
        dms = plan.dm_grid_final
        fine = abs(dms[1] - dms[0])
        assert abs(dms[row] - dm) <= 1.5 * fine + 1e-6
        assert abs(t - j0) <= 1

    def test_np1_with_1026_point_channel_fft(self) -> None:
        # n_p = 1 and nbin = 1026 (2 mod 4): odd FFT tasks need padded rows.
        cfg = CohFDMTConfig(
            1400.0, 1.0, 16, 1.0e-6, 1.0, 2.0, nbin=1026, normalize=False
        )
        coh = CohFDMT(cfg, 1)
        plan = coh.plan
        assert plan.n_p == 1
        assert plan.nbin == 1026
        dm = float(plan.dm_grid_coh[0] + 0.2 * plan.dm_step_coh)
        out = coh.execute(quantise(pulse_voltages(plan, dm, 100.0), plan.format))
        row, t = np.unravel_index(np.argmax(out), out.shape)
        fine = plan.dm_grid_final[1] - plan.dm_grid_final[0]
        assert abs(plan.dm_grid_final[row] - dm) <= 1.5 * fine
        assert abs(t - 100.0) <= 1

    def test_three_subband_groups(self) -> None:
        base = small_config()
        plan = CohFDMTPlan(base)
        v = pulse_voltages(plan, plan.dm_grid_coh[1], 150.0, noise=0.5)
        scale = 50.0 / np.abs(v).max()
        ref = CohFDMT(base, 1).execute(dmtlib.pack_baseband(v, base.format, scale))
        sizes = [3, 8, 5]
        starts = np.cumsum([0, *sizes[:-1]])
        groups = [
            dmtlib.pack_baseband(v, base.format, scale, sub_begin=int(b), sub_count=n)
            for b, n in zip(starts, sizes, strict=True)
        ]
        got = CohFDMT(small_config(subband_groups=sizes), 1).execute(groups)
        np.testing.assert_array_equal(got, ref)

    def test_out_buffer_reuse_and_int8_input(self) -> None:
        coh = CohFDMT(small_config(), 1)
        raw = np.random.default_rng(1).normal(0, 10, coh.input_size()).astype(np.int8)
        buf = np.empty(coh.dmt_size, dtype=np.float32)
        out = coh.execute(raw, out=buf)
        assert out.base is buf or np.shares_memory(out, buf)
        np.testing.assert_array_equal(out, coh.execute(raw.view(np.uint8)))
        assert coh.memory_usage.total > 0

    def test_bad_inputs_raise(self) -> None:
        coh = CohFDMT(small_config())
        with pytest.raises(ValueError):
            coh.execute(np.zeros(coh.input_size() - 4, dtype=np.uint8))
        with pytest.raises(TypeError):
            coh.execute(np.zeros(coh.input_size(), dtype=np.float32))
        with pytest.raises(ValueError):
            coh.execute(
                np.zeros(coh.input_size(), dtype=np.uint8),
                out=np.empty(coh.dmt_size - 1, dtype=np.float32),
            )


class TestMasks:
    def _noise(self, coh: CohFDMT, seed: int = 5) -> np.ndarray:
        p = coh.plan
        v = dmtlib.simulate_baseband(
            p.f_center, p.bw_sub, p.nsub, p.block_nsamps, [], 16.0, seed, 1
        )
        return dmtlib.pack_baseband(v, p.format, 1.0)

    def _masks_and_stats(self, backend: str) -> None:
        cfg = small_config()
        nchans = CohFDMTPlan(cfg).nchans
        kill = np.ones(nchans, dtype=np.uint8)
        kill[::4] = 0
        ctor = CohFDMT(cfg, 1, backend=backend, kill_mask=kill)
        plain = CohFDMT(cfg, 1, backend=backend)
        raw = self._noise(plain)
        a = ctor.execute(raw)
        b = plain.execute(raw, mask=kill.astype(bool))
        np.testing.assert_array_equal(a, b)
        st = plain.block_stats()
        np.testing.assert_array_equal(st["live"], kill)
        assert st["nlive"] == nchans - nchans // 4
        assert st["channel_power"].shape == (nchans, 2)
        nsub = plain.plan.nsub
        assert st["clip_count"].shape == (nsub, 2)
        assert st["dc_mean"].dtype == np.complex64
        assert st["power"] == pytest.approx(512.0, rel=0.05)
        live_grid = plain.plan.get_effective_variance_grid(1, live=st["live"])
        assert np.all(live_grid < plain.plan.get_effective_variance_grid(1))
        # A notch keeps the channel live; ranges are (n, 2) MHz.
        f0 = plain.plan.f_min + 0.3
        plain.execute(raw, notch=[(f0, f0 + 0.01)])
        assert plain.block_stats()["nlive"] == nchans
        with pytest.raises(ValueError, match="mask"):
            plain.execute(raw, mask=np.ones(nchans - 1, dtype=np.uint8))
        with pytest.raises(ValueError, match="notch"):
            plain.execute(raw, notch=[(f0 + 1.0, f0)])
        with pytest.raises(ValueError, match="kill_mask"):
            CohFDMT(cfg, 1, backend=backend, kill_mask=kill[:-1])

    def test_masks_and_stats_cpu(self) -> None:
        self._masks_and_stats("cpu")

    def test_masks_and_stats_gpu(self, gpu_backend: str) -> None:
        self._masks_and_stats(gpu_backend)


def _check_estimate(backend: str) -> None:
    for cfg in (small_config(), small_config(normalize=False)):
        est = CohFDMT.estimate_memory(cfg, 1, backend=backend)
        assert isinstance(est, dmtlib.CohFDMTMemoryUsage)
        assert est == CohFDMT(cfg, 1, backend=backend).memory_usage
        assert est.total > 0


def test_estimate_memory_matches_instance_cpu() -> None:
    _check_estimate("cpu")


def test_estimate_memory_matches_instance_gpu(gpu_backend: str) -> None:
    _check_estimate(gpu_backend)


def test_pack_baseband_rejects_out_of_bounds_begin() -> None:
    cfg = small_config()
    v = np.zeros((2, cfg.nsub, 64), dtype=np.complex64)
    with pytest.raises(ValueError, match="out of bounds"):
        dmtlib.pack_baseband(v, cfg.format, 1.0, sub_begin=cfg.nsub + 1)
    with pytest.raises(ValueError, match="out of bounds"):
        dmtlib.pack_baseband(v, cfg.format, 1.0, t_begin=65)


@pytest.mark.parametrize(
    ("descending", "lsb"), [(True, False), (False, True), (True, True)]
)
def test_descending_and_lower_sideband_subbands(descending: bool, lsb: bool) -> None:
    """A mirrored recording (subbands top down, spectra inverted) searches
    exactly as the same sky recorded ascending and upper sideband."""
    plan = CohFDMTPlan(small_config())
    dm = float(plan.dm_grid_coh[1])
    sky = pulse_voltages(plan, dm, 60.0, noise=4.0)
    fmt = BasebandFormat()
    scale = 50.0 / max(np.abs(sky.real).max(), np.abs(sky.imag).max())
    want = CohFDMT(small_config()).execute(dmtlib.pack_baseband(sky, fmt, scale))
    recorded = sky[:, ::-1, :] if descending else sky
    recorded = np.ascontiguousarray(np.conj(recorded) if lsb else recorded)
    mirrored = BasebandFormat(descending=descending, lower_sideband=lsb)
    data = dmtlib.pack_baseband(recorded, fmt, scale)
    np.testing.assert_array_equal(dmtlib.pack_baseband(sky, mirrored, scale), data)
    got = CohFDMT(small_config(format=mirrored)).execute(data)
    np.testing.assert_array_equal(got, want)
    assert "descending" in repr(mirrored) or not descending


def test_estimate_plan_tsamp_remove_dc_and_notch_sliver() -> None:
    cfg = small_config()
    est = CohFDMT.estimate_plan(cfg, 1, backend="cpu")
    eng = CohFDMT(cfg, 1, backend="cpu")
    assert est.plan.block_nsamps == eng.plan.block_nsamps
    assert est.plan.stride_nsamps == eng.plan.stride_nsamps
    assert est.memory == eng.memory_usage
    assert isinstance(est.memory, dmtlib.CohFDMTMemoryUsage)
    assert "CohFDMTPlanEstimate" in repr(est)
    # Double-precision tsamp matches n_p * tbin identically.
    assert est.plan.tsamp == est.plan.n_p * est.plan.tbin

    # Pre-execute block_stats returns clean zeros.
    st0 = eng.block_stats()
    assert st0["nlive"] == 0
    assert not np.any(st0["live"])
    assert not np.any(st0["channel_power"])

    # min_notch_bw_frac auto-kills 80%-notched sliver channels by default.
    raw = dmtlib.pack_baseband(
        dmtlib.simulate_baseband(
            cfg.f_center, cfg.bw_sub, cfg.nsub, eng.block_nsamps, [], 12.0, 7, 1
        ),
        cfg.format,
        1.0,
    )
    freqs = eng.plan.channel_frequencies
    bw_c = eng.plan.bw_chan
    c = eng.plan.nchans // 3
    eng.execute(raw, notch=[(freqs[c] - 0.4 * bw_c, freqs[c] + 0.4 * bw_c)])
    assert eng.block_stats()["live"][c] == 0

    relaxed = CohFDMT(small_config(min_notch_bw_frac=0.0), 1, backend="cpu")
    relaxed.execute(raw, notch=[(freqs[c] - 0.4 * bw_c, freqs[c] + 0.4 * bw_c)])
    assert relaxed.block_stats()["live"][c] == 1

    # remove_dc suppresses ADC DC bin 0 for odd n_p.
    dc_cfg = CohFDMTConfig(400.0, 1.0, 16, 3.0e-6, 10.0, 11.0, remove_dc=True)
    dc_eng = CohFDMT(dc_cfg, 1, backend="cpu")
    keep_eng = CohFDMT(
        CohFDMTConfig(400.0, 1.0, 16, 3.0e-6, 10.0, 11.0, remove_dc=False),
        1,
        backend="cpu",
    )
    v = dmtlib.simulate_baseband(
        dc_cfg.f_center, dc_cfg.bw_sub, dc_cfg.nsub, dc_eng.block_nsamps, [], 6.0, 9, 1
    )
    v_dc = v + np.complex64(30.0 - 20.0j)
    raw_dc = dmtlib.pack_baseband(v_dc, dc_cfg.format, 1.0)
    dc_eng.execute(raw_dc)
    keep_eng.execute(raw_dc)
    assert keep_eng.block_stats()["channel_power"][1, 0] > (
        10.0 * dc_eng.block_stats()["channel_power"][1, 0]
    )


def test_simulate_baseband_fluence_and_periodic_smear() -> None:
    from dmtlib.simulate import generate_dispersed_periodic_signal

    # simulate_baseband conserves fluence for width > 0.
    v = dmtlib.simulate_baseband(
        1400.0, 4.0, 2, 16384, [(10.0, 2e-3, 1000.0, 15e-6)], 0.0, 1, 1
    )
    energies = np.sum(np.abs(v) ** 2, axis=-1)
    np.testing.assert_allclose(energies, 1000.0, rtol=1e-4)

    # generate_dispersed_periodic_signal smears backward toward earlier times:
    # channel 0 peaks strictly BEFORE the un-smeared sine peak at f_min (by
    # -dt_sub/2), and DDMT recovers the injected DM within one grid step.
    nchans, nsamps = 32, 1024
    f_min, f_max, tsamp, dm = 300.0, 400.0, 1e-3, 15.0
    wf_sine = generate_dispersed_periodic_signal(
        nchans, 512, f_min, f_max, dm, tsamp, np.array([10.0]), amplitude=1.0
    )
    # Un-smeared sin(2*pi*10*t) peaks at sample 125; channel 0 spans ~14.2
    # samples backward so its peak shifts ~7 samples earlier (to ~118 < 125).
    ch0_peak = 100 + int(np.argmax(wf_sine[0, 100:150]))
    assert ch0_peak < 125

    freqs = np.arange(1, 25, dtype=np.float64) * 2.0
    wf = generate_dispersed_periodic_signal(
        nchans, nsamps, f_min, f_max, dm, tsamp, freqs, amplitude=1.0
    )
    dm_grid = np.linspace(12.0, 18.0, 121, dtype=np.float64)
    ddmt = dmtlib.DDMT(dmtlib.DDMTPlan(f_min, f_max, nchans, tsamp, dm_grid=dm_grid))
    dmt = ddmt.execute(wf)
    best_dm = float(dm_grid[int(np.argmax(np.max(dmt, axis=1)))])
    assert abs(best_dm - dm) <= 2.0 * float(dm_grid[1] - dm_grid[0])
