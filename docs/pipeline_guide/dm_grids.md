# DM grids

Every engine searches whatever DM trials you give it. `dmt` also generates grids from the
observation and a sensitivity target, in C++ (`dmt/common/dm_grids.hpp`) and Python.

:::{admonition} In short
:class: dmt-summary

- **Start with `generate_dm_grid`.** It aims to keep 95% of the S/N halfway
  between trials.
- **`DDMTFFT`:** pass `piecewise=True`.
- **Coherently dedispersed channels:** pass the same `chan_dm` to the grid and
  to the `FDMTPlan`.
- **Check any grid**, also a hand-made one, with `calculate_snr_loss`.
:::

| Call | Returns |
|---|---|
| `dmt::plans::generate_dm_grid(config, dm_min, dm_max)` | trial DMs by dmt's rule |
| `dmt::plans::generate_levin_dm_grid(config, dm_min, dm_max)` | trial DMs by the Levin rule |
| `dmt::plans::calculate_snr_loss(config, trial_dms, dm_test)` | the S/N a grid loses at any DM |
| `dmtlib.generate_dm_grid`, `dmtlib.generate_levin_dm_grid`, `dmtlib.calculate_snr_loss` | the same, from Python |

Frequencies are in MHz and times (`tsamp`, `pulse_width`) in seconds; DMs are returned in pc cm⁻³
(float64). `FDMTPlan` rounds the trials to integer delays across the band, and `DDMT`, `SDMT` and
`DDMTFFT` require DMs `>= 0`.

## Example

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
import dmtlib

# Parkes UWL, 64 us, unresolved pulses (pulse_width 0), 5% loss.
dms = dmtlib.generate_dm_grid(704.0, 4032.0, 6656, 64e-6, 0.0, 2000.0)
# Coherently dedispersed at DM 413: denser trials around it.
dms_coh = dmtlib.generate_dm_grid(704.0, 4032.0, 6656, 64e-6, 0.0, 2000.0,
                                  chan_dm=413.0)
plan = dmtlib.FDMTPlan(704.0, 4032.0, 6656, 65536, 64e-6, dm_grid=dms_coh,
                       chan_dm=413.0)
# What a Levin grid loses at its midpoints, on the same model.
levin = dmtlib.generate_levin_dm_grid(704.0, 4032.0, 6656, 64e-6, 0.0, 2000.0)
loss = dmtlib.calculate_snr_loss(levin, 0.5 * (levin[1:] + levin[:-1]),
                                 704.0, 4032.0, 6656, 64e-6)
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
#include <dmt/dmt.hpp>

dmt::plans::DMGridConfig cfg;
cfg.f_min       = 704.0;   // MHz
cfg.f_max       = 4032.0;
cfg.nchans      = 6656;
cfg.tsamp       = 64e-6;   // s
cfg.pulse_width = 0.0;     // s; unresolved pulses
cfg.chan_dm     = 413.0;   // coherently dedispersed at DM 413
cfg.max_snr_loss = 0.05;
const auto dms  = dmt::plans::generate_dm_grid(cfg, 0.0, 2000.0);
const std::vector<float> grid(dms.begin(), dms.end());  // plans take float DMs
const dmt::plans::FDMTPlan plan(704.0F, 4032.0F, 6656, 65536, 64e-6F, grid,
                                "valid", /*subband_depth=*/0, cfg.chan_dm);
cfg.chan_dm     = 0.0;     // the Levin rule does not take chan_dm
cfg.piecewise   = true;    // piecewise uniform, for DDMTFFT
const auto pw   = dmt::plans::generate_levin_dm_grid(cfg, 0.0, 2000.0);
```
:::
::::

## Two rules

| | `generate_dm_grid` | `generate_levin_dm_grid` |
| :--- | :--- | :--- |
| Target | a pulse halfway between trials keeps `1 - max_snr_loss` (0.95 by default) of its on-trial S/N, after the boxcar search | pulses broaden by at most `tol` (default 1.25) |
| Band | modelled over every channel, in up to 64 groups | described by its centre, with the sweep as a straight line |
| Very wide bands | holds | trials too far apart (up to about four times on Parkes UWL) |
| Negative DMs | yes, mirroring the positive trials (`FDMT`, `FDMTFFT`) | no |
| `chan_dm`, `kill_mask` | yes | no |
| `tol` | sets `max_snr_loss = 1 - 1/tol` (`tol` > 1) | the rule's own tolerance |

- **`DDMT`, `SDMT`, `DDMTFFT` and `FDMT(..., use_box_smearing=False)`:** pass `box_smearing=False`
  to `generate_dm_grid`.
- **`piecewise=True`** (both rules) gives uniform segments, split where the step halves or doubles,
  each at the smallest step inside it and at least `min_run` trials long. `DDMTFFT` needs it for its
  NUFFT path ([Fourier-domain variants](fourier_variants.md)), and the benchmark suite uses it.
- **Check any grid** with `calculate_snr_loss`: it evaluates the model of `generate_dm_grid`, so a
  hand-made or Levin grid can be held to the same target.

:::{dropdown} What the S/N model includes
:icon: info

- The misalignment a DM error causes in each channel group, the smearing inside the channel and in
  FDMT's level-0 box, the sampling time, the pulse's own width, and the best boxcar width with the
  noise it adds. It never stops short at high DM.
- **Levin** is the classic (2012) rule, as in Heimdall, kept exactly as it is: smearing and sweep are
  both taken at the band centre. On Parkes UWL (704–4032 MHz) the sweep's slope there is 2080 µs per
  unit DM, against a true sweep of 8116.
- **Piecewise grids** never space trials wider than the plain grid, but their trials sit at different
  DMs. Near a coherent `chan_dm`, on plans with far fewer channels than Parkes UWL, the worst-case S/N
  loss can slightly exceed the plain grid's.
:::

:::{dropdown} How close the target holds
:icon: info

The model describes each channel's smeared, box-averaged pulse by a Gaussian of the same width.
Injected pulses on a GPU `FDMTBoxcar` (one-sample pulses halfway between trials, averaged over arrival
phase, DM 100–2000) show how that plays out:

- **Many channels:** conservative. Parkes UWL, MeerKAT L-band and CRYO-PAF L-band lose 0.1–0.65 of
  `max_snr_loss`.
- **Intra-channel smearing dominates** (CRYO-PAF at 512 µs, Parkes HTRU at 64 µs, DM 900–2000): the true
  response is closer to a triangle, which loses S/N faster for small offsets: about 6.5–7% at a 5%
  target and 11% at 10%, but under target at 20%. For a tighter guarantee, ask for a smaller
  `max_snr_loss`.
- **Low DM:** FDMT's integer delays add scatter of their own, where a step is only a few samples.
:::

## Coherently dedispersed data

If the channels were coherently dedispersed to some DM before the filterbank was formed, a pulse at that
DM has no smearing inside a channel, and the smearing elsewhere grows with `|DM - chan_dm|`. Pass the same
`chan_dm` twice:

- **To `generate_dm_grid`:** the trials get dense around it, where pulses are sharpest.
- **To `FDMTPlan(..., chan_dm=413.0)`,** and that plan to `FDMT`, `FDMTBoxcar`, `FDMTFFT` or
  `FDMTFFTBoxcar`. Box smearing then covers only the residual sweep, instead of diluting sharp pulses
  near `chan_dm`, and the noise model follows. It needs `mode="valid"`.

Two things to know:

- **Row times.** FDMT output rows lag the bottom-edge arrival by `plan.level0_causal_delay` samples.
  `FDMTBoxcar` and `FDMTFFTBoxcar` subtract it, so candidate times are the true arrival times.
- **Don't switch box smearing off instead.** On simulated UWL bursts at `chan_dm` 413 that keeps less S/N
  than the default at every DM and width tried.

:::{dropdown} Why the rows lag
:icon: info

Each channel's box covers about `|dt(DM) - dt(chan_dm)|` samples, centred on the channel's arrival. The DM
of a burst isn't known, so below `chan_dm` the coherent filter has over-corrected and part of each channel's
energy arrives after the channel-centre time. To stay causal, every level-0 read is shifted back by one
constant, `plan.level0_causal_delay` samples (39 on Parkes UWL at 64 µs with `chan_dm` 413).
:::

:::{dropdown} How much S/N `chan_dm` keeps
:icon: info

S/N is relative to the ideal `sqrt(nchans * width)`.

- **At `chan_dm`,** for a one-sample pulse at DM 413 on UWL, the `chan_dm` plan keeps 0.58, against 0.52 by
  default. The gap closes at wide pulses.
- **Far from it, or on narrower bands,** it can keep slightly less than the default (UWL at DM 100 and one
  sample: 0.50 against 0.51; CRYO-PAF L-band at DM 413 and four samples: 0.87 against 0.90).
- **The rest of the loss** at one sample is mostly the FDMT tree's integer delay rounding: on CRYO-PAF
  L-band, `FDMTFFT` with fractional delays raises it from 0.62 to 0.71.
:::
