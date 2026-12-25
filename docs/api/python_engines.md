# Engines

Incoherent dedispersion of a waterfall. For coherent dedispersion see
[baseband](python_baseband.md).

## Transforms

```{eval-rst}
.. autoclass:: dmtlib.FDMT
   :members:
   :undoc-members:

.. autoclass:: dmtlib.FDMTFFT
   :members:
   :undoc-members:

.. autoclass:: dmtlib.DDMT
   :members:
   :undoc-members:

.. autoclass:: dmtlib.SDMT
   :members:
   :undoc-members:

.. autoclass:: dmtlib.DDMTFFT
   :members:
   :undoc-members:
```

## One-call functions

`dedisperse` turns a whole waterfall into complete time series; `compute_fdmt`
and `compute_fdmt_fft` run one transform without keeping an engine.

```{eval-rst}
.. autofunction:: dmtlib.dedisperse

.. autoclass:: dmtlib.Dedispersed
   :members:

.. autofunction:: dmtlib.dispersion_delay

.. autofunction:: dmtlib.compute_fdmt

.. autofunction:: dmtlib.compute_fdmt_fft
```

## Many beams

```{eval-rst}
.. autoclass:: dmtlib.BeamState
   :members:
   :undoc-members:

.. autoclass:: dmtlib.BeamStorage
   :members:
   :undoc-members:
```
