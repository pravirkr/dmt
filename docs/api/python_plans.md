# Plans, grids and utilities

## Plans

```{eval-rst}
.. autoclass:: dmtlib.FDMTPlan
   :members:
   :undoc-members:

.. autoclass:: dmtlib.DDMTPlan
   :members:
   :undoc-members:

.. autoclass:: dmtlib.FDMTComplexity
   :members:
   :undoc-members:

.. autoclass:: dmtlib.LevinConfig
   :members:
   :undoc-members:
```

## DM grids (`dmtlib.grid`)

```{eval-rst}
.. automodule:: dmtlib.grid
   :members:
   :undoc-members:
```

## Channel order

```{eval-rst}
.. autofunction:: dmtlib.sigproc_band

.. autofunction:: dmtlib.to_ascending

.. autoclass:: dmtlib.Band
   :members:
```

## Simulation (`dmtlib.simulate`)

```{eval-rst}
.. automodule:: dmtlib.simulate
   :members:
   :undoc-members:
```

```{eval-rst}
.. autofunction:: dmtlib.add_frb_track
```

## Sensitivity (`dmtlib.sensitivity`)

An analysis module that measures how much S/N each incoherent engine recovers for
an ideal pulse exactly on a trial DM. It is not needed to run a search. It loads on
first use, and `help(dmtlib.sensitivity)` describes its functions.

## FFT planner (CPU)

```{eval-rst}
.. autoclass:: dmtlib.FFTPlanner

.. autofunction:: dmtlib.set_fft_planner

.. autofunction:: dmtlib.get_fft_planner

.. autofunction:: dmtlib.import_fft_wisdom

.. autofunction:: dmtlib.export_fft_wisdom

.. autofunction:: dmtlib.forget_fft_wisdom
```

## Logging

```{eval-rst}
.. autofunction:: dmtlib.set_log_level

.. autofunction:: dmtlib.get_log_level
```
