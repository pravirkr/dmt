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

```{eval-rst}
.. automodule:: dmtlib.sensitivity
   :members:
   :undoc-members:
```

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

## Memory usage

```{eval-rst}
.. autoexception:: dmtlib.MemoryBudgetError
   :members:
   :undoc-members:

.. autoclass:: dmtlib.FDMTMemoryUsage
   :members:
   :undoc-members:

.. autoclass:: dmtlib.FDMTMemoryEstimate
   :members:
   :undoc-members:

.. autoclass:: dmtlib.DDMTMemoryUsage
   :members:
   :undoc-members:

.. autoclass:: dmtlib.DDMTMemoryEstimate
   :members:
   :undoc-members:

.. autoclass:: dmtlib.DDMTFFTMemoryUsage
   :members:
   :undoc-members:

.. autoclass:: dmtlib.DDMTFFTMemoryEstimate
   :members:
   :undoc-members:

.. autoclass:: dmtlib.FDMTBoxcarMemoryUsage
   :members:
   :undoc-members:

.. autoclass:: dmtlib.FDMTBoxcarMemoryEstimate
   :members:
   :undoc-members:

.. autoclass:: dmtlib.CohFDMTMemoryUsage
   :members:
   :undoc-members:

.. autoclass:: dmtlib.CohFDMTBoxcarMemoryUsage
   :members:
   :undoc-members:

.. autoclass:: dmtlib.BasebandDechirpMemoryUsage
   :members:
   :undoc-members:

.. autoclass:: dmtlib.BasebandFilterbankMemoryUsage
   :members:
   :undoc-members:
```
