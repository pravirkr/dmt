# Candidate search

Engines that run a transform and a boxcar search together and return
candidates.

## Engines

```{eval-rst}
.. autoclass:: dmtlib.FDMTBoxcar
   :members:
   :undoc-members:

.. autoclass:: dmtlib.FDMTFFTBoxcar
   :members:
   :undoc-members:

.. autoclass:: dmtlib.CohFDMTBoxcar
   :members:
   :undoc-members:
```

## Settings and results

```{eval-rst}
.. autoclass:: dmtlib.BoxcarConfig
   :members:
   :undoc-members:

.. autoclass:: dmtlib.CohFDMTBoxcarConfig
   :members:
   :undoc-members:

.. autoclass:: dmtlib.BoxcarResult
   :members:
   :undoc-members:

.. autoclass:: dmtlib.BoxcarPlanePlan
   :members:
   :undoc-members:

.. autoclass:: dmtlib.CohFDMTBoxcarPlanEstimate
   :members:
   :undoc-members:

.. autoclass:: dmtlib.PeakFindingMode
   :members:
   :undoc-members:

.. autoclass:: dmtlib.OverflowPolicy
   :members:
   :undoc-members:

.. autoclass:: dmtlib.BoxcarScreenMode
   :members:
   :undoc-members:

.. autodata:: dmtlib.CANDIDATE_FLAG_STAGGERED

.. autodata:: dmtlib.CANDIDATE_FLAG_MASK_TRANSITION

.. autodata:: dmtlib.CANDIDATE_FLAG_TRAPEZOID

.. autofunction:: dmtlib.generate_box_width_trials
```
