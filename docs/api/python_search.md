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

.. py:data:: dmtlib.CANDIDATE_FLAG_STAGGERED
   :value: 1

   Bit of a candidate's ``flags``: it was found in a staggered subband.

.. py:data:: dmtlib.CANDIDATE_FLAG_MASK_TRANSITION
   :value: 2

   Bit of a candidate's ``flags``: the kill mask changed under it, so its S/N is
   conservative.

.. py:data:: dmtlib.CANDIDATE_FLAG_TRAPEZOID
   :value: 4

   Bit of a candidate's ``flags``: it was found with a trapezoid kernel.

.. autofunction:: dmtlib.generate_box_width_trials
```
