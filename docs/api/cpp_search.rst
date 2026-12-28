Candidate search
================

Engines that run a transform and a boxcar search together and return candidates.

Destructors, copies and moves are not listed.

Engines
-------

.. doxygenclass:: dmt::algorithms::FDMTBoxcar

.. doxygenclass:: dmt::algorithms::FDMTFFTBoxcar

.. doxygenclass:: dmt::algorithms::CohFDMTBoxcar

Settings
--------

.. doxygenstruct:: dmt::BoxcarConfig

.. doxygenenum:: dmt::PeakFindingMode

.. doxygenenum:: dmt::OverflowPolicy

.. doxygenenum:: dmt::BoxcarScreenMode

.. doxygenstruct:: dmt::CohFDMTBoxcarConfig

.. doxygenstruct:: dmt::CohFDMTBoxcarPlanEstimate

.. doxygenstruct:: dmt::plans::BoxcarPlanePlan

.. doxygenfunction:: dmt::plans::generate_box_width_trials

Candidates
----------

.. doxygenstruct:: dmt::RawCandidate

.. doxygenvariable:: dmt::kCandidateFlagStaggered

.. doxygenvariable:: dmt::kCandidateFlagMaskTransition

.. doxygenvariable:: dmt::kCandidateFlagTrapezoid

.. doxygenstruct:: dmt::CandidateCounts

.. doxygenstruct:: dmt::CandidateResultView

.. doxygenstruct:: dmt::CandidateDeviceResultView
