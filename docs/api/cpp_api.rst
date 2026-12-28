C++ API reference
=================

Include ``<dmt/dmt.hpp>``. The public headers of ``dmt``, by topic:

- :doc:`Engines <cpp_engines>`: ``FDMT``, ``FDMTFFT``, ``DDMT``, ``SDMT``,
  ``DDMTFFT``, one-call dedispersion, and ``BeamState`` for many beams.
- :doc:`Candidate search <cpp_search>`: ``FDMTBoxcar``, ``FDMTFFTBoxcar``,
  ``CohFDMTBoxcar`` and the candidates they return.
- :doc:`Baseband <cpp_baseband>`: ``CohFDMT``, ``BasebandDechirp`` and
  ``BasebandFilterbank``.
- :doc:`Plans and DM grids <cpp_plans>`: plans and trial grids.
- :doc:`Memory usage <cpp_memory>`: what each engine holds or would hold.
- :doc:`Utilities <cpp_utilities>`: backends, FFT planner, types, build
  information, simulation and logging.

.. toctree::
   :hidden:

   cpp_engines
   cpp_search
   cpp_baseband
   cpp_plans
   cpp_memory
   cpp_utilities
