Engines
=======

Incoherent dedispersion of a waterfall. For coherent dedispersion see
:doc:`baseband <cpp_baseband>`.

Destructors, copies and moves are not listed.

Transforms
----------

.. doxygenclass:: dmt::algorithms::FDMT

.. doxygenvariable:: dmt::algorithms::kFDMTAutoFuse

.. doxygenclass:: dmt::algorithms::FDMTFFT

.. doxygenclass:: dmt::algorithms::DDMT

.. doxygenclass:: dmt::algorithms::SDMT

.. doxygenclass:: dmt::algorithms::DDMTFFT

.. doxygenstruct:: dmt::algorithms::DDMTFFTOptions

.. doxygenenum:: dmt::algorithms::DDMTFFTMethod

Stepper views
-------------

.. doxygenstruct:: dmt::algorithms::FDMTSubbandView

.. doxygenstruct:: dmt::algorithms::FDMTSubbandDeviceView

Many beams
----------

.. doxygenclass:: dmt::BeamState

.. doxygenenum:: dmt::BeamStorage

One-call functions
------------------

.. doxygenfunction:: dmt::algorithms::compute_fdmt(std::span<const float>, float, float, SizeType, SizeType, float, IndexType, IndexType, SizeType, bool, std::string_view, Exec, SizeType)

.. doxygenfunction:: dmt::algorithms::compute_fdmt(std::span<const float>, float, float, SizeType, SizeType, float, const std::vector<IndexType>&, bool, std::string_view, Exec, SizeType)

.. doxygenfunction:: dmt::algorithms::compute_fdmt(std::span<const float>, float, float, SizeType, SizeType, float, const std::vector<float>&, bool, std::string_view, Exec, SizeType)

.. doxygenfunction:: dmt::algorithms::compute_fdmt_fft(std::span<const float>, float, float, SizeType, SizeType, float, IndexType, IndexType, SizeType, bool, std::string_view, Exec, SizeType, bool)

.. doxygenfunction:: dmt::algorithms::compute_fdmt_fft(std::span<const float>, float, float, SizeType, SizeType, float, const std::vector<IndexType>&, bool, std::string_view, Exec, SizeType, bool)

.. doxygenfunction:: dmt::algorithms::compute_fdmt_fft(std::span<const float>, float, float, SizeType, SizeType, float, const std::vector<float>&, bool, std::string_view, Exec, SizeType, bool)
