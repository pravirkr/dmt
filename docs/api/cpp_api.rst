C++ API reference
=================

The public headers of ``dmt``, by topic.

Compute Engines (``dmt::algorithms``)
-------------------------------------

.. doxygenclass:: dmt::algorithms::FDMT

.. doxygenclass:: dmt::algorithms::DDMT

.. doxygenclass:: dmt::algorithms::SDMT

.. doxygenclass:: dmt::algorithms::CohFDMT

.. doxygenstruct:: dmt::CohFDMTPlanEstimate

.. doxygenclass:: dmt::algorithms::BasebandDechirp

.. doxygenstruct:: dmt::BasebandDechirpConfig

.. doxygenstruct:: dmt::BasebandDechirpMemoryUsage

.. doxygenclass:: dmt::algorithms::BasebandFilterbank

.. doxygenstruct:: dmt::BasebandFilterbankConfig

.. doxygenstruct:: dmt::BasebandFilterbankMemoryUsage

.. doxygenclass:: dmt::algorithms::FDMTFFT

.. doxygenclass:: dmt::algorithms::DDMTFFT

.. doxygenstruct:: dmt::algorithms::DDMTFFTOptions

.. doxygenenum:: dmt::algorithms::DDMTFFTMethod

.. doxygenstruct:: dmt::algorithms::FDMTSubbandView

.. doxygenstruct:: dmt::algorithms::FDMTSubbandDeviceView

.. doxygenstruct:: dmt::algorithms::FDMTMemoryUsage

.. doxygenenum:: dmt::BeamStorage

.. doxygenclass:: dmt::BeamState

.. doxygenstruct:: dmt::algorithms::FDMTMemoryEstimate

.. doxygenstruct:: dmt::algorithms::DDMTMemoryUsage

.. doxygenstruct:: dmt::algorithms::DDMTMemoryEstimate

.. doxygenstruct:: dmt::algorithms::DDMTFFTMemoryUsage

.. doxygenstruct:: dmt::algorithms::DDMTFFTMemoryEstimate

.. doxygenvariable:: dmt::algorithms::kFDMTAutoFuse

.. doxygenvariable:: dmt::algorithms::kFDMTDefaultMaxMemory

.. doxygenvariable:: dmt::algorithms::kDDMTDefaultMaxMemory

.. doxygenvariable:: dmt::algorithms::kDDMTFFTDefaultMaxMemory

Candidate Search (``FDMTBoxcar``, ``FDMTFFTBoxcar``, ``CohFDMTBoxcar``)
-----------------------------------------------------------------------

.. doxygenclass:: dmt::algorithms::FDMTBoxcar

.. doxygenclass:: dmt::algorithms::FDMTFFTBoxcar

.. doxygenclass:: dmt::algorithms::CohFDMTBoxcar

.. doxygenstruct:: dmt::CohFDMTBoxcarConfig

.. doxygenstruct:: dmt::CohFDMTBoxcarMemoryUsage

.. doxygenstruct:: dmt::CohFDMTBoxcarPlanEstimate

.. doxygenstruct:: dmt::algorithms::FDMTBoxcarMemoryUsage

.. doxygenstruct:: dmt::algorithms::FDMTBoxcarMemoryEstimate

.. doxygenfile:: candidate.hpp

.. doxygenstruct:: dmt::plans::BoxcarPlanePlan

.. doxygenfunction:: dmt::plans::generate_box_width_trials

Backends (``dmt/common/backend.hpp``)
-------------------------------------

.. doxygenfile:: backend.hpp

FFT settings (``dmt/common/fft_config.hpp``)
--------------------------------------------

.. doxygenfile:: fft_config.hpp

Plans & Geometry (``dmt::plans``)
---------------------------------

.. doxygenclass:: dmt::plans::FDMTPlan

.. doxygenclass:: dmt::plans::DDMTPlan

.. doxygenclass:: dmt::plans::CohFDMTPlan

.. doxygenfile:: baseband.hpp

.. doxygenstruct:: dmt::plans::CohFDMTMemoryUsage

.. doxygenstruct:: dmt::plans::FDMTComplexity

.. doxygenstruct:: dmt::plans::FDMTShape

.. doxygenstruct:: dmt::plans::FDMTCoord

.. doxygenstruct:: dmt::plans::FDMTCoordGrid

.. doxygenstruct:: dmt::plans::FDMTLevel0Box

.. doxygenstruct:: dmt::plans::FDMTPlanContainer

.. doxygenstruct:: dmt::plans::DDMTPlanContainer

.. doxygenstruct:: dmt::plans::DMGridConfig

.. doxygenstruct:: dmt::plans::LevinConfig

.. doxygenfunction:: dmt::plans::generate_dm_grid

.. doxygenfunction:: dmt::plans::generate_levin_dm_grid

.. doxygenfunction:: dmt::plans::calculate_snr_loss

High-Level Convenience Functions
--------------------------------

.. doxygenfunction:: dmt::algorithms::compute_fdmt(std::span<const float>, float, float, SizeType, SizeType, float, IndexType, IndexType, SizeType, bool, std::string_view, Exec, SizeType)

.. doxygenfunction:: dmt::algorithms::compute_fdmt(std::span<const float>, float, float, SizeType, SizeType, float, const std::vector<IndexType>&, bool, std::string_view, Exec, SizeType)

.. doxygenfunction:: dmt::algorithms::compute_fdmt(std::span<const float>, float, float, SizeType, SizeType, float, const std::vector<float>&, bool, std::string_view, Exec, SizeType)

.. doxygenfunction:: dmt::algorithms::compute_fdmt_fft(std::span<const float>, float, float, SizeType, SizeType, float, IndexType, IndexType, SizeType, bool, std::string_view, Exec, SizeType, bool)

.. doxygenfunction:: dmt::algorithms::compute_fdmt_fft(std::span<const float>, float, float, SizeType, SizeType, float, const std::vector<IndexType>&, bool, std::string_view, Exec, SizeType, bool)

.. doxygenfunction:: dmt::algorithms::compute_fdmt_fft(std::span<const float>, float, float, SizeType, SizeType, float, const std::vector<float>&, bool, std::string_view, Exec, SizeType, bool)

.. doxygenfunction:: dmt::algorithms::add_frb_track

Types (``dmt/common/types.hpp``)
--------------------------------

.. doxygenfile:: types.hpp

Build information (``dmt/common/build_info.hpp``)
-------------------------------------------------

.. doxygenfile:: build_info.hpp

Simulation utilities (``dmt::utils``, ``dmt/utils/simulate.hpp``)
-----------------------------------------------------------------

.. doxygenfile:: simulate.hpp

Logging (``dmt/common/logging.hpp``)
------------------------------------

.. doxygenenum:: dmt::LogLevel

.. doxygenfunction:: dmt::set_log_level

.. doxygenfunction:: dmt::get_log_level
