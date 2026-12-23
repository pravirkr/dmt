#pragma once

/**
 * @file dmt.hpp
 * @brief Main entry point for the Dispersion Measure Transform (DMT) C++
 * library.
 *
 * This header aggregates the core algorithms, execution plans, common types,
 * and simulation utilities provided by DMT. Every algorithm is one class whose
 * backend (CPU, CUDA, ...) is chosen at construction with dmt::Exec; see
 * dmt::available_backends().
 * - Incoherent Fast Dispersion Measure Transform (FDMT): @ref
 * dmt::algorithms::FDMT
 * - FDMT with a fused boxcar candidate search: @ref
 * dmt::algorithms::FDMTBoxcar (and @ref dmt::algorithms::FDMTFFTBoxcar),
 * configured by @ref dmt::BoxcarConfig and returning @ref dmt::RawCandidate
 * - Direct Dedispersion Transform (DDMT): @ref dmt::algorithms::DDMT
 * - Subband Direct Dedispersion Transform (SDMT): @ref dmt::algorithms::SDMT
 * - Coherent Fast Dispersion Measure Transform (CFDMT): @ref
 * dmt::algorithms::CohFDMT (and boxcar candidate search @ref
 * dmt::algorithms::CohFDMTBoxcar)
 * - Coherent baseband pre-dechirp and channelisation stages: @ref
 * dmt::algorithms::BasebandDechirp and @ref dmt::algorithms::BasebandFilterbank
 * - Fourier-Shift FDMT with exact fractional delays (FDMT-FFT): @ref
 * dmt::algorithms::FDMTFFT
 * - Fourier-Shift direct dedispersion with exact fractional delays
 * (DDMT-FFT): @ref dmt::algorithms::DDMTFFT
 * - Execution Plans and Grid Generators: @ref dmt::plans::FDMTPlan, @ref
 * dmt::plans::DDMTPlan, @ref dmt::plans::CohFDMTPlan, @ref
 * dmt::plans::generate_dm_grid, @ref dmt::plans::generate_levin_dm_grid, @ref
 * dmt::plans::calculate_snr_loss
 * - Simulation utilities: @ref dmt::utils::generate_pure_frb, @ref
 * dmt::utils::simulate_baseband, @ref dmt::utils::pack_baseband
 */

// Import common types and constants
#include "common/backend.hpp"      // IWYU pragma: export
#include "common/baseband.hpp"     // IWYU pragma: export
#include "common/beam_state.hpp"   // IWYU pragma: export
#include "common/boxcar_plans.hpp" // IWYU pragma: export
#include "common/build_info.hpp"   // IWYU pragma: export
#include "common/candidate.hpp"    // IWYU pragma: export
#include "common/dm_grids.hpp"     // IWYU pragma: export
#include "common/fft_config.hpp"   // IWYU pragma: export
#include "common/logging.hpp"      // IWYU pragma: export
#include "common/plans.hpp"        // IWYU pragma: export
#include "common/types.hpp"        // IWYU pragma: export
#include "utils/simulate.hpp"      // IWYU pragma: export

// Include headers for each algorithm
#include "algorithms/baseband_dechirp.hpp"    // IWYU pragma: export
#include "algorithms/baseband_filterbank.hpp" // IWYU pragma: export
#include "algorithms/cfdmt.hpp"               // IWYU pragma: export
#include "algorithms/cfdmt_boxcar.hpp"        // IWYU pragma: export
#include "algorithms/ddmt.hpp"                // IWYU pragma: export
#include "algorithms/ddmt_fft.hpp"            // IWYU pragma: export
#include "algorithms/fdmt.hpp"                // IWYU pragma: export
#include "algorithms/fdmt_boxcar.hpp"         // IWYU pragma: export
#include "algorithms/fdmt_fft.hpp"            // IWYU pragma: export
#include "algorithms/fdmt_fft_boxcar.hpp"     // IWYU pragma: export
#include "algorithms/sdmt.hpp"                // IWYU pragma: export
