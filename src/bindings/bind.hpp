#pragma once

#include <pybind11/pybind11.h>

namespace dmt {

// Each function registers one public surface of libdmt.
void bind_beam_state(pybind11::module_& mod);
void bind_plans(pybind11::module_& mod);
void bind_fdmt_boxcar(pybind11::module_& mod);
void bind_fdmt(pybind11::module_& mod);
void bind_cfdmt(pybind11::module_& mod);
void bind_ddmt(pybind11::module_& mod);
void bind_ddmt_fft(pybind11::module_& mod);

} // namespace dmt
