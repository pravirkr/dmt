#include <exception>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>

#include "dmt/common/build_info.hpp"
#include "dmt/common/types.hpp"

#include "bindings/bind.hpp"
#include "dlpack_utils.hpp"
#include "pybind_utils.hpp"

namespace py = pybind11;

PYBIND11_MODULE(libdmt, mod) { // NOLINT
    mod.doc() = R"doc(
    Python bindings for the Dispersion Measure Transform library.

    This extension module is imported as ``dmtlib.libdmt``. The public
    classes are also re-exported from the ``dmtlib`` package: the transforms
    (``FDMT``, ``FDMTFFT``, ``DDMT``, ``SDMT``, ``DDMTFFT``, ``CohFDMT``) and
    their plans, the boxcar searches (``FDMTBoxcar``, ``FDMTFFTBoxcar``,
    ``CohFDMTBoxcar``) and the baseband stages (``BasebandFilterbank``,
    ``BasebandDechirp``). Each class runs on the backend given by its
    ``backend=`` keyword; :func:`available_backends` lists the backends in
    this build.
    )doc";

    dmt::bind_logging(mod);
    py::module_::import("atexit").attr("register")(
        py::cpp_function([] { dmt::drain_deferred_dlpack(); }));

    static PyObject* mem_budget_exc = PyErr_NewExceptionWithDoc(
        "dmtlib.libdmt.MemoryBudgetError",
        "Raised when a configuration requires more memory than its "
        "``max_memory_bytes`` budget allows (subclasses ``ValueError``; "
        "carries ``required_bytes`` and ``budget_bytes``).",
        PyExc_ValueError, nullptr);
    if (mem_budget_exc == nullptr) {
        throw py::error_already_set();
    }
    mod.add_object("MemoryBudgetError", py::handle(mem_budget_exc));
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) {
                std::rethrow_exception(std::move(p));
            }
        } catch (const dmt::MemoryBudgetError& e) {
            py::object exc_type =
                py::reinterpret_borrow<py::object>(mem_budget_exc);
            py::object err             = exc_type(e.what());
            err.attr("required_bytes") = e.required_bytes();
            err.attr("budget_bytes")   = e.budget_bytes();
            PyErr_SetObject(mem_budget_exc, err.ptr());
        }
    });
    mod.def(
        "available_backends",
        [] {
            std::vector<std::string> names;
            for (const auto b : dmt::available_backends()) {
                names.emplace_back(dmt::to_string(b));
            }
            return names;
        },
        R"doc(
        Backends compiled into this build, e.g. ``['cpu']`` or
        ``['cpu', 'cuda']``. Pass one as ``backend=`` to an algorithm class.
        )doc");
    mod.def(
        "build_info",
        [] {
            const auto& b = dmt::build_info();
            py::dict d;
            d["version"]    = std::string(b.version);
            d["git_sha"]    = std::string(b.git_sha);
            d["git_dirty"]  = b.git_dirty;
            d["compiler"]   = std::string(b.compiler);
            d["cxx_flags"]  = std::string(b.cxx_flags);
            d["build_type"] = std::string(b.build_type);
            d["gpu"]        = std::string(b.gpu);
            d["fftw"]       = std::string(b.fftw);
            d["openmp"]     = std::string(b.openmp);
            return d;
        },
        R"doc(
        Identity of the compiled extension: version, git commit (``git_sha``,
        ``git_dirty``), compiler and flags, build type, GPU toolkit, FFTW and
        OpenMP versions. Store it with any result produced by this build.
        )doc");
    dmt::bind_beam_state(mod);
    dmt::bind_plans(mod);
    dmt::bind_fdmt(mod);
    dmt::bind_fdmt_boxcar(mod);
    dmt::bind_cfdmt(mod);
    dmt::bind_ddmt(mod);
    dmt::bind_ddmt_fft(mod);
}
