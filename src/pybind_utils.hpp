#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <dlpack/dlpack.h>
#include <fmt/format.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/logging.hpp"
#include "dmt/common/types.hpp"

/// Shared pieces of the bindings. A binding converts its Python arguments
/// first and then releases the GIL for the C++ call.
namespace dmt {

namespace py = pybind11;

/// `seq` (an rvalue) as a NumPy array that owns it, without a copy.
template <typename Sequence>
inline py::array_t<typename Sequence::value_type> as_pyarray(Sequence&& seq) {
    static_assert(!std::is_lvalue_reference_v<Sequence>);
    auto owned       = std::make_unique<Sequence>(std::forward<Sequence>(seq));
    const auto size  = owned->size();
    const auto* data = owned->data();
    const py::capsule capsule(owned.get(), [](void* p) {
        std::unique_ptr<Sequence>(static_cast<Sequence*>(p)); // NOLINT
    });
    owned.release(); // NOLINT(bugprone-unused-return-value): capsule owns it
    return py::array(size, data, capsule);
}

/// A one-shot transform as execute() returns it, without a copy: (ndms,
/// nsamps) for a 2-D input, (nbeams, ndms, nsamps) for a 3-D one.
template <typename Plan>
py::array_t<float> dmt_as_pyarray(std::vector<float>&& dmt,
                                  const Plan& plan,
                                  const py::array& waterfall) {
    std::vector<py::ssize_t> shape{
        static_cast<py::ssize_t>(plan.get_dmt_ndms()),
        static_cast<py::ssize_t>(plan.get_dmt_nsamps())};
    if (waterfall.ndim() == 3) {
        shape.insert(shape.begin(), waterfall.shape(0));
    }
    return as_pyarray(std::move(dmt)).reshape(shape);
}

template <typename Sequence>
inline py::array_t<typename Sequence::value_type>
as_pyarray_ref(const Sequence& seq) {
    auto size        = seq.size();
    const auto* data = seq.data();
    return py::array_t<typename Sequence::value_type>(size, data);
}

template <typename T>
inline py::list
as_listof_pyarray(const std::vector<std::vector<T>>& vec_of_vecs) {
    py::list result;
    for (const auto& inner : vec_of_vecs) {
        result.append(
            py::array_t<T>(static_cast<ssize_t>(inner.size()), inner.data()));
    }
    return result;
}

/// "float32", "uint8", ...: NumPy's name of dtype T.
template <typename T> std::string numpy_dtype_name() {
    return py::str(py::dtype::of<T>()).cast<std::string>();
}

/// Strict zero-copy host array check: requires exact native dtype T (raises
/// TypeError otherwise) and C-contiguous layout (raises ValueError otherwise).
/// Never silently casts or copies.
template <typename T>
inline py::array_t<T, py::array::c_style>
require_contiguous_array(const py::array& arr, std::string_view context) {
    if (!arr.dtype().equal(py::dtype::of<T>())) {
        throw py::type_error(fmt::format(
            "{}: expected dtype {}, got {}", context, numpy_dtype_name<T>(),
            py::str(arr.dtype()).cast<std::string>()));
    }
    if ((arr.flags() & py::array::c_style) == 0) {
        throw py::value_error(
            fmt::format("{}: input array must be C-contiguous", context));
    }
    return py::array_t<T, py::array::c_style>::ensure(arr);
}

/// A trial grid from a 1-D array (any stride) or a sequence: delays (integer
/// T, which rejects other dtypes) or DMs.
template <typename T>
std::vector<T> extract_grid(const py::object& obj, std::string_view name) {
    constexpr bool kInteger = std::is_integral_v<T>;
    std::vector<T> result;
    if (py::isinstance<py::array>(obj)) {
        const char kind = py::reinterpret_borrow<py::array>(obj).dtype().kind();
        if (kInteger && kind != 'i' && kind != 'u') {
            throw py::value_error(fmt::format(
                "{} must have an integer dtype (got non-integer array)", name));
        }
        const auto arr =
            py::array_t<T, py::array::c_style | py::array::forcecast>::ensure(
                obj);
        if (!arr) {
            throw py::value_error(
                fmt::format("{} could not be converted to 1D {} array", name,
                            kInteger ? "integer" : "float"));
        }
        if (arr.ndim() != 1) {
            throw py::value_error(fmt::format("{} must be a 1D array", name));
        }
        result.assign(arr.data(), arr.data() + arr.size());
    } else if (py::isinstance<py::sequence>(obj)) {
        const auto seq = py::reinterpret_borrow<py::sequence>(obj);
        result.reserve(seq.size());
        for (const auto& item : seq) {
            try {
                result.push_back(item.cast<T>());
            } catch (const py::cast_error&) {
                throw py::value_error(
                    fmt::format("{} must hold {}", name,
                                kInteger ? "integers" : "numbers"));
            }
        }
    } else {
        throw py::value_error(
            fmt::format("{} must be a list, tuple, or 1D array", name));
    }
    return result;
}

/// `obj.__dlpack_device__()` as (DLDeviceType, device id), if it has one;
/// id -1 if it reports a type only.
inline std::optional<std::pair<int, int>> dlpack_device_of(py::handle obj) {
    if (!py::hasattr(obj, "__dlpack_device__")) {
        return std::nullopt;
    }
    try {
        const auto dev = py::tuple(obj.attr("__dlpack_device__")());
        if (dev.empty()) {
            return std::nullopt;
        }
        return std::pair{dev[0].cast<int>(),
                         dev.size() > 1 ? dev[1].cast<int>() : -1};
    } catch (const py::error_already_set&) {
        return std::nullopt;
    } catch (const py::cast_error&) {
        return std::nullopt;
    }
}

/// Whether `obj` holds device memory by its attributes: rejected where an
/// argument is read on the host (some arrays, like Numba's, would otherwise
/// copy themselves to the host silently).
inline bool is_device_array(py::handle obj) {
    if (py::hasattr(obj, "__cuda_array_interface__")) {
        return true;
    }
    if (py::isinstance<py::array>(obj)) {
        return false;
    }
    const auto dev = dlpack_device_of(obj);
    return dev && dev->first != kDLCPU && dev->first != kDLCUDAHost &&
           dev->first != kDLROCMHost;
}

/// A keep mask on the host as 0/1 bytes: nonzero keeps (stored as 1) and 0
/// drops. The value is tested before any narrowing, so 256 or -1 cannot wrap
/// to 0, and floats are rejected rather than truncated. At most `max_ndim`
/// (1 or 2) dimensions; None and an empty mask give an empty array.
inline py::array_t<uint8_t, py::array::c_style>
host_keep_mask(const py::object& obj, std::string_view what, int max_ndim) {
    const char* rank = max_ndim == 1 ? "1-D" : "1-D or 2-D";
    if (obj.is_none()) {
        return {};
    }
    if (is_device_array(obj)) {
        throw py::type_error(fmt::format("{} must be a host array (NumPy or a "
                                         "sequence), got a device array",
                                         what));
    }
    const auto arr = py::array::ensure(obj);
    if (!arr) {
        throw py::type_error(
            fmt::format("{} must be a {} bool or integer array", what, rank));
    }
    if (arr.size() == 0 && (max_ndim > 1 || arr.ndim() == 1)) {
        return {};
    }
    const char kind = arr.dtype().kind();
    if (kind != 'b' && kind != 'i' && kind != 'u') {
        throw py::type_error(fmt::format(
            "{} must be a {} bool or integer array (e.g. uint8 0/1), got "
            "dtype {}",
            what, rank, py::str(arr.dtype()).cast<std::string>()));
    }
    if (arr.ndim() < 1 || arr.ndim() > max_ndim) {
        throw py::value_error(fmt::format("{} must be {}, got {} dimensions",
                                          what, rank, arr.ndim()));
    }
    return py::array_t<uint8_t, py::array::c_style | py::array::forcecast>(
        arr.attr("astype")(py::dtype::of<bool>()));
}

/// Per-channel kill mask: None (no mask), or a 1-D bool or integer array or
/// sequence.
inline std::vector<uint8_t> extract_kill_mask(const py::object& obj) {
    const auto keep = host_keep_mask(obj, "kill_mask", 1);
    return {keep.data(), keep.data() + keep.size()};
}

/// Calls `build(grid)` with the custom trial grid given: integer delays from
/// `dt_grid` or DMs from `dm_grid`, exactly one of them.
template <typename Build>
auto with_custom_grid(const py::object& dt_grid,
                      const py::object& dm_grid,
                      Build&& build) {
    if (dt_grid.is_none() == dm_grid.is_none()) {
        throw py::value_error(dt_grid.is_none()
                                  ? "Either dt_grid or dm_grid must be provided"
                                  : "Cannot provide both dt_grid and dm_grid");
    }
    return dm_grid.is_none()
               ? build(extract_grid<IndexType>(dt_grid, "dt_grid"))
               : build(extract_grid<float>(dm_grid, "dm_grid"));
}

/// Rejects overlapping byte ranges `[in_ptr, in_ptr + in_bytes)` and
/// `[out_ptr, out_ptr + out_bytes)` (host pointers or same-device GPU
/// pointers). Empty ranges never overlap.
inline void check_disjoint_bytes(const void* in_ptr,
                                 SizeType in_bytes,
                                 const void* out_ptr,
                                 SizeType out_bytes,
                                 std::string_view name) {
    if (in_bytes == 0 || out_bytes == 0 || in_ptr == nullptr ||
        out_ptr == nullptr) {
        return;
    }
    const auto a0 = reinterpret_cast<std::uintptr_t>(in_ptr);
    const auto b0 = reinterpret_cast<std::uintptr_t>(out_ptr);
    const bool overlap =
        (a0 <= b0) ? ((b0 - a0) < in_bytes) : ((a0 - b0) < out_bytes);
    if (overlap) {
        throw py::value_error(
            fmt::format("{}: out must not overlap input", name));
    }
}

/// Bytes of `n` samples packed at `nbits` (1, 2, 4, 8 or 16); 0 for any
/// other nbits, which the engines reject themselves.
inline SizeType packed_bytes(SizeType n, SizeType nbits) noexcept {
    switch (nbits) {
    case 1:
    case 2:
    case 4:
    case 8:
    case 16:
        return ((n * nbits) + 7) / 8;
    default:
        return 0;
    }
}

/// The extents of a NumPy array.
inline std::span<const py::ssize_t> shape_of(const py::array& arr) {
    return {arr.shape(), static_cast<SizeType>(arr.ndim())};
}

/// Checks an input's extents: (rows, cols) for an instance of one beam, or
/// (nbeams, rows, cols). `cols` == 0 accepts any length (a block length the
/// call chooses). `axes` names the two inner axes, e.g. "nchans, nsamps".
/// A transposed array with the right number of elements (a time-major
/// (nsamps, nchans) filterbank) is rejected here instead of being read as
/// channel-major: raises ValueError.
template <typename Extent>
inline void check_input_shape(std::string_view what,
                              std::string_view name,
                              std::span<const Extent> shape,
                              SizeType nbeams,
                              SizeType rows,
                              SizeType cols,
                              std::string_view axes) {
    const auto ndim = shape.size();
    bool ok         = ndim == 2 || ndim == 3;
    if (ok) {
        ok = (ndim == 2) ? nbeams == 1 : std::cmp_equal(shape[0], nbeams);
    }
    if (ok) {
        ok = std::cmp_equal(shape[ndim - 2], rows) &&
             (cols == 0 || std::cmp_equal(shape[ndim - 1], cols));
    }
    if (ok) {
        return;
    }
    std::string got;
    for (SizeType i = 0; i < ndim; ++i) {
        got += fmt::format("{}{}", i == 0 ? "" : ", ", shape[i]);
    }
    const auto inner = cols == 0 ? fmt::format("{}, *", rows)
                                 : fmt::format("{}, {}", rows, cols);
    const auto want = nbeams == 1 ? fmt::format("({}) or (1, {})", inner, inner)
                                  : fmt::format("({}, {})", nbeams, inner);
    throw std::invalid_argument(
        fmt::format("{}: {} has shape ({}), expected {}: ({}{})", what, name,
                    got, want, nbeams == 1 ? "" : "nbeams, ", axes));
}

/// check_input_shape() for a NumPy array.
inline void check_input_shape(std::string_view what,
                              std::string_view name,
                              const py::array& arr,
                              SizeType nbeams,
                              SizeType rows,
                              SizeType cols,
                              std::string_view axes) {
    check_input_shape(what, name, shape_of(arr), nbeams, rows, cols, axes);
}

// A host output of `shape` (T elements): the caller's `out` (a writeable,
// C-contiguous T array of at least prod(shape) elements, returned as a
// `shape` view of its start, no copy) or a new array.
template <typename T>
inline py::array_t<T, py::array::c_style>
shaped_output(const std::vector<py::ssize_t>& shape,
              std::string_view what,
              const std::optional<py::array>& out) {
    if (!out.has_value()) {
        return py::array_t<T, py::array::c_style>(shape);
    }
    py::ssize_t count = 1;
    for (const auto n : shape) {
        count *= n;
    }
    const auto& arr = *out;
    if (!arr.dtype().equal(py::dtype::of<T>())) {
        throw py::type_error(fmt::format(
            "{}: out must have dtype {}, got {}", what, numpy_dtype_name<T>(),
            py::str(arr.dtype()).cast<std::string>()));
    }
    if ((arr.flags() & py::array::c_style) == 0 || !arr.writeable()) {
        throw py::value_error(
            fmt::format("{}: out must be a writeable, C-contiguous {} array",
                        what, numpy_dtype_name<T>()));
    }
    if (arr.size() < count) {
        throw std::invalid_argument(
            fmt::format("{}: out has {} elements, needs at least {}", what,
                        arr.size(), count));
    }
    py::array target = arr; // a new reference, for its writable pointer
    return py::array_t<T, py::array::c_style>(
        shape, static_cast<T*>(target.mutable_data()), target);
}

/// The shape of a batch, (n, rows, cols); without `cols`, any length.
template <typename Extent>
void check_batch_shape(std::string_view what,
                       std::string_view name,
                       std::span<const Extent> shape,
                       SizeType n,
                       SizeType rows,
                       std::optional<SizeType> cols) {
    if (shape.size() == 3 && std::cmp_equal(shape[0], n) &&
        std::cmp_equal(shape[1], rows) &&
        (!cols || std::cmp_equal(shape[2], *cols))) {
        return;
    }
    throw std::invalid_argument(
        fmt::format("{}: {} must have shape ({}, {}, {})", what, name, n, rows,
                    cols ? fmt::to_string(*cols) : std::string("nsamps")));
}

// Exec from the Python constructor keywords; an unknown backend name raises
// ValueError (std::invalid_argument). GPU backends ignore nthreads, so one
// call works for every backend.
inline Exec make_exec(std::string_view backend, int nthreads, int device) {
    const auto b = parse_backend(backend);
    return {.backend  = b,
            .nthreads = b == Backend::kCPU ? nthreads : 1,
            .device   = device};
}

// The stepper's dmt buffer: the caller's (validated in place), or a new
// nbeams * dmt_size one. Kept alive as the engine's `_dmt_buffer` attribute.
template <typename Engine>
py::array_t<float, py::array::c_style>
stepper_dmt_buffer(const Engine& engine,
                   std::string_view context,
                   const std::optional<py::array>& dmt_opt) {
    if (dmt_opt.has_value()) {
        auto arr = require_contiguous_array<float>(*dmt_opt, context);
        if (!arr.writeable()) {
            throw py::value_error(
                fmt::format("{}: dmt buffer must be writeable", context));
        }
        return arr;
    }
    return py::array_t<float, py::array::c_style>(static_cast<py::ssize_t>(
        engine.get_nbeams() * engine.get_plan().get_dmt_size()));
}

/// backend, nthreads and device of an engine class.
template <typename Engine, typename Cls> void bind_exec_properties(Cls& cls) {
    cls.def_property_readonly(
           "backend",
           [](const Engine& eng) {
               return std::string(to_string(eng.backend()));
           },
           "Backend this instance runs on ('cpu', 'cuda', ...).")
        .def_property_readonly("nthreads", &Engine::nthreads,
                               "OpenMP threads on the CPU; 1 on a GPU backend.")
        .def_property_readonly("device", &Engine::device,
                               "Device ordinal (GPU backend); -1 on the CPU.");
}

// Private setters behind dmtlib.set_log_level() / get_log_level().
inline void bind_logging(py::module_& mod) {
    mod.def(
        "_set_log_level",
        [](int level) { set_log_level(static_cast<LogLevel>(level)); },
        py::arg("level"));
    mod.def("_get_log_level", [] { return static_cast<int>(get_log_level()); });
}

} // namespace dmt
