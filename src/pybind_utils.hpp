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

namespace dmt {

namespace py = pybind11;

// helper function to avoid making a copy when returning a py::array_t
// source: https://github.com/pybind/pybind11/issues/1042#issuecomment-642215028
template <typename Sequence>
inline py::array_t<typename Sequence::value_type> as_pyarray(Sequence&& seq) {
    auto size = seq.size();
    auto data = seq.data();
    std::unique_ptr<Sequence> seq_ptr =
        std::make_unique<Sequence>(std::forward<Sequence>(seq));
    auto capsule = py::capsule(seq_ptr.get(), [](void* p) {
        std::unique_ptr<Sequence>(reinterpret_cast<Sequence*>(p)); // NOLINT
    });
    seq_ptr.release();
    return py::array(size, data, capsule);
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

/// Strict zero-copy host array check: requires exact native dtype T (raises
/// TypeError otherwise) and C-contiguous layout (raises ValueError otherwise).
/// Never silently casts or copies.
template <typename T>
inline py::array_t<T, py::array::c_style>
require_contiguous_array(const py::array& arr,
                         std::string_view context,
                         std::string_view dtype_name) {
    if (!arr.dtype().equal(py::dtype::of<T>())) {
        throw py::type_error(fmt::format("{}: expected dtype {}, got {}",
                                         context, dtype_name,
                                         std::string(py::str(arr.dtype()))));
    }
    if ((arr.flags() & py::array::c_style) == 0) {
        throw py::value_error(
            fmt::format("{}: input array must be C-contiguous", context));
    }
    return py::array_t<T, py::array::c_style>::ensure(arr);
}

inline std::vector<IndexType> extract_dt_grid(const py::object& obj) {
    std::vector<IndexType> result;
    if (py::isinstance<py::array>(obj)) {
        const auto raw  = py::reinterpret_borrow<py::array>(obj);
        const char kind = raw.dtype().kind();
        if (kind != 'i' && kind != 'u') {
            throw py::value_error(
                "dt_grid must have an integer dtype (got non-integer array)");
        }
        auto arr =
            py::array_t<IndexType,
                        py::array::c_style | py::array::forcecast>::ensure(obj);
        if (!arr) {
            throw py::value_error(
                "dt_grid could not be converted to 1D integer array");
        }
        if (arr.ndim() != 1) {
            throw py::value_error("dt_grid must be a 1D array");
        }
        result.assign(arr.data(), arr.data() + arr.size());
    } else if (py::isinstance<py::sequence>(obj)) {
        auto seq = py::reinterpret_borrow<py::sequence>(obj);
        result.reserve(seq.size());
        for (const auto& item : seq) {
            try {
                result.push_back(item.cast<IndexType>());
            } catch (const py::cast_error&) {
                throw py::value_error("dt_grid must hold integers");
            }
        }
    } else {
        throw py::value_error("dt_grid must be a list, tuple, or 1D array");
    }
    return result;
}

inline std::vector<float> extract_dm_grid(const py::object& obj) {
    std::vector<float> result;
    if (py::isinstance<py::array>(obj)) {
        auto arr = py::array_t<float, py::array::c_style |
                                          py::array::forcecast>::ensure(obj);
        if (!arr) {
            throw py::value_error(
                "dm_grid could not be converted to 1D float array");
        }
        if (arr.ndim() != 1) {
            throw py::value_error("dm_grid must be a 1D array");
        }
        result.assign(arr.data(), arr.data() + arr.size());
    } else if (py::isinstance<py::sequence>(obj)) {
        auto seq = py::reinterpret_borrow<py::sequence>(obj);
        result.reserve(seq.size());
        for (const auto& item : seq) {
            try {
                result.push_back(item.cast<float>());
            } catch (const py::cast_error&) {
                throw py::value_error("dm_grid must hold numbers");
            }
        }
    } else {
        throw py::value_error("dm_grid must be a list, tuple, or 1D array");
    }
    return result;
}

/// Copy a 1-D NumPy array of native `T`. A non-contiguous or negative-stride
/// view is copied in logical order; a wrong rank or dtype is rejected.
/// `forcecast` is intentionally absent so a float mask cannot become bytes.
template <typename T>
inline std::vector<T> copy_native_1d(const py::handle& src,
                                     std::string_view what) {
    auto arr = py::array_t<T, py::array::c_style>::ensure(src);
    if (!arr) {
        const char* dtype = std::is_same_v<T, float> ? "float32" : "uint8";
        throw py::type_error(
            fmt::format("{} must be a 1-D {} array", what, dtype));
    }
    if (arr.ndim() != 1) {
        throw py::value_error(fmt::format("{} must be a 1-D array", what));
    }
    if (arr.size() == 0) {
        return {};
    }
    return std::vector<T>(arr.data(), arr.data() + arr.size());
}

/// Whether `obj.__dlpack_device__()` reports a non-host device.
inline bool has_non_host_dlpack_device(py::handle obj) {
    if (py::isinstance<py::array>(obj) ||
        !py::hasattr(obj, "__dlpack_device__")) {
        return false;
    }
    int type = kDLCPU;
    try {
        const auto dev = py::tuple(obj.attr("__dlpack_device__")());
        if (dev.empty()) {
            return false;
        }
        type = dev[0].cast<int>();
    } catch (const py::error_already_set&) {
        return false;
    } catch (const py::cast_error&) {
        return false;
    }
    return type != kDLCPU && type != kDLCUDAHost && type != kDLROCMHost;
}

/// Validate a host mask object (rejecting device arrays and non-bool/integer
/// dtypes). Returns empty optional when `obj` is None.
inline std::optional<py::array>
ensure_host_mask_array(const py::object& obj,
                       std::string_view device_msg,
                       std::string_view array_msg,
                       std::string_view dtype_prefix,
                       bool empty_is_ok_any_ndim) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    if (py::hasattr(obj, "__cuda_array_interface__") ||
        has_non_host_dlpack_device(obj)) {
        throw py::type_error(std::string(device_msg));
    }
    const auto arr = py::array::ensure(obj);
    if (!arr) {
        throw py::type_error(std::string(array_msg));
    }
    if (arr.size() == 0 && (empty_is_ok_any_ndim || arr.ndim() == 1)) {
        return std::nullopt;
    }
    const char kind = arr.dtype().kind();
    if (kind != 'b' && kind != 'i' && kind != 'u') {
        throw py::type_error(fmt::format(
            "{}{}", dtype_prefix, py::str(arr.dtype()).cast<std::string>()));
    }
    return arr;
}

/// Convert a validated bool/integer host array to a contiguous 0/1 uint8 vec.
inline std::vector<uint8_t> mask_array_to_u8(const py::array& arr,
                                             std::string_view fail_msg) {
    const auto keep =
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast>::ensure(
            arr.attr("astype")(py::dtype::of<bool>()));
    if (!keep) {
        throw py::type_error(std::string(fail_msg));
    }
    return std::vector<uint8_t>(keep.data(), keep.data() + keep.size());
}

/// Per-channel kill mask from None (no mask), or a 1-D bool or integer array
/// or sequence of any integer dtype. Nonzero keeps the channel (stored as 1)
/// and 0 drops it; the value is tested before any narrowing, so 256 or -1
/// cannot wrap to 0. Floats are rejected rather than truncated. The mask is
/// read on the host, so device arrays are rejected (some, like Numba's, would
/// otherwise copy themselves to the host silently).
inline std::vector<uint8_t> extract_kill_mask(const py::object& obj) {
    const auto arr = ensure_host_mask_array(
        obj,
        "kill_mask must be a host array (NumPy or a sequence), got a device "
        "array",
        "kill_mask must be a 1-D bool or integer array",
        "kill_mask must be a 1-D bool or integer array (e.g. uint8 0/1), got "
        "dtype ",
        /*empty_is_ok_any_ndim=*/false);
    if (!arr.has_value()) {
        return {};
    }
    if (arr->ndim() != 1) {
        throw py::value_error(fmt::format(
            "kill_mask must be a 1-D array, got {} dimensions", arr->ndim()));
    }
    return mask_array_to_u8(*arr, "kill_mask could not be converted to uint8");
}

enum class CustomGridType { kDt, kDm };

inline std::pair<CustomGridType, py::object>
resolve_custom_grid(const py::object& dt_grid,
                    const py::object& dt_arr,
                    const py::object& dm_grid,
                    const py::object& dm_arr) {
    if (!dt_grid.is_none() && !dt_arr.is_none()) {
        throw py::value_error("Cannot provide both dt_grid and dt_arr");
    }
    if (!dm_grid.is_none() && !dm_arr.is_none()) {
        throw py::value_error("Cannot provide both dm_grid and dm_arr");
    }
    const py::object dt_obj = dt_grid.is_none() ? dt_arr : dt_grid;
    const py::object dm_obj = dm_grid.is_none() ? dm_arr : dm_grid;

    if (!dt_obj.is_none() && !dm_obj.is_none()) {
        throw py::value_error("Cannot provide both dt_grid and dm_grid");
    }
    if (dt_obj.is_none() && dm_obj.is_none()) {
        throw py::value_error("Either dt_grid (or dt_arr) or dm_grid (or "
                              "dm_arr) must be provided");
    }
    if (!dt_obj.is_none()) {
        return {CustomGridType::kDt, dt_obj};
    }
    return {CustomGridType::kDm, dm_obj};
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

// An engine's float32 output buffer: the caller's `out` (validated, reused as
// is) or a fresh array of `needed` floats.
inline py::array_t<float, py::array::c_style>
float_output_buffer(SizeType needed,
                    std::string_view name,
                    std::string_view size_expr,
                    const std::optional<py::array>& out,
                    std::string_view method = "execute") {
    if (!out.has_value()) {
        return py::array_t<float, py::array::c_style>(
            static_cast<py::ssize_t>(needed));
    }
    const auto& arr = *out;
    if (!arr.dtype().equal(py::dtype::of<float>())) {
        throw py::type_error(
            fmt::format("{}.{}: out must have dtype float32, got {}", name,
                        method, std::string(py::str(arr.dtype()))));
    }
    if ((arr.flags() & py::array::c_style) == 0 || !arr.writeable()) {
        throw py::value_error(fmt::format(
            "{}.{}: out must be a writeable, C-contiguous float32 array", name,
            method));
    }
    if (std::cmp_less(arr.size(), needed)) {
        throw std::invalid_argument(
            fmt::format("{}.{}: out has {} elements, needs at least {} = {}",
                        name, method, arr.size(), size_expr, needed));
    }
    return py::reinterpret_borrow<py::array_t<float, py::array::c_style>>(arr);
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
    check_input_shape(what, name,
                      std::span<const py::ssize_t>(
                          arr.shape(), static_cast<SizeType>(arr.ndim())),
                      nbeams, rows, cols, axes);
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
        throw py::type_error(
            fmt::format("{}: out must have dtype {}, got {}", what,
                        py::str(py::dtype::of<T>()).cast<std::string>(),
                        py::str(arr.dtype()).cast<std::string>()));
    }
    if ((arr.flags() & py::array::c_style) == 0 || !arr.writeable()) {
        throw py::value_error(
            fmt::format("{}: out must be a writeable, C-contiguous {} array",
                        what, py::str(py::dtype::of<T>()).cast<std::string>()));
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

// The engine's output buffer: the caller's `out` (validated, reused as is)
// or a fresh array of nbeams * get_dmt_size() floats.
template <typename Engine>
py::array_t<float, py::array::c_style>
fdmt_output_buffer(const Engine& fdmt,
                   std::string_view name,
                   const std::optional<py::array>& out,
                   std::string_view method = "execute") {
    return float_output_buffer(fdmt.get_nbeams() *
                                   fdmt.get_plan().get_dmt_size(),
                               name, "nbeams * plan.dmt_size", out, method);
}

// FDMT execute(): runs `run(dmt_span)` into the output buffer
// and returns a zero-copy view of the transform: (ndms, nsamps) when
// `batched` is false (nbeams must be 1), else (nbeams, ndms, nsamps). A
// fresh buffer is allocated per call unless `out` is given.
template <typename Engine, typename Run>
py::object fdmt_execute_to_array(const Engine& fdmt,
                                 std::string_view name,
                                 bool batched,
                                 const void* in_ptr,
                                 SizeType in_bytes,
                                 const std::optional<py::array>& out,
                                 Run&& run,
                                 std::string_view method = "execute") {
    const auto nbeams   = fdmt.get_nbeams();
    const auto& plan    = fdmt.get_plan();
    const auto ncoords  = static_cast<py::ssize_t>(plan.get_dmt_ndms());
    const auto nsamps   = static_cast<py::ssize_t>(plan.get_dmt_nsamps());
    const auto buf_size = static_cast<py::ssize_t>(plan.get_dmt_size());
    const auto fsize    = static_cast<py::ssize_t>(sizeof(float));
    auto buf            = fdmt_output_buffer(fdmt, name, out, method);
    check_disjoint_bytes(in_ptr, in_bytes, buf.data(),
                         static_cast<SizeType>(buf.nbytes()),
                         fmt::format("{}.{}", name, method));
    const std::span<float> dmt_span(buf.mutable_data(), buf.size());
    {
        const py::gil_scoped_release release;
        run(dmt_span);
    }
    if (!batched) {
        return py::array_t<float>({ncoords, nsamps}, {nsamps * fsize, fsize},
                                  buf.mutable_data(), buf);
    }
    return py::array_t<float>(
        {static_cast<py::ssize_t>(nbeams), ncoords, nsamps},
        {buf_size * fsize, nsamps * fsize, fsize}, buf.mutable_data(), buf);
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
        auto arr =
            require_contiguous_array<float>(*dmt_opt, context, "float32");
        if (!arr.writeable()) {
            throw py::value_error(
                fmt::format("{}: dmt buffer must be writeable", context));
        }
        return arr;
    }
    return py::array_t<float, py::array::c_style>(static_cast<py::ssize_t>(
        engine.get_nbeams() * engine.get_plan().get_dmt_size()));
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
