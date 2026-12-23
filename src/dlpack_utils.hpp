#pragma once

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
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
#include <pybind11/gil_safe_call_once.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/types.hpp"

#include "pybind_utils.hpp"

namespace dmt {

namespace py = pybind11;

/// A Python array in GPU memory: an object whose `__dlpack_device__()` names
/// a CUDA, CUDA-managed or ROCm device (PyTorch, CuPy, JAX, ...), or, failing
/// that, one with a `__cuda_array_interface__` (Numba, ...). As a bound
/// argument it selects a method's device overload; NumPy and other host
/// arrays do not convert and fall through to the host overload.
struct DeviceArray {
    py::object obj;
    Device device;
};

/// Device id of a CUDA-array-interface array with a null pointer (no
/// elements): it lives on no device, so it goes with any.
inline constexpr int kAnyDevice = -1;
/// Device id of a CUDA-array-interface array whose pointer the CUDA runtime
/// does not know as device memory (or a build without CUDA).
inline constexpr int kNotDeviceMemory = -2;

/// Whether `obj` is consumed through DLPack (it has `__dlpack_device__`)
/// rather than the CUDA array interface. DLPack wins when it has both.
inline bool has_dlpack(py::handle obj) {
    return py::hasattr(obj, "__dlpack_device__");
}

/// The device of `obj` if it is an array in GPU memory: a DLPack array on a
/// CUDA or ROCm device, or any `__cuda_array_interface__` array (CUDA; the
/// device is the one the runtime reports for its pointer).
inline std::optional<Device> gpu_device_of(py::handle obj) {
    if (py::isinstance<py::array>(obj)) {
        return std::nullopt;
    }
    if (!has_dlpack(obj)) {
        if (!py::hasattr(obj, "__cuda_array_interface__")) {
            return std::nullopt;
        }
        std::uintptr_t ptr = 0;
        try {
            ptr = py::tuple(
                      py::dict(obj.attr("__cuda_array_interface__"))["data"])[0]
                      .cast<std::uintptr_t>();
        } catch (const py::error_already_set&) {
            return std::nullopt;
        } catch (const py::cast_error&) {
            return std::nullopt;
        }
        if (ptr == 0) {
            return Device{.backend = Backend::kCUDA, .id = kAnyDevice};
        }
        const int id =
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            pointer_device(Backend::kCUDA, reinterpret_cast<const void*>(ptr));
        return Device{.backend = Backend::kCUDA,
                      .id      = id < 0 ? kNotDeviceMemory : id};
    }
    int type = 0;
    int id   = 0;
    try {
        const auto dev = py::tuple(obj.attr("__dlpack_device__")());
        type           = dev[0].cast<int>();
        id             = dev[1].cast<int>();
    } catch (const py::error_already_set&) {
        return std::nullopt;
    } catch (const py::cast_error&) {
        return std::nullopt;
    }
    switch (type) {
    case kDLCUDA:
    case kDLCUDAManaged:
        return Device{.backend = Backend::kCUDA, .id = id};
    case kDLROCM:
        return Device{.backend = Backend::kHIP, .id = id};
    default:
        return std::nullopt;
    }
}

/// "cuda:0", or what is wrong with a CUDA-array-interface pointer.
inline std::string device_name(const Device& dev) {
    if (dev.id == kNotDeviceMemory) {
        return fmt::format("memory that is not {} device memory",
                           to_string(dev.backend));
    }
    return fmt::format("{}:{}", to_string(dev.backend), dev.id);
}

/// A `__cuda_array_interface__` (v3) description as a DLTensor over the
/// producer's memory. There is no deleter: the producer object is held
/// instead, which keeps the memory alive.
struct CudaArrayInterface {
    py::object owner;
    std::vector<int64_t> shape;
    DLTensor tensor{.data        = nullptr,
                    .device      = {.device_type = kDLCUDA, .device_id = 0},
                    .ndim        = 0,
                    .dtype       = {},
                    .shape       = nullptr,
                    .strides     = nullptr,
                    .byte_offset = 0};
    bool read_only  = false;
    bool contiguous = true;
    /// The producer's stream (`stream` entry), when it states one: 1 is the
    /// legacy default stream, 2 the per-thread default stream, any other
    /// value a cudaStream_t.
    std::optional<std::uintptr_t> stream;

    static std::unique_ptr<CudaArrayInterface> parse(py::handle obj,
                                                     int device_id) {
        const auto desc = py::dict(obj.attr("__cuda_array_interface__"));
        auto cai        = std::make_unique<CudaArrayInterface>();
        cai->owner      = py::reinterpret_borrow<py::object>(obj);
        if (desc.contains("mask") && !desc["mask"].is_none()) {
            throw py::type_error("masked __cuda_array_interface__ arrays are "
                                 "not supported");
        }
        for (const auto& n : py::tuple(desc["shape"])) {
            cai->shape.push_back(n.cast<int64_t>());
        }
        const auto typestr = desc["typestr"].cast<std::string>();
        cai->tensor.dtype  = parse_typestr(typestr);
        const auto data    = py::tuple(desc["data"]);
        cai->read_only     = data[1].cast<bool>();
        if (desc.contains("strides") && !desc["strides"].is_none()) {
            std::vector<int64_t> strides;
            for (const auto& s : py::tuple(desc["strides"])) {
                strides.push_back(s.cast<int64_t>());
            }
            cai->contiguous =
                strides.size() == cai->shape.size() &&
                is_c_contiguous(cai->shape, strides,
                                static_cast<int64_t>(cai->tensor.dtype.bits) /
                                    8);
        }
        if (desc.contains("stream") && !desc["stream"].is_none()) {
            const auto stream = desc["stream"].cast<std::uintptr_t>();
            if (stream == 0) {
                throw py::value_error(
                    "__cuda_array_interface__: stream 0 is disallowed by the "
                    "interface (v3); producers use 1 for the legacy default "
                    "stream");
            }
            cai->stream = stream;
        }
        auto& t       = cai->tensor;
        t.data        = reinterpret_cast<void*>( // NOLINT
            data[0].cast<std::uintptr_t>());
        t.device      = {.device_type = kDLCUDA, .device_id = device_id};
        t.ndim        = static_cast<int32_t>(cai->shape.size());
        t.shape       = cai->shape.data();
        t.strides     = nullptr; // read through `contiguous`
        t.byte_offset = 0;
        return cai;
    }

private:
    /// "<f4", "|u1", ...: NumPy array-interface type strings.
    static DLDataType parse_typestr(const std::string& s) {
        const auto bad = [&] {
            return py::type_error(fmt::format(
                "__cuda_array_interface__: unsupported typestr '{}'", s));
        };
        if (s.size() < 3 || (s[0] != '<' && s[0] != '|' && s[0] != '=')) {
            throw bad();
        }
        uint8_t code = 0;
        switch (s[1]) {
        case 'f':
            code = kDLFloat;
            break;
        case 'i':
            code = kDLInt;
            break;
        case 'u':
            code = kDLUInt;
            break;
        case 'b':
            code = kDLBool;
            break;
        case 'c':
            code = kDLComplex;
            break;
        default:
            throw bad();
        }
        const std::string_view width_str(s.data() + 2, s.size() - 2);
        if (width_str.empty() ||
            !std::ranges::all_of(width_str, [](unsigned char ch) {
                return ch >= '0' && ch <= '9';
            })) {
            throw bad();
        }
        int bytes = 0;
        try {
            std::size_t pos = 0;
            bytes           = std::stoi(std::string(width_str), &pos);
            if (pos != width_str.size()) {
                throw bad();
            }
        } catch (const std::exception&) {
            throw bad();
        }
        if (bytes <= 0 || bytes > 16) {
            throw bad();
        }
        return {
            .code = code, .bits = static_cast<uint8_t>(bytes * 8), .lanes = 1};
    }

    /// C order with these byte strides (0-length and size-1 axes ignore their
    /// stride).
    static bool is_c_contiguous(const std::vector<int64_t>& shape,
                                const std::vector<int64_t>& strides,
                                int64_t itemsize) {
        if (std::ranges::any_of(shape, [](int64_t dim) { return dim == 0; })) {
            return true;
        }
        int64_t expected = itemsize;
        for (auto i = static_cast<std::ptrdiff_t>(shape.size()) - 1; i >= 0;
             --i) {
            const auto k = static_cast<std::size_t>(i);
            if (shape[k] != 1 && strides[k] != expected) {
                return false;
            }
            expected *= shape[k];
        }
        return true;
    }
};

/// Stream-ordered deferred release for generic or copied DLPack capsules:
/// keeps the producer's capsule alive until a GPU event recorded on the
/// consuming stream completes, so a capsule-owned temporary GPU buffer is
/// never freed while async kernels are still queued. PyTorch and CuPy non-copy
/// exports skip this queue entirely (zero overhead, zero host sync).
class DeferredDLPackQueue {
public:
    void reap() {
        if (!m_has_pending.load(std::memory_order_relaxed)) {
            return;
        }
        std::vector<Entry> ready;
        {
            const std::scoped_lock lock(m_mutex);
            auto it = m_entries.begin();
            while (it != m_entries.end()) {
                if (backend_detail::event_ready(it->device.backend,
                                                it->device.id, it->event)) {
                    ready.push_back(*it);
                    it = m_entries.erase(it);
                } else {
                    ++it;
                }
            }
            m_has_pending.store(!m_entries.empty(), std::memory_order_relaxed);
        }
        for (const auto& entry : ready) {
            backend_detail::destroy_stream_event(
                entry.device.backend, entry.device.id, entry.event, false);
            release_capsules(entry.versioned, entry.unversioned,
                             entry.cai_owner);
        }
    }

    void enqueue(Device device,
                 Stream stream,
                 DLManagedTensorVersioned* versioned,
                 DLManagedTensor* unversioned,
                 PyObject* cai_owner = nullptr) noexcept {
        try {
            reap();
        } catch (...) { // NOLINT(bugprone-empty-catch)
        }
        void* event = backend_detail::record_stream_event(device.backend,
                                                          device.id, stream);
        if (event == nullptr) {
            backend_detail::stream_synchronize(device.backend, device.id,
                                               stream);
            release_capsules(versioned, unversioned, cai_owner);
            return;
        }
        try {
            const std::scoped_lock lock(m_mutex);
            m_entries.push_back({.device      = device,
                                 .event       = event,
                                 .versioned   = versioned,
                                 .unversioned = unversioned,
                                 .cai_owner   = cai_owner});
            m_has_pending.store(true, std::memory_order_relaxed);
        } catch (...) {
            backend_detail::destroy_stream_event(device.backend, device.id,
                                                 event, true);
            release_capsules(versioned, unversioned, cai_owner);
        }
    }

    void drain() {
        std::vector<Entry> all;
        {
            const std::scoped_lock lock(m_mutex);
            all.swap(m_entries);
            m_has_pending.store(false, std::memory_order_relaxed);
        }
        if (all.empty()) {
            return;
        }
        {
            const py::gil_scoped_release release;
            for (const auto& entry : all) {
                backend_detail::destroy_stream_event(
                    entry.device.backend, entry.device.id, entry.event, true);
            }
        }
        for (const auto& entry : all) {
            release_capsules(entry.versioned, entry.unversioned,
                             entry.cai_owner);
        }
    }

private:
    struct Entry {
        Device device{};
        void* event                         = nullptr;
        DLManagedTensorVersioned* versioned = nullptr;
        DLManagedTensor* unversioned        = nullptr;
        PyObject* cai_owner                 = nullptr;
    };

    // NOLINTNEXTLINE(bugprone-exception-escape): the interpreter is running
    static void release_capsules(DLManagedTensorVersioned* versioned,
                                 DLManagedTensor* unversioned,
                                 PyObject* cai_owner = nullptr) noexcept {
        if (versioned != nullptr && versioned->deleter != nullptr) {
            versioned->deleter(versioned);
        }
        if (unversioned != nullptr && unversioned->deleter != nullptr) {
            unversioned->deleter(unversioned);
        }
        if (cai_owner != nullptr && Py_IsInitialized() != 0) {
            const py::gil_scoped_acquire gil;
            Py_DECREF(cai_owner);
        }
    }

    std::mutex m_mutex;
    std::atomic<bool> m_has_pending{false};
    std::vector<Entry> m_entries;
};

inline DeferredDLPackQueue& deferred_dlpack_queue() {
    static DeferredDLPackQueue queue;
    return queue;
}

inline void drain_deferred_dlpack() { deferred_dlpack_queue().drain(); }

/// True for libraries whose non-copied DLPack exports keep backing storage
/// safe across async calls without deferring the capsule deleter (PyTorch via
/// `record_stream`, CuPy via caller-held arrays / stream-ordered pool).
inline bool is_known_async_dlpack_library(py::handle obj) {
    const auto mod =
        py::getattr(py::type::handle_of(obj), "__module__", py::str(""))
            .cast<std::string>();
    const auto top = std::string_view(mod).substr(0, mod.find('.'));
    return top == "torch" || top == "cupy";
}

/// A device array consumed for one call: a tensor from `__dlpack__`, whose
/// deleter runs on destruction (or deferred until the consuming stream passes
/// an event for generic / copied capsules), or a `__cuda_array_interface__`
/// description holding a reference to its producer. Either way the memory
/// stays valid while this lives (keep_alive() extends that past the call).
class DeviceTensor {
public:
    DeviceTensor() = default;
    DeviceTensor(DeviceTensor&& other) noexcept
        : m_versioned(std::exchange(other.m_versioned, nullptr)),
          m_unversioned(std::exchange(other.m_unversioned, nullptr)),
          m_cai(std::move(other.m_cai)),
          m_defer_device(other.m_defer_device),
          m_defer_stream(other.m_defer_stream),
          m_defer(std::exchange(other.m_defer, false)) {}
    DeviceTensor& operator=(DeviceTensor&& other) noexcept {
        if (this != &other) {
            release();
            m_versioned    = std::exchange(other.m_versioned, nullptr);
            m_unversioned  = std::exchange(other.m_unversioned, nullptr);
            m_cai          = std::move(other.m_cai);
            m_defer_device = other.m_defer_device;
            m_defer_stream = other.m_defer_stream;
            m_defer        = std::exchange(other.m_defer, false);
        }
        return *this;
    }
    DeviceTensor(const DeviceTensor&)            = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;
    ~DeviceTensor() { release(); }

    /// Consumes `obj.__dlpack__(stream=stream)` (through dmtlib._device.dlpack)
    /// for a call queued on native stream `native`: the producer orders its
    /// pending work on the array before `stream`, a DLPack stream value.
    static DeviceTensor
    consume(py::handle obj, std::intptr_t stream, std::uintptr_t native);

    /// Takes ownership of a `__dlpack__()` capsule.
    static DeviceTensor from_capsule(const py::object& capsule) {
        PyObject* cap = capsule.ptr();
        DeviceTensor out;
        if (PyCapsule_IsValid(cap, "dltensor_versioned") != 0) {
            out.m_versioned = static_cast<DLManagedTensorVersioned*>(
                PyCapsule_GetPointer(cap, "dltensor_versioned"));
            mark_used(cap, "used_dltensor_versioned");
            const auto version = out.m_versioned->version;
            if (version.major != DLPACK_MAJOR_VERSION) {
                throw py::buffer_error(fmt::format(
                    "DLPack {}.{} tensors are not supported (this build "
                    "reads {}.x)",
                    version.major, version.minor, DLPACK_MAJOR_VERSION));
            }
        } else if (PyCapsule_IsValid(cap, "dltensor") != 0) {
            out.m_unversioned = static_cast<DLManagedTensor*>(
                PyCapsule_GetPointer(cap, "dltensor"));
            mark_used(cap, "used_dltensor");
        } else {
            throw py::type_error(
                "__dlpack__() did not return an unused DLPack capsule");
        }
        return out;
    }

    /// Wraps a parsed `__cuda_array_interface__`.
    static DeviceTensor
    from_interface(std::unique_ptr<CudaArrayInterface> cai) noexcept {
        DeviceTensor out;
        out.m_cai = std::move(cai);
        return out;
    }

    [[nodiscard]] const DLTensor& tensor() const noexcept {
        if (m_cai) {
            return m_cai->tensor;
        }
        return m_versioned != nullptr ? m_versioned->dl_tensor
                                      : m_unversioned->dl_tensor;
    }
    [[nodiscard]] bool read_only() const noexcept {
        if (m_cai) {
            return m_cai->read_only;
        }
        return m_versioned != nullptr &&
               (m_versioned->flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0;
    }
    /// The producer exported a copy: writes would not reach its array.
    [[nodiscard]] bool copied() const noexcept {
        return m_versioned != nullptr &&
               (m_versioned->flags & DLPACK_FLAG_BITMASK_IS_COPIED) != 0;
    }
    [[nodiscard]] SizeType size() const noexcept {
        const auto& t = tensor();
        SizeType n    = 1;
        for (int32_t i = 0; i < t.ndim; ++i) {
            n *= static_cast<SizeType>(t.shape[i]);
        }
        return n;
    }
    [[nodiscard]] bool is_c_contiguous() const noexcept {
        if (m_cai) {
            return m_cai->contiguous;
        }
        const auto& t = tensor();
        if (t.strides == nullptr) {
            return true;
        }
        if (t.ndim > 0 &&
            std::any_of(t.shape, t.shape + t.ndim,
                        [](int64_t dim) noexcept { return dim == 0; })) {
            return true;
        }
        int64_t expected = 1;
        for (int32_t i = t.ndim - 1; i >= 0; --i) {
            if (t.shape[i] != 1 && t.strides[i] != expected) {
                return false;
            }
            expected *= t.shape[i];
        }
        return true;
    }

    /// Marks this DLPack capsule for stream-ordered deferred release on
    /// destruction (after async kernels have been queued on `stream`).
    void defer_release_on(Device device, Stream stream) noexcept {
        m_defer_device = device;
        m_defer_stream = stream;
        m_defer        = true;
    }

    /// Retargets a previously deferred release to `stream` (e.g. stepper
    /// finalize() running on a different stream than reset()).
    void retarget_defer_stream(Stream stream) noexcept {
        if (m_defer && stream.native != nullptr) {
            m_defer_stream = stream;
        }
    }

private:
    static void mark_used(PyObject* capsule, const char* used_name) {
        if (PyCapsule_SetName(capsule, used_name) != 0) {
            throw py::error_already_set();
        }
    }
    // NOLINTNEXTLINE(bugprone-exception-escape): the interpreter is running
    void release() noexcept {
        PyObject* cai_owner = m_cai ? m_cai->owner.release().ptr() : nullptr;
        if (m_defer && (m_versioned != nullptr || m_unversioned != nullptr ||
                        cai_owner != nullptr)) {
            deferred_dlpack_queue().enqueue(m_defer_device, m_defer_stream,
                                            m_versioned, m_unversioned,
                                            cai_owner);
        } else {
            if (m_versioned != nullptr && m_versioned->deleter != nullptr) {
                m_versioned->deleter(m_versioned);
            }
            if (m_unversioned != nullptr && m_unversioned->deleter != nullptr) {
                m_unversioned->deleter(m_unversioned);
            }
            if (cai_owner != nullptr && Py_IsInitialized() != 0) {
                const py::gil_scoped_acquire gil;
                Py_DECREF(cai_owner);
            }
        }
        m_versioned   = nullptr;
        m_unversioned = nullptr;
        m_defer       = false;
        m_cai.reset();
    }

    DLManagedTensorVersioned* m_versioned = nullptr;
    DLManagedTensor* m_unversioned        = nullptr;
    std::unique_ptr<CudaArrayInterface> m_cai;
    Device m_defer_device{};
    Stream m_defer_stream;
    bool m_defer = false;
};

/// A Python object owning `tensor`, for memory an engine keeps using after
/// the call returns (the stepper's reset()).
inline py::capsule keep_alive(DeviceTensor&& tensor) {
    auto owned = std::make_unique<DeviceTensor>(std::move(tensor));
    py::capsule capsule(owned.get(), "dmt.DeviceTensor", [](void* p) {
        delete static_cast<DeviceTensor*>(p); // NOLINT
    });
    owned.release(); // NOLINT(bugprone-unused-return-value): capsule owns it
    return capsule;
}

inline void retarget_keep_alive(py::handle obj, Stream stream) noexcept {
    if (stream.native == nullptr || !py::isinstance<py::capsule>(obj)) {
        return;
    }
    void* ptr = PyCapsule_GetPointer(obj.ptr(), "dmt.DeviceTensor");
    if (ptr == nullptr) {
        PyErr_Clear();
        return;
    }
    static_cast<DeviceTensor*>(ptr)->retarget_defer_stream(stream);
}

template <typename T> constexpr DLDataType dl_dtype() noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return {.code = kDLFloat, .bits = 32, .lanes = 1};
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return {.code = kDLComplex, .bits = 64, .lanes = 1};
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return {.code = kDLInt, .bits = 32, .lanes = 1};
    } else {
        static_assert(std::is_same_v<T, uint8_t>);
        return {.code = kDLUInt, .bits = 8, .lanes = 1};
    }
}

template <typename T> constexpr const char* dtype_name() noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return "float32";
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return "complex64";
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return "int32";
    } else {
        static_assert(std::is_same_v<T, uint8_t>);
        return "uint8";
    }
}

inline bool same_dtype(DLDataType a, DLDataType b) noexcept {
    return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}

inline std::string dl_dtype_name(DLDataType t) {
    const char* kind = "unknown";
    switch (t.code) {
    case kDLInt:
        kind = "int";
        break;
    case kDLUInt:
        kind = "uint";
        break;
    case kDLFloat:
        kind = "float";
        break;
    case kDLBfloat:
        kind = "bfloat";
        break;
    case kDLComplex:
        kind = "complex";
        break;
    case kDLBool:
        return "bool";
    default:
        break;
    }
    return t.lanes == 1 ? fmt::format("{}{}", kind, t.bits)
                        : fmt::format("{}{}x{}", kind, t.bits, t.lanes);
}

/// Cached attribute of the dmtlib._device helper module.
inline py::object device_helper(const char* name) {
    PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object>
        storage;
    return storage
        .call_once_and_store_result(
            [] { return py::module_::import("dmtlib._device"); })
        .get_stored()
        .attr(name);
}

inline DeviceTensor DeviceTensor::consume(py::handle obj,
                                          std::intptr_t stream,
                                          std::uintptr_t native) {
    return from_capsule(device_helper("dlpack")(
        obj, stream, native,
        py::make_tuple(DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION)));
}

/// Native stream handle of `stream`: an int, a stream object, or None for
/// the current stream of `like`'s array library (see dmtlib._device).
inline std::uintptr_t resolve_stream(const py::object& stream,
                                     py::handle like) {
    if (py::isinstance<py::bool_>(stream)) {
        throw py::type_error(
            "stream must be an int, a stream object, or None, not bool");
    }
    if (py::isinstance<py::int_>(stream)) {
        try {
            return stream.cast<std::uintptr_t>();
        } catch (const py::cast_error&) {
            throw py::value_error("stream must be a non-negative handle");
        }
    }
    try {
        return device_helper("stream_handle")(stream, like)
            .cast<std::uintptr_t>();
    } catch (const py::cast_error&) {
        throw py::value_error("stream must be a non-negative handle");
    }
}

/// A stepper call's stream: None keeps the one given to reset().
inline Stream stepper_stream(const py::object& stream) {
    if (stream.is_none()) {
        return {};
    }
    return {reinterpret_cast<void*>( // NOLINT(performance-no-int-to-ptr)
        resolve_stream(stream, py::none()))};
}

/// Whether a consumer orders its work after a `__cuda_array_interface__`
/// producer's stream: yes unless NUMBA_CUDA_ARRAY_INTERFACE_SYNC=0, the
/// switch Numba documents for the same purpose.
inline bool cuda_array_interface_sync() {
    const char* env = std::getenv("NUMBA_CUDA_ARRAY_INTERFACE_SYNC"); // NOLINT
    return env == nullptr || std::string_view(env) != "0";
}

/// The device and stream of one device-memory call.
struct DeviceCall {
    std::string_view what; ///< e.g. "FDMT.execute", for messages
    Device device;
    std::uintptr_t stream = 0; ///< native handle; 0 = default stream

    [[nodiscard]] Stream native_stream() const noexcept {
        return {reinterpret_cast<void*>(stream)}; // NOLINT
    }

    /// `stream` as a `__dlpack__(stream=...)` value: CUDA spells the legacy
    /// default stream 1 (0 is ambiguous there), ROCm spells it 0.
    [[nodiscard]] std::intptr_t dlpack_stream() const noexcept {
        if (stream == 0 && device.backend == Backend::kCUDA) {
            return 1;
        }
        return static_cast<std::intptr_t>(stream);
    }

    /// Whether an array on `dev` can be used by this call.
    [[nodiscard]] bool accepts(const Device& dev) const noexcept {
        return dev.backend == device.backend &&
               (dev.id == device.id || dev.id == kAnyDevice);
    }

    /// Consumes `obj`, which must be a device array on this call's device.
    /// A `__cuda_array_interface__` array that states a producer stream is
    /// ordered before this call's stream (an event, no host wait).
    [[nodiscard]] DeviceTensor consume(py::handle obj,
                                       std::string_view arg) const {
        deferred_dlpack_queue().reap();
        const auto dev = gpu_device_of(obj);
        if (!dev) {
            throw py::type_error(fmt::format(
                "{}: {} must be a device array on {} (like the input)", what,
                arg, device_name(device)));
        }
        if (!accepts(*dev)) {
            throw py::value_error(fmt::format(
                "{}: {} must be a device array on {} (like the input), got {}",
                what, arg, device_name(device), device_name(*dev)));
        }
        if (has_dlpack(obj)) {
            auto t = DeviceTensor::consume(obj, dlpack_stream(), stream);
            if (!is_known_async_dlpack_library(obj) || t.copied()) {
                t.defer_release_on(device, native_stream());
            }
            return t;
        }
        auto cai = CudaArrayInterface::parse(obj, device.id);
        if (cai->stream && cuda_array_interface_sync()) {
            stream_wait(
                device.backend, device.id, native_stream(),
                // NOLINTNEXTLINE(performance-no-int-to-ptr,bugprone-unchecked-optional-access)
                Stream{reinterpret_cast<void*>(*cai->stream)});
        }
        auto t = DeviceTensor::from_interface(std::move(cai));
        t.defer_release_on(device, native_stream());
        return t;
    }

    /// Checks that `t` is a C-contiguous T array (and writeable in place
    /// when `writable`).
    template <typename T>
    void check(const DeviceTensor& t,
               std::string_view arg,
               bool writable = false) const {
        if (!same_dtype(t.tensor().dtype, dl_dtype<T>())) {
            throw py::type_error(
                fmt::format("{}: {} must be a {} array, got {}", what, arg,
                            dtype_name<T>(), dl_dtype_name(t.tensor().dtype)));
        }
        if (!t.is_c_contiguous()) {
            throw py::value_error(
                fmt::format("{}: {} must be C-contiguous", what, arg));
        }
        if (writable && (t.read_only() || t.copied())) {
            throw py::value_error(fmt::format(
                "{}: {} must be writeable in place (the producer exported a "
                "read-only array or a copy)",
                what, arg));
        }
    }

    template <typename T>
    [[nodiscard]] DeviceTensor
    consume(py::handle obj, std::string_view arg, bool writable) const {
        auto t = consume(obj, arg);
        check<T>(t, arg, writable);
        return t;
    }

    /// `t` as the DeviceSpan an engine takes (no copy: the same allocation,
    /// offset and device).
    template <typename T>
    [[nodiscard]] DeviceSpan<T> span(const DeviceTensor& t) const noexcept {
        DeviceSpan<T> s;
        s.handle      = t.tensor().data;
        s.byte_offset = t.tensor().byte_offset;
        s.count       = t.size();
        s.device      = device;
        return s;
    }
};

/// Starts a device-memory call of an engine on `backend`:`device_id` with
/// input array `input`: checks that they share a GPU and resolves `stream`.
inline DeviceCall device_call(std::string_view what,
                              Backend backend,
                              int device_id,
                              const DeviceArray& input,
                              const py::object& stream) {
    const auto& dev = input.device;
    if (backend == Backend::kCPU) {
        throw std::invalid_argument(fmt::format(
            "{}: got a {} device array, but this instance runs on the cpu "
            "backend; construct it with backend='{}' or pass a NumPy array",
            what, to_string(dev.backend), to_string(dev.backend)));
    }
    const Device engine{.backend = backend, .id = device_id};
    if (dev.backend != backend ||
        (dev.id != device_id && dev.id != kAnyDevice)) {
        throw std::invalid_argument(
            fmt::format("{}: the array is on {} but this instance runs on {}",
                        what, device_name(dev), device_name(engine)));
    }
    return {.what   = what,
            .device = engine,
            .stream = resolve_stream(stream, input.obj)};
}

/// The output of a device call: the array returned to Python and its memory.
struct DeviceOutput {
    py::object array;
    DeviceTensor tensor;
};

/// `out` (a writeable, C-contiguous T device array of at least prod(shape)
/// elements on the call's device, returned as a `shape` view of its start),
/// or a new `shape` array from `like`'s array library, allocated on the
/// call's stream.
template <typename T>
DeviceOutput device_output(const DeviceCall& call,
                           py::handle like,
                           const py::object& out,
                           const std::vector<SizeType>& shape) {
    SizeType count = 1;
    py::tuple shape_tuple(shape.size());
    for (std::size_t i = 0; i < shape.size(); ++i) {
        count *= shape[i];
        shape_tuple[i] = py::int_(shape[i]);
    }
    const bool fresh = out.is_none();
    py::object array =
        fresh ? device_helper("empty")(like, shape_tuple, dtype_name<T>(),
                                       call.stream, call.device.id)
              : out;
    auto tensor = call.consume<T>(array, "out", /*writable=*/true);
    if (tensor.size() < count) {
        throw std::invalid_argument(
            fmt::format("{}: out has {} elements, needs at least {}", call.what,
                        tensor.size(), count));
    }
    if (!fresh) {
        array = device_helper("view")(out, count, shape_tuple);
    }
    return {.array = std::move(array), .tensor = std::move(tensor)};
}

/// Rejects overlapping byte ranges between two device tensors on the same GPU.
inline void check_disjoint_device(const DeviceTensor& in,
                                  const DeviceTensor& out,
                                  std::string_view name) {
    const auto& a = in.tensor();
    const auto& b = out.tensor();
    if (a.data == nullptr || b.data == nullptr) {
        return;
    }
    const SizeType a_bytes =
        in.size() * ((static_cast<SizeType>(a.dtype.bits) * a.dtype.lanes) / 8);
    const SizeType b_bytes =
        out.size() *
        ((static_cast<SizeType>(b.dtype.bits) * b.dtype.lanes) / 8);
    const auto* a_ptr = static_cast<const uint8_t*>(a.data) + a.byte_offset;
    const auto* b_ptr = static_cast<const uint8_t*>(b.data) + b.byte_offset;
    check_disjoint_bytes(a_ptr, a_bytes, b_ptr, b_bytes, name);
}

/// Device-memory save_history(): the engine's streaming history into `out`
/// (T elements), asynchronously on the stream. Returns `out`.
template <typename T, typename Engine>
py::object save_history_device(const Engine& eng,
                               std::string_view what,
                               const DeviceArray& out,
                               const py::object& stream) {
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), out, stream);
    const auto t = call.consume<T>(out.obj, "out", /*writable=*/true);
    {
        const py::gil_scoped_release release;
        eng.save_history(call.span<T>(t), call.native_stream());
    }
    return out.obj;
}

/// Device-memory load_history(), asynchronously on the stream.
template <typename T, typename Engine>
void load_history_device(Engine& eng,
                         std::string_view what,
                         const DeviceArray& history,
                         const py::object& stream) {
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), history, stream);
    const auto t = call.consume<T>(history.obj, "history", false);
    const py::gil_scoped_release release;
    eng.load_history(call.span<const T>(t), call.native_stream());
}

/// Checks a float32 DDMT-family waterfall (nchans, nsamps) or (nbeams,
/// nchans, nsamps) against the engine; returns nsamps.
template <typename Engine>
SizeType ddmt_waterfall_nsamps(const Engine& eng,
                               const DeviceCall& call,
                               const DeviceTensor& waterfall) {
    const auto& dl = waterfall.tensor();
    const std::span<const int64_t> shape(dl.shape,
                                         static_cast<SizeType>(dl.ndim));
    check_input_shape(call.what, "waterfall", shape, eng.get_nbeams(),
                      eng.get_plan().get_nchans(), 0, "nchans, nsamps");
    return static_cast<SizeType>(shape.back());
}

/// Checks a packed DDMT-family input against the engine: channel-major
/// (nchans, row_bytes) or time-major (nsamps, sample_bytes) at the plan's
/// nbits, with a leading beam axis for nbeams > 1.
template <typename Engine, typename Extent>
void check_ddmt_packed_shape(const Engine& eng,
                             std::string_view what,
                             std::string_view name,
                             std::span<const Extent> shape,
                             SizeType nsamps,
                             bool time_major) {
    const auto& plan  = eng.get_plan();
    const auto nbits  = plan.get_nbits();
    const auto nchans = plan.get_nchans();
    if (time_major) {
        check_input_shape(what, name, shape, eng.get_nbeams(), nsamps,
                          packed_bytes(nchans, nbits), "nsamps, sample_bytes");
    } else {
        check_input_shape(what, name, shape, eng.get_nbeams(), nchans,
                          packed_bytes(nsamps, nbits), "nchans, row_bytes");
    }
}

/// Host-memory save_history(), returning a 1D C-contiguous NumPy array.
template <typename T, typename Engine>
py::array_t<T, py::array::c_style> save_history_host(const Engine& eng) {
    py::array_t<T, py::array::c_style> hist(
        static_cast<py::ssize_t>(eng.history_state_size()));
    const std::span<T> out(hist.mutable_data(), hist.size());
    {
        const py::gil_scoped_release release;
        eng.save_history(out);
    }
    return hist;
}

/// Host-memory load_history() from a C-contiguous NumPy array of exact dtype.
template <typename T, typename Engine>
void load_history_host(Engine& eng,
                       std::string_view what,
                       const char* dtype_name,
                       const py::array& hist_obj) {
    const auto hist = require_contiguous_array<T>(hist_obj, what, dtype_name);
    const std::span<const T> in(hist.data(), hist.size());
    const py::gil_scoped_release release;
    eng.load_history(in);
}

/// Host output shape of the DDMT family: (nbeams, ndm, nout) when beam_axis,
/// else (ndm, nout).
inline std::vector<py::ssize_t>
ddmt_out_shape(bool beam_axis, SizeType nbeams, SizeType ndm, SizeType nout) {
    if (beam_axis) {
        return {static_cast<py::ssize_t>(nbeams), static_cast<py::ssize_t>(ndm),
                static_cast<py::ssize_t>(nout)};
    }
    return {static_cast<py::ssize_t>(ndm), static_cast<py::ssize_t>(nout)};
}

/// Device-memory execute() of the DDMT family (DDMT, SDMT, DDMTFFT): `In`
/// input, `Out` output of shape (n_dm, nsamps_out), or
/// (lead_extent, n_dm, nsamps_out) when `lead_extent > 0`; `like` is the input
/// array. `run(in, out, stream)` calls the engine with the GIL released.
template <typename In, typename Out, typename Engine, typename Run>
py::object ddmt_execute_device(Engine& eng,
                               const DeviceCall& call,
                               py::handle like,
                               const DeviceTensor& input,
                               SizeType nsamps_out,
                               SizeType lead_extent,
                               const py::object& out,
                               Run&& run) {
    std::vector<SizeType> shape{eng.get_plan().get_container().dm_arr.size(),
                                nsamps_out};
    if (lead_extent > 0) {
        shape.insert(shape.begin(), lead_extent);
    }
    auto result = device_output<Out>(call, like, out, shape);
    check_disjoint_device(input, result.tensor, call.what);
    {
        const py::gil_scoped_release release;
        run(call.span<const In>(input), call.span<Out>(result.tensor),
            call.native_stream());
    }
    return std::move(result.array);
}

} // namespace dmt

namespace pybind11::detail {

template <> struct type_caster<dmt::DeviceArray> {
    PYBIND11_TYPE_CASTER(dmt::DeviceArray, const_name("DeviceArray"));

    bool load(handle src, bool /*convert*/) {
        const auto device = dmt::gpu_device_of(src);
        if (!device) {
            return false;
        }
        value = {.obj = reinterpret_borrow<object>(src), .device = *device};
        return true;
    }

    static handle cast(const dmt::DeviceArray& array,
                       return_value_policy /*policy*/,
                       handle /*parent*/) {
        return array.obj.inc_ref();
    }
};

} // namespace pybind11::detail
