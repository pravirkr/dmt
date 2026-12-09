#pragma once

/**
 * @file backend.hpp
 * @brief Execution backend selection and device-memory views.
 *
 * Every algorithm class takes an Exec constructor argument. The same header is
 * installed for every build; available() reports which backends this build of
 * the library contains. No GPU runtime header is included here.
 */

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <vector>

namespace dmt {

/// @brief Execution backend of an algorithm instance.
enum class Backend : std::uint8_t { kCPU, kCUDA, kHIP };

/// @brief Lower-case name: "cpu", "cuda" or "hip".
[[nodiscard]] std::string_view to_string(Backend backend) noexcept;

/// @brief Inverse of to_string().
/// @throws std::invalid_argument for an unknown name.
[[nodiscard]] Backend parse_backend(std::string_view name);

/// @brief Backends compiled into this build of the library ("cpu" first).
[[nodiscard]] std::vector<Backend> available_backends();

/// @brief Whether @p backend is compiled into this build.
[[nodiscard]] bool is_available(Backend backend);

/**
 * @brief Where and how an algorithm instance runs.
 *
 * `nthreads` is the number of OpenMP threads on Backend::kCPU. GPU backends
 * ignore it: compute runs on the device and their host-side work (staging of
 * host-memory calls, noise tables) runs on one thread; copying host arrays
 * fast is the caller's concern (pass device memory). `device` selects the
 * GPU device ordinal (ignored on CPU).
 * Constructing an algorithm with a backend this build does not contain
 * throws std::invalid_argument naming available_backends().
 */
struct Exec {
    Backend backend = Backend::kCPU;
    int nthreads    = 1;
    int device      = 0;

    [[nodiscard]] static constexpr Exec cpu(int nthreads = 1) noexcept {
        return {.backend = Backend::kCPU, .nthreads = nthreads, .device = 0};
    }
    [[nodiscard]] static constexpr Exec cuda(int device = 0) noexcept {
        return {.backend = Backend::kCUDA, .nthreads = 1, .device = device};
    }
    [[nodiscard]] static constexpr Exec hip(int device = 0) noexcept {
        return {.backend = Backend::kHIP, .nthreads = 1, .device = device};
    }
};

/**
 * @brief Non-owning handle to a backend queue: `cudaStream_t` for CUDA,
 * `hipStream_t` for HIP. Null means the backend's default stream. The caller
 * keeps it alive. Converts implicitly from the native handle, so a
 * `cudaStream_t` can be passed where a Stream is expected.
 *
 * Host-memory calls on a GPU backend run on the default stream and block.
 * An instance's device-memory calls run on the stream they are given. When
 * one instance mixes the two, synchronize that stream before the next
 * host-memory call: a non-blocking stream is not ordered with the default
 * one.
 */
struct Stream {
    void* native = nullptr;

    constexpr Stream() noexcept = default;
    constexpr Stream(void* handle) noexcept : native(handle) {} // NOLINT
};

/// @brief A device and ordinal. `id < 0` means "not stated".
struct Device {
    Backend backend = Backend::kCPU;
    int id          = -1;
};

/**
 * @brief Device ordinal of the memory at @p ptr, as the @p backend runtime
 * reports it, or -1 when @p ptr is not device memory of that runtime (host
 * memory, null) or @p backend is not a GPU backend of this build. Managed
 * memory reports the device it was allocated on.
 *
 * For interop layers that receive a bare device pointer without a device
 * (e.g. `__cuda_array_interface__`).
 */
[[nodiscard]] int pointer_device(Backend backend, const void* ptr);

/**
 * @brief Orders the work queued on @p consumer from now on after the work
 * already queued on @p producer, without blocking the host: an event is
 * recorded on @p producer and @p consumer waits for it. Does nothing when
 * both are the same stream.
 *
 * Both are native handles of @p backend on @p device: null is the default
 * stream; on CUDA, 1 and 2 are also accepted as `cudaStreamLegacy` and
 * `cudaStreamPerThread`.
 * @throws std::invalid_argument if @p backend is not a GPU backend of this
 * build.
 */
void stream_wait(Backend backend, int device, Stream consumer, Stream producer);

namespace backend_detail {

/// @brief Records a disable-timing GPU event on @p stream and returns an opaque
/// handle (nullptr on failure or non-GPU backend).
[[nodiscard]] void*
record_stream_event(Backend backend, int device, Stream stream) noexcept;

/// @brief True when @p event has completed (non-blocking query).
[[nodiscard]] bool
event_ready(Backend backend, int device, void* event) noexcept;

/// @brief Destroys @p event, optionally synchronizing it first.
void destroy_stream_event(Backend backend,
                          int device,
                          void* event,
                          bool wait) noexcept;

/// @brief Synchronizes @p stream on @p device (fallback when event creation
/// fails).
void stream_synchronize(Backend backend, int device, Stream stream) noexcept;

} // namespace backend_detail

/**
 * @brief Non-owning view of `size` elements of type T in device memory.
 *
 * Laid out like a DLPack tensor: `handle` is the allocation (the device
 * pointer on CUDA/HIP) and `byte_offset` the start of the view inside it.
 * There is deliberately no conversion from std::span: host and device memory
 * are told apart by which overload the caller writes, never by inspecting a
 * pointer. When `device` is stated, an engine rejects a view on another
 * device.
 */
template <typename T> struct DeviceSpan {
    void* handle            = nullptr;
    std::size_t byte_offset = 0;
    std::size_t count       = 0;
    Device device{};

    constexpr DeviceSpan() noexcept = default;
    /// View of @p n elements starting at device pointer @p ptr.
    constexpr DeviceSpan(T* ptr, std::size_t n, Device dev = {}) noexcept
        : handle(const_cast<std::remove_const_t<T>*>(ptr)),
          count(n),
          device(dev) {}
    /// DeviceSpan<T> converts to DeviceSpan<const T>.
    template <typename U>
        requires(std::is_same_v<const U, T> && !std::is_same_v<U, T>)
    constexpr DeviceSpan(const DeviceSpan<U>& other) noexcept // NOLINT
        : handle(other.handle),
          byte_offset(other.byte_offset),
          count(other.count),
          device(other.device) {}

    /// Start of the view, for pointer-addressed backends (CUDA, HIP).
    [[nodiscard]] T* data() const noexcept {
        if (handle == nullptr) {
            return nullptr;
        }
        return reinterpret_cast<T*>(static_cast<std::byte*>(handle) +
                                    byte_offset);
    }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return count; }
    [[nodiscard]] constexpr std::size_t size_bytes() const noexcept {
        return count * sizeof(T);
    }
    [[nodiscard]] constexpr bool empty() const noexcept { return count == 0; }

    /// @p n elements starting @p offset elements in. Keeps `handle` and
    /// advances `byte_offset`.
    [[nodiscard]] constexpr DeviceSpan subspan(std::size_t offset,
                                               std::size_t n) const noexcept {
        DeviceSpan out = *this;
        out.byte_offset += offset * sizeof(T);
        out.count = n;
        return out;
    }
};

} // namespace dmt
