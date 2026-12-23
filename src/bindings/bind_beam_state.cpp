#include <cstddef>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/common/beam_state.hpp"

#include "bindings/bind.hpp"
#include "bindings/boxcar_result.hpp"

namespace dmt {

namespace py = pybind11;

namespace {

std::string_view storage_name(BeamStorage s) noexcept {
    switch (s) {
    case BeamStorage::kHost:
        return "HOST";
    case BeamStorage::kPinnedHost:
        return "PINNED_HOST";
    case BeamStorage::kDevice:
        return "DEVICE";
    }
    return "UNKNOWN";
}

} // namespace

void bind_beam_state(py::module_& mod) {
    py::enum_<BeamStorage>(mod, "BeamStorage", R"doc(
        Memory residence for a swappable per-beam :class:`BeamState`.

        - ``HOST``: pageable host memory (default on CPU; bounced through
          pinned slots on GPU).
        - ``PINNED_HOST``: page-locked host memory for async H2D/D2H DMA
          overlap on GPU (falls back to host memory on CPU-only builds).
        - ``DEVICE``: resident on the engine's GPU device (default on GPU;
          rejected on CPU backends).
        )doc")
        .value("HOST", BeamStorage::kHost)
        .value("PINNED_HOST", BeamStorage::kPinnedHost)
        .value("DEVICE", BeamStorage::kDevice);

    py::class_<BeamState>(mod, "BeamState", R"doc(
        Opaque, non-copyable per-beam streaming state swappable into a single
        shared intensity engine (``nbeams == 1``).

        Create via ``engine.create_beam_state()``,
        ``engine.create_beam_states(n)``, or ``engine.load_beam_state(data)``.
        Serialize with :meth:`save` instead of ``copy`` or ``pickle``.
        )doc")
        .def("__bool__",
             [](const BeamState& s) { return static_cast<bool>(s); })
        .def_property_readonly("layout_id", &BeamState::layout_id)
        .def_property_readonly("payload_bytes", &BeamState::payload_bytes)
        .def_property_readonly("storage", &BeamState::storage)
        .def_property_readonly("device", &BeamState::device)
        .def_property_readonly("stream_position", &BeamState::stream_position)
        .def_property_readonly("ended", &BeamState::ended)
        .def_property_readonly("serialized_bytes", &BeamState::serialized_bytes)
        .def_property_readonly("candidate_frontier",
                               &BeamState::candidate_frontier)
        .def_property_readonly(
            "result",
            [](const BeamState& s) -> py::object {
                const auto* r = s.result();
                if (r == nullptr) {
                    return py::none();
                }
                return py::cast(own_result(*r));
            },
            "Most recent owned BoxcarResult for this beam (None if not a "
            "boxcar engine or before the first call).")
        .def(
            "save",
            [](const BeamState& s) {
                std::vector<std::byte> bytes;
                {
                    const py::gil_scoped_release release;
                    bytes = s.save();
                }
                return py::bytes(reinterpret_cast<const char*>(bytes.data()),
                                 bytes.size());
            },
            "Serialize this beam's complete streaming state to bytes (valid "
            "for the same checkpoint format version and matching engine "
            "configuration).")
        .def("__repr__",
             [](const BeamState& s) {
                 return fmt::format(
                     "BeamState(payload_bytes={}, storage=BeamStorage.{}, "
                     "device={}, stream_position={}, ended={})",
                     s.payload_bytes(), storage_name(s.storage()), s.device(),
                     s.stream_position(), s.ended() ? "True" : "False");
             })
        .def("__copy__",
             [](const BeamState&) -> py::object {
                 throw py::type_error(
                     "BeamState is not copyable; use state.save() and "
                     "engine.load_beam_state(data)");
             })
        .def("__deepcopy__",
             [](const BeamState&, const py::object&) -> py::object {
                 throw py::type_error(
                     "BeamState is not copyable; use state.save() and "
                     "engine.load_beam_state(data)");
             })
        .def("__reduce__", [](const BeamState&) -> py::object {
            throw py::type_error(
                "BeamState is not picklable; use state.save() and "
                "engine.load_beam_state(data)");
        });
}

} // namespace dmt
