#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/dmt.hpp"
#include "dmt/utils/simulate.hpp"

#include "bindings/bind.hpp"
#include "bindings/boxcar_result.hpp"
#include "dlpack_utils.hpp"
#include "pybind_utils.hpp"

namespace dmt {
using algorithms::BasebandDechirp;
using algorithms::BasebandFilterbank;
using algorithms::CohFDMT;
using algorithms::CohFDMTBoxcar;
using algorithms::FDMTBoxcarMemoryUsage;

namespace py = pybind11;
using namespace pybind11::literals; // NOLINT

namespace {

using ByteArray = py::array_t<uint8_t, py::array::c_style>;

// Baseband samples as given: bytes (uint8 or int8, decoded per the
// config's BasebandFormat) or complex64 (BasebandFormat nbits = 32).
bool host_complex(const py::array& arr) {
    return arr.dtype().equal(py::dtype::of<std::complex<float>>());
}

// A C-contiguous host block of element type T (uint8_t: any 1-byte integer
// array; std::complex<float>: complex64), any shape.
template <typename T>
std::span<const T> host_view(const py::array& arr, const char* name) {
    const bool ok = std::is_same_v<T, uint8_t>
                        ? arr.itemsize() == 1 && (arr.dtype().kind() == 'u' ||
                                                  arr.dtype().kind() == 'i')
                        : host_complex(arr);
    if (!ok) {
        throw py::type_error(fmt::format(
            "{}: baseband blocks must be uint8 or int8 arrays (the config's "
            "BasebandFormat decides the decoding), or complex64 for nbits = "
            "32, all groups alike",
            name));
    }
    if ((arr.flags() & py::array::c_style) == 0) {
        throw py::value_error(
            fmt::format("{}: baseband blocks must be C-contiguous", name));
    }
    return {static_cast<const T*>(arr.data()),
            static_cast<SizeType>(arr.size())};
}

// A per-call mask's host storage: the channel mask and the notch ranges
// ((n, 2) MHz, or a sequence of (f_lo, f_hi) pairs).
struct PyMask {
    std::vector<uint8_t> channel;
    std::vector<FreqRange> notch;
    [[nodiscard]] CohFDMTMask view() const { return {channel, notch}; }
};

PyMask extract_mask(const py::object& mask,
                    const py::object& notch,
                    const char* name) {
    PyMask m;
    m.channel = extract_kill_mask(mask);
    if (notch.is_none()) {
        return m;
    }
    if (py::hasattr(notch, "__cuda_array_interface__") ||
        has_non_host_dlpack_device(notch)) {
        throw py::type_error(fmt::format(
            "{}: notch must be a host array or sequence, got a device array",
            name));
    }
    const auto arr =
        py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
            notch);
    if (!arr) {
        throw py::type_error(
            fmt::format("{}: notch must be an (n, 2) array or a sequence of "
                        "(f_lo, f_hi) pairs in MHz",
                        name));
    }
    const bool empty_list = (arr.ndim() == 1 && arr.shape(0) == 0);
    if (!empty_list && (arr.ndim() != 2 || arr.shape(1) != 2)) {
        throw py::value_error(
            fmt::format("{}: notch must have shape (n, 2) of (f_lo, f_hi) "
                        "pairs in MHz",
                        name));
    }
    const auto is_finite_d = [](double v) noexcept {
        return (std::bit_cast<uint64_t>(v) & 0x7FF0000000000000ULL) !=
               0x7FF0000000000000ULL;
    };
    const auto n =
        empty_list ? SizeType{0} : static_cast<SizeType>(arr.shape(0));
    m.notch.resize(n);
    for (SizeType i = 0; i < n; ++i) {
        const double f_lo = arr.at(i, 0);
        const double f_hi = arr.at(i, 1);
        if (!is_finite_d(f_lo) || !is_finite_d(f_hi) || f_lo > f_hi) {
            throw py::value_error(fmt::format(
                "{}: notch[{}] must be finite with f_lo <= f_hi", name, i));
        }
        m.notch[i] = {f_lo, f_hi};
    }
    return m;
}

// One call: execute(), or execute_tail() when n_valid is set. Returns the
// valid output samples per row (output_nsamps for execute()).
struct CohCall {
    const char* name = nullptr;
    std::optional<SizeType> n_valid;
    const PyMask& mask;
};

template <typename Groups, typename Out>
SizeType coh_run(const CohFDMT& coh,
                 const CohCall& c,
                 const Groups& groups,
                 Out out,
                 Stream stream) {
    constexpr bool kDevice = std::is_same_v<Out, DeviceSpan<float>>;
    const py::gil_scoped_release release;
    if (c.n_valid) {
        if constexpr (kDevice) {
            return coh.execute_tail(groups, *c.n_valid, out, c.mask.view(),
                                    stream);
        } else {
            return coh.execute_tail(groups, *c.n_valid, out, c.mask.view());
        }
    }
    if constexpr (kDevice) {
        coh.execute(groups, out, c.mask.view(), stream);
    } else {
        coh.execute(groups, out, c.mask.view());
    }
    return coh.get_plan().get_output_nsamps();
}

// Device groups of one call: every group a C-contiguous device array on
// the instance's device, all 1-byte integers or all complex64 (`complex`).
struct DeviceGroups {
    std::vector<DeviceTensor> tensors;
    bool complex = false;
};

DeviceGroups consume_groups(const DeviceCall& call,
                            const std::vector<py::object>& items,
                            const char* name) {
    DeviceGroups g;
    g.tensors.reserve(items.size());
    auto& tensors = g.tensors;
    bool& complex = g.complex;
    for (const auto& item : items) {
        auto t             = call.consume(item, "every baseband block");
        const auto dtype   = t.tensor().dtype;
        const bool is_byte = (dtype.code == kDLUInt || dtype.code == kDLInt) &&
                             dtype.bits == 8 && dtype.lanes == 1;
        const bool is_complex =
            dtype.code == kDLComplex && dtype.bits == 64 && dtype.lanes == 1;
        if ((!is_byte && !is_complex) ||
            (!tensors.empty() && complex != is_complex)) {
            throw py::type_error(fmt::format(
                "{}: baseband blocks must be uint8 or int8 arrays (the "
                "config's BasebandFormat decides the decoding), or complex64 "
                "for nbits = 32, all groups alike; got {}",
                name, dl_dtype_name(dtype)));
        }
        complex = is_complex;
        if (!t.is_c_contiguous()) {
            throw py::value_error(
                fmt::format("{}: baseband blocks must be C-contiguous", name));
        }
        tensors.push_back(std::move(t));
    }
    return g;
}

// The groups of `data`: a list or tuple (one array per subband group), or
// one array.
std::vector<py::object> group_items(const py::object& data) {
    std::vector<py::object> items;
    if (py::isinstance<py::list>(data) || py::isinstance<py::tuple>(data)) {
        for (const auto& item : data) {
            items.push_back(py::reinterpret_borrow<py::object>(item));
        }
    } else {
        items.push_back(data);
    }
    return items;
}

// Host groups of one call, kept alive (and contiguous) for it.
std::vector<py::array> host_groups(const std::vector<py::object>& items,
                                   const py::object& stream,
                                   const char* name) {
    if (!stream.is_none()) {
        throw py::type_error(fmt::format(
            "{}: stream applies to device arrays only, got host data", name));
    }
    std::vector<py::array> arrays;
    arrays.reserve(items.size());
    for (const auto& item : items) {
        if (gpu_device_of(item).has_value()) {
            throw py::type_error(fmt::format(
                "{}: every baseband block must be on the host or on the "
                "device, not mixed",
                name));
        }
        arrays.push_back(py::array::ensure(item));
        if (!arrays.back()) {
            throw py::type_error(
                fmt::format("{}: expected a NumPy array or a list of arrays "
                            "(one per subband group)",
                            name));
        }
    }
    return arrays;
}

// Device-memory call: the result is a device array of the first group's
// library (or a view of `out`).
std::pair<py::object, SizeType>
coh_execute_device(const CohFDMT& coh,
                   const std::vector<py::object>& items,
                   const Device& device,
                   const py::object& out,
                   const py::object& stream,
                   const CohCall& c) {
    const DeviceCall call = device_call(
        c.name, coh.backend(), coh.device(),
        DeviceArray{.obj = items.front(), .device = device}, stream);
    const DeviceGroups g = consume_groups(call, items, c.name);
    const auto& plan     = coh.get_plan();
    auto result          = device_output<float>(
        call, items.front(), out, {plan.get_ndm(), plan.get_output_nsamps()});
    for (const auto& t : g.tensors) {
        check_disjoint_device(t, result.tensor, c.name);
    }
    const auto run = [&]<typename T>() {
        std::vector<DeviceSpan<const T>> groups;
        groups.reserve(g.tensors.size());
        for (const auto& t : g.tensors) {
            groups.push_back(call.span<const T>(t));
        }
        return coh_run(coh, c, std::span<const DeviceSpan<const T>>(groups),
                       call.span<float>(result.tensor), call.native_stream());
    };
    const SizeType n = g.complex
                           ? run.template operator()<std::complex<float>>()
                           : run.template operator()<uint8_t>();
    return {std::move(result.array), n};
}

std::pair<py::object, SizeType> coh_execute_any(const CohFDMT& coh,
                                                const py::object& data,
                                                const py::object& out,
                                                const py::object& stream,
                                                const CohCall& c) {
    const auto items = group_items(data);
    if (!items.empty()) {
        if (const auto device = gpu_device_of(items.front())) {
            return coh_execute_device(coh, items, *device, out, stream, c);
        }
    }
    const auto arrays = host_groups(items, stream, c.name);
    if (!out.is_none() && !py::isinstance<py::array>(out)) {
        throw py::type_error(
            fmt::format("{}: out must be a NumPy array for host data", c.name));
    }
    auto buf = float_output_buffer(
        coh.get_dmt_size(), "CohFDMT", "dmt_size",
        out.is_none() ? std::nullopt
                      : std::optional<py::array>(out.cast<py::array>()));
    const std::span<float> dmt(buf.mutable_data(), buf.size());
    for (const auto& a : arrays) {
        check_disjoint_bytes(a.data(), static_cast<SizeType>(a.nbytes()),
                             dmt.data(), dmt.size_bytes(), c.name);
    }
    const auto run = [&]<typename T>() {
        std::vector<std::span<const T>> groups;
        groups.reserve(arrays.size());
        for (const auto& a : arrays) {
            groups.push_back(host_view<T>(a, c.name));
        }
        return coh_run(coh, c, std::span<const std::span<const T>>(groups), dmt,
                       Stream{});
    };
    const bool complex = !arrays.empty() && host_complex(arrays.front());
    const SizeType n = complex ? run.template operator()<std::complex<float>>()
                               : run.template operator()<uint8_t>();
    const auto& plan = coh.get_plan();
    const auto ndm   = static_cast<py::ssize_t>(plan.get_ndm());
    const auto nout  = static_cast<py::ssize_t>(plan.get_output_nsamps());
    const auto fsize = static_cast<py::ssize_t>(sizeof(float));
    return {py::array_t<float>({ndm, nout}, {nout * fsize, fsize},
                               buf.mutable_data(), buf),
            n};
}

py::object coh_execute(const CohFDMT& coh,
                       const py::object& data,
                       const py::object& out,
                       const py::object& stream,
                       const py::object& mask_obj,
                       const py::object& notch_obj) {
    const PyMask mask = extract_mask(mask_obj, notch_obj, "CohFDMT.execute");
    return coh_execute_any(
               coh, data, out, stream,
               {.name = "CohFDMT.execute", .n_valid = {}, .mask = mask})
        .first;
}

py::tuple coh_execute_tail(const CohFDMT& coh,
                           const py::object& data,
                           SizeType n_valid,
                           const py::object& out,
                           const py::object& stream,
                           const py::object& mask_obj,
                           const py::object& notch_obj) {
    const PyMask mask =
        extract_mask(mask_obj, notch_obj, "CohFDMT.execute_tail");
    auto [array, n] = coh_execute_any(
        coh, data, out, stream,
        {.name = "CohFDMT.execute_tail", .n_valid = n_valid, .mask = mask});
    return py::make_tuple(std::move(array), n);
}

py::dict coh_stats_dict(CohFDMTBlockStats st, SizeType nsub) {
    const auto nchans = static_cast<py::ssize_t>(st.live.size());
    const auto ns     = static_cast<py::ssize_t>(nsub);
    const bool chans  = !st.channel_power.empty();
    py::array chpow   = as_pyarray(std::move(st.channel_power));
    if (chans) {
        chpow = chpow.reshape({nchans, py::ssize_t{2}});
    }
    return py::dict(
        "channel_power"_a = chpow, "live"_a = as_pyarray(std::move(st.live)),
        "nlive"_a = st.nlive,
        "clip_count"_a =
            as_pyarray(std::move(st.clip_count)).reshape({ns, py::ssize_t{2}}),
        "dc_mean"_a =
            as_pyarray(std::move(st.dc_mean)).reshape({ns, py::ssize_t{2}}),
        "power"_a =
            as_pyarray(std::move(st.power)).reshape({ns, py::ssize_t{2}}));
}

template <typename Groups> constexpr bool kDeviceGroups = false;
template <typename T>
constexpr bool kDeviceGroups<std::span<const DeviceSpan<const T>>> = true;

// One CohFDMTBoxcar call: execute(), or execute_tail() when n_valid is set.
template <typename Groups>
CandidateResultView box_run(CohFDMTBoxcar& search,
                            const CohCall& c,
                            const Groups& groups,
                            Stream stream) {
    constexpr bool kDevice = kDeviceGroups<Groups>;
    const py::gil_scoped_release release;
    if (c.n_valid) {
        if constexpr (kDevice) {
            return search.execute_tail(groups, *c.n_valid, c.mask.view(),
                                       stream);
        } else {
            return search.execute_tail(groups, *c.n_valid, c.mask.view());
        }
    }
    if constexpr (kDevice) {
        return search.execute(groups, c.mask.view(), stream);
    } else {
        return search.execute(groups, c.mask.view());
    }
}

// A CohFDMTBoxcar call on host or device groups; the candidates are copied
// (the call's view is valid only until the next call).
BoxcarResult box_execute_any(CohFDMTBoxcar& search,
                             const py::object& data,
                             const py::object& stream,
                             const CohCall& c) {
    const auto items = group_items(data);
    if (!items.empty()) {
        if (const auto device = gpu_device_of(items.front())) {
            const DeviceCall call = device_call(
                c.name, search.backend(), search.device(),
                DeviceArray{.obj = items.front(), .device = *device}, stream);
            const DeviceGroups g = consume_groups(call, items, c.name);
            const auto run       = [&]<typename T>() {
                std::vector<DeviceSpan<const T>> groups;
                groups.reserve(g.tensors.size());
                for (const auto& t : g.tensors) {
                    groups.push_back(call.span<const T>(t));
                }
                return box_run(search, c,
                               std::span<const DeviceSpan<const T>>(groups),
                               call.native_stream());
            };
            return own_result(
                g.complex ? run.template operator()<std::complex<float>>()
                          : run.template operator()<uint8_t>());
        }
    }
    const auto arrays = host_groups(items, stream, c.name);
    const auto run    = [&]<typename T>() {
        std::vector<std::span<const T>> groups;
        groups.reserve(arrays.size());
        for (const auto& a : arrays) {
            groups.push_back(host_view<T>(a, c.name));
        }
        return box_run(search, c, std::span<const std::span<const T>>(groups),
                       Stream{});
    };
    const bool complex = !arrays.empty() && host_complex(arrays.front());
    return own_result(complex ? run.template operator()<std::complex<float>>()
                              : run.template operator()<uint8_t>());
}

py::object fb_execute(const BasebandFilterbank& fb,
                      const py::object& data,
                      const py::object& out,
                      const py::object& stream) {
    constexpr const char* kName = "BasebandFilterbank.execute";
    const auto items            = group_items(data);
    const auto nout             = fb.get_output_nsamps();
    const auto nchans           = fb.get_nchans();
    const bool per_pol          = fb.get_config().per_pol;

    if (!items.empty()) {
        if (const auto device = gpu_device_of(items.front())) {
            const DeviceCall call = device_call(
                kName, fb.backend(), fb.device(),
                DeviceArray{.obj = items.front(), .device = *device}, stream);
            const DeviceGroups g = consume_groups(call, items, kName);
            std::vector<SizeType> shape{nout, nchans};
            if (per_pol) {
                shape.insert(shape.begin(), SizeType{2});
            }
            auto result = device_output<float>(call, items.front(), out, shape);
            for (const auto& t : g.tensors) {
                check_disjoint_device(t, result.tensor, kName);
            }
            const auto run = [&]<typename T>() {
                std::vector<DeviceSpan<const T>> groups;
                groups.reserve(g.tensors.size());
                for (const auto& t : g.tensors) {
                    groups.push_back(call.span<const T>(t));
                }
                const py::gil_scoped_release release;
                fb.execute(std::span<const DeviceSpan<const T>>(groups),
                           call.span<float>(result.tensor),
                           call.native_stream());
            };
            if (g.complex) {
                run.template operator()<std::complex<float>>();
            } else {
                run.template operator()<uint8_t>();
            }
            return std::move(result.array);
        }
    }

    const auto arrays = host_groups(items, stream, kName);
    if (!out.is_none() && !py::isinstance<py::array>(out)) {
        throw py::type_error(
            fmt::format("{}: out must be a NumPy array for host data", kName));
    }
    auto buf = float_output_buffer(
        fb.get_output_size(), "BasebandFilterbank", "output_size",
        out.is_none() ? std::nullopt
                      : std::optional<py::array>(out.cast<py::array>()));
    const std::span<float> dst(buf.mutable_data(), buf.size());
    for (const auto& a : arrays) {
        check_disjoint_bytes(a.data(), static_cast<SizeType>(a.nbytes()),
                             dst.data(), dst.size_bytes(), kName);
    }
    const auto run = [&]<typename T>() {
        std::vector<std::span<const T>> groups;
        groups.reserve(arrays.size());
        for (const auto& a : arrays) {
            groups.push_back(host_view<T>(a, kName));
        }
        const py::gil_scoped_release release;
        fb.execute(std::span<const std::span<const T>>(groups), dst);
    };
    const bool complex = !arrays.empty() && host_complex(arrays.front());
    if (complex) {
        run.template operator()<std::complex<float>>();
    } else {
        run.template operator()<uint8_t>();
    }

    const auto sn    = static_cast<py::ssize_t>(nout);
    const auto sc    = static_cast<py::ssize_t>(nchans);
    const auto fsize = static_cast<py::ssize_t>(sizeof(float));
    if (per_pol) {
        return py::array_t<float>({py::ssize_t{2}, sn, sc},
                                  {sn * sc * fsize, sc * fsize, fsize},
                                  buf.mutable_data(), buf);
    }
    return py::array_t<float>({sn, sc}, {sc * fsize, fsize}, buf.mutable_data(),
                              buf);
}

py::object dc_execute(const BasebandDechirp& dc,
                      const py::object& data,
                      const py::object& out,
                      const py::object& stream) {
    constexpr const char* kName = "BasebandDechirp.execute";
    const auto items            = group_items(data);
    const auto nsub             = dc.get_nsub();
    const auto nout             = dc.get_output_nsamps();

    if (!items.empty()) {
        if (const auto device = gpu_device_of(items.front())) {
            const DeviceCall call = device_call(
                kName, dc.backend(), dc.device(),
                DeviceArray{.obj = items.front(), .device = *device}, stream);
            const DeviceGroups g = consume_groups(call, items, kName);
            auto result          = device_output<std::complex<float>>(
                call, items.front(), out, {nsub, nout, SizeType{2}});
            for (const auto& t : g.tensors) {
                check_disjoint_device(t, result.tensor, kName);
            }
            const auto run = [&]<typename T>() {
                std::vector<DeviceSpan<const T>> groups;
                groups.reserve(g.tensors.size());
                for (const auto& t : g.tensors) {
                    groups.push_back(call.span<const T>(t));
                }
                const py::gil_scoped_release release;
                dc.execute(std::span<const DeviceSpan<const T>>(groups),
                           call.span<ComplexType>(result.tensor),
                           call.native_stream());
            };
            if (g.complex) {
                run.template operator()<std::complex<float>>();
            } else {
                run.template operator()<uint8_t>();
            }
            return std::move(result.array);
        }
    }

    const auto arrays = host_groups(items, stream, kName);
    if (!out.is_none() && !py::isinstance<py::array>(out)) {
        throw py::type_error(
            fmt::format("{}: out must be a NumPy array for host data", kName));
    }
    auto buf = shaped_output<std::complex<float>>(
        {static_cast<py::ssize_t>(nsub), static_cast<py::ssize_t>(nout),
         py::ssize_t{2}},
        kName,
        out.is_none() ? std::nullopt
                      : std::optional<py::array>(out.cast<py::array>()));
    const std::span<ComplexType> dst(buf.mutable_data(),
                                     static_cast<SizeType>(buf.size()));
    for (const auto& a : arrays) {
        check_disjoint_bytes(a.data(), static_cast<SizeType>(a.nbytes()),
                             dst.data(), dst.size_bytes(), kName);
    }
    const auto run = [&]<typename T>() {
        std::vector<std::span<const T>> groups;
        groups.reserve(arrays.size());
        for (const auto& a : arrays) {
            groups.push_back(host_view<T>(a, kName));
        }
        const py::gil_scoped_release release;
        dc.execute(std::span<const std::span<const T>>(groups), dst);
    };
    const bool complex = !arrays.empty() && host_complex(arrays.front());
    if (complex) {
        run.template operator()<std::complex<float>>();
    } else {
        run.template operator()<uint8_t>();
    }
    return buf;
}

} // namespace

void bind_cfdmt(py::module_& mod) {
    mod.def(
        "generate_pure_frb",
        [](SizeType nchans, SizeType nsamps, float f_min, float f_max, float dt,
           float pulse_toa, float amplitude = 1.0F) {
            auto [arr, nsamps_dispersed] = utils::generate_pure_frb(
                nchans, nsamps, f_min, f_max, dt, pulse_toa, amplitude);
            return std::make_tuple(as_pyarray(std::move(arr)),
                                   nsamps_dispersed);
        },
        "nchans"_a, "nsamps"_a, "f_min"_a, "f_max"_a, "dt"_a, "pulse_toa"_a,
        "amplitude"_a = 1.0F,
        R"doc(
        Inject a noise-free dispersed pulse into a zero waterfall.

        Parameters
        ----------
        nchans, nsamps : int
            Waterfall shape.
        f_min, f_max : float
            Band edges in MHz.
        dt : float
            Total delay across the band, in samples.
        pulse_toa : float
            Pulse time of arrival at the lowest channel, in samples.
        amplitude : float, optional
            Per-channel integrated fluence (sum of weights deposited into each
            channel, default 1; peak sample value scales as
            ``amplitude / dt_sub``).

        Returns
        -------
        waterfall : numpy.ndarray
            Flattened ``float32`` array of length ``nchans * nsamps``.
        n_dispersed : int
            Number of samples that received energy.
        )doc");

    py::class_<BasebandFormat>(mod, "BasebandFormat",
                               R"doc(
        Layout and encoding of a block of complex dual-polarisation baseband.

        Parameters
        ----------
        order : str, optional
            Axis order, outermost first: any permutation of the tokens
            ``P`` (polarisation), ``RI`` (real/imaginary), ``T`` (time) and
            ``F`` (subband). ``"FTPRI"`` (default) is GUPPI raw; ``"PRITF"``
            is LOFAR; ``"TFPRI"`` is time-major PSRDADA.
        nbits : {8, 4, 2, 32}, optional
            Bits per real element (default 8; 32 selects float32 real/imag,
            i.e. ``complex64`` with ``RI`` innermost).
        is_signed : bool, optional
            Two's complement (default) or offset binary (``uint8 - 128``,
            4-bit ``code - 8``). Ignored for 2-bit.
        msb_first : bool, optional
            Sub-byte packing: first element in the high bits (default; GUPPI
            4-bit, real in the high nibble) or the low bits (VDIF 2-bit).
        levels_2bit : tuple of 4 float, optional
            Value of each 2-bit code (default VDIF: -3.3359, -1, 1, 3.3359).
        descending : bool, optional, keyword-only
            Subbands (the F axis and ``CohFDMTConfig.subband_groups``) run
            from the highest frequency down (e.g. GUPPI ``CHAN_BW < 0``).
            Default False.
        lower_sideband : bool, optional, keyword-only
            Each subband's spectrum is inverted (lower sideband: the
            conjugates of upper-sideband voltages). Default False. A mirrored
            band (negative channel width) usually needs both; check with a
            known pulsar.
        )doc")
        .def(py::init([](std::string order, SizeType nbits, bool is_signed,
                         bool msb_first, std::array<float, 4> levels_2bit,
                         bool descending, bool lower_sideband) {
                 return BasebandFormat{.order          = std::move(order),
                                       .nbits          = nbits,
                                       .is_signed      = is_signed,
                                       .msb_first      = msb_first,
                                       .levels_2bit    = levels_2bit,
                                       .descending     = descending,
                                       .lower_sideband = lower_sideband};
             }),
             "order"_a = "FTPRI", "nbits"_a = 8, "is_signed"_a = true,
             "msb_first"_a = true,
             "levels_2bit"_a =
                 std::array<float, 4>{-3.3359F, -1.0F, 1.0F, 3.3359F},
             py::kw_only(), "descending"_a = false, "lower_sideband"_a = false)
        .def_readwrite("order", &BasebandFormat::order)
        .def_readwrite("nbits", &BasebandFormat::nbits)
        .def_readwrite("is_signed", &BasebandFormat::is_signed)
        .def_readwrite("msb_first", &BasebandFormat::msb_first)
        .def_readwrite("levels_2bit", &BasebandFormat::levels_2bit)
        .def_readwrite("descending", &BasebandFormat::descending)
        .def_readwrite("lower_sideband", &BasebandFormat::lower_sideband)
        .def("__repr__", [](const BasebandFormat& f) {
            return fmt::format(
                "BasebandFormat(order='{}', nbits={}, is_signed={}, "
                "msb_first={}, descending={}, lower_sideband={})",
                f.order, f.nbits, f.is_signed ? "True" : "False",
                f.msb_first ? "True" : "False", f.descending ? "True" : "False",
                f.lower_sideband ? "True" : "False");
        });

    py::class_<CohFDMTConfig>(mod, "CohFDMTConfig",
                              R"doc(
        Parameters of a CohFDMT search (see :class:`CohFDMTPlan`).

        Parameters
        ----------
        f_center : float
            Centre of the whole band (all subbands) in MHz.
        bw_sub : float
            Subband bandwidth in MHz; the sampling interval is 1 / bw_sub.
        nsub : int
            Number of subbands (all groups).
        t_p : float
            Target detected time resolution in seconds (rounded to n_p
            subband samples, n_p 2,3,5,7-smooth).
        dm_min, dm_max : float
            DM search range in pc cm^-3.
        block_nsamps : int, optional
            Raw samples per subband per block (0 = automatic).
        nbin : int, optional
            Forward FFT length, a multiple of n_p (0 = automatic).
        smear_tol : float, optional
            Largest residual intra-channel smearing, in output samples
            (default 1, the Zackay & Ofek criterion).
        filter_leakage : float, optional
            Share of the channel filter's impulse-response energy allowed
            past each FFT block's overlap (default 1e-4). Smaller values
            lengthen the overlap.
        dt_step : int, optional
            Stride between fine delay trials (default 1).
        normalize : bool, optional
            Normalise every channel to zero mean and unit variance
            (default True).
        remove_dc : bool, optional
            Zero baseband DC bin 0 of every subband's forward spectrum before
            channel power statistics and coherent dedispersion (default False).
        min_notch_bw_frac : float, optional
            Minimum surviving unnotched filter-power fraction in [0, 1] for a
            partially notched channel to stay live (default 0.5; 0 disables
            auto-kill).
        format : BasebandFormat, optional
            Input layout and encoding (default GUPPI FTPRI int8).
        subband_groups : list of int, optional
            Subbands per input group (e.g. per GUPPI node file); must sum
            to ``nsub``. Empty (default) = one group.
        skewed_input : bool, optional
            Read every subband from its own offset
            (``CohFDMTPlan.subband_read_offsets``), removing the dispersion
            delay at ``dm_min``: the block covers the sweep of ``dm_max -
            dm_min`` (default False).
        min_useful_fraction : float, optional
            Smallest share of the automatic block (excluding extra FFT blocks
            added for the search lead-in on ``CohFDMTBoxcar``) that is valid
            output (``CohFDMTPlan.useful_fraction``), in [0, 1) (default 0.25;
            0 turns it off). An explicit ``block_nsamps`` is never changed.
        max_memory_bytes : int, optional
            Memory budget in bytes for the automatic block and the engine
            (default 10 GiB); 0 = no limit.
        )doc")
        .def(
            py::init([](float f_center, float bw_sub, SizeType nsub, float t_p,
                        float dm_min, float dm_max, SizeType block_nsamps,
                        SizeType nbin, float smear_tol, float filter_leakage,
                        SizeType dt_step, bool normalize, bool remove_dc,
                        float min_notch_bw_frac, const BasebandFormat& format,
                        std::vector<SizeType> subband_groups, bool skewed_input,
                        float min_useful_fraction, SizeType max_memory_bytes) {
                return CohFDMTConfig{.f_center            = f_center,
                                     .bw_sub              = bw_sub,
                                     .nsub                = nsub,
                                     .t_p                 = t_p,
                                     .dm_min              = dm_min,
                                     .dm_max              = dm_max,
                                     .block_nsamps        = block_nsamps,
                                     .nbin                = nbin,
                                     .smear_tol           = smear_tol,
                                     .filter_leakage      = filter_leakage,
                                     .dt_step             = dt_step,
                                     .normalize           = normalize,
                                     .remove_dc           = remove_dc,
                                     .min_notch_bw_frac   = min_notch_bw_frac,
                                     .skewed_input        = skewed_input,
                                     .min_useful_fraction = min_useful_fraction,
                                     .max_memory_bytes    = max_memory_bytes,
                                     .format              = format,
                                     .subband_groups =
                                         std::move(subband_groups)};
            }),
            "f_center"_a, "bw_sub"_a, "nsub"_a, "t_p"_a, "dm_min"_a, "dm_max"_a,
            py::kw_only(), "block_nsamps"_a = 0, "nbin"_a = 0,
            "smear_tol"_a = 1.0F, "filter_leakage"_a = 1.0E-4F, "dt_step"_a = 1,
            "normalize"_a = true, "remove_dc"_a = false,
            "min_notch_bw_frac"_a = 0.5F, "format"_a = BasebandFormat{},
            "subband_groups"_a = std::vector<SizeType>{},
            "skewed_input"_a = false, "min_useful_fraction"_a = 0.25F,
            "max_memory_bytes"_a = SizeType{10} << 30)
        .def_readwrite("f_center", &CohFDMTConfig::f_center)
        .def_readwrite("bw_sub", &CohFDMTConfig::bw_sub)
        .def_readwrite("nsub", &CohFDMTConfig::nsub)
        .def_readwrite("t_p", &CohFDMTConfig::t_p)
        .def_readwrite("dm_min", &CohFDMTConfig::dm_min)
        .def_readwrite("dm_max", &CohFDMTConfig::dm_max)
        .def_readwrite("block_nsamps", &CohFDMTConfig::block_nsamps)
        .def_readwrite("nbin", &CohFDMTConfig::nbin)
        .def_readwrite("smear_tol", &CohFDMTConfig::smear_tol)
        .def_readwrite("filter_leakage", &CohFDMTConfig::filter_leakage)
        .def_readwrite("dt_step", &CohFDMTConfig::dt_step)
        .def_readwrite("normalize", &CohFDMTConfig::normalize)
        .def_readwrite("remove_dc", &CohFDMTConfig::remove_dc)
        .def_readwrite("min_notch_bw_frac", &CohFDMTConfig::min_notch_bw_frac)
        .def_readwrite("format", &CohFDMTConfig::format)
        .def_readwrite("subband_groups", &CohFDMTConfig::subband_groups)
        .def_readwrite("skewed_input", &CohFDMTConfig::skewed_input)
        .def_readwrite("min_useful_fraction",
                       &CohFDMTConfig::min_useful_fraction)
        .def_readwrite("max_memory_bytes", &CohFDMTConfig::max_memory_bytes)
        .def("__repr__", [](const CohFDMTConfig& c) {
            return fmt::format(
                "CohFDMTConfig(f_center={}, bw_sub={}, nsub={}, t_p={}, "
                "dm_min={}, dm_max={}, block_nsamps={}, nbin={}, "
                "max_memory_bytes={})",
                c.f_center, c.bw_sub, c.nsub, c.t_p, c.dm_min, c.dm_max,
                c.block_nsamps, c.nbin, c.max_memory_bytes);
        });

    py::class_<CohFDMTPlanEstimate>(mod, "CohFDMTPlanEstimate", R"doc(
        Plan and memory estimate returned by :meth:`CohFDMT.estimate_plan`
        without allocating any engine buffers.
        )doc")
        .def_readonly("plan", &CohFDMTPlanEstimate::plan,
                      "Resolved :class:`CohFDMTPlan` (including any "
                      "budget-fitted block length).")
        .def_readonly("memory", &CohFDMTPlanEstimate::memory,
                      "Exact construction-time :class:`CohFDMTMemoryUsage`.")
        .def("__repr__", [](const CohFDMTPlanEstimate& p) {
            return fmt::format(
                "CohFDMTPlanEstimate(block_nsamps={}, stride_nsamps={}, "
                "total={})",
                p.plan.get_block_nsamps(), p.plan.get_stride_nsamps(),
                p.memory.total());
        });

    py::class_<CohFDMT>(mod, "CohFDMT",
                        R"doc(
        Hybrid coherent + FDMT dedispersion search of baseband voltages.

        Stateless: every :meth:`execute` searches one self-contained block of
        ``plan.block_nsamps`` raw samples per subband. Advance the read
        position by ``plan.stride_nsamps`` between blocks (blocks overlap by
        the dispersion sweep); the ``plan.output_nsamps`` valid samples per
        row of consecutive blocks then tile the time axis. Output sample j
        of a block starting at raw sample s0 is the arrival time at
        ``plan.f_ref`` of ``s0 * plan.tbin + plan.output_time_offset + j *
        plan.tsamp``.

        Parameters
        ----------
        config : CohFDMTConfig
            The search.
        nthreads : int, optional
            OpenMP threads on the CPU backend (default 1); GPU backends
            ignore it.
        backend : {'cpu', 'cuda', 'hip'}, optional
            Keyword-only. Where to run (default ``'cpu'``).
        device : int, optional
            Keyword-only. Device ordinal on a GPU backend (default 0).
        kill_mask : array, optional
            Keyword-only host channel mask (nchans bool or integer, low
            frequency first, 0 = killed).

        See also
        --------
        CohFDMTPlan, BasebandFormat, simulate_baseband
        )doc")
        .def(py::init([](CohFDMTConfig config, int nthreads,
                         std::string_view backend, int device,
                         const py::object& kill_mask) {
                 const auto kill = extract_kill_mask(kill_mask);
                 const auto exec = make_exec(backend, nthreads, device);
                 // Pure C++ from here: other Python threads run meanwhile.
                 const py::gil_scoped_release release;
                 return CohFDMT(config, exec, kill);
             }),
             "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
             "device"_a = 0, "kill_mask"_a = py::none())
        .def_property_readonly(
            "backend",
            [](const CohFDMT& coh) {
                return std::string(to_string(coh.backend()));
            },
            "Backend this instance runs on ('cpu', 'cuda', ...).")
        .def_property_readonly("nthreads", &CohFDMT::nthreads)
        .def_property_readonly("device", &CohFDMT::device)
        .def_property_readonly("plan", &CohFDMT::get_plan,
                               py::return_value_policy::reference_internal)
        .def_property_readonly("block_nsamps", &CohFDMT::get_block_nsamps)
        .def_property_readonly("stride_nsamps", &CohFDMT::get_stride_nsamps)
        .def_property_readonly("output_nsamps", &CohFDMT::get_output_nsamps)
        .def_property_readonly("dmt_size", &CohFDMT::get_dmt_size)
        .def_property_readonly(
            "buffer_size", &CohFDMT::get_buffer_size,
            "Minimum output buffer length in floats (equal to ``dmt_size``).")
        .def("input_size", &CohFDMT::get_input_size, "igroup"_a = 0,
             "Bytes of subband group ``igroup`` per block.")
        .def_property_readonly(
            "memory_usage", &CohFDMT::get_memory_usage,
            "Bytes allocated by the engine (:class:`CohFDMTMemoryUsage`; "
            "``output`` is the caller's result buffer and not part of "
            "``total``).")
        .def("summary", &CohFDMT::summary,
             "Human-readable summary: plan, engine configuration and memory.")
        .def("__repr__", &CohFDMT::summary)
        .def(
            "block_stats",
            [](const CohFDMT& coh) {
                CohFDMTBlockStats st;
                {
                    const py::gil_scoped_release release;
                    st = coh.get_block_stats();
                }
                return coh_stats_dict(std::move(st), coh.get_plan().get_nsub());
            },
            R"doc(
            Statistics of the last block searched (zeros before the first;
            waits for a device call's work).

            Returns
            -------
            dict
                ``channel_power`` (nchans, 2) float32 mean power of each
                polarisation after the channel filter and notch (empty unless
                ``normalize``); ``live`` (nchans,) uint8, 1 if the channel was
                searched (pass it to ``plan.get_effective_variance_grid``);
                ``nlive``; and per subband (ascending frequency) and
                polarisation, over the raw samples as recorded:
                ``clip_count`` (nsub, 2) uint64 real elements at the
                encoding's lowest or highest level (for ``nbits == 32``, count
                of non-finite real components sanitized to zero), ``dc_mean``
                (nsub, 2) complex64 and ``power`` (nsub, 2) float32 mean
                ``|x|^2``.
            )doc")
        .def_static(
            "estimate_memory",
            [](CohFDMTConfig config, int nthreads, std::string_view backend,
               int device, const py::object& kill_mask) {
                const auto exec = make_exec(backend, nthreads, device);
                const auto kill = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return CohFDMT::estimate_memory(config, exec, kill);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0, "kill_mask"_a = py::none(),
            "What ``CohFDMT(config, nthreads, backend=..., device=...)`` "
            "would allocate (:class:`CohFDMTMemoryUsage`), computed without "
            "allocating it: equal to that instance's :attr:`memory_usage`.")
        .def_static(
            "estimate_minimum_memory",
            [](CohFDMTConfig config, int nthreads, std::string_view backend,
               int device, const py::object& kill_mask) {
                const auto exec = make_exec(backend, nthreads, device);
                const auto kill = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return CohFDMT::estimate_minimum_memory(config, exec, kill);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0, "kill_mask"_a = py::none(),
            "Minimum memory (:class:`CohFDMTMemoryUsage`) that builds for "
            "these arguments (ignoring ``config.max_memory_bytes``): any "
            "positive budget >= ``total`` succeeds.")
        .def_static(
            "estimate_plan",
            [](CohFDMTConfig config, int nthreads, std::string_view backend,
               int device, const py::object& kill_mask) {
                const auto exec = make_exec(backend, nthreads, device);
                const auto kill = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return CohFDMT::estimate_plan(config, exec, kill);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0, "kill_mask"_a = py::none(),
            "Plan and memory estimate a ``CohFDMT`` built with the same "
            "arguments would choose (:class:`CohFDMTPlanEstimate`), computed "
            "without allocating any engine buffers.")
        .def("execute", &coh_execute, "data"_a, py::kw_only(),
             "out"_a = py::none(), "stream"_a = py::none(),
             "mask"_a = py::none(), "notch"_a = py::none(),
             R"doc(
             Search one baseband block.

             Parameters
             ----------
             data : array or list of array
                 C-contiguous uint8/int8 block of ``input_size()`` bytes (any
                 shape), or one such array per subband group. With
                 ``format.nbits == 32``, complex64 arrays of
                 ``input_size() // 8`` samples instead. NumPy arrays
                 work on every backend; on a GPU backend device arrays
                 (PyTorch, CuPy, Numba or any other ``__dlpack__`` /
                 ``__cuda_array_interface__`` array on this instance's
                 device; all groups alike) are read in place.
             out : array, optional
                 Keyword-only float32 buffer of at least ``dmt_size``
                 elements to reuse (else one is allocated): a NumPy array
                 for host data, a writeable C-contiguous device array for
                 device data.
             stream : int or stream, optional
                 Keyword-only, device data only: ``cudaStream_t`` /
                 ``hipStream_t`` handle as an int, or a ``torch.cuda.Stream``
                 / ``cupy.cuda.Stream`` / Numba stream. Default: the current
                 stream of the data's library on its device.
             mask : array, optional
                 Keyword-only host channel mask for this block (nchans bool
                 or integer, low frequency first, 0 = killed), ANDed with the
                 constructor's ``kill_mask``.
             notch : array, optional
                 Keyword-only sky-frequency ranges in MHz to zero in the
                 long forward spectrum, an (n, 2) array of (f_lo, f_hi).

             Returns
             -------
             array
                 ``(plan.ndm, plan.output_nsamps)`` float32 view; row i is
                 DM ``plan.dm_grid_final[i]``. For device data, a device
                 array of the data's (or ``out``'s) library, returned at
                 once while the search runs asynchronously on ``stream``.
             )doc")
        .def("execute_tail", &coh_execute_tail, "data"_a, "n_valid"_a,
             py::kw_only(), "out"_a = py::none(), "stream"_a = py::none(),
             "mask"_a = py::none(), "notch"_a = py::none(),
             R"doc(
             Search the last block of a stream, of which only the first
             ``n_valid`` raw samples per subband are data.

             ``data`` is a whole block, as for :meth:`execute`, read from the
             block start; samples from ``n_valid`` on are ignored and
             searched as zeros. With ``skewed_input`` subband s is read from
             its own offset, so its first
             ``n_valid - plan.subband_read_offsets[s]`` samples are data.
             With ``normalize`` the channel powers and block statistics cover
             the data only.

             Parameters
             ----------
             data, out, stream, mask, notch
                 As for :meth:`execute`.
             n_valid : int
                 1 to ``block_nsamps`` plus the largest subband read offset.

             Returns
             -------
             tuple of (array, int)
                 The full ``(plan.ndm, plan.output_nsamps)`` result as from
                 :meth:`execute`, and the number of leading output samples
                 per row that depend on data only (up to the channel
                 filter's leakage, as between consecutive blocks).
             )doc");

    py::class_<CohFDMTBoxcarConfig>(mod, "CohFDMTBoxcarConfig", R"doc(
        Settings of a :class:`CohFDMTBoxcar` search: the transform
        (:class:`CohFDMTConfig`, with ``normalize`` true) and its boxcar
        search (:class:`BoxcarConfig`: float rows, boxcar widths only).
        )doc")
        .def(py::init([](const CohFDMTConfig& cfdmt,
                         const BoxcarConfig& boxcar) {
                 return CohFDMTBoxcarConfig{.cfdmt = cfdmt, .boxcar = boxcar};
             }),
             "cfdmt"_a, "boxcar"_a = BoxcarConfig{})
        .def_readwrite("cfdmt", &CohFDMTBoxcarConfig::cfdmt)
        .def_readwrite("boxcar", &CohFDMTBoxcarConfig::boxcar)
        .def("__repr__", [](const CohFDMTBoxcarConfig& c) {
            return fmt::format(
                "CohFDMTBoxcarConfig(dm=[{}, {}], max_boxcar={}, "
                "detect_thresh={})",
                c.cfdmt.dm_min, c.cfdmt.dm_max, c.boxcar.max_boxcar,
                c.boxcar.detect_thresh);
        });

    py::class_<CohFDMTBoxcarMemoryUsage>(mod, "CohFDMTBoxcarMemoryUsage",
                                         R"doc(
        Memory of a :class:`CohFDMTBoxcar`, in bytes
        (:attr:`CohFDMTBoxcar.memory_usage`,
        :meth:`CohFDMTBoxcar.estimate_memory`).
        )doc")
        .def_readonly("transform", &CohFDMTBoxcarMemoryUsage::transform,
                      "The transform's memory (:class:`CohFDMTMemoryUsage`, "
                      "as :attr:`CohFDMT.memory_usage`).")
        .def_readonly("search", &CohFDMTBoxcarMemoryUsage::search,
                      "The search's memory (:class:`FDMTBoxcarMemoryUsage`).")
        .def_readonly("tables", &CohFDMTBoxcarMemoryUsage::tables,
                      "Noise tables of blocks with their own live channels: "
                      "the search's share and the cached sets.")
        .def_readonly("candidates", &CohFDMTBoxcarMemoryUsage::candidates,
                      "The block's candidate store.")
        .def_readonly("host", &CohFDMTBoxcarMemoryUsage::host,
                      "Of total, bytes in host memory on a GPU backend "
                      "(reported, not budgeted); 0 on the CPU.")
        .def_property_readonly("total", &CohFDMTBoxcarMemoryUsage::total)
        .def_property_readonly(
            "budgeted", &CohFDMTBoxcarMemoryUsage::budgeted,
            "The part of total that ``cfdmt.max_memory_bytes`` bounds: device "
            "memory on a GPU, everything on the CPU.")
        .def(
            "__eq__",
            [](const CohFDMTBoxcarMemoryUsage& a,
               const CohFDMTBoxcarMemoryUsage& b) { return a == b; },
            py::is_operator())
        .def("__repr__", [](const CohFDMTBoxcarMemoryUsage& m) {
            return fmt::format(
                "CohFDMTBoxcarMemoryUsage(total={}, budgeted={}, "
                "transform={}, search={}, tables={}, candidates={}, host={})",
                m.total(), m.budgeted(), m.transform.total(), m.search.total(),
                m.tables, m.candidates, m.host);
        });

    py::class_<CohFDMTBoxcarPlan>(mod, "CohFDMTBoxcarPlan", R"doc(
        Plan and memory estimate returned by
        :meth:`CohFDMTBoxcar.estimate_plan` without allocating any engine
        buffers.
        )doc")
        .def_readonly("plan", &CohFDMTBoxcarPlan::plan,
                      "Resolved :class:`CohFDMTPlan` (including the search "
                      "lead-in and budget-fitted block length).")
        .def_readonly(
            "memory", &CohFDMTBoxcarPlan::memory,
            "Exact construction-time :class:`CohFDMTBoxcarMemoryUsage`.")
        .def("__repr__", [](const CohFDMTBoxcarPlan& p) {
            return fmt::format(
                "CohFDMTBoxcarPlan(block_nsamps={}, stride_nsamps={}, "
                "budgeted={})",
                p.plan.get_block_nsamps(), p.plan.get_stride_nsamps(),
                p.memory.budgeted());
        });

    py::class_<CohFDMTBoxcar>(mod, "CohFDMTBoxcar", R"doc(
        Coherent dedispersion and boxcar search of baseband blocks:
        :class:`CohFDMT`'s transform with :class:`FDMTBoxcar`'s search,
        returning candidates instead of the DM-time plane.

        Blocks are read as for :class:`CohFDMT` (``block_nsamps`` raw
        samples per subband, advancing by ``stride_nsamps``). Every block
        also searches the previous block's last ``lead_in_nsamps``
        (``max_boxcar - 1``) output samples, so no state is kept between
        blocks; candidates whose window ends there are left to the previous
        block. Block b's output sample 0 is stream sample ``b * core``
        (``core = plan.output_nsamps - lead_in_nsamps``); a candidate's
        ``peak_sample`` (the window's trailing end) is at
        ``plan.output_time_offset + peak_sample * plan.tsamp`` after the
        stream's first raw sample, at ``plan.f_ref``. :meth:`reset_history`
        starts a new stream.

        A block's data end at the next block's first searched sample
        (its ``input_sample_begin``). In the contiguous peak modes a run
        above threshold that crosses that sample is closed there by the
        earlier block, and the later block reports it as well when the peak
        of the part it sees is at or after that sample. Such a pulse appears
        in both blocks, at the same ``dm_idx`` and width; cluster candidates
        in time across blocks to merge them.

        ``dm_idx`` is ``k * plan.ndm_fine + r`` for coarse trial k and fine
        row r, and ``dm`` is ``plan.dm_grid_final[dm_idx]``. Neighbouring
        coarse windows overlap; ``plan.row_owned`` flags the row that owns
        each DM.

        Each block may take a mask (``mask``, ``notch``). Thresholds and
        S/N use the noise of the block's live channels
        (``block_stats()["live"]``); a block whose live channels differ
        from the constructor's gets its own noise tables, computed when
        first seen (the last three sets are kept), refilling the fine FDMT
        tree once across all widths (a few milliseconds on large plans).

        Not thread-safe: an instance tracks stream position and owns its
        working buffers, so use one instance per thread or stream (as for
        :class:`FDMTBoxcar`).

        Parameters
        ----------
        config : CohFDMTBoxcarConfig
            The transform and the search.
        nthreads : int, optional
            OpenMP threads on the CPU backend (default 1).
        backend : str, optional
            Keyword-only: ``'cpu'`` (default) or a GPU backend.
        device : int, optional
            Keyword-only GPU device (default 0).
        kill_mask : array, optional
            Keyword-only host channel mask (nchans bool or integer, low
            frequency first, 0 = killed).

        Raises
        ------
        ValueError
            For an invalid or unsupported config, or when the instance needs
            more than a nonzero ``config.cfdmt.max_memory_bytes``.
        )doc")
        .def(py::init([](CohFDMTBoxcarConfig config, int nthreads,
                         std::string_view backend, int device,
                         const py::object& kill_mask) {
                 const auto kill = extract_kill_mask(kill_mask);
                 const auto exec = make_exec(backend, nthreads, device);
                 // Pure C++ from here: other Python threads run meanwhile.
                 const py::gil_scoped_release release;
                 return CohFDMTBoxcar(config, exec, kill);
             }),
             "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
             "device"_a = 0, "kill_mask"_a = py::none())
        .def_static(
            "estimate_memory",
            [](CohFDMTBoxcarConfig config, int nthreads,
               std::string_view backend, int device,
               const py::object& kill_mask) {
                const auto exec = make_exec(backend, nthreads, device);
                const auto kill = extract_kill_mask(kill_mask);
                // Pure C++ from here: other Python threads run meanwhile.
                const py::gil_scoped_release release;
                return CohFDMTBoxcar::estimate_memory(config, exec, kill);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0, "kill_mask"_a = py::none(),
            R"doc(
            Memory a ``CohFDMTBoxcar`` built with the same arguments would
            hold at construction (:class:`CohFDMTBoxcarMemoryUsage`), computed
            without allocating it: equal to its :attr:`memory_usage` before
            any host-memory call on a GPU backend (where host calls lazily
            allocate ``transform.host_staging`` outside
            ``max_memory_bytes``; device-only callers never allocate it). A
            GPU backend needs the device but allocates no device buffers.
            Raises as the constructor would.
            )doc")
        .def_static(
            "estimate_minimum_memory",
            [](CohFDMTBoxcarConfig config, int nthreads,
               std::string_view backend, int device,
               const py::object& kill_mask) {
                const auto exec = make_exec(backend, nthreads, device);
                const auto kill = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return CohFDMTBoxcar::estimate_minimum_memory(config, exec,
                                                              kill);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0, "kill_mask"_a = py::none(),
            "Minimum memory (:class:`CohFDMTBoxcarMemoryUsage`) that builds "
            "for these arguments (ignoring ``config.cfdmt.max_memory_bytes``): "
            "any positive budget >= ``budgeted`` succeeds.")
        .def_static(
            "estimate_plan",
            [](CohFDMTBoxcarConfig config, int nthreads,
               std::string_view backend, int device,
               const py::object& kill_mask) {
                const auto exec = make_exec(backend, nthreads, device);
                const auto kill = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return CohFDMTBoxcar::estimate_plan(config, exec, kill);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0, "kill_mask"_a = py::none(),
            R"doc(
            Plan and memory estimate a ``CohFDMTBoxcar`` built with the same
            arguments would choose (:class:`CohFDMTBoxcarPlan`), computed
            without allocating any engine buffers. Raises
            :class:`MemoryBudgetError` (a ``ValueError`` subclass) when the
            budget cannot be met, or ``ValueError`` for an invalid config.
            )doc")
        .def(
            "execute",
            [](CohFDMTBoxcar& search, const py::object& data,
               const py::object& stream, const py::object& mask_obj,
               const py::object& notch_obj) {
                const PyMask mask =
                    extract_mask(mask_obj, notch_obj, "CohFDMTBoxcar.execute");
                return box_execute_any(search, data, stream,
                                       {.name    = "CohFDMTBoxcar.execute",
                                        .n_valid = {},
                                        .mask    = mask});
            },
            "data"_a, py::kw_only(), "stream"_a = py::none(),
            "mask"_a = py::none(), "notch"_a = py::none(),
            R"doc(
            Search the stream's next block.

            Parameters
            ----------
            data : array or list of array
                As for :meth:`CohFDMT.execute`: a C-contiguous uint8/int8
                block of ``input_size()`` bytes (complex64 with
                ``format.nbits == 32``), or one array per subband group;
                NumPy arrays on every backend, device arrays (PyTorch, CuPy,
                Numba, ...) on this instance's device on a GPU backend.
            stream : int or stream, optional
                Keyword-only, device data only: the stream the block is read
                and searched on (as for :meth:`CohFDMT.execute`). The call
                returns when the block is searched.
            mask, notch : array, optional
                Keyword-only per-block channel mask and notch ranges, as for
                :meth:`CohFDMT.execute`.

            Returns
            -------
            BoxcarResult
                The block's candidates (host memory, owned by the result).
                ``input_sample_begin`` and ``input_nsamps`` give the stream
                output samples the block searched for: its core (block 0 also
                its lead-in).
            )doc")
        .def(
            "execute_tail",
            [](CohFDMTBoxcar& search, const py::object& data, SizeType n_valid,
               const py::object& stream, const py::object& mask_obj,
               const py::object& notch_obj) {
                const PyMask mask = extract_mask(mask_obj, notch_obj,
                                                 "CohFDMTBoxcar.execute_tail");
                return box_execute_any(search, data, stream,
                                       {.name    = "CohFDMTBoxcar.execute_tail",
                                        .n_valid = n_valid,
                                        .mask    = mask});
            },
            "data"_a, "n_valid"_a, py::kw_only(), "stream"_a = py::none(),
            "mask"_a = py::none(), "notch"_a = py::none(),
            R"doc(
            Search the stream's last block, of which only the first
            ``n_valid`` raw samples per subband are data (as
            :meth:`CohFDMT.execute_tail`). Only the outputs those samples
            make are searched, and the stream ends: the next
            :meth:`execute` or :meth:`execute_tail` raises ``RuntimeError``
            until :meth:`reset_history`.

            Parameters
            ----------
            data, stream, mask, notch
                As for :meth:`execute`.
            n_valid : int
                1 to ``block_nsamps`` plus the largest subband read offset.

            Returns
            -------
            BoxcarResult
                As for :meth:`execute`; ``input_nsamps`` may be short, or 0
                when the data end within the lead-in.
            )doc")
        .def(
            "reset_history",
            [](CohFDMTBoxcar& search) {
                const py::gil_scoped_release release;
                search.reset_history();
            },
            "Start a new stream: the next block is block 0.")
        .def("get_candidate_frontier", &CohFDMTBoxcar::get_candidate_frontier,
             "Stream output samples whose candidates are complete (equals "
             ":attr:`searched_nsamps`, as blocks are stateless).")
        .def_property_readonly("searched_nsamps",
                               &CohFDMTBoxcar::get_searched_nsamps,
                               "Stream output samples searched so far (0 "
                               "after :meth:`reset_history`).")
        .def_property_readonly(
            "candidate_frontier", &CohFDMTBoxcar::get_candidate_frontier,
            "Stream output samples whose candidates are complete (equals "
            ":attr:`searched_nsamps`, as blocks are stateless).")
        .def_property_readonly(
            "plan", &CohFDMTBoxcar::get_plan,
            py::return_value_policy::reference_internal,
            "The plan, with the lead-in: its ``output_nsamps`` is the core "
            "(``stride_nsamps // n_p``) plus ``lead_in_nsamps``.")
        .def_property_readonly(
            "config",
            [](const CohFDMTBoxcar& search) { return search.get_config(); })
        .def_property_readonly(
            "search_plans",
            [](const CohFDMTBoxcar& search) {
                const auto planes = search.get_search_plans();
                return std::vector<plans::BoxcarPlanePlan>(planes.begin(),
                                                           planes.end());
            },
            "The fine rows' search plane (one table set for every trial).")
        .def_property_readonly(
            "lead_in_nsamps", &CohFDMTBoxcar::get_lead_in_nsamps,
            "Output samples each block repeats from the previous one "
            "(``max_boxcar - 1``).")
        .def_property_readonly("block_nsamps", &CohFDMTBoxcar::get_block_nsamps)
        .def_property_readonly("stride_nsamps",
                               &CohFDMTBoxcar::get_stride_nsamps)
        .def("input_size", &CohFDMTBoxcar::get_input_size, "igroup"_a = 0,
             "Bytes of subband group ``igroup`` per block.")
        .def(
            "block_stats",
            [](const CohFDMTBoxcar& search) {
                CohFDMTBlockStats st;
                {
                    const py::gil_scoped_release release;
                    st = search.get_block_stats();
                }
                return coh_stats_dict(std::move(st),
                                      search.get_plan().get_nsub());
            },
            "Statistics of the last block, as :meth:`CohFDMT.block_stats`.")
        .def_property_readonly("nthreads", &CohFDMTBoxcar::nthreads)
        .def_property_readonly("device", &CohFDMTBoxcar::device)
        .def_property_readonly("backend",
                               [](const CohFDMTBoxcar& search) {
                                   return std::string(
                                       to_string(search.backend()));
                               })
        .def_property_readonly("memory_usage", &CohFDMTBoxcar::get_memory_usage)
        .def("summary", &CohFDMTBoxcar::summary)
        .def("__repr__", &CohFDMTBoxcar::summary);

    py::class_<BasebandFilterbankConfig>(mod, "BasebandFilterbankConfig", R"doc(
        Parameters of a :class:`BasebandFilterbank` channelisation stage.

        Parameters
        ----------
        f_center : float
            Centre of the whole band (all subbands) in MHz.
        bw_sub : float
            Subband bandwidth in MHz; the raw sampling interval is 1 / bw_sub.
        nsub : int
            Number of subbands (all groups together).
        block_nsamps : int
            Raw samples per subband per :meth:`BasebandFilterbank.execute`
            block (at least ``n_v``).
        n_v : int, optional
            Keyword-only. Channels per subband (FFT length): integer in
            [1, 4096] (default 32).
        tscrunch : int, optional
            Keyword-only. Consecutive 50%-overlapping Hann spectra averaged per
            output row (default 1; 0 averages every frame of the block into one
            spectrum).
        per_pol : bool, optional
            Keyword-only. False (default): Stokes I (``|X|^2 + |Y|^2``) as
            ``(output_nsamps, nchans)``. True: separate polarisations
            (``|X|^2``, ``|Y|^2``) as ``(2, output_nsamps, nchans)``.
        format : BasebandFormat, optional
            Keyword-only. Input layout and encoding (default GUPPI FTPRI int8).
        subband_groups : list of int, optional
            Keyword-only. Subbands per input group (input order; must sum to
            ``nsub``; empty = one group).
        )doc")
        .def(py::init([](float f_center, float bw_sub, SizeType nsub,
                         SizeType block_nsamps, SizeType n_v, SizeType tscrunch,
                         bool per_pol, const BasebandFormat& format,
                         std::vector<SizeType> subband_groups) {
                 return BasebandFilterbankConfig{.f_center     = f_center,
                                                 .bw_sub       = bw_sub,
                                                 .nsub         = nsub,
                                                 .block_nsamps = block_nsamps,
                                                 .n_v          = n_v,
                                                 .tscrunch     = tscrunch,
                                                 .per_pol      = per_pol,
                                                 .format       = format,
                                                 .subband_groups =
                                                     std::move(subband_groups)};
             }),
             "f_center"_a, "bw_sub"_a, "nsub"_a, "block_nsamps"_a,
             py::kw_only(), "n_v"_a = 32, "tscrunch"_a = 1, "per_pol"_a = false,
             "format"_a         = BasebandFormat{},
             "subband_groups"_a = std::vector<SizeType>{})
        .def_readwrite("f_center", &BasebandFilterbankConfig::f_center)
        .def_readwrite("bw_sub", &BasebandFilterbankConfig::bw_sub)
        .def_readwrite("nsub", &BasebandFilterbankConfig::nsub)
        .def_readwrite("block_nsamps", &BasebandFilterbankConfig::block_nsamps)
        .def_readwrite("n_v", &BasebandFilterbankConfig::n_v)
        .def_readwrite("tscrunch", &BasebandFilterbankConfig::tscrunch)
        .def_readwrite("per_pol", &BasebandFilterbankConfig::per_pol)
        .def_readwrite("format", &BasebandFilterbankConfig::format)
        .def_readwrite("subband_groups",
                       &BasebandFilterbankConfig::subband_groups)
        .def("__repr__", [](const BasebandFilterbankConfig& c) {
            return fmt::format(
                "BasebandFilterbankConfig(f_center={}, bw_sub={}, nsub={}, "
                "block_nsamps={}, n_v={}, tscrunch={}, per_pol={})",
                c.f_center, c.bw_sub, c.nsub, c.block_nsamps, c.n_v, c.tscrunch,
                c.per_pol ? "True" : "False");
        });

    py::class_<BasebandFilterbankMemoryUsage>(mod,
                                              "BasebandFilterbankMemoryUsage",
                                              R"doc(
        Memory of a :class:`BasebandFilterbank`, in bytes
        (:attr:`BasebandFilterbank.memory_usage`,
        :meth:`BasebandFilterbank.estimate_memory`).
        )doc")
        .def_readonly("workspace", &BasebandFilterbankMemoryUsage::workspace,
                      "Scratch buffers, tables and FFT work areas (GPU: also "
                      "the device copies of host input and output once "
                      "allocated by the first host-memory call).")
        .def_readonly("output", &BasebandFilterbankMemoryUsage::output,
                      "Caller-provided output bytes per execute() (not part of "
                      "total).")
        .def_readonly("pinned", &BasebandFilterbankMemoryUsage::pinned,
                      "GPU: pinned host bytes currently held for host-memory "
                      "calls (not in total).")
        .def_readonly("host_pinned",
                      &BasebandFilterbankMemoryUsage::host_pinned,
                      "GPU: pinned host bytes a host-memory call allocates "
                      "when output reaches the staging threshold (not in "
                      "total; 0 on CPU).")
        .def_readonly("host_staging",
                      &BasebandFilterbankMemoryUsage::host_staging,
                      "GPU: device bytes the first host-memory call allocates "
                      "for input and output copies (not in total; 0 once "
                      "allocated, and on CPU).")
        .def_property_readonly("total", &BasebandFilterbankMemoryUsage::total,
                               "Total allocated where the instance runs.")
        .def(
            "__eq__",
            [](const BasebandFilterbankMemoryUsage& a,
               const BasebandFilterbankMemoryUsage& b) { return a == b; },
            py::is_operator())
        .def("__repr__", [](const BasebandFilterbankMemoryUsage& m) {
            return fmt::format(
                "BasebandFilterbankMemoryUsage(total={}, workspace={}, "
                "output={}, pinned={}, host_pinned={}, host_staging={})",
                m.total(), m.workspace, m.output, m.pinned, m.host_pinned,
                m.host_staging);
        });

    py::class_<BasebandFilterbank>(mod, "BasebandFilterbank", R"doc(
        Channelises raw baseband voltage blocks into detected float32 intensity
        spectra in time-major order and ascending sky frequency.

        Applies a power-normalised midpoint-sampled Hann window over
        overlapping frames of ``n_v`` raw samples per subband (hop
        ``max(1, n_v // 2)``), half-bin shifts even ``n_v`` so channels tile
        each subband edge-to-edge, forward Fourier transforms each frame
        (skipped for ``n_v == 1``), fftshifts to ascending frequency, detects
        intensity (Stokes I ``|X|^2 + |Y|^2`` or separate polarisations), and
        averages ``tscrunch`` consecutive overlapping spectra per output row.

        Channel ``c`` (``0 <= c < nchans``) is centred at ``f0 + c * df`` MHz
        with ``f0 == f_min + 0.5 * df`` and ``df == bw_sub / n_v > 0``,
        matching :attr:`CohFDMTPlan.channel_frequencies`. Advancing consecutive
        blocks by ``stride_nsamps`` raw samples tiles the stream seamlessly
        across block boundaries.

        Parameters
        ----------
        config : BasebandFilterbankConfig
            Channelisation settings.
        nthreads : int, optional
            OpenMP threads on the CPU backend (default 1); GPU backends ignore
            it.
        backend : {'cpu', 'cuda', 'hip'}, optional
            Keyword-only. Where to run (default ``'cpu'``).
        device : int, optional
            Keyword-only. Device ordinal on a GPU backend (default 0).
        )doc")
        .def(py::init([](BasebandFilterbankConfig config, int nthreads,
                         std::string_view backend, int device) {
                 const auto exec = make_exec(backend, nthreads, device);
                 const py::gil_scoped_release release;
                 return BasebandFilterbank(config, exec);
             }),
             "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
             "device"_a = 0)
        .def_static(
            "estimate_memory",
            [](BasebandFilterbankConfig config, int nthreads,
               std::string_view backend, int device) {
                const auto exec = make_exec(backend, nthreads, device);
                const py::gil_scoped_release release;
                return BasebandFilterbank::estimate_memory(config, exec);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0,
            "Memory a ``BasebandFilterbank`` built with the same arguments "
            "would allocate at construction, computed without allocating it: "
            "equal to its :attr:`memory_usage`.")
        .def_static(
            "estimate_minimum_memory",
            [](BasebandFilterbankConfig config, int nthreads,
               std::string_view backend, int device) {
                const auto exec = make_exec(backend, nthreads, device);
                const py::gil_scoped_release release;
                return BasebandFilterbank::estimate_minimum_memory(config,
                                                                   exec);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0,
            "Minimum memory (:class:`BasebandFilterbankMemoryUsage`) that "
            "builds for these arguments (equal to :meth:`estimate_memory`).")
        .def("execute", &fb_execute, "data"_a, py::kw_only(),
             "out"_a = py::none(), "stream"_a = py::none(),
             R"doc(
             Channelise one baseband block.

             Parameters
             ----------
             data : array or list of array
                 C-contiguous uint8/int8 block of ``input_size()`` bytes (any
                 shape), or one array per subband group (complex64 for
                 ``format.nbits == 32``). NumPy arrays work on every backend;
                 on a GPU backend device arrays (PyTorch, CuPy, Numba or any
                 ``__dlpack__`` / ``__cuda_array_interface__`` array on this
                 instance's device; all groups alike) are read in place.
             out : array, optional
                 Keyword-only float32 buffer of at least ``output_size``
                 elements to reuse (else one is allocated): a NumPy array for
                 host data, a writeable C-contiguous device array for device
                 data.
             stream : int or stream, optional
                 Keyword-only, device data only: CUDA/HIP stream handle or
                 framework stream object (default: current stream of the
                 input's library).

             Returns
             -------
             array
                 Float32 array of shape ``(output_nsamps, nchans)`` (Stokes I)
                 or ``(2, output_nsamps, nchans)`` (``per_pol=True``), in
                 ascending sky frequency. For device data, a device array of
                 the data's (or ``out``'s) library, returned asynchronously on
                 ``stream``.
             )doc")
        .def_property_readonly(
            "config",
            [](const BasebandFilterbank& fb) { return fb.get_config(); })
        .def_property_readonly("backend",
                               [](const BasebandFilterbank& fb) {
                                   return std::string(to_string(fb.backend()));
                               })
        .def_property_readonly("nthreads", &BasebandFilterbank::nthreads)
        .def_property_readonly("device", &BasebandFilterbank::device)
        .def_property_readonly("f_min", &BasebandFilterbank::get_f_min)
        .def_property_readonly("f_max", &BasebandFilterbank::get_f_max)
        .def_property_readonly("bw", &BasebandFilterbank::get_bw)
        .def_property_readonly("f0", &BasebandFilterbank::get_f0)
        .def_property_readonly("df", &BasebandFilterbank::get_df)
        .def_property_readonly(
            "channel_frequencies",
            [](const BasebandFilterbank& fb) {
                return as_pyarray(fb.get_channel_frequencies());
            },
            "Centre frequency of every output channel in MHz, ascending "
            "(float64 array of length ``nchans``).")
        .def_property_readonly("nsub", &BasebandFilterbank::get_nsub)
        .def_property_readonly("subband_groups",
                               &BasebandFilterbank::get_subband_groups)
        .def_property_readonly("n_v", &BasebandFilterbank::get_n_v)
        .def_property_readonly("nchans", &BasebandFilterbank::get_nchans)
        .def_property_readonly("npol", &BasebandFilterbank::get_npol)
        .def_property_readonly("hop_nsamps",
                               &BasebandFilterbank::get_hop_nsamps)
        .def_property_readonly("nframes", &BasebandFilterbank::get_nframes)
        .def_property_readonly("tscrunch", &BasebandFilterbank::get_tscrunch)
        .def_property_readonly("tbin", &BasebandFilterbank::get_tbin)
        .def_property_readonly("tsamp", &BasebandFilterbank::get_tsamp)
        .def_property_readonly(
            "output_time_offset", &BasebandFilterbank::get_output_time_offset,
            "Seconds from the block's first raw sample to the centroid of "
            "output row 0: ``((tscrunch - 1) * hop + (n_v - 1)) / 2 * tbin``.")
        .def_property_readonly("block_nsamps",
                               &BasebandFilterbank::get_block_nsamps)
        .def_property_readonly("stride_nsamps",
                               &BasebandFilterbank::get_stride_nsamps)
        .def_property_readonly("output_nsamps",
                               &BasebandFilterbank::get_output_nsamps)
        .def_property_readonly("output_size",
                               &BasebandFilterbank::get_output_size)
        .def("input_size", &BasebandFilterbank::get_input_size, "igroup"_a = 0,
             "Bytes of subband group ``igroup`` per block.")
        .def_property_readonly("memory_usage",
                               &BasebandFilterbank::get_memory_usage)
        .def("summary", &BasebandFilterbank::summary)
        .def("__repr__", &BasebandFilterbank::summary);

    py::class_<BasebandDechirpConfig>(mod, "BasebandDechirpConfig", R"doc(
        Parameters of a :class:`BasebandDechirp` coherent pre-dechirp stage.

        Parameters
        ----------
        f_center : float
            Centre of the whole band (all subbands) in MHz.
        bw_sub : float
            Subband bandwidth in MHz; the raw sampling interval is 1 / bw_sub.
        nsub : int
            Number of subbands (all groups together, > 0).
        dm_ref : float
            Reference dispersion measure to remove coherently in pc cm^-3
            (>= 0).
        block_nsamps : int, optional
            Raw samples per subband per :meth:`BasebandDechirp.execute` call
            (0 = automatic, one FFT block of ``nbin`` samples).
        nbin : int, optional
            Overlap-save FFT length per subband (0 = automatic power of two >=
            max(1024, 4 * noverlap)).
        format : BasebandFormat, optional
            Input layout and encoding (default GUPPI FTPRI int8).
        subband_groups : list of int, optional
            Subbands per input group (input order; must sum to ``nsub``).
            Empty (default) = one group.
        )doc")
        .def(py::init([](float f_center, float bw_sub, SizeType nsub,
                         float dm_ref, SizeType block_nsamps, SizeType nbin,
                         const BasebandFormat& format,
                         std::vector<SizeType> subband_groups) {
                 return BasebandDechirpConfig{.f_center     = f_center,
                                              .bw_sub       = bw_sub,
                                              .nsub         = nsub,
                                              .dm_ref       = dm_ref,
                                              .block_nsamps = block_nsamps,
                                              .nbin         = nbin,
                                              .format       = format,
                                              .subband_groups =
                                                  std::move(subband_groups)};
             }),
             "f_center"_a, "bw_sub"_a, "nsub"_a, "dm_ref"_a, py::kw_only(),
             "block_nsamps"_a = 0, "nbin"_a = 0, "format"_a = BasebandFormat{},
             "subband_groups"_a = std::vector<SizeType>{})
        .def_readwrite("f_center", &BasebandDechirpConfig::f_center)
        .def_readwrite("bw_sub", &BasebandDechirpConfig::bw_sub)
        .def_readwrite("nsub", &BasebandDechirpConfig::nsub)
        .def_readwrite("dm_ref", &BasebandDechirpConfig::dm_ref)
        .def_readwrite("block_nsamps", &BasebandDechirpConfig::block_nsamps)
        .def_readwrite("nbin", &BasebandDechirpConfig::nbin)
        .def_readwrite("format", &BasebandDechirpConfig::format)
        .def_readwrite("subband_groups", &BasebandDechirpConfig::subband_groups)
        .def("__repr__", [](const BasebandDechirpConfig& c) {
            return fmt::format(
                "BasebandDechirpConfig(f_center={}, bw_sub={}, nsub={}, "
                "dm_ref={}, block_nsamps={}, nbin={})",
                c.f_center, c.bw_sub, c.nsub, c.dm_ref, c.block_nsamps, c.nbin);
        });

    py::class_<BasebandDechirpMemoryUsage>(mod, "BasebandDechirpMemoryUsage",
                                           R"doc(
        Memory of a :class:`BasebandDechirp`, in bytes
        (:attr:`BasebandDechirp.memory_usage`,
        :meth:`BasebandDechirp.estimate_memory`).
        )doc")
        .def_readonly("workspace", &BasebandDechirpMemoryUsage::workspace,
                      "Scratch buffers, tables and FFT work areas (GPU: also "
                      "the device copies of host input and output once "
                      "allocated by the first host-memory call).")
        .def_readonly("output", &BasebandDechirpMemoryUsage::output,
                      "Caller-provided output bytes per execute() (not part of "
                      "total).")
        .def_readonly("pinned", &BasebandDechirpMemoryUsage::pinned,
                      "GPU: pinned host bytes currently held for host-memory "
                      "calls (not in total).")
        .def_readonly("host_pinned", &BasebandDechirpMemoryUsage::host_pinned,
                      "GPU: pinned host bytes a host-memory call allocates "
                      "when output reaches the staging threshold (not in "
                      "total; 0 on CPU).")
        .def_readonly("host_staging", &BasebandDechirpMemoryUsage::host_staging,
                      "GPU: device bytes the first host-memory call allocates "
                      "for input and output copies (not in total; 0 once "
                      "allocated, and on CPU).")
        .def_property_readonly("total", &BasebandDechirpMemoryUsage::total,
                               "Total allocated where the instance runs.")
        .def(
            "__eq__",
            [](const BasebandDechirpMemoryUsage& a,
               const BasebandDechirpMemoryUsage& b) { return a == b; },
            py::is_operator())
        .def("__repr__", [](const BasebandDechirpMemoryUsage& m) {
            return fmt::format(
                "BasebandDechirpMemoryUsage(total={}, workspace={}, output={}, "
                "pinned={}, host_pinned={}, host_staging={})",
                m.total(), m.workspace, m.output, m.pinned, m.host_pinned,
                m.host_staging);
        });

    py::class_<BasebandDechirp>(mod, "BasebandDechirp", R"doc(
        Coherent per-subband pre-dechirp stage at a fixed reference DM.

        Unpacks raw dual-polarisation subband baseband blocks (undoing
        ``format.descending`` and ``format.lower_sideband``), removes intra-
        subband dispersion at ``dm_ref`` about each subband centre via
        all-pass overlap-save convolution (folding each subband's fractional-
        sample alignment remainder into the phase ramp), and writes contiguous
        ``complex64`` voltages in ascending-frequency upper-sideband ``FTPRI``
        order of shape ``(nsub, output_nsamps, 2)``.

        Passing the output directly into :class:`CohFDMT` or
        :class:`CohFDMTBoxcar` configured with ``dm_min=0``,
        ``dm_max=delta_dm``, and ``format=BasebandDechirp.output_format()``
        searches ``[dm_ref, dm_ref + delta_dm]`` while keeping the downstream
        channel FFT short at fine time resolutions. Runs whose block seams
        align with the FFT step match bit-for-bit; runs with different
        FFT-block boundary alignments show small edge leakage (~-75 dB for
        a strong pulse, ~5% of noise sigma at FFT-block edges) from the
        untapered all-pass chirp.

        Parameters
        ----------
        config : BasebandDechirpConfig
            Pre-dechirp settings.
        nthreads : int, optional
            OpenMP threads on the CPU backend (default 1); GPU backends ignore
            it.
        backend : {'cpu', 'cuda', 'hip'}, optional
            Keyword-only. Where to run (default ``'cpu'``).
        device : int, optional
            Keyword-only. Device ordinal on a GPU backend (default 0).
        )doc")
        .def(py::init([](BasebandDechirpConfig config, int nthreads,
                         std::string_view backend, int device) {
                 const auto exec = make_exec(backend, nthreads, device);
                 const py::gil_scoped_release release;
                 return BasebandDechirp(config, exec);
             }),
             "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
             "device"_a = 0)
        .def_static(
            "estimate_memory",
            [](BasebandDechirpConfig config, int nthreads,
               std::string_view backend, int device) {
                const auto exec = make_exec(backend, nthreads, device);
                const py::gil_scoped_release release;
                return BasebandDechirp::estimate_memory(config, exec);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0,
            "Memory a ``BasebandDechirp`` built with the same arguments "
            "would allocate at construction, computed without allocating it: "
            "equal to its :attr:`memory_usage`.")
        .def_static(
            "estimate_minimum_memory",
            [](BasebandDechirpConfig config, int nthreads,
               std::string_view backend, int device) {
                const auto exec = make_exec(backend, nthreads, device);
                const py::gil_scoped_release release;
                return BasebandDechirp::estimate_minimum_memory(config, exec);
            },
            "config"_a, "nthreads"_a = 1, py::kw_only(), "backend"_a = "cpu",
            "device"_a = 0,
            "Minimum memory (:class:`BasebandDechirpMemoryUsage`) that builds "
            "for these arguments (equal to :meth:`estimate_memory`).")
        .def_static("output_format", &BasebandDechirp::get_output_format,
                    "Output ``BasebandFormat`` (FTPRI, 32-bit complex64, "
                    "ascending frequency, upper sideband) to pass to a "
                    "downstream ``CohFDMT`` or ``CohFDMTBoxcar``.")
        .def_static("required_block_nsamps",
                    &BasebandDechirp::required_block_nsamps, "f_center"_a,
                    "bw_sub"_a, "nsub"_a, "dm_ref"_a, "output_nsamps"_a,
                    "Input ``block_nsamps`` needed to produce exactly "
                    "``output_nsamps`` valid complex samples per subband.")
        .def("execute", &dc_execute, "data"_a, py::kw_only(),
             "out"_a = py::none(), "stream"_a = py::none(),
             R"doc(
             Dechirp one baseband block.

             Parameters
             ----------
             data : array or list of array
                 C-contiguous uint8/int8 block of ``input_size()`` bytes (any
                 shape), or one array per subband group (complex64 for
                 ``format.nbits == 32``). NumPy arrays work on every backend;
                 on a GPU backend device arrays (PyTorch, CuPy, Numba or any
                 ``__dlpack__`` / ``__cuda_array_interface__`` array on this
                 instance's device; all groups alike) are read in place.
             out : array, optional
                 Keyword-only complex64 buffer of at least ``output_size``
                 elements to reuse (else one is allocated): a NumPy array for
                 host data, a writeable C-contiguous device array for device
                 data.
             stream : int or stream, optional
                 Keyword-only, device data only: CUDA/HIP stream handle or
                 framework stream object (default: current stream of the
                 input's library).

             Returns
             -------
             array
                 Complex64 array of shape ``(nsub, output_nsamps, 2)`` in
                 ascending sky frequency and upper sideband (``FTPRI`` order).
                 For device data, a device array of the data's (or ``out``'s)
                 library, returned asynchronously on ``stream``.
             )doc")
        .def_property_readonly(
            "config", [](const BasebandDechirp& dc) { return dc.get_config(); })
        .def_property_readonly("backend",
                               [](const BasebandDechirp& dc) {
                                   return std::string(to_string(dc.backend()));
                               })
        .def_property_readonly("nthreads", &BasebandDechirp::nthreads)
        .def_property_readonly("device", &BasebandDechirp::device)
        .def_property_readonly("f_min", &BasebandDechirp::get_f_min)
        .def_property_readonly("f_max", &BasebandDechirp::get_f_max)
        .def_property_readonly("bw", &BasebandDechirp::get_bw)
        .def_property_readonly("dm_ref", &BasebandDechirp::get_dm_ref)
        .def_property_readonly("tbin", &BasebandDechirp::get_tbin)
        .def_property_readonly("output_time_offset",
                               &BasebandDechirp::get_output_time_offset)
        .def_property_readonly("nsub", &BasebandDechirp::get_nsub)
        .def_property_readonly("subband_groups",
                               &BasebandDechirp::get_subband_groups)
        .def_property_readonly("nbin", &BasebandDechirp::get_nbin)
        .def_property_readonly("noverlap", &BasebandDechirp::get_noverlap)
        .def_property_readonly("step_nsamps", &BasebandDechirp::get_step_nsamps)
        .def_property_readonly("nfft", &BasebandDechirp::get_nfft)
        .def_property_readonly("block_nsamps",
                               &BasebandDechirp::get_block_nsamps)
        .def_property_readonly("output_nsamps",
                               &BasebandDechirp::get_output_nsamps)
        .def_property_readonly("stride_nsamps",
                               &BasebandDechirp::get_stride_nsamps)
        .def_property_readonly("output_size", &BasebandDechirp::get_output_size)
        .def("input_size", &BasebandDechirp::get_input_size, "igroup"_a = 0,
             "Bytes of subband group ``igroup`` per block.")
        .def_property_readonly(
            "subband_read_offsets",
            [](const BasebandDechirp& dc) {
                return as_pyarray_ref(dc.get_subband_read_offsets());
            },
            "Per-subband read offset in raw samples (input order, 0 for the "
            "highest-frequency subband) aligning every subband at ``dm_ref`` "
            "to ``f_min``.")
        .def_property_readonly("memory_usage",
                               &BasebandDechirp::get_memory_usage)
        .def("summary", &BasebandDechirp::summary)
        .def("__repr__", &BasebandDechirp::summary);

    mod.def(
        "simulate_baseband",
        [](float f_center, float bw_sub, SizeType nsub, SizeType nsamps,
           const std::vector<std::array<double, 4>>& pulses, float noise_sigma,
           uint64_t seed, int nthreads) {
            std::vector<utils::BasebandPulse> ps;
            ps.reserve(pulses.size());
            for (const auto& p : pulses) {
                ps.push_back({.dm        = p[0],
                              .t_arrival = p[1],
                              .fluence   = p[2],
                              .width     = p[3]});
            }
            std::vector<ComplexType> v;
            {
                const py::gil_scoped_release release;
                v = utils::simulate_baseband(f_center, bw_sub, nsub, nsamps, ps,
                                             noise_sigma, seed, nthreads);
            }
            auto arr = as_pyarray(std::move(v));
            return arr.reshape({py::ssize_t{2}, static_cast<py::ssize_t>(nsub),
                                static_cast<py::ssize_t>(nsamps)});
        },
        "f_center"_a, "bw_sub"_a, "nsub"_a, "nsamps"_a,
        "pulses"_a      = std::vector<std::array<double, 4>>{},
        "noise_sigma"_a = 0.0F, "seed"_a = 42, "nthreads"_a = 1,
        R"doc(
        Simulate complex dual-polarisation baseband with dispersed pulses.

        Each pulse is built with the exact cold-plasma phase at every RF
        frequency (one transform per subband, circular in time), so it
        arrives at frequency f at ``t_arrival + K * dm / f**2``.

        Parameters
        ----------
        f_center, bw_sub : float
            Band centre and subband bandwidth in MHz.
        nsub, nsamps : int
            Subbands and samples per subband.
        pulses : list of (dm, t_arrival, fluence, width), optional
            DM in pc cm^-3, arrival time at infinite frequency in s after
            sample 0, energy per polarisation and subband, Gaussian width in
            s (0 = impulse).
        noise_sigma : float, optional
            Noise standard deviation per real component (default 0).
        seed : int, optional
            Noise seed.
        nthreads : int, optional
            OpenMP threads for the CPU transforms (0 uses the default).

        Returns
        -------
        numpy.ndarray
            complex64 array of shape ``(2, nsub, nsamps)``.
        )doc");

    mod.def(
        "pack_baseband",
        [](const py::array& voltages_obj, const BasebandFormat& format,
           float scale, SizeType sub_begin, SizeType sub_count,
           SizeType t_begin, SizeType t_count) {
            const auto voltages = require_contiguous_array<std::complex<float>>(
                voltages_obj, "pack_baseband", "complex64");
            if (voltages.ndim() != 3 || voltages.shape(0) != 2) {
                throw std::invalid_argument(
                    "pack_baseband: voltages must have shape (2, nsub, "
                    "nsamps)");
            }
            const auto nsub   = static_cast<SizeType>(voltages.shape(1));
            const auto nsamps = static_cast<SizeType>(voltages.shape(2));
            std::vector<uint8_t> bytes;
            {
                const py::gil_scoped_release release;
                bytes =
                    utils::pack_baseband(std::span<const ComplexType>(
                                             voltages.data(), voltages.size()),
                                         nsub, nsamps, format, scale, sub_begin,
                                         sub_count, t_begin, t_count);
            }
            return as_pyarray(std::move(bytes));
        },
        "voltages"_a.noconvert(), "format"_a = BasebandFormat{},
        "scale"_a = 1.0F, "sub_begin"_a = 0, "sub_count"_a = 0, "t_begin"_a = 0,
        "t_count"_a = 0,
        R"doc(
        Quantise ``(2, nsub, nsamps)`` voltages into a baseband block.

        Each component becomes ``round(v * scale)`` clipped to the format's
        range (2-bit: the nearest level). ``sub_begin, sub_count`` and
        ``t_begin, t_count`` select subbands and samples (0 = to the end).
        The voltages are upper sideband in ascending frequency (as
        :func:`simulate_baseband` makes them); ``format.lower_sideband``
        packs their conjugates, and with ``format.descending`` the subband
        range counts from the highest subband down (one call per
        ``CohFDMTConfig.subband_groups`` entry, in its order).

        Returns
        -------
        numpy.ndarray
            uint8 bytes in ``format``.
        )doc");
}

} // namespace dmt
