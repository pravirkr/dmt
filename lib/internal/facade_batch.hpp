#pragma once

// Private: the BeamState batches of the DDMT, SDMT and DDMTFFT facades.
//
// `Impl` is the facade's Impl: m_plan, m_beams, engine_name(), and the two
// hooks check_batch_input() (before anything else on the input) and
// note_block() (before the first beam runs). `owner` is the facade, for
// get_output_nsamps(state, nsamps).

#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/beam_state_internal.hpp"
#include "lib/internal/bit_pack_utils.hpp"
#include "lib/internal/engines.hpp"

namespace dmt::algorithms::detail {

/// Checks the states and the output size, then calls run(in_i, out_i, stream)
/// for each beam i, `beam_in` elements of `in` apiece.
template <class Facade, class Impl, class InSpan, class OutSpan, class Run>
void dispatch_delay_batch(const Facade& owner,
                          Impl& impl,
                          std::string_view method,
                          InSpan in,
                          SizeType beam_in,
                          SizeType nsamps,
                          OutSpan out,
                          std::span<BeamState* const> states,
                          Stream stream,
                          const Run& run) {
    const auto tag = fmt::format("{}::{}", impl.engine_name(), method);
    for (SizeType i = 0; i < states.size(); ++i) {
        if (states[i] == nullptr) {
            throw std::invalid_argument(
                fmt::format("{}: beam state {} is null or empty", tag, i));
        }
    }
    const SizeType n_out = owner.get_output_nsamps(*states[0], nsamps);
    for (SizeType i = 1; i < states.size(); ++i) {
        const SizeType cur = owner.get_output_nsamps(*states[i], nsamps);
        if (cur != n_out) {
            throw std::invalid_argument(fmt::format(
                "{}: execute_batch requires uniform output length across "
                "BeamStates (beam 0: {}, beam {}: {})",
                tag, n_out, i, cur));
        }
    }
    const SizeType beam_out = impl.m_plan.get_container().dm_arr.size() * n_out;
    if (out.size() != states.size() * beam_out) {
        constexpr bool kFloats =
            std::is_same_v<decltype(out.subspan(0, 0)), std::span<float>> ||
            std::is_same_v<decltype(out.subspan(0, 0)), DeviceSpan<float>>;
        throw std::invalid_argument(fmt::format(
            "{}: expected {} {}output {}, got {}", tag,
            states.size() * beam_out, kIsDeviceSpan<OutSpan> ? "device " : "",
            kFloats ? "floats" : "int32s", out.size()));
    }
    impl.note_block(nsamps);
    impl.m_beams.run(
        states, stream, method, /*ended=*/{},
        [&](SizeType i, Stream s) {
            run(in.subspan(i * beam_in, beam_in),
                out.subspan(i * beam_out, beam_out), s);
        },
        [&](BeamStateImpl& st) { st.stream_position += nsamps; });
}

/// execute_batch() on float waterfalls: run(waterfall, dmt, stream) per beam.
template <class Facade, class Impl, class InSpan, class OutSpan, class Run>
void batch_float(const Facade& owner,
                 Impl& impl,
                 InSpan in,
                 OutSpan out,
                 std::span<BeamState* const> states,
                 Stream stream,
                 const Run& run) {
    constexpr std::string_view kMethod = "execute_batch";
    if constexpr (kIsDeviceSpan<InSpan>) {
        const auto tag = fmt::format("{}::{}", impl.engine_name(), kMethod);
        impl.check_device(in, tag);
        impl.check_device(out, tag);
    }
    impl.check_batch_input(kMethod, /*packed=*/false);
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = impl.m_plan.get_nchans();
    if (in.size() % (n * nchans) != 0) {
        throw std::invalid_argument(fmt::format(
            "{}::{}: {}waterfall size {} not divisible by nbeams*nchans",
            impl.engine_name(), kMethod, kIsDeviceSpan<InSpan> ? "device " : "",
            in.size()));
    }
    const SizeType nsamps = in.size() / (n * nchans);
    dispatch_delay_batch(owner, impl, kMethod, in, nchans * nsamps, nsamps, out,
                         states, stream, run);
}

/// execute_batch() (channel-major) and execute_batch_time_major() on packed
/// samples: run(packed, dmt, stream) per beam.
template <class Facade, class Impl, class InSpan, class OutSpan, class Run>
void batch_packed(const Facade& owner,
                  Impl& impl,
                  bool time_major,
                  InSpan in,
                  SizeType nsamps,
                  OutSpan out,
                  std::span<BeamState* const> states,
                  Stream stream,
                  const Run& run) {
    const std::string_view method =
        time_major ? "execute_batch_time_major" : "execute_batch";
    if constexpr (kIsDeviceSpan<InSpan>) {
        const auto tag = fmt::format("{}::{}", impl.engine_name(), method);
        impl.check_device(in, tag);
        impl.check_device(out, tag);
    }
    impl.check_batch_input(method, /*packed=*/true);
    if (states.empty()) {
        return;
    }
    const SizeType nchans = impl.m_plan.get_nchans();
    const SizeType nbits  = impl.m_plan.get_nbits();
    const SizeType beam_in =
        time_major ? nsamps * bit_pack_utils::packed_row_bytes(nchans, nbits)
                   : nchans * bit_pack_utils::packed_row_bytes(nsamps, nbits);
    if (in.size() != states.size() * beam_in) {
        throw std::invalid_argument(fmt::format(
            "{}::{}: expected {} {}, got {}", impl.engine_name(), method,
            states.size() * beam_in,
            kIsDeviceSpan<InSpan> ? "packed device bytes" : "packed bytes",
            in.size()));
    }
    dispatch_delay_batch(owner, impl, method, in, beam_in, nsamps, out, states,
                         stream, run);
}

} // namespace dmt::algorithms::detail
