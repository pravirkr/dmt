#pragma once

// Private: the BeamState batches of the DDMT, SDMT and DDMTFFT facades.
//
// `Impl` is the facade's Impl: m_plan, m_cfg, m_engine, m_swapper,
// m_beam_latch, engine_name(), beam_layout_id(), require_single_beam(), and
// the two hooks check_batch_input() (before anything else on the input) and
// note_block() (before the first beam runs). `owner` is the facade, for
// get_output_nsamps(state, nsamps).

#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/types.hpp"

#include "dmt/beam_state_internal.hpp"
#include "dmt/bit_pack_utils.hpp"
#include "dmt/engines.hpp"

namespace dmt::algorithms::detail {

template <class Impl, class ExecFn>
void run_delay_beams(Impl& impl,
                     std::span<BeamState* const> states,
                     Stream stream,
                     SizeType nsamps,
                     std::string_view method,
                     const ExecFn& exec_fn) {
    impl.require_single_beam(method);
    const auto tag    = fmt::format("{}::{}", impl.engine_name(), method);
    const Exec& exec  = impl.m_cfg.exec;
    const bool is_gpu = exec.backend != Backend::kCPU;
    const BeamBatchGuard guard(states, impl.beam_layout_id(),
                               is_gpu ? exec.device : -1, is_gpu, tag);
    impl.m_beam_latch.enter_external(tag);
    auto& engine         = *impl.m_engine;
    const auto import_fn = [&](const void* src, const BeamStateImpl& st,
                               Stream s) {
        engine.import_beam_state(src, st.scalars, s);
    };
    const auto export_fn = [&](void* dst, BeamStateImpl& st, Stream s) {
        engine.export_beam_state(dst, st.scalars, s);
        st.stream_position += nsamps;
    };
    run_beam_states(impl.m_swapper.get(), states, stream, import_fn, exec_fn,
                    export_fn);
}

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
    run_delay_beams(impl, states, stream, nsamps, method,
                    [&](SizeType i, Stream s) {
                        run(in.subspan(i * beam_in, beam_in),
                            out.subspan(i * beam_out, beam_out), s);
                    });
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
