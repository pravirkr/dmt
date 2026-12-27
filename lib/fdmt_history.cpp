#include "lib/internal/fdmt_history.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>

#include <fmt/format.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/plan_hasher.hpp"

namespace dmt::algorithms::detail {

namespace {

constexpr const char* kBadTreeHeader =
    "FDMT::load_history: not an FDMT history (no valid header; "
    "buffers saved before dmt 0.8 have none and cannot be "
    "loaded)";

} // namespace

uint64_t fdmt_tree_history_hash(const plans::FDMTPlan& plan,
                                SizeType nbeams,
                                bool use_box_smearing) {
    PlanHasher hash;
    hash.add(nbeams);
    hash.add(use_box_smearing ? 1 : 0);
    hash.add(plan.get_nchans());
    hash.add(plan.get_history_size());
    hash.add(plan.get_tree_history_size());
    const auto& pc        = plan.get_container();
    const SizeType niters = plan.get_niters();
    hash.add(niters);
    if (pc.chan_dm != 0.0) {
        // chan_dm plans: the tree history holds other level-0 boxes.
        hash.add(std::bit_cast<uint64_t>(pc.chan_dm));
    }
    for (SizeType l = 1; l <= niters; ++l) {
        const auto& coords = pc.coordinates_sum[l];
        hash.add(coords.size());
        for (const auto& c : coords) {
            if (c.delay == 0) {
                continue; // no history slot
            }
            hash.add(c.i_sub);
            hash.add(c.i_dt);
            hash.add(c.i_coord_head);
            hash.add(c.delay);
            hash.add(c.hist_offset);
        }
    }
    return hash.h;
}

void write_fdmt_tree_history_header(std::span<float> header,
                                    uint64_t layout_hash,
                                    uint64_t stream_pos) noexcept {
    for (SizeType i = 0; i < kFDMTHistHeader; ++i) {
        header[i] = 0.0F;
    }
    put16(header, 0, kFDMTTreeHistMagic, 1);
    put16(header, 1, kFDMTTreeHistVersion, 1);
    put16(header, 2, layout_hash, 4);
    put16(header, 6, stream_pos, 4);
}

uint64_t check_fdmt_tree_history_header(std::span<const float> header,
                                        uint64_t layout_hash) {
    const uint64_t magic = get16(header, 0, 1, kBadTreeHeader);
    if (magic == 0) {
        throw std::invalid_argument(
            "FDMT::load_history: the buffer has no history header (a zeroed "
            "buffer is not a saved history; start a stream cold with "
            "reset_history())");
    }
    if (magic == kFDMTSkewHistMagic) {
        throw std::invalid_argument(
            "FDMT::load_history: the history was saved on the skewed-window "
            "path, but this engine runs the plain tree (a different plan or "
            "max_memory_bytes)");
    }
    if (magic != kFDMTTreeHistMagic) {
        throw std::invalid_argument(kBadTreeHeader);
    }
    const uint64_t version = get16(header, 1, 1, kBadTreeHeader);
    if (version != kFDMTTreeHistVersion) {
        throw std::invalid_argument(fmt::format(
            "FDMT::load_history: history version {} is not supported (this "
            "build reads version {})",
            version, kFDMTTreeHistVersion));
    }
    if (get16(header, 2, 4, kBadTreeHeader) != layout_hash) {
        throw std::invalid_argument(
            "FDMT::load_history: the history was saved by an FDMT with a "
            "different configuration (plan: DM grid or tree; nbeams; "
            "use_box_smearing)");
    }
    return get16(header, 6, 4, kBadTreeHeader);
}

uint64_t fdmt_wide_reach(const plans::FDMTPlan& plan,
                         uint64_t window) noexcept {
    const auto dmax = static_cast<uint64_t>(
        std::max(std::abs(static_cast<int64_t>(plan.get_dt_max())),
                 std::abs(static_cast<int64_t>(plan.get_dt_min()))));
    const uint64_t level0 = plan.get_history_size() / plan.get_nchans();
    return std::max(dmax + level0, window) + 1;
}

SizeType FDMTWidthHorizon::effective(uint64_t pos,
                                     SizeType nbits) const noexcept {
    for (SizeType i = 0; i < until.size(); ++i) {
        if (pos < until[i]) {
            nbits = std::max(nbits, SizeType{1} << i);
        }
    }
    return nbits;
}

void FDMTWidthHorizon::note(SizeType nbits, uint64_t end) noexcept {
    auto& u = until[std::bit_width(nbits) - 1];
    u       = std::max(u, end);
}

void FDMTWidthHorizon::load(const BeamScalars& sc) noexcept {
    for (SizeType i = 0; i < until.size(); ++i) {
        until[i] = sc.words[kFDMTWidthWords[i]];
    }
}

void FDMTWidthHorizon::store(BeamScalars& sc) const noexcept {
    for (SizeType i = 0; i < until.size(); ++i) {
        sc.words[kFDMTWidthWords[i]] = until[i];
    }
}

void FDMTWidthHorizon::validate(const BeamScalars& sc,
                                uint64_t pos,
                                uint64_t reach) {
    for (const SizeType idx : kFDMTWidthWords) {
        const uint64_t w = sc.words[idx];
        if (w > pos && w - pos > reach) {
            throw std::invalid_argument(fmt::format(
                "FDMT::load_beam_state: invalid width horizon {} at pos {} "
                "(max reach {})",
                w, pos, reach));
        }
    }
}

void throw_fdmt_history_size(SizeType expected, SizeType got) {
    throw std::invalid_argument(fmt::format(
        "FDMT::load_history: Invalid input size. Expected {}, got {}{}",
        expected, got,
        got + kFDMTHistHeader == expected
            ? " (the size of a history saved before dmt 0.8, without the "
              "16-word header; it cannot be loaded)"
            : ""));
}

} // namespace dmt::algorithms::detail
