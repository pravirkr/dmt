#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/cuda/ddmt_kernel.cuh"
#include "lib/internal/device_macros.hpp"

/**
 * @file sdmt_kernel.cuh
 * @brief SDMT (exact shared-sum dedispersion) GPU kernel.
 *
 * Runs the per-(DM tile, subband) programs of the planner below. Integer
 * results equal DDMT exactly; float results differ only by the order of
 * additions.
 */

namespace dmt::algorithms::sdmt_gpu {

/*
 * Host-side planner of the SDMT GPU kernel.
 *
 * The GPU SDMT computes, per block of TDM consecutive DM trials and per
 * subband of 16 consecutive active channels, the exact DDMT subband sums
 * through a fixed two-level hierarchy:
 *
 *  - L1 nodes: 4-channel groups. Write a trial's group delays as
 *    m1(d) + r(d, j) with m1 the smallest. Trials with the same r share
 *    one node N1[tau] = sum_j x[c_j][tau + r_j], read at tau = t + m1(d).
 *  - L2 nodes: the subband. Write the group minima as m2(d) + o(d, g).
 *    Trials with the same (L1 node, o) for every group share one node
 *    N2[tau] = sum_g N1_g[tau + o_g], read at tau = t + m2(d).
 *  - Combine: every trial adds its subband's N2 at t + m2(d).
 *
 * Nothing is approximated: a node is shared only by trials whose integer
 * delays over its channels agree up to a common shift. The planner lays out
 * every (tile, subband) as a small program over one shared-memory arena of
 * elements: staged channel windows, L1 nodes, L2 nodes, and one arena
 * address per trial. A node with a single source is an alias (an address
 * into its source) and costs nothing.
 */

/// Active channels per subband and per L1 group.
inline constexpr int kSubband = 16;
inline constexpr int kGroup   = 4;
/// Most nodes (L1 + L2) of one program; larger programs are split.
inline constexpr int kMaxNodes = 128;

/// One (tile, subband) program: index ranges into the tables below.
struct SubProg {
    int win0;   // first window
    int nwin;   // windows to stage
    int n1_0;   // first L1 node
    int n1;     // L1 nodes to compute
    int n2_0;   // first L2 node
    int n2;     // L2 nodes to compute
    int trial0; // first of TDM trial addresses
    int wlen;   // window length (all windows of the subband); window j
                // starts at arena element j * wlen
    int bmin;   // smallest window base
    int bmax;   // largest window base
};

/// Channel window j of a subband: arena[j * wlen + i] =
/// x[chan][t0 + base + i], i < wlen.
struct Window {
    int chan; // channel (row within the beam)
    int base;
};

/// Node: arena[dst + i] = sum_k arena[src[k] + i], i < len, k < nsrc.
struct Node {
    int dst;
    int len;
    int nsrc;
    int pad;
    int src[4];
};

struct Plan {
    int tdm{0};
    int arena{0};     // elements the largest program uses
    int max_nodes{0}; // largest n1 + n2 of a program
    double ops{0};    // shared-memory element loads + stores, all programs
    double ddmt{0};   // brute-force additions, all tiles (for comparison)
    std::vector<SubProg> subs; // programs, tile by tile
    std::vector<int> tile_sub; // [tile + 1]: first program of each tile
    std::vector<Window> wins;
    std::vector<Node> nodes;
    std::vector<int> trials; // [tile][subband][TDM] arena addresses
};

/**
 * @brief Builds the programs for DM tiles of @p tdm trials and time tiles of
 * @p bt output samples.
 * @details
 * Each tile's active channels are covered by consecutive subbands of up to
 * kSubband channels. A subband whose program needs more than @p max_arena
 * elements or @p max_nodes nodes is split in halves (down to single
 * channels, whose "program" is a plain delayed read), so coarse channels or
 * wide delay spreads still fit.
 * @param ddmt_plan Plan providing lazy per-(DM, channel) delays.
 * @param dm_order Internal trial-DM ordering.
 * @param active Active (unmasked) channel indices.
 * @param align_w Alignment multiple (in samples) for arena window lengths.
 * @return The plan; arena > max_arena if even one channel does not fit.
 */
inline Plan build_plan(const plans::DDMTPlan& ddmt_plan,
                       std::span<const SizeType> dm_order,
                       std::span<const int> active,
                       int tdm,
                       int bt,
                       int max_arena,
                       int max_nodes,
                       int align_w) {
    auto pad_len = [align_w](int len) {
        if (align_w <= 1) {
            return len;
        }
        return (((len + align_w - 1) / align_w) + 1) * align_w;
    };
    Plan p;
    p.tdm          = tdm;
    const auto ndm = dm_order.size();
    const auto na  = static_cast<int>(active.size());
    const int ntile =
        static_cast<int>((ndm + static_cast<SizeType>(tdm) - 1) / tdm);
    p.ddmt = static_cast<double>(ntile) * tdm * na * bt;

    std::vector<int> m1(static_cast<SizeType>(tdm) * 4);  // [d][g]
    std::vector<int> id1(static_cast<SizeType>(tdm) * 4); // [d][g]
    std::vector<int> m2(static_cast<SizeType>(tdm));
    std::vector<int> id2(static_cast<SizeType>(tdm));
    std::vector<SizeType> tile_dms(static_cast<SizeType>(tdm));
    std::vector<int> sub_chans;
    std::vector<int32_t> sub_delays;

    struct Tmp {
        int lo;
        int hi;
        int nsrc;
        int src[4]; // L1: window index; L2: L1 node index
        int off[4]; // L1: start in the window at tau = lo; L2: o_g
        int addr;
    };
    // Open-addressed table keyed by up to 8 ints; ids in first-occurrence
    // order.
    struct FlatKey {
        std::array<int, 8> v{};
        int n{0};
        [[nodiscard]] bool operator==(const FlatKey&) const noexcept = default;
    };
    struct FlatKeyMap {
        struct Slot {
            FlatKey key{};
            int val{0};
            uint32_t gen{0};
        };
        std::vector<Slot> slots;
        SizeType mask{0};
        uint32_t gen{1};
        FlatKey last_key{};
        int last_val{-1};
        bool has_last{false};

        explicit FlatKeyMap(SizeType max_entries) {
            const SizeType cap =
                std::bit_ceil(std::max<SizeType>(16, max_entries * 2));
            slots.resize(cap);
            mask = cap - 1;
        }
        void clear() noexcept {
            has_last = false;
            if (++gen == 0U) {
                for (auto& s : slots) {
                    s.gen = 0U;
                }
                gen = 1U;
            }
        }
        [[nodiscard]] std::pair<int, bool> try_emplace(const FlatKey& k,
                                                       int next_id) noexcept {
            if (has_last && k == last_key) {
                return {last_val, false};
            }
            uint64_t h = static_cast<uint64_t>(k.n) * 0x9E3779B97F4A7C15ULL;
            for (int i = 0; i < k.n; ++i) {
                h ^= static_cast<uint64_t>(
                         static_cast<uint32_t>(k.v[static_cast<SizeType>(i)])) +
                     0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
            }
            h ^= h >> 33U;
            h *= 0xFF51AFD7ED558CCDULL;
            h ^= h >> 33U;
            SizeType idx = static_cast<SizeType>(h) & mask;
            while (true) {
                auto& s = slots[idx];
                if (s.gen != gen) {
                    s.key    = k;
                    s.val    = next_id;
                    s.gen    = gen;
                    last_key = k;
                    last_val = next_id;
                    has_last = true;
                    return {next_id, true};
                }
                if (s.key == k) {
                    last_key = k;
                    last_val = s.val;
                    has_last = true;
                    return {s.val, false};
                }
                idx = (idx + 1) & mask;
            }
        }
    };
    std::vector<Tmp> t1;
    std::vector<Tmp> t2;
    t1.reserve(static_cast<SizeType>(tdm) * 4);
    t2.reserve(static_cast<SizeType>(tdm));
    FlatKeyMap map1(static_cast<SizeType>(tdm));
    FlatKeyMap map2(static_cast<SizeType>(tdm));
    p.tile_sub.reserve(static_cast<SizeType>(ntile) + 1);
    const SizeType est_subs =
        static_cast<SizeType>(ntile) *
        static_cast<SizeType>((na + kSubband - 1) / kSubband);
    p.subs.reserve(est_subs);
    p.wins.reserve(static_cast<SizeType>(ntile) * static_cast<SizeType>(na));
    p.trials.reserve(est_subs * static_cast<SizeType>(tdm));

    p.tile_sub.push_back(0);
    for (int t = 0; t < ntile; ++t) {
        for (int d = 0; d < tdm; ++d) {
            const auto slot = std::min<SizeType>(
                static_cast<SizeType>((t * tdm) + d), ndm - 1);
            tile_dms[static_cast<SizeType>(d)] = dm_order[slot];
        }
        // Appends the program of active channels [k0, k0 + nc); returns its
        // arena size and adds its operations to ops.
        auto build_sub = [&](int k0, int nc, double& ops) {
            sub_chans.resize(static_cast<SizeType>(nc));
            for (int j = 0; j < nc; ++j) {
                sub_chans[static_cast<SizeType>(j)] = active[k0 + j];
            }
            sub_delays.resize(static_cast<SizeType>(tdm) *
                              static_cast<SizeType>(nc));
            ddmt_plan.fill_delays_indexed(tile_dms, sub_chans, sub_delays);
            auto delay = [&](int d, int j) {
                return sub_delays[(static_cast<SizeType>(d) *
                                   static_cast<SizeType>(nc)) +
                                  static_cast<SizeType>(j)];
            };
            constexpr auto kMaxNodesTotal =
                static_cast<SizeType>(std::numeric_limits<int>::max() / 8);
            constexpr auto kMaxInt =
                static_cast<SizeType>(std::numeric_limits<int>::max());
            if (p.wins.size() + static_cast<SizeType>(nc) > kMaxInt ||
                p.trials.size() + static_cast<SizeType>(tdm) > kMaxInt ||
                p.subs.size() + 1 > kMaxInt) {
                throw std::overflow_error(
                    "SDMT (gpu): shared-sum plan exceeds 32-bit table index");
            }
            int arena = 0;
            SubProg sp{};
            sp.win0 = static_cast<int>(p.wins.size());
            sp.nwin = nc;
            // Windows start at base_c, the channel's smallest delay in the
            // tile, and all have the subband's largest bt + spread_c
            // samples (one length keeps the kernel's staging simple).
            std::array<int, kSubband> wbase{};
            std::array<int, kSubband> waddr{};
            int wlen = bt;
            int bmin = std::numeric_limits<int>::max();
            int bmax = std::numeric_limits<int>::lowest();
            for (int j = 0; j < nc; ++j) {
                int mn = delay(0, j);
                int mx = mn;
                for (int d = 1; d < tdm; ++d) {
                    const int v = delay(d, j);
                    mn          = std::min(mn, v);
                    mx          = std::max(mx, v);
                }
                wbase[static_cast<SizeType>(j)] = mn;
                bmin                            = std::min(bmin, mn);
                bmax                            = std::max(bmax, mn);
                wlen = std::max(wlen, bt + (mx - mn));
            }
            const int wstride = pad_len(wlen);
            for (int j = 0; j < nc; ++j) {
                waddr[static_cast<SizeType>(j)] = j * wstride;
                p.wins.push_back(
                    {active[k0 + j], wbase[static_cast<SizeType>(j)]});
            }
            sp.wlen           = wlen;
            sp.bmin           = bmin;
            sp.bmax           = bmax;
            const int arena_a = nc * wstride;
            ops += static_cast<double>(nc) * wlen;
            const int ng = (nc + kGroup - 1) / kGroup;
            // L1 nodes, per group.
            t1.clear();
            for (int g = 0; g < ng; ++g) {
                const int j0 = g * kGroup;
                const int j1 = std::min(j0 + kGroup, nc);
                map1.clear();
                for (int d = 0; d < tdm; ++d) {
                    int mn = delay(d, j0);
                    for (int j = j0 + 1; j < j1; ++j) {
                        mn = std::min(mn, delay(d, j));
                    }
                    FlatKey fk{};
                    fk.n = j1 - j0;
                    for (int j = j0; j < j1; ++j) {
                        fk.v[static_cast<SizeType>(j - j0)] = delay(d, j) - mn;
                    }
                    const auto [node_id, fresh] =
                        map1.try_emplace(fk, static_cast<int>(t1.size()));
                    if (fresh) {
                        Tmp n{};
                        n.lo   = mn;
                        n.hi   = mn;
                        n.nsrc = j1 - j0;
                        for (int j = j0; j < j1; ++j) {
                            n.src[j - j0] = j;
                            n.off[j - j0] = fk.v[static_cast<SizeType>(j - j0)];
                        }
                        t1.push_back(n);
                    }
                    auto& n          = t1[static_cast<SizeType>(node_id)];
                    n.lo             = std::min(n.lo, mn);
                    n.hi             = std::max(n.hi, mn);
                    m1[(d * 4) + g]  = mn;
                    id1[(d * 4) + g] = node_id;
                }
            }
            // L2 nodes.
            t2.clear();
            map2.clear();
            for (int d = 0; d < tdm; ++d) {
                int mn = m1[d * 4];
                for (int g = 1; g < ng; ++g) {
                    mn = std::min(mn, m1[(d * 4) + g]);
                }
                FlatKey fk{};
                fk.n = 2 * ng;
                for (int g = 0; g < ng; ++g) {
                    fk.v[static_cast<SizeType>(2 * g)] = id1[(d * 4) + g];
                    fk.v[static_cast<SizeType>((2 * g) + 1)] =
                        m1[(d * 4) + g] - mn;
                }
                const auto [node_id, fresh] =
                    map2.try_emplace(fk, static_cast<int>(t2.size()));
                if (fresh) {
                    Tmp n{};
                    n.lo   = mn;
                    n.hi   = mn;
                    n.nsrc = ng;
                    for (int g = 0; g < ng; ++g) {
                        n.src[g] = fk.v[static_cast<SizeType>(2 * g)];
                        n.off[g] = fk.v[static_cast<SizeType>((2 * g) + 1)];
                    }
                    t2.push_back(n);
                }
                auto& n = t2[static_cast<SizeType>(node_id)];
                n.lo    = std::min(n.lo, mn);
                n.hi    = std::max(n.hi, mn);
                m2[d]   = mn;
                id2[d]  = node_id;
            }
            // Layout. L1 source k of node n, element i (tau = lo + i), is
            // window src[k] at lo + i + off[k] - wbase: address waddr +
            // lo + off - wbase. Aliases (one source) take no space. L2 nodes
            // overlay the windows unless an alias still points into them.
            if (p.nodes.size() + t1.size() + t2.size() > kMaxNodesTotal) {
                throw std::overflow_error(
                    "SDMT (gpu): shared-sum node table exceeds 32-bit index");
            }
            bool alias_win = false;
            int pos        = arena_a; // L1 region after the windows
            sp.n1_0        = static_cast<int>(p.nodes.size());
            for (auto& n : t1) {
                const int len = bt + (n.hi - n.lo);
                int s[4]{};
                for (int k = 0; k < n.nsrc; ++k) {
                    s[k] = waddr[n.src[k]] + n.lo + n.off[k] - wbase[n.src[k]];
                }
                if (n.nsrc == 1) {
                    n.addr    = s[0];
                    alias_win = true;
                    continue;
                }
                n.addr = pos;
                Node nd{};
                nd.dst  = pos;
                nd.len  = len;
                nd.nsrc = n.nsrc;
                for (int k = 0; k < 4; ++k) {
                    nd.src[k] = k < n.nsrc ? s[k] : s[0];
                }
                p.nodes.push_back(nd);
                ops += static_cast<double>(n.nsrc + 1) * len;
                pos += pad_len(len);
            }
            sp.n1            = static_cast<int>(p.nodes.size()) - sp.n1_0;
            const int l1_end = pos;
            // L2 nodes first fill the window region (free once the L1 nodes
            // are computed) unless an alias still points into it, then
            // continue after the L1 region.
            int lo_pos       = alias_win ? l1_end : 0;
            const int lo_end = alias_win ? l1_end : arena_a;
            int hi_pos       = l1_end;
            sp.n2_0          = static_cast<int>(p.nodes.size());
            for (auto& n : t2) {
                const int len  = bt + (n.hi - n.lo);
                const int plen = pad_len(len);
                int s[4]{};
                for (int g = 0; g < n.nsrc; ++g) {
                    const auto& c = t1[n.src[g]];
                    // N1 element at tau = lo2 + i + o_g.
                    s[g] = c.addr + (n.lo + n.off[g] - c.lo);
                }
                if (n.nsrc == 1) {
                    n.addr = s[0];
                    continue;
                }
                int& pos_ref = lo_pos + plen <= lo_end ? lo_pos : hi_pos;
                n.addr       = pos_ref;
                pos_ref += plen;
                Node nd{};
                nd.dst  = n.addr;
                nd.len  = len;
                nd.nsrc = n.nsrc;
                for (int k = 0; k < 4; ++k) {
                    nd.src[k] = k < n.nsrc ? s[k] : s[0];
                }
                p.nodes.push_back(nd);
                ops += static_cast<double>(n.nsrc + 1) * len;
            }
            sp.n2            = static_cast<int>(p.nodes.size()) - sp.n2_0;
            const int l2_end = hi_pos;
            arena            = std::max(l1_end, l2_end);
            // Trials: N2 element at tau = t + m2(d).
            sp.trial0 = static_cast<int>(p.trials.size());
            for (int d = 0; d < tdm; ++d) {
                const auto& n = t2[id2[d]];
                p.trials.push_back(n.addr + (m2[d] - n.lo));
            }
            ops += static_cast<double>(tdm) * bt;
            p.subs.push_back(sp);
            return arena;
        };
        for (int k0 = 0; k0 < na;) {
            int nc = std::min(kSubband, na - k0);
            while (true) {
                const auto nsubs  = p.subs.size();
                const auto nwins  = p.wins.size();
                const auto nnodes = p.nodes.size();
                const auto ntr    = p.trials.size();
                double ops        = 0;
                const int arena   = build_sub(k0, nc, ops);
                const int nn      = static_cast<int>(p.nodes.size() - nnodes);
                if ((arena <= max_arena && nn <= max_nodes) || nc == 1) {
                    p.arena     = std::max(p.arena, arena);
                    p.max_nodes = std::max(p.max_nodes, nn);
                    p.ops += ops;
                    break;
                }
                p.subs.resize(nsubs);
                p.wins.resize(nwins);
                p.nodes.resize(nnodes);
                p.trials.resize(ntr);
                nc /= 2;
            }
            if (p.arena > max_arena) {
                return p;
            }
            k0 += nc;
        }
        p.tile_sub.push_back(static_cast<int>(p.subs.size()));
    }
    return p;
}

using ddmt_gpu::DDMTAcc;
using ddmt_gpu::DDMTSegments;
using ddmt_gpu::fetch_sample;

/// Arena element:
///  - float32: float (4 B)
///  - <=4-bit: uint8_t (1 B; max L2 sum = 16 * 15 = 240 <= 255, 4x SWAR)
///  - 8/16-bit: uint32_t (4 B; avoids 2-way STS.U16 shared-memory bank
///    conflicts while 8-bit still halves global input bandwidth)
template <unsigned NBITS>
using Elem =
    std::conditional_t<NBITS == 32,
                       float,
                       std::conditional_t<NBITS <= 4, uint8_t, uint32_t>>;

/// Samples packed per shared-memory word in the SDMT arena:
///  - <=4-bit: 4x uint8 packed in uint32_t (SWAR 4-wide add + funnelshift)
///  - 8/16-bit: 1x uint32_t
///  - 32-bit:  1x float
template <unsigned NBITS> inline constexpr int kArenaW = NBITS <= 4 ? 4 : 1;

/// Shared-memory word type (uint32_t SWAR for <=4-bit, Elem<NBITS> otherwise).
template <unsigned NBITS>
using ArenaWord = std::conditional_t<NBITS <= 4, uint32_t, Elem<NBITS>>;

static_assert(kSubband == 16, "narrow SDMT arena bounds assume kSubband <= 16");

/// Bytes of the per-block trial-address table (first in shared memory).
DMT_HD constexpr SizeType trial_table_bytes(int tdm) {
    return ((static_cast<SizeType>(tdm) * sizeof(int) + 15) / 16) * 16;
}

/// Bytes of the per-subband node table (after the trial table).
DMT_HD constexpr SizeType node_table_bytes(int max_nodes) {
    return static_cast<SizeType>(max_nodes) * sizeof(Node);
}

/// Dynamic shared memory of a plan: trial table, node table, arena.
template <unsigned NBITS>
DMT_HD constexpr SizeType smem_bytes(int tdm, int max_nodes, int arena) {
    return trial_table_bytes(tdm) + node_table_bytes(max_nodes) +
           (static_cast<SizeType>(arena) * sizeof(Elem<NBITS>));
}

/// Element @p k of a row whose samples start at @p rb.
template <unsigned NBITS>
__device__ __forceinline__ Elem<NBITS> load_elem(const uint8_t* rb, int k) {
    if constexpr (NBITS == 32) {
        return reinterpret_cast<const float*>(rb)[k];
    } else if constexpr (NBITS == 16) {
        // Byte loads: a uint16_t load faults on an odd-aligned device slice.
        return bit_pack_utils::read_packed_sample<16>(rb,
                                                      static_cast<SizeType>(k));
    } else if constexpr (NBITS == 8) {
        return static_cast<uint32_t>(rb[k]);
    } else {
        constexpr int kPer   = 8 / NBITS;
        constexpr uint32_t M = (1U << NBITS) - 1U;
        return static_cast<uint8_t>(
            (static_cast<uint32_t>(rb[k / kPer]) >> ((k % kPer) * NBITS)) & M);
    }
}

/// Packs up to kArenaW<NBITS> consecutive samples from single-segment row @p rb
/// into one ArenaWord (zeros samples >= valid).
template <unsigned NBITS>
__device__ __forceinline__ ArenaWord<NBITS>
load_arena_input_word(const uint8_t* rb, int idx, int valid) {
    if constexpr (kArenaW<NBITS> == 1) {
        return load_elem<NBITS>(rb, idx);
    } else if constexpr (NBITS == 4) {
        if (valid >= 4) {
            const int b = idx >> 1;
            if ((idx & 1) == 0) {
                const uint32_t b0 = rb[b];
                const uint32_t b1 = rb[b + 1];
                return (b0 & 0xFU) | ((b0 & 0xF0U) << 4U) |
                       ((b1 & 0xFU) << 16U) | ((b1 & 0xF0U) << 20U);
            }
            const uint32_t b0 = rb[b];
            const uint32_t b1 = rb[b + 1];
            const uint32_t b2 = rb[b + 2];
            return (b0 >> 4U) | ((b1 & 0xFU) << 8U) | ((b1 & 0xF0U) << 12U) |
                   ((b2 & 0xFU) << 24U);
        }
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < valid) {
                w |= static_cast<uint32_t>(load_elem<4>(rb, idx + b))
                     << (8U * b);
            }
        }
        return w;
    } else if constexpr (NBITS == 2) {
        if (valid >= 4) {
            const int b          = idx >> 2;
            const unsigned shift = static_cast<unsigned>(idx & 3) * 2U;
            uint32_t raw         = rb[b];
            if (shift != 0U) {
                raw |= static_cast<uint32_t>(rb[b + 1]) << 8U;
            }
            const uint32_t v = (raw >> shift) & 0xFFU;
            return (v & 0x03U) | ((v & 0x0CU) << 6U) | ((v & 0x30U) << 12U) |
                   ((v & 0xC0U) << 18U);
        }
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < valid) {
                w |= static_cast<uint32_t>(load_elem<2>(rb, idx + b))
                     << (8U * b);
            }
        }
        return w;
    } else {
        // NBITS == 1
        if (valid >= 4) {
            const int b          = idx >> 3;
            const unsigned shift = static_cast<unsigned>(idx & 7);
            uint32_t raw         = rb[b];
            if (shift > 4U) {
                raw |= static_cast<uint32_t>(rb[b + 1]) << 8U;
            }
            const uint32_t nib = (raw >> shift) & 0xFU;
            return (nib * 0x00204081U) & 0x01010101U;
        }
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < valid) {
                w |= static_cast<uint32_t>(load_elem<1>(rb, idx + b))
                     << (8U * b);
            }
        }
        return w;
    }
}

/// Packs up to kArenaW<NBITS> consecutive samples from two-segment view @p seg
/// into one ArenaWord (zeros samples >= valid).
template <unsigned NBITS>
__device__ __forceinline__ ArenaWord<NBITS>
window_arena_word(const DDMTSegments& seg,
                  SizeType row,
                  const uint8_t* rb,
                  int idx0,
                  int g0,
                  int i,
                  int valid) {
    if (rb != nullptr) {
        return load_arena_input_word<NBITS>(rb, idx0 + i, valid);
    }
    if constexpr (kArenaW<NBITS> == 1) {
        return static_cast<ArenaWord<NBITS>>(
            fetch_sample<NBITS>(seg, row, g0 + i));
    } else {
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < valid) {
                w |= static_cast<uint32_t>(
                         fetch_sample<NBITS>(seg, row, g0 + i + b))
                     << (8U * b);
            }
        }
        return w;
    }
}

/// Branchless unaligned 32-bit SWAR word read at sample offset @p q * 4 + r.
/// Every row has a zeroed guard word at A32[nwords], so A32[q + qw + 1] is
/// always in-bounds even when shift_bits == 0.
__device__ __forceinline__ uint32_t read_swar_word(
    const uint32_t* __restrict__ A32, int q, unsigned shift_bits, int qw) {
    const uint32_t lo = A32[q + qw];
    const uint32_t hi = A32[q + qw + 1];
    return gpu_compat::funnelshift_r(lo, hi, shift_bits);
}

/// Row pointer, row stride and first index of stream samples
/// [g0, g0 + len) of @p row when they lie in one segment; rb = nullptr
/// otherwise (per-sample two-segment reads).
__device__ __forceinline__ void window_source(const DDMTSegments& seg,
                                              SizeType row,
                                              int g0,
                                              int len,
                                              const uint8_t*& rb,
                                              SizeType& row_bytes,
                                              int& idx0) {
    if (g0 + len <= seg.a_len) {
        row_bytes = seg.a_row_bytes;
        rb        = seg.a + (row * row_bytes);
        idx0      = g0;
    } else if (g0 >= seg.a_len && g0 + len <= seg.total) {
        row_bytes = seg.b_row_bytes;
        rb        = seg.b + (row * row_bytes);
        idx0      = g0 - seg.a_len;
    } else {
        rb        = nullptr;
        row_bytes = 0;
        idx0      = 0;
    }
}

/// Node-table ints prefetched per thread, and window samples prefetched
/// per window (the rest load synchronously).
inline constexpr int kNodePrefetch   = 2;
inline constexpr int kWindowPrefetch = 256;

/**
 * @brief SDMT kernel: a block computes 32 * SPW output samples of TY * DPT
 * consecutive DM trials; warp ty owns trials ty*DPT .. ty*DPT + DPT - 1,
 * lane tx the samples tx + 32*s.
 * @details
 * Per subband: stage the channel windows, compute the L1 nodes, then the
 * L2 nodes (a warp per node, lanes along time), and add every trial's L2
 * node into its registers. Consecutive trials of a warp that read the same
 * address reuse the loaded values.
 *
 * Software pipelined: the global loads of subband sb + 1 (its windows,
 * node records and trial addresses) are issued into registers before
 * subband sb is computed, and written to shared memory after it, so their
 * latency overlaps the computation. Launch bounds keep two blocks resident
 * per SM (128 registers per thread at 256 threads); the planner sizes the
 * shared memory for two blocks too.
 */
template <unsigned NBITS, int TY, int DPT, int SPW>
__global__ __launch_bounds__(32 * TY, 512 / (32 * TY)) void sdmt_kernel(
    DDMTSegments seg,
    DDMTAcc<NBITS>* __restrict__ d_out,
    SizeType out_dm_stride,
    SizeType out_beam_stride,
    const SubProg* __restrict__ subs,
    const Window* __restrict__ wins,
    const Node* __restrict__ nodes,
    const int* __restrict__ trials,
    const int* __restrict__ tile_sub,
    const int* __restrict__ dm_order,
    int max_nodes,
    int nchans,
    int ndm,
    int n_out) {
    using E                  = Elem<NBITS>;
    using AW                 = ArenaWord<NBITS>;
    using Acc                = DDMTAcc<NBITS>;
    constexpr int W          = kArenaW<NBITS>;
    constexpr int TDM        = TY * DPT;
    constexpr int NT         = 32 * TY;
    constexpr int BT         = 32 * SPW;
    constexpr int SPW_W      = SPW / W;
    constexpr bool kSwarAcc  = (W == 4 && SPW == 8);
    constexpr int kU16Flush  = NBITS == 1 ? 4095 : (NBITS == 2 ? 1365 : 256);
    constexpr int kPrefSamps = kWindowPrefetch;
    static_assert(TDM <= NT, "one trial address per thread");
    static_assert(SPW % W == 0, "SPW must be a multiple of arena SWAR width");
    static_assert(NT % kSubband == 0 && (kPrefSamps / W) % (NT / kSubband) == 0,
                  "whole threads per window");
    static_assert(sizeof(Node) == 8 * sizeof(int),
                  "Node layout must match int4 loads");

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* taddr = reinterpret_cast<int*>(smem_raw);
    auto* ntab  = reinterpret_cast<int*>(smem_raw + trial_table_bytes(TDM));
    auto* A_w   = reinterpret_cast<AW*>(smem_raw + trial_table_bytes(TDM) +
                                        node_table_bytes(max_nodes));

    const int tx  = static_cast<int>(threadIdx.x);
    const int ty  = static_cast<int>(threadIdx.y);
    const int tid = (ty * 32) + tx;
    const int t0  = static_cast<int>(blockIdx.x) * BT;
    const auto row0 =
        static_cast<SizeType>(blockIdx.z) * static_cast<SizeType>(nchans);
    const auto* nints = reinterpret_cast<const int*>(nodes);
    const int ntiles  = (ndm + TDM - 1) / TDM;

    for (int tile = static_cast<int>(blockIdx.y); tile < ntiles;
         tile += static_cast<int>(gridDim.y)) {
        const int dm0     = tile * TDM;
        const int sub0    = tile_sub[tile];
        const int nsub    = tile_sub[tile + 1] - sub0;
        const SubProg* sp = subs + sub0;

        Acc acc[kSwarAcc ? 1 : DPT][kSwarAcc ? 1 : SPW];
        uint32_t lo[kSwarAcc ? DPT : 1][kSwarAcc ? SPW_W : 1];
        uint32_t hi[kSwarAcc ? DPT : 1][kSwarAcc ? SPW_W : 1];
        int u16_cnt    = 0;
        bool wrote_out = false;
        if constexpr (kSwarAcc) {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
#pragma unroll
                for (int k = 0; k < SPW_W; ++k) {
                    lo[d][k] = 0;
                    hi[d][k] = 0;
                }
            }
        } else {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
#pragma unroll
                for (int s = 0; s < SPW; ++s) {
                    acc[d][s] = 0;
                }
            }
        }
        // Prefetch registers: kTPW threads per window, each prefetching kPW_W
        // arena words (= kPW_W * W samples).
        constexpr int kTPW   = NT / kSubband;
        constexpr int kPrefW = kPrefSamps / W;
        constexpr int kPW_W  = kPrefW / kTPW;
        const int wj         = tid / kTPW;
        const int wq         = tid % kTPW;
        AW pw[kPW_W];
        int pn[kNodePrefetch];
        int pt        = 0;
        auto prefetch = [&](const SubProg& p) {
#pragma unroll
            for (int k = 0; k < kPW_W; ++k) {
                pw[k] = 0;
            }
            const uint8_t* rb0;
            SizeType rbytes;
            int idx0;
            window_source(seg, row0, t0 + p.bmin, (p.bmax - p.bmin) + p.wlen,
                          rb0, rbytes, idx0);
            if (rb0 != nullptr && wj < p.nwin) {
                const Window wr = wins[p.win0 + wj];
                const uint8_t* rb =
                    rb0 + (static_cast<SizeType>(wr.chan) * rbytes);
                const int base_i = idx0 - p.bmin + wr.base;
#pragma unroll
                for (int k = 0; k < kPW_W; ++k) {
                    const int s_off = (wq + (kTPW * k)) * W;
                    if (s_off < p.wlen) {
                        pw[k] = load_arena_input_word<NBITS>(rb, base_i + s_off,
                                                             p.wlen - s_off);
                    }
                }
            }
            const int nn = (p.n1 + p.n2) * 8;
#pragma unroll
            for (int k = 0; k < kNodePrefetch; ++k) {
                const int e = tid + (k * NT);
                pn[k]       = e < nn ? nints[(p.n1_0 * 8) + e] : 0;
            }
            pt = tid < TDM ? trials[p.trial0 + tid] : 0;
        };

        SubProg cur = sp[0];
        SubProg nxt = nsub > 1 ? sp[1] : cur;
        prefetch(cur);

        for (int sb = 0; sb < nsub; ++sb) {
            __syncthreads(); // the previous subband is done with the arena
            {
                const int w_nwords  = (cur.wlen + W - 1) / W;
                const int wstride_w = W == 1 ? cur.wlen : (w_nwords + 1);
                const uint8_t* rb0;
                SizeType rbytes;
                int idx0;
                window_source(seg, row0, t0 + cur.bmin,
                              (cur.bmax - cur.bmin) + cur.wlen, rb0, rbytes,
                              idx0);
                const bool slow = rb0 == nullptr;
                if (!slow && wj < cur.nwin) {
                    AW* wa = A_w + (wj * wstride_w);
#pragma unroll
                    for (int k = 0; k < kPW_W; ++k) {
                        const int qw = wq + (kTPW * k);
                        if (qw < w_nwords) {
                            wa[qw] = pw[k];
                        }
                    }
                    if constexpr (W > 1) {
                        if (wq == 0) {
                            wa[w_nwords] = 0; // zero guard word
                        }
                    }
                }
                if (slow || w_nwords > kPrefW) {
                    const int qw0 = slow ? 0 : kPrefW;
                    for (int j = ty; j < cur.nwin; j += TY) {
                        const Window wr = wins[cur.win0 + j];
                        const auto row  = row0 + static_cast<SizeType>(wr.chan);
                        const int g0    = t0 + wr.base;
                        const uint8_t* rb;
                        SizeType rbytes;
                        int idx0;
                        window_source(seg, row, g0, cur.wlen, rb, rbytes, idx0);
                        AW* wa = A_w + (j * wstride_w);
                        for (int qw = qw0 + tx; qw < w_nwords; qw += 32) {
                            const int s_off = qw * W;
                            wa[qw] = window_arena_word<NBITS>(seg, row, rb,
                                                              idx0, g0, s_off,
                                                              cur.wlen - s_off);
                        }
                        if constexpr (W > 1) {
                            if (tx == 0) {
                                wa[w_nwords] = 0;
                            }
                        }
                    }
                }
                const int nn = (cur.n1 + cur.n2) * 8;
#pragma unroll
                for (int k = 0; k < kNodePrefetch; ++k) {
                    const int e = tid + (k * NT);
                    if (e < nn) {
                        ntab[e] = pn[k];
                    }
                }
                for (int e = tid + (kNodePrefetch * NT); e < nn; e += NT) {
                    ntab[e] = nints[(cur.n1_0 * 8) + e];
                }
                if (tid < TDM) {
                    taddr[tid] = pt;
                }
            }
            __syncthreads();
            const int n1 = cur.n1;
            const int n2 = cur.n2;
            if (sb + 1 < nsub) {
                cur = nxt;
                if (sb + 2 < nsub) {
                    nxt = sp[sb + 2];
                }
                prefetch(cur);
            }
            for (int level = 0; level < 2; ++level) {
                const int n0 = level == 0 ? 0 : n1;
                const int nn = level == 0 ? n1 : n2;
                if (nn == 0) {
                    continue; // skip empty level and its barrier
                }
                for (int n = ty; n < nn; n += TY) {
                    const int* rec = ntab + ((n0 + n) * 8);
                    const int4 h   = *reinterpret_cast<const int4*>(rec);
                    const int4 sr  = *reinterpret_cast<const int4*>(rec + 4);
                    if constexpr (W == 1) {
                        AW* dst      = A_w + h.x;
                        const AW* s0 = A_w + sr.x;
                        const AW* s1 = A_w + sr.y;
                        const AW* s2 = A_w + sr.z;
                        const AW* s3 = A_w + sr.w;
                        if (h.z == 4) {
                            for (int i = tx; i < h.y; i += 32) {
                                dst[i] = (s0[i] + s1[i]) + (s2[i] + s3[i]);
                            }
                        } else if (h.z == 3) {
                            for (int i = tx; i < h.y; i += 32) {
                                dst[i] = (s0[i] + s1[i]) + s2[i];
                            }
                        } else {
                            for (int i = tx; i < h.y; i += 32) {
                                dst[i] = s0[i] + s1[i];
                            }
                        }
                    } else {
                        const int nwords = static_cast<int>(
                            (static_cast<unsigned>(h.y) + 3U) >> 2U);
                        uint32_t* dst =
                            A_w + (static_cast<unsigned>(h.x) >> 2U);
                        const auto u0      = static_cast<unsigned>(sr.x);
                        const auto u1      = static_cast<unsigned>(sr.y);
                        const auto u2      = static_cast<unsigned>(sr.z);
                        const auto u3      = static_cast<unsigned>(sr.w);
                        const int q0       = static_cast<int>(u0 >> 2U);
                        const int q1       = static_cast<int>(u1 >> 2U);
                        const int q2       = static_cast<int>(u2 >> 2U);
                        const int q3       = static_cast<int>(u3 >> 2U);
                        const unsigned sb0 = (u0 & 3U) * 8U;
                        const unsigned sb1 = (u1 & 3U) * 8U;
                        const unsigned sb2 = (u2 & 3U) * 8U;
                        const unsigned sb3 = (u3 & 3U) * 8U;
                        if (h.z == 4) {
                            for (int qw = tx; qw < nwords; qw += 32) {
                                dst[qw] = (read_swar_word(A_w, q0, sb0, qw) +
                                           read_swar_word(A_w, q1, sb1, qw)) +
                                          (read_swar_word(A_w, q2, sb2, qw) +
                                           read_swar_word(A_w, q3, sb3, qw));
                            }
                        } else if (h.z == 3) {
                            for (int qw = tx; qw < nwords; qw += 32) {
                                dst[qw] = (read_swar_word(A_w, q0, sb0, qw) +
                                           read_swar_word(A_w, q1, sb1, qw)) +
                                          read_swar_word(A_w, q2, sb2, qw);
                            }
                        } else {
                            for (int qw = tx; qw < nwords; qw += 32) {
                                dst[qw] = read_swar_word(A_w, q0, sb0, qw) +
                                          read_swar_word(A_w, q1, sb1, qw);
                            }
                        }
                        if (tx == 0) {
                            dst[nwords] = 0; // zero guard word
                        }
                    }
                }
                __syncthreads();
            }
            if constexpr (kSwarAcc) {
                uint32_t vlo[SPW_W];
                uint32_t vhi[SPW_W];
                int prev = -1;
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
                    const int a = taddr[(ty * DPT) + d];
                    if (a != prev) {
                        const auto ua      = static_cast<unsigned>(a);
                        const int qa       = static_cast<int>(ua >> 2U);
                        const unsigned sba = (ua & 3U) * 8U;
#pragma unroll
                        for (int k = 0; k < SPW_W; ++k) {
                            const uint32_t v =
                                read_swar_word(A_w, qa, sba, tx + (k * 32));
                            vlo[k] = v & 0x00FF00FFU;
                            vhi[k] = (v >> 8U) & 0x00FF00FFU;
                        }
                        prev = a;
                    }
#pragma unroll
                    for (int k = 0; k < SPW_W; ++k) {
                        lo[d][k] += vlo[k];
                        hi[d][k] += vhi[k];
                    }
                }
                ++u16_cnt;
                // Flush uint16 SWAR accumulators before overflow
                // (4095*16 = 65520 for 1b, 1365*48 = 65520 for 2b,
                //  256*240 = 61440 for 4b; all <= 65535).
                if (u16_cnt == kU16Flush || sb + 1 == nsub) {
                    const bool accumulate = wrote_out;
                    auto* out_b = d_out + (static_cast<SizeType>(blockIdx.z) *
                                           out_beam_stride);
#pragma unroll
                    for (int d = 0; d < DPT; ++d) {
                        const int dm = dm0 + (ty * DPT) + d;
                        if (dm >= ndm) {
                            continue;
                        }
                        const int out_dm =
                            dm_order != nullptr ? dm_order[dm] : dm;
                        auto* orow = out_b + (static_cast<SizeType>(out_dm) *
                                              out_dm_stride);
#pragma unroll
                        for (int k = 0; k < SPW_W; ++k) {
                            const int t = t0 + (4 * (tx + (k * 32)));
                            const auto v0 =
                                static_cast<Acc>(lo[d][k] & 0xFFFFU);
                            const auto v1 =
                                static_cast<Acc>(hi[d][k] & 0xFFFFU);
                            const auto v2 = static_cast<Acc>(lo[d][k] >> 16U);
                            const auto v3 = static_cast<Acc>(hi[d][k] >> 16U);
                            if (!accumulate) {
                                if (t + 0 < n_out) {
                                    orow[t + 0] = v0;
                                }
                                if (t + 1 < n_out) {
                                    orow[t + 1] = v1;
                                }
                                if (t + 2 < n_out) {
                                    orow[t + 2] = v2;
                                }
                                if (t + 3 < n_out) {
                                    orow[t + 3] = v3;
                                }
                            } else {
                                if (t + 0 < n_out) {
                                    orow[t + 0] += v0;
                                }
                                if (t + 1 < n_out) {
                                    orow[t + 1] += v1;
                                }
                                if (t + 2 < n_out) {
                                    orow[t + 2] += v2;
                                }
                                if (t + 3 < n_out) {
                                    orow[t + 3] += v3;
                                }
                            }
                            lo[d][k] = 0;
                            hi[d][k] = 0;
                        }
                    }
                    u16_cnt   = 0;
                    wrote_out = true;
                }
            } else {
                Acc w[SPW];
                int prev = -1;
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
                    const int a = taddr[(ty * DPT) + d];
                    if (a != prev) {
                        if constexpr (W == 1) {
                            const AW* src = A_w + a + tx;
#pragma unroll
                            for (int s = 0; s < SPW; ++s) {
                                w[s] = static_cast<Acc>(src[s * 32]);
                            }
                        } else {
                            const auto ua      = static_cast<unsigned>(a);
                            const int qa       = static_cast<int>(ua >> 2U);
                            const unsigned sba = (ua & 3U) * 8U;
#pragma unroll
                            for (int k = 0; k < SPW_W; ++k) {
                                const uint32_t v =
                                    read_swar_word(A_w, qa, sba, tx + (k * 32));
                                w[(k * 4) + 0] = static_cast<Acc>(v & 0xFFU);
                                w[(k * 4) + 1] =
                                    static_cast<Acc>((v >> 8U) & 0xFFU);
                                w[(k * 4) + 2] =
                                    static_cast<Acc>((v >> 16U) & 0xFFU);
                                w[(k * 4) + 3] = static_cast<Acc>(v >> 24U);
                            }
                        }
                        prev = a;
                    }
#pragma unroll
                    for (int s = 0; s < SPW; ++s) {
                        acc[d][s] += w[s];
                    }
                }
            }
        }

        if constexpr (!kSwarAcc) {
            auto* out_b =
                d_out + (static_cast<SizeType>(blockIdx.z) * out_beam_stride);
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
                const int dm = dm0 + (ty * DPT) + d;
                if (dm >= ndm) {
                    continue;
                }
                const int out_dm = dm_order != nullptr ? dm_order[dm] : dm;
                auto* orow =
                    out_b + (static_cast<SizeType>(out_dm) * out_dm_stride);
#pragma unroll
                for (int s = 0; s < SPW; ++s) {
                    const int t = t0 + (W * (tx + ((s / W) * 32))) + (s % W);
                    if (t < n_out) {
                        orow[t] = acc[d][s];
                    }
                }
            }
        }
    }
}

} // namespace dmt::algorithms::sdmt_gpu
