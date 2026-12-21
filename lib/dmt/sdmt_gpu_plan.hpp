#pragma once

/**
 * @file sdmt_gpu_plan.hpp
 * @brief Host-side planner of the SDMT GPU kernel (sdmt_kernel.cuh).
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

namespace dmt::algorithms::sdmt_gpu {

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
    int bt{0};
    int nsub{0};      // most subband programs of a tile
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
 * @param delays (ndm, nchans) integer delay table.
 * @param active Active (unmasked) channel indices.
 * @return The plan; arena > max_arena if even one channel does not fit.
 */
inline Plan build_plan(const plans::DDMTPlan& ddmt_plan,
                       std::span<const SizeType> dm_order,
                       std::span<const int> active,
                       int tdm,
                       int bt,
                       int max_arena,
                       int max_nodes,
                       int align_w = 1) {
    auto pad_len = [align_w](int len) {
        if (align_w <= 1) {
            return len;
        }
        return (((len + align_w - 1) / align_w) + 1) * align_w;
    };
    Plan p;
    p.tdm          = tdm;
    p.bt           = bt;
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
    // Open-addressed generation-stamped dedup table keyed by up to 8 ints.
    // Assigns identical first-occurrence ids as std::map<vector<int>, int>
    // with zero per-key heap allocations and O(1) clear().
    struct FlatKey {
        std::array<int, 8> v{};
        int n{0};
        [[nodiscard]] bool operator==(const FlatKey& o) const noexcept {
            if (n != o.n) {
                return false;
            }
            for (int i = 0; i < n; ++i) {
                if (v[static_cast<SizeType>(i)] !=
                    o.v[static_cast<SizeType>(i)]) {
                    return false;
                }
            }
            return true;
        }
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
        p.nsub = std::max(p.nsub, p.tile_sub[t + 1] - p.tile_sub[t]);
    }
    return p;
}

} // namespace dmt::algorithms::sdmt_gpu
