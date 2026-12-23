#pragma once

#include <cstdint>

namespace dmt::algorithms::detail {

/// splitmix64 finaliser: every input bit reaches every output bit.
[[nodiscard]] constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27U;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    return x;
}

/// Order-sensitive splitmix64 hasher shared by history layout hashes.
struct PlanHasher {
    uint64_t h{0x9E3779B97F4A7C15ULL};

    void add(uint64_t v) noexcept {
        h = splitmix64_mix(h ^ (v + 0x9E3779B97F4A7C15ULL));
    }
};

} // namespace dmt::algorithms::detail
