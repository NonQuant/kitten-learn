#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
namespace kittenlearn {
class Random {
public:
  explicit Random(std::uint32_t seed = 0) : engine_(seed) {}
  std::mt19937 &engine() noexcept { return engine_; }

  // The standard fixes what mt19937 returns, but not what std::shuffle or the
  // std distributions do with it, so a seed needs these to mean the same thing
  // with every C++ library.

  // Uniform in [0, 1).
  double uniform() { return static_cast<double>(bits() >> 11) * 0x1p-53; }
  // Uniform in [0, n), for n > 0.
  std::uint64_t below(std::uint64_t n) {
    const std::uint64_t rejected = (0 - n) % n;
    std::uint64_t value = bits();
    while (value < rejected)
      value = bits();
    return value % n;
  }
  // Standard normal, by the polar method.
  double normal() {
    double u = 0, v = 0, s = 0;
    do {
      u = 2 * uniform() - 1;
      v = 2 * uniform() - 1;
      s = u * u + v * v;
    } while (s >= 1 || s == 0);
    return u * std::sqrt(-2 * std::log(s) / s);
  }
  template <class Container> void shuffle(Container &items) {
    for (auto i = items.size(); i > 1; --i)
      std::swap(items[i - 1], items[below(i)]);
  }

private:
  std::uint64_t bits() {
    const std::uint64_t high = engine_();
    return high << 32 | engine_();
  }
  std::mt19937 engine_;
};
} // namespace kittenlearn
