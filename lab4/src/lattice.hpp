#pragma once

#include "lab1/src/matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <random>

template <typename T = double>
Matrix2x<T> make_lattice_matrix(std::size_t k, std::uint64_t seed = 0) {
  const std::size_t side = 1uz << k;
  const std::size_t n = side * side * side;

  Matrix2x<T> a(n, n);
  a.fill(static_cast<T>(0.));

  const std::mt19937_64 generator(seed == 0 ? 4000 + k : seed);
  std::uniform_real_distribution<T> dist(static_cast<T>(0.5), static_cast<T>(1.5));

  const auto xyz_to_index = [side](std::size_t x, std::size_t y, std::size_t z) {
    return z * side * side + y * side + x;
  };

  for (std::size_t z = 0; z < side; ++z) {
    for (std::size_t y = 0; y < side; ++y) {
      for (std::size_t x = 0; x < side; ++x) {
        const std::size_t i = xyz_to_index(x, y, z);

        const auto mark_edge = [&](std::size_t j) {
          const T value = static_cast<T>(dist(generator));
          a(i, j) = value;
          a(j, i) = value;
        };

        if (x + 1 < side) {
          mark_edge(xyz_to_index(x + 1, y, z));
        }
        if (y + 1 < side) {
          mark_edge(xyz_to_index(x, y + 1, z));
        }
        if (z + 1 < side) {
          mark_edge(xyz_to_index(x, y, z + 1));
        }
      }
    }
  }

  return a;
}
