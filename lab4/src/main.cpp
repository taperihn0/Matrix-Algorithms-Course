#include "compress.hpp"
#include "drawer.hpp"
#include "picture.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lab1/src/matrix.hpp"

int main() {
  Matrix2x<double> a{
      {4, 1, 0},
      {0, 2, 0},
      {0, 0, 1},
  };

  Matrix2x<double> b{
      {1, 0, 0},
      {0, 0, 2},
      {0, 3, 1},
  };

  std::vector<double> v = {1, 2, 3};

  std::cerr << "1. Before SVD(a)\n";
  auto a_svd = mutils::compress::compress(a, 1e-10, 3);
  auto b_svd = mutils::compress::compress(b, 1e-10, 3);

  auto result = mutils::compress::add(a_svd.root, b_svd.root, 1e-10, 3);

  std::cerr << "add_leafs finished\n";

  auto reconstructed = mutils::compress::decompress_node(result);

  std::cout << "Reconstructed A + B:\n" << reconstructed << std::endl;

  std::cout << "Multiple times vector!" << std::endl;

  auto out = mutils::compress::mul_vector(a_svd.root, v, 1e-10, 3);

  for (double n : out) {
    std::cout << n << " " << std::endl;
  }

  std::cout << "Matrix times Matrix!" << std::endl;

  auto m = mutils::compress::mul_matrix(a_svd.root, b_svd.root, 1e-10, 3);

  auto m_reconstructed = mutils::compress::decompress_node(m);

  std::cout << m_reconstructed << std::endl;

  return 0;
}