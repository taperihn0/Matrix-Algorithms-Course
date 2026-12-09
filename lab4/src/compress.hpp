#pragma once

#include "lab1/src/matrix_utils.hpp"

#include <optional>
#include <vector>

namespace mutils::compress {

template <typename T> struct SvdDecompMatrices {
  Matrix2x<T> u;
  std::vector<T> sigma;
  Matrix2x<T> v_trans;
  std::size_t b = 0;
};

template <typename T> struct QuadNode {
  static inline QuadNode leaf(const Matrix2xView<T> &view,
                              const SvdDecompMatrices<T> &svd_decomp) {
    return QuadNode{
        .svd_decomp = svd_decomp,
        .view = view,
        .children = {},
        .is_leaf = true,
    };
  }

  std::optional<SvdDecompMatrices<T>> svd_decomp;
  Matrix2xView<T> view;
  std::vector<QuadNode> children;
  bool is_leaf = false;
};

template <typename T> struct CompressTree {
  std::reference_wrapper<const Matrix2x<T>> compressed;
  QuadNode<T> root;
};

template <typename T>
SvdDecompMatrices<T> svd(const Matrix2xView<T> &m, std::size_t b, T delta);

template <typename T>
SvdDecompMatrices<T> svd(const Matrix2x<T> &m, std::size_t b, T delta);

template <typename T>
CompressTree<T> compress(const Matrix2x<T> &m,
                         T delta,                 // minimum singular value
                         std::size_t rank_limit); // maximum rank

template <typename T> Matrix2x<T> decompress(const CompressTree<T> &tree);

template <typename T> Matrix2x<T> decompress_node(const QuadNode<T> &node);

template <typename T>
QuadNode<T> add(const QuadNode<T> &a, const QuadNode<T> &b, T delta,
                std::size_t rank_limit);

template <typename T>
SvdDecompMatrices<T> add_leafs(const SvdDecompMatrices<T> &a,
                               const SvdDecompMatrices<T> &b, T delta,
                               std::size_t rank_limit);

template <typename T>
std::vector<T> mul_vector(const QuadNode<T> &a, std::vector<T> &b, T delta,
                          std::size_t rank_limit);

template <typename T>
QuadNode<T> mul_matrix(const QuadNode<T> &a, const QuadNode<T> &b, T delta,
                       std::size_t rank_limit);

template <typename T> double mae_channel(const T &original, const T &restored);
}; // namespace mutils::compress
