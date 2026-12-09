#include "compress.hpp"
#include "vector.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace mutils::compress {

template <typename T>
Vector<T> mgs(Vector<T> v, const std::vector<Vector<T>> &vs) {
  std::ranges::for_each(vs,
                        [&v](const auto &vprev) { v -= vprev * v.dot(vprev); });
  return v;
}

template <typename T>
SvdDecompMatrices<T> svd(const Matrix2xView<T> &m, std::size_t b, T delta) {
  const auto cols = m.cols();
  const auto rows = m.rows();

  auto res = SvdDecompMatrices<T>();

  if (rows == 0 || cols == 0 || b == 0) {
    res.u = Matrix2x<T>(rows, 0);
    res.v_trans = Matrix2x<T>(0, cols);
    return res;
  }

  else if (delta < 0) {
    throw std::runtime_error("Delta argument have to be non-negative");
  }

  auto r = Matrix2x<T>(m);

  std::vector<Vector<T>> vs;
  std::vector<Vector<T>> us;
  std::vector<T> sigmas;

  vs.reserve(b);
  us.reserve(b);
  sigmas.reserve(b);

  static constexpr auto Epsilon = 1e-8;
  static constexpr auto IterationLimit = 512;

  while (sigmas.size() < b) {
    auto v = mgs(Vector<T>::random(cols), vs);
    const auto r_trans = r.transpose();

    for (auto iter = 0uz; iter < IterationLimit; ++iter) {
      auto w = r * v;
      auto z = mgs(r_trans * w, vs);

      const auto z_norm = z.norm();

      if (z_norm <= Epsilon) {
        v = Vector<T>::zeros(cols);
        break;
      }

      const auto v_next = z / z_norm;
      const auto diff = (v_next - v).norm();

      v = v_next;

      if (diff <= Epsilon) {
        break;
      }
    }

    const auto w = r * v;
    const auto sigma = w.norm();

    if (sigma <= delta) {
      break;
    }

    us.push_back(w / sigma);
    vs.push_back(v);
    sigmas.push_back(sigma);

    r = r - us.back().outer(vs.back()) * sigma;
  }

  const auto rank = sigmas.size();

  res.b = rank;
  res.u = Matrix2x<T>(rows, rank);
  res.v_trans = Matrix2x<T>(rank, cols);
  res.sigma = std::move(sigmas);

  for (auto k = 0uz; k < rank; ++k) {
    for (auto i = 0uz; i < rows; ++i) {
      res.u(i, k) = us[k][i];
    }

    for (auto j = 0uz; j < cols; ++j) {
      res.v_trans(k, j) = vs[k][j];
    }
  }

  return res;
}

template <typename T>
SvdDecompMatrices<T> svd(const Matrix2x<T> &m, std::size_t b, T delta) {
  return svd(Matrix2xView<T>(m.data(), m.cols(), 0, 0, m.rows(), m.cols()), b,
             delta);
}

template <typename T>
void compress_impl(const Matrix2xView<T> &m, QuadNode<T> &node, T delta,
                   std::size_t rank_limit) {
  node.is_leaf = false;
  node.view = m;

  const auto factorize = svd(m, rank_limit, delta);
  const auto rows = m.rows();
  const auto cols = m.cols();

  if (rank_limit == 0 || rows <= 1 || cols <= 1 ||
      factorize.sigma.size() < rank_limit) {
    node = QuadNode<T>::leaf(m, factorize);
    return;
  }

  const auto rtop = rows / 2;
  const auto rbottom = rows - rtop;
  const auto cleft = cols / 2;
  const auto cright = cols - cleft;

  auto m11 = m.submatrix_view(0, 0, rtop, cleft);
  auto m12 = m.submatrix_view(0, cleft, rtop, cright);
  auto m21 = m.submatrix_view(rtop, 0, rbottom, cleft);
  auto m22 = m.submatrix_view(rtop, cleft, rbottom, cright);

  node.children.resize(4);

  compress_impl(m11, node.children[0], delta, rank_limit);
  compress_impl(m12, node.children[1], delta, rank_limit);
  compress_impl(m21, node.children[2], delta, rank_limit);
  compress_impl(m22, node.children[3], delta, rank_limit);
}

template <typename T>
CompressTree<T> compress(const Matrix2x<T> &m, T delta,
                         std::size_t rank_limit) {
  auto root = QuadNode<T>{};

  compress_impl(m.submatrix_view(0, 0, m.rows(), m.cols()), root, delta,
                rank_limit);

  return CompressTree<T>{.compressed = m, .root = std::move(root)};
}

template <typename T> Matrix2x<T> decompress(const CompressTree<T> &tree) {
  return decompress_node(tree.root);
}

template <typename T>
Matrix2x<T> reconstruct_svd(const SvdDecompMatrices<T> &svd) {
  const auto rows = svd.u.rows();
  const auto cols = svd.v_trans.cols();
  const auto rank = svd.sigma.size();

  Matrix2x<T> result(rows, cols);

  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      T value{};

      for (std::size_t k = 0; k < rank; ++k) {
        value += svd.u(i, k) * svd.sigma[k] * svd.v_trans(k, j);
      }

      result(i, j) = value;
    }
  }

  return result;
}

template <typename T> Matrix2x<T> decompress_node(const QuadNode<T> &node) {
  if (node.is_leaf) {
    if (!node.svd_decomp.has_value()) {
      throw std::runtime_error("decompress: leaf has no SVD decomposition");
    }

    return reconstruct_svd(*node.svd_decomp);
  }

  if (node.children.size() != 4) {
    throw std::runtime_error("decompress: invalid number of children");
  }

  const auto rows = node.view.rows();
  const auto cols = node.view.cols();

  const auto rtop = rows / 2;
  const auto rbottom = rows - rtop;
  const auto cleft = cols / 2;

  Matrix2x<T> result(rows, cols);

  for (std::size_t k = 0; k < 4; ++k) {
    auto child = decompress_node(node.children[k]);

    const auto row_offset = k >= 2 ? rtop : 0;
    const auto col_offset = k % 2 == 1 ? cleft : 0;

    for (std::size_t i = 0; i < child.rows(); ++i) {
      for (std::size_t j = 0; j < child.cols(); ++j) {
        result(row_offset + i, col_offset + j) = child(i, j);
      }
    }
  }

  return result;
}

template <typename T> double mae_channel(const T &original, const T &restored) {
  if (original.rows() != restored.rows() || original.cols() != restored.cols())
    throw std::runtime_error("MAE: macierze mają różne rozmiary");

  const std::size_t total = original.rows() * original.cols();
  if (total == 0)
    return 0.0;

  double sum = 0.0;
  for (std::size_t i = 0; i < original.rows(); ++i) {
    for (std::size_t j = 0; j < original.cols(); ++j) {
      sum += std::abs(static_cast<double>(original(i, j)) -
                      static_cast<double>(restored(i, j)));
    }
  }

  return sum / static_cast<double>(total);
}

template <typename T> bool is_zero(const QuadNode<T> &n) {
  return n.is_leaf and (!n.svd_decomp.has_value() || n.svd_decomp->b == 0);
}

template <typename T>
SvdDecompMatrices<T> add_leafs(const SvdDecompMatrices<T> &a,
                               const SvdDecompMatrices<T> &b, T delta,
                               std::size_t rank_limit) {
  const size_t rows = a.u.rows();
  const size_t cols = a.v_trans.cols();

  const size_t rank_a = a.sigma.size();
  const size_t rank_b = b.sigma.size();

  const size_t total_rank = rank_a + rank_b;

  Matrix2x<T> X(rows, total_rank);
  Matrix2x<T> Yt(total_rank, cols);

  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < rank_a; ++j) {
      X(i, j) = a.u(i, j) * a.sigma[j];
    }
  }

  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < rank_b; ++j) {
      X(i, rank_a + j) = b.u(i, j) * b.sigma[j];
    }
  }

  for (size_t i = 0; i < rank_a; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      Yt(i, j) = a.v_trans(i, j);
    }
  }

  for (size_t i = 0; i < rank_b; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      Yt(rank_a + i, j) = b.v_trans(i, j);
    }
  }

  auto m = matrix_mul(X, Yt);

  return svd(m, rank_limit, delta);
}

#include <stdexcept>

template <typename T> QuadNode<T> split_leaf(const QuadNode<T> &leaf) {
  const auto &s = *leaf.svd_decomp;
  const std::size_t rows = s.u.rows();
  const std::size_t cols = s.v_trans.cols();
  const std::size_t rank = s.sigma.size();

  const std::size_t rtop = rows / 2;
  const std::size_t cleft = cols / 2;

  const std::size_t row_start[2] = {0, rtop};
  const std::size_t row_len[2] = {rtop, rows - rtop};
  const std::size_t col_start[2] = {0, cleft};
  const std::size_t col_len[2] = {cleft, cols - cleft};

  QuadNode<T> node;
  node.is_leaf = false;
  node.view = leaf.view;
  node.children.reserve(4);

  // Kolejność 2*i + j: A11, A12, A21, A22 (jak w compress_impl)
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      SvdDecompMatrices<T> child;
      child.b = rank;
      child.sigma = s.sigma;
      child.u = Matrix2x<T>(row_len[i], rank);
      child.v_trans = Matrix2x<T>(rank, col_len[j]);

      // wiersze U z połowy i
      for (std::size_t r = 0; r < row_len[i]; ++r)
        for (std::size_t k = 0; k < rank; ++k)
          child.u(r, k) = s.u(row_start[i] + r, k);

      // kolumny V^T z połowy j
      for (std::size_t k = 0; k < rank; ++k)
        for (std::size_t c = 0; c < col_len[j]; ++c)
          child.v_trans(k, c) = s.v_trans(k, col_start[j] + c);

      node.children.push_back(
          QuadNode<T>::leaf(leaf.view.submatrix_view(row_start[i], col_start[j],
                                                     row_len[i], col_len[j]),
                            child));
    }
  }
  return node;
}

template <typename T>
QuadNode<T> add(const QuadNode<T> &a, const QuadNode<T> &b, T delta,
                std::size_t rank_limit) {
  if (is_zero(a))
    return b;
  if (is_zero(b))
    return a;

  if (a.is_leaf && b.is_leaf) {
    return QuadNode<T>::leaf(
        a.view, add_leafs(*a.svd_decomp, *b.svd_decomp, delta, rank_limit));
  }

  if (a.is_leaf)
    return add(split_leaf(a), b, delta, rank_limit);
  if (b.is_leaf)
    return add(a, split_leaf(b), delta, rank_limit);

  QuadNode<T> result;
  result.is_leaf = false;
  result.view = a.view;
  result.children.reserve(4);
  for (std::size_t i = 0; i < 4; ++i)
    result.children.push_back(
        add(a.children[i], b.children[i], delta, rank_limit));
  return result;
}

template <typename T>
std::vector<T> mul_vector(const QuadNode<T> &a, std::vector<T> &b, T delta,
                          std::size_t rank_limit) {
  if (a.is_leaf) {
    if (!a.svd_decomp.has_value()) {
      throw std::runtime_error("Leaf without SVD decomposition");
    }

    const auto &svd = *a.svd_decomp;

    const auto rank = svd.sigma.size();
    const auto rows = svd.u.rows();
    const auto cols = svd.v_trans.cols();

    if (rank == 0) {
      return std::vector<T>(rows, T{});
    }

    std::vector<T> temp(rank, T{});

    for (size_t i = 0; i < rank; ++i) {
      for (size_t j = 0; j < cols; ++j) {
        temp[i] += svd.v_trans(i, j) * b[j];
      }

      temp[i] *= svd.sigma[i];
    }

    std::vector<T> result(rows, T{});

    for (size_t i = 0; i < rows; ++i) {
      for (size_t j = 0; j < rank; ++j) {
        result[i] += svd.u(i, j) * temp[j];
      }
    }

    return result;
  }

  const auto mid = b.begin() + b.size() / 2;
  auto X1 = std::vector<T>(b.begin(), mid);
  auto X2 = std::vector<T>(mid, b.end());

  auto Y11 = mutils::compress::mul_vector(a.children[0], X1, delta, rank_limit);
  auto Y12 = mutils::compress::mul_vector(a.children[1], X2, delta, rank_limit);
  auto Y21 = mutils::compress::mul_vector(a.children[2], X1, delta, rank_limit);
  auto Y22 = mutils::compress::mul_vector(a.children[3], X2, delta, rank_limit);

  std::vector<T> result;
  result.reserve(Y11.size() + Y21.size());

  for (size_t i = 0; i < Y11.size(); ++i) {
    result.push_back(Y11[i] + Y12[i]);
  }

  for (size_t i = 0; i < Y21.size(); ++i) {
    result.push_back(Y21[i] + Y22[i]);
  }

  return result;
}

template <typename T>
QuadNode<T> mul_matrix(const QuadNode<T> &a, const QuadNode<T> &b, T delta,
                       std::size_t rank_limit) {
  if (a.is_leaf and b.is_leaf) {
    if (!a.svd_decomp.has_value() and !b.svd_decomp.has_value()) {
      const auto rows = a.view.rows();
      const auto cols = b.view.cols();

      auto zero_matrix = std::make_shared<Matrix2x<T>>(rows, cols);

      SvdDecompMatrices<T> zero_svd;
      zero_svd.b = 0;
      zero_svd.u = Matrix2x<T>(rows, 0);
      zero_svd.v_trans = Matrix2x<T>(0, cols);
      zero_svd.sigma = {};

      auto view = zero_matrix->submatrix_view(0, 0, rows, cols);

      return QuadNode<T>::leaf(view, zero_svd);
    }
    if (a.svd_decomp.has_value() && b.svd_decomp.has_value()) {

      const auto &A = *a.svd_decomp;
      const auto &B = *b.svd_decomp;

      auto S = matrix_mul(A.v_trans, B.u);

      Matrix2x<T> C(A.sigma.size(), B.sigma.size());

      for (size_t i = 0; i < A.sigma.size(); ++i) {
        for (size_t j = 0; j < B.sigma.size(); ++j) {
          C(i, j) = A.sigma[i] * S(i, j) * B.sigma[j];
        }
      }

      auto core_svd = svd(C, rank_limit, delta);

      SvdDecompMatrices<T> result_svd;

      result_svd.u = matrix_mul(A.u, core_svd.u);
      result_svd.v_trans = matrix_mul(core_svd.v_trans, B.v_trans);
      result_svd.sigma = core_svd.sigma;
      result_svd.b = result_svd.sigma.size();

      const auto rows = result_svd.u.rows();
      const auto cols = result_svd.v_trans.cols();

      Matrix2xView<T> result_view(static_cast<T *>(nullptr), cols, 0, 0, rows,
                                  cols);

      return QuadNode<T>::leaf(result_view, result_svd);
    }
  }

  if (!a.is_leaf and !b.is_leaf) {
    // TOP LEFT
    auto A1B1 = mul_matrix(a.children[0], b.children[0], delta, rank_limit);
    auto A2B3 = mul_matrix(a.children[1], b.children[2], delta, rank_limit);
    auto top_left = add(A1B1, A2B3, delta, rank_limit);

    // TOP RIGHT
    auto A1B2 = mul_matrix(a.children[0], b.children[1], delta, rank_limit);
    auto A2B4 = mul_matrix(a.children[1], b.children[3], delta, rank_limit);
    auto top_right = add(A1B2, A2B4, delta, rank_limit);

    // BOTTOM LEFT
    auto A3B1 = mul_matrix(a.children[2], b.children[0], delta, rank_limit);
    auto A4B3 = mul_matrix(a.children[3], b.children[2], delta, rank_limit);
    auto bot_left = add(A3B1, A4B3, delta, rank_limit);

    // BOTTOM RIGHT
    auto A3B2 = mul_matrix(a.children[2], b.children[1], delta, rank_limit);
    auto A4B4 = mul_matrix(a.children[3], b.children[3], delta, rank_limit);
    auto bot_right = add(A3B2, A4B4, delta, rank_limit);

    QuadNode<T> result;
    result.is_leaf = false;
    result.view = a.view;
    result.children.reserve(4);
    result.children.push_back(top_left);
    result.children.push_back(top_right);
    result.children.push_back(bot_left);
    result.children.push_back(bot_right);

    return result;
  }

  if (a.is_leaf and !b.is_leaf) {
    auto a_split = split_leaf(a);

    // TOP LEFT
    auto A1B1 =
        mul_matrix(a_split.children[0], b.children[0], delta, rank_limit);
    auto A2B3 =
        mul_matrix(a_split.children[1], b.children[2], delta, rank_limit);
    auto top_left = add(A1B1, A2B3, delta, rank_limit);

    // TOP RIGHT
    auto A1B2 =
        mul_matrix(a_split.children[0], b.children[1], delta, rank_limit);
    auto A2B4 =
        mul_matrix(a_split.children[1], b.children[3], delta, rank_limit);
    auto top_right = add(A1B2, A2B4, delta, rank_limit);

    // BOTTOM LEFT
    auto A3B1 =
        mul_matrix(a_split.children[2], b.children[0], delta, rank_limit);
    auto A4B3 =
        mul_matrix(a_split.children[3], b.children[2], delta, rank_limit);
    auto bot_left = add(A3B1, A4B3, delta, rank_limit);

    // BOTTOM RIGHT
    auto A3B2 =
        mul_matrix(a_split.children[2], b.children[1], delta, rank_limit);
    auto A4B4 =
        mul_matrix(a_split.children[3], b.children[3], delta, rank_limit);
    auto bot_right = add(A3B2, A4B4, delta, rank_limit);

    QuadNode<T> result;
    result.is_leaf = false;
    result.view = a.view;
    result.children.reserve(4);

    result.children.push_back(top_left);
    result.children.push_back(top_right);
    result.children.push_back(bot_left);
    result.children.push_back(bot_right);

    return result;
  }

  if (!a.is_leaf and b.is_leaf) {
    auto b_split = split_leaf(b);

    // TOP LEFT
    auto A1B1 =
        mul_matrix(a.children[0], b_split.children[0], delta, rank_limit);
    auto A2B3 =
        mul_matrix(a.children[1], b_split.children[2], delta, rank_limit);
    auto top_left = add(A1B1, A2B3, delta, rank_limit);

    // TOP RIGHT
    auto A1B2 =
        mul_matrix(a.children[0], b_split.children[1], delta, rank_limit);
    auto A2B4 =
        mul_matrix(a.children[1], b_split.children[3], delta, rank_limit);
    auto top_right = add(A1B2, A2B4, delta, rank_limit);

    // BOTTOM LEFT
    auto A3B1 =
        mul_matrix(a.children[2], b_split.children[0], delta, rank_limit);
    auto A4B3 =
        mul_matrix(a.children[3], b_split.children[2], delta, rank_limit);
    auto bot_left = add(A3B1, A4B3, delta, rank_limit);

    // BOTTOM RIGHT
    auto A3B2 =
        mul_matrix(a.children[2], b_split.children[1], delta, rank_limit);
    auto A4B4 =
        mul_matrix(a.children[3], b_split.children[3], delta, rank_limit);
    auto bot_right = add(A3B2, A4B4, delta, rank_limit);

    QuadNode<T> result;
    result.is_leaf = false;
    result.view = a.view;
    result.children.reserve(4);

    result.children.push_back(top_left);
    result.children.push_back(top_right);
    result.children.push_back(bot_left);
    result.children.push_back(bot_right);

    return result;
  }
}

template SvdDecompMatrices<float> svd(const Matrix2xView<float> &, std::size_t,
                                      float);
template SvdDecompMatrices<double> svd(const Matrix2xView<double> &,
                                       std::size_t, double);
template SvdDecompMatrices<mfloat> svd(const Matrix2xView<mfloat> &,
                                       std::size_t, mfloat);
template SvdDecompMatrices<mdouble> svd(const Matrix2xView<mdouble> &,
                                        std::size_t, mdouble);
template SvdDecompMatrices<float> svd(const Matrix2x<float> &, std::size_t,
                                      float);
template SvdDecompMatrices<double> svd(const Matrix2x<double> &, std::size_t,
                                       double);
template SvdDecompMatrices<mfloat> svd(const Matrix2x<mfloat> &, std::size_t,
                                       mfloat);
template SvdDecompMatrices<mdouble> svd(const Matrix2x<mdouble> &, std::size_t,
                                        mdouble);

template CompressTree<float> compress(const Matrix2x<float> &, float,
                                      std::size_t);
template CompressTree<double> compress(const Matrix2x<double> &, double,
                                       std::size_t);
template CompressTree<mfloat> compress(const Matrix2x<mfloat> &, mfloat,
                                       std::size_t);
template CompressTree<mdouble> compress(const Matrix2x<mdouble> &, mdouble,
                                        std::size_t);

template Matrix2x<float> decompress(const CompressTree<float> &);
template Matrix2x<double> decompress(const CompressTree<double> &);
template Matrix2x<mfloat> decompress(const CompressTree<mfloat> &);
template Matrix2x<mdouble> decompress(const CompressTree<mdouble> &);

template Matrix2x<double> decompress_node(const QuadNode<double> &);

template double mae_channel<Matrix2x<double>>(const Matrix2x<double> &,
                                              const Matrix2x<double> &);

template SvdDecompMatrices<double> add_leafs(const SvdDecompMatrices<double> &a,
                                             const SvdDecompMatrices<double> &b,
                                             double delta,
                                             std::size_t rank_limit);

template QuadNode<double> add<double>(const QuadNode<double> &,
                                      const QuadNode<double> &, double,
                                      std::size_t);

template std::vector<double> mul_vector(const QuadNode<double> &,
                                        std::vector<double> &, double delta,
                                        std::size_t rank_limit);

template QuadNode<double> mul_matrix(const QuadNode<double> &,
                                     const QuadNode<double> &, double delta,
                                     std::size_t rank_limit);
} // namespace mutils::compress
