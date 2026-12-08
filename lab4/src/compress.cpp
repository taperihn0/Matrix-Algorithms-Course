#include "compress.hpp"
#include "vector.hpp"

#include <cstddef>
#include <cstdint>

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

template double mae_channel<Matrix2x<double>>(const Matrix2x<double> &,
                                              const Matrix2x<double> &);

} // namespace mutils::compress
