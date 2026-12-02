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

// template <typename T>
// SvdDecompMatrices<T> svd(const Matrix2xView<T> &m, std::size_t b, T delta) {
//   const auto cols = m.cols();
//   const auto rows = m.rows();

//   auto res = SvdDecompMatrices<T>();

//   if (rows == 0 || cols == 0 || b == 0) {
//     return res;
//   }

//   else if (delta < 0) {
//     throw std::runtime_error("Delta argument have to be non-negative");
//   }

//   auto r = Matrix2x<T>(m);

//   std::vector<Vector<T>> vs;
//   std::vector<Vector<T>> us;
//   std::vector<T> sigmas;

//   vs.reserve(b);
//   us.reserve(b);
//   sigmas.reserve(b);

//   static constexpr auto Epsilon = 1e-8;
//   static constexpr auto IterationLimit = 512;

//   while (sigmas.size() < b) {
//     auto v = mgs(Vector<T>::random(cols), vs);
//     const auto r_trans = r.transpose();

//     for (auto iter = 0uz; iter < IterationLimit; ++iter) {
//       auto w = r * v;
//       auto z = mgs(r_trans * w, vs);

//       const auto z_norm = z.norm();

//       if (z_norm <= Epsilon) {
//         v = Vector<T>::zeros(cols);
//         break;
//       }

//       const auto v_next = z / z_norm;
//       const auto diff = (v_next - v).norm();

//       v = v_next;

//       if (diff <= Epsilon) {
//         break;
//       }
//     }

//     const auto w = r * v;
//     const auto sigma = w.norm();

//     if (sigma <= delta) {
//       break;
//     }

//     us.push_back(w / sigma);
//     vs.push_back(v);
//     sigmas.push_back(sigma);

//     r = r - us.back().outer(vs.back()) * sigma;
//   }

//   const auto rank = sigmas.size();

//   res.b = rank;
//   res.u = Matrix2x<T>(rows, rank);
//   res.v_trans = Matrix2x<T>(rank, cols);
//   res.sigma = std::move(sigmas);

//   for (auto k = 0uz; k < rank; ++k) {
//     for (auto i = 0uz; i < rows; ++i) {
//       res.u(i, k) = us[k][i];
//     }

//     for (auto j = 0uz; j < cols; ++j) {
//       res.v_trans(k, j) = vs[k][j];
//     }
//   }

//   return res;
// }

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

template <typename T>
SvdDecompMatrices<T> svd(const Matrix2xView<T> &m, std::size_t b, T delta) {
  const auto cols = m.cols();
  const auto rows = m.rows();

  SvdDecompMatrices<T> res;

  if (rows == 0 || cols == 0 || b == 0) {
    return res;
  }

  if (delta < 0) {
    throw std::runtime_error("Delta argument has to be non-negative");
  }

  b = std::min(b, std::min(rows, cols));

  auto r = Matrix2x<T>(m);

  // Przechowujemy również transpozycję macierzy.
  // Dzięki temu oba mnożenia macierz-wektor są bardziej cache-friendly.
  auto r_trans = Matrix2x<T>(cols, rows);

#pragma omp parallel for schedule(static) if (rows * cols >= 65536)
  for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(rows); ++i) {

    for (std::size_t j = 0; j < cols; ++j) {
      r_trans(j, i) = r(i, j);
    }
  }

  std::vector<Vector<T>> vs;
  std::vector<Vector<T>> us;
  std::vector<T> sigmas;

  vs.reserve(b);
  us.reserve(b);
  sigmas.reserve(b);

  static constexpr T Epsilon = static_cast<T>(1e-8);
  static constexpr std::size_t IterationLimit = 512;

  // Równoległe mnożenie macierzy przez wektor.
  auto mat_vec = [](const Matrix2x<T> &a, const Vector<T> &x) {
    auto y = Vector<T>::zeros(a.rows());

#pragma omp parallel for schedule(static) if (a.rows() * a.cols() >= 65536)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(a.rows()); ++i) {

      T sum = T{};

      for (std::size_t j = 0; j < a.cols(); ++j) {
        sum += a(i, j) * x[j];
      }

      y[i] = sum;
    }

    return y;
  };

  while (sigmas.size() < b) {
    auto v = mgs(Vector<T>::random(cols), vs);

    for (std::size_t iter = 0; iter < IterationLimit; ++iter) {
      auto w = mat_vec(r, v);
      auto z = mgs(mat_vec(r_trans, w), vs);

      const auto z_norm = z.norm();

      if (z_norm <= Epsilon) {
        v = Vector<T>::zeros(cols);
        break;
      }

      auto v_next = Vector<T>::zeros(cols);
      T diff_sq = T{};

#pragma omp parallel for schedule(static)                                      \
    reduction(+ : diff_sq) if (cols >= 65536)
      for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(cols); ++j) {

        const T value = z[j] / z_norm;
        v_next[j] = value;

        const T diff = value - v[j];
        diff_sq += diff * diff;
      }

      const T diff = std::sqrt(diff_sq);

      v = std::move(v_next);

      if (diff <= Epsilon) {
        break;
      }
    }

    auto w = mat_vec(r, v);
    const T sigma = w.norm();

    if (sigma <= delta) {
      break;
    }

    auto u = Vector<T>::zeros(rows);

#pragma omp parallel for schedule(static) if (rows >= 65536)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(rows); ++i) {
      u[i] = w[i] / sigma;
    }

    us.push_back(std::move(u));
    vs.push_back(std::move(v));
    sigmas.push_back(sigma);

    // Deflacja bez tworzenia outer product i dodatkowych macierzy.
    const auto &u_last = us.back();
    const auto &v_last = vs.back();

#pragma omp parallel for schedule(static) if (rows * cols >= 65536)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(rows); ++i) {

      for (std::size_t j = 0; j < cols; ++j) {
        r(i, j) -= sigma * u_last[i] * v_last[j];
      }
    }

// Aktualizacja transpozycji.
#pragma omp parallel for schedule(static) if (rows * cols >= 65536)
    for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(cols); ++j) {

      for (std::size_t i = 0; i < rows; ++i) {
        r_trans(j, i) -= sigma * u_last[i] * v_last[j];
      }
    }
  }

  const auto rank = sigmas.size();

  res.b = rank;
  res.u = Matrix2x<T>(rows, rank);
  res.v_trans = Matrix2x<T>(rank, cols);
  res.sigma = std::move(sigmas);

  for (std::size_t k = 0; k < rank; ++k) {
    for (std::size_t i = 0; i < rows; ++i) {
      res.u(i, k) = us[k][i];
    }

    for (std::size_t j = 0; j < cols; ++j) {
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

  if (factorize.sigma.size() < rank_limit) {
    node = QuadNode<T>::leaf(m, factorize);
    return;
  }

  const auto rows = m.rows();
  const auto cols = m.cols();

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

} // namespace mutils::compress
