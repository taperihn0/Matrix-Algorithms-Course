#pragma once

#include "compress.hpp"
#include "lab1/src/matrix.hpp"
#include "picture.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

static int g_failures = 0;

static void check(bool ok, const char *expr, int line) {
  if (!ok) {
    ++g_failures;
    std::cerr << "FAILED (line " << line << "): " << expr << '\n';
  }
}

static void check_le(double value, double limit, const std::string &what,
                     int line) {
  if (!(value <= limit)) {
    ++g_failures;
    std::cerr << "FAILED (line " << line << "): " << what << ": " << value
              << " > " << limit << '\n';
  }
}

#define CHECK(cond) check((cond), #cond, __LINE__)
#define CHECK_LE(value, limit, what)                                           \
  check_le((value), (limit), (what), __LINE__)

using Matd = Matrix2x<double>;

// the picture channels: 8 bit values in [0, 255].
using ChannelPicture = Matrix2x<std::uint8_t>;

#ifndef LAB3_SVD_TEST_DATA_FILE
#define LAB3_SVD_TEST_DATA_FILE "tests/data/svd_cases.txt"
#endif

#ifndef LAB3_PICTURE_ASSET_FILE
#define LAB3_PICTURE_ASSET_FILE "assets/lena_512.bmp"
#endif

// the reference pictures used by the compression tests, small enough to keep
// the svd cost in a debug build reasonable.
#ifndef LAB3_COMPRESS_PICTURE_FILE
#define LAB3_COMPRESS_PICTURE_FILE "assets/lena_51.bmp"
#endif

#ifndef LAB3_COMPRESS_PICTURE_FILE_102
#define LAB3_COMPRESS_PICTURE_FILE_102 "assets/lena_102.bmp"
#endif

// tolerance of the singular values, relative to their magnitude.
constexpr double kSigmaTol = 1e-9;
// entries of u and v_trans are unit vectors, so absolute.
constexpr double kVectorTol = 1e-7;
constexpr double kOrthonormalTol = 1e-8;
// relative to the channel range, so |a| <= 255.
constexpr double kReconstructionTol = 1e-8;

struct SvdCase {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t max_rank = 0;
  std::size_t rank = 0;
  double delta = 0.0;
  // frobenius norm of the components the reference factorization dropped.
  double reconstruction_tail = 0.0;
  std::vector<std::uint8_t> values;
  std::vector<double> sigma;
  std::vector<double> u;
  std::vector<double> v_trans;
};

// Reads tests/data/svd_cases.txt, written by tools/generate_svd_tests.py:
// rows cols max_rank delta reconstruction_tail, A row-major (integers in
// [0, 255]), rank, the singular values, U row-major and V^T row-major,
// repeating.
static std::vector<SvdCase> load_svd_cases() {
  std::vector<SvdCase> cases;
  std::ifstream in(LAB3_SVD_TEST_DATA_FILE);

  if (!in) {
    ++g_failures;
    std::cerr << "FAILED: cannot open svd test data " << LAB3_SVD_TEST_DATA_FILE
              << '\n';
    return cases;
  }

  while (true) {
    SvdCase test_case;

    if (!(in >> test_case.rows)) {
      break;
    }

    in >> test_case.cols >> test_case.max_rank >> test_case.delta >>
        test_case.reconstruction_tail;

    const std::size_t count = test_case.rows * test_case.cols;

    test_case.values.resize(count);

    // read through int: operator>> on uint8_t would read characters.
    for (std::uint8_t &value : test_case.values) {
      int raw = 0;
      in >> raw;

      if (!in || raw < 0 || raw > 255) {
        ++g_failures;
        std::cerr << "FAILED: invalid svd test data " << LAB3_SVD_TEST_DATA_FILE
                  << '\n';
        return {};
      }

      value = static_cast<std::uint8_t>(raw);
    }

    in >> test_case.rank;

    test_case.sigma.resize(test_case.rank);
    test_case.u.resize(test_case.rows * test_case.rank);
    test_case.v_trans.resize(test_case.rank * test_case.cols);

    for (double &value : test_case.sigma) {
      in >> value;
    }
    for (double &value : test_case.u) {
      in >> value;
    }
    for (double &value : test_case.v_trans) {
      in >> value;
    }

    if (!in) {
      ++g_failures;
      std::cerr << "FAILED: truncated svd test data " << LAB3_SVD_TEST_DATA_FILE
                << '\n';
      return {};
    }

    cases.push_back(std::move(test_case));
  }

  if (!in.eof() || cases.empty()) {
    ++g_failures;
    std::cerr << "FAILED: invalid svd test data " << LAB3_SVD_TEST_DATA_FILE
              << '\n';
    return {};
  }

  return cases;
}

static Matd to_matrix(const std::vector<double> &values, std::size_t rows,
                      std::size_t cols) {
  Matd m(rows, cols);

  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      m(i, j) = values[i * cols + j];
    }
  }

  return m;
}

static double max_abs_diff(const Matd &got, const Matd &expected) {
  double max_error = 0.0;

  for (std::size_t i = 0; i < got.rows(); ++i) {
    for (std::size_t j = 0; j < got.cols(); ++j) {
      max_error = std::max(max_error, std::abs(got(i, j) - expected(i, j)));
    }
  }

  return max_error;
}

static double max_abs_diff(const std::vector<double> &got,
                           const std::vector<double> &expected) {
  double max_error = 0.0;

  for (std::size_t i = 0; i < got.size(); ++i) {
    max_error = std::max(max_error, std::abs(got[i] - expected[i]));
  }

  return max_error;
}

// A singular triplet (sigma, u, v) is only defined up to the sign of u and v,
// so flip every component the same way numpy did when writing the fixture.
static void canonicalize_signs(Matd &u, Matd &v_trans) {
  for (std::size_t k = 0; k < u.cols(); ++k) {
    std::size_t pivot = 0;

    for (std::size_t i = 1; i < u.rows(); ++i) {
      if (std::abs(u(i, k)) > std::abs(u(pivot, k))) {
        pivot = i;
      }
    }

    if (u(pivot, k) >= 0.0) {
      continue;
    }

    for (std::size_t i = 0; i < u.rows(); ++i) {
      u(i, k) = -u(i, k);
    }
    for (std::size_t j = 0; j < v_trans.cols(); ++j) {
      v_trans(k, j) = -v_trans(k, j);
    }
  }
}

static void test_svd_cases() {
  for (const auto &test_case : load_svd_cases()) {
    const std::string what = "svd " + std::to_string(test_case.rows) + "x" +
                             std::to_string(test_case.cols);

    // the fixture is a picture: store the channels exactly as loaded from a
    // file, then widen them, because 8 bit arithmetic overflows.
    ChannelPicture pixels(test_case.rows, test_case.cols);

    for (std::size_t i = 0; i < test_case.rows; ++i) {
      for (std::size_t j = 0; j < test_case.cols; ++j) {
        pixels(i, j) = test_case.values[i * test_case.cols + j];
      }
    }

    Matd a(test_case.rows, test_case.cols);

    for (std::size_t i = 0; i < test_case.rows; ++i) {
      for (std::size_t j = 0; j < test_case.cols; ++j) {
        a(i, j) = static_cast<double>(pixels(i, j));
      }
    }

    const auto got =
        mutils::compress::svd(a, test_case.max_rank, test_case.delta);

    CHECK(got.sigma.size() == test_case.rank);

    if (got.sigma.size() != test_case.rank) {
      continue;
    }

    CHECK(got.u.rows() == test_case.rows);
    CHECK(got.u.cols() == got.sigma.size());
    CHECK(got.v_trans.rows() == got.sigma.size());
    CHECK(got.v_trans.cols() == test_case.cols);

    const double sigma_limit =
        kSigmaTol *
        (1.0 + (test_case.sigma.empty() ? 0.0 : test_case.sigma[0]));
    const double sigma_error = max_abs_diff(got.sigma, test_case.sigma);

    auto u = got.u;
    auto v_trans = got.v_trans;
    canonicalize_signs(u, v_trans);

    const double u_error = max_abs_diff(
        u, to_matrix(test_case.u, test_case.rows, got.sigma.size()));
    const double v_error =
        max_abs_diff(v_trans, to_matrix(test_case.v_trans, got.sigma.size(),
                                        test_case.cols));

    // our own factors have to be orthonormal as well
    double orth_error = 0.0;

    for (std::size_t p = 0; p < got.sigma.size(); ++p) {
      for (std::size_t q = 0; q < got.sigma.size(); ++q) {
        const double want = p == q ? 1.0 : 0.0;

        double u_dot = 0.0;
        for (std::size_t i = 0; i < test_case.rows; ++i) {
          u_dot += u(i, p) * u(i, q);
        }
        orth_error = std::max(orth_error, std::abs(u_dot - want));

        double v_dot = 0.0;
        for (std::size_t j = 0; j < test_case.cols; ++j) {
          v_dot += v_trans(p, j) * v_trans(q, j);
        }
        orth_error = std::max(orth_error, std::abs(v_dot - want));
      }
    }

    Matd reconstruction(test_case.rows, test_case.cols);

    for (std::size_t i = 0; i < test_case.rows; ++i) {
      for (std::size_t j = 0; j < test_case.cols; ++j) {
        double sum = 0.0;

        for (std::size_t k = 0; k < got.sigma.size(); ++k) {
          sum += got.sigma[k] * got.u(i, k) * got.v_trans(k, j);
        }

        reconstruction(i, j) = sum;
      }
    }

    const double reconstruction_error = max_abs_diff(reconstruction, a);

    std::cout << "[TESTS] " << what << " rank=" << test_case.rank
              << " sigma_err=" << sigma_error << " u_err=" << u_error
              << " v_err=" << v_error << " orth_err=" << orth_error
              << " recon_err=" << reconstruction_error << '\n';

    CHECK_LE(sigma_error, sigma_limit, what + " sigma");
    CHECK_LE(u_error, kVectorTol, what + " u");
    CHECK_LE(v_error, kVectorTol, what + " v_trans");
    CHECK_LE(orth_error, kOrthonormalTol, what + " orthonormality");
    CHECK_LE(reconstruction_error,
             test_case.reconstruction_tail + kReconstructionTol * (1.0 + 255.0),
             what + " reconstruction");
  }
}

// compress tests.
struct CompressStats {
  std::size_t leaves = 0;
  std::size_t covered = 0;
  double max_error = 0.0;
};

// error of the rank k approximation of a leaf's own entries.
static double leaf_reconstruction_error(
    const mutils::compress::SvdDecompMatrices<double> &decomp,
    const Matrix2xView<double> &view) {
  double max_error = 0.0;

  for (std::size_t i = 0; i < view.rows(); ++i) {
    for (std::size_t j = 0; j < view.cols(); ++j) {
      double sum = 0.0;

      for (std::size_t k = 0; k < decomp.sigma.size(); ++k) {
        sum += decomp.sigma[k] * decomp.u(i, k) * decomp.v_trans(k, j);
      }

      max_error = std::max(max_error, std::abs(sum - view(i, j)));
    }
  }

  return max_error;
}

// walks the tree together with the block each node is supposed to cover.
static void check_compress_node(const mutils::compress::QuadNode<double> &node,
                                const Matd &m, std::size_t row, std::size_t col,
                                std::size_t rows, std::size_t cols,
                                std::size_t rank_limit, CompressStats &stats) {
  CHECK(node.view.rows() == rows);
  CHECK(node.view.cols() == cols);

  // every node has to see its own block of the source matrix.
  double view_error = 0.0;

  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const double diff = node.view(i, j) - m(row + i, col + j);
      view_error = std::max(view_error, std::abs(diff));
    }
  }

  CHECK_LE(view_error, 0.0, "compress node view");

  if (node.is_leaf) {
    ++stats.leaves;
    stats.covered += rows * cols;

    CHECK(node.children.empty());
    CHECK(node.svd_decomp.has_value());

    if (!node.svd_decomp) {
      return;
    }

    const auto &decomp = *node.svd_decomp;

    CHECK(decomp.sigma.size() <= rank_limit);
    CHECK(decomp.b == decomp.sigma.size());
    CHECK(decomp.u.rows() == rows);
    CHECK(decomp.u.cols() == decomp.sigma.size());
    CHECK(decomp.v_trans.rows() == decomp.sigma.size());
    CHECK(decomp.v_trans.cols() == cols);

    for (const double sigma : decomp.sigma) {
      CHECK(sigma > 0.0);
    }

    stats.max_error =
        std::max(stats.max_error, leaf_reconstruction_error(decomp, node.view));
    return;
  }

  CHECK(!node.svd_decomp.has_value());
  CHECK(node.children.size() == 4);

  if (node.children.size() != 4) {
    return;
  }

  const auto rows_top = rows / 2;
  const auto cols_left = cols / 2;

  check_compress_node(node.children[0], m, row, col, rows_top, cols_left,
                      rank_limit, stats);
  check_compress_node(node.children[1], m, row, col + cols_left, rows_top,
                      cols - cols_left, rank_limit, stats);
  check_compress_node(node.children[2], m, row + rows_top, col, rows - rows_top,
                      cols_left, rank_limit, stats);
  check_compress_node(node.children[3], m, row + rows_top, col + cols_left,
                      rows - rows_top, cols - cols_left, rank_limit, stats);
}

// the tree keeps the matrix it was built from and its root covers all of it.
static void test_compress_root_view() {
  const Matd m{{4, 7, 1, 9}, {2, 5, 8, 3}, {6, 1, 4, 8}, {3, 9, 2, 5}};
  const auto tree = mutils::compress::compress(m, 1.0, 2);

  CHECK(&tree.compressed.get() == &m);
  CHECK(tree.root.view.rows() == m.rows());
  CHECK(tree.root.view.cols() == m.cols());

  double max_error = 0.0;

  for (std::size_t i = 0; i < m.rows(); ++i) {
    for (std::size_t j = 0; j < m.cols(); ++j) {
      max_error = std::max(max_error, std::abs(tree.root.view(i, j) - m(i, j)));
    }
  }

  CHECK_LE(max_error, 0.0, "compress root view");
}

// every leaf holds a decomposition within the rank limit and approximates its
// own block within the dropped singular values, which are all below delta.
static void test_compress_leaves() {
  const Matd m{{158, 247, 122, 132, 9, 169, 230, 19},
               {199, 202, 207, 95, 24, 6, 85, 44},
               {153, 81, 100, 243, 203, 212, 47, 14},
               {233, 88, 52, 180, 7, 130, 89, 34},
               {53, 120, 124, 175, 127, 153, 164, 179},
               {113, 13, 21, 200, 233, 84, 254, 147},
               {142, 56, 74, 230, 82, 200, 22, 48},
               {107, 187, 146, 16, 12, 247, 188, 139}};
  constexpr double delta = 1e-6;
  constexpr std::size_t rank_limit = 2;
  const auto tree = mutils::compress::compress(m, delta, rank_limit);

  CompressStats stats;

  check_compress_node(tree.root, m, 0, 0, m.rows(), m.cols(), rank_limit,
                      stats);

  std::cout << "[TESTS] compress 8x8 leaves=" << stats.leaves
            << " covered=" << stats.covered << " leaf_err=" << stats.max_error
            << '\n';

  CHECK(stats.leaves > 0);
  // splitting may not drop or duplicate entries.
  CHECK(stats.covered == m.rows() * m.cols());
  CHECK_LE(stats.max_error, delta * std::sqrt(static_cast<double>(rank_limit)),
           "compress leaf reconstruction");
}

// a block whose singular values all sit below delta is a leaf of rank 0.
static void test_compress_insignificant_block() {
  const Matd m{{0, 0}, {0, 0}};
  const auto tree = mutils::compress::compress(m, 1e-3, 2);

  CHECK(tree.root.is_leaf);
  CHECK(tree.root.children.empty());
  CHECK(tree.root.svd_decomp.has_value());

  if (tree.root.svd_decomp) {
    CHECK(tree.root.svd_decomp->sigma.empty());
    CHECK(tree.root.svd_decomp->b == 0);
  }
}

// a rank one block below the rank limit is a single leaf, without splitting.
static void test_compress_low_rank_block() {
  const Matd m{{1, 2, 3}, {1, 2, 3}, {1, 2, 3}, {1, 2, 3}};
  const auto tree = mutils::compress::compress(m, 1e-9, 2);

  CHECK(tree.root.is_leaf);
  CHECK(tree.root.children.empty());
  CHECK(tree.root.svd_decomp.has_value());

  if (tree.root.svd_decomp) {
    CHECK(tree.root.svd_decomp->sigma.size() == 1);
    CHECK(tree.root.svd_decomp->b == 1);
  }
}

static void test_compress_singleton_rank_one() {
  const Matd m{{7.0}};
  const auto tree = mutils::compress::compress(m, 0.5, 1);

  CHECK(tree.root.is_leaf);
  CHECK(tree.root.children.empty());

  const auto reconstructed = mutils::compress::decompress(tree);
  CHECK(reconstructed.rows() == 1);
  CHECK(reconstructed.cols() == 1);
  CHECK_LE(std::abs(reconstructed(0, 0) - 7.0), 1e-8,
           "compress singleton reconstruction");
}

static void test_compress_zero_rank() {
  const Matd m{{7.0, 3.0}, {2.0, 5.0}};
  const auto tree = mutils::compress::compress(m, 0.0, 0);

  CHECK(tree.root.is_leaf);

  const auto reconstructed = mutils::compress::decompress(tree);
  CHECK(reconstructed.rows() == m.rows());
  CHECK(reconstructed.cols() == m.cols());

  for (std::size_t i = 0; i < reconstructed.rows(); ++i) {
    for (std::size_t j = 0; j < reconstructed.cols(); ++j) {
      CHECK(reconstructed(i, j) == 0.0);
    }
  }
}

// writes a 24 bit bottom up bmp where every pixel has the given color.
static void write_solid_bmp(const std::filesystem::path &path,
                            std::size_t width, std::size_t height,
                            std::uint8_t red, std::uint8_t green,
                            std::uint8_t blue) {
  constexpr std::size_t bytes_pp = 3;
  constexpr std::size_t header_size = 54;

  // bmp rows are padded to a multiple of 4 bytes.
  const std::size_t stride = ((width * bytes_pp + 3) / 4) * 4;
  const std::size_t pixel_bytes = stride * height;

  std::vector<std::uint8_t> bytes(header_size + pixel_bytes, 0);

  const auto put_u32 = [&bytes](std::size_t at, std::uint32_t value) {
    for (std::size_t i = 0; i < 4; ++i) {
      bytes[at + i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFF);
    }
  };

  bytes[0] = 'B';
  bytes[1] = 'M';
  put_u32(2, static_cast<std::uint32_t>(bytes.size()));
  put_u32(10, header_size); // pixel data offset
  put_u32(14, 40);          // info header size
  put_u32(18, static_cast<std::uint32_t>(width));
  put_u32(22, static_cast<std::uint32_t>(height));
  bytes[26] = 1;  // color planes
  bytes[28] = 24; // bits per pixel
  put_u32(34, static_cast<std::uint32_t>(pixel_bytes));

  for (std::size_t row = 0; row < height; ++row) {
    for (std::size_t x = 0; x < width; ++x) {
      auto *pixel = &bytes[header_size + row * stride + x * bytes_pp];

      // bmp stores the channels in bgr order.
      pixel[0] = blue;
      pixel[1] = green;
      pixel[2] = red;
    }
  }

  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char *>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  file.close();

  CHECK(static_cast<bool>(file));
}

// a solid color bmp becomes three constant channels.
static void test_picture_solid_color() {
  // not a multiple of 4, so the rows of the file are padded.
  constexpr std::size_t width = 3;
  constexpr std::size_t height = 2;
  constexpr std::uint8_t red = 17;
  constexpr std::uint8_t green = 200;
  constexpr std::uint8_t blue = 250;

  const auto path =
      std::filesystem::temp_directory_path() / "lab3_solid_color.bmp";

  write_solid_bmp(path, width, height, red, green, blue);

  try {
    const auto channels = pic::RGBChannels<double>::load(path);
    std::filesystem::remove(path);

    const auto &r = channels.red;
    const auto &g = channels.green;
    const auto &b = channels.blue;

    CHECK(r.rows() == height);
    CHECK(r.cols() == width);
    CHECK(g.rows() == height);
    CHECK(g.cols() == width);
    CHECK(b.rows() == height);
    CHECK(b.cols() == width);

    double max_error = 0.0;

    for (std::size_t i = 0; i < height; ++i) {
      for (std::size_t j = 0; j < width; ++j) {
        max_error = std::max(max_error, std::abs(r(i, j) - red));
        max_error = std::max(max_error, std::abs(g(i, j) - green));
        max_error = std::max(max_error, std::abs(b(i, j) - blue));
      }
    }

    std::cout << "[TESTS] picture " << width << 'x' << height
              << " solid bmp err=" << max_error << '\n';

    CHECK_LE(max_error, 0.0, "picture solid color");
  } catch (const std::exception &e) {
    std::filesystem::remove(path);
    ++g_failures;
    std::cerr << "FAILED: picture solid color: " << e.what() << '\n';
  }
}

// the reference picture keeps its size and every channel stays in the 8 bit
// value range.
static void test_picture_asset_channels() {
  const std::filesystem::path path = LAB3_PICTURE_ASSET_FILE;

  if (!std::filesystem::exists(path)) {
    std::cout << "[TESTS] picture asset missing, skipped: " << path << '\n';
    return;
  }

  constexpr std::size_t size = 512;

  try {
    const auto channels = pic::RGBChannels<double>::load(path);

    double min_value = std::numeric_limits<double>::max();
    double max_value = std::numeric_limits<double>::lowest();

    const auto scan = [&](const auto &mat) {
      CHECK(mat.rows() == size);
      CHECK(mat.cols() == size);

      for (std::size_t i = 0; i < mat.rows(); ++i) {
        for (std::size_t j = 0; j < mat.cols(); ++j) {
          min_value = std::min(min_value, mat(i, j));
          max_value = std::max(max_value, mat(i, j));
        }
      }
    };

    scan(channels.red);
    scan(channels.green);
    scan(channels.blue);

    std::cout << "[TESTS] picture asset " << LAB3_PICTURE_ASSET_FILE
              << " min=" << min_value << " max=" << max_value << '\n';

    CHECK(min_value >= 0.0);
    CHECK(max_value <= 255.0);
  } catch (const std::exception &e) {
    ++g_failures;
    std::cerr << "FAILED: picture asset " << LAB3_PICTURE_ASSET_FILE << ": "
              << e.what() << '\n';
  }
}

// sums the rank truncated blocks of a compression tree back into a picture.
static void reconstruct_node(const mutils::compress::QuadNode<double> &node,
                             Matrix2x<double> &out, std::size_t row,
                             std::size_t col, CompressStats &stats) {
  if (node.is_leaf) {
    ++stats.leaves;
    stats.covered += node.view.rows() * node.view.cols();

    if (!node.svd_decomp) {
      return;
    }

    const auto &decomp = *node.svd_decomp;

    for (std::size_t i = 0; i < node.view.rows(); ++i) {
      for (std::size_t j = 0; j < node.view.cols(); ++j) {
        double sum = 0.0;

        for (std::size_t k = 0; k < decomp.sigma.size(); ++k) {
          sum += decomp.sigma[k] * decomp.u(i, k) * decomp.v_trans(k, j);
        }

        out(row + i, col + j) = sum;
      }
    }

    return;
  }

  CHECK(node.children.size() == 4);

  if (node.children.size() != 4) {
    return;
  }

  const auto rows_top = node.children[0].view.rows();
  const auto cols_left = node.children[0].view.cols();

  reconstruct_node(node.children[0], out, row, col, stats);
  reconstruct_node(node.children[1], out, row, col + cols_left, stats);
  reconstruct_node(node.children[2], out, row + rows_top, col, stats);
  reconstruct_node(node.children[3], out, row + rows_top, col + cols_left,
                   stats);
}

// compresses the reference picture channel by channel and rounds the result
// back to 8 bit integers: the values have to stay in [0, 255] and the error
// has to be below the singular values the compression dropped.
static void test_compress_picture(const std::filesystem::path &path) {

  if (!std::filesystem::exists(path)) {
    std::cout << "[TESTS] picture asset missing, skipped: " << path << '\n';
    return;
  }

  constexpr double delta = 1.0;
  constexpr std::size_t rank_limit = 8;
  // a leaf only keeps the singular values above delta, and at most
  // rank_limit of them, so the dropped part is bounded by delta *
  // sqrt(rank_limit). rounding to an integer adds half a unit.
  const double error_limit =
      delta * std::sqrt(static_cast<double>(rank_limit)) + 0.5;

  try {
    const auto channels = pic::RGBChannels<double>::load(path);

    const auto compress_channel = [&](const auto &channel, const char *name) {
      const auto tree = mutils::compress::compress(channel, delta, rank_limit);

      Matrix2x<double> reconstructed(channel.rows(), channel.cols());
      CompressStats stats;

      reconstruct_node(tree.root, reconstructed, 0, 0, stats);

      ChannelPicture quantized(channel.rows(), channel.cols());
      long long outside = 0;
      double min_value = std::numeric_limits<double>::max();
      double max_value = std::numeric_limits<double>::lowest();
      double max_error = 0.0;

      for (std::size_t i = 0; i < channel.rows(); ++i) {
        for (std::size_t j = 0; j < channel.cols(); ++j) {
          const double value = reconstructed(i, j);

          min_value = std::min(min_value, value);
          max_value = std::max(max_value, value);

          // the compressed picture is stored as 8 bit integers.
          auto rounded = std::llround(value);

          if (rounded < 0 || rounded > 255) {
            ++outside;
          }

          rounded = std::clamp<long long>(rounded, 0, 255);
          quantized(i, j) = static_cast<std::uint8_t>(rounded);

          const auto original =
              static_cast<long long>(std::llround(channel(i, j)));
          const double diff = static_cast<double>(rounded - original);

          max_error = std::max(max_error, std::abs(diff));
        }
      }

      std::cout << "[TESTS] compress picture " << path.filename().string()
                << ' ' << name << ' ' << channel.rows() << 'x' << channel.cols()
                << " leaves=" << stats.leaves << " err=" << max_error
                << " outside=" << outside << " range=[" << min_value << ", "
                << max_value << "]\n";

      CHECK(stats.leaves > 0);
      // the leaves have to cover every pixel exactly once.
      CHECK(stats.covered == channel.rows() * channel.cols());
      CHECK_LE(max_error, error_limit, "compress picture round trip");
      // even before rounding the reconstruction may only leave the valid
      // integer range by the dropped part of the decomposition.
      CHECK(min_value >= -error_limit);
      CHECK(max_value <= 255.0 + error_limit);
    };

    compress_channel(channels.red, "red");
    compress_channel(channels.green, "green");
    compress_channel(channels.blue, "blue");
  } catch (const std::exception &e) {
    ++g_failures;
    std::cerr << "FAILED: compress picture: " << e.what() << '\n';
  }
}

inline int run_tests() {
  test_svd_cases();
  test_compress_root_view();
  test_compress_leaves();
  test_compress_insignificant_block();
  test_compress_low_rank_block();
  test_compress_singleton_rank_one();
  test_compress_zero_rank();
  test_picture_solid_color();
  test_picture_asset_channels();
  test_compress_picture(LAB3_COMPRESS_PICTURE_FILE);
  test_compress_picture(LAB3_COMPRESS_PICTURE_FILE_102);
  return g_failures;
}

// Runs the tests at startup and reports the result.
const inline bool tests_status = []() {
  const bool passed = run_tests() == 0;

  if (!passed) {
    std::cout << "[TESTS] Tests failed" << std::endl;
    assert(false);
  } else {
    std::cout << "[TESTS] Tests passed" << std::endl;
  }

  return passed;
}();
