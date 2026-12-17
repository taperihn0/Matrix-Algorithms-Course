#include "compress.hpp"
#include "drawer.hpp"
#include "lattice.hpp"
#include "picture.hpp"
#include "lab1/src/matrix.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Matd = Matrix2x<double>;

namespace {

constexpr double Delta = 4.0;
constexpr std::size_t RankLimit = 2;

std::vector<double> dense_matvec(const Matd &a, const std::vector<double> &x) {
  std::vector<double> y(a.rows(), 0.0);

  for (std::size_t i = 0; i < a.rows(); ++i) {
    for (std::size_t j = 0; j < a.cols(); ++j) {
      y[i] += a(i, j) * x[j];
    }
  }

  return y;
}

double matvec_error_sq(const Matd &a,
                       const mutils::compress::QuadNode<double> &root,
                       const std::vector<double> &x) {
  const auto y_dense = dense_matvec(a, x);
  auto x_copy = x;
  const auto y_comp =
      mutils::compress::mul_vector(root, x_copy, Delta, RankLimit);

  double sum = 0.0;
  for (std::size_t i = 0; i < y_dense.size(); ++i) {
    const double diff = y_dense[i] - y_comp[i];
    sum += diff * diff;
  }

  return sum;
}

double decompressed_error_sq(
    const Matd &a, const mutils::compress::QuadNode<double> &root,
    const std::vector<double> &x) {
  const auto y_dense = dense_matvec(a, x);
  const auto reconstructed = mutils::compress::decompress_node(root);
  const auto y_hat = dense_matvec(reconstructed, x);

  double sum = 0.0;
  for (std::size_t i = 0; i < y_dense.size(); ++i) {
    const double diff = y_dense[i] - y_hat[i];
    sum += diff * diff;
  }

  return sum;
}

double matmat_action_error_sq(
    const Matd &a, const mutils::compress::QuadNode<double> &root,
    const std::vector<double> &x) {
  const auto ax = dense_matvec(a, x);
  const auto aax = dense_matvec(a, ax);

  const auto product =
      mutils::compress::mul_matrix(root, root, Delta, RankLimit);
  auto x_copy = x;
  const auto hax =
      mutils::compress::mul_vector(product, x_copy, Delta, RankLimit);

  double sum = 0.0;
  for (std::size_t i = 0; i < aax.size(); ++i) {
    const double diff = aax[i] - hax[i];
    sum += diff * diff;
  }

  return sum;
}

double measure_call_ms(const std::function<void()> &fn, int trials) {
  constexpr double TargetSeconds = 0.15;

  // Pilot measurement to choose the repetition count.
  auto start = std::chrono::steady_clock::now();
  fn();
  auto stop = std::chrono::steady_clock::now();
  const double pilot_s = std::chrono::duration<double>(stop - start).count();

  int reps = 1;
  int measured_trials = 1;
  if (pilot_s < 0.05) {
    reps = static_cast<int>(
        std::clamp(TargetSeconds / std::max(pilot_s, 1e-9), 3.0, 2000000.0));
    measured_trials = trials;
  } else if (pilot_s < 0.5) {
    measured_trials = 3;
  }

  std::vector<double> samples;
  samples.reserve(measured_trials);

  for (int t = 0; t < measured_trials; ++t) {
    auto t_start = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
      fn();
    }
    auto t_stop = std::chrono::steady_clock::now();
    const double total =
        std::chrono::duration<double>(t_stop - t_start).count();
    samples.push_back(total / reps * 1000.0);
  }

  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

double measure_matvec_ms(const mutils::compress::QuadNode<double> &root,
                         std::vector<double> &x, int trials) {
  volatile double sink = 0.0;

  const auto fn = [&]() {
    const auto y = mutils::compress::mul_vector(root, x, Delta, RankLimit);
    sink += y.empty() ? 0.0 : y[0];
  };

  return measure_call_ms(fn, trials);
}

void save_partition_bmp(const mutils::compress::QuadNode<double> &root,
                        std::size_t n, const std::filesystem::path &path,
                        std::size_t &leaf_count) {
  pic::RGBChannels<double> canvas{Matrix2x<double>(n, n),
                                 Matrix2x<double>(n, n),
                                 Matrix2x<double>(n, n)};

  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      canvas.red(i, j) = 255.0;
      canvas.green(i, j) = 255.0;
      canvas.blue(i, j) = 255.0;
    }
  }

  std::vector<drawer::Rect> leaves;
  drawer::collect_leaves(root, 0, 0, n, n, leaves);
  leaf_count = leaves.size();

  // Use the drawer from task 3: black leaf borders on a white canvas.
  drawer::draw_leaves(canvas, leaves, 0.0, 0.0, 0.0);

  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  pic::save_bmp(path, canvas);
}

} // namespace

int main() {
  std::cout << "k,N,leaves,compress_time_s,matvec_time_ms,error_sq,"
               "decompressed_error_sq,mulmatrix_time_ms,matmat_action_err_sq,"
               "add_time_ms\n";

  const std::size_t ks[] = {2, 3, 4};

  for (const std::size_t k : ks) {
    const std::size_t n = std::size_t{1} << (3 * k);
    auto a = make_lattice_matrix<double>(k);

    std::mt19937_64 gen(3000 + n);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::vector<double> x(n);
    for (auto &value : x) {
      value = dist(gen);
    }

    auto start = std::chrono::steady_clock::now();
    auto tree = mutils::compress::compress(a, Delta, RankLimit);
    auto stop = std::chrono::steady_clock::now();
    const double compress_s =
        std::chrono::duration<double>(stop - start).count();

    const double err = matvec_error_sq(a, tree.root, x);
    const double decomp_err = decompressed_error_sq(a, tree.root, x);

    const double ms = measure_matvec_ms(tree.root, x, 5);

    volatile double sink = 0.0;
    const double mulmatrix_ms = measure_call_ms(
        [&]() {
          const auto product =
              mutils::compress::mul_matrix(tree.root, tree.root, Delta,
                                           RankLimit);
          sink += product.is_leaf ? 1.0 : 0.0;
        },
        3);

    const double add_ms = measure_call_ms(
        [&]() {
          const auto sum =
              mutils::compress::add(tree.root, tree.root, Delta, RankLimit);
          sink += sum.is_leaf ? 1.0 : 0.0;
        },
        3);

    const double matmat_err = matmat_action_error_sq(a, tree.root, x);

    std::size_t leaf_count = 0;
    save_partition_bmp(tree.root, n,
                       std::filesystem::path("png") /
                           ("lattice_k" + std::to_string(k) + ".bmp"),
                       leaf_count);

    std::cout << k << ',' << n << ',' << leaf_count << ',' << std::fixed
              << std::setprecision(6) << compress_s << ',' << std::setprecision(6)
              << ms << ',' << std::scientific << std::setprecision(6) << err
              << ',' << decomp_err << ',' << std::fixed << std::setprecision(6)
              << mulmatrix_ms << ',' << std::scientific
              << std::setprecision(6) << matmat_err << ',' << std::fixed
              << std::setprecision(6) << add_ms << '\n';
    std::cerr << "finished N=" << n << " leaves=" << leaf_count
              << " compress=" << compress_s << "s matvec=" << ms
              << "ms error=" << err << '\n';
  }

  return 0;
}
