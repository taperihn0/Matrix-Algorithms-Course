#include "compress.hpp"
#include "picture.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template <typename Channel>
double mae_channel(const Channel &original, const Channel &restored) {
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

struct RGB01 {
  double r, g, b;
};

RGB01 hsv_to_rgb(double h, double s, double v) {
  h = std::fmod(h, 360.0);
  if (h < 0.0)
    h += 360.0;

  s = std::clamp(s, 0.0, 1.0);
  v = std::clamp(v, 0.0, 1.0);

  const double c = v * s;
  const double hp = h / 60.0;
  const double x = c * (1.0 - std::abs(std::fmod(hp, 2.0) - 1.0));
  const double m = v - c;

  double r1 = 0.0, g1 = 0.0, b1 = 0.0;
  if (hp < 1.0) {
    r1 = c;
    g1 = x;
    b1 = 0;
  } else if (hp < 2.0) {
    r1 = x;
    g1 = c;
    b1 = 0;
  } else if (hp < 3.0) {
    r1 = 0;
    g1 = c;
    b1 = x;
  } else if (hp < 4.0) {
    r1 = 0;
    g1 = x;
    b1 = c;
  } else if (hp < 5.0) {
    r1 = x;
    g1 = 0;
    b1 = c;
  } else {
    r1 = c;
    g1 = 0;
    b1 = x;
  }

  return RGB01{r1 + m, g1 + m, b1 + m};
}

template <typename M>
pic::RGBChannels<double> hsv_to_rgb_image(const M &h, const M &s, const M &v) {
  const auto rows = h.rows();
  const auto cols = h.cols();

  pic::RGBChannels<double> out{M(rows, cols), M(rows, cols), M(rows, cols)};

  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const RGB01 c = hsv_to_rgb(h(i, j), s(i, j), v(i, j));
      out.red(i, j) = c.r * 255.0;
      out.green(i, j) = c.g * 255.0;
      out.blue(i, j) = c.b * 255.0;
    }
  }

  return out;
}

int main() {
  std::filesystem::path path = "pictures/raw/obrazek2.bmp";
  std::filesystem::path output_dir = "pictures/results";

  std::filesystem::create_directories(output_dir);

  // Oryginał w RGB (do MAE) i w HSV (do kompresji)
  auto rgb_orig = pic::RGBChannels<double>::load(path);
  auto hsv = pic::HSVChannels<double>::load(path);

  std::cout << "Image loaded successfully!\n";

  std::vector<double> h_eigen_val = {1.0, 1.0, 1.0};
  std::vector<double> s_eigen_val = {1.0, 1.0, 1.0};
  std::vector<double> v_eigen_val = {1.0, 1.0, 1.0};

  auto get_deltas = [](const std::vector<double> &eigenvalues) {
    double sigma1 = std::sqrt(eigenvalues.front());
    double sigma_half = std::sqrt(eigenvalues[1]);
    double sigma2k = std::sqrt(eigenvalues.back());

    return std::vector<double>{sigma1, sigma_half, sigma2k};
  };

  auto h_deltas = get_deltas(h_eigen_val);
  auto s_deltas = get_deltas(s_eigen_val);
  auto v_deltas = get_deltas(v_eigen_val);

  std::vector<std::size_t> ranks = {1, 4};

  std::vector<std::string> delta_names = {"sigma1", "sigma_half", "sigma2k"};

  // Kompresja i dekompresja pojedynczego kanału HSV
  auto compress_restore = [](const auto &channel, double delta,
                             std::size_t rank) {
    auto compressed = mutils::compress::compress(channel, delta, rank);
    return mutils::compress::decompress(compressed);
  };

  std::ofstream mae_csv(output_dir / "mae.csv");
  mae_csv << "rank;delta;MAE_R;MAE_G;MAE_B;MAE_RGB\n";
  mae_csv.precision(6);

  for (auto rank : ranks) {
    for (std::size_t d = 0; d < 3; ++d) {

      std::string prefix = "r" + std::to_string(rank) + "_" + delta_names[d];

      std::cout << "\nProcessing " << prefix << std::endl;

      auto rec_h = compress_restore(hsv.hue, h_deltas[d], rank);
      auto rec_s = compress_restore(hsv.saturation, s_deltas[d], rank);
      auto rec_v = compress_restore(hsv.value, v_deltas[d], rank);

      // Opcjonalnie: kanały H, S, V jako obrazy w skali szarości
      pic::save_bmp_channel(output_dir / (prefix + "_H.bmp"), rec_h);
      pic::save_bmp_channel(output_dir / (prefix + "_S.bmp"), rec_s);
      pic::save_bmp_channel(output_dir / (prefix + "_V.bmp"), rec_v);

      // Złożenie z powrotem w RGB i zapis
      auto rgb_rec = hsv_to_rgb_image(rec_h, rec_s, rec_v);
      pic::save_bmp(output_dir / (prefix + "_RGB.bmp"), rgb_rec);

      // MAE na RGB względem oryginału
      double mae_r = mae_channel(rgb_orig.red, rgb_rec.red);
      double mae_g = mae_channel(rgb_orig.green, rgb_rec.green);
      double mae_b = mae_channel(rgb_orig.blue, rgb_rec.blue);
      double mae_rgb = (mae_r + mae_g + mae_b) / 3.0;

      std::cout << "MAE R: " << mae_r << " | G: " << mae_g << " | B: " << mae_b
                << " | RGB: " << mae_rgb << std::endl;

      mae_csv << rank << ';' << delta_names[d] << ';' << mae_r << ';' << mae_g
              << ';' << mae_b << ';' << mae_rgb << '\n';

      std::cout << "Saved: " << prefix << std::endl;
    }
  }

  std::cout << "\nAll images compressed successfully!" << std::endl;

  return 0;
}