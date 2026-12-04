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

struct Rect {
  std::size_t row, col, height, width;
};

template <typename T>
void collect_leaves(const mutils::compress::QuadNode<T> &node, std::size_t row,
                    std::size_t col, std::size_t rows, std::size_t cols,
                    std::vector<Rect> &out) {
  if (node.is_leaf) {
    out.push_back(Rect{row, col, rows, cols});
    return;
  }

  if (node.children.size() != 4)
    return;

  const auto rtop = rows / 2;
  const auto rbottom = rows - rtop;
  const auto cleft = cols / 2;
  const auto cright = cols - cleft;

  collect_leaves(node.children[0], row, col, rtop, cleft, out);
  collect_leaves(node.children[1], row, col + cleft, rtop, cright, out);
  collect_leaves(node.children[2], row + rtop, col, rbottom, cleft, out);
  collect_leaves(node.children[3], row + rtop, col + cleft, rbottom, cright,
                 out);
}

void draw_leaves(pic::RGBChannels<double> &img, const std::vector<Rect> &leaves,
                 double r, double g, double b) {
  for (const auto &rect : leaves) {
    const std::size_t row_end = rect.row + rect.height - 1;
    const std::size_t col_end = rect.col + rect.width - 1;

    for (std::size_t i = rect.row; i <= row_end; ++i) {
      for (std::size_t j = rect.col; j <= col_end; ++j) {
        const bool on_border =
            i == rect.row || i == row_end || j == rect.col || j == col_end;

        if (on_border) {
          img.red(i, j) = r;
          img.green(i, j) = g;
          img.blue(i, j) = b;
        }
      }
    }
  }
}

int main() {
  std::filesystem::path path = "pictures/raw/obrazek2.bmp";
  std::filesystem::path output_dir = "pictures/results";

  std::filesystem::create_directories(output_dir);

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

  std::ofstream mae_csv(output_dir / "mae.csv");
  mae_csv << "rank;delta;MAE_R;MAE_G;MAE_B;MAE_RGB\n";
  mae_csv.precision(6);

  const auto rows = hsv.hue.rows();
  const auto cols = hsv.hue.cols();

  for (auto rank : ranks) {
    for (std::size_t d = 0; d < 3; ++d) {

      std::string prefix = "r" + std::to_string(rank) + "_" + delta_names[d];

      std::cout << "\nProcessing " << prefix << std::endl;

      // Kompresja każdego kanału HSV raz; drzewo użyte też do rysowania
      auto tree_h = mutils::compress::compress(hsv.hue, h_deltas[d], rank);
      auto tree_s =
          mutils::compress::compress(hsv.saturation, s_deltas[d], rank);
      auto tree_v = mutils::compress::compress(hsv.value, v_deltas[d], rank);

      auto rec_h = mutils::compress::decompress(tree_h);
      auto rec_s = mutils::compress::decompress(tree_s);
      auto rec_v = mutils::compress::decompress(tree_v);

      // Kanały H, S, V jako obrazy w skali szarości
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

      // Podział drzewa na bloki, osobno dla każdego kanału
      std::vector<Rect> leaves_h, leaves_s, leaves_v;
      collect_leaves(tree_h.root, 0, 0, rows, cols, leaves_h);
      collect_leaves(tree_s.root, 0, 0, rows, cols, leaves_s);
      collect_leaves(tree_v.root, 0, 0, rows, cols, leaves_v);

      auto canvas_h = rgb_orig;
      draw_leaves(canvas_h, leaves_h, 255.0, 0.0, 0.0);
      pic::save_bmp(output_dir / (prefix + "_podzial_H.bmp"), canvas_h);

      auto canvas_s = rgb_orig;
      draw_leaves(canvas_s, leaves_s, 255.0, 0.0, 0.0);
      pic::save_bmp(output_dir / (prefix + "_podzial_S.bmp"), canvas_s);

      auto canvas_v = rgb_orig;
      draw_leaves(canvas_v, leaves_v, 255.0, 0.0, 0.0);
      pic::save_bmp(output_dir / (prefix + "_podzial_V.bmp"), canvas_v);

      std::cout << "Liczba bloków H/S/V: " << leaves_h.size() << " / "
                << leaves_s.size() << " / " << leaves_v.size() << std::endl;

      std::cout << "Saved: " << prefix << std::endl;
    }
  }

  std::cout << "\nAll images compressed successfully!" << std::endl;

  return 0;
}