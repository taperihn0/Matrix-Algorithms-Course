#include "compress.hpp"
#include "picture.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>

int main() {
  std::filesystem::path path = "pictures/raw/obrazek2.bmp";
  std::filesystem::path path_com = "pictures/raw/obrazek2_com.bmp";
  std::filesystem::path path_r = "pictures/raw/obrazek2_r.bmp";

  auto img = pic::RGBChannels<double>::load(path);

  int k = std::min(std::log2(img.red.cols()), std::log2(img.red.rows()));

  std::cout << "Image loaded successfully!\n";

  auto eigen_values = mutils::compress::svd(img.red, pow(2.0, k), 1e-6).sigma;

#pragma omp parallel sections
  {
#pragma omp section
    {
      auto svd_r = mutils::compress::svd(img.red, pow(2.0, k), 1e-6).sigma;
    }

#pragma omp section
    {
      auto svd_g = mutils::compress::svd(img.green, pow(2.0, k), 1e-6).sigma;
    }

#pragma omp section
    {
      auto svd_b = mutils::compress::svd(img.blue, pow(2.0, k), 1e-6).sigma;
    }
  }

  std::cout << "Sigma: ";
  for (const auto &value : eigen_values) {
    std::cout << value << " ";
  }
  std::cout << '\n';

  auto compressed_r = mutils::compress::compress(img.red, 1500.0, 4);
  std::cout << "KOMPRESUJĘ R" << std::endl;
  auto compressed_g = mutils::compress::compress(img.green, 1500.0, 4);
  std::cout << "KOMPRESUJĘ G" << std::endl;
  auto compressed_b = mutils::compress::compress(img.blue, 1500.0, 4);
  std::cout << "KOMPRESUJĘ B" << std::endl;

  auto reconstructed_r = mutils::compress::decompress(compressed_r);
  std::cout << "ODWRACAM R" << std::endl;
  auto reconstructed_g = mutils::compress::decompress(compressed_g);
  std::cout << "ODWRACAM G" << std::endl;
  auto reconstructed_b = mutils::compress::decompress(compressed_b);
  std::cout << "ODWRACAM B" << std::endl;

  pic::save_bmp_channel(path_r, reconstructed_r);

  pic::RGBChannels<double> reconstructed{std::move(reconstructed_r),
                                         std::move(reconstructed_g),
                                         std::move(reconstructed_b)};

  pic::save_bmp(path_com, reconstructed);

  std::cout << "Image compressed successfully" << std::endl;
  return 0;
}