#pragma once

#include "lab1/src/matrix.hpp"

#include <filesystem>

namespace pic {

template <typename T> struct RGBChannels {
  Matrix2x<T> red;
  Matrix2x<T> green;
  Matrix2x<T> blue;

  // loads a picture from disk and splits it into the three color channels.
  static RGBChannels load(const std::filesystem::path &path);
  static RGBChannels<T> hsv_to_rgb_image(Matrix2x<T> &h, Matrix2x<T> &s,
                                         Matrix2x<T> &v);
};

template <typename T> struct HSVChannels {
  Matrix2x<T> hue;
  Matrix2x<T> saturation;
  Matrix2x<T> value;

  static HSVChannels load(const std::filesystem::path &path);
};

template <typename T>
void save_bmp(const std::filesystem::path &path, const RGBChannels<T> &image);

template <typename T>
void save_bmp_channel(const std::filesystem::path &path,
                      const Matrix2x<T> &channel);

} // namespace pic
