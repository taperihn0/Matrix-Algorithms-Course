#include "picture.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pic {
namespace {

constexpr std::size_t FileHeaderSize = 14;
constexpr std::size_t InfoHeaderSize = 40;

// Internal representation of a loaded RGB picture.
struct Picture {
  std::size_t width = 0;
  std::size_t height = 0;
  std::vector<std::byte> rgb; // width * height * 3 bytes
};

// Read the entire file into memory.
std::vector<std::byte> read_bytes(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);

  if (!file) {
    throw std::runtime_error(
        std::format("Cannot open file: {}", path.string()));
  }

  const std::vector<char> raw{std::istreambuf_iterator<char>(file),
                              std::istreambuf_iterator<char>()};

  std::vector<std::byte> bytes(raw.size());

  for (std::size_t i = 0; i < raw.size(); ++i) {
    bytes[i] = std::byte{static_cast<unsigned char>(raw[i])};
  }

  return bytes;
}

// Read a 16-bit little-endian integer.
std::uint16_t le_u16(const std::byte *p) {
  return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
         (static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1])) << 8);
}

// Read a 32-bit little-endian integer.
std::uint32_t le_u32(const std::byte *p) {
  return static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[0])) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[1]))
          << 8) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[2]))
          << 16) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[3]))
          << 24);
}

// Write a 16-bit little-endian integer.
void write_u16(std::ostream &out, std::uint16_t value) {
  out.put(static_cast<char>(value & 0xFF));
  out.put(static_cast<char>((value >> 8) & 0xFF));
}

// Write a 32-bit little-endian integer.
void write_u32(std::ostream &out, std::uint32_t value) {
  out.put(static_cast<char>(value & 0xFF));
  out.put(static_cast<char>((value >> 8) & 0xFF));
  out.put(static_cast<char>((value >> 16) & 0xFF));
  out.put(static_cast<char>((value >> 24) & 0xFF));
}

// Convert a matrix value into an 8-bit pixel value.
template <typename T> std::uint8_t to_byte(T value) {
  double pixel = static_cast<double>(value);

  if (!std::isfinite(pixel)) {
    return 0;
  }

  pixel = std::clamp(pixel, 0.0, 255.0);

  return static_cast<std::uint8_t>(std::lround(pixel));
}

// Decode an uncompressed 24-bit or 32-bit BMP file.
Picture decode_bmp(const std::vector<std::byte> &bytes) {
  if (bytes.size() < FileHeaderSize + InfoHeaderSize) {
    throw std::runtime_error("picture: truncated BMP header");
  }

  const auto data_offset = static_cast<std::size_t>(le_u32(&bytes[10]));
  const auto header_size = static_cast<std::size_t>(le_u32(&bytes[14]));
  const auto raw_width = static_cast<std::int32_t>(le_u32(&bytes[18]));
  const auto raw_height = static_cast<std::int32_t>(le_u32(&bytes[22]));
  const auto planes = le_u16(&bytes[26]);
  const auto bpp = le_u16(&bytes[28]);
  const auto compression = le_u32(&bytes[30]);

  if (header_size < InfoHeaderSize) {
    throw std::runtime_error("picture: unsupported BMP header");
  }

  if (raw_width <= 0 || raw_height == 0) {
    throw std::runtime_error("picture: invalid BMP size");
  }

  if (planes != 1 || (bpp != 24 && bpp != 32)) {
    throw std::runtime_error(
        "picture: only 24 and 32 bit BMP files are supported");
  }

  if (compression != 0) {
    throw std::runtime_error(
        "picture: compressed or bitfield BMP files are not supported");
  }

  const auto width = static_cast<std::size_t>(raw_width);

  const auto height = static_cast<std::size_t>(
      raw_height < 0 ? -static_cast<std::int64_t>(raw_height) : raw_height);

  const bool top_down = raw_height < 0;

  const std::size_t bytes_pp = bpp / 8;

  if (width > (std::numeric_limits<std::size_t>::max() - 3) / bytes_pp) {
    throw std::runtime_error("picture: BMP row is too large");
  }

  const std::size_t row_bytes = width * bytes_pp;
  const std::size_t stride = ((row_bytes + 3) / 4) * 4;

  if (data_offset > bytes.size() ||
      data_offset < FileHeaderSize + header_size) {
    throw std::runtime_error("picture: invalid BMP pixel data offset");
  }

  if (stride > (bytes.size() - data_offset) / height) {
    throw std::runtime_error("picture: truncated BMP pixel data");
  }

  if (width > std::numeric_limits<std::size_t>::max() / 3 ||
      height > std::numeric_limits<std::size_t>::max() / (width * 3)) {
    throw std::runtime_error("picture: BMP image is too large");
  }

  Picture px;
  px.width = width;
  px.height = height;
  px.rgb.resize(width * height * 3);

  for (std::size_t row = 0; row < height; ++row) {
    const auto *src = &bytes[data_offset + row * stride];

    const auto y = top_down ? row : height - 1 - row;

    for (std::size_t x = 0; x < width; ++x) {
      const auto *pixel = src + x * bytes_pp;
      auto *dst = &px.rgb[(y * width + x) * 3];

      dst[0] = pixel[2];
      dst[1] = pixel[1];
      dst[2] = pixel[0];
    }
  }

  return px;
}

Picture get_picture(const std::vector<std::byte> &bytes) {
  if (bytes.size() >= 2 && bytes[0] == std::byte{'B'} &&
      bytes[1] == std::byte{'M'}) {
    return decode_bmp(bytes);
  }

  throw std::runtime_error("picture: unsupported picture format, expected BMP");
}

struct HSV {
  double h;
  double s;
  double v;
};

struct RGB01 {
  double r, g, b;
};

HSV rgb_to_hsv(double r, double g, double b) {
  const double max = std::max({r, g, b});
  const double min = std::min({r, g, b});
  const double delta = max - min;

  double h = 0.0;
  if (delta > 0.0) {
    if (max == r) {
      h = 60.0 * std::fmod((g - b) / delta + 6.0, 6.0);
    } else if (max == g) {
      h = 60.0 * ((b - r) / delta + 2.0);
    } else {
      h = 60.0 * ((r - g) / delta + 4.0);
    }
  }

  const double s = max > 0.0 ? delta / max : 0.0;

  return HSV{h, s, max};
}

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

} // namespace

template <typename T>
RGBChannels<T> RGBChannels<T>::load(const std::filesystem::path &path) {
  const auto pixels = get_picture(read_bytes(path));

  RGBChannels<T> res{Matrix2x<T>(pixels.height, pixels.width),
                     Matrix2x<T>(pixels.height, pixels.width),
                     Matrix2x<T>(pixels.height, pixels.width)};

  for (auto i = 0uz; i < pixels.height; ++i) {
    for (auto j = 0uz; j < pixels.width; ++j) {
      const auto pix = &pixels.rgb[(i * pixels.width + j) * 3];

      res.red(i, j) = static_cast<T>(std::to_integer<unsigned char>(pix[0]));

      res.green(i, j) = static_cast<T>(std::to_integer<unsigned char>(pix[1]));

      res.blue(i, j) = static_cast<T>(std::to_integer<unsigned char>(pix[2]));
    }
  }

  return res;
}

template <typename T>
HSVChannels<T> HSVChannels<T>::load(const std::filesystem::path &path) {
  const auto pixels = get_picture(read_bytes(path));

  HSVChannels<T> res{Matrix2x<T>(pixels.height, pixels.width),
                     Matrix2x<T>(pixels.height, pixels.width),
                     Matrix2x<T>(pixels.height, pixels.width)};

  for (auto i = 0uz; i < pixels.height; ++i) {
    for (auto j = 0uz; j < pixels.width; ++j) {
      const auto pix = &pixels.rgb[(i * pixels.width + j) * 3];

      const double r = std::to_integer<unsigned char>(pix[0]) / 255.0;
      const double g = std::to_integer<unsigned char>(pix[1]) / 255.0;
      const double b = std::to_integer<unsigned char>(pix[2]) / 255.0;

      const HSV hsv = rgb_to_hsv(r, g, b);

      res.hue(i, j) = static_cast<T>(hsv.h);
      res.saturation(i, j) = static_cast<T>(hsv.s);
      res.value(i, j) = static_cast<T>(hsv.v);
    }
  }

  return res;
}

template <typename T>
RGBChannels<T> RGBChannels<T>::hsv_to_rgb_image(Matrix2x<T> &h, Matrix2x<T> &s,
                                                Matrix2x<T> &v) {
  const auto rows = h.rows();
  const auto cols = h.cols();

  RGBChannels<T> out{Matrix2x<T>(rows, cols), Matrix2x<T>(rows, cols),
                     Matrix2x<T>(rows, cols)};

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

template <typename T>
void save_bmp(const std::filesystem::path &path, const RGBChannels<T> &image) {
  const auto width = image.red.cols();
  const auto height = image.red.rows();

  if (width == 0 || height == 0) {
    throw std::runtime_error("picture: empty image");
  }

  if (image.green.rows() != height || image.green.cols() != width ||
      image.blue.rows() != height || image.blue.cols() != width) {
    throw std::runtime_error("picture: inconsistent RGB dimensions");
  }

  const auto max_dimension =
      static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());

  if (width > max_dimension || height > max_dimension) {
    throw std::runtime_error("picture: BMP dimensions are too large");
  }

  if (width > std::numeric_limits<std::size_t>::max() / 3) {
    throw std::runtime_error("picture: BMP row is too large");
  }

  const std::size_t row_size = width * 3;
  const std::size_t padding = (4 - row_size % 4) % 4;
  const std::size_t stride = row_size + padding;

  constexpr std::uint32_t HeaderSize = FileHeaderSize + InfoHeaderSize;

  const auto max_file_size = std::numeric_limits<std::uint32_t>::max();

  if (height > (max_file_size - HeaderSize) / stride) {
    throw std::runtime_error("picture: BMP file is too large");
  }

  const auto image_size = static_cast<std::uint32_t>(stride * height);
  const auto file_size = HeaderSize + image_size;

  std::ofstream file(path, std::ios::binary);

  if (!file) {
    throw std::runtime_error(
        std::format("Cannot create file: {}", path.string()));
  }

  file.put('B');
  file.put('M');
  write_u32(file, file_size);
  write_u16(file, 0);
  write_u16(file, 0);
  write_u32(file, HeaderSize);

  write_u32(file, 40);
  write_u32(file, static_cast<std::uint32_t>(width));
  write_u32(file, static_cast<std::uint32_t>(height));
  write_u16(file, 1);
  write_u16(file, 24);
  write_u32(file, 0);
  write_u32(file, image_size);
  write_u32(file, 2835);
  write_u32(file, 2835);
  write_u32(file, 0);
  write_u32(file, 0);

  std::vector<std::uint8_t> row(stride, 0);

  for (std::size_t file_y = 0; file_y < height; ++file_y) {
    const auto y = height - 1 - file_y;

    for (std::size_t x = 0; x < width; ++x) {
      const auto offset = x * 3;

      row[offset] = to_byte(image.blue(y, x));
      row[offset + 1] = to_byte(image.green(y, x));
      row[offset + 2] = to_byte(image.red(y, x));
    }

    file.write(reinterpret_cast<const char *>(row.data()),
               static_cast<std::streamsize>(row.size()));
  }

  if (!file) {
    throw std::runtime_error("picture: failed to write BMP file");
  }
}

template <typename T>
void save_bmp_channel(const std::filesystem::path &path,
                      const Matrix2x<T> &channel) {
  std::ofstream file(path, std::ios::binary);
  auto width = channel.cols();
  auto height = channel.rows();

  const std::size_t row_size = width * 3;
  const std::size_t padding = (4 - row_size % 4) % 4;
  const std::size_t stride = row_size + padding;

  constexpr std::uint32_t HeaderSize = 54;

  const auto image_size = stride * height;
  const auto file_size = HeaderSize + image_size;

  file.put('B');
  file.put('M');

  write_u32(file, file_size);
  write_u16(file, 0);
  write_u16(file, 0);
  write_u32(file, HeaderSize);

  write_u32(file, 40);
  write_u32(file, width);
  write_u32(file, height);

  write_u16(file, 1);
  write_u16(file, 24);

  write_u32(file, 0);
  write_u32(file, image_size);

  write_u32(file, 2835);
  write_u32(file, 2835);

  write_u32(file, 0);
  write_u32(file, 0);

  std::vector<std::uint8_t> row(stride, 0);

  T min_val = channel(0, 0);
  T max_val = channel(0, 0);

  for (int i = 0; i < channel.rows(); ++i)
    for (int j = 0; j < channel.cols(); ++j) {
      if (channel(i, j) < min_val)
        min_val = channel(i, j);
      if (max_val < channel(i, j))
        max_val = channel(i, j);
    }

  for (std::size_t file_y = 0; file_y < height; ++file_y) {

    const auto y = height - 1 - file_y;

    for (std::size_t x = 0; x < width; ++x) {

      const auto offset = x * 3;

      auto data = (channel(y, x) - min_val) * 255 / (max_val - min_val);

      row[offset] = to_byte(data);
      row[offset + 1] = to_byte(data);
      row[offset + 2] = to_byte(data);
    }

    file.write(reinterpret_cast<const char *>(row.data()),
               static_cast<std::streamsize>(row.size()));
  }

  if (!file) {
    throw std::runtime_error("Failed to write BMP");
  }
}

// Explicit template instantiations for loading.
template RGBChannels<unsigned char>
RGBChannels<unsigned char>::load(const std::filesystem::path &);

template RGBChannels<float>
RGBChannels<float>::load(const std::filesystem::path &);

template RGBChannels<double>
RGBChannels<double>::load(const std::filesystem::path &);

template RGBChannels<mfloat>
RGBChannels<mfloat>::load(const std::filesystem::path &);

template RGBChannels<mdouble>
RGBChannels<mdouble>::load(const std::filesystem::path &);

// Explicit template instantiation for saving double RGB images.
template void save_bmp<double>(const std::filesystem::path &,
                               const RGBChannels<double> &);
template void save_bmp_channel<double>(const std::filesystem::path &path,
                                       const Matrix2x<double> &channel);

template HSVChannels<double>
HSVChannels<double>::load(const std::filesystem::path &);

template HSVChannels<float>
HSVChannels<float>::load(const std::filesystem::path &);

template RGBChannels<double>
RGBChannels<double>::hsv_to_rgb_image(Matrix2x<double> &, Matrix2x<double> &,
                                      Matrix2x<double> &);
} // namespace pic
