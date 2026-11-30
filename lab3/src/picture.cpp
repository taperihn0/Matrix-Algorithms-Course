#include "picture.hpp"

#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>
#include <format>

namespace pic
{
namespace
{

constexpr std::size_t FileHeaderSize = 14;
constexpr std::size_t InfoHeaderSize = 40;

struct Picture
{
  std::size_t width = 0;
  std::size_t height = 0;
  std::vector<std::byte> rgb; // width * height * 3 bytes
};

std::vector<std::byte> read_bytes(const std::filesystem::path &path)
{
  std::ifstream file(path, std::ios::binary);

  if (!file) {
    throw std::runtime_error(std::format("Cannot open file: {}", path.string()));
  }

  const std::vector<char> raw{std::istreambuf_iterator<char>(file),
                              std::istreambuf_iterator<char>()};

  std::vector<std::byte> bytes(raw.size());

  for (std::size_t i = 0; i < raw.size(); ++i) {
    bytes[i] = std::byte{static_cast<unsigned char>(raw[i])};
  }

  return bytes;
}

std::uint16_t le_u16(const std::byte *p)
{
  return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

std::uint32_t le_u32(const std::byte *p)
{
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) |
         (static_cast<std::uint32_t>(p[3]) << 24);
}

Picture decode_bmp(const std::vector<std::byte> &bytes)
{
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
    throw std::runtime_error("picture: only 24 and 32 bit BMP files are supported");
  }
  if (compression != 0) {
    throw std::runtime_error("picture: compressed BMP files are not supported");
  }

  const auto w = static_cast<std::size_t>(raw_width);
  const auto h = static_cast<std::size_t>(
      raw_height < 0 ? -static_cast<std::int64_t>(raw_height) : raw_height);
  const bool top_down = raw_height < 0;

  const std::size_t bytes_pp = bpp / 8;
  // every row is padded to a multiple of 4 bytes.
  const std::size_t stride = ((w * bytes_pp + 3) / 4) * 4;

  if (data_offset > bytes.size() ||
      data_offset < FileHeaderSize + header_size) {
    throw std::runtime_error("picture: invalid BMP pixel data offset");
  }
  if (h != 0 && stride > (bytes.size() - data_offset) / h) {
    throw std::runtime_error("picture: truncated BMP pixel data");
  }

  Picture px;
  px.width = w;
  px.height = h;
  px.rgb.resize(w * h * 3);

  for (std::size_t row = 0; row < h; ++row) {
    const auto *src = &bytes[data_offset + row * stride];
    const auto y = top_down ? row : h - 1 - row;

    for (std::size_t x = 0; x < w; ++x) {
      const auto *pixel = src + x * bytes_pp;
      auto *dst = &px.rgb[(y * w + x) * 3];

      // bmp stores the channels in bgr(a) order.
      dst[0] = pixel[2];
      dst[1] = pixel[1];
      dst[2] = pixel[0];
    }
  }

  return px;
}

Picture get_picture(const std::vector<std::byte> &bytes)
{
  if (bytes.size() >= 2 && bytes[0] == std::byte{'B'} &&
      bytes[1] == std::byte{'M'}) {
    return decode_bmp(bytes);
  }

  throw std::runtime_error("picture: unsupported picture format, expected BMP");
}

} // namespace

template <typename T>
RGBChannels<T> RGBChannels<T>::load(const std::filesystem::path &path)
{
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

template RGBChannels<unsigned char>
RGBChannels<unsigned char>::load(const std::filesystem::path &);
template RGBChannels<float> RGBChannels<float>::load(const std::filesystem::path &);
template RGBChannels<double> RGBChannels<double>::load(const std::filesystem::path &);
template RGBChannels<mfloat> RGBChannels<mfloat>::load(const std::filesystem::path &);
template RGBChannels<mdouble> RGBChannels<mdouble>::load(const std::filesystem::path &);

} // namespace pic
