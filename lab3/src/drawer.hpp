#pragma once

#include "lab1/src/matrix.hpp"
#include "lab3/src/compress.hpp"
#include "lab3/src/picture.hpp"

namespace drawer {

struct Rect {
  std::size_t row, col, height, width;
};

template <typename T>
void collect_leaves(const mutils::compress::QuadNode<T> &node, std::size_t row,
                    std::size_t col, std::size_t rows, std::size_t cols,
                    std::vector<Rect> &out);
void draw_leaves(pic::RGBChannels<double> &img, const std::vector<Rect> &leaves,
                 double r, double g, double b);
} // namespace drawer
