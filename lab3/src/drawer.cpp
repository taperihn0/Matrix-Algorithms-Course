#include "drawer.hpp"

namespace drawer {

template <typename T>
void collect_leaves(const mutils::compress::QuadNode<T> &node, std::size_t row,
                    std::size_t col, std::size_t rows, std::size_t cols,
                    std::vector<drawer::Rect> &out) {
  if (node.is_leaf) {
    out.push_back(drawer::Rect{row, col, rows, cols});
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

void draw_leaves(pic::RGBChannels<double> &img,
                 const std::vector<drawer::Rect> &leaves, double r, double g,
                 double b) {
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

template void collect_leaves(const mutils::compress::QuadNode<double> &node,
                             std::size_t row, std::size_t col, std::size_t rows,
                             std::size_t cols, std::vector<drawer::Rect> &out);
} // namespace drawer