#pragma once

#include "../src/types.hpp"
#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>

inline auto CachelineSize = 64uz;

enum class enumMatMult { 
  Default, 
  Binet, 
  Strassen, 
  Laderman 
};

template <typename T> 
class Matrix2xView;

template <typename T>
class Vector;

template <typename T> 
class Matrix2x {
public:
  using value_type = T;
  using size_type = std::size_t;

  Matrix2x() = default;
  explicit Matrix2x(size_type n, size_type m);
  explicit Matrix2x(std::initializer_list<std::initializer_list<T>> init);
  Matrix2x(const Matrix2x &other);
  Matrix2x(Matrix2x &&other) noexcept;
  Matrix2x(const Matrix2xView<T> &other);
  ~Matrix2x();

  Matrix2xView<T> submatrix_view(size_type start_row, size_type start_col,
                                 size_type view_rows,
                                 size_type view_cols) const;

  size_type rows() const;
  size_type cols() const;

  Matrix2x operator+(const Matrix2x &rhs) const;
  Matrix2x operator-(const Matrix2x &rhs) const;
  Matrix2x operator*(const Matrix2x &rhs) const;
  Matrix2x operator/(const Matrix2x &rhs) const;

  Matrix2x operator+(T rhs) const;
  Matrix2x operator-(T rhs) const;
  Matrix2x operator*(T rhs) const;
  Matrix2x operator/(T rhs) const;

  Vector<T> operator*(const Vector<T> &rhs) const;

  Matrix2x &operator+=(const Matrix2x &rhs);
  Matrix2x &operator-=(const Matrix2x &rhs);
  Matrix2x &operator*=(const Matrix2x &rhs);
  Matrix2x &operator/=(const Matrix2x &rhs);

  Matrix2x &operator+=(T rhs);
  Matrix2x &operator-=(T rhs);
  Matrix2x &operator*=(T rhs);
  Matrix2x &operator/=(T rhs);

  Matrix2x &operator=(const Matrix2x &other);
  Matrix2x &operator=(Matrix2x &&other) noexcept;

  bool operator==(const Matrix2x &rhs) const;
  bool operator!=(const Matrix2x &rhs) const;

  T &at(size_type i, size_type j);
  const T &at(size_type i, size_type j) const;

  T &operator()(size_type i, size_type j);
  const T &operator()(size_type i, size_type j) const;

  T *data();
  const T *data() const;

  Matrix2x<T> transpose() const;

  Matrix2x<T> &inverse(Matrix2x<T> &acc, enumMatMult alg = enumMatMult::Binet);
  
  void fill(T v);

private:
  void check_index(size_type i, size_type j) const;

  size_type m_rows = 0;
  size_type m_cols = 0;
  std::unique_ptr<T[]> m_data = nullptr;
};

template <typename T>
Matrix2x<T> matrix_mul(const Matrix2x<T> &a, const Matrix2x<T> &b,
                       enumMatMult alg = enumMatMult::Binet);

template <typename T> 
class Matrix2xView {
public:
  using size_type = std::size_t;

  Matrix2xView() = default;

  Matrix2xView(const T *data, size_type orig_cols, size_type start_row,
               size_type start_col, size_type view_rows, size_type view_cols);

  Matrix2xView(T *data, size_type orig_cols, size_type start_row,
               size_type start_col, size_type view_rows, size_type view_cols);

  Matrix2xView(const Matrix2xView &other, size_type orig_row,
               size_type orig_col, size_type view_rows, size_type view_cols);

  Matrix2xView<T> submatrix_view(size_type start_row, size_type start_col,
                                 size_type view_rows,
                                 size_type view_cols) const;

  size_type rows() const;
  size_type cols() const;

  T *data();
  const T *data() const;

  const T &at(size_type i, size_type j) const;
  T &at(size_type i, size_type j);

  const T &operator()(size_type i, size_type j) const;
  T &operator()(size_type i, size_type j);

  void fill(const T &value);

  Matrix2xView &matrix_add2_accum_into(const Matrix2xView &a,
                                       const Matrix2xView &b);
  Matrix2xView &matrix_sub2_accum_into(const Matrix2xView &a,
                                       const Matrix2xView &b);
  Matrix2xView &
  matrix_add_accum_into(std::initializer_list<const Matrix2xView *> adds);
  Matrix2xView &
  matrix_sub_accum_into(std::initializer_list<const Matrix2xView *> subs);
  Matrix2xView &
  matrix_addsub_accum_into(std::initializer_list<const Matrix2xView *> adds,
                           std::initializer_list<const Matrix2xView *> subs);

  template <typename F>
  static void looped_elem_assign(Matrix2xView &acc, F &&f);

private:
  T *m_data = nullptr;
  size_type m_orig_cols = 0;
  size_type m_start_row = 0;
  size_type m_start_col = 0;
  size_type m_rows = 0;
  size_type m_cols = 0;
};

template <typename T>
inline Matrix2x<T>::Matrix2x(size_type n, size_type m)
    : m_rows(n), m_cols(m) {
  assert(n == 0 || m == 0 || n * m > 0);
  const auto nelem = n * m;

  if (nelem == 0) {
    return;
  }

  auto *raw = static_cast<T *>(::operator new(nelem * sizeof(T),
                                               std::align_val_t(CachelineSize)));
  std::uninitialized_value_construct_n(raw, nelem);
  m_data.reset(raw);
}

template <typename T>
inline Matrix2x<T>::Matrix2x(
    std::initializer_list<std::initializer_list<T>> init)
    : m_rows(init.size()), m_cols(), m_data() {
  if (init.size() == 0) {
    m_cols = 0;
    return;
  }

  m_cols = init.begin()->size();
  const auto nelem = m_rows * m_cols;
  auto *raw = static_cast<T *>(::operator new(nelem * sizeof(T),
                                               std::align_val_t(CachelineSize)));
  std::uninitialized_value_construct_n(raw, nelem);

  size_type i = 0;
  for (const auto &row : init) {
    if (row.size() != m_cols) {
      std::destroy_n(raw, i);
      ::operator delete(raw, std::align_val_t(CachelineSize));
      throw std::invalid_argument("Matrix2x: invalid initializer list");
    }
    for (const auto &v : row) {
      raw[i] = v;
      ++i;
    }
  }

  std::destroy_n(raw, i);
  m_data.reset(raw);
}

template <typename T>
inline Matrix2x<T>::Matrix2x(const Matrix2x &other)
    : m_rows(other.m_rows), m_cols(other.m_cols), m_data() {
  if (m_rows == 0 || m_cols == 0) {
    return;
  }
  const auto nelem = m_rows * m_cols;
  auto *raw = static_cast<T *>(::operator new(nelem * sizeof(T),
                                               std::align_val_t(CachelineSize)));
  std::uninitialized_copy_n(other.m_data.get(), nelem, raw);
  m_data.reset(raw);
}

template <typename T>
inline Matrix2x<T>::Matrix2x(Matrix2x &&other) noexcept
    : m_rows(std::exchange(other.m_rows, 0)),
      m_cols(std::exchange(other.m_cols, 0)),
      m_data(std::exchange(other.m_data, nullptr)) 
{}

template <typename T>
inline Matrix2x<T>::Matrix2x(const Matrix2xView<T> &other)
  : m_rows(other.rows()), m_cols(other.cols()), m_data()
{
  if (m_rows == 0 || m_cols == 0) {
    return;
  }
  const auto nelem = m_rows * m_cols;
  auto *raw = static_cast<T *>(::operator new(nelem * sizeof(T),
                                               std::align_val_t(CachelineSize)));

  m_data.reset(raw);

  for (auto i = 0uz; i < m_rows; i++) {
    for (auto j = 0uz; j < m_cols; j++) {
      this->operator()(i, j) = other(i, j);
    }
  }
}

template <typename T>
inline Matrix2x<T> &Matrix2x<T>::operator=(const Matrix2x &other) {
  if (this == &other) {
    return *this;
  }
  Matrix2x tmp(other);
  std::swap(m_rows, tmp.m_rows);
  std::swap(m_cols, tmp.m_cols);
  std::swap(m_data, tmp.m_data);
  return *this;
}

template <typename T>
inline Matrix2x<T> &Matrix2x<T>::operator=(Matrix2x &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  m_rows = std::exchange(other.m_rows, 0);
  m_cols = std::exchange(other.m_cols, 0);
  m_data = std::exchange(other.m_data, nullptr);
  return *this;
}

template <typename T>
inline Matrix2x<T>::~Matrix2x() {
  if (m_data) {
    std::destroy_n(m_data.get(), m_rows * m_cols);
    m_data.reset(nullptr);
  }
}

template <typename T>
inline Matrix2xView<T>
Matrix2x<T>::submatrix_view(size_type start_row, size_type start_col,
                            size_type view_rows, size_type view_cols) const {
  return Matrix2xView<T>(data(), cols(), start_row, start_col, view_rows,
                         view_cols);
}

template <typename T>
inline typename Matrix2x<T>::size_type Matrix2x<T>::rows() const {
  return m_rows;
}

template <typename T>
inline typename Matrix2x<T>::size_type Matrix2x<T>::cols() const {
  return m_cols;
}

template <typename T>
inline void Matrix2x<T>::check_index(size_type i, size_type j) const {
#ifdef DEBUG
  if (i >= m_rows || j >= m_cols) {
    throw std::out_of_range("Index out of range");
  }
#else
  (void)i;
  (void)j;
#endif
}

template <typename T> inline T &Matrix2x<T>::at(size_type i, size_type j) {
  check_index(i, j);
  return m_data[i * m_cols + j];
}

template <typename T>
inline const T &Matrix2x<T>::at(size_type i, size_type j) const {
  check_index(i, j);
  return m_data[i * m_cols + j];
}

template <typename T>
inline T &Matrix2x<T>::operator()(size_type i, size_type j) {
  return at(i, j);
}

template <typename T>
inline const T &Matrix2x<T>::operator()(size_type i, size_type j) const {
  return at(i, j);
}

template <typename T> T *Matrix2x<T>::data() { return m_data.get(); }

template <typename T> const T *Matrix2x<T>::data() const {
  return m_data.get();
}

template <typename T> void Matrix2x<T>::fill(T v) {
  std::fill_n(data(), m_rows * m_cols, v);
}

template <typename T>
inline Matrix2x<T> Matrix2x<T>::operator+(const Matrix2x &rhs) const {
  if (rows() != rhs.rows() || cols() != rhs.cols()) {
    throw std::invalid_argument("Size mismatch for addition");
  }

  Matrix2x res(rows(), cols());

  for (size_type i = 0; i < m_rows * m_cols; ++i) {
    res.m_data[i] = m_data[i] + rhs.m_data[i];
  }

  return res;
}

template <typename T>
inline Matrix2x<T> Matrix2x<T>::operator-(const Matrix2x &rhs) const {
  if (rows() != rhs.rows() || cols() != rhs.cols()) {
    throw std::invalid_argument("Matrix2x: matrix size mismatch");
  }

  Matrix2x res(rows(), cols());

  for (size_type i = 0; i < m_rows * m_cols; ++i) {
    res.m_data[i] = m_data[i] - rhs.m_data[i];
  }

  return res;
}

template <typename T>
inline Matrix2x<T> Matrix2x<T>::operator*(const Matrix2x &rhs) const {
  if (rows() != rhs.rows() || cols() != rhs.cols()) {
    throw std::invalid_argument("Matrix2x: matrix size mismatch");
  }

  Matrix2x res(rows(), cols());

  for (size_type i = 0; i < m_rows * m_cols; ++i) {
    res.m_data[i] = m_data[i] * rhs.m_data[i];
  }

  return res;
}

template <typename T>
inline Matrix2x<T> Matrix2x<T>::operator/(const Matrix2x &rhs) const {
  if (rows() != rhs.rows() || cols() != rhs.cols()) {
    throw std::invalid_argument("Matrix2x: matrix size mismatch");
  }

  Matrix2x res(rows(), cols());

  for (size_type i = 0; i < m_rows * m_cols; ++i) {
    res.m_data[i] = m_data[i] / rhs.m_data[i];
  }

  return res;
}

template <typename T> inline Matrix2x<T> Matrix2x<T>::operator+(T rhs) const {
  Matrix2x res(rows(), cols());

  for (size_type i = 0; i < m_rows * m_cols; ++i) {
    res.m_data[i] = m_data[i] + rhs;
  }

  return res;
}

template <typename T> inline Matrix2x<T> Matrix2x<T>::operator-(T rhs) const {
  Matrix2x res(rows(), cols());

  for (size_type i = 0; i < m_rows * m_cols; ++i) {
    res.m_data[i] = m_data[i] - rhs;
  }

  return res;
}

template <typename T> inline Matrix2x<T> Matrix2x<T>::operator*(T rhs) const {
  Matrix2x res(rows(), cols());

  for (size_type i = 0; i < m_rows * m_cols; ++i) {
    res.m_data[i] = m_data[i] * rhs;
  }

  return res;
}

template <typename T> inline Matrix2x<T> Matrix2x<T>::operator/(T rhs) const {
  Matrix2x res(rows(), cols());

  for (size_type i = 0; i < m_rows * m_cols; ++i) {
    res.m_data[i] = m_data[i] / rhs;
  }

  return res;
}

template <typename T>
inline Matrix2x<T> &Matrix2x<T>::operator+=(const Matrix2x &rhs) {
  *this = *this + rhs;
  return *this;
}

template <typename T>
inline Matrix2x<T> &Matrix2x<T>::operator-=(const Matrix2x &rhs) {
  *this = *this - rhs;
  return *this;
}

template <typename T>
inline Matrix2x<T> &Matrix2x<T>::operator*=(const Matrix2x &rhs) {
  *this = *this * rhs;
  return *this;
}

template <typename T>
inline Matrix2x<T> &Matrix2x<T>::operator/=(const Matrix2x &rhs) {
  *this = *this / rhs;
  return *this;
}

template <typename T> inline Matrix2x<T> &Matrix2x<T>::operator+=(T rhs) {
  *this = *this + rhs;
  return *this;
}

template <typename T> inline Matrix2x<T> &Matrix2x<T>::operator-=(T rhs) {
  *this = *this - rhs;
  return *this;
}

template <typename T> inline Matrix2x<T> &Matrix2x<T>::operator*=(T rhs) {
  *this = *this * rhs;
  return *this;
}

template <typename T> inline Matrix2x<T> &Matrix2x<T>::operator/=(T rhs) {
  *this = *this / rhs;
  return *this;
}

template <typename T>
inline Matrix2x<T> Matrix2x<T>::transpose() const {
  Matrix2x res(cols(), rows());

  for (size_type i = 0; i < m_rows; ++i) {
    for (size_type j = 0; j < m_cols; ++j) {
      res.m_data[j * m_rows + i] = m_data[i * m_cols + j];
    }
  }

  return res;
}

template <typename T>
inline bool Matrix2x<T>::operator==(const Matrix2x &rhs) const {
  return rows() == rhs.rows() && cols() == rhs.cols() &&
         std::equal(m_data.get(), m_data.get() + m_rows * m_cols,
                    rhs.m_data.get());
}

template <typename T>
inline bool Matrix2x<T>::operator!=(const Matrix2x &rhs) const {
  return !(*this == rhs);
}

template <typename T>
inline std::ostream &operator<<(std::ostream &os, const Matrix2x<T> &m) {
  for (typename Matrix2x<T>::size_type i = 0; i < m.rows(); ++i) {
    for (typename Matrix2x<T>::size_type j = 0; j < m.cols(); ++j) {
      if (j > 0)
        os << ' ';
      os << m.at(i, j);
    }
    os << '\n';
  }
  return os;
}

template <typename U>
std::istream &operator>>(std::istream &is, Matrix2x<U> &mat) {
  typename Matrix2x<U>::size_type n;
  if (!(is >> n)) {
    return is;
  }

  if (mat.rows() != n || mat.cols() != n) {
    is.setstate(std::ios::failbit);
    return is;
  }

  for (typename Matrix2x<U>::size_type i = 0; i < n; ++i) {
    for (typename Matrix2x<U>::size_type j = 0; j < n; ++j) {
      if (!(is >> mat(i, j))) {
        return is;
      }
    }
  }

  return is;
}

template <typename T>
inline Matrix2xView<T>::Matrix2xView(const T *data, size_type orig_cols,
                                     size_type start_row, size_type start_col,
                                     size_type view_rows, size_type view_cols)
    : m_data(const_cast<T *>(data)), m_orig_cols(orig_cols),
      m_start_row(start_row), m_start_col(start_col), m_rows(view_rows),
      m_cols(view_cols) {}

template <typename T>
inline Matrix2xView<T>::Matrix2xView(T *data, size_type orig_cols,
                                     size_type start_row, size_type start_col,
                                     size_type view_rows, size_type view_cols)
    : m_data(data), m_orig_cols(orig_cols), m_start_row(start_row),
      m_start_col(start_col), m_rows(view_rows), m_cols(view_cols) {}

template <typename T>
inline Matrix2xView<T>::Matrix2xView(const Matrix2xView &other,
                                     size_type orig_row, size_type orig_col,
                                     size_type view_rows, size_type view_cols)
    : m_data(other.m_data), m_orig_cols(other.m_orig_cols),
      m_start_row(other.m_start_row + orig_row),
      m_start_col(other.m_start_col + orig_col), m_rows(view_rows),
      m_cols(view_cols) {}

template <typename T>
inline Matrix2xView<T>
Matrix2xView<T>::submatrix_view(size_type start_row, size_type start_col,
                                size_type view_rows, size_type view_cols) const {
  // offsets are relative to this view, so the parent's offset has to be added.
  return Matrix2xView<T>(data(), m_orig_cols, m_start_row + start_row,
                         m_start_col + start_col, view_rows, view_cols);
}

template <typename T>
inline typename Matrix2xView<T>::size_type Matrix2xView<T>::rows() const {
  return m_rows;
}

template <typename T>
inline typename Matrix2xView<T>::size_type Matrix2xView<T>::cols() const {
  return m_cols;
}

template <typename T> inline T *Matrix2xView<T>::data() { return m_data; }

template <typename T> inline const T *Matrix2xView<T>::data() const {
  return m_data;
}

template <typename T>
inline const T &Matrix2xView<T>::at(size_type i, size_type j) const {
  return *(m_data + (m_start_row + i) * m_orig_cols + (m_start_col + j));
}

template <typename T> inline T &Matrix2xView<T>::at(size_type i, size_type j) {
  return *(m_data + (m_start_row + i) * m_orig_cols + (m_start_col + j));
}

template <typename T>
inline const T &Matrix2xView<T>::operator()(size_type i, size_type j) const {
  return at(i, j);
}

template <typename T>
inline T &Matrix2xView<T>::operator()(size_type i, size_type j) {
  return at(i, j);
}

template <typename T> inline void Matrix2xView<T>::fill(const T &value) {
  for (size_type i = 0; i < m_rows; ++i) {
    T *row_begin = m_data + (m_start_row + i) * m_orig_cols + m_start_col;
    std::fill(row_begin, row_begin + m_cols, value);
  }
}

template <typename T>
template <typename F>
inline void Matrix2xView<T>::looped_elem_assign(Matrix2xView &acc, F &&f) {
  for (size_type i = 0; i < acc.rows(); ++i) {
    for (size_type j = 0; j < acc.cols(); ++j) {
      acc(i, j) = f(i, j);
    }
  }
}

template <typename T>
inline Matrix2xView<T> &
Matrix2xView<T>::matrix_add2_accum_into(const Matrix2xView &a,
                                        const Matrix2xView &b) {
  return matrix_add_accum_into({&a, &b});
}

template <typename T>
inline Matrix2xView<T> &
Matrix2xView<T>::matrix_sub2_accum_into(const Matrix2xView &a,
                                        const Matrix2xView &b) {
  return matrix_addsub_accum_into({&a}, {&b});
}

template <typename T>
inline Matrix2xView<T> &Matrix2xView<T>::matrix_add_accum_into(
    std::initializer_list<const Matrix2xView *> adds) {
  return matrix_addsub_accum_into(adds, {});
}

template <typename T>
inline Matrix2xView<T> &Matrix2xView<T>::matrix_sub_accum_into(
    std::initializer_list<const Matrix2xView *> subs) {
  return matrix_addsub_accum_into({}, subs);
}

template <typename T>
inline Matrix2xView<T> &
Matrix2xView<T>::matrix_addsub_accum_into(
    std::initializer_list<const Matrix2xView<T> *> adds,
    std::initializer_list<const Matrix2xView<T> *> subs) {
  looped_elem_assign(*this, [&](size_type i, size_type j) {
    T sum = static_cast<T>(0);

    for (const auto *a_view : adds) {
      sum += (*a_view)(i, j);
    }

    for (const auto *s_view : subs) {
      sum -= (*s_view)(i, j);
    }

    return sum;
  });

  return *this;
}

using Matrix2xmf = Matrix2x<mfloat>;
using Matrix2xmd = Matrix2x<mdouble>;
