#pragma once
#include <algorithm>
#include <cmath>
#include <kittenlearn/core/types.hpp>
#include <limits>
#include <stdexcept>
namespace kittenlearn::detail {
template <class A, class B>
MatRM<double> squared_euclidean_distances(const Eigen::MatrixBase<A> &X,
                                          const Eigen::MatrixBase<B> &Y) {
  if (X.cols() != Y.cols())
    throw std::invalid_argument("distance feature counts must match");
  MatRM<double> distances(X.rows(), Y.rows());
  for (Eigen::Index i = 0; i < X.rows(); ++i)
    for (Eigen::Index j = 0; j < Y.rows(); ++j)
      distances(i, j) =
          (X.row(i).template cast<double>() - Y.row(j).template cast<double>())
              .squaredNorm();
  return distances;
}
// Squared distances from one point to every row. The column-major layout makes
// each pass contiguous, which is what lets the compiler vectorize it. Sums are
// kept in the input precision, so float data is compared four values at a time.
template <class T>
void squared_distances_to(
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &rows,
    const Eigen::Matrix<T, 1, Eigen::Dynamic> &point, T *out) {
  const Eigen::Index n = rows.rows(), d = rows.cols();
  std::fill(out, out + n, T(0));
  Eigen::Index k = 0;
  // Four columns per pass, to read and write `out` a quarter as often.
  for (; k + 4 <= d; k += 4) {
    const T *a = rows.col(k).data(), *b = rows.col(k + 1).data(),
            *c = rows.col(k + 2).data(), *e = rows.col(k + 3).data();
    const T p = point(k), q = point(k + 1), r = point(k + 2), t = point(k + 3);
    for (Eigen::Index i = 0; i < n; ++i) {
      const T w = a[i] - p, x = b[i] - q, y = c[i] - r, z = e[i] - t;
      out[i] += w * w + x * x + y * y + z * z;
    }
  }
  for (; k < d; ++k) {
    const T *a = rows.col(k).data();
    const T p = point(k);
    for (Eigen::Index i = 0; i < n; ++i)
      out[i] += (a[i] - p) * (a[i] - p);
  }
}
// Squared differences over the coordinates present in both rows, scaled by
// n_features / n_present so that distances with gaps stay comparable. A pair
// with no shared coordinate is infinitely far apart.
template <class A, class B>
MatRM<double> nan_squared_euclidean_distances(const Eigen::MatrixBase<A> &X,
                                              const Eigen::MatrixBase<B> &Y) {
  if (X.cols() != Y.cols())
    throw std::invalid_argument("distance feature counts must match");
  MatRM<double> distances(X.rows(), Y.rows());
  for (Eigen::Index i = 0; i < X.rows(); ++i)
    for (Eigen::Index j = 0; j < Y.rows(); ++j) {
      double sum = 0;
      Eigen::Index present = 0;
      for (Eigen::Index k = 0; k < X.cols(); ++k) {
        const double difference =
            static_cast<double>(X(i, k)) - static_cast<double>(Y(j, k));
        if (std::isnan(difference))
          continue;
        sum += difference * difference;
        ++present;
      }
      distances(i, j) = present == 0 ? std::numeric_limits<double>::infinity()
                                     : sum * static_cast<double>(X.cols()) /
                                           static_cast<double>(present);
    }
  return distances;
}
} // namespace kittenlearn::detail
