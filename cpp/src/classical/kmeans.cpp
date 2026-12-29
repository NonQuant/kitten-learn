#include <algorithm>
#include <kittenlearn/classical/kmeans.hpp>
#include <kittenlearn/detail/distance.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <limits>
#include <vector>
namespace kittenlearn::classical {
template <class T>
KMeans<T>::KMeans(Eigen::Index n_clusters, Eigen::Index max_iterations,
                  double tolerance, std::uint32_t seed, int n_init)
    : k_(n_clusters), max_iterations_(max_iterations), tolerance_(tolerance),
      seed_(seed), n_init_(n_init) {
  if (k_ <= 0 || k_ > std::numeric_limits<std::int32_t>::max() ||
      max_iterations_ <= 0 || !std::isfinite(tolerance_) || tolerance_ < 0 ||
      n_init_ <= 0)
    throw std::invalid_argument("invalid KMeans hyperparameters");
}
template <class T> KMeans<T> &KMeans<T>::fit(Input X) {
  detail::validate_features(X);
  if (k_ > X.rows())
    throw std::invalid_argument("n_clusters exceeds the sample count");
  const Eigen::MatrixXd columns = X.template cast<double>();
  std::vector<double> distances;
  Random rng(seed_);
  std::optional<State> best;
  for (int restart = 0; restart < n_init_; ++restart) {
    State current;
    current.centroids = initialize(X, columns, rng);
    for (Eigen::Index iteration = 0; iteration < max_iterations_; ++iteration) {
      auto labels = assign(columns, current.centroids, distances);
      MatRM<double> updated = MatRM<double>::Zero(k_, X.cols());
      std::vector<Eigen::Index> counts(static_cast<std::size_t>(k_), 0);
      for (Eigen::Index i = 0; i < labels.size(); ++i)
        ++counts[static_cast<std::size_t>(labels(i))];
      for (Eigen::Index i = 0; i < X.rows(); ++i)
        updated.row(labels(i)) +=
            X.row(i).template cast<double>() /
            static_cast<double>(counts[static_cast<std::size_t>(labels(i))]);
      for (Eigen::Index i = 0; i < k_; ++i)
        if (counts[static_cast<std::size_t>(i)] == 0)
          updated.row(i) = current.centroids.row(i).template cast<double>();
      MatRM<T> next = updated.template cast<T>();
      double shift = (next.template cast<double>() -
                      current.centroids.template cast<double>())
                         .rowwise()
                         .norm()
                         .maxCoeff();
      if (!next.allFinite() || !std::isfinite(shift))
        throw std::overflow_error("KMeans update overflow");
      current.centroids = std::move(next);
      current.n_iterations = iteration + 1;
      if (shift <= tolerance_)
        break;
    }
    current.labels = assign(columns, current.centroids, distances);
    for (double distance : distances)
      current.inertia += distance;
    if (!std::isfinite(current.inertia))
      throw std::overflow_error("KMeans inertia overflow");
    if (!best || current.inertia < best->inertia)
      best = std::move(current);
  }
  set_state(std::move(*best));
  return *this;
}
template <class T> Labels KMeans<T>::predict(Input X) const {
  const auto &s = state();
  detail::validate_feature_count(X, s.centroids.cols());
  std::vector<double> distances;
  return assign(X.template cast<double>(), s.centroids, distances);
}
template <class T> Labels KMeans<T>::fit_predict(Input X) {
  fit(X);
  return state().labels;
}
template <class T> const typename KMeans<T>::State &KMeans<T>::state() const {
  if (!state_)
    throw std::logic_error("KMeans must be fitted");
  return *state_;
}
template <class T> void KMeans<T>::set_state(State s) {
  detail::validate_features(s.centroids);
  detail::validate_labels(s.labels.size(), s.labels, static_cast<int>(k_));
  if (s.centroids.rows() != k_ || s.labels.size() < k_ || s.n_iterations <= 0 ||
      !std::isfinite(s.inertia) || s.inertia < 0)
    throw std::invalid_argument("invalid KMeans state");
  state_ = std::move(s);
}
// One centre at a time, so the working memory grows with the rows only.
template <class T>
Labels KMeans<T>::assign(const Eigen::MatrixXd &columns,
                         const MatRM<T> &centers,
                         std::vector<double> &nearest) {
  const auto rows = static_cast<std::size_t>(columns.rows());
  nearest.assign(rows, std::numeric_limits<double>::infinity());
  std::vector<double> distances(rows);
  Labels labels = Labels::Zero(columns.rows());
  for (Eigen::Index cluster = 0; cluster < centers.rows(); ++cluster) {
    detail::squared_distances_to<double>(
        columns, centers.row(cluster).template cast<double>(),
        distances.data());
    for (std::size_t i = 0; i < rows; ++i) {
      if (!std::isfinite(distances[i]))
        throw std::overflow_error("KMeans squared distances overflow");
      if (distances[i] < nearest[i]) {
        nearest[i] = distances[i];
        labels(static_cast<Eigen::Index>(i)) =
            static_cast<std::int32_t>(cluster);
      }
    }
  }
  return labels;
}
template <class T>
MatRM<T> KMeans<T>::initialize(Input X, const Eigen::MatrixXd &columns,
                               Random &rng) const {
  MatRM<T> centers(k_, X.cols());
  std::vector<double> nearest(static_cast<std::size_t>(X.rows()),
                              std::numeric_limits<double>::infinity());
  std::vector<double> distances(nearest.size());
  std::vector<bool> chosen(static_cast<std::size_t>(X.rows()), false);
  auto selected = static_cast<Eigen::Index>(
      rng.below(static_cast<std::uint64_t>(X.rows())));
  for (Eigen::Index cluster = 0; cluster < k_; ++cluster) {
    centers.row(cluster) = X.row(selected);
    chosen[static_cast<std::size_t>(selected)] = true;
    detail::squared_distances_to<double>(
        columns, X.row(selected).template cast<double>(), distances.data());
    for (std::size_t i = 0; i < nearest.size(); ++i) {
      if (!std::isfinite(distances[i]))
        throw std::overflow_error("KMeans initialization distances overflow");
      nearest[i] = std::min(nearest[i], distances[i]);
    }
    if (cluster + 1 == k_)
      break;
    // Scale weights to avoid overflowing their sum before sampling.
    double maximum = *std::max_element(nearest.begin(), nearest.end());
    if (maximum == 0) {
      selected = 0;
      while (chosen[static_cast<std::size_t>(selected)])
        ++selected;
    } else {
      // Draw a row with probability proportional to its squared distance.
      double total = 0;
      for (double value : nearest)
        total += value / maximum;
      double target = rng.uniform() * total;
      for (std::size_t i = 0; i < nearest.size() && target >= 0; ++i) {
        if (nearest[i] == 0)
          continue;
        selected = static_cast<Eigen::Index>(i);
        target -= nearest[i] / maximum;
      }
    }
  }
  return centers;
}

template class KMeans<float>;
template class KMeans<double>;
} // namespace kittenlearn::classical
