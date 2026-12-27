#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <deque>
#include <kittenlearn/classical/logistic_regression.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <kittenlearn/ops.hpp>
#include <limits>
#include <vector>
namespace kittenlearn::classical {
namespace {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

void validate_l2(double l2) {
  if (!std::isfinite(l2) || l2 < 0)
    throw std::invalid_argument("l2 must be finite and non-negative");
}

// Minimum-norm least squares. Columns are brought to unit length first, so that
// the rank threshold does not drop a feature only because its unit is small.
Matrix least_squares(Matrix X, const Matrix &y, double epsilon) {
  Vector scale = X.colwise().norm();
  scale = (scale.array() > 0).select(scale, 1.0);
  X.array().rowwise() /= scale.transpose().array();
  Eigen::CompleteOrthogonalDecomposition<Matrix> decomposition;
  decomposition.setThreshold(4 * epsilon);
  Matrix coef = decomposition.compute(X).solve(y);
  coef.array().colwise() /= scale.array();
  return coef;
}

// Multinomial cross-entropy plus the L2 penalty. The parameters are the weights
// column by column, one column per class, then one intercept per class.
class SoftmaxLoss {
public:
  SoftmaxLoss(Matrix X, const Labels &y, int n_classes, double l2)
      : X_(std::move(X)), y_(y), classes_(n_classes), l2_(l2) {}

  Eigen::Index size() const { return (X_.cols() + 1) * classes_; }

  double operator()(const Vector &parameters, Vector &gradient) const {
    const auto features = X_.cols(), rows = X_.rows();
    Eigen::Map<const Matrix> coef(parameters.data(), features, classes_);
    Matrix p = X_ * coef;
    p.rowwise() += parameters.tail(classes_).transpose();
    const Vector highest = p.rowwise().maxCoeff();
    p = (p.colwise() - highest).array().exp();
    const Vector total = p.rowwise().sum();
    p.array().colwise() /= total.array();
    double loss = 0;
    for (Eigen::Index i = 0; i < rows; ++i) {
      loss -= std::log(std::max(p(i, y_(i)), 1e-300));
      p(i, y_(i)) -= 1;
    }
    gradient.resize(size());
    Eigen::Map<Matrix> coef_gradient(gradient.data(), features, classes_);
    coef_gradient.noalias() = X_.transpose() * p;
    coef_gradient = coef_gradient / static_cast<double>(rows) + l2_ * coef;
    gradient.tail(classes_) =
        p.colwise().sum().transpose() / static_cast<double>(rows);
    return loss / static_cast<double>(rows) + l2_ / 2 * coef.squaredNorm();
  }

private:
  Matrix X_;
  Labels y_;
  int classes_;
  double l2_;
};

// L-BFGS with a backtracking line search, until no gradient entry exceeds tol.
Vector minimize(const SoftmaxLoss &loss, int max_iter, double tol) {
  constexpr std::size_t memory = 10;
  Vector x = Vector::Zero(loss.size()), gradient, next, next_gradient;
  double value = loss(x, gradient);
  std::deque<std::pair<Vector, Vector>> history;
  for (int i = 0; i < max_iter && gradient.cwiseAbs().maxCoeff() > tol; ++i) {
    Vector direction = gradient;
    std::vector<double> weights(history.size());
    for (std::size_t k = history.size(); k-- > 0;) {
      const auto &[s, d] = history[k];
      weights[k] = s.dot(direction) / s.dot(d);
      direction -= weights[k] * d;
    }
    if (!history.empty()) {
      const auto &[s, d] = history.back();
      direction *= s.dot(d) / d.squaredNorm();
    }
    for (std::size_t k = 0; k < history.size(); ++k) {
      const auto &[s, d] = history[k];
      direction += (weights[k] - d.dot(direction) / s.dot(d)) * s;
    }
    const double slope = gradient.dot(direction);
    double step = history.empty() ? std::min(1.0, 1.0 / gradient.norm()) : 1.0;
    double next_value;
    while (true) {
      next = x - step * direction;
      next_value = loss(next, next_gradient);
      if (next_value <= value - 1e-4 * step * slope)
        break;
      step /= 2;
      // The loss cannot be lowered any further at this precision.
      if (step < 1e-12)
        return x;
    }
    Vector s = next - x, d = next_gradient - gradient;
    if (s.dot(d) > std::numeric_limits<double>::min()) {
      history.emplace_back(std::move(s), std::move(d));
      if (history.size() > memory)
        history.pop_front();
    }
    x.swap(next);
    gradient.swap(next_gradient);
    value = next_value;
  }
  return x;
}
} // namespace

template <class T> LinearRegression<T>::LinearRegression(T l2) : l2_(l2) {
  validate_l2(l2_);
}
template <class T>
LinearRegression<T> &LinearRegression<T>::fit(Input X, Input y) {
  detail::validate_supervised(X, y);
  // Centring takes the intercept, which is not penalised, out of the system.
  Matrix features = X.template cast<double>();
  Matrix targets = y.template cast<double>();
  const Eigen::RowVectorXd feature_mean = features.colwise().mean();
  const Eigen::RowVectorXd target_mean = targets.colwise().mean();
  features.rowwise() -= feature_mean;
  targets.rowwise() -= target_mean;
  Matrix coef;
  if (l2_ > 0) {
    Matrix system = features.transpose() * features;
    system.diagonal().array() +=
        static_cast<double>(y.size()) * static_cast<double>(l2_) / 2;
    coef = system.ldlt().solve(features.transpose() * targets);
  } else {
    coef = least_squares(std::move(features), targets,
                         std::numeric_limits<T>::epsilon());
  }
  const Matrix intercept = target_mean - feature_mean * coef;
  set_state({coef.template cast<T>(), intercept.template cast<T>()});
  return *this;
}
template <class T> MatRM<T> LinearRegression<T>::predict(Input X) const {
  const auto &s = state();
  detail::validate_feature_count(X, s.coef.rows());
  return (X * s.coef).rowwise() + s.intercept.row(0);
}
template <class T>
const typename LinearRegression<T>::State &LinearRegression<T>::state() const {
  if (!state_)
    throw std::logic_error("LinearRegression must be fitted");
  return *state_;
}
template <class T> void LinearRegression<T>::set_state(State s) {
  detail::validate_features(s.coef);
  detail::validate_features(s.intercept);
  if (s.intercept.rows() != 1 || s.intercept.cols() != s.coef.cols())
    throw std::invalid_argument("invalid linear regression state");
  state_ = std::move(s);
}

template <class T>
LogisticRegression<T>::LogisticRegression(int max_iter, T tol, T l2)
    : max_iter_(max_iter), tol_(tol), l2_(l2) {
  if (max_iter_ <= 0 || !std::isfinite(tol_) || tol_ <= 0)
    throw std::invalid_argument("max_iter and tol must be positive");
  validate_l2(l2_);
}
template <class T>
LogisticRegression<T> &
LogisticRegression<T>::fit(Input X, const Eigen::Ref<const Labels> &y,
                           int n_classes) {
  detail::validate_features(X);
  detail::validate_labels(X.rows(), y, n_classes);
  if (n_classes < 2)
    throw std::invalid_argument(
        "LogisticRegression requires at least two classes");
  const SoftmaxLoss loss(X.template cast<double>(), y, n_classes, l2_);
  const Vector parameters = minimize(loss, max_iter_, tol_);
  Eigen::Map<const Matrix> coef(parameters.data(), X.cols(), n_classes);
  set_state({coef.template cast<T>(),
             parameters.tail(n_classes).transpose().template cast<T>(),
             n_classes});
  return *this;
}
template <class T>
MatRM<T> LogisticRegression<T>::predict_proba(Input X) const {
  const auto &s = state();
  detail::validate_feature_count(X, s.coef.rows());
  MatRM<T> logits = (X * s.coef).rowwise() + s.intercept.row(0);
  NoGradGuard guard;
  return softmax(Tensor<T>(logits)).eigen();
}
template <class T> Labels LogisticRegression<T>::predict(Input X) const {
  auto p = predict_proba(X);
  Labels result(X.rows());
  for (Eigen::Index i = 0; i < X.rows(); ++i) {
    Eigen::Index label;
    p.row(i).maxCoeff(&label);
    result(i) = static_cast<std::int32_t>(label);
  }
  return result;
}
template <class T>
const typename LogisticRegression<T>::State &
LogisticRegression<T>::state() const {
  if (!state_)
    throw std::logic_error("LogisticRegression must be fitted");
  return *state_;
}
template <class T> void LogisticRegression<T>::set_state(State s) {
  detail::validate_features(s.coef);
  detail::validate_features(s.intercept);
  if (s.n_classes < 2 || s.coef.cols() != s.n_classes ||
      s.intercept.rows() != 1 || s.intercept.cols() != s.n_classes)
    throw std::invalid_argument("invalid logistic regression state");
  state_ = std::move(s);
}

template class LinearRegression<float>;
template class LinearRegression<double>;
template class LogisticRegression<float>;
template class LogisticRegression<double>;
} // namespace kittenlearn::classical
