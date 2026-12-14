"""Linear regression implemented from scratch with NumPy only."""
from __future__ import annotations

import numpy as np


class LinearRegressionScratch:
    """Batch gradient-descent linear regression.

    Features are standardized by this class using training-set statistics.
    An intercept column is added internally; the intercept is not scaled.
    """

    def __init__(self, learning_rate: float = 0.03, n_iterations: int = 3000):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if n_iterations <= 0:
            raise ValueError("n_iterations must be positive.")
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.theta = None
        self.mean_ = None
        self.std_ = None
        self.cost_history = []

    @staticmethod
    def hypothesis(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Return predictions h(X) = Xθ."""
        return X @ theta

    @staticmethod
    def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute MSE: (1/m) Σ(y_pred - y_true)²."""
        return float(np.mean((y_pred - y_true) ** 2))

    @staticmethod
    def _add_intercept(X: np.ndarray) -> np.ndarray:
        return np.c_[np.ones((X.shape[0], 1)), X]

    def _standardize_fit(self, X: np.ndarray) -> np.ndarray:
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_[self.std_ == 0] = 1.0
        return (X - self.mean_) / self.std_

    def _standardize_transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Call fit before predict.")
        return (X - self.mean_) / self.std_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionScratch":
        """Fit parameters with batch gradient descent."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be 2D and have the same number of rows as y.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values.")

        X_scaled = self._standardize_fit(X)
        X_design = self._add_intercept(X_scaled)
        m, n = X_design.shape
        self.theta = np.zeros(n, dtype=float)
        self.cost_history = []

        for _ in range(self.n_iterations):
            predictions = self.hypothesis(X_design, self.theta)
            errors = predictions - y
            gradient = (2.0 / m) * (X_design.T @ errors)
            self.theta -= self.learning_rate * gradient
            updated_predictions = self.hypothesis(X_design, self.theta)
            cost = self.mean_squared_error(y, updated_predictions)
            self.cost_history.append(cost)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.theta is None:
            raise RuntimeError("Model has not been trained. Call fit first.")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        X_scaled = self._standardize_transform(X)
        return self.hypothesis(self._add_intercept(X_scaled), self.theta)

    @property
    def intercept_(self) -> float:
        if self.theta is None:
            raise RuntimeError("Model has not been trained.")
        return float(self.theta[0])

    @property
    def coefficients_standardized_(self) -> np.ndarray:
        if self.theta is None:
            raise RuntimeError("Model has not been trained.")
        return self.theta[1:].copy()
