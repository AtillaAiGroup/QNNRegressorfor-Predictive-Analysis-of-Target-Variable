"""Ridge regression baseline, from scratch (normal equations).

Features are standardised; the intercept is not penalised.  The linear
system is solved by Gaussian elimination with partial pivoting -- no NumPy.
"""

from __future__ import annotations

import math
from typing import List, Sequence

from .metrics import r2_score


def _solve(A: List[List[float]], b: List[float]) -> List[float]:
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-12:
            raise ValueError("singular matrix; increase alpha")
        M[col], M[pivot] = M[pivot], M[col]
        for r in range(col + 1, n):
            factor = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= factor * M[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


class RidgeRegressor:
    """L2-regularised linear regression. ``alpha`` is the penalty strength."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = alpha
        self.coef_: List[float] = []
        self.intercept_ = 0.0
        self._mean: List[float] = []
        self._std: List[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "RidgeRegressor":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and equally long")
        n, p = len(X), len(X[0])
        if p < 1 or any(len(row) != p for row in X):
            raise ValueError("all rows of X must have the same non-zero length")
        self._mean = [sum(row[j] for row in X) / n for j in range(p)]
        self._std = []
        for j in range(p):
            var = sum((row[j] - self._mean[j]) ** 2 for row in X) / n
            self._std.append(math.sqrt(var) or 1.0)
        Xs = [[(row[j] - self._mean[j]) / self._std[j] for j in range(p)] for row in X]
        y_mean = sum(y) / n
        yc = [v - y_mean for v in y]
        # Normal equations (X^T X + alpha I) w = X^T y_c
        A = [[sum(Xs[i][a] * Xs[i][b] for i in range(n)) + (self.alpha if a == b else 0.0)
              for b in range(p)] for a in range(p)]
        rhs = [sum(Xs[i][a] * yc[i] for i in range(n)) for a in range(p)]
        self.coef_ = _solve(A, rhs)
        self.intercept_ = y_mean
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> List[float]:
        if not self.coef_:
            raise RuntimeError("model is not fitted yet; call fit() first")
        out = []
        for row in X:
            if len(row) != len(self.coef_):
                raise ValueError(f"expected {len(self.coef_)} features, got {len(row)}")
            out.append(self.intercept_ + sum(
                w * (row[j] - self._mean[j]) / self._std[j]
                for j, w in enumerate(self.coef_)))
        return out

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(list(y), self.predict(X))
