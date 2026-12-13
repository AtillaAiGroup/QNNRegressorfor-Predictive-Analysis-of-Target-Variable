"""Regression metrics, implemented from scratch."""

from __future__ import annotations

from typing import Sequence


def _check(y_true: Sequence[float], y_pred: Sequence[float]) -> int:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("at least one sample is required")
    return len(y_true)


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = _check(y_true, y_pred)
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / n


def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = _check(y_true, y_pred)
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Coefficient of determination. 1.0 is perfect; 0.0 equals the mean."""
    n = _check(y_true, y_pred)
    mean = sum(y_true) / n
    ss_tot = sum((a - mean) ** 2 for a in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot
