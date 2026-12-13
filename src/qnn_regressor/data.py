"""Seeded synthetic regression datasets with known ground truth.

Every dataset is a deterministic function of its seed (``random.Random``),
so benchmark numbers in the README can be reproduced exactly.  These are
*synthetic* problems chosen to be nonlinear enough that a purely linear
model is visibly limited; they say nothing about performance on real data.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

Dataset = Tuple[List[List[float]], List[float]]

DATASET_NAMES = ("sine", "interaction", "radial")


def make_dataset(
    name: str, n_samples: int = 160, seed: int = 42, noise: float = 0.05
) -> Dataset:
    """Generate one of ``DATASET_NAMES`` with 3 features in roughly [-1, 1].

    - ``sine``:        y = sin(pi*x1) + 0.5*cos(pi*x2) + 0.3*x3^2
    - ``interaction``: y = sin(pi*x1*x2) + (x3 - 0.5)^2 + 0.4*x1
    - ``radial``:      y = exp(-(x1^2 + x2^2)) + 0.5*sin(2*x3)

    Gaussian noise with standard deviation ``noise`` is added to ``y``.
    """
    if name not in DATASET_NAMES:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASET_NAMES}")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    rng = random.Random(seed)
    X: List[List[float]] = []
    y: List[float] = []
    for _ in range(n_samples):
        x1, x2, x3 = (rng.uniform(-1.0, 1.0) for _ in range(3))
        if name == "sine":
            target = math.sin(math.pi * x1) + 0.5 * math.cos(math.pi * x2) + 0.3 * x3 * x3
        elif name == "interaction":
            target = math.sin(math.pi * x1 * x2) + (x3 - 0.5) ** 2 + 0.4 * x1
        else:  # radial
            target = math.exp(-(x1 * x1 + x2 * x2)) + 0.5 * math.sin(2.0 * x3)
        X.append([x1, x2, x3])
        y.append(target + rng.gauss(0.0, noise))
    return X, y


def train_test_split(
    X: List[List[float]], y: List[float], test_fraction: float = 0.25, seed: int = 7
) -> Tuple[List[List[float]], List[List[float]], List[float], List[float]]:
    """Seeded shuffle split. Returns (X_train, X_test, y_train, y_test)."""
    if len(X) != len(y) or not X:
        raise ValueError("X and y must be non-empty and equally long")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    n_test = max(1, round(len(X) * test_fraction))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return (
        [X[i] for i in train_idx],
        [X[i] for i in test_idx],
        [y[i] for i in train_idx],
        [y[i] for i in test_idx],
    )
