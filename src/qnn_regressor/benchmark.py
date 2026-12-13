"""Reproducible QNN-vs-ridge benchmark on the seeded synthetic datasets."""

from __future__ import annotations

import time
from typing import Dict, List

from .data import DATASET_NAMES, make_dataset, train_test_split
from .metrics import mean_absolute_error, mean_squared_error, r2_score
from .model import QNNRegressor
from .ridge import RidgeRegressor


def run_benchmark(
    datasets: List[str] | None = None,
    n_samples: int = 160,
    epochs: int = 60,
    layers: int = 3,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Train both models on each dataset; return one result dict per dataset.

    Data seed is ``seed``, split seed is fixed at 7, model seed is ``seed`` --
    so a given argument set reproduces the exact same numbers everywhere.
    """
    rows: List[Dict[str, object]] = []
    for name in datasets or list(DATASET_NAMES):
        X, y = make_dataset(name, n_samples=n_samples, seed=seed)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_fraction=0.25, seed=7)

        start = time.perf_counter()
        qnn = QNNRegressor(layers=layers, epochs=epochs, seed=seed).fit(X_tr, y_tr)
        qnn_seconds = time.perf_counter() - start
        qnn_pred = qnn.predict(X_te)

        start = time.perf_counter()
        ridge = RidgeRegressor(alpha=1.0).fit(X_tr, y_tr)
        ridge_seconds = time.perf_counter() - start
        ridge_pred = ridge.predict(X_te)

        rows.append({
            "dataset": name,
            "n_train": len(X_tr),
            "n_test": len(X_te),
            "qnn_mse": mean_squared_error(y_te, qnn_pred),
            "qnn_mae": mean_absolute_error(y_te, qnn_pred),
            "qnn_r2": r2_score(y_te, qnn_pred),
            "qnn_seconds": qnn_seconds,
            "ridge_mse": mean_squared_error(y_te, ridge_pred),
            "ridge_mae": mean_absolute_error(y_te, ridge_pred),
            "ridge_r2": r2_score(y_te, ridge_pred),
            "ridge_seconds": ridge_seconds,
        })
    return rows


def format_markdown(rows: List[Dict[str, object]]) -> str:
    lines = [
        "| Dataset | QNN MSE | QNN R² | Ridge MSE | Ridge R² |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['qnn_mse']:.4f} | {r['qnn_r2']:.3f} "
            f"| {r['ridge_mse']:.4f} | {r['ridge_r2']:.3f} |"
        )
    return "\n".join(lines)
