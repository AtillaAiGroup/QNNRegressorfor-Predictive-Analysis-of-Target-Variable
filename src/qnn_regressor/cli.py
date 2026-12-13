"""Command-line interface: ``python -m qnn_regressor <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .benchmark import format_markdown, run_benchmark
from .data import DATASET_NAMES, make_dataset, train_test_split
from .metrics import mean_squared_error, r2_score
from .model import QNNRegressor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qnn-regressor",
        description="Variational quantum neural network regressor "
                    "(exact statevector simulation, stdlib only).")
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("benchmark", help="QNN vs ridge on synthetic datasets")
    bench.add_argument("--dataset", choices=list(DATASET_NAMES), default=None,
                       help="single dataset (default: all three)")
    bench.add_argument("--samples", type=int, default=160)
    bench.add_argument("--epochs", type=int, default=60)
    bench.add_argument("--layers", type=int, default=3)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--json", action="store_true", help="emit JSON instead of a table")

    demo = sub.add_parser("demo", help="train on one dataset and show sample predictions")
    demo.add_argument("--dataset", choices=list(DATASET_NAMES), default="sine")
    demo.add_argument("--samples", type=int, default=160)
    demo.add_argument("--epochs", type=int, default=60)
    demo.add_argument("--layers", type=int, default=3)
    demo.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "benchmark":
        rows = run_benchmark(
            datasets=[args.dataset] if args.dataset else None,
            n_samples=args.samples, epochs=args.epochs,
            layers=args.layers, seed=args.seed)
        print(json.dumps(rows, indent=2) if args.json else format_markdown(rows))
        return 0
    # demo
    X, y = make_dataset(args.dataset, n_samples=args.samples, seed=args.seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, seed=7)
    model = QNNRegressor(layers=args.layers, epochs=args.epochs, seed=args.seed)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    print(f"dataset={args.dataset} train={len(X_tr)} test={len(X_te)} "
          f"qubits={model.n_qubits_} layers={args.layers}")
    print(f"train loss (standardised MSE): first={model.loss_history_[0]:.4f} "
          f"last={model.loss_history_[-1]:.4f}")
    print(f"test MSE={mean_squared_error(y_te, pred):.4f}  "
          f"test R2={r2_score(y_te, pred):.3f}")
    print("first 5 test predictions (actual -> predicted):")
    for actual, p in list(zip(y_te, pred))[:5]:
        print(f"  {actual:+.3f} -> {p:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
