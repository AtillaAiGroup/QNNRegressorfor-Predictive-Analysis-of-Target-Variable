"""Regenerate benchmarks/results.json and print the README table.

Usage (repo root):  PYTHONPATH=src python benchmarks/run_benchmark.py
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from qnn_regressor.benchmark import format_markdown, run_benchmark  # noqa: E402


def main() -> None:
    rows = run_benchmark()  # defaults: 160 samples, 60 epochs, 3 layers, seed 42
    out = pathlib.Path(__file__).with_name("results.json")
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(format_markdown(rows))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
