"""Quickstart: train the QNN regressor and compare with ridge.

Run from the repository root after ``pip install -e .`` (or with
``PYTHONPATH=src``):  python examples/quickstart.py
"""

from qnn_regressor import QNNRegressor, RidgeRegressor, make_dataset, train_test_split
from qnn_regressor.metrics import mean_squared_error, r2_score


def main() -> None:
    X, y = make_dataset("sine", n_samples=160, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, seed=7)

    qnn = QNNRegressor(layers=3, epochs=60, seed=42).fit(X_train, y_train)
    ridge = RidgeRegressor(alpha=1.0).fit(X_train, y_train)

    for name, model in (("QNN  ", qnn), ("Ridge", ridge)):
        pred = model.predict(X_test)
        print(f"{name}  test MSE={mean_squared_error(y_test, pred):.4f}  "
              f"test R2={r2_score(y_test, pred):.3f}")


if __name__ == "__main__":
    main()
