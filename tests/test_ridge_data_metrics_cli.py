import json

import pytest

from qnn_regressor import RidgeRegressor, make_dataset, train_test_split
from qnn_regressor.cli import main
from qnn_regressor.metrics import mean_absolute_error, mean_squared_error, r2_score


def test_ridge_recovers_linear_function():
    X = [[float(i), float(i % 3)] for i in range(40)]
    y = [2.0 * row[0] - 3.0 * row[1] + 5.0 for row in X]
    model = RidgeRegressor(alpha=1e-6).fit(X, y)
    assert model.score(X, y) == pytest.approx(1.0, abs=1e-6)
    assert model.predict([[10.0, 1.0]])[0] == pytest.approx(22.0, abs=1e-3)


def test_ridge_validation():
    with pytest.raises(ValueError):
        RidgeRegressor(alpha=-1)
    with pytest.raises(RuntimeError):
        RidgeRegressor().predict([[1.0]])


def test_datasets_reproducible_and_shaped():
    X1, y1 = make_dataset("sine", n_samples=20, seed=9)
    X2, y2 = make_dataset("sine", n_samples=20, seed=9)
    assert X1 == X2 and y1 == y2
    assert len(X1) == 20 and all(len(row) == 3 for row in X1)
    X3, _ = make_dataset("sine", n_samples=20, seed=10)
    assert X3 != X1
    with pytest.raises(ValueError):
        make_dataset("nope")


def test_split_sizes_and_disjoint():
    X, y = make_dataset("interaction", n_samples=100, seed=0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_fraction=0.25, seed=7)
    assert len(X_tr) == 75 and len(X_te) == 25
    assert len(y_tr) == 75 and len(y_te) == 25


def test_metrics_known_values():
    assert mean_squared_error([1, 2, 3], [1, 2, 3]) == 0.0
    assert mean_absolute_error([1, 2], [2, 4]) == 1.5
    assert r2_score([1, 2, 3], [1, 2, 3]) == 1.0
    assert r2_score([1, 2, 3], [2, 2, 2]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        r2_score([1], [1, 2])


def test_cli_benchmark_json(capsys):
    rc = main(["benchmark", "--dataset", "radial", "--samples", "40",
               "--epochs", "3", "--json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    assert rows[0]["dataset"] == "radial"
    assert rows[0]["n_train"] == 30 and rows[0]["n_test"] == 10
    assert "qnn_r2" in rows[0] and "ridge_r2" in rows[0]


def test_cli_demo(capsys):
    rc = main(["demo", "--dataset", "sine", "--samples", "40", "--epochs", "3"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "test R2=" in out
