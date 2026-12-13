import math

import pytest

from qnn_regressor import QNNRegressor, make_dataset, train_test_split
from qnn_regressor.metrics import mean_squared_error, r2_score


def test_parameter_shift_matches_finite_difference():
    """The exact parameter-shift gradient must agree with central differences."""
    model = QNNRegressor(layers=2)
    angles = [0.4, -0.7, 0.1]
    params = [0.2, -0.5, 0.9, 0.1, -0.3, 0.6, 0.8, -0.2, 0.4, -0.9, 0.3, 0.5]
    eps = 1e-6
    for k in (0, 3, 7, 11):
        plus = list(params); plus[k] += math.pi / 2
        minus = list(params); minus[k] -= math.pi / 2
        shift_grad = (model._circuit_output(angles, plus)
                      - model._circuit_output(angles, minus)) / 2
        plus = list(params); plus[k] += eps
        minus = list(params); minus[k] -= eps
        fd_grad = (model._circuit_output(angles, plus)
                   - model._circuit_output(angles, minus)) / (2 * eps)
        assert shift_grad == pytest.approx(fd_grad, abs=1e-5)


def test_circuit_output_bounded():
    model = QNNRegressor(layers=3)
    out = model._circuit_output([0.5, -1.0, 0.2], [0.3] * 18)
    assert -1.0 <= out <= 1.0


def test_qnn_learns_sine():
    X, y = make_dataset("sine", n_samples=160, seed=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, seed=7)
    model = QNNRegressor(layers=3, epochs=60, seed=42).fit(X_tr, y_tr)
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert model.score(X_te, y_te) > 0.65  # measured ~0.84; margin for safety
    assert mean_squared_error(y_te, model.predict(X_te)) < 0.25


def test_qnn_deterministic_same_seed():
    X, y = make_dataset("radial", n_samples=60, seed=1)
    a = QNNRegressor(epochs=5, seed=3).fit(X, y)
    b = QNNRegressor(epochs=5, seed=3).fit(X, y)
    assert a.params_ == b.params_
    assert a.predict(X[:4]) == b.predict(X[:4])


def test_predict_before_fit_and_bad_shapes():
    model = QNNRegressor(epochs=2)
    with pytest.raises(RuntimeError):
        model.predict([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        model.fit([], [])
    with pytest.raises(ValueError):
        model.fit([[1.0, 2.0], [1.0]], [1.0, 2.0])
    model.fit([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        model.predict([[1.0, 2.0, 3.0]])


def test_single_feature_model():
    X = [[i / 10.0] for i in range(-10, 11)]
    y = [math.sin(row[0]) for row in X]
    model = QNNRegressor(layers=2, epochs=30, seed=0, batch_size=7).fit(X, y)
    assert r2_score(y, model.predict(X)) > 0.5
