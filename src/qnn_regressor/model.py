"""Variational quantum neural network (QNN) regressor.

Architecture (one qubit per input feature)
------------------------------------------
For each of ``layers`` variational layers:

1. **Angle encoding with data re-uploading** -- feature ``x_q`` (standardised)
   is encoded as ``Ry(angle_q)`` with ``angle_q = (pi/2) * tanh(x_q / 1.5)``.
   Re-encoding in every layer is what lets a shallow circuit represent
   genuinely nonlinear functions (it enriches the Fourier spectrum of the
   model, cf. Schuld et al., *The effect of data encoding on the expressive
   power of variational quantum machine learning models*, Phys. Rev. A 2021).
2. **Trainable rotations** -- ``Ry(theta)`` then ``Rz(phi)`` on every qubit.
3. **Entanglement** -- a CNOT ring ``0->1, 1->2, ..., (n-1)->0``.

Read-out: the mean expectation value of Z over all qubits, ``z in [-1, 1]``,
followed by a classical affine head ``y_hat = scale * z + bias`` (scale and
bias are trainable).  Features and target are standardised internally;
predictions are returned in the original target units.

Training
--------
Mini-batch Adam on mean-squared error.  Gradients of the quantum parameters
use the **parameter-shift rule**: for a rotation gate ``exp(-i theta P / 2)``
with Pauli ``P``,

    d<Z>/d theta = ( f(theta + pi/2) - f(theta - pi/2) ) / 2

exactly (no finite-difference error).  This is the same rule that would be
used on real quantum hardware, where back-propagation through the state is
impossible.  Scale/bias gradients are analytic.

Honest scope: this runs on an exact classical statevector simulator.  It
demonstrates the variational-QML training loop end to end; it does **not**
demonstrate quantum advantage, and for the small problems here a classical
model is faster.  See ``docs/benchmarks.md``.
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence

from . import simulator as sim
from .metrics import r2_score


class _Adam:
    """Adam optimiser (Kingma & Ba, 2015), from scratch."""

    def __init__(self, size: int, lr: float = 0.05, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [0.0] * size
        self.v = [0.0] * size
        self.t = 0

    def step(self, params: List[float], grads: Sequence[float]) -> List[float]:
        self.t += 1
        out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            out.append(p - self.lr * m_hat / (math.sqrt(v_hat) + self.eps))
        return out


class QNNRegressor:
    """Variational QNN regressor; one qubit per feature.

    Parameters
    ----------
    layers: number of variational layers (encoding + rotations + CNOT ring).
    epochs: full-batch Adam epochs.
    lr: Adam learning rate.
    seed: seed for parameter initialisation and batch shuffling
        (fully deterministic).
    batch_size: mini-batch size for Adam (``>= n_samples`` = full batch).
    """

    def __init__(self, layers: int = 3, epochs: int = 60, lr: float = 0.08,
                 seed: int = 42, batch_size: int = 30) -> None:
        if layers < 1:
            raise ValueError("layers must be >= 1")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if lr <= 0:
            raise ValueError("lr must be > 0")
        self.layers, self.epochs, self.lr, self.seed = layers, epochs, lr, seed
        self.batch_size = batch_size
        self.loss_history_: List[float] = []
        self.n_qubits_: int = 0
        self.params_: List[float] = []  # quantum angles, then [scale, bias]
        self._x_mean: List[float] = []
        self._x_std: List[float] = []
        self._y_mean = 0.0
        self._y_std = 1.0

    # -- circuit ---------------------------------------------------------
    def _n_quantum_params(self, n_qubits: int) -> int:
        return self.layers * n_qubits * 2  # Ry + Rz per qubit per layer

    def _circuit_output(self, angles: Sequence[float], qparams: Sequence[float]) -> float:
        """Mean <Z> for one encoded sample. ``angles`` are encoding angles."""
        n = len(angles)
        state = sim.zero_state(n)
        idx = 0
        for _layer in range(self.layers):
            for q in range(n):
                # Data re-uploading encoding Ry(angle) followed by trainable
                # Ry(theta) is exactly Ry(angle + theta); merged for speed.
                sim.apply_ry(state, n, q, angles[q] + qparams[idx]); idx += 1
                sim.apply_rz(state, n, q, qparams[idx]); idx += 1
            if n > 1:  # CNOT ring entanglement
                for q in range(n):
                    sim.apply_cnot(state, n, q, (q + 1) % n)
        return sim.mean_expectation_z(state, n)

    @staticmethod
    def _encode(x_std: Sequence[float]) -> List[float]:
        return [(math.pi / 2.0) * math.tanh(v / 1.5) for v in x_std]

    # -- sklearn-flavoured API ------------------------------------------
    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "QNNRegressor":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and equally long")
        n_features = len(X[0])
        if n_features < 1 or any(len(row) != n_features for row in X):
            raise ValueError("all rows of X must have the same non-zero length")
        self.n_qubits_ = n_features
        n = len(X)
        self._x_mean = [sum(row[j] for row in X) / n for j in range(n_features)]
        self._x_std = []
        for j in range(n_features):
            var = sum((row[j] - self._x_mean[j]) ** 2 for row in X) / n
            self._x_std.append(math.sqrt(var) or 1.0)
        self._y_mean = sum(y) / n
        y_var = sum((v - self._y_mean) ** 2 for v in y) / n
        self._y_std = math.sqrt(y_var) or 1.0

        encoded = [
            self._encode([(row[j] - self._x_mean[j]) / self._x_std[j]
                          for j in range(n_features)])
            for row in X
        ]
        y_std = [(v - self._y_mean) / self._y_std for v in y]

        rng = random.Random(self.seed)
        n_q = self._n_quantum_params(n_features)
        params = [rng.uniform(-0.3, 0.3) for _ in range(n_q)] + [1.0, 0.0]
        adam = _Adam(len(params), lr=self.lr)
        shift = math.pi / 2.0
        self.loss_history_ = []

        order = list(range(n))
        for _epoch in range(self.epochs):
            rng.shuffle(order)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, self.batch_size):
                batch = order[start:start + self.batch_size]
                m = len(batch)
                enc_b = [encoded[i] for i in batch]
                y_b = [y_std[i] for i in batch]
                qparams, scale, bias = params[:n_q], params[n_q], params[n_q + 1]
                z = [self._circuit_output(a, qparams) for a in enc_b]
                errors = [scale * zi + bias - yi for zi, yi in zip(z, y_b)]
                epoch_loss += sum(e * e for e in errors)
                seen += m
                grads = [0.0] * len(params)
                grads[n_q] = 2.0 * sum(e * zi for e, zi in zip(errors, z)) / m
                grads[n_q + 1] = 2.0 * sum(errors) / m
                for k in range(n_q):
                    plus = list(qparams); plus[k] += shift
                    minus = list(qparams); minus[k] -= shift
                    dz = [
                        (self._circuit_output(a, plus)
                         - self._circuit_output(a, minus)) / 2.0
                        for a in enc_b
                    ]
                    grads[k] = 2.0 * scale * sum(
                        e * d for e, d in zip(errors, dz)) / m
                params = adam.step(params, grads)
            self.loss_history_.append(epoch_loss / seen)

        self.params_ = params
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> List[float]:
        if not self.params_:
            raise RuntimeError("model is not fitted yet; call fit() first")
        n_q = self._n_quantum_params(self.n_qubits_)
        qparams, scale, bias = self.params_[:n_q], self.params_[n_q], self.params_[n_q + 1]
        out = []
        for row in X:
            if len(row) != self.n_qubits_:
                raise ValueError(
                    f"expected {self.n_qubits_} features, got {len(row)}")
            angles = self._encode(
                [(row[j] - self._x_mean[j]) / self._x_std[j]
                 for j in range(self.n_qubits_)])
            z = self._circuit_output(angles, qparams)
            out.append((scale * z + bias) * self._y_std + self._y_mean)
        return out

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        """R^2 score on (X, y)."""
        return r2_score(list(y), self.predict(X))
