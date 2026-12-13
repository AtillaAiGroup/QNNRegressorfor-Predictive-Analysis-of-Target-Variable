"""Exact statevector simulator for small qubit registers (stdlib only).

Qubit ordering convention
-------------------------
Qubit ``0`` is the *most significant* qubit: in a basis index ``i`` of an
``n``-qubit register, qubit ``q`` corresponds to bit ``1 << (n - 1 - q)``.
So for two qubits the basis order is ``|00>, |01>, |10>, |11>`` where the
first symbol is qubit 0.

This is an exact, noiseless simulator intended for teaching and small
variational models.  Memory and time grow as ``2**n``; it is not a
replacement for hardware or for optimised simulators (Qiskit, PennyLane,
Cirq) beyond roughly a dozen qubits.
"""

from __future__ import annotations

import cmath
import math
from typing import List, Sequence, Tuple

State = List[complex]
Matrix2 = Tuple[Tuple[complex, complex], Tuple[complex, complex]]


def zero_state(n_qubits: int) -> State:
    """Return the |0...0> state for ``n_qubits`` qubits."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    state: State = [0j] * (1 << n_qubits)
    state[0] = 1.0 + 0j
    return state


def _bit(n_qubits: int, qubit: int) -> int:
    if not 0 <= qubit < n_qubits:
        raise ValueError(f"qubit {qubit} out of range for {n_qubits} qubits")
    return 1 << (n_qubits - 1 - qubit)


def apply_single(state: State, n_qubits: int, qubit: int, matrix: Matrix2) -> State:
    """Apply a 2x2 unitary ``matrix`` to ``qubit`` in place; returns state."""
    bit = _bit(n_qubits, qubit)
    (a, b), (c, d) = matrix
    for i in range(len(state)):
        if i & bit:
            continue
        j = i | bit
        amp0, amp1 = state[i], state[j]
        state[i] = a * amp0 + b * amp1
        state[j] = c * amp0 + d * amp1
    return state


def rx(theta: float) -> Matrix2:
    """Rotation about the x-axis: exp(-i theta X / 2)."""
    co, si = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return ((co, -1j * si), (-1j * si, co))


def ry(theta: float) -> Matrix2:
    """Rotation about the y-axis: exp(-i theta Y / 2)."""
    co, si = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return ((co, -si), (si, co))


def rz(theta: float) -> Matrix2:
    """Rotation about the z-axis: exp(-i theta Z / 2)."""
    return ((cmath.exp(-0.5j * theta), 0j), (0j, cmath.exp(0.5j * theta)))


def hadamard() -> Matrix2:
    s = 1.0 / math.sqrt(2.0)
    return ((s, s), (s, -s))


def apply_rx(state: State, n_qubits: int, qubit: int, theta: float) -> State:
    bit = _bit(n_qubits, qubit)
    co, k = math.cos(theta / 2.0), -1j * math.sin(theta / 2.0)
    for i in range(len(state)):
        if i & bit:
            continue
        j = i | bit
        a0, a1 = state[i], state[j]
        state[i] = co * a0 + k * a1
        state[j] = k * a0 + co * a1
    return state


def apply_ry(state: State, n_qubits: int, qubit: int, theta: float) -> State:
    # Real matrix [[co, -si], [si, co]] -- specialised for speed.
    bit = _bit(n_qubits, qubit)
    co, si = math.cos(theta / 2.0), math.sin(theta / 2.0)
    for i in range(len(state)):
        if i & bit:
            continue
        j = i | bit
        a0, a1 = state[i], state[j]
        state[i] = co * a0 - si * a1
        state[j] = si * a0 + co * a1
    return state


def apply_rz(state: State, n_qubits: int, qubit: int, theta: float) -> State:
    # Diagonal gate: phase only, specialised for speed.
    bit = _bit(n_qubits, qubit)
    p0 = cmath.exp(-0.5j * theta)
    p1 = cmath.exp(0.5j * theta)
    for i in range(len(state)):
        state[i] *= p1 if (i & bit) else p0
    return state


def apply_hadamard(state: State, n_qubits: int, qubit: int) -> State:
    return apply_single(state, n_qubits, qubit, hadamard())


def apply_cnot(state: State, n_qubits: int, control: int, target: int) -> State:
    """Controlled-NOT: flip ``target`` where ``control`` is |1>."""
    if control == target:
        raise ValueError("control and target must differ")
    cbit, tbit = _bit(n_qubits, control), _bit(n_qubits, target)
    for i in range(len(state)):
        if (i & cbit) and not (i & tbit):
            j = i | tbit
            state[i], state[j] = state[j], state[i]
    return state


def probabilities(state: Sequence[complex]) -> List[float]:
    """Born-rule probabilities |amplitude|^2 for each basis state."""
    return [abs(a) ** 2 for a in state]


def norm(state: Sequence[complex]) -> float:
    return math.sqrt(sum(abs(a) ** 2 for a in state))


def expectation_z(state: Sequence[complex], n_qubits: int, qubit: int) -> float:
    """Expectation value <Z> on ``qubit``, in [-1, 1]."""
    bit = _bit(n_qubits, qubit)
    total = 0.0
    for i, amp in enumerate(state):
        p = abs(amp) ** 2
        total += -p if (i & bit) else p
    return total


_MEAN_Z_WEIGHTS: dict = {}


def mean_expectation_z(state: Sequence[complex], n_qubits: int) -> float:
    """Average of <Z_q> over all qubits, in [-1, 1].

    Basis state ``i`` contributes weight ``(n - 2*popcount(i)) / n`` times its
    probability, since each |0> qubit contributes +1 and each |1> qubit -1.
    """
    weights = _MEAN_Z_WEIGHTS.get(n_qubits)
    if weights is None:
        weights = tuple(
            (n_qubits - 2 * bin(i).count("1")) / n_qubits
            for i in range(1 << n_qubits)
        )
        _MEAN_Z_WEIGHTS[n_qubits] = weights
    return sum(w * abs(a) ** 2 for w, a in zip(weights, state))
