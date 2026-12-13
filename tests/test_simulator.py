import math

import pytest

from qnn_regressor import simulator as sim


def test_zero_state():
    assert sim.zero_state(2) == [1 + 0j, 0j, 0j, 0j]
    with pytest.raises(ValueError):
        sim.zero_state(0)


def test_hadamard_superposition():
    state = sim.apply_hadamard(sim.zero_state(1), 1, 0)
    assert sim.probabilities(state) == pytest.approx([0.5, 0.5])
    assert sim.expectation_z(state, 1, 0) == pytest.approx(0.0, abs=1e-12)


def test_rx_pi_flips_qubit():
    state = sim.apply_rx(sim.zero_state(1), 1, 0, math.pi)
    assert sim.probabilities(state) == pytest.approx([0.0, 1.0], abs=1e-12)
    assert sim.expectation_z(state, 1, 0) == pytest.approx(-1.0)


def test_ry_angle_expectation():
    # Ry(theta)|0> has <Z> = cos(theta).
    for theta in (0.0, 0.7, -1.3, math.pi):
        state = sim.apply_ry(sim.zero_state(1), 1, 0, theta)
        assert sim.expectation_z(state, 1, 0) == pytest.approx(math.cos(theta))


def test_rz_only_changes_phase():
    state = sim.apply_hadamard(sim.zero_state(1), 1, 0)
    sim.apply_rz(state, 1, 0, 1.234)
    assert sim.probabilities(state) == pytest.approx([0.5, 0.5])
    assert sim.norm(state) == pytest.approx(1.0)


def test_cnot_creates_bell_state():
    state = sim.zero_state(2)
    sim.apply_hadamard(state, 2, 0)
    sim.apply_cnot(state, 2, 0, 1)
    assert sim.probabilities(state) == pytest.approx([0.5, 0.0, 0.0, 0.5])
    assert sim.mean_expectation_z(state, 2) == pytest.approx(0.0, abs=1e-12)


def test_cnot_no_flip_when_control_zero():
    state = sim.zero_state(2)
    sim.apply_cnot(state, 2, 0, 1)
    assert sim.probabilities(state) == pytest.approx([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sim.apply_cnot(state, 2, 1, 1)


def test_norm_preserved_by_random_circuit():
    state = sim.zero_state(3)
    for q in range(3):
        sim.apply_ry(state, 3, q, 0.3 * (q + 1))
        sim.apply_rz(state, 3, q, -0.2 * q)
        sim.apply_rx(state, 3, q, 0.1)
    for q in range(3):
        sim.apply_cnot(state, 3, q, (q + 1) % 3)
    assert sim.norm(state) == pytest.approx(1.0)
    assert sum(sim.probabilities(state)) == pytest.approx(1.0)


def test_qubit_out_of_range():
    with pytest.raises(ValueError):
        sim.apply_ry(sim.zero_state(2), 2, 2, 0.5)
