# Quantum circuit theory behind this model

## Qubits and statevectors

A qubit state is a unit vector in ℂ², `|ψ⟩ = α|0⟩ + β|1⟩` with
`|α|² + |β|² = 1`. An *n*-qubit register lives in ℂ^(2ⁿ); measuring it
returns basis state *i* with probability `|amplitude_i|²` (Born rule).
`qnn_regressor.simulator` stores this full **statevector** exactly — no
sampling noise, no hardware noise — which is why results here are perfectly
reproducible, and also why cost doubles with every added qubit.

Qubit 0 is the most significant qubit: basis order for two qubits is
`|00⟩, |01⟩, |10⟩, |11⟩`.

## Gates used

| Gate | Matrix / action | Role in this model |
|---|---|---|
| `Ry(θ)` | rotation about the y-axis, `exp(-iθY/2)` | angle encoding + trainable rotation |
| `Rz(θ)` | rotation about the z-axis, `exp(-iθZ/2)` (phase only) | trainable rotation |
| `Rx(θ)` | rotation about the x-axis, `exp(-iθX/2)` | simulator completeness / tests |
| `H` | Hadamard, creates superposition | simulator completeness / tests |
| `CNOT` | flips target iff control is `|1⟩` | entanglement (ring topology) |

Two consecutive `Ry` rotations on one qubit add their angles, so the
implementation merges the encoding `Ry(angle)` with the trainable `Ry(θ)`
into `Ry(angle + θ)` — mathematically identical, one gate fewer.

## Angle encoding and data re-uploading

Each standardised feature `x` becomes a rotation angle
`angle = (π/2)·tanh(x/1.5) ∈ (-π/2, π/2)`. The `tanh` squash keeps extreme
outliers from wrapping around the Bloch sphere. Encoding is repeated in
**every** variational layer ("data re-uploading"): a variational model is a
trigonometric polynomial in its inputs, and each re-uploading layer adds
higher Fourier frequencies, i.e. more expressive nonlinear functions
(Schuld, Sweke & Meyer, *Effect of data encoding on the expressive power of
variational quantum-machine-learning models*, Phys. Rev. A 103, 032430, 2021).

## Ansatz and read-out

Per layer: encode → trainable `Ry(θ), Rz(φ)` per qubit → CNOT ring
`0→1→…→(n-1)→0`. The prediction is

```
z = (1/n) Σ_q ⟨Z_q⟩  ∈ [-1, 1],     ŷ = scale · z + bias
```

with trainable classical `scale`/`bias`, then un-standardised to the target's
original units. Averaging `⟨Z⟩` over qubits (a *local* observable) also
mitigates barren plateaus compared with a single global parity observable at
this small scale.

## Known limitations (honest scope)

- **Simulation, not hardware.** No shot noise, decoherence, or gate errors.
- **Exponential classical cost** in qubit count; practical here up to ~10–12
  qubits, and one qubit per feature means wide tabular data must be reduced
  first (feature selection / PCA) — not included.
- **No quantum advantage is claimed.** On these small synthetic problems a
  classical gradient-boosting or MLP model would typically be faster and at
  least as accurate. The value is a transparent, dependency-free reference
  implementation of the variational training loop.
