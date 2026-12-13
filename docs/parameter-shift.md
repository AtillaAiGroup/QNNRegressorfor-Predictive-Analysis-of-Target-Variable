# Training: parameter-shift gradients + Adam

## Why not back-propagation?

On real quantum hardware you cannot differentiate through the statevector —
you only observe measurement outcomes. The **parameter-shift rule** gives the
*exact* gradient of an expectation value using two extra circuit evaluations
per parameter, and it works identically on hardware and in this simulator.
That is why this project uses it instead of automatic differentiation.

## The rule

For a gate `U(θ) = exp(-iθP/2)` where `P` is a Pauli operator (`P² = I`,
eigenvalues ±1) — exactly our `Ry(θ)` and `Rz(θ)` gates — the expectation
value `f(θ) = ⟨ψ(θ)|O|ψ(θ)⟩` is a sinusoid in `θ`, and

```
f'(θ) = [ f(θ + π/2) − f(θ − π/2) ] / 2
```

exactly, with no finite-difference truncation error
(Mitarai et al., *Quantum circuit learning*, Phys. Rev. A 98, 032309, 2018;
Schuld et al., *Evaluating analytic gradients on quantum hardware*,
Phys. Rev. A 99, 032331, 2019). The test suite verifies this identity
against central finite differences to within 1e-5.

## Full gradient of the loss

With `ŷ = scale·z(θ) + bias` and MSE loss `L` over a mini-batch:

```
∂L/∂θ_k   = (2/m) · scale · Σ_i (ŷ_i − y_i) · ∂z_i/∂θ_k   (parameter shift)
∂L/∂scale = (2/m) · Σ_i (ŷ_i − y_i) · z_i                  (analytic)
∂L/∂bias  = (2/m) · Σ_i (ŷ_i − y_i)                        (analytic)
```

Features and target are standardised before training; the loss history is
therefore in standardised units.

## Optimiser

Adam (Kingma & Ba, 2015), implemented from scratch: β₁=0.9, β₂=0.999,
ε=1e-8, bias-corrected moments, mini-batches of 30 shuffled with the model's
seed each epoch. Defaults: 3 layers, 60 epochs, learning rate 0.08 — chosen
because they converge reliably on all three benchmark datasets; more layers
(4) overfit the 120-sample training split in our experiments and were not
adopted as the default.

## Cost

Each gradient step costs `2 · n_params + 1` circuit evaluations per sample
in the batch. With 3 features × 3 layers × 2 angles = 18 quantum parameters
that is 37 evaluations per sample — the dominant cost, and the reason this
pure-Python simulator is a teaching/reference tool rather than a production
trainer. On hardware the same evaluations would be shot-based estimates, so
gradients would additionally carry sampling noise.
