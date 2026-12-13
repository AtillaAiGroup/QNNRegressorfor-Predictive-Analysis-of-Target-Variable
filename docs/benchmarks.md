# Benchmark methodology

## Protocol (exactly what the README numbers come from)

```bash
PYTHONPATH=src python benchmarks/run_benchmark.py
# or: python -m qnn_regressor benchmark [--json]
```

- **Datasets** (`qnn_regressor.data.make_dataset`, seed 42, 160 samples,
  3 features ~ U(-1, 1), Gaussian target noise σ=0.05):
  - `sine`: `y = sin(πx₁) + 0.5·cos(πx₂) + 0.3·x₃²`
  - `interaction`: `y = sin(πx₁x₂) + (x₃−0.5)² + 0.4·x₁`
  - `radial`: `y = exp(−(x₁²+x₂²)) + 0.5·sin(2x₃)`
- **Split**: seeded shuffle (seed 7), 120 train / 40 test. The test split is
  never used for training or tuning the reported configuration.
- **QNN**: 3 qubits (= features), 3 layers, 60 epochs, Adam lr 0.08,
  batch 30, model seed 42.
- **Baseline**: ridge regression (α=1.0, standardised features,
  unpenalised intercept), implemented from scratch in
  `qnn_regressor.ridge` — a deliberately *linear* baseline. It is expected
  to lose on these nonlinear targets; its role is to show the QNN is
  learning real nonlinear structure, not to represent the best classical
  model. A tuned MLP / gradient boosting would be a stronger classical
  competitor and is out of scope for this stdlib-only repo.
- **Metrics**: test MSE and R² (`qnn_regressor.metrics`); raw output,
  including MAE and wall-clock seconds, is committed in
  `benchmarks/results.json`.

## Reproducibility

Every random choice is seeded (`random.Random`), the simulator is exact,
and there are no third-party dependencies — so the same command produces
bit-identical metrics on any Python ≥ 3.10. Wall-clock times in
`results.json` are machine-dependent and are *not* part of the claim.

## Caveats

- Synthetic data with known ground truth; **no claim about real-world data**.
- Single seed / single split: differences of a few hundredths in R² are not
  statistically meaningful. Treat the table as a sanity check that the
  training loop learns, not as a model ranking.
- The QNN is orders of magnitude slower than ridge here (exact simulation +
  37 circuit evaluations per sample per gradient step). Speed is reported
  honestly in `results.json`.
