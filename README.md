# ⚛️ QNNRegressor — Variational Quantum Neural Network Regression

**A complete, dependency-free quantum machine learning regressor in pure Python:**
exact statevector simulator → angle encoding with data re-uploading → entangled
variational circuit → parameter-shift gradients → Adam — benchmarked honestly
against a from-scratch ridge regression baseline.

[![CI](https://github.com/AtillaAiGroup/QNNRegressorfor-Predictive-Analysis-of-Target-Variable/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/QNNRegressorfor-Predictive-Analysis-of-Target-Variable/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none%20(stdlib%20only)-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
[![AtillAI](https://img.shields.io/badge/by-AtillAI-orange)](https://atillai.ir)

> **Honest scope, up front.** This runs on an exact *classical* statevector
> simulator — no quantum hardware, no shot noise, and **no claim of quantum
> advantage**. Its value is a transparent, reproducible reference implementation
> of the full variational-QML training loop (the same parameter-shift gradients
> you would use on real hardware), small enough to read end to end, with zero
> dependencies. For production tabular regression today, classical models are
> faster and usually stronger; see [Limitations](#limitations).


![Measured results — QNN test R² versus ridge on seeded synthetic datasets](docs/assets/results.svg)

![QNN architecture — variational circuit with angle encoding, CNOT ring and mean-Z readout](docs/assets/architecture.svg)

---

## ✨ Highlights

- **Zero dependencies** — Python ≥ 3.10 standard library only. No NumPy, no Qiskit, no PennyLane.
- **Exact statevector simulator** — `Rx/Ry/Rz`, Hadamard, CNOT, expectation values (`src/qnn_regressor/simulator.py`).
- **Variational QNN regressor** — one qubit per feature, angle encoding with **data re-uploading**, trainable `Ry/Rz` rotations, CNOT-ring entanglement, mean-⟨Z⟩ read-out + classical affine head.
- **Parameter-shift rule gradients** — exact analytic gradients (verified against finite differences in the test suite), mini-batch **Adam** implemented from scratch.
- **Honest benchmark** — seeded synthetic nonlinear datasets vs. a from-scratch ridge baseline; every number below was measured by running this code and is reproducible bit-for-bit.
- **22 tests**, CI on Python 3.10–3.12, CLI, docs, and a quickstart example.

## 🏗️ Architecture

```mermaid
flowchart LR
    X["features x<br/>(standardised)"] --> ENC["angle encoding<br/>Ry((π/2)·tanh(x/1.5))"]
    ENC --> VAR["trainable Ry(θ), Rz(φ)<br/>per qubit"]
    VAR --> ENT["CNOT ring<br/>entanglement"]
    ENT -->|"repeat × layers<br/>(data re-uploading)"| ENC
    ENT --> READ["mean ⟨Z⟩ read-out<br/>z ∈ [-1, 1]"]
    READ --> HEAD["ŷ = scale·z + bias<br/>(un-standardised)"]
    HEAD --> LOSS["MSE loss"]
    LOSS -.->|"parameter-shift gradients<br/>+ Adam"| VAR
```

One variational layer, 3 qubits (one per feature):

```
q0: ─Ry(angle₀+θ₀)─Rz(φ₀)─●───────────────●─  ⟨Z₀⟩ ┐
q1: ─Ry(angle₁+θ₁)─Rz(φ₁)─X─●───────────│─  ⟨Z₁⟩ ├─ mean z → scale·z + bias
q2: ─Ry(angle₂+θ₂)─Rz(φ₂)───X─●─────────X─  ⟨Z₂⟩ ┘
                              └─ CNOT ring 0→1→2→0 (× layers, re-encoding each layer)
```

Theory: [`docs/theory.md`](docs/theory.md) ·
Training: [`docs/parameter-shift.md`](docs/parameter-shift.md) ·
Benchmark protocol: [`docs/benchmarks.md`](docs/benchmarks.md)

## 🚀 Quickstart

```bash
git clone https://github.com/AtillaAiGroup/QNNRegressorfor-Predictive-Analysis-of-Target-Variable
cd QNNRegressorfor-Predictive-Analysis-of-Target-Variable
pip install -e .            # stdlib only — nothing else to install
python examples/quickstart.py
```

```python
from qnn_regressor import QNNRegressor, RidgeRegressor, make_dataset, train_test_split
from qnn_regressor.metrics import mean_squared_error, r2_score

X, y = make_dataset("sine", n_samples=160, seed=42)       # seeded synthetic data
X_train, X_test, y_train, y_test = train_test_split(X, y, seed=7)

qnn = QNNRegressor(layers=3, epochs=60, seed=42).fit(X_train, y_train)
pred = qnn.predict(X_test)
print(f"QNN   test MSE={mean_squared_error(y_test, pred):.4f}  R2={r2_score(y_test, pred):.3f}")
# QNN   test MSE=0.1137  R2=0.843
```

CLI:

```bash
python -m qnn_regressor demo --dataset sine        # train + sample predictions
python -m qnn_regressor benchmark                  # QNN vs ridge, all datasets
python -m qnn_regressor benchmark --json           # machine-readable results
```

Use it on your own data with the familiar `fit / predict / score` API —
`X` is a list of feature rows (one qubit per feature), `y` the target list.
Features and target are standardised internally.

## 📊 Measured results

Seeded synthetic nonlinear regression (160 samples, 3 features, target noise
σ=0.05; 120 train / 40 test; QNN: 3 qubits, 3 layers, 60 epochs, Adam
lr=0.08, seed 42). Measured by running `benchmarks/run_benchmark.py` on this
code; raw output in [`benchmarks/results.json`](benchmarks/results.json).
Reproduce exactly with `python -m qnn_regressor benchmark`.

| Dataset | QNN MSE | QNN R² | Ridge MSE | Ridge R² |
|---|---:|---:|---:|---:|
| `sine` — sin(πx₁)+0.5cos(πx₂)+0.3x₃² | **0.1137** | **0.843** | 0.4410 | 0.392 |
| `interaction` — sin(πx₁x₂)+(x₃−0.5)²+0.4x₁ | **0.1477** | **0.841** | 0.4990 | 0.464 |
| `radial` — exp(−(x₁²+x₂²))+0.5sin(2x₃) | **0.0202** | **0.892** | 0.0621 | 0.668 |

Reading these honestly:

- The QNN clearly learns nonlinear structure a *linear* model cannot — that is
  what the ridge baseline is there to demonstrate. Ridge is **not** the best
  classical competitor; a tuned MLP or gradient boosting would likely match or
  beat the QNN on problems this small, and far faster.
- Training the QNN took **~17–27 s per dataset** in pure Python (exact
  simulation + 37 circuit evaluations per sample per gradient step) vs.
  **<1 ms** for ridge. Speed is the price of a transparent simulator.
- Single seed / single split on synthetic data: treat R² differences of a few
  hundredths as noise, and make no real-world claim from this table.
  Full protocol and caveats: [`docs/benchmarks.md`](docs/benchmarks.md).

## 🧪 Tests

```bash
pip install -e ".[test]"
python -m pytest -q     # 22 passed
```

Coverage includes gate identities (Bell state, ⟨Z⟩ of `Ry(θ)` = cos θ, norm
preservation), parameter-shift vs. finite-difference gradients, end-to-end
learning (test R² > 0.65 on `sine`; measured 0.843), determinism under a fixed
seed, ridge recovering an exact linear function, and CLI JSON output.

## 📁 Project layout

```
src/qnn_regressor/
  simulator.py   exact statevector simulator (Rx/Ry/Rz/H/CNOT, ⟨Z⟩)
  model.py       QNNRegressor: encoding, ansatz, parameter-shift + Adam
  ridge.py       ridge regression baseline (normal equations, from scratch)
  data.py        seeded synthetic datasets + train/test split
  metrics.py     MSE / MAE / R²
  benchmark.py   reproducible QNN-vs-ridge benchmark
  cli.py         python -m qnn_regressor {demo,benchmark}
docs/            theory · parameter-shift · benchmark methodology
examples/        quickstart.py
benchmarks/      run_benchmark.py + results.json (measured)
tests/           22 pytest tests
```

## ⚠️ Limitations

- Exact classical simulation: cost doubles per qubit; practical to ~10–12
  qubits here, and one qubit per feature means wide data needs dimensionality
  reduction first (not included).
- No hardware noise model, no shot-based estimation, no quantum-advantage claim.
- Small-data regime: with 120 training samples, deeper circuits (4 layers)
  overfit in our experiments; defaults (3 layers, 60 epochs) were chosen for
  reliable convergence, not leaderboard scores.

## 📜 History & attribution

This repository began in March 2024 as a single Jupyter notebook
(`QNN-regressor.ipynb`) exploring a Quantum Neural Network regressor for
predicting a target variable, and it earned its first **3 stars** in that form
— thank you to those early supporters. ⭐⭐⭐

It has since been rebuilt from scratch as the tested, documented,
dependency-free package above: the simulator, model, baseline, benchmark and
tests are new code written for this rebuild, and every result reported here
was measured by running it. The original notebook's idea — variational QNN
regression for target-variable prediction — is the seed this grew from.

Key references: Mitarai et al., *Quantum circuit learning*, Phys. Rev. A 98,
032309 (2018); Schuld et al., *Evaluating analytic gradients on quantum
hardware*, Phys. Rev. A 99, 032331 (2019); Schuld, Sweke & Meyer, *Effect of
data encoding on the expressive power of variational quantum machine learning
models*, Phys. Rev. A 103, 032430 (2021); Kingma & Ba, *Adam*, ICLR 2015.

## 🏢 Production & project work

Built and maintained by **[AtillAI](https://atillai.ir)** — AI/ML engineering,
data science and statistics: model development, research software, and
student & industrial projects. For production work, collaboration, or a
custom model for your target variable, visit **[atillai.ir](https://atillai.ir)**
or write to mahdi.pourabdollah@atillai.ir.

## 🇮🇷 خلاصه فارسی

این مخزن یک **رگرسور شبکه عصبی کوانتومی متغیر (QNN)** است که به‌طور کامل با
پایتون استاندارد و بدون هیچ وابستگی خارجی پیاده‌سازی شده است: شبیه‌ساز دقیق
بردار حالت، کدگذاری زاویه‌ای داده‌ها با بازگذاری مجدد، مدار کوانتومی درهم‌تنیده
با گیت‌های CNOT، گرادیان دقیق با قاعدهٔ **parameter-shift** و بهینه‌ساز Adam.
نتایج روی سه مجموعه‌دادهٔ مصنوعی غیرخطی (با بذر ثابت و قابل بازتولید) با
رگرسیون ریج مقایسه شده‌اند؛ QNN به R² حدود ۰٫۸۴ تا ۰٫۸۹ رسید، درحالی‌که مدل
خطی ریج بین ۰٫۳۹ تا ۰٫۶۷ بود. توجه: این پیاده‌سازی روی شبیه‌ساز کلاسیک اجرا
می‌شود و ادعای برتری کوانتومی ندارد؛ هدف آن مرجعی شفاف و آموزشی برای چرخهٔ
آموزش یادگیری ماشین کوانتومی متغیر است. برای پروژه‌های تولیدی و همکاری، به
[atillai.ir](https://atillai.ir) مراجعه کنید.

## 📄 License

MIT — see [`LICENSE`](LICENSE).
