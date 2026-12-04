# Stochastic Processes — Course Projects (Fall 2026)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=flat-square)

**Faculty of Computer and Data Science (FCDS) — Alexandria University**

Two independent projects on **Markov Chains**, **Hidden Markov Models (HMMs)** and **Baum–Welch parameter learning**. All algorithms are implemented from scratch in Python with NumPy.

| | Project 1 | Project 2 |
|---|---|---|
| **Topic** | Application of a Markov chain / HMM | Learning HMM parameters with Baum–Welch |
| **Problem** | Student academic state (Focused / Distracted / Burned Out) | Hidden energy-consumption regimes of a house |
| **Data** | Illustrative, justified assumptions | UCI *Appliances Energy Prediction* (19,735 readings) |
| **Deliverable** | Jupyter notebook (report + code) | Python script + written report |
| **Location** | [`Project 1/`](Project%201) | [`Project 2/`](Project%202) |

---

## Repository structure

```text
.
├── Project 1/
│   ├── Project1_Integrated.ipynb              # Final integrated report + code (R1–R8)  ← main file
│   ├── Combine_R1_R2_R3_R4_Reviewed.ipynb     # Intermediate: R1–R4 (merged into the integrated notebook)
│   ├── R6 + R7.ipynb                          # Intermediate: HMM parameters + Forward (merged)
│   ├── r1_r2_model.py                         # Standalone: matrix validation + transition diagram
│   ├── R5                                     # Code snippet for absorption analysis (pasted into the notebook)
│   └── Figure_1.png                           # State-transition diagram
│
├── Project 2/
│   ├── Project_2_Report.md                    # Full written report  ← main file
│   ├── baum_welch_analysis.py                 # Baum–Welch, multi-init runs, Viterbi (main script)
│   ├── prepare_dataset.py                     # Discretizes energy readings into Low / Medium / High
│   ├── energydata_complete.csv                # Raw dataset (UCI)
│   ├── observations.csv                       # Preprocessed observation sequence (model input)
│   ├── R3+part of R4                          # Early draft snippet (superseded by baum_welch_analysis.py)
│   └── results/
│       ├── summary.json                       # Learned P, E, π for both runs + Viterbi summary
│       ├── log_likelihood.png                 # Convergence plot
│       ├── run_1_loglik.csv, run_2_loglik.csv # Log-likelihood per iteration
│       └── viterbi_decoding.csv               # Decoded hidden state for every time step
│
├── R3+ part of R4                             # Early draft snippet (duplicate)
└── README.md
```

---

## Quick start

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

pip install numpy pandas matplotlib jupyter
```

**Project 1** — open the notebook and run all cells:

```bash
jupyter notebook "Project 1/Project1_Integrated.ipynb"
```

**Project 2** — run from anywhere (paths are resolved relative to the script):

```bash
python "Project 2/baum_welch_analysis.py"
```

This trains the model from two random initializations (seeds 7 and 29) and regenerates everything under `Project 2/results/` in a few seconds.

> `prepare_dataset.py` contains a machine-specific Windows path. It is only needed to regenerate `observations.csv` from the raw CSV; the ready-made `observations.csv` is already included. Update `PROJECT_ROOT` in that file before re-running it.

---

## Project 1 — Student Academic State (HMM)

Models a student's **weekly** academic condition as a hidden Markov chain.

- **Hidden states:** Focused, Distracted, Burned Out
- **Observations:** High Score, Average Score, Low / Missed
- **Parameters** are illustrative assumptions (no collected dataset); the justification is documented in the notebook.

![State-transition diagram](Project%201/Figure_1.png)

**Parameters** (rows = current state, columns = next state / observation):

| P | Focused | Distracted | Burned Out |
|---|---:|---:|---:|
| **Focused** | 0.70 | 0.20 | 0.10 |
| **Distracted** | 0.30 | 0.50 | 0.20 |
| **Burned Out** | 0.20 | 0.35 | 0.45 |

| E | High | Average | Low / Missed |
|---|---:|---:|---:|
| **Focused** | 0.70 | 0.20 | 0.10 |
| **Distracted** | 0.25 | 0.45 | 0.30 |
| **Burned Out** | 0.10 | 0.25 | 0.65 |

Initial distribution: π₀ = (0.50, 0.30, 0.20).

### Requirements coverage and key results

| Req. | What was done | Key result |
|---|---|---|
| **R1–R2** | Problem, states, Markov-property justification, matrix **P**, row-sum verification, diagram | All rows sum to 1 |
| **R3** | n-step behavior: P², P³, P⁵⁰, πₙ = π₀Pⁿ, Chapman–Kolmogorov check | π₁ = (0.480, 0.320, 0.200) → π₅₀ = (0.466, 0.330, 0.205) |
| **R4** | Steady state by solving π = πP, Σπᵢ = 1 (also via eigenvectors), confirmed with P⁵⁰ | **π\* = (0.4659, 0.3295, 0.2045)** — 46.6% Focused, 33.0% Distracted, 20.5% Burned Out; max difference from P⁵⁰ ≈ 5.6e-16 |
| **R5** | Burned Out made absorbing; canonical form [[Q, R], [0, I]]; N = (I − Q)⁻¹, B = NR, t = N·1 | Expected weeks until burnout: **7.78** from Focused, **6.67** from Distracted; absorption probability = 1 |
| **R6** | HMM definition: hidden states, observations, P, E, π | See matrices above |
| **R7** | Forward algorithm | P(High, Average, Low, Low) = **0.011057** |
| **R8** | Viterbi algorithm (δ and ψ tables) | Most likely path: Focused → Distracted → Burned Out → Burned Out (probability 0.001198 ≤ Forward probability ✔) |

---

## Project 2 — Learning HMM Parameters with Baum–Welch

Learns P, E and π from **observations only** — no hidden labels are used.

### Data and preprocessing (R1)

- **Source:** [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances%2Benergy%2Bprediction) (UCI) — one reading every 10 minutes for ~4.5 months, **19,735** rows, no missing values.
- Only the `Appliances` column is used and discretized into three symbols:

| Symbol | Rule | Count |
|---|---|---:|
| Low | reading < median | 7,462 |
| Medium | median ≤ reading ≤ mean | 7,062 |
| High | reading > mean | 5,211 |

### Model and algorithm (R2–R4)

- **N = 3** hidden states (expected: low / medium / high consumption regimes), **M = 3** symbols.
- **Baum–Welch implemented from scratch**: scaled forward/backward, γ, ξ and the re-estimation formulas for P, E, π. Scaling avoids underflow on the 19,735-step sequence.
- Random, reproducible initializations (seeds 7 and 29); `hmmlearn` is only an optional comparison (see note below).

### Convergence and initialization comparison (R5, R7)

Stopping rule: |Δ log-likelihood| < 10⁻⁵ or 100 iterations.

| Seed | Iterations | Final log-likelihood | Stop reason |
|---:|---:|---:|---|
| 7 | 68 | −12,637.045775 | Tolerance reached |
| 29 | 100 | −12,637.045802 | Iteration cap |

Both runs reach the same solution up to a **permutation of the hidden-state labels** (S1 ↔ S2). Two starts are evidence of stability, not proof of a global optimum.

![Log-likelihood convergence](Project%202/results/log_likelihood.png)

### Learned model (R6) — seed 7

| P | S1 | S2 | S3 |
|---|---:|---:|---:|
| **S1** | 0.9440 | 0.0492 | 0.0068 |
| **S2** | 0.0794 | 0.8408 | 0.0798 |
| **S3** | 0.0046 | 0.0926 | 0.9028 |

| E | Low | Medium | High | Interpretation |
|---|---:|---:|---:|---|
| **S1** | 0.8157 | 0.1837 | 0.0006 | Low-consumption regime |
| **S2** | 0.0734 | 0.8936 | 0.0330 | Medium-consumption regime |
| **S3** | 0.0000 | 0.0595 | 0.9405 | High-consumption regime |

π ≈ (0, 1, 0) — the single recorded sequence starts in S2.

Strong diagonals (0.84–0.94) show that each regime **persists** across consecutive 10-minute intervals.

### Using the model (R8)

Viterbi decoding of the full sequence (log-probability −13,373.42): **8,692** steps in S1, **5,752** in S2, **5,291** in S3. The per-time-step output is in `Project 2/results/viterbi_decoding.csv`.

### Notes and limitations

- **No `hmmlearn` benchmark was run** (the package was not installed when the results were generated); `summary.json` records this. To add one: `pip install hmmlearn` and re-run the script — the comparison path is already built in.
- The data is a single long sequence, so the learned π describes the start of this sequence only.
- State meanings come from the learned emission matrix, not from ground-truth labels.

Full details, formulas and discussion: [`Project 2/Project_2_Report.md`](Project%202/Project_2_Report.md).

---

## Team

Each project is delivered separately by its own team of 5 students, as required.

### Project 1

| Student | Name | ID | Requirements |
|:--|:--|:--|:--|
| 1 | Mostafa Ashraf ELShrief | 2401248097 | R1 + R2 — problem & model, Markov justification, matrix P, diagram |
| 2 | Mostafa Mahmoud Mohamadeen | 2401244790 | R3 + R4 — n-step behavior, steady state |
| 3 | Ahmed Hassan Mohamed Hassan | 2401247856 | R5 — absorption analysis |
| 4 | Ahmed Mohamed Said Ali | 2401244297 | R6 + R7 — HMM parameters, Forward algorithm |
| 5 | Ziad Reda Ahmed Salama | 2401246225 | R8 + integration — Viterbi, final report |

### Project 2

| Student | Name | ID | Requirements |
|:--|:--|:--|:--|
| 6 | _TBD_ | _TBD_ | R1 + R2 — dataset, preprocessing, choice of N |
| 7 | _TBD_ | _TBD_ | R3 + R4 (part 1) — initialization, scaled Forward–Backward |
| 8 | _TBD_ | _TBD_ | R4 (part 2) — γ, ξ, re-estimation, full Baum–Welch loop |
| 9 | _TBD_ | _TBD_ | R5 + R7 — convergence plots, multi-initialization comparison |
| 10 | _TBD_ | _TBD_ | R6 + R8 + integration — interpretation, Viterbi, final report |

---

## Acknowledgements

Dataset: Candanedo, L. — *Appliances Energy Prediction*, UCI Machine Learning Repository.
