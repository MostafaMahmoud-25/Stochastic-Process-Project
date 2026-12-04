# Project 2: Learning an HMM with Baum–Welch

**Course:** Stochastic Processes — Fall 2026  
**Team members:** Add the names and IDs of students 6–10 before submission.  
**Dataset:** Appliances Energy Prediction  
**Implementation:** Python, NumPy, pandas, Matplotlib

## 1. Objective

This project estimates a Hidden Markov Model from an observation sequence without using hidden-state labels. The model has three hidden states and three observed symbols. We implement the scaled Forward and Backward recursions, γ and ξ, Baum–Welch re-estimation, convergence tracking, multiple initializations, and Viterbi decoding.

## 2. Dataset and preprocessing (R1)

We use `energydata_complete.csv`, the Appliances Energy Prediction dataset from the UCI Machine Learning Repository. It contains 19,735 time-ordered measurements collected every 10 minutes in a low-energy house over approximately 4.5 months. The original dataset includes appliance energy use and environmental measurements; this HMM uses only the `Appliances` measurement to produce the observation symbols. The dataset has no missing values according to its UCI description. [UCI dataset page](https://archive.ics.uci.edu/dataset/374/appliances%2Benergy%2Bprediction)

The existing preprocessing produces `observations.csv` and maps each appliance-energy reading to one of three symbols. Let `median` and `mean` be calculated from the appliance readings in the input file:

- **Low:** reading < median
- **Medium:** median ≤ reading ≤ mean
- **High:** reading > mean

For this file there are 7,462 Low, 7,062 Medium, and 5,211 High readings. The sequence is kept in chronological order. The model receives only the encoded `symbol` column. It does not receive the numeric appliance value, environmental columns, or hidden-state labels.

## 3. Model design (R2)

We use **N = 3** hidden states and **M = 3** observation symbols. Three states provide a direct low/medium/high activity interpretation while keeping the transition and emission matrices small enough to inspect. The hidden states have no labels during training. After learning, we describe each state by its most likely emitted symbol:

- S1: low-consumption regime
- S2: medium-consumption regime
- S3: high-consumption regime

These are post-training interpretations of the emission probabilities, not ground-truth labels.

## 4. Initialization (R3)

Rows of transition matrix **P** and emission matrix **E** are probability distributions; **π** is the initial-state distribution. The implementation creates reproducible random initial parameters with NumPy: each P and E row is sampled from positive uniform values and normalized to sum to one, while π is sampled from a symmetric Dirichlet distribution. We use seeds 7 and 29 as two independent initializations. The initial parameters for seed 7 are:

\[
P^{(0)}=\begin{bmatrix}
0.2871&0.3764&0.3365\\
0.2211&0.2560&0.5228\\
0.1075&0.4513&0.4411
\end{bmatrix},\quad
E^{(0)}=\begin{bmatrix}
0.3990&0.3073&0.2937\\
0.2583&0.3556&0.3861\\
0.2599&0.4029&0.3372
\end{bmatrix},\quad
\pi^{(0)}=(0.7436,0.1740,0.0824).
\]

The columns of E are ordered Low, Medium, High; the rows of P and E are ordered S1, S2, S3. Seed 29's complete initial matrices are recorded in `results/summary.json` so the run is reproducible and auditable. All initial matrix rows and π sum to 1.

## 5. Baum–Welch implementation (R4)

The implementation is in `baum_welch_analysis.py`. It is our own categorical-HMM Baum–Welch implementation; it does not use `hmmlearn` to train the reported parameters.

For an observation sequence \(O=(o_1,\ldots,o_T)\), the scaled forward recursion is

\[
\alpha_1(i)=\pi_iE_{i,o_1},\quad c_1=\sum_i\alpha_1(i),\quad \hat\alpha_1(i)=\alpha_1(i)/c_1,
\]
\[
\alpha_t(j)=\left(\sum_i\hat\alpha_{t-1}(i)P_{ij}\right)E_{j,o_t},\quad
c_t=\sum_j\alpha_t(j),\quad \hat\alpha_t(j)=\alpha_t(j)/c_t.
\]

The log-likelihood is \(\log P(O\mid\lambda)=\sum_t\log c_t\). The backward values are scaled by the corresponding next-time scale. We compute the posterior state probabilities \(\gamma_t(i)\) from the normalized product of forward and backward values, and transition posteriors \(\xi_t(i,j)\) from the normalized joint forward-transition-emission-backward product.

The re-estimation step uses

\[
\pi_i^{new}=\gamma_1(i),\quad
P_{ij}^{new}=\frac{\sum_{t=1}^{T-1}\xi_t(i,j)}{\sum_{t=1}^{T-1}\gamma_t(i)},\quad
E_{ik}^{new}=\frac{\sum_{t:o_t=k}\gamma_t(i)}{\sum_{t=1}^{T}\gamma_t(i)}.
\]

Scaling prevents the long sequence probabilities from underflowing. The implementation calculates transition sufficient statistics in a vectorized form and normalizes each updated row.

## 6. Convergence and initialization comparison (R5 and R7)

We stop when the absolute change in log-likelihood between consecutive iterations is less than \(10^{-5}\), or when 100 iterations have been reached. The log-likelihood histories and plotted convergence curves are saved under `results/`.

| Random seed | Iterations | Final log-likelihood | Stopping outcome |
|---:|---:|---:|---|
| 7 | 68 | −12,637.045775 | Tolerance reached |
| 29 | 100 | −12,637.045802 | Maximum iteration count reached |

The final log-likelihoods differ by about 0.000028, so the two runs reached effectively the same likelihood. The learned matrices match after swapping S1 and S2 in the second run. This is a label permutation: hidden-state names are arbitrary, and a consistent permutation does not change the model. Seed 29 reached the iteration cap without meeting the stated tolerance, so it is a near-converged run rather than a tolerance-converged run. Baum–Welch can converge to local maxima; agreement between these two starts is useful evidence of stability but does not prove a global optimum.

![Baum–Welch log-likelihood by iteration](results/log_likelihood.png)

The course allows `hmmlearn` for comparison only. It was not installed in the execution environment, so this report does not claim a `hmmlearn` benchmark. The script records its availability in `results/summary.json` and has an optional comparison path when the package is installed.

## 7. Learned parameters and interpretation (R6)

The selected model is the seed 7 run, which has the slightly higher final likelihood. Rows of P give the current hidden state and columns give the next hidden state. Columns of E are Low, Medium, High.

**Transition matrix P**

| From / To | S1 | S2 | S3 |
|---|---:|---:|---:|
| S1 | 0.9440 | 0.0492 | 0.0068 |
| S2 | 0.0794 | 0.8408 | 0.0798 |
| S3 | 0.0046 | 0.0926 | 0.9028 |

**Emission matrix E**

| Hidden state | Low | Medium | High | Most likely observation |
|---|---:|---:|---:|---|
| S1 | 0.8157 | 0.1837 | 0.0006 | Low |
| S2 | 0.0734 | 0.8936 | 0.0330 | Medium |
| S3 | 0.0000 | 0.0595 | 0.9405 | High |

\[
\pi=(0.0000,\;1.0000,\;0.0000)\quad\text{(rounded)}.
\]

The diagonal transition probabilities are high, suggesting that each inferred regime tends to persist from one 10-minute interval to the next. S1 has the largest self-transition probability (0.9440). The learned initial distribution puts nearly all probability on S2 for the beginning of this single sequence. Very small probabilities in the printed matrices are rounded; full precision is in `results/summary.json`.

## 8. Using the model: Viterbi decoding (R8)

We applied Viterbi to the full sequence of 19,735 observations. The most likely path has log-probability −13,373.417678. Its first ten decoded states are:

`S2, S2, S1, S1, S1, S1, S2, S2, S2, S2`

The decoded path contains 8,692 S1 steps, 5,752 S2 steps, and 5,291 S3 steps. The complete per-time-step decoding, with timestamp and observation symbol, is saved in `results/viterbi_decoding.csv`.

## 9. Reproduction and deliverables

From the repository root, run:

```bash
python "Project 2/baum_welch_analysis.py"
```

The script reads `Project 2/observations.csv` and writes:

- `results/summary.json`: both initializations, learned matrices, likelihoods, interpretation and Viterbi summary.
- `results/log_likelihood.png`: convergence plot for both runs.
- `results/run_1_loglik.csv` and `results/run_2_loglik.csv`: likelihood by iteration.
- `results/viterbi_decoding.csv`: decoded state for every observation.

The preprocessing script currently contains a machine-specific input/output path. The supplied `observations.csv` is ready for this analysis; before regenerating it on another computer, update the paths in `prepare_dataset.py` to point to the local CSV files.

## 10. Limitations

The supplied observations form one long sequence. The learned π therefore models the start of this sequence, rather than an average start across multiple independent sequences. The hidden-state labels are not observed, so their semantic interpretation is based on E. The two initializations yielded virtually identical likelihoods, but two starts cannot rule out other local optima. No external hidden labels were used for training or evaluation.
