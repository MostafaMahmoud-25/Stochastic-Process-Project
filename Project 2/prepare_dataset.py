
import pandas as pd
import numpy as np
from pathlib import Path


PROJECT_ROOT = Path(r"C:\Users\Ziad Asfor\Documents\Stochastic-Process-Project\Project 2")
INPUT_FILE = PROJECT_ROOT / "energydata_complete.csv"
OUTPUT_FILE = PROJECT_ROOT / "observations.csv"


data = pd.read_csv(INPUT_FILE)
print("Shape (rows, columns):", data.shape)
print("Columns:", list(data.columns))
print(data[["date", "Appliances"]].head())

print("Missing values in the whole table:", data.isna().sum().sum())
print("Rows:", len(data), "| Different dates:", len(np.unique(data["date"])))

sorted_data = data.sort_values("date")


same_place = np.sum(data["date"].values == sorted_data["date"].values)
print("Rows already in time order:", same_place, "of", len(data))

dates = sorted_data["date"].values
appliances = sorted_data["Appliances"].values


mean_value = np.mean(appliances)
median_value = np.median(appliances)
print("\nMean:  ", mean_value)
print("Median:", median_value)
print("Std:   ", np.std(appliances))
print("Min / Max:", np.min(appliances), np.max(appliances))


# Low    : Appliances < median
# Medium : median <= Appliances <= mean
# High   : Appliances > mean
symbol = np.where(appliances < median_value, "Low",
                  np.where(appliances <= mean_value, "Medium", "High"))

# Number and percentage of observations in each category
n_low = np.sum(symbol == "Low")
n_medium = np.sum(symbol == "Medium")
n_high = np.sum(symbol == "High")
total = len(symbol)

print("\nLow:    ", n_low, "->", round(n_low / total * 100, 2), "%")
print("Medium: ", n_medium, "->", round(n_medium / total * 100, 2), "%")
print("High:   ", n_high, "->", round(n_high / total * 100, 2), "%")
print("Total:  ", n_low + n_medium + n_high)


obs = pd.DataFrame({
    "t": np.arange(total),          # 0, 1, 2, ... = position in the sequence
    "date": dates,
    "Appliances": appliances,
    "symbol": symbol
})


print("\nAppliances per symbol:")
print(obs.groupby("symbol").agg({"Appliances": ["min", "max", "mean"]}))


obs.to_csv(OUTPUT_FILE, index=False)
print("\nSaved", len(obs), "rows to:", OUTPUT_FILE)

#=====================================#
#          Start of R3 & R4
#=====================================#

# read observation file 
data = pd.read_csv(r"C:\Users\Ziad Asfor\Documents\Stochastic-Process-Project\Project 2\observations.csv")

observations = data["symbol"].values

symbol_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

O = np.array([symbol_map[symbol] for symbol in observations])

T = len(O)

print("Sequence length:", T)
print("First 10 encoded observations:", O[:10])



# 2. Define the HMM dimensions
N = 3 # hidden states
M = 3 # observbale states

state_names = ["State 0", "State 1", "State 2"]
symbol_names = ["Low", "Medium", "High"]




# 3. Initialize P, E, and pi


P = np.array([
    [0.70, 0.20, 0.10],
    [0.20, 0.60, 0.20],
    [0.10, 0.30, 0.60]
], dtype=float)

E = np.array([
    [0.70, 0.20, 0.10],
    [0.20, 0.60, 0.20],
    [0.10, 0.20, 0.70]
], dtype=float)

pi = np.array([0.50, 0.30, 0.20], dtype=float)



# 4. Validate the initial parameters


assert P.shape == (N, N)
assert E.shape == (N, M)
assert pi.shape == (N,)

assert np.allclose(P.sum(axis=1), 1.0)
assert np.allclose(E.sum(axis=1), 1.0)
assert np.isclose(pi.sum(), 1.0)

assert np.all(P >= 0)
assert np.all(E >= 0)
assert np.all(pi >= 0)

print("\nInitial P:")
print(P)

print("\nInitial E:")
print(E)

print("\nInitial pi:")
print(pi)



# 5. Forward algorithm with scaling

def forward(O, P, E, pi):

    T = len(O)
    N = len(pi)

    alpha = np.zeros((T, N))
    scaling_factors = np.zeros(T)

    # Initialization
    alpha[0] = pi * E[:, O[0]]

    scaling_factors[0] = alpha[0].sum()

    alpha[0] /= scaling_factors[0]

    # Forward recursion
    for t in range(1, T):

        alpha[t] = (alpha[t - 1] @ P) * E[:, O[t]]

        scaling_factors[t] = alpha[t].sum()

        alpha[t] /= scaling_factors[t]

    log_likelihood = np.sum(np.log(scaling_factors))

    return alpha, scaling_factors, log_likelihood



# 6. Backward algorithm with scaling


def backward(O, P, E, scaling_factors):

    T = len(O)
    N = P.shape[0]

    beta = np.zeros((T, N))

    # Initialization
    beta[T - 1] = 1.0

    # Backward recursion
    for t in range(T - 2, -1, -1):

        beta[t] = P @ (E[:, O[t + 1]] * beta[t + 1])

        beta[t] /= scaling_factors[t + 1]

    return beta



# 7. Run Forward and Backwar

alpha, scaling_factors, log_likelihood = forward(O, P, E, pi)

beta = backward(O, P, E, scaling_factors)


# 8. Display results

print("\nForward probabilities (first 5 time steps):")
print(alpha[:5])

print("\nBackward probabilities (first 5 time steps):")
print(beta[:5])

print("\nScaling factors (first 5 time steps):")
print(scaling_factors[:5])

print("\nLog-likelihood:")
print(log_likelihood)


# 9. Verify the scaled probabilities


print("\nForward row sums (first 5 time steps):")
print(alpha[:5].sum(axis=1))

print("\nAlpha and Beta consistency check:")

gamma_check = alpha * beta

print(gamma_check[:5].sum(axis=1))


# 10. Computing Xi, probability of being in state i at time t & state j at time t+1

def compute_xi(O, P, E, alpha, beta, scaling_factors):
    T = len(O)
    N = P.shape[0]

    xi = np.zeros((T - 1, N, N))

    for t in range(T - 1):
        xi[t] = (alpha[t][:, None] * P * (E[:, O[t + 1]] * beta[t + 1])[None, :])
        xi[t] /= scaling_factors[t + 1]

    return xi

# 11. Re-estimation formulas

def re_estimate(O, gamma, xi, N, M):
    # New initial distribution: gamma at the first time step
    pi_new = gamma[0].copy()

    # New transition matrix

    P_new = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]

    # New emission matrix

    E_new = np.zeros((N, M))
    for k in range(M):
        E_new[:, k] = gamma[O == k].sum(axis=0)
    E_new /= gamma.sum(axis=0)[:, None]

    return pi_new, P_new, E_new

# 12. Implementing Baum-Welch algorithm

def baum_welch(O, P_start, E_start, pi_start, max_iter=500, tol=1e-6):
    N = P_start.shape[0]
    M = E_start.shape[1]

    P_cur = P_start.copy()
    E_cur = E_start.copy()
    pi_cur = pi_start.copy()

    log_likelihood_history = []

    for iteration in range(1, max_iter + 1):

        # E-step
        alpha, scaling_factors, log_likelihood = forward(O, P_cur, E_cur, pi_cur)
        beta = backward(O, P_cur, E_cur, scaling_factors)

        gamma = alpha * beta
        xi = compute_xi(O, P_cur, E_cur, alpha, beta, scaling_factors)

        # M-step

        pi_cur, P_cur, E_cur, = re_estimate(O, gamma, xi, N, M)

        log_likelihood_history.append(log_likelihood)

        if iteration == 1 or iteration % 10 == 0:
            print(f"iteration {iteration:4d} log-likelihood = {log_likelihood:.6f}")

        # Simple stop rule 
        if iteration > 1 and abs(log_likelihood_history[-1] - log_likelihood_history[-2]) < tol:
            print(f"stopped at iteration {iteration}")
            break

    return P_cur, E_cur, pi_cur, log_likelihood_history

# 13. Checking / Testing the algorithm

P_learned, E_learned, pi_learned, ll_history = baum_welch(O, P, E, pi)

print("\nLearned P:\n", P_learned)
print("Learned E:\n", E_learned)
print("Learned pi:", pi_learned)
print("Final log-likelihood:", ll_history[-1])