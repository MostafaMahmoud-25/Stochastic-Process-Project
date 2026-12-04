"""Learn and evaluate a discrete HMM with Baum–Welch.

Run from the repository root:
    python "Project 2/baum_welch_analysis.py"

Training uses only the Low/Medium/High observation symbols. It does not use
the original continuous readings or any hidden-state labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
OBSERVATIONS_FILE = PROJECT_DIR / "observations.csv"
RESULTS_DIR = PROJECT_DIR / "results"

OBSERVATION_SYMBOLS = ["Low", "Medium", "High"]
NUMBER_OF_HIDDEN_STATES = 3
INITIALIZATION_SEEDS = [7, 29]
CONVERGENCE_TOLERANCE = 1e-5
MAXIMUM_ITERATIONS = 100
MINIMUM_PROBABILITY = 1e-12


# ---------------------------------------------------------------------------
# Probability helpers and Forward–Backward
# ---------------------------------------------------------------------------

def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Make each row a probability distribution."""
    safe_matrix = np.maximum(matrix, MINIMUM_PROBABILITY)
    return safe_matrix / safe_matrix.sum(axis=1, keepdims=True)


def forward_backward(
    observations: np.ndarray,
    transition_matrix: np.ndarray,
    emission_matrix: np.ndarray,
    initial_distribution: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Calculate scaled forward/backward probabilities and log-likelihood.

    The returned alpha and beta arrays have shape (time, hidden_state).
    Scaling at every time step prevents underflow on long sequences.
    """
    sequence_length = len(observations)
    number_of_states = len(initial_distribution)

    alpha = np.zeros((sequence_length, number_of_states))
    scale_factors = np.zeros(sequence_length)

    # Forward initialization: probability of the first observation by state.
    alpha[0] = initial_distribution * emission_matrix[:, observations[0]]
    scale_factors[0] = max(alpha[0].sum(), MINIMUM_PROBABILITY)
    alpha[0] /= scale_factors[0]

    # Forward recursion and scaling.
    for time_index in range(1, sequence_length):
        alpha[time_index] = (
            alpha[time_index - 1] @ transition_matrix
        ) * emission_matrix[:, observations[time_index]]

        scale_factors[time_index] = max(
            alpha[time_index].sum(), MINIMUM_PROBABILITY
        )
        alpha[time_index] /= scale_factors[time_index]

    # Backward initialization and scaled recursion.
    beta = np.ones((sequence_length, number_of_states))
    for time_index in range(sequence_length - 2, -1, -1):
        next_emission_and_beta = (
            emission_matrix[:, observations[time_index + 1]]
            * beta[time_index + 1]
        )
        beta[time_index] = (
            transition_matrix @ next_emission_and_beta
        ) / scale_factors[time_index + 1]

    log_likelihood = float(np.log(scale_factors).sum())
    return alpha, beta, scale_factors, log_likelihood


def calculate_gamma(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Return gamma[t, i] = P(state i at time t | all observations)."""
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    return gamma


def sum_xi_over_time(
    observations: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    scale_factors: np.ndarray,
    transition_matrix: np.ndarray,
    emission_matrix: np.ndarray,
) -> np.ndarray:
    """Sum xi[t, i, j] over time without storing every xi matrix.

    xi[t, i, j] is the posterior probability of being in state i at t
    and state j at t+1, given the complete observation sequence.
    """
    # For each t and destination state j, combine the next emission with beta.
    next_emission_and_beta = (
        emission_matrix[:, observations[1:]].T * beta[1:]
    )

    # Include the forward scaling factor for each t+1.
    next_emission_and_beta /= scale_factors[1:, np.newaxis]

    # Sum alpha[t, i] * P[i, j] * E[j, o[t+1]] * beta[t+1, j]
    # over all times t. This is exactly sum_t xi[t, i, j].
    xi_sum = transition_matrix * (
        alpha[:-1].T @ next_emission_and_beta
    )
    return xi_sum


# ---------------------------------------------------------------------------
# Baum–Welch training
# ---------------------------------------------------------------------------

def initialize_parameters(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create reproducible, valid starting P, E, and pi values."""
    random_generator = np.random.default_rng(seed)
    number_of_symbols = len(OBSERVATION_SYMBOLS)

    transition_matrix = normalize_rows(
        random_generator.uniform(
            0.2,
            1.0,
            (NUMBER_OF_HIDDEN_STATES, NUMBER_OF_HIDDEN_STATES),
        )
    )
    emission_matrix = normalize_rows(
        random_generator.uniform(
            0.2,
            1.0,
            (NUMBER_OF_HIDDEN_STATES, number_of_symbols),
        )
    )
    initial_distribution = random_generator.dirichlet(
        np.ones(NUMBER_OF_HIDDEN_STATES)
    )

    return transition_matrix, emission_matrix, initial_distribution


def reestimate_parameters(
    observations: np.ndarray,
    gamma: np.ndarray,
    xi_sum: np.ndarray,
    number_of_symbols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the Baum–Welch re-estimation formulas for pi, P, and E."""
    # pi_i = gamma at the first time step.
    new_initial_distribution = np.maximum(
        gamma[0], MINIMUM_PROBABILITY
    )
    new_initial_distribution /= new_initial_distribution.sum()

    # P[i, j] = expected i-to-j transitions / expected departures from i.
    expected_departures = gamma[:-1].sum(axis=0)
    new_transition_matrix = xi_sum / np.maximum(
        expected_departures[:, np.newaxis], MINIMUM_PROBABILITY
    )
    new_transition_matrix = normalize_rows(new_transition_matrix)

    # E[i, k] = expected visits to i that emitted symbol k / visits to i.
    emission_counts = np.zeros((len(new_initial_distribution), number_of_symbols))
    for symbol_index in range(number_of_symbols):
        emission_counts[:, symbol_index] = gamma[
            observations == symbol_index
        ].sum(axis=0)

    new_emission_matrix = emission_counts / np.maximum(
        gamma.sum(axis=0)[:, np.newaxis], MINIMUM_PROBABILITY
    )
    new_emission_matrix = normalize_rows(new_emission_matrix)

    return new_transition_matrix, new_emission_matrix, new_initial_distribution


def train_model(observations: np.ndarray, seed: int) -> dict:
    """Train one model from one initialization and retain its history."""
    transition_matrix, emission_matrix, initial_distribution = (
        initialize_parameters(seed)
    )

    initial_parameters = {
        "P": transition_matrix.copy(),
        "E": emission_matrix.copy(),
        "pi": initial_distribution.copy(),
    }
    log_likelihood_history = []

    for _iteration in range(MAXIMUM_ITERATIONS):
        alpha, beta, scale_factors, log_likelihood = forward_backward(
            observations,
            transition_matrix,
            emission_matrix,
            initial_distribution,
        )
        log_likelihood_history.append(log_likelihood)

        gamma = calculate_gamma(alpha, beta)
        xi_sum = sum_xi_over_time(
            observations,
            alpha,
            beta,
            scale_factors,
            transition_matrix,
            emission_matrix,
        )

        updated_transition, updated_emission, updated_initial = (
            reestimate_parameters(
                observations,
                gamma,
                xi_sum,
                len(OBSERVATION_SYMBOLS),
            )
        )

        transition_matrix = updated_transition
        emission_matrix = updated_emission
        initial_distribution = updated_initial

        # Stop when successive likelihood values differ by less than tolerance.
        if len(log_likelihood_history) > 1:
            likelihood_change = abs(
                log_likelihood_history[-1] - log_likelihood_history[-2]
            )
            if likelihood_change < CONVERGENCE_TOLERANCE:
                break

    # Include the likelihood of the final, updated parameter values.
    _, _, _, final_log_likelihood = forward_backward(
        observations,
        transition_matrix,
        emission_matrix,
        initial_distribution,
    )
    log_likelihood_history.append(final_log_likelihood)

    return {
        "P": transition_matrix,
        "E": emission_matrix,
        "pi": initial_distribution,
        "initial_parameters": initial_parameters,
        "log_likelihood_history": log_likelihood_history,
        "iterations": len(log_likelihood_history) - 1,
        "final_log_likelihood": final_log_likelihood,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Viterbi decoding and output helpers
# ---------------------------------------------------------------------------

def viterbi_decode(
    observations: np.ndarray,
    transition_matrix: np.ndarray,
    emission_matrix: np.ndarray,
    initial_distribution: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Find the most likely hidden-state path for the observation sequence."""
    sequence_length = len(observations)
    number_of_states = len(initial_distribution)

    # Log probabilities turn products into sums and avoid underflow.
    log_transition = np.log(np.maximum(transition_matrix, MINIMUM_PROBABILITY))
    log_emission = np.log(np.maximum(emission_matrix, MINIMUM_PROBABILITY))
    log_initial = np.log(np.maximum(initial_distribution, MINIMUM_PROBABILITY))

    best_path_scores = np.empty((sequence_length, number_of_states))
    previous_state = np.zeros((sequence_length, number_of_states), dtype=int)
    best_path_scores[0] = log_initial + log_emission[:, observations[0]]

    for time_index in range(1, sequence_length):
        candidate_scores = (
            best_path_scores[time_index - 1][:, np.newaxis] + log_transition
        )
        previous_state[time_index] = np.argmax(candidate_scores, axis=0)
        best_path_scores[time_index] = (
            candidate_scores[
                previous_state[time_index], np.arange(number_of_states)
            ]
            + log_emission[:, observations[time_index]]
        )

    # Trace back from the highest-scoring final state.
    path = np.empty(sequence_length, dtype=int)
    path[-1] = np.argmax(best_path_scores[-1])
    for time_index in range(sequence_length - 2, -1, -1):
        path[time_index] = previous_state[
            time_index + 1, path[time_index + 1]
        ]

    path_log_probability = float(np.max(best_path_scores[-1]))
    return path, path_log_probability


def save_convergence_outputs(models: list[dict]) -> None:
    """Save likelihood histories and a plot comparing all initializations."""
    for run_number, model in enumerate(models, start=1):
        history = model["log_likelihood_history"]
        history_frame = pd.DataFrame(
            {
                "iteration": np.arange(len(history)),
                "log_likelihood": history,
            }
        )
        history_frame.to_csv(
            RESULTS_DIR / f"run_{run_number}_loglik.csv", index=False
        )

        plt.plot(
            np.arange(len(history)),
            history,
            marker=".",
            label=f"seed {model['seed']}",
        )

    plt.xlabel("Iteration")
    plt.ylabel("Log-likelihood")
    plt.title("Baum–Welch convergence")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "log_likelihood.png", dpi=180)
    plt.close()


def compare_with_hmmlearn(
    observations: np.ndarray, selected_model: dict
) -> dict:
    """Optionally compare the learned model with hmmlearn, if installed."""
    try:
        from hmmlearn.hmm import CategoricalHMM
    except ImportError:
        return {
            "available": False,
            "note": "hmmlearn is not installed; no library comparison was run.",
        }

    model = CategoricalHMM(
        n_components=NUMBER_OF_HIDDEN_STATES,
        n_iter=MAXIMUM_ITERATIONS,
        tol=CONVERGENCE_TOLERANCE,
        random_state=selected_model["seed"],
        init_params="",
    )
    model.startprob_ = selected_model["pi"].copy()
    model.transmat_ = selected_model["P"].copy()
    model.emissionprob_ = selected_model["E"].copy()
    observation_column = observations.reshape(-1, 1)
    model.fit(observation_column)

    return {
        "available": True,
        "log_likelihood": float(model.score(observation_column)),
        "note": "Hidden-state labels may be permuted when comparing matrices.",
    }


def build_summary(
    observations: np.ndarray,
    models: list[dict],
    selected_model: dict,
    decoded_path: np.ndarray,
    viterbi_log_probability: float,
    library_comparison: dict,
) -> dict:
    """Collect model parameters and evaluation results into one JSON object."""
    initialization_results = []
    for model in models:
        initialization_results.append(
            {
                "seed": model["seed"],
                "iterations": model["iterations"],
                "final_log_likelihood": model["final_log_likelihood"],
                "initial_parameters": {
                    name: values.tolist()
                    for name, values in model["initial_parameters"].items()
                },
                "P": model["P"].tolist(),
                "E": model["E"].tolist(),
                "pi": model["pi"].tolist(),
            }
        )

    hidden_state_interpretations = []
    for state_index, emission_row in enumerate(selected_model["E"]):
        hidden_state_interpretations.append(
            {
                "state": f"S{state_index + 1}",
                "most_likely_symbol": OBSERVATION_SYMBOLS[
                    int(emission_row.argmax())
                ],
                "emission_probabilities": dict(
                    zip(OBSERVATION_SYMBOLS, emission_row.tolist())
                ),
            }
        )

    state_occupancy = {
        f"S{state_index + 1}": int((decoded_path == state_index).sum())
        for state_index in range(NUMBER_OF_HIDDEN_STATES)
    }

    return {
        "dataset_rows": len(observations),
        "symbols": OBSERVATION_SYMBOLS,
        "stopping_rule": (
            f"absolute log-likelihood change < {CONVERGENCE_TOLERANCE:g} "
            f"or {MAXIMUM_ITERATIONS} iterations"
        ),
        "initializations": initialization_results,
        "selected_initialization_seed": selected_model["seed"],
        "selected_model": {
            "P": selected_model["P"].tolist(),
            "E": selected_model["E"].tolist(),
            "pi": selected_model["pi"].tolist(),
        },
        "hidden_state_interpretation": hidden_state_interpretations,
        "viterbi": {
            "sequence_length": len(decoded_path),
            "log_probability": viterbi_log_probability,
            "first_30_states": [
                f"S{state_index + 1}" for state_index in decoded_path[:30]
            ],
            "state_occupancy": state_occupancy,
        },
        "hmmlearn_comparison": library_comparison,
    }


def main() -> None:
    """Load observations, train models, decode, and write results."""
    RESULTS_DIR.mkdir(exist_ok=True)
    observations_frame = pd.read_csv(OBSERVATIONS_FILE)

    # Encode the three named symbols as 0, 1, and 2 in the declared order.
    observations = pd.Categorical(
        observations_frame["symbol"], categories=OBSERVATION_SYMBOLS
    ).codes
    if (observations < 0).any():
        raise ValueError("The observation file contains a missing or unknown symbol.")

    models = [
        train_model(observations, seed)
        for seed in INITIALIZATION_SEEDS
    ]
    selected_model = max(
        models, key=lambda model: model["final_log_likelihood"]
    )

    save_convergence_outputs(models)

    decoded_path, viterbi_log_probability = viterbi_decode(
        observations,
        selected_model["P"],
        selected_model["E"],
        selected_model["pi"],
    )
    decoded_states = [f"S{state_index + 1}" for state_index in decoded_path]

    decoding_frame = pd.DataFrame(
        {
            "t": observations_frame["t"],
            "date": observations_frame["date"],
            "observation": observations_frame["symbol"],
            "viterbi_state": decoded_states,
        }
    )
    decoding_frame.to_csv(RESULTS_DIR / "viterbi_decoding.csv", index=False)

    library_comparison = compare_with_hmmlearn(observations, selected_model)
    summary = build_summary(
        observations,
        models,
        selected_model,
        decoded_path,
        viterbi_log_probability,
        library_comparison,
    )
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "selected_seed": selected_model["seed"],
                "final_log_likelihoods": [
                    model["final_log_likelihood"] for model in models
                ],
                "iterations": [model["iterations"] for model in models],
                "hmmlearn_comparison": library_comparison,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
