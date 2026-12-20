
"""
Active Learning for AEM-Catalyst AI.

Implements uncertainty, diversity and hybrid
experimental selection strategies.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import cdist

from src.dataset import generate_candidates

from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
)

from src.doe import (
    normalize_features,
    select_initial_indices,
)

from src.gaussian_process import (
    CatalystGaussianProcess,
)


AL_METHODS = [
    "uncertainty",
    "diversity",
    "hybrid",
]


def normalize_scores(values):
    """Scale acquisition scores between zero and one."""

    values = np.asarray(values, dtype=float)

    minimum = np.min(values)
    maximum = np.max(values)

    if maximum - minimum < 1e-12:
        return np.zeros_like(values)

    return (
        (values - minimum)
        / (maximum - minimum)
    )


def diversity_scores(
    X_candidates,
    X_observed,
):
    """Distance to the nearest observed experiment."""

    candidates = normalize_features(
        X_candidates
    )

    observed = normalize_features(
        X_observed
    )

    distances = cdist(
        candidates,
        observed,
        metric="euclidean",
    )

    return np.min(distances, axis=1)


def recommend_active_learning(
    gp,
    X_candidates,
    observed_indices,
    method="uncertainty",
    weight=0.5,
):
    """Recommend one informative untested experiment."""

    if method not in AL_METHODS:
        raise ValueError(
            f"Unknown Active Learning method: {method}"
        )

    if not 0 <= weight <= 1:
        raise ValueError(
            "Hybrid weight must be between 0 and 1."
        )

    observed_indices = np.asarray(
        observed_indices,
        dtype=int,
    )

    if len(observed_indices) == 0:
        raise ValueError(
            "Initial observations are required."
        )

    available = np.setdiff1d(
        np.arange(len(X_candidates)),
        observed_indices,
    )

    if len(available) == 0:
        raise ValueError(
            "No unexplored candidates remain."
        )

    X_available = X_candidates[available]

    X_observed = X_candidates[
        observed_indices
    ]

    mean, std = gp.predict(X_available)

    diversity = diversity_scores(
        X_available,
        X_observed,
    )

    if method == "uncertainty":

        scores = std

    elif method == "diversity":

        scores = diversity

    else:

        scores = (
            weight * normalize_scores(std)
            + (1 - weight)
            * normalize_scores(diversity)
        )

    local_index = int(np.argmax(scores))

    return {
        "index": int(
            available[local_index]
        ),
        "method": method,
        "predicted_mV": float(
            mean[local_index]
        ),
        "uncertainty_mV": float(
            std[local_index]
        ),
        "diversity_score": float(
            diversity[local_index]
        ),
        "acquisition_score": float(
            scores[local_index]
        ),
    }


def plot_active_learning(
    candidates,
    initial_indices,
    recommendations,
    output_path,
):
    """Visualize Active Learning recommendations."""

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5),
    )

    observed = candidates.iloc[
        initial_indices
    ]

    for ax, recommendation in zip(
        axes, recommendations
    ):

        selected = candidates.iloc[
            recommendation["index"]
        ]

        ax.scatter(
            candidates["fe_fraction"],
            candidates["temperature"],
            color="lightgray",
            s=12,
            alpha=0.5,
            label="Candidate pool",
        )

        ax.scatter(
            observed["fe_fraction"],
            observed["temperature"],
            color="steelblue",
            s=45,
            label="Observed experiments",
        )

        ax.scatter(
            selected["fe_fraction"],
            selected["temperature"],
            color="red",
            marker="*",
            s=250,
            edgecolor="black",
            label="Next experiment",
        )

        ax.set_title(
            recommendation["method"].title()
        )

        ax.set_xlabel("Iron fraction")

        ax.set_ylabel(
            "Synthesis temperature (C)"
        )

        ax.legend(fontsize=8)

        ax.grid(alpha=0.2)

    fig.suptitle(
        "Active Learning Experimental Recommendations"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_strategy_comparison(
    results,
    output_path,
):
    """Compare uncertainty and diversity metrics."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
    )

    methods = results["method"].str.title()

    axes[0].bar(
        methods,
        results["uncertainty_mV"],
        color="steelblue",
    )

    axes[0].set_ylabel(
        "Predictive uncertainty (mV)"
    )

    axes[0].set_title(
        "Uncertainty Comparison"
    )

    axes[1].bar(
        methods,
        results["diversity_score"],
        color="teal",
    )

    axes[1].set_ylabel(
        "Nearest observed distance"
    )

    axes[1].set_title(
        "Experimental Diversity"
    )

    fig.suptitle(
        "Active Learning Strategy Comparison"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--initial",
        type=int,
        default=25,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--noise",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--weight",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    if not 2 <= args.initial < args.samples:
        parser.error(
            "Initial size must be at least 2 "
            "and smaller than the candidate pool."
        )

    candidates = generate_candidates(
        n_samples=args.samples,
        seed=args.seed,
    )

    X = candidates[
        FEATURE_NAMES
    ].to_numpy()

    simulator = ElectrocatalystSimulator(
        noise_std=args.noise,
        seed=args.seed + 1,
    )

    initial_indices = select_initial_indices(
        candidates,
        n_initial=args.initial,
        method="lhs",
        seed=args.seed,
    )

    y_initial = np.array([
        simulator.evaluate(X[i])[
            "overpotential_mV"
        ]
        for i in initial_indices
    ])

    gp = CatalystGaussianProcess(
        noise_std=args.noise,
        seed=args.seed,
    )

    gp.fit(
        X[initial_indices],
        y_initial,
    )

    print("\nAEM-Catalyst AI")
    print("Active Learning")
    print("-" * 45)

    print(
        f"Candidate pool: {len(candidates)}"
    )

    print(
        f"Initial experiments: {args.initial}"
    )

    recommendations = []

    for method in AL_METHODS:

        recommendation = (
            recommend_active_learning(
                gp,
                X,
                initial_indices,
                method=method,
                weight=args.weight,
            )
        )

        index = recommendation["index"]

        recommendation["candidate_id"] = int(
            candidates.iloc[index][
                "candidate_id"
            ]
        )

        for feature, value in zip(
            FEATURE_NAMES, X[index]
        ):
            recommendation[feature] = float(
                value
            )

        recommendations.append(
            recommendation
        )

        print(f"\nMethod: {method.upper()}")

        print(
            "Recommended candidate:",
            recommendation["candidate_id"],
        )

        print(
            f"Predicted overpotential: "
            f"{recommendation['predicted_mV']:.3f} mV"
        )

        print(
            f"Predictive uncertainty: "
            f"{recommendation['uncertainty_mV']:.3f} mV"
        )

        print(
            f"Diversity score: "
            f"{recommendation['diversity_score']:.4f}"
        )

    results = pd.DataFrame(
        recommendations
    )

    output_dir = Path(
        "results/active_learning"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_dir / "recommendations.csv",
        index=False,
    )

    plot_active_learning(
        candidates,
        initial_indices,
        recommendations,
        output_dir / "experimental_selection.png",
    )

    plot_strategy_comparison(
        results,
        output_dir / "strategy_comparison.png",
    )

    print(
        "\nResults saved to results/active_learning/"
    )

    print(
        "Active Learning completed successfully."
    )
