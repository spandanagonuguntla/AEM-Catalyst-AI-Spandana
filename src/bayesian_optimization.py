
"""
Bayesian Optimization for AEM-Catalyst AI.

Implements acquisition functions for minimizing
synthetic OER overpotential.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm

from src.dataset import generate_candidates
from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
)
from src.doe import (
    select_initial_indices,
    normalize_features,
)
from src.gaussian_process import CatalystGaussianProcess


ACQUISITION_METHODS = [
    "ei",
    "pi",
    "lcb",
    "ts",
]


def expected_improvement(
    mean, std, best, xi=0.1
):
    """Expected improvement for minimization."""

    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)

    improvement = best - mean - xi

    z = np.divide(
        improvement,
        std,
        out=np.zeros_like(mean),
        where=std > 1e-12,
    )

    ei = (
        improvement * norm.cdf(z)
        + std * norm.pdf(z)
    )

    return np.where(
        std > 1e-12,
        np.maximum(ei, 0.0),
        np.maximum(improvement, 0.0),
    )


def probability_of_improvement(
    mean, std, best, xi=0.1
):
    """Probability of improving the incumbent."""

    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)

    improvement = best - mean - xi

    z = np.divide(
        improvement,
        std,
        out=np.zeros_like(mean),
        where=std > 1e-12,
    )

    return np.where(
        std > 1e-12,
        norm.cdf(z),
        (improvement > 0).astype(float),
    )


def lower_confidence_bound(
    mean, std, kappa=2.0
):
    """Lower confidence bound for minimization."""

    return mean - kappa * std


def acquisition_scores(
    gp,
    X_candidates,
    best,
    method="ei",
    xi=0.1,
    kappa=2.0,
    seed=42,
):
    """
    Return acquisition scores.

    Higher scores always indicate more desirable
    experimental candidates.
    """

    if method not in ACQUISITION_METHODS:
        raise ValueError(
            f"Unknown acquisition method: {method}"
        )

    if xi < 0 or kappa < 0:
        raise ValueError(
            "Exploration parameters must be non-negative."
        )

    mean, std = gp.predict(X_candidates)

    if method == "ei":

        scores = expected_improvement(
            mean, std, best, xi
        )

    elif method == "pi":

        scores = probability_of_improvement(
            mean, std, best, xi
        )

    elif method == "lcb":

        scores = -lower_confidence_bound(
            mean, std, kappa
        )

    else:

        # Draw a correlated posterior function.
        # Full posterior sampling is expensive
        # for very large candidate pools.

        if len(X_candidates) > 2000:
            raise ValueError(
                "Exact Thompson Sampling supports "
                "up to 2000 available candidates."
            )

        normalized = normalize_features(
            X_candidates
        )

        posterior_sample = gp.model.sample_y(
            normalized,
            n_samples=1,
            random_state=seed,
        ).ravel()

        scores = -posterior_sample

    return scores, mean, std


def recommend_next_experiment(
    gp,
    X_candidates,
    observed_indices,
    best,
    method="ei",
    xi=0.1,
    kappa=2.0,
    seed=42,
):
    """Recommend one previously untested candidate."""

    available = np.setdiff1d(
        np.arange(len(X_candidates)),
        np.asarray(observed_indices, dtype=int),
    )

    if len(available) == 0:
        raise ValueError(
            "No unexplored candidates remain."
        )

    scores, mean, std = acquisition_scores(
        gp,
        X_candidates[available],
        best,
        method,
        xi,
        kappa,
        seed,
    )

    local_index = int(np.argmax(scores))

    return {
        "index": int(available[local_index]),
        "predicted_mV": float(mean[local_index]),
        "uncertainty_mV": float(std[local_index]),
        "acquisition_score": float(
            scores[local_index]
        ),
        "method": method,
    }


def plot_acquisition_comparison(
    results, output_path
):
    """Visualize recommended catalyst experiments."""

    methods = results["method"].str.upper()

    predicted = results["predicted_mV"]
    uncertainty = results["uncertainty_mV"]

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    axes[0].bar(
        methods,
        predicted,
        yerr=1.96 * uncertainty,
        capsize=5,
        color="steelblue",
    )

    axes[0].set_ylabel(
        "Predicted overpotential (mV)"
    )

    axes[0].set_title(
        "Recommended Catalyst Performance"
    )

    axes[1].bar(
        methods,
        uncertainty,
        color="teal",
    )

    axes[1].set_ylabel(
        "Predictive standard deviation (mV)"
    )

    axes[1].set_title(
        "Uncertainty of Recommended Candidates"
    )

    fig.suptitle(
        "Bayesian Optimization Acquisition Strategies"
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
        "--samples", type=int, default=1000
    )

    parser.add_argument(
        "--initial", type=int, default=25
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--noise", type=float, default=3.0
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

    X = candidates[FEATURE_NAMES].to_numpy()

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

    # Evaluate only the initial experiments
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

    # Posterior mean incumbent reduces the
    # influence of noisy individual observations.
    best = float(
        np.min(
            gp.predict(
                X[initial_indices],
                return_std=False,
            )
        )
    )

    print("\nAEM-Catalyst AI")
    print("Bayesian Optimization")
    print("-" * 45)

    print(f"Candidate pool: {len(X)}")
    print(f"Initial experiments: {args.initial}")

    print(
        f"Best observed performance: "
        f"{np.min(y_initial):.3f} mV"
    )

    print(
        f"Estimated incumbent: {best:.3f} mV"
    )

    recommendations = []

    for method in ACQUISITION_METHODS:

        if (
            method == "ts"
            and len(X) - len(initial_indices) > 2000
        ):
            print("\nSkipping exact Thompson Sampling.")
            continue

        recommendation = recommend_next_experiment(
            gp,
            X,
            initial_indices,
            best,
            method=method,
            seed=args.seed,
        )

        index = recommendation["index"]

        recommendation["candidate_id"] = int(
            candidates.iloc[index]["candidate_id"]
        )

        for feature, value in zip(
            FEATURE_NAMES, X[index]
        ):
            recommendation[feature] = float(value)

        recommendations.append(recommendation)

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

    results = pd.DataFrame(recommendations)

    output_dir = Path("results/bo")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_dir / "recommendations.csv",
        index=False,
    )

    plot_acquisition_comparison(
        results,
        output_dir / "acquisition_comparison.png",
    )

    print("\nResults saved to results/bo/")
    print("Bayesian Optimization completed.")
