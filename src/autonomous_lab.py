
"""
Autonomous virtual laboratory for AEM-Catalyst AI.

Closed-loop experimental selection, simulation,
Gaussian Process training and performance tracking.

All experiments are entirely synthetic.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.dataset import generate_candidates

from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
)

from src.doe import (
    select_initial_indices,
    METHODS,
)

from src.gaussian_process import (
    CatalystGaussianProcess,
)

from src.bayesian_optimization import (
    recommend_next_experiment,
    ACQUISITION_METHODS,
)

from src.active_learning import (
    recommend_active_learning,
    AL_METHODS,
)


STRATEGIES = (
    ACQUISITION_METHODS
    + AL_METHODS
    + ["random"]
)


def run_campaign(
    n_samples=1000,
    n_initial=25,
    budget=50,
    strategy="ei",
    doe_method="lhs",
    seed=42,
    noise_std=3.0,
    verbose=True,
):
    """Execute a complete autonomous campaign."""

    if not 2 <= n_initial <= budget <= n_samples:
        raise ValueError(
            "Require 2 <= initial <= budget <= samples."
        )

    if strategy not in STRATEGIES:
        raise ValueError("Unknown strategy.")

    candidates = generate_candidates(
        n_samples=n_samples,
        seed=seed,
    )

    X = candidates[FEATURE_NAMES].to_numpy()

    rng = np.random.default_rng(seed + 2)

    # Candidate-specific measurement noise ensures
    # fair comparisons between selection strategies.
    measurement_noise = np.random.default_rng(
        seed + 1
    ).normal(0, noise_std, size=n_samples)

    simulator = ElectrocatalystSimulator(
        noise_std=noise_std,
        seed=seed,
    )

    initial_indices = select_initial_indices(
        candidates,
        n_initial=n_initial,
        method=doe_method,
        seed=seed,
    )

    observed_indices = []
    observed_values = []
    history = []

    # Independent validation configurations.
    # These are never available for selection.
    validation = generate_candidates(
        n_samples=300,
        seed=seed + 10000,
    )

    X_validation = validation[
        FEATURE_NAMES
    ].to_numpy()

    y_validation = np.array([
        simulator.evaluate(x, noisy=False)[
            "overpotential_mV"
        ]
        for x in X_validation
    ])

    def perform_experiment(
        index,
        stage,
        predicted=np.nan,
        uncertainty=np.nan,
    ):

        response = simulator.evaluate(
            X[index],
            noisy=False,
        )

        true_value = response["overpotential_mV"]

        measured = (
            true_value + measurement_noise[index]
        )

        observed_indices.append(int(index))
        observed_values.append(float(measured))

        record = {
            "experiment": len(observed_indices),
            "candidate_id": int(
                candidates.iloc[index]["candidate_id"]
            ),
            "stage": stage,
            "strategy": strategy,
            "overpotential_mV": float(measured),
            "true_overpotential_mV": float(true_value),
            "tafel_slope_mV_dec": response[
                "tafel_slope_mV_dec"
            ],
            "degradation_mV_h": response[
                "degradation_mV_h"
            ],
            "predicted_mV": predicted,
            "uncertainty_mV": uncertainty,
            "best_observed_mV": float(
                np.min(observed_values)
            ),
        }

        for name, value in zip(
            FEATURE_NAMES, X[index]
        ):
            record[name] = float(value)

        history.append(record)

    # Stage 1: Initial experimental design
    for index in initial_indices:
        perform_experiment(index, "initial")

    initial_best = float(
        np.min(observed_values)
    )

    if verbose:
        print("\nAEM-Catalyst AI")
        print("Autonomous Experimental Campaign")
        print("-" * 50)
        print(f"Candidate pool: {n_samples}")
        print(f"Initial experiments: {n_initial}")
        print(f"Total budget: {budget}")
        print(f"Strategy: {strategy.upper()}")
        print(f"Initial best: {initial_best:.3f} mV")

    # Stage 2: Closed-loop experimental selection
    while len(observed_indices) <= budget:

        gp = CatalystGaussianProcess(
            noise_std=noise_std,
            seed=seed,
            n_restarts=0,
        )

        gp.fit(
            X[observed_indices],
            observed_values,
        )

        validation_mean, validation_std = (
            gp.predict(X_validation)
        )

        validation_rmse = np.sqrt(
            np.mean(
                (y_validation - validation_mean) ** 2
            )
        )

        history[-1]["validation_RMSE_mV"] = float(
            validation_rmse
        )

        history[-1]["validation_uncertainty_mV"] = (
            float(np.mean(validation_std))
        )

        if len(observed_indices) == budget:
            break

        if strategy in ACQUISITION_METHODS:

            incumbent = float(
                np.min(
                    gp.predict(
                        X[observed_indices],
                        return_std=False,
                    )
                )
            )

            recommendation = (
                recommend_next_experiment(
                    gp,
                    X,
                    observed_indices,
                    incumbent,
                    method=strategy,
                    seed=seed + len(observed_indices),
                )
            )

        elif strategy in AL_METHODS:

            recommendation = (
                recommend_active_learning(
                    gp,
                    X,
                    observed_indices,
                    method=strategy,
                )
            )

        else:

            available = np.setdiff1d(
                np.arange(len(X)),
                observed_indices,
            )

            index = int(rng.choice(available))

            mean, std = gp.predict(X[[index]])

            recommendation = {
                "index": index,
                "predicted_mV": float(mean[0]),
                "uncertainty_mV": float(std[0]),
            }

        perform_experiment(
            recommendation["index"],
            stage="autonomous",
            predicted=recommendation["predicted_mV"],
            uncertainty=recommendation["uncertainty_mV"],
        )

        if verbose:
            latest = history[-1]

            print(
                f"Experiment {latest['experiment']:03d}"
                f" | Candidate {latest['candidate_id']:04d}"
                f" | Measured: "
                f"{latest['overpotential_mV']:.3f} mV"
                f" | Best: "
                f"{latest['best_observed_mV']:.3f} mV"
            )

    results = pd.DataFrame(history)

    results["best_true_mV"] = results[
        "true_overpotential_mV"
    ].cummin()

    best_index = results[
        "overpotential_mV"
    ].idxmin()

    best_candidate = results.loc[best_index]

    final_best = float(
        best_candidate["overpotential_mV"]
    )

    summary = {
        "strategy": strategy,
        "doe_method": doe_method,
        "seed": seed,
        "noise_std_mV": noise_std,
        "candidate_pool": n_samples,
        "initial_experiments": n_initial,
        "total_experiments": len(results),
        "initial_best_mV": initial_best,
        "final_best_mV": final_best,
        "improvement_mV": initial_best - final_best,
        "improvement_percent": (
            100 * (initial_best - final_best)
            / initial_best
        ),
        "best_candidate_id": int(
            best_candidate["candidate_id"]
        ),
        "best_true_mV": float(
            results["true_overpotential_mV"].min()
        ),
        "final_validation_RMSE_mV": float(
            validation_rmse
        ),
        "experimental_utilization_percent": (
            100 * len(results) / n_samples
        ),
    }

    return results, summary


def plot_campaign(
    results,
    n_initial,
    output_dir,
):
    """Generate scientific campaign visualizations."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Optimization convergence
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        results["experiment"],
        results["overpotential_mV"],
        color="steelblue",
        alpha=0.6,
        label="Simulated measurements",
    )

    ax.plot(
        results["experiment"],
        results["best_observed_mV"],
        color="darkgreen",
        linewidth=2.5,
        label="Best observed overpotential",
    )

    ax.axvline(
        n_initial,
        color="red",
        linestyle="--",
        label="Autonomous phase begins",
    )

    ax.set_xlabel("Experiment number")
    ax.set_ylabel("Overpotential (mV)")
    ax.set_title("Autonomous Catalyst Optimization")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "01_optimization_convergence.png",
        dpi=300,
    )
    plt.close(fig)

    # Plot 2: Model learning performance
    valid = results.dropna(
        subset=["validation_RMSE_mV"]
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        valid["experiment"],
        valid["validation_RMSE_mV"],
        marker="o",
        markersize=3,
        label="Validation RMSE",
    )

    ax.plot(
        valid["experiment"],
        valid["validation_uncertainty_mV"],
        marker="s",
        markersize=3,
        label="Mean predictive uncertainty",
    )

    ax.set_xlabel("Observed experiments")
    ax.set_ylabel("Error / uncertainty (mV)")
    ax.set_title("Surrogate Model Learning Progress")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "02_learning_progress.png",
        dpi=300,
    )
    plt.close(fig)

    # Plot 3: Catalyst discovery trajectory
    fig, ax = plt.subplots(figsize=(9, 8))

    x = (
        results["co_fraction"]
        + 0.5 * results["ni_fraction"]
    )

    y = (
        np.sqrt(3) / 2
        * results["ni_fraction"]
    )

    ax.plot(
        [0, 1, 0.5, 0],
        [0, 0, np.sqrt(3)/2, 0],
        color="black",
    )

    scatter = ax.scatter(
        x,
        y,
        c=results["experiment"],
        cmap="viridis",
        s=65,
        edgecolor="black",
        linewidth=0.3,
    )

    best = results["overpotential_mV"].idxmin()

    ax.scatter(
        x.loc[best],
        y.loc[best],
        marker="*",
        color="red",
        s=300,
        edgecolor="black",
        label="Best observed catalyst",
    )

    ax.text(0.5, 0.90, "Ni", ha="center")
    ax.text(-0.03, -0.03, "Fe")
    ax.text(1.02, -0.03, "Co")

    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper right")

    fig.colorbar(
        scatter,
        ax=ax,
        label="Experiment number",
    )

    ax.set_title("Autonomous Catalyst Discovery Space")

    fig.tight_layout()
    fig.savefig(
        output_dir / "03_discovery_trajectory.png",
        dpi=300,
    )
    plt.close(fig)

    # Plot 4: Initial vs autonomous experiments
    initial = results[
        results["stage"] == "initial"
    ]

    autonomous = results[
        results["stage"] == "autonomous"
    ]

    fig, ax = plt.subplots(figsize=(8, 6))

    groups = [initial["overpotential_mV"]]
    labels = ["Initial DoE"]

    if len(autonomous):
        groups.append(
            autonomous["overpotential_mV"]
        )
        labels.append("Autonomous")

    ax.boxplot(
        groups,
        tick_labels=labels,
        patch_artist=True,
    )

    ax.set_ylabel("Overpotential (mV)")
    ax.set_title("Experimental Performance Comparison")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "04_performance_comparison.png",
        dpi=300,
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
        "--budget", type=int, default=50
    )

    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default="ei",
    )

    parser.add_argument(
        "--doe",
        choices=METHODS,
        default="lhs",
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--noise", type=float, default=3.0
    )

    args = parser.parse_args()

    results, summary = run_campaign(
        n_samples=args.samples,
        n_initial=args.initial,
        budget=args.budget,
        strategy=args.strategy,
        doe_method=args.doe,
        seed=args.seed,
        noise_std=args.noise,
    )

    output_dir = (
        Path("results/autonomous")
        / args.strategy
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_dir / "experiment_history.csv",
        index=False,
    )

    pd.DataFrame([summary]).to_csv(
        output_dir / "campaign_summary.csv",
        index=False,
    )

    best = results.loc[
        results["overpotential_mV"].idxmin()
    ]

    best.to_frame().T.to_csv(
        output_dir / "best_catalyst.csv",
        index=False,
    )

    plot_campaign(
        results,
        args.initial,
        output_dir,
    )

    print("\nCampaign Summary")
    print("-" * 50)

    for name, value in summary.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print(f"\nResults saved to: {output_dir}")
    print("Autonomous campaign completed successfully.")
