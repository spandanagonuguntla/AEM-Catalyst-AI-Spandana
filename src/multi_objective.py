
"""
AEM-Catalyst AI
Multi-Objective Bayesian Optimization

Autonomous Ni-Fe-Co OER electrocatalyst discovery
using ParEGO-inspired randomized scalarization.

All electrochemical responses are synthetic.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from scipy.stats import norm
from sklearn.preprocessing import MinMaxScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from src.dataset import generate_candidates
from src.simulator import ElectrocatalystSimulator, FEATURE_NAMES
from src.doe import select_initial_indices


OBJECTIVES = [
    "overpotential_mV",
    "tafel_slope_mV_dec",
    "degradation_mV_h",
]

OBJECTIVE_LABELS = [
    "Overpotential (mV)",
    "Tafel slope (mV/dec)",
    "Degradation rate (mV/h)",
]


def pareto_mask(values):
    """Identify non-dominated solutions for minimization."""

    values = np.asarray(values, dtype=float)

    if values.ndim != 2:
        raise ValueError("Expected a 2D objective array.")

    if not np.isfinite(values).all():
        raise ValueError("Objective values must be finite.")

    mask = np.ones(len(values), dtype=bool)

    for i, point in enumerate(values):

        dominated = (
            np.all(values <= point, axis=1)
            & np.any(values < point, axis=1)
        )

        mask[i] = not np.any(dominated)

    return mask


def normalize_objectives(values):
    """Normalize observed objective values."""

    values = np.asarray(values, dtype=float)

    minimum = values.min(axis=0)
    maximum = values.max(axis=0)

    scale = np.maximum(maximum - minimum, 1e-12)

    return (values - minimum) / scale


def scalarize(values, weights, rho=0.05):
    """Augmented Tchebycheff scalarization."""

    weighted = values * weights

    return (
        np.max(weighted, axis=1)
        + rho * np.sum(weighted, axis=1)
    )


def expected_improvement(mean, std, best, xi=0.01):
    """Expected Improvement for minimization."""

    improvement = best - mean - xi

    safe_std = np.maximum(std, 1e-12)

    z = improvement / safe_std

    scores = (
        improvement * norm.cdf(z)
        + safe_std * norm.pdf(z)
    )

    return np.where(std > 1e-12, scores, 0.0)


def fit_surrogate(X, y, seed):
    """Train a Gaussian Process surrogate."""

    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(
            length_scale=np.ones(X.shape[1]),
            length_scale_bounds=(1e-2, 1e2),
            nu=2.5,
        )
    )

    model = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=True,
        n_restarts_optimizer=0,
        random_state=seed,
    )

    model.fit(X, y)

    return model


def run_multi_objective(
    n_samples=1000,
    n_initial=25,
    budget=50,
    seed=42,
):

    if not 2 <= n_initial <= budget <= n_samples:
        raise ValueError(
            "Require 2 <= initial <= budget <= samples."
        )

    rng = np.random.default_rng(seed + 10)

    candidates = generate_candidates(
        n_samples=n_samples,
        seed=seed,
    )

    X = candidates[FEATURE_NAMES].to_numpy()

    X_normalized = MinMaxScaler().fit_transform(X)

    simulator = ElectrocatalystSimulator(
        noise_std=0.0,
        seed=seed,
    )

    initial_indices = select_initial_indices(
        candidates,
        n_initial=n_initial,
        method="lhs",
        seed=seed,
    )

    observed_indices = []
    observed_values = []
    records = []

    def evaluate_candidate(
        index,
        stage,
        weights=None,
        acquisition=np.nan,
    ):

        response = simulator.evaluate(
            X[index],
            noisy=False,
        )

        objectives = [
            float(response[name])
            for name in OBJECTIVES
        ]

        observed_indices.append(int(index))
        observed_values.append(objectives)

        record = {
            "experiment": len(observed_indices),
            "candidate_id": int(
                candidates.iloc[index]["candidate_id"]
            ),
            "stage": stage,
            "acquisition_score": acquisition,
        }

        for name, value in zip(FEATURE_NAMES, X[index]):
            record[name] = float(value)

        for name, value in zip(OBJECTIVES, objectives):
            record[name] = value

        for j, name in enumerate(OBJECTIVES):

            record[f"weight_{name}"] = (
                float(weights[j])
                if weights is not None
                else np.nan
            )

        record["pareto_count"] = int(
            pareto_mask(observed_values).sum()
        )

        records.append(record)

    # Stage 1: Initial Design of Experiments

    for index in initial_indices:

        evaluate_candidate(
            index,
            stage="initial",
        )

    print("\nAEM-Catalyst AI")
    print("Multi-Objective Bayesian Optimization")
    print("-" * 60)

    print(f"Candidate pool: {n_samples}")
    print(f"Initial experiments: {n_initial}")
    print(f"Total budget: {budget}")
    print("Objectives:", OBJECTIVES)

    # Stage 2: Autonomous experimental selection

    while len(observed_indices) < budget:

        Y = np.asarray(observed_values)

        Y_normalized = normalize_objectives(Y)

        weights = rng.dirichlet(
            np.ones(len(OBJECTIVES))
        )

        scalar_targets = scalarize(
            Y_normalized,
            weights,
        )

        gp = fit_surrogate(
            X_normalized[observed_indices],
            scalar_targets,
            seed,
        )

        available = np.setdiff1d(
            np.arange(n_samples),
            observed_indices,
        )

        mean, std = gp.predict(
            X_normalized[available],
            return_std=True,
        )

        best = float(np.min(scalar_targets))

        scores = expected_improvement(
            mean,
            std,
            best,
        )

        local_index = int(np.argmax(scores))

        next_index = int(available[local_index])

        evaluate_candidate(
            next_index,
            stage="autonomous",
            weights=weights,
            acquisition=float(scores[local_index]),
        )

        latest = records[-1]

        print(
            f"Experiment {latest['experiment']:03d}"
            f" | Candidate {latest['candidate_id']:04d}"
            f" | Overpotential: "
            f"{latest['overpotential_mV']:.2f}"
            f" | Tafel: "
            f"{latest['tafel_slope_mV_dec']:.2f}"
            f" | Degradation: "
            f"{latest['degradation_mV_h']:.3f}"
            f" | Pareto size: "
            f"{latest['pareto_count']}"
        )

    results = pd.DataFrame(records)

    Y = results[OBJECTIVES].to_numpy()

    results["pareto_optimal"] = pareto_mask(Y)

    normalized = normalize_objectives(Y)

    results["ideal_distance"] = np.linalg.norm(
        normalized,
        axis=1,
    )

    pareto = results[
        results["pareto_optimal"]
    ].copy()

    compromise = pareto.loc[
        pareto["ideal_distance"].idxmin()
    ]

    initial = results.iloc[:n_initial]

    summary = {
        "candidate_pool": n_samples,
        "initial_experiments": n_initial,
        "total_experiments": len(results),
        "pareto_candidates": len(pareto),
        "compromise_candidate_id": int(
            compromise["candidate_id"]
        ),
        "seed": seed,
        "measurement_noise": 0.0,
        "experimental_utilization_percent": (
            100 * len(results) / n_samples
        ),
    }

    for objective in OBJECTIVES:

        initial_best = float(initial[objective].min())
        final_best = float(results[objective].min())

        summary[f"initial_best_{objective}"] = initial_best

        summary[f"final_best_{objective}"] = final_best

        summary[f"compromise_{objective}"] = float(
            compromise[objective]
        )

        summary[f"improvement_percent_{objective}"] = (
            100 * (initial_best - final_best) / initial_best
            if initial_best != 0
            else np.nan
        )

    return results, pareto, compromise, summary


def save_figure(fig, output_dir, filename):

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_pareto_projections(
    results, compromise, output_dir
):

    fig, axes = plt.subplots(
        1, 3, figsize=(18, 5)
    )

    pairs = [(0, 1), (0, 2), (1, 2)]

    pareto = results[
        results["pareto_optimal"]
    ]

    for ax, (i, j) in zip(axes, pairs):

        x = OBJECTIVES[i]
        y = OBJECTIVES[j]

        ax.scatter(
            results[x],
            results[y],
            color="lightgray",
            s=45,
            label="Evaluated candidates",
        )

        ax.scatter(
            pareto[x],
            pareto[y],
            color="teal",
            s=65,
            edgecolor="black",
            linewidth=0.4,
            label="3D Pareto-optimal",
        )

        ax.scatter(
            compromise[x],
            compromise[y],
            marker="*",
            color="orange",
            edgecolor="black",
            s=250,
            label="Compromise candidate",
        )

        ax.set_xlabel(OBJECTIVE_LABELS[i])
        ax.set_ylabel(OBJECTIVE_LABELS[j])

        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Multi-Objective Catalyst Performance Trade-offs"
    )

    save_figure(
        fig,
        output_dir,
        "01_pareto_projections.png",
    )


def plot_objective_convergence(
    results, n_initial, output_dir
):

    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5)
    )

    for ax, objective, label in zip(
        axes, OBJECTIVES, OBJECTIVE_LABELS
    ):

        ax.scatter(
            results["experiment"],
            results[objective],
            alpha=0.4,
            color="steelblue",
            label="Synthetic evaluations",
        )

        ax.plot(
            results["experiment"],
            results[objective].cummin(),
            color="darkgreen",
            linewidth=2,
            label="Best observed",
        )

        ax.axvline(
            n_initial,
            color="red",
            linestyle="--",
            label="Autonomous phase",
        )

        ax.set_xlabel("Experiment number")
        ax.set_ylabel(label)

        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Multi-Objective Optimization Convergence"
    )

    save_figure(
        fig,
        output_dir,
        "02_objective_convergence.png",
    )


def plot_pareto_composition(
    results, compromise, output_dir
):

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
        [0, 0, np.sqrt(3) / 2, 0],
        color="black",
    )

    ax.scatter(
        x,
        y,
        color="lightgray",
        s=45,
        label="Evaluated catalysts",
    )

    mask = results["pareto_optimal"]

    ax.scatter(
        x[mask],
        y[mask],
        color="teal",
        s=80,
        edgecolor="black",
        label="Pareto-optimal catalysts",
    )

    cx = (
        compromise["co_fraction"]
        + 0.5 * compromise["ni_fraction"]
    )

    cy = (
        np.sqrt(3) / 2
        * compromise["ni_fraction"]
    )

    ax.scatter(
        cx,
        cy,
        marker="*",
        color="orange",
        s=300,
        edgecolor="black",
        label="Compromise catalyst",
    )

    ax.text(0.5, 0.90, "Ni", ha="center")
    ax.text(-0.03, -0.03, "Fe")
    ax.text(1.02, -0.03, "Co")

    ax.set_aspect("equal")
    ax.axis("off")

    ax.legend(loc="upper right")

    ax.set_title(
        "Pareto-Optimal Ni-Fe-Co Composition Space"
    )

    save_figure(
        fig,
        output_dir,
        "03_pareto_composition.png",
    )


def plot_parallel_coordinates(results, output_dir):

    normalized = normalize_objectives(
        results[OBJECTIVES].to_numpy()
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (_, row) in enumerate(results.iterrows()):

        optimal = row["pareto_optimal"]

        ax.plot(
            range(len(OBJECTIVES)),
            normalized[i],
            color="teal" if optimal else "gray",
            alpha=0.8 if optimal else 0.15,
            linewidth=2 if optimal else 1,
        )

    ax.set_xticks(range(len(OBJECTIVES)))
    ax.set_xticklabels(OBJECTIVE_LABELS)

    ax.set_ylabel(
        "Normalized objective (lower is better)"
    )

    ax.set_title(
        "Parallel Coordinates: Catalyst Trade-offs"
    )

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "04_parallel_coordinates.png",
    )


def plot_interactive_3d(
    results, compromise, output_dir
):

    df = results.copy()

    df["category"] = np.where(
        df["pareto_optimal"],
        "Pareto-optimal",
        "Dominated",
    )

    df.loc[
        df["candidate_id"] == compromise["candidate_id"],
        "category",
    ] = "Compromise"

    fig = px.scatter_3d(
        df,
        x=OBJECTIVES[0],
        y=OBJECTIVES[1],
        z=OBJECTIVES[2],
        color="category",
        hover_data=[
            "candidate_id",
            "experiment",
        ] + list(FEATURE_NAMES),
        color_discrete_map={
            "Pareto-optimal": "teal",
            "Dominated": "lightgray",
            "Compromise": "orange",
        },
        labels=dict(zip(OBJECTIVES, OBJECTIVE_LABELS)),
        title="Interactive Multi-Objective Catalyst Discovery",
    )

    fig.update_traces(marker=dict(size=6))

    fig.write_html(
        output_dir / "05_interactive_pareto_3d.html"
    )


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
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--output",
        default="results/multi_objective",
    )

    args = parser.parse_args()

    results, pareto, compromise, summary = (
        run_multi_objective(
            n_samples=args.samples,
            n_initial=args.initial,
            budget=args.budget,
            seed=args.seed,
        )
    )

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_dir / "experiment_history.csv",
        index=False,
    )

    pareto.to_csv(
        output_dir / "pareto_candidates.csv",
        index=False,
    )

    compromise.to_frame().T.to_csv(
        output_dir / "compromise_candidate.csv",
        index=False,
    )

    pd.DataFrame([summary]).to_csv(
        output_dir / "campaign_summary.csv",
        index=False,
    )

    plot_pareto_projections(
        results, compromise, output_dir
    )

    plot_objective_convergence(
        results, args.initial, output_dir
    )

    plot_pareto_composition(
        results, compromise, output_dir
    )

    plot_parallel_coordinates(
        results, output_dir
    )

    plot_interactive_3d(
        results, compromise, output_dir
    )

    print("\nMulti-Objective Campaign Summary")
    print("-" * 60)

    for name, value in summary.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print(f"\nResults saved to: {output_dir}")

    print(
        "Multi-objective optimization completed successfully."
    )
