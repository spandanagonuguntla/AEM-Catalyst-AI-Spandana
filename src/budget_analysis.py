
"""
AEM-Catalyst AI
Experimental Budget and Scalability Analysis

Comparison of Bayesian Optimization, Active Learning
and random sampling under different experimental budgets.

All electrochemical responses are synthetic.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm

from sklearn.preprocessing import MinMaxScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from src.dataset import generate_candidates
from src.simulator import ElectrocatalystSimulator, FEATURE_NAMES
from src.doe import select_initial_indices


TARGET = "overpotential_mV"

SCENARIOS = [
    ("Very low budget", 1000, 10, 25),
    ("Low budget", 1000, 25, 50),
    ("Medium budget", 1000, 50, 100),
    ("High budget", 1000, 100, 200),
    ("Large search space", 5000, 25, 50),
    ("Scalability test", 10000, 25, 50),
]

STRATEGIES = [
    "ei",
    "uncertainty",
    "random",
]

STRATEGY_LABELS = {
    "ei": "Expected Improvement",
    "uncertainty": "Active Learning",
    "random": "Random Sampling",
}

COLORS = {
    "ei": "teal",
    "uncertainty": "steelblue",
    "random": "darkorange",
}


def save_figure(fig, output_dir, filename):

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def expected_improvement(mean, std, best, xi=0.01):

    std = np.maximum(std, 1e-10)

    improvement = best - mean - xi

    z = improvement / std

    return (
        improvement * norm.cdf(z)
        + std * norm.pdf(z)
    )


def fit_gp(X, y, seed, kernel=None, optimize=True):

    if kernel is None:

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
        optimizer=(
            "fmin_l_bfgs_b"
            if optimize
            else None
        ),
        n_restarts_optimizer=0,
        random_state=seed,
    )

    model.fit(X, y)

    return model


def predict_in_batches(model, X, batch_size=2000):

    means = []
    deviations = []

    for start in range(0, len(X), batch_size):

        batch = X[start:start + batch_size]

        mean, std = model.predict(
            batch,
            return_std=True,
        )

        means.append(mean)
        deviations.append(std)

    return (
        np.concatenate(means),
        np.concatenate(deviations),
    )


def run_campaign(
    scenario,
    candidates,
    y_true,
    initial_indices,
    budget,
    strategy,
    seed,
    noise_std=3.0,
    refit_interval=10,
):

    start_time = time.perf_counter()

    rng = np.random.default_rng(seed + 500)

    noise_rng = np.random.default_rng(seed + 1000)

    n_samples = len(candidates)

    X = candidates[list(FEATURE_NAMES)].to_numpy()

    X_scaled = MinMaxScaler().fit_transform(X)

    # Shared candidate-specific synthetic noise.
    # All strategies receive identical observations
    # when evaluating the same candidate.

    y_observed = (
        y_true
        + noise_rng.normal(
            0.0,
            noise_std,
            size=n_samples,
        )
    )

    observed = []

    history = []

    global_best = float(np.min(y_true))

    kernel = None

    def record_experiment(index, stage):

        observed.append(int(index))

        best_position = int(
            np.argmin(y_observed[observed])
        )

        recommended_index = observed[best_position]

        best_observed = float(
            y_observed[recommended_index]
        )

        best_true = float(
            np.min(y_true[observed])
        )

        history.append({
            "scenario": scenario,
            "strategy": strategy,
            "seed": seed,
            "experiment": len(observed),
            "stage": stage,
            "candidate_id": int(
                candidates.iloc[index]["candidate_id"]
            ),
            "observed_mV": float(y_observed[index]),
            "best_observed_mV": best_observed,
            "best_true_mV": best_true,
            "regret_mV": best_true - global_best,
            "recommendation_regret_mV": (
                float(y_true[recommended_index])
                - global_best
            ),
        })

    # Initial Design of Experiments.

    for index in initial_indices:

        record_experiment(
            index,
            stage="initial",
        )

    initial_best = float(
        np.min(y_true[observed])
    )

    # Autonomous experimental selection.

    while len(observed) < budget:

        available = np.setdiff1d(
            np.arange(n_samples),
            observed,
        )

        if strategy == "random":

            next_index = int(
                rng.choice(available)
            )

        else:

            iteration = (
                len(observed) - len(initial_indices)
            )

            optimize_kernel = (
                kernel is None
                or iteration % refit_interval == 0
            )

            gp = fit_gp(
                X_scaled[observed],
                y_observed[observed],
                seed,
                kernel=kernel,
                optimize=optimize_kernel,
            )

            kernel = gp.kernel_

            mean, std = predict_in_batches(
                gp,
                X_scaled[available],
            )

            if strategy == "ei":

                incumbent = float(
                    np.min(
                        gp.predict(X_scaled[observed])
                    )
                )

                scores = expected_improvement(
                    mean,
                    std,
                    incumbent,
                )

            elif strategy == "uncertainty":

                scores = std

            else:

                raise ValueError(
                    f"Unknown strategy: {strategy}"
                )

            next_index = int(
                available[np.argmax(scores)]
            )

        record_experiment(
            next_index,
            stage="autonomous",
        )

    elapsed = time.perf_counter() - start_time

    final_best = float(
        np.min(y_true[observed])
    )

    recommended_index = observed[
        int(np.argmin(y_observed[observed]))
    ]

    summary = {
        "scenario": scenario,
        "strategy": strategy,
        "seed": seed,
        "candidate_pool": n_samples,
        "initial_experiments": len(initial_indices),
        "total_experiments": budget,
        "initial_best_mV": initial_best,
        "final_best_mV": final_best,
        "global_best_mV": global_best,
        "final_regret_mV": final_best - global_best,
        "recommended_true_mV": float(
            y_true[recommended_index]
        ),
        "recommendation_regret_mV": float(
            y_true[recommended_index] - global_best
        ),
        "improvement_mV": initial_best - final_best,
        "improvement_percent": (
            100 * (initial_best - final_best)
            / max(abs(initial_best), 1e-10)
        ),
        "utilization_percent": (
            100 * budget / n_samples
        ),
        "runtime_seconds": elapsed,
    }

    return summary, pd.DataFrame(history)


def run_budget_analysis(
    seeds=(42, 43, 44),
    quick=False,
    output="results/budget_analysis",
):

    output_dir = Path(output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    scenarios = SCENARIOS

    if quick:

        scenarios = SCENARIOS[:2]

        seeds = seeds[:1]

    total_campaigns = (
        len(scenarios)
        * len(STRATEGIES)
        * len(seeds)
    )

    summaries = []
    histories = []

    completed = 0

    print("\nAEM-Catalyst AI")
    print("Experimental Budget and Scalability Analysis")
    print("-" * 60)

    print(f"Total campaigns: {total_campaigns}")

    for scenario, pool, initial, budget in scenarios:

        print(f"\nScenario: {scenario}")

        print(
            f"Pool: {pool} | Initial: {initial}"
            f" | Budget: {budget}"
        )

        for seed in seeds:

            candidates = generate_candidates(
                n_samples=pool,
                seed=seed,
            )

            simulator = ElectrocatalystSimulator(
                noise_std=0.0,
                seed=seed,
            )

            X = candidates[
                list(FEATURE_NAMES)
            ].to_numpy()

            # Full synthetic oracle used for retrospective
            # benchmarking, never acquisition selection.

            y_true = np.array([
                simulator.evaluate(
                    row,
                    noisy=False,
                )[TARGET]
                for row in X
            ])

            initial_indices = select_initial_indices(
                candidates,
                n_initial=initial,
                method="lhs",
                seed=seed,
            )

            for strategy in STRATEGIES:

                summary, history = run_campaign(
                    scenario=scenario,
                    candidates=candidates,
                    y_true=y_true,
                    initial_indices=initial_indices,
                    budget=budget,
                    strategy=strategy,
                    seed=seed,
                )

                summaries.append(summary)
                histories.append(history)

                completed += 1

                print(
                    f"[{completed}/{total_campaigns}]"
                    f" {strategy.upper()}"
                    f" | Seed: {seed}"
                    f" | Best: "
                    f"{summary['final_best_mV']:.3f} mV"
                    f" | Regret: "
                    f"{summary['final_regret_mV']:.3f} mV"
                    f" | Runtime: "
                    f"{summary['runtime_seconds']:.2f} s"
                )

                # Save progress after each campaign.

                pd.DataFrame(summaries).to_csv(
                    output_dir / "campaign_results.csv",
                    index=False,
                )

                pd.concat(
                    histories,
                    ignore_index=True,
                ).to_csv(
                    output_dir / "convergence_history.csv",
                    index=False,
                )

    results = pd.DataFrame(summaries)

    history = pd.concat(
        histories,
        ignore_index=True,
    )

    aggregated = results.groupby(
        [
            "scenario",
            "strategy",
            "candidate_pool",
            "initial_experiments",
            "total_experiments",
        ],
        sort=False,
    ).agg(
        mean_best_mV=("final_best_mV", "mean"),
        std_best_mV=("final_best_mV", "std"),
        mean_regret_mV=("final_regret_mV", "mean"),
        std_regret_mV=("final_regret_mV", "std"),
        mean_recommendation_regret_mV=(
            "recommendation_regret_mV", "mean"
        ),
        mean_improvement_percent=(
            "improvement_percent", "mean"
        ),
        mean_runtime_seconds=(
            "runtime_seconds", "mean"
        ),
        utilization_percent=(
            "utilization_percent", "mean"
        ),
        runs=("seed", "count"),
    ).reset_index()

    aggregated.to_csv(
        output_dir / "budget_summary.csv",
        index=False,
    )

    create_plots(
        results,
        history,
        aggregated,
        scenarios,
        output_dir,
    )

    print("\nExperimental Budget Summary")
    print("-" * 60)

    print(
        aggregated[
            [
                "scenario",
                "strategy",
                "mean_best_mV",
                "mean_regret_mV",
                "mean_runtime_seconds",
            ]
        ].round(4).to_string(index=False)
    )

    print(f"\nResults saved to: {output_dir}")

    print(
        "Budget and scalability analysis "
        "completed successfully."
    )

    return results, aggregated, history


def create_plots(
    results,
    history,
    aggregated,
    scenarios,
    output_dir,
):

    # Figure 1: Regret versus experimental budget.

    subset = aggregated[
        aggregated["candidate_pool"] == 1000
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    for strategy in STRATEGIES:

        group = subset[
            subset["strategy"] == strategy
        ].sort_values("total_experiments")

        ax.errorbar(
            group["total_experiments"],
            group["mean_regret_mV"],
            yerr=group["std_regret_mV"].fillna(0),
            marker="o",
            linewidth=2,
            capsize=4,
            color=COLORS[strategy],
            label=STRATEGY_LABELS[strategy],
        )

    ax.set_xlabel("Total experimental budget")
    ax.set_ylabel("Mean final regret (mV)")
    ax.set_title("Experimental Budget versus Optimization Performance")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "01_budget_vs_regret.png",
    )

    # Figure 2: Convergence for each scenario.

    fig, axes = plt.subplots(
        2, 3,
        figsize=(19, 11),
        squeeze=False,
    )

    for ax, configuration in zip(
        axes.ravel(),
        scenarios,
    ):

        scenario, pool, initial, budget = configuration

        for strategy in STRATEGIES:

            subset = history[
                (history["scenario"] == scenario)
                & (history["strategy"] == strategy)
            ]

            stats = subset.groupby(
                "experiment"
            )["regret_mV"].agg(
                ["mean", "std"]
            ).reset_index()

            std = stats["std"].fillna(0)

            ax.plot(
                stats["experiment"],
                stats["mean"],
                color=COLORS[strategy],
                label=STRATEGY_LABELS[strategy],
            )

            ax.fill_between(
                stats["experiment"],
                np.maximum(
                    stats["mean"] - std,
                    0,
                ),
                stats["mean"] + std,
                color=COLORS[strategy],
                alpha=0.15,
            )

        ax.axvline(
            initial,
            color="gray",
            linestyle="--",
        )

        ax.set_title(
            f"{scenario}\n"
            f"Pool={pool}, Budget={budget}"
        )

        ax.set_xlabel("Experiment number")
        ax.set_ylabel("Simple regret (mV)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    for ax in axes.ravel()[len(scenarios):]:

        ax.axis("off")

    save_figure(
        fig,
        output_dir,
        "02_convergence_by_scenario.png",
    )

    # Figure 3: Candidate pool scalability.
    # Fixed initial and total experimental budgets.

    subset = aggregated[
        (aggregated["initial_experiments"] == 25)
        & (aggregated["total_experiments"] == 50)
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6),
    )

    for strategy in STRATEGIES:

        group = subset[
            subset["strategy"] == strategy
        ].sort_values("candidate_pool")

        axes[0].plot(
            group["candidate_pool"],
            group["mean_regret_mV"],
            marker="o",
            color=COLORS[strategy],
            label=STRATEGY_LABELS[strategy],
        )

        axes[1].plot(
            group["candidate_pool"],
            group["mean_runtime_seconds"],
            marker="o",
            color=COLORS[strategy],
            label=STRATEGY_LABELS[strategy],
        )

    axes[0].set_ylabel("Mean final regret (mV)")
    axes[0].set_title("Search Space versus Performance")

    axes[1].set_ylabel("Mean runtime (seconds)")
    axes[1].set_title("Computational Scalability")

    for ax in axes:

        ax.set_xlabel("Candidate pool size")
        ax.legend()
        ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "03_candidate_pool_scalability.png",
    )

    # Figure 4: Strategy comparison.

    pivot = aggregated.pivot(
        index="scenario",
        columns="strategy",
        values="mean_regret_mV",
    )

    order = [s[0] for s in scenarios]

    pivot = pivot.reindex(order)

    fig, ax = plt.subplots(figsize=(12, 7))

    pivot.rename(
        columns=STRATEGY_LABELS
    ).plot(
        kind="bar",
        ax=ax,
    )

    ax.set_ylabel("Mean final regret (mV)")
    ax.set_xlabel("Experimental scenario")
    ax.set_title("Strategy Performance Across Experimental Scenarios")

    ax.tick_params(
        axis="x",
        rotation=25,
    )

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "04_strategy_comparison.png",
    )

    # Figure 5: Experimental efficiency.

    fig, ax = plt.subplots(figsize=(10, 7))

    for strategy in STRATEGIES:

        group = aggregated[
            aggregated["strategy"] == strategy
        ]

        ax.scatter(
            group["utilization_percent"],
            group["mean_regret_mV"],
            s=100,
            color=COLORS[strategy],
            label=STRATEGY_LABELS[strategy],
        )

    ax.set_xlabel("Candidate pool evaluated (%)")
    ax.set_ylabel("Mean final regret (mV)")
    ax.set_title("Experimental Resource Efficiency")

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "05_experimental_efficiency.png",
    )

    # Figure 6: Runtime comparison.

    pivot = aggregated.pivot(
        index="scenario",
        columns="strategy",
        values="mean_runtime_seconds",
    ).reindex(order)

    fig, ax = plt.subplots(figsize=(12, 7))

    pivot.rename(
        columns=STRATEGY_LABELS
    ).plot(
        kind="bar",
        ax=ax,
    )

    ax.set_ylabel("Mean runtime (seconds)")
    ax.set_xlabel("Experimental scenario")
    ax.set_title("Computational Cost of Experimental Strategies")

    ax.tick_params(
        axis="x",
        rotation=25,
    )

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "06_runtime_comparison.png",
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small preliminary benchmark.",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
    )

    parser.add_argument(
        "--output",
        default="results/budget_analysis",
    )

    args = parser.parse_args()

    run_budget_analysis(
        seeds=args.seeds,
        quick=args.quick,
        output=args.output,
    )
