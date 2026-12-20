
"""
Scientific benchmarking for AEM-Catalyst AI.

Compares Bayesian Optimization, Active Learning
and random experimental selection under identical
experimental budgets.

All experiments are synthetic.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.autonomous_lab import (
    run_campaign,
    STRATEGIES,
)

from src.dataset import generate_candidates

from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
)


DEFAULT_STRATEGIES = [
    "random",
    "ei",
    "pi",
    "lcb",
    "ts",
    "uncertainty",
    "diversity",
    "hybrid",
]


def run_benchmark(
    n_samples=1000,
    n_initial=25,
    budget=50,
    seeds=(42, 43, 44),
    strategies=None,
    noise_std=3.0,
):

    if strategies is None:
        strategies = DEFAULT_STRATEGIES

    histories = []
    summaries = []

    total_runs = len(seeds) * len(strategies)
    run_number = 0

    for seed in seeds:

        # Noise-free reference optimum.
        # Used only for retrospective evaluation.

        candidates = generate_candidates(
            n_samples=n_samples,
            seed=seed,
        )

        simulator = ElectrocatalystSimulator(
            noise_std=noise_std,
            seed=seed,
        )

        X = candidates[FEATURE_NAMES].to_numpy()

        reference_optimum = min(
            simulator.evaluate(
                x, noisy=False
            )["overpotential_mV"]
            for x in X
        )

        for strategy in strategies:

            run_number += 1

            print(
                f"\nRun {run_number}/{total_runs}"
                f" | Strategy: {strategy.upper()}"
                f" | Seed: {seed}",
                flush=True,
            )

            start = time.perf_counter()

            history, summary = run_campaign(
                n_samples=n_samples,
                n_initial=n_initial,
                budget=budget,
                strategy=strategy,
                doe_method="lhs",
                seed=seed,
                noise_std=noise_std,
                verbose=False,
            )

            elapsed = time.perf_counter() - start

            history["seed"] = seed

            history["simple_regret_mV"] = (
                history["best_true_mV"]
                - reference_optimum
            ).clip(lower=0)

            summary["reference_optimum_mV"] = (
                reference_optimum
            )

            summary["final_regret_mV"] = max(
                0.0,
                summary["best_true_mV"]
                - reference_optimum,
            )

            summary["runtime_seconds"] = elapsed

            histories.append(history)
            summaries.append(summary)

            print(
                f"Best observed: "
                f"{summary['final_best_mV']:.3f} mV"
            )

            print(
                f"Final regret: "
                f"{summary['final_regret_mV']:.3f} mV"
            )

            print(
                f"Validation RMSE: "
                f"{summary['final_validation_RMSE_mV']:.3f} mV"
            )

            print(f"Runtime: {elapsed:.2f} seconds")

    return (
        pd.concat(histories, ignore_index=True),
        pd.DataFrame(summaries),
    )


def aggregate_results(summaries):

    ranking = summaries.groupby("strategy").agg(

        mean_best_mV=(
            "final_best_mV", "mean"
        ),

        std_best_mV=(
            "final_best_mV", "std"
        ),

        mean_true_best_mV=(
            "best_true_mV", "mean"
        ),

        mean_improvement_percent=(
            "improvement_percent", "mean"
        ),

        mean_regret_mV=(
            "final_regret_mV", "mean"
        ),

        std_regret_mV=(
            "final_regret_mV", "std"
        ),

        mean_validation_RMSE_mV=(
            "final_validation_RMSE_mV", "mean"
        ),

        std_validation_RMSE_mV=(
            "final_validation_RMSE_mV", "std"
        ),

        mean_runtime_seconds=(
            "runtime_seconds", "mean"
        ),

        runs=("seed", "count"),
    )

    return ranking.sort_values(
        "mean_regret_mV"
    ).reset_index()


def save_plot(fig, output_dir, filename):

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_convergence(
    histories, n_initial, output_dir
):

    fig, ax = plt.subplots(figsize=(12, 7))

    for strategy, group in histories.groupby(
        "strategy"
    ):

        stats = group.groupby("experiment")[
            "best_true_mV"
        ].agg(["mean", "std"])

        x = stats.index.to_numpy()
        mean = stats["mean"].to_numpy()
        std = stats["std"].fillna(0).to_numpy()

        ax.plot(
            x, mean,
            linewidth=2,
            label=strategy.upper(),
        )

        ax.fill_between(
            x,
            mean - std,
            mean + std,
            alpha=0.10,
        )

    ax.axvline(
        n_initial,
        linestyle="--",
        color="black",
        label="End of initial DoE",
    )

    ax.set_xlabel("Number of experiments")
    ax.set_ylabel("Best noise-free overpotential (mV)")
    ax.set_title("Experimental Efficiency Benchmark")
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)

    save_plot(
        fig, output_dir,
        "01_convergence_comparison.png",
    )


def plot_regret(histories, output_dir):

    fig, ax = plt.subplots(figsize=(12, 7))

    for strategy, group in histories.groupby(
        "strategy"
    ):

        stats = group.groupby("experiment")[
            "simple_regret_mV"
        ].agg(["mean", "std"])

        x = stats.index.to_numpy()
        mean = stats["mean"].to_numpy()
        std = stats["std"].fillna(0).to_numpy()

        ax.plot(
            x, mean,
            linewidth=2,
            label=strategy.upper(),
        )

        ax.fill_between(
            x,
            np.maximum(mean - std, 0),
            mean + std,
            alpha=0.10,
        )

    ax.set_xlabel("Number of experiments")
    ax.set_ylabel("Simple regret (mV)")
    ax.set_title("Distance from Synthetic Global Pool Optimum")
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)

    save_plot(
        fig, output_dir,
        "02_regret_comparison.png",
    )


def plot_learning(histories, output_dir):

    fig, ax = plt.subplots(figsize=(12, 7))

    valid = histories.dropna(
        subset=["validation_RMSE_mV"]
    )

    for strategy, group in valid.groupby(
        "strategy"
    ):

        stats = group.groupby("experiment")[
            "validation_RMSE_mV"
        ].agg(["mean", "std"])

        x = stats.index.to_numpy()
        mean = stats["mean"].to_numpy()
        std = stats["std"].fillna(0).to_numpy()

        ax.plot(
            x, mean,
            linewidth=2,
            label=strategy.upper(),
        )

        ax.fill_between(
            x,
            np.maximum(mean - std, 0),
            mean + std,
            alpha=0.10,
        )

    ax.set_xlabel("Number of experiments")
    ax.set_ylabel("Independent validation RMSE (mV)")
    ax.set_title("Surrogate Model Learning Efficiency")
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)

    save_plot(
        fig, output_dir,
        "03_learning_comparison.png",
    )


def plot_final_comparison(ranking, output_dir):

    fig, axes = plt.subplots(
        2, 2, figsize=(15, 11)
    )

    metrics = [
        (
            "mean_true_best_mV",
            "Best noise-free overpotential (mV)",
            "Catalyst Discovery Performance",
        ),
        (
            "mean_regret_mV",
            "Simple regret (mV)",
            "Optimization Efficiency",
        ),
        (
            "mean_validation_RMSE_mV",
            "Validation RMSE (mV)",
            "Model Learning Performance",
        ),
        (
            "mean_runtime_seconds",
            "Runtime (seconds)",
            "Computational Cost",
        ),
    ]

    for ax, (metric, label, title) in zip(
        axes.flat, metrics
    ):

        ordered = ranking.sort_values(metric)

        ax.barh(
            ordered["strategy"].str.upper(),
            ordered[metric],
            color="steelblue",
        )

        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)

    fig.suptitle("Scientific Algorithm Benchmarking")

    save_plot(
        fig, output_dir,
        "04_algorithm_comparison.png",
    )


def plot_tradeoff(ranking, output_dir):

    fig, ax = plt.subplots(figsize=(10, 7))

    for _, row in ranking.iterrows():

        x = row["mean_regret_mV"]
        y = row["mean_validation_RMSE_mV"]

        ax.scatter(x, y, s=120)

        ax.annotate(
            row["strategy"].upper(),
            (x, y),
            xytext=(6, 6),
            textcoords="offset points",
        )

    ax.set_xlabel("Mean final regret (mV)")
    ax.set_ylabel("Mean validation RMSE (mV)")
    ax.set_title("Optimization vs. Learning Trade-off")
    ax.grid(alpha=0.2)

    save_plot(
        fig, output_dir,
        "05_optimization_learning_tradeoff.png",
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
        "--runs", type=int, default=3
    )

    parser.add_argument(
        "--noise", type=float, default=3.0
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=DEFAULT_STRATEGIES,
    )

    parser.add_argument(
        "--output",
        default="results/benchmark",
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("At least one run is required.")

    if not 2 <= args.initial <= args.budget <= args.samples:
        parser.error("Invalid experimental budget.")

    if (
        "ts" in args.strategies
        and args.budget > args.initial
        and args.samples - args.initial > 2000
    ):
        parser.error(
            "Exact TS supports at most 2000 "
            "unexplored candidates."
        )

    seeds = tuple(range(42, 42 + args.runs))

    histories, summaries = run_benchmark(
        n_samples=args.samples,
        n_initial=args.initial,
        budget=args.budget,
        seeds=seeds,
        strategies=args.strategies,
        noise_std=args.noise,
    )

    ranking = aggregate_results(summaries)

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    histories.to_csv(
        output_dir / "all_experiments.csv",
        index=False,
    )

    summaries.to_csv(
        output_dir / "campaign_summaries.csv",
        index=False,
    )

    ranking.to_csv(
        output_dir / "algorithm_ranking.csv",
        index=False,
    )

    plot_convergence(
        histories, args.initial, output_dir
    )

    plot_regret(histories, output_dir)

    plot_learning(histories, output_dir)

    plot_final_comparison(ranking, output_dir)

    plot_tradeoff(ranking, output_dir)

    print("\nScientific Benchmark Results")
    print("-" * 60)

    print(
        ranking.round(4).to_string(index=False)
    )

    print(f"\nResults saved to: {output_dir}")

    print("Benchmarking completed successfully.")
