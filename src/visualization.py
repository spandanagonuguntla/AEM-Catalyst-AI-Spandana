
"""
Scientific visualization and exploratory data analysis
for AEM-Catalyst AI.

All visualizations represent synthetic catalyst data.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from src.dataset import generate_dataset
from src.simulator import FEATURE_NAMES
from src.doe import select_initial_indices, METHODS


OUTPUT_DIR = Path("results/figures")
TARGET = "overpotential_mV"


def save_figure(fig, filename, show=False):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    print(f"Saved: {filename}")


def plot_distributions(df, show=False):

    metrics = [
        "overpotential_mV",
        "tafel_slope_mV_dec",
        "degradation_mV_h",
    ]

    labels = [
        "Overpotential (mV)",
        "Tafel slope (mV/dec)",
        "Degradation rate (mV/h)",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, metric, label in zip(
        axes, metrics, labels
    ):

        ax.hist(
            df[metric],
            bins=30,
            color="steelblue",
            edgecolor="white",
        )

        ax.axvline(
            df[metric].mean(),
            color="red",
            linestyle="--",
            label="Mean",
        )

        ax.set_xlabel(label)
        ax.set_ylabel("Frequency")
        ax.legend()

    fig.suptitle("Synthetic Catalyst Performance Distributions")

    save_figure(
        fig,
        "01_performance_distributions.png",
        show,
    )


def plot_correlation(df, show=False):

    columns = FEATURE_NAMES + [
        TARGET,
        "tafel_slope_mV_dec",
        "degradation_mV_h",
    ]

    corr = df[columns].corr()

    fig, ax = plt.subplots(figsize=(11, 9))

    image = ax.imshow(
        corr,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    ax.set_xticks(range(len(columns)))
    ax.set_yticks(range(len(columns)))

    ax.set_xticklabels(
        columns,
        rotation=45,
        ha="right",
    )

    ax.set_yticklabels(columns)

    for i in range(len(columns)):
        for j in range(len(columns)):

            value = corr.iloc[i, j]

            ax.text(
                j, i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.6
                else "black",
            )

    fig.colorbar(image, ax=ax)

    ax.set_title("Synthetic Feature Correlation Matrix")

    save_figure(
        fig,
        "02_correlation_heatmap.png",
        show,
    )


def plot_ternary(df, show=False):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = px.scatter_ternary(
        df,
        a="ni_fraction",
        b="fe_fraction",
        c="co_fraction",
        color=TARGET,
        color_continuous_scale="Viridis_r",
        hover_data=[
            "temperature",
            "duration",
            "loading",
        ],
        title="Ni-Fe-Co Composition and Synthetic OER Activity",
    )

    fig.update_traces(
        marker=dict(size=6, opacity=0.8)
    )

    fig.write_html(
        OUTPUT_DIR / "03_interactive_ternary.html"
    )

    if show:
        fig.show()

    # Static ternary projection
    x = (
        df["co_fraction"]
        + 0.5 * df["ni_fraction"]
    )

    y = (
        np.sqrt(3) / 2
        * df["ni_fraction"]
    )

    static_fig, ax = plt.subplots(figsize=(8, 7))

    scatter = ax.scatter(
        x,
        y,
        c=df[TARGET],
        cmap="viridis_r",
        s=20,
        alpha=0.8,
    )

    ax.plot(
        [0, 1, 0.5, 0],
        [0, 0, np.sqrt(3)/2, 0],
        color="black",
    )

    ax.text(0.5, 0.90, "Ni", ha="center")
    ax.text(-0.03, -0.03, "Fe")
    ax.text(1.02, -0.03, "Co")

    ax.set_aspect("equal")
    ax.axis("off")

    static_fig.colorbar(
        scatter,
        ax=ax,
        label="Overpotential (mV)",
    )

    ax.set_title("Synthetic Catalyst Composition Space")

    save_figure(
        static_fig,
        "03_ternary_composition.png",
        show,
    )


def plot_feature_relationships(df, show=False):

    fig, axes = plt.subplots(
        2, 3, figsize=(16, 10)
    )

    for ax, feature in zip(
        axes.flat, FEATURE_NAMES
    ):

        ax.scatter(
            df[feature],
            df[TARGET],
            alpha=0.45,
            s=12,
            color="steelblue",
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("Overpotential (mV)")
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Catalyst Features vs. Synthetic OER Overpotential"
    )

    save_figure(
        fig,
        "04_feature_relationships.png",
        show,
    )


def plot_doe_comparison(
    df, n_initial=25, seed=42, show=False
):

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 10)
    )

    for ax, method in zip(
        axes.flat, METHODS
    ):

        indices = select_initial_indices(
            df,
            n_initial=n_initial,
            method=method,
            seed=seed,
        )

        selected = df.iloc[indices]

        ax.scatter(
            df["fe_fraction"],
            df["temperature"],
            color="lightgray",
            s=12,
            alpha=0.5,
            label="Candidate pool",
        )

        ax.scatter(
            selected["fe_fraction"],
            selected["temperature"],
            color="darkblue",
            s=45,
            label="Selected experiments",
        )

        ax.set_title(method.upper())
        ax.set_xlabel("Iron fraction")
        ax.set_ylabel("Temperature (C)")
        ax.legend()

    fig.suptitle("Design of Experiments Comparison")

    save_figure(
        fig,
        "05_doe_comparison.png",
        show,
    )


def plot_gp_diagnostics(show=False):

    path = Path("results/gp/predictions.csv")

    if not path.exists():
        print("GP predictions not found. Skipping diagnostics.")
        return

    df = pd.read_csv(path)

    residuals = (
        df["actual_mV"] - df["predicted_mV"]
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    axes[0].hist(
        residuals,
        bins=30,
        color="steelblue",
        edgecolor="white",
    )

    axes[0].set_title("Prediction Residuals")
    axes[0].set_xlabel("Actual - Predicted (mV)")
    axes[0].set_ylabel("Frequency")

    axes[1].scatter(
        df["predicted_mV"],
        residuals,
        alpha=0.5,
        s=15,
    )

    axes[1].axhline(
        0, color="red", linestyle="--"
    )

    axes[1].set_title("Residuals vs. Predictions")
    axes[1].set_xlabel("Predicted overpotential (mV)")
    axes[1].set_ylabel("Residual (mV)")

    axes[2].hist(
        df["uncertainty_mV"],
        bins=30,
        color="teal",
        edgecolor="white",
    )

    axes[2].set_title("Predictive Uncertainty")
    axes[2].set_xlabel("Standard deviation (mV)")
    axes[2].set_ylabel("Frequency")

    save_figure(
        fig,
        "06_gp_diagnostics.png",
        show,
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
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--show", action="store_true"
    )

    args = parser.parse_args()

    dataset = generate_dataset(
        n_samples=args.samples,
        seed=args.seed,
    )

    print("\nAEM-Catalyst AI")
    print("Scientific Visualization")
    print("-" * 45)

    plot_distributions(dataset, args.show)
    plot_correlation(dataset, args.show)
    plot_ternary(dataset, args.show)
    plot_feature_relationships(dataset, args.show)

    plot_doe_comparison(
        dataset,
        args.initial,
        args.seed,
        args.show,
    )

    plot_gp_diagnostics(args.show)

    print("\nAll visualizations generated successfully.")
