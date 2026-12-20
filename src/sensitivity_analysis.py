
"""
AEM-Catalyst AI
Sensitivity Analysis and Scientific Explainability

Exploratory sensitivity analysis, grouped permutation
importance and constrained composition response mapping.

All electrochemical responses are synthetic.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)

from src.dataset import generate_candidates
from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
)


OBJECTIVES = [
    "overpotential_mV",
    "tafel_slope_mV_dec",
    "degradation_mV_h",
]

LABELS = {
    "overpotential_mV": "Overpotential (mV)",
    "tafel_slope_mV_dec": "Tafel slope (mV/dec)",
    "degradation_mV_h": "Degradation rate (mV/h)",
}

COMPOSITION = [
    "ni_fraction",
    "fe_fraction",
    "co_fraction",
]


def save_figure(fig, output_dir, filename):

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def grouped_permutation_importance(
    model,
    X,
    y,
    groups,
    n_repeats=30,
    seed=42,
):
    """
    Measure the increase in test RMSE after
    jointly permuting a feature group.

    Joint composition permutation preserves
    the Ni-Fe-Co composition constraint.
    """

    rng = np.random.default_rng(seed)

    baseline = np.sqrt(
        mean_squared_error(
            y,
            model.predict(X),
        )
    )

    records = []

    for group_name, columns in groups.items():

        scores = []

        for _ in range(n_repeats):

            shuffled = X.copy()

            order = rng.permutation(len(X))

            shuffled.loc[:, columns] = (
                X.iloc[order][columns].to_numpy()
            )

            predictions = model.predict(shuffled)

            rmse = np.sqrt(
                mean_squared_error(y, predictions)
            )

            scores.append(rmse - baseline)

        records.append({
            "feature_group": group_name,
            "importance_mean": np.mean(scores),
            "importance_std": np.std(scores, ddof=1),
            "baseline_RMSE": baseline,
        })

    return pd.DataFrame(records)


def run_sensitivity_analysis(
    n_samples=1000,
    seed=42,
    output="results/sensitivity",
):

    output_dir = Path(output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nAEM-Catalyst AI")
    print("Sensitivity Analysis")
    print("-" * 60)

    candidates = generate_candidates(
        n_samples=n_samples,
        seed=seed,
    )

    simulator = ElectrocatalystSimulator(
        noise_std=0.0,
        seed=seed,
    )

    X = candidates[list(FEATURE_NAMES)].copy()

    responses = pd.DataFrame([
        simulator.evaluate(
            row,
            noisy=False,
        )
        for row in X.to_numpy()
    ])

    dataset = pd.concat(
        [
            candidates.reset_index(drop=True),
            responses[OBJECTIVES].reset_index(drop=True),
        ],
        axis=1,
    )

    dataset = dataset.loc[
        :, ~dataset.columns.duplicated(keep="last")
    ]

    dataset.to_csv(
        output_dir / "sensitivity_dataset.csv",
        index=False,
    )

    # Stage 1: Spearman correlation analysis.

    correlation = pd.DataFrame(
        index=list(FEATURE_NAMES),
        columns=OBJECTIVES,
        dtype=float,
    )

    for feature in FEATURE_NAMES:

        for objective in OBJECTIVES:

            coefficient, _ = spearmanr(
                X[feature],
                responses[objective],
            )

            correlation.loc[
                feature, objective
            ] = coefficient

    correlation.to_csv(
        output_dir / "spearman_correlation.csv"
    )

    # Stage 2: Independent training and test sets.

    train_idx, test_idx = train_test_split(
        np.arange(n_samples),
        test_size=0.25,
        random_state=seed,
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    # Treat catalyst composition as a joint group.

    groups = {
        "Ni-Fe-Co composition": COMPOSITION
    }

    for feature in FEATURE_NAMES:

        if feature not in COMPOSITION:
            groups[feature] = [feature]

    importance_records = []
    performance_records = []
    prediction_records = []

    # Stage 3: Train one model per objective.

    for objective in OBJECTIVES:

        print(f"\nAnalyzing: {objective}")

        y_train = responses[objective].iloc[
            train_idx
        ].to_numpy()

        y_test = responses[objective].iloc[
            test_idx
        ].to_numpy()

        model = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        metrics = {
            "objective": objective,
            "MAE": mean_absolute_error(
                y_test, predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_test, predictions
                )
            ),
            "R2": r2_score(
                y_test, predictions
            ),
        }

        performance_records.append(metrics)

        for index, actual, predicted in zip(
            test_idx,
            y_test,
            predictions,
        ):

            prediction_records.append({
                "candidate_id": (
                    candidates.iloc[index]["candidate_id"]
                ),
                "objective": objective,
                "actual": actual,
                "predicted": predicted,
            })

        importance = grouped_permutation_importance(
            model,
            X_test,
            y_test,
            groups,
            n_repeats=30,
            seed=seed,
        )

        importance["objective"] = objective

        importance_records.append(importance)

        print(f"R2: {metrics['R2']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")

        print(
            importance.sort_values(
                "importance_mean",
                ascending=False,
            )[
                [
                    "feature_group",
                    "importance_mean",
                    "importance_std",
                ]
            ].to_string(index=False)
        )

    importance_df = pd.concat(
        importance_records,
        ignore_index=True,
    )

    performance_df = pd.DataFrame(
        performance_records
    )

    predictions_df = pd.DataFrame(
        prediction_records
    )

    importance_df.to_csv(
        output_dir / "feature_importance.csv",
        index=False,
    )

    performance_df.to_csv(
        output_dir / "surrogate_performance.csv",
        index=False,
    )

    predictions_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    # Figure 1: Spearman correlation heatmap.

    fig, ax = plt.subplots(figsize=(10, 7))

    image = ax.imshow(
        correlation.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(len(OBJECTIVES))
    )

    ax.set_xticklabels(
        [LABELS[o] for o in OBJECTIVES],
        rotation=15,
        ha="right",
    )

    ax.set_yticks(
        np.arange(len(FEATURE_NAMES))
    )

    ax.set_yticklabels(FEATURE_NAMES)

    for i in range(len(FEATURE_NAMES)):

        for j in range(len(OBJECTIVES)):

            value = correlation.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(value) > 0.6
                    else "black"
                ),
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Spearman correlation",
    )

    ax.set_title(
        "Catalyst Parameters and Electrochemical Responses"
    )

    save_figure(
        fig,
        output_dir,
        "01_spearman_heatmap.png",
    )

    # Figure 2: Grouped permutation importance.

    fig, axes = plt.subplots(
        1, 3,
        figsize=(19, 6),
    )

    for ax, objective in zip(
        axes, OBJECTIVES
    ):

        subset = importance_df[
            importance_df["objective"] == objective
        ].sort_values("importance_mean")

        ax.barh(
            subset["feature_group"],
            subset["importance_mean"],
            xerr=subset["importance_std"],
            color="teal",
            alpha=0.8,
            capsize=4,
        )

        ax.axvline(
            0,
            color="black",
            linewidth=0.8,
        )

        ax.set_title(LABELS[objective])

        ax.set_xlabel(
            "Increase in test RMSE"
        )

        ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "Grouped Permutation Feature Importance"
    )

    save_figure(
        fig,
        output_dir,
        "02_grouped_feature_importance.png",
    )

    # Figure 3: Individual feature-response relations.

    fig, axes = plt.subplots(
        len(FEATURE_NAMES),
        len(OBJECTIVES),
        figsize=(16, 3 * len(FEATURE_NAMES)),
        squeeze=False,
    )

    for i, feature in enumerate(FEATURE_NAMES):

        for j, objective in enumerate(OBJECTIVES):

            ax = axes[i, j]

            ax.scatter(
                X[feature],
                responses[objective],
                s=10,
                alpha=0.25,
                color="steelblue",
            )

            ax.set_xlabel(feature)
            ax.set_ylabel(LABELS[objective])

            ax.set_title(
                f"Spearman r = "
                f"{correlation.loc[feature, objective]:.2f}"
            )

            ax.grid(alpha=0.15)

    fig.suptitle(
        "Exploratory Feature-Response Relationships"
    )

    save_figure(
        fig,
        output_dir,
        "03_feature_response_relationships.png",
    )

    # Figure 4: Composition response maps.
    # Only valid sampled compositions are plotted.

    ternary_x = (
        X["co_fraction"]
        + 0.5 * X["ni_fraction"]
    )

    ternary_y = (
        np.sqrt(3) / 2
        * X["ni_fraction"]
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(19, 6),
    )

    for ax, objective in zip(
        axes, OBJECTIVES
    ):

        ax.plot(
            [0, 1, 0.5, 0],
            [0, 0, np.sqrt(3)/2, 0],
            color="black",
        )

        scatter = ax.scatter(
            ternary_x,
            ternary_y,
            c=responses[objective],
            cmap="viridis_r",
            s=28,
            alpha=0.8,
        )

        ax.text(
            0.5, 0.91, "Ni",
            ha="center",
        )

        ax.text(-0.04, -0.03, "Fe")
        ax.text(1.02, -0.03, "Co")

        ax.set_aspect("equal")
        ax.axis("off")

        ax.set_title(LABELS[objective])

        fig.colorbar(
            scatter,
            ax=ax,
            shrink=0.75,
        )

    fig.suptitle(
        "Ni-Fe-Co Composition and Synthetic Performance"
    )

    save_figure(
        fig,
        output_dir,
        "04_composition_response_maps.png",
    )

    # Figure 5: Independent surrogate validation.

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5),
    )

    for ax, objective in zip(
        axes, OBJECTIVES
    ):

        subset = predictions_df[
            predictions_df["objective"] == objective
        ]

        actual = subset["actual"]
        predicted = subset["predicted"]

        low = min(actual.min(), predicted.min())
        high = max(actual.max(), predicted.max())

        ax.scatter(
            actual,
            predicted,
            alpha=0.5,
            color="teal",
            s=20,
        )

        ax.plot(
            [low, high],
            [low, high],
            "k--",
            label="Ideal prediction",
        )

        score = performance_df.loc[
            performance_df["objective"] == objective,
            "R2",
        ].iloc[0]

        ax.set_title(
            f"{LABELS[objective]}\n"
            f"R2 = {score:.4f}"
        )

        ax.set_xlabel("Synthetic reference")
        ax.set_ylabel("Predicted value")

        ax.legend()
        ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "05_surrogate_validation.png",
    )

    # Figure 6: Relative importance comparison.
    # Normalize within each objective.

    relative = importance_df.copy()

    relative["positive_importance"] = (
        relative["importance_mean"].clip(lower=0)
    )

    totals = relative.groupby(
        "objective"
    )["positive_importance"].transform("sum")

    relative["relative_importance_percent"] = (
        100
        * relative["positive_importance"]
        / totals.replace(0, np.nan)
    )

    relative.to_csv(
        output_dir / "relative_importance.csv",
        index=False,
    )

    pivot = relative.pivot(
        index="feature_group",
        columns="objective",
        values="relative_importance_percent",
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    pivot.rename(
        columns=LABELS
    ).plot(
        kind="barh",
        ax=ax,
        width=0.75,
    )

    ax.set_xlabel(
        "Relative positive importance (%)"
    )

    ax.set_ylabel("Input parameter group")

    ax.set_title(
        "Comparative Sensitivity Across Objectives"
    )

    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "06_relative_importance.png",
    )

    # Final scientific summary.

    print("\nSurrogate Model Performance")
    print("-" * 60)

    print(
        performance_df.to_string(
            index=False
        )
    )

    print("\nMost Influential Parameter Groups")
    print("-" * 60)

    for objective in OBJECTIVES:

        subset = importance_df[
            importance_df["objective"] == objective
        ]

        best = subset.loc[
            subset["importance_mean"].idxmax()
        ]

        print(
            f"{objective}: "
            f"{best['feature_group']}"
            f" | RMSE increase: "
            f"{best['importance_mean']:.4f}"
        )

    print(f"\nResults saved to: {output_dir}")

    print(
        "Sensitivity analysis completed successfully."
    )

    return performance_df, importance_df


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output",
        default="results/sensitivity",
    )

    args = parser.parse_args()

    run_sensitivity_analysis(
        n_samples=args.samples,
        seed=args.seed,
        output=args.output,
    )
