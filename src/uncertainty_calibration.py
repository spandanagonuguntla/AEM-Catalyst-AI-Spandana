
"""
AEM-Catalyst AI
Uncertainty Calibration and Model Reliability

Gaussian Process uncertainty evaluation,
variance scaling and split conformal prediction.

All electrochemical responses are synthetic.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm, probplot

from sklearn.preprocessing import MinMaxScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.dataset import generate_candidates
from src.simulator import ElectrocatalystSimulator, FEATURE_NAMES
from src.doe import select_initial_indices


TARGET = "overpotential_mV"

LEVELS = np.array([
    0.50, 0.60, 0.70, 0.80,
    0.85, 0.90, 0.95, 0.99
])


def fit_gp(X, y, seed):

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
        n_restarts_optimizer=2,
        random_state=seed,
    )

    model.fit(X, y)

    return model


def conformal_quantile(scores, coverage):

    scores = np.sort(
        np.asarray(scores, dtype=float)
    )

    n = len(scores)

    rank = int(
        np.ceil((n + 1) * coverage)
    )

    if rank > n:
        return np.inf

    return float(scores[rank - 1])


def interval_metrics(y, lower, upper):

    coverage = np.mean(
        (y >= lower) & (y <= upper)
    )

    width = np.mean(upper - lower)

    return float(coverage), float(width)


def gaussian_nlpd(y, mean, std):

    std = np.maximum(std, 1e-8)

    return float(
        np.mean(
            0.5 * np.log(2 * np.pi * std**2)
            + 0.5 * ((y - mean) / std)**2
        )
    )


def save_figure(fig, output_dir, filename):

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def run_calibration(
    n_samples=1000,
    n_initial=25,
    n_calibration=275,
    seed=42,
    noise_std=3.0,
    output="results/calibration",
):

    if n_initial < 2:
        raise ValueError(
            "At least two training samples required."
        )

    if n_calibration < 100:
        raise ValueError(
            "Use at least 100 calibration samples "
            "for the selected coverage levels."
        )

    if n_initial + n_calibration >= n_samples:
        raise ValueError(
            "A separate test dataset is required."
        )

    if noise_std < 0:
        raise ValueError(
            "Noise standard deviation must be non-negative."
        )

    output_dir = Path(output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(seed + 100)

    candidates = generate_candidates(
        n_samples=n_samples,
        seed=seed,
    )

    X = candidates[FEATURE_NAMES].to_numpy()

    simulator = ElectrocatalystSimulator(
        noise_std=0.0,
        seed=seed,
    )

    # Noise-free synthetic reference values.
    y_true = np.array([
        simulator.evaluate(
            row,
            noisy=False,
        )[TARGET]
        for row in X
    ])

    # Independent synthetic measurement noise.
    y_observed = (
        y_true
        + rng.normal(
            0.0,
            noise_std,
            size=n_samples,
        )
    )

    # Stage 1: Initial Design of Experiments.
    train_idx = np.asarray(
        select_initial_indices(
            candidates,
            n_initial=n_initial,
            method="lhs",
            seed=seed,
        ),
        dtype=int,
    )

    remaining = np.setdiff1d(
        np.arange(n_samples),
        train_idx,
    )

    rng.shuffle(remaining)

    # Stage 2: Separate calibration and test sets.
    cal_idx = remaining[:n_calibration]
    test_idx = remaining[n_calibration:]

    assert len(
        np.intersect1d(train_idx, cal_idx)
    ) == 0

    assert len(
        np.intersect1d(train_idx, test_idx)
    ) == 0

    assert len(
        np.intersect1d(cal_idx, test_idx)
    ) == 0

    # Fit preprocessing only on training data.
    scaler = MinMaxScaler()

    X_train = scaler.fit_transform(
        X[train_idx]
    )

    X_cal = scaler.transform(X[cal_idx])
    X_test = scaler.transform(X[test_idx])

    y_train = y_observed[train_idx]
    y_cal = y_observed[cal_idx]
    y_test = y_observed[test_idx]

    # Stage 3: Train the Gaussian Process.
    gp = fit_gp(
        X_train,
        y_train,
        seed,
    )

    cal_mean, cal_std = gp.predict(
        X_cal,
        return_std=True,
    )

    test_mean, test_std = gp.predict(
        X_test,
        return_std=True,
    )

    cal_std = np.maximum(cal_std, 1e-8)
    test_std = np.maximum(test_std, 1e-8)

    # Include known synthetic measurement noise.
    cal_noise_std = np.sqrt(
        cal_std**2 + noise_std**2
    )

    test_noise_std = np.sqrt(
        test_std**2 + noise_std**2
    )

    # Stage 4: Variance scaling.
    standardized_cal = (
        (y_cal - cal_mean)
        / cal_noise_std
    )

    scale_factor = max(
        float(
            np.sqrt(
                np.mean(standardized_cal**2)
            )
        ),
        1e-8,
    )

    scaled_test_std = (
        test_noise_std * scale_factor
    )

    # Stage 5: Split conformal prediction.
    conformal_scores = (
        np.abs(y_cal - cal_mean)
        / cal_noise_std
    )

    calibration_records = []

    for level in LEVELS:

        z = norm.ppf(
            (1 + level) / 2
        )

        q = conformal_quantile(
            conformal_scores,
            level,
        )

        methods = {
            "Raw GP": z * test_std,
            "Noise-aware GP": z * test_noise_std,
            "Variance scaled": z * scaled_test_std,
            "Conformal": q * test_noise_std,
        }

        for method, half_width in methods.items():

            lower = test_mean - half_width
            upper = test_mean + half_width

            coverage, width = interval_metrics(
                y_test,
                lower,
                upper,
            )

            calibration_records.append({
                "method": method,
                "nominal_coverage": level,
                "empirical_coverage": coverage,
                "mean_interval_width_mV": width,
                "absolute_calibration_error": abs(
                    coverage - level
                ),
            })

    calibration_df = pd.DataFrame(
        calibration_records
    )

    # Stage 6: Independent test evaluation.
    z95 = norm.ppf(0.975)

    q95 = conformal_quantile(
        conformal_scores,
        0.95,
    )

    predictions = pd.DataFrame({
        "candidate_id": (
            candidates.iloc[test_idx]["candidate_id"]
            .to_numpy()
        ),
        "true_overpotential_mV": y_true[test_idx],
        "observed_overpotential_mV": y_test,
        "predicted_overpotential_mV": test_mean,
        "raw_gp_std_mV": test_std,
        "noise_aware_std_mV": test_noise_std,
        "scaled_std_mV": scaled_test_std,
        "raw_lower_95": test_mean - z95 * test_std,
        "raw_upper_95": test_mean + z95 * test_std,
        "scaled_lower_95": (
            test_mean - z95 * scaled_test_std
        ),
        "scaled_upper_95": (
            test_mean + z95 * scaled_test_std
        ),
        "conformal_lower_95": (
            test_mean - q95 * test_noise_std
        ),
        "conformal_upper_95": (
            test_mean + q95 * test_noise_std
        ),
        "residual_mV": y_test - test_mean,
    })

    predictions["raw_standardized_residual"] = (
        (y_test - test_mean) / test_std
    )

    predictions["scaled_standardized_residual"] = (
        (y_test - test_mean) / scaled_test_std
    )

    summary = {
        "candidate_pool": n_samples,
        "training_samples": len(train_idx),
        "calibration_samples": len(cal_idx),
        "test_samples": len(test_idx),
        "measurement_noise_mV": noise_std,
        "seed": seed,
        "MAE_mV": mean_absolute_error(
            y_test, test_mean
        ),
        "RMSE_mV": np.sqrt(
            mean_squared_error(y_test, test_mean)
        ),
        "R2": r2_score(y_test, test_mean),
        "variance_scale_factor": scale_factor,
        "conformal_quantile_95": q95,
        "raw_NLPD": gaussian_nlpd(
            y_test, test_mean, test_std
        ),
        "noise_aware_NLPD": gaussian_nlpd(
            y_test, test_mean, test_noise_std
        ),
        "scaled_NLPD": gaussian_nlpd(
            y_test, test_mean, scaled_test_std
        ),
    }

    for method in calibration_df["method"].unique():

        rows = calibration_df[
            calibration_df["method"] == method
        ]

        row95 = rows[
            np.isclose(
                rows["nominal_coverage"],
                0.95,
            )
        ].iloc[0]

        name = method.lower().replace(" ", "_")

        summary[f"{name}_coverage_95_percent"] = (
            100 * row95["empirical_coverage"]
        )

        summary[f"{name}_interval_width_95_mV"] = (
            row95["mean_interval_width_mV"]
        )

        summary[f"{name}_mean_calibration_error"] = (
            rows["absolute_calibration_error"].mean()
        )

    # Save reproducible scientific results.
    calibration_df.to_csv(
        output_dir / "calibration_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    pd.DataFrame([summary]).to_csv(
        output_dir / "calibration_summary.csv",
        index=False,
    )

    split_labels = np.full(
        n_samples,
        "test",
        dtype=object,
    )

    split_labels[train_idx] = "training"
    split_labels[cal_idx] = "calibration"

    split_df = candidates.copy()
    split_df["dataset_split"] = split_labels

    split_df.to_csv(
        output_dir / "dataset_splits.csv",
        index=False,
    )

    # Figure 1: Reliability diagram.
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.plot(
        [0.45, 1.0],
        [0.45, 1.0],
        "k--",
        label="Perfect calibration",
    )

    for method, group in calibration_df.groupby(
        "method"
    ):

        ax.plot(
            group["nominal_coverage"],
            group["empirical_coverage"],
            marker="o",
            linewidth=2,
            label=method,
        )

    ax.set_xlabel("Nominal coverage probability")
    ax.set_ylabel("Empirical coverage probability")
    ax.set_title("Gaussian Process Reliability Diagram")

    ax.set_xlim(0.45, 1.01)
    ax.set_ylim(0, 1.02)

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "01_reliability_diagram.png",
    )

    # Figure 2: Prediction interval comparison.
    ordered = predictions.sort_values(
        "predicted_overpotential_mV"
    )

    selected = np.linspace(
        0,
        len(ordered) - 1,
        min(100, len(ordered)),
        dtype=int,
    )

    subset = ordered.iloc[selected]
    positions = np.arange(len(subset))

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 6),
        sharey=True,
    )

    interval_types = [
        ("raw", "Uncalibrated GP"),
        ("conformal", "Conformal Prediction"),
    ]

    for ax, (prefix, title) in zip(
        axes, interval_types
    ):

        ax.fill_between(
            positions,
            subset[f"{prefix}_lower_95"],
            subset[f"{prefix}_upper_95"],
            color="teal",
            alpha=0.2,
            label="95% prediction interval",
        )

        ax.plot(
            positions,
            subset["predicted_overpotential_mV"],
            color="teal",
            label="Predicted mean",
        )

        ax.scatter(
            positions,
            subset["observed_overpotential_mV"],
            s=12,
            color="black",
            alpha=0.6,
            label="Synthetic observation",
        )

        ax.set_title(title)
        ax.set_xlabel("Ordered test candidates")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Overpotential (mV)")

    save_figure(
        fig,
        output_dir,
        "02_prediction_intervals.png",
    )

    # Figure 3: Standardized residuals.
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(
        predictions["raw_standardized_residual"],
        bins=35,
        density=True,
        alpha=0.45,
        label="Raw GP",
    )

    ax.hist(
        predictions["scaled_standardized_residual"],
        bins=35,
        density=True,
        alpha=0.45,
        label="Variance scaled",
    )

    x = np.linspace(-5, 5, 300)

    ax.plot(
        x,
        norm.pdf(x),
        "k--",
        linewidth=2,
        label="Standard normal",
    )

    ax.set_xlabel("Standardized residual")
    ax.set_ylabel("Probability density")
    ax.set_title("Uncertainty Residual Diagnostics")

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "03_standardized_residuals.png",
    )

    # Figure 4: Normal Q-Q plots.
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 6),
    )

    probplot(
        predictions["raw_standardized_residual"],
        dist="norm",
        plot=axes[0],
    )

    probplot(
        predictions["scaled_standardized_residual"],
        dist="norm",
        plot=axes[1],
    )

    axes[0].set_title("Raw GP Residuals")
    axes[1].set_title("Variance-Scaled Residuals")

    for ax in axes:
        ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "04_qq_diagnostics.png",
    )

    # Figure 5: Coverage-width trade-off.
    fig, ax = plt.subplots(figsize=(9, 6))

    for method, group in calibration_df.groupby(
        "method"
    ):

        ax.plot(
            group["mean_interval_width_mV"],
            group["empirical_coverage"],
            marker="o",
            linewidth=2,
            label=method,
        )

    ax.axhline(
        0.95,
        color="black",
        linestyle="--",
        label="95% target",
    )

    ax.set_xlabel("Mean interval width (mV)")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Coverage versus Interval Sharpness")

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "05_coverage_width_tradeoff.png",
    )

    # Figure 6: Coverage at 95%.
    rows95 = calibration_df[
        np.isclose(
            calibration_df["nominal_coverage"],
            0.95,
        )
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        rows95["method"],
        100 * rows95["empirical_coverage"],
        color=[
            "steelblue",
            "slategray",
            "teal",
            "darkgreen",
        ],
    )

    ax.axhline(
        95,
        color="red",
        linestyle="--",
        label="Nominal 95% coverage",
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_title("Independent Test Coverage Comparison")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output_dir,
        "06_coverage_comparison.png",
    )

    print("\nAEM-Catalyst AI")
    print("Uncertainty Calibration")
    print("-" * 60)

    print("\nOptimized GP kernel:")
    print(gp.kernel_)

    print("\nCalibration Summary")
    print("-" * 60)

    for name, value in summary.items():

        if isinstance(value, (float, np.floating)):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\n95% Coverage Comparison")

    print(
        rows95[
            [
                "method",
                "empirical_coverage",
                "mean_interval_width_mV",
            ]
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {output_dir}")

    print(
        "Uncertainty calibration completed successfully."
    )

    return summary, calibration_df, predictions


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
        "--calibration",
        type=int,
        default=275,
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
        "--output",
        default="results/calibration",
    )

    args = parser.parse_args()

    run_calibration(
        n_samples=args.samples,
        n_initial=args.initial,
        n_calibration=args.calibration,
        seed=args.seed,
        noise_std=args.noise,
        output=args.output,
    )
