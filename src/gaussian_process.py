"""
Gaussian Process surrogate model for AEM-Catalyst AI.

Predicts synthetic OER overpotential and uncertainty
from a limited number of observed experiments.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor

from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.simulator import FEATURE_NAMES
from src.dataset import generate_dataset

from src.doe import (
    normalize_features,
    select_initial_indices,
)


TARGET_NAME = "overpotential_mV"


class CatalystGaussianProcess:
    """Uncertainty-aware catalyst performance model."""

    def __init__(
        self,
        noise_std=3.0,
        seed=42,
        n_restarts=1,
    ):

        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError(
                "Noise must be finite and non-negative."
            )

        self.noise_std = noise_std
        self.seed = seed
        self.n_restarts = n_restarts
        self.model = None

    def fit(self, X, y):
        """Train the Gaussian Process surrogate."""

        X = normalize_features(X)

        y = np.asarray(y, dtype=float).reshape(-1)

        if len(X) != len(y):
            raise ValueError(
                "Inputs and targets must have equal length."
            )

        if len(y) < 2:
            raise ValueError(
                "At least two experiments are required."
            )

        # Target normalization scale
        target_scale = np.std(y)

        if target_scale < 1e-12:
            target_scale = 1.0

        # Known synthetic measurement noise
        alpha = (
            self.noise_std / target_scale
        ) ** 2 + 1e-8

        # Matern 5/2 covariance kernel
        kernel = ConstantKernel(
            constant_value=1.0,
            constant_value_bounds=(1e-3, 1e3),
        ) * Matern(
            length_scale=np.ones(X.shape[1]),
            length_scale_bounds=(1e-2, 1e2),
            nu=2.5,
        )

        self.model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            normalize_y=True,
            n_restarts_optimizer=self.n_restarts,
            random_state=self.seed,
        )

        self.model.fit(X, y)

        return self

    def predict(self, X, return_std=True):
        """Predict mean and latent response uncertainty."""

        if self.model is None:
            raise RuntimeError(
                "Train the model before prediction."
            )

        X = normalize_features(X)

        return self.model.predict(
            X,
            return_std=return_std,
        )

    def evaluate(self, X, y):
        """Evaluate predictions against held-out data."""

        y = np.asarray(y, dtype=float)

        mean, std = self.predict(X)

        mae = mean_absolute_error(y, mean)

        rmse = np.sqrt(
            mean_squared_error(y, mean)
        )

        r2 = (
            r2_score(y, mean)
            if len(y) >= 2
            else float("nan")
        )

        # Include observation noise when evaluating
        # intervals against noisy measurements.
        observation_std = np.sqrt(
            std ** 2 + self.noise_std ** 2
        )

        lower = mean - 1.96 * observation_std
        upper = mean + 1.96 * observation_std

        coverage = np.mean(
            (y >= lower) & (y <= upper)
        )

        return {
            "MAE_mV": float(mae),
            "RMSE_mV": float(rmse),
            "R2": float(r2),
            "mean_uncertainty_mV": float(
                np.mean(std)
            ),
            "95_interval_coverage": float(
                coverage
            ),
        }


def plot_predictions(
    y_true,
    y_pred,
    uncertainty,
    output_path,
):
    """Save predicted versus simulated measurements."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        y_true,
        y_pred,
        c=uncertainty,
        cmap="viridis",
        alpha=0.7,
        s=25,
    )

    lower = min(
        np.min(y_true),
        np.min(y_pred),
    )

    upper = max(
        np.max(y_true),
        np.max(y_pred),
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        "--",
        color="black",
        label="Ideal prediction",
    )

    ax.set_xlabel(
        "Simulated observed overpotential (mV)"
    )

    ax.set_ylabel(
        "Predicted overpotential (mV)"
    )

    ax.set_title(
        "Gaussian Process: Prediction Performance"
    )

    ax.legend()

    fig.colorbar(
        scatter,
        ax=ax,
        label="Predictive uncertainty (mV)",
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
    )

    plt.show()
    plt.close(fig)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train the catalyst GP surrogate."
    )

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

    args = parser.parse_args()

    if not 2 <= args.initial < args.samples:
        parser.error(
            "Initial size must be at least 2 "
            "and smaller than the candidate pool."
        )

    # Generate reproducible synthetic benchmark
    dataset = generate_dataset(
        n_samples=args.samples,
        seed=args.seed,
        noise_std=args.noise,
    )

    # Select initial experiments without responses
    train_indices = select_initial_indices(
        dataset,
        n_initial=args.initial,
        method="lhs",
        seed=args.seed,
    )

    test_indices = np.setdiff1d(
        np.arange(len(dataset)),
        train_indices,
    )

    X = dataset[FEATURE_NAMES].to_numpy()
    y = dataset[TARGET_NAME].to_numpy()

    X_train = X[train_indices]
    y_train = y[train_indices]

    X_test = X[test_indices]
    y_test = y[test_indices]

    # Train GP on initial experiments only
    gp = CatalystGaussianProcess(
        noise_std=args.noise,
        seed=args.seed,
    )

    gp.fit(X_train, y_train)

    mean, std = gp.predict(X_test)

    metrics = gp.evaluate(X_test, y_test)

    print("\nAEM-Catalyst AI")
    print("Gaussian Process Regression")
    print("-" * 45)

    print(f"Total candidates: {len(dataset)}")
    print(f"Training experiments: {len(X_train)}")
    print(f"Test candidates: {len(X_test)}")

    print("\nOptimized kernel:")
    print(gp.model.kernel_)

    print("\nModel performance:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Save predictions
    predictions = dataset.iloc[test_indices][
        ["candidate_id"] + FEATURE_NAMES
    ].copy()

    predictions["actual_mV"] = y_test
    predictions["predicted_mV"] = mean
    predictions["uncertainty_mV"] = std

    output_dir = Path("results/gp")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False,
    )

    plot_predictions(
        y_test,
        mean,
        std,
        output_dir / "prediction_plot.png",
    )

    print("\nResults saved to results/gp/")
    print("Gaussian Process training completed.")