
"""
Synthetic dataset generation for AEM-Catalyst AI.

Generates reproducible catalyst compositions and
simulated electrochemical performance measurements.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
    BOUNDS,
)


def generate_candidates(n_samples=1000, seed=42):
    """Generate valid catalyst candidates without responses."""

    if n_samples < 1:
        raise ValueError("Number of samples must be positive.")

    rng = np.random.default_rng(seed)

    # Generate valid ternary metal compositions
    compositions = rng.dirichlet(
        alpha=[1.0, 1.0, 1.0],
        size=n_samples,
    )

    # Generate synthesis parameters
    temperature = rng.uniform(
        *BOUNDS["temperature"],
        size=n_samples,
    )

    duration = rng.uniform(
        *BOUNDS["duration"],
        size=n_samples,
    )

    loading = rng.uniform(
        *BOUNDS["loading"],
        size=n_samples,
    )

    # Combine all six input variables
    features = np.column_stack([
        compositions,
        temperature,
        duration,
        loading,
    ])

    candidates = pd.DataFrame(
        features,
        columns=FEATURE_NAMES,
    )

    candidates.insert(
        0,
        "candidate_id",
        np.arange(1, n_samples + 1),
    )

    return candidates


def generate_dataset(
    n_samples=1000,
    seed=42,
    noise_std=3.0,
):
    """Evaluate synthetic catalyst candidates."""

    candidates = generate_candidates(
        n_samples=n_samples,
        seed=seed,
    )

    simulator = ElectrocatalystSimulator(
        noise_std=noise_std,
        seed=seed + 1,
    )

    responses = []

    for x in candidates[FEATURE_NAMES].to_numpy():

        result = simulator.evaluate(x)

        responses.append(result)

    responses = pd.DataFrame(responses)

    dataset = pd.concat(
        [candidates, responses],
        axis=1,
    )

    dataset["data_source"] = "synthetic"

    return dataset


def save_dataset(dataset, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_csv(
        output_path,
        index=False,
    )

    print(f"\nDataset saved to: {output_path}")


def summarize_dataset(dataset):

    print("\nAEM-Catalyst AI")
    print("Synthetic Dataset Summary")
    print("-" * 45)

    print(f"Total candidates: {len(dataset)}")
    print(f"Total columns: {len(dataset.columns)}")

    composition_sum = dataset[
        [
            "ni_fraction",
            "fe_fraction",
            "co_fraction",
        ]
    ].sum(axis=1)

    valid_compositions = np.allclose(
        composition_sum,
        1.0,
        atol=1e-8,
        rtol=0,
    )

    print(
        f"Valid compositions: {valid_compositions}"
    )

    print(
        f"Missing values: "
        f"{dataset.isna().sum().sum()}"
    )

    print(
        f"Duplicate candidates: "
        f"{dataset.duplicated(FEATURE_NAMES).sum()}"
    )

    print("\nPerformance statistics:")

    metrics = [
        "overpotential_mV",
        "tafel_slope_mV_dec",
        "degradation_mV_h",
    ]

    print(
        dataset[metrics]
        .describe()
        .round(3)
    )

    print("\nFirst five candidates:")

    print(
        dataset.head().round(4).to_string(index=False)
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate synthetic OER catalyst data."
    )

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
        "--noise",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic_catalysts.csv",
    )

    args = parser.parse_args()

    dataset = generate_dataset(
        n_samples=args.samples,
        seed=args.seed,
        noise_std=args.noise,
    )

    summarize_dataset(dataset)

    save_dataset(
        dataset,
        args.output,
    )

    print("\nDataset generation completed successfully.")
