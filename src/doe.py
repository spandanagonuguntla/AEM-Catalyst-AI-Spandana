
"""
Design of Experiments for AEM-Catalyst AI.

Supports random, simplex-lattice mixture,
Latin Hypercube and Sobol sampling.

All selection methods operate on candidate inputs
without accessing experimental response values.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import qmc
from scipy.spatial.distance import cdist

from src.simulator import FEATURE_NAMES, BOUNDS
from src.dataset import generate_candidates


METHODS = [
    "random",
    "mixture",
    "lhs",
    "sobol",
]


def normalize_features(features):
    """Scale all input variables to comparable ranges."""

    x = np.asarray(features, dtype=float).copy()

    for i, name in enumerate(
        FEATURE_NAMES[3:], start=3
    ):
        lower, upper = BOUNDS[name]

        x[:, i] = (
            (x[:, i] - lower)
            / (upper - lower)
        )

    return x


def unit_to_features(samples):
    """
    Transform five independent unit-cube variables
    into six constrained catalyst features.
    """

    samples = np.asarray(samples, dtype=float)

    # Uniform transformation onto ternary simplex
    u = np.sqrt(samples[:, 0])
    v = samples[:, 1]

    ni = 1.0 - u
    fe = u * (1.0 - v)
    co = u * v

    compositions = np.column_stack([
        ni, fe, co
    ])

    lower = [
        BOUNDS[name][0]
        for name in FEATURE_NAMES[3:]
    ]

    upper = [
        BOUNDS[name][1]
        for name in FEATURE_NAMES[3:]
    ]

    synthesis = qmc.scale(
        samples[:, 2:],
        lower,
        upper,
    )

    return np.column_stack([
        compositions,
        synthesis,
    ])


def latin_hypercube_design(n, seed=42):
    """Generate a constrained LHS target design."""

    sampler = qmc.LatinHypercube(
        d=5,
        seed=seed,
    )

    samples = sampler.random(n=n)

    return unit_to_features(samples)


def sobol_design(n, seed=42):
    """Generate a constrained Sobol target design."""

    sampler = qmc.Sobol(
        d=5,
        scramble=True,
        seed=seed,
    )

    m = int(np.ceil(np.log2(n)))

    samples = sampler.random_base2(m=m)

    return unit_to_features(samples[:n])


def mixture_design(n, seed=42):
    """
    Generate simplex-lattice composition targets
    combined with LHS synthesis conditions.
    """

    degree = 1

    while (
        (degree + 1) * (degree + 2) // 2
    ) < n:
        degree += 1

    compositions = []

    for i in range(degree + 1):

        for j in range(degree - i + 1):

            k = degree - i - j

            compositions.append([
                i / degree,
                j / degree,
                k / degree,
            ])

    compositions = np.asarray(compositions)

    rng = np.random.default_rng(seed)

    # Space-filling selection on the simplex
    center = np.array([1 / 3] * 3)

    first = np.argmin(
        np.linalg.norm(
            compositions - center,
            axis=1,
        )
    )

    selected = [first]

    distances = np.linalg.norm(
        compositions - compositions[first],
        axis=1,
    )

    while len(selected) < n:

        distances[selected] = -np.inf

        next_index = int(np.argmax(distances))

        selected.append(next_index)

        new_distances = np.linalg.norm(
            compositions - compositions[next_index],
            axis=1,
        )

        distances = np.minimum(
            distances,
            new_distances,
        )

    compositions = compositions[selected]

    rng.shuffle(compositions)

    sampler = qmc.LatinHypercube(
        d=3,
        seed=seed,
    )

    synthesis = sampler.random(n=n)

    lower = [
        BOUNDS[name][0]
        for name in FEATURE_NAMES[3:]
    ]

    upper = [
        BOUNDS[name][1]
        for name in FEATURE_NAMES[3:]
    ]

    synthesis = qmc.scale(
        synthesis,
        lower,
        upper,
    )

    return np.column_stack([
        compositions,
        synthesis,
    ])


def match_to_candidates(candidates, targets):
    """
    Match design targets to the nearest available
    candidates without selecting duplicates.
    """

    pool = normalize_features(
        candidates[FEATURE_NAMES].to_numpy()
    )

    targets = normalize_features(targets)

    distances = cdist(
        targets,
        pool,
        metric="euclidean",
    )

    selected = []

    for row in distances:

        row = row.copy()

        row[selected] = np.inf

        index = int(np.argmin(row))

        selected.append(index)

    return np.asarray(selected, dtype=int)


def select_initial_indices(
    candidates,
    n_initial=25,
    method="lhs",
    seed=42,
):
    """Select initial experiments from a candidate pool."""

    if not 1 <= n_initial <= len(candidates):
        raise ValueError(
            "Initial experiments must be between "
            "1 and the candidate pool size."
        )

    if method not in METHODS:
        raise ValueError(
            f"Unknown sampling method: {method}"
        )

    rng = np.random.default_rng(seed)

    if method == "random":

        return rng.choice(
            len(candidates),
            size=n_initial,
            replace=False,
        )

    if method == "mixture":

        targets = mixture_design(
            n_initial, seed
        )

    elif method == "lhs":

        targets = latin_hypercube_design(
            n_initial, seed
        )

    else:

        targets = sobol_design(
            n_initial, seed
        )

    return match_to_candidates(
        candidates,
        targets,
    )


def select_initial_experiments(
    candidates,
    n_initial=25,
    method="lhs",
    seed=42,
):
    """Return selected experimental input rows."""

    indices = select_initial_indices(
        candidates,
        n_initial,
        method,
        seed,
    )

    return candidates.iloc[indices][
        ["candidate_id"] + FEATURE_NAMES
    ].copy().reset_index(drop=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate initial experimental designs."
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

    args = parser.parse_args()

    candidates = generate_candidates(
        n_samples=args.samples,
        seed=args.seed,
    )

    output_dir = Path("results/doe")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nAEM-Catalyst AI")
    print("Design of Experiments")
    print("-" * 45)

    print(f"Candidate pool: {len(candidates)}")
    print(f"Initial experiments: {args.initial}")

    for method in METHODS:

        design = select_initial_experiments(
            candidates,
            n_initial=args.initial,
            method=method,
            seed=args.seed,
        )

        output_path = (
            output_dir / f"{method}_design.csv"
        )

        design.to_csv(
            output_path,
            index=False,
        )

        valid = np.allclose(
            design[FEATURE_NAMES[:3]].sum(axis=1),
            1.0,
        )

        print(f"\nMethod: {method.upper()}")
        print(f"Selected experiments: {len(design)}")
        print(f"Valid compositions: {valid}")
        print(
            "Unique candidates:",
            design["candidate_id"].nunique(),
        )
        print(f"Saved to: {output_path}")

    print("\nDoE completed successfully.")
