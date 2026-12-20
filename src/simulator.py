
"""
Synthetic electrocatalyst simulator for AEM-Catalyst AI.

All response functions and coefficients are illustrative.
No confidential or real experimental data is used.
"""

import numpy as np


FEATURE_NAMES = [
    "ni_fraction",
    "fe_fraction",
    "co_fraction",
    "temperature",
    "duration",
    "loading",
]

BOUNDS = {
    "temperature": (100.0, 200.0),
    "duration": (2.0, 12.0),
    "loading": (0.2, 2.0),
}


class ElectrocatalystSimulator:
    """Virtual laboratory for synthetic Ni-Fe-Co OER catalysts."""

    def __init__(self, noise_std=3.0, seed=42):

        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError("Noise must be finite and non-negative.")

        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def validate_inputs(self, x):
        """Check composition and synthesis constraints."""

        x = np.asarray(x, dtype=float)

        if x.shape != (6,):
            raise ValueError("Exactly six input parameters are required.")

        if not np.all(np.isfinite(x)):
            raise ValueError("All inputs must be finite.")

        ni, fe, co, temperature, duration, loading = x

        if np.any(x[:3] < 0) or np.any(x[:3] > 1):
            raise ValueError("Metal fractions must be between 0 and 1.")

        if not np.isclose(ni + fe + co, 1.0, atol=1e-8, rtol=0):
            raise ValueError("Metal fractions must sum to 1.")

        for name, value in zip(FEATURE_NAMES[3:], x[3:]):
            lower, upper = BOUNDS[name]

            if not lower <= value <= upper:
                raise ValueError(f"{name} is outside the allowed range.")

        return x

    def evaluate(self, x, noisy=True):
        """Return synthetic electrochemical performance."""

        ni, fe, co, temperature, duration, loading = (
            self.validate_inputs(x)
        )

        # Normalize synthesis variables
        t = (temperature - 100.0) / 100.0
        d = (duration - 2.0) / 10.0
        l = (loading - 0.2) / 1.8

        # Baseline overpotential (mV)
        baseline = 340.0

        # Synthetic composition effects
        composition_effect = (
            70.0 * (ni - 0.55) ** 2
            + 100.0 * (fe - 0.30) ** 2
            + 80.0 * (co - 0.15) ** 2
        )

        # Nonlinear metal interactions
        interaction_effect = (
            -160.0 * ni * fe
            -80.0 * ni * co
            -40.0 * fe * co
        )

        # Synthesis condition effects
        synthesis_effect = (
            45.0 * (t - 0.60) ** 2
            + 25.0 * (d - 0.40) ** 2
            + 30.0 * (l - 0.55) ** 2
        )

        # Composition-synthesis interactions
        coupling_effect = (
            -20.0 * fe * t
            + 12.0 * co * d
        )

        # Secondary nonlinear activity region
        nonlinear_effect = -35.0 * np.exp(
            -(
                (ni - 0.50) ** 2
                + (fe - 0.35) ** 2
                + (co - 0.15) ** 2
            ) / 0.025
        )

        overpotential = (
            baseline
            + composition_effect
            + interaction_effect
            + synthesis_effect
            + coupling_effect
            + nonlinear_effect
        )

        # Simulated measurement noise
        if noisy:
            overpotential += self.rng.normal(
                0.0, self.noise_std
            )

        # Secondary synthetic performance metrics
        tafel_slope = (
            45.0
            + 30.0 * (fe - 0.30) ** 2
            + 20.0 * (co - 0.15) ** 2
            + 15.0 * (t - 0.60) ** 2
        )

        degradation_rate = (
            0.20
            + 1.5 * fe ** 2
            + 0.8 * co ** 2
            + 0.5 * t ** 2
        )

        return {
            "overpotential_mV": float(overpotential),
            "tafel_slope_mV_dec": float(tafel_slope),
            "degradation_mV_h": float(degradation_rate),
        }


if __name__ == "__main__":

    simulator = ElectrocatalystSimulator(
        noise_std=3.0,
        seed=42,
    )

    sample = [
        0.55,   # Nickel fraction
        0.30,   # Iron fraction
        0.15,   # Cobalt fraction
        160.0,  # Temperature
        6.0,    # Duration
        1.2,    # Catalyst loading
    ]

    results = simulator.evaluate(sample)

    print("\nAEM-Catalyst AI")
    print("Synthetic Electrocatalyst Simulator")
    print("-" * 40)

    for name, value in results.items():
        print(f"{name}: {value:.3f}")

    print("\nSimulation completed successfully.")
