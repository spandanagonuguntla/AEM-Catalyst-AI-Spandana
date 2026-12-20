import unittest
import math

import numpy as np

from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
)

from src.autonomous_lab import run_campaign

from src.her_simulator import (
    HERCatalystSimulator,
)

from src.cell_model import (
    estimate_cell_performance,
    compare_cell_configurations,
)


class TestResearchWorkflow(unittest.TestCase):

    # Test 1: OER simulator output

    def test_oer_simulator(self):

        simulator = ElectrocatalystSimulator(
            noise_std=0.0,
            seed=42,
        )

        features = {
            "ni_fraction": 0.55,
            "fe_fraction": 0.30,
            "co_fraction": 0.15,
            "temperature": 160.0,
            "duration": 6.0,
            "loading": 1.2,
        }

        configuration = tuple(
            features[name]
            for name in FEATURE_NAMES
        )

        result = simulator.evaluate(
            configuration,
            noisy=False,
        )

        for objective in [
            "overpotential_mV",
            "tafel_slope_mV_dec",
            "degradation_mV_h",
        ]:

            self.assertIn(objective, result)

            self.assertTrue(
                math.isfinite(float(result[objective]))
            )


    # Test 2: Reproducibility

    def test_reproducibility(self):

        simulator = ElectrocatalystSimulator(
            noise_std=0.0,
            seed=42,
        )

        features = {
            "ni_fraction": 0.55,
            "fe_fraction": 0.30,
            "co_fraction": 0.15,
            "temperature": 160.0,
            "duration": 6.0,
            "loading": 1.2,
        }

        configuration = tuple(
            features[name]
            for name in FEATURE_NAMES
        )

        first = simulator.evaluate(
            configuration,
            noisy=False,
        )

        second = simulator.evaluate(
            configuration,
            noisy=False,
        )

        for objective in first:

            self.assertAlmostEqual(
                float(first[objective]),
                float(second[objective]),
                places=8,
            )


    # Test 3: HER simulator

    def test_her_simulator(self):

        simulator = HERCatalystSimulator()

        result = simulator.evaluate(
            ni_fraction=0.8,
            mo_fraction=0.2,
        )

        self.assertAlmostEqual(
            result["overpotential_mV"],
            116.4,
            places=5,
        )


    # Test 4: Invalid composition handling

    def test_invalid_her_composition(self):

        simulator = HERCatalystSimulator()

        with self.assertRaises(ValueError):

            simulator.evaluate(
                ni_fraction=0.8,
                mo_fraction=0.5,
            )


    # Test 5: Full-cell voltage calculation

    def test_cell_voltage(self):

        result = estimate_cell_performance(
            her_overpotential_mV=100,
            oer_overpotential_mV=250,
            current_density=1.0,
            asr=0.10,
        )

        self.assertAlmostEqual(
            result["cell_voltage_V"],
            1.68,
            places=5,
        )

        self.assertGreater(
            result["energy_kWh_kg_H2"],
            0,
        )


    # Test 6: Catalyst combination comparison

    def test_cell_configurations(self):

        results = compare_cell_configurations()

        self.assertEqual(len(results), 9)

        voltages = [
            result["cell_voltage_V"]
            for result in results
        ]

        self.assertEqual(
            voltages,
            sorted(voltages),
        )


    # Test 7: Autonomous campaign

    def test_autonomous_campaign(self):

        history, summary = run_campaign(
            n_samples=50,
            n_initial=5,
            budget=8,
            strategy="ei",
            doe_method="lhs",
            seed=42,
            noise_std=0.0,
            verbose=False,
        )

        self.assertEqual(len(history), 8)

        self.assertEqual(
            summary["total_experiments"],
            8,
        )

        self.assertTrue(
            history["candidate_id"].is_unique
        )

        best_values = history[
            "best_observed_mV"
        ].to_numpy()

        self.assertTrue(
            np.all(np.diff(best_values) <= 1e-8)
        )


if __name__ == "__main__":

    unittest.main()