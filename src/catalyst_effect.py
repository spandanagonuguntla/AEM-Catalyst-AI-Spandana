from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
)


def compare_catalysts():

    simulator = ElectrocatalystSimulator(
        noise_std=0.0,
        seed=42,
    )

    compositions = [
        (55, 30, 15),
        (65, 25, 10),
        (45, 35, 20),
    ]

    results = []

    for ni, fe, co in compositions:

        features = {
            "ni_fraction": ni / 100,
            "fe_fraction": fe / 100,
            "co_fraction": co / 100,
            "temperature": 160.0,
            "duration": 6.0,
            "loading": 1.2,
        }

        configuration = tuple(
            features[name]
            for name in FEATURE_NAMES
        )

        response = simulator.evaluate(
            configuration,
            noisy=False,
        )

        results.append({
            "catalyst": f"Ni{ni}Fe{fe}Co{co}",
            "overpotential_mV": float(
                response["overpotential_mV"]
            ),
            "tafel_slope": float(
                response["tafel_slope_mV_dec"]
            ),
            "degradation": float(
                response["degradation_mV_h"]
            ),
        })

    return results


if __name__ == "__main__":

    for result in compare_catalysts():

        print(result)