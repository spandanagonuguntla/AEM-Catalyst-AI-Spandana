class HERCatalystSimulator:

    def evaluate(self, ni_fraction, mo_fraction):

        if abs(ni_fraction + mo_fraction - 1.0) > 1e-8:
            raise ValueError(
                "Ni and Mo fractions must sum to 1."
            )

        if not (
            0 <= ni_fraction <= 1
            and 0 <= mo_fraction <= 1
        ):
            raise ValueError("Invalid composition")

        # Synthetic HER overpotential response

        overpotential = (
            110
            + 1000 * (mo_fraction - 0.28)**2
        )

        # Synthetic HER kinetic response

        tafel_slope = (
            55
            + 250 * (mo_fraction - 0.20)**2
        )

        # Synthetic degradation response

        degradation = (
            0.10
            + 2.0 * (mo_fraction - 0.12)**2
        )

        return {
            "overpotential_mV": overpotential,
            "tafel_slope": tafel_slope,
            "degradation": degradation,
        }


def compare_her_catalysts():

    simulator = HERCatalystSimulator()

    compositions = [
        (80, 20),
        (70, 30),
        (90, 10),
    ]

    results = []

    for ni, mo in compositions:

        response = simulator.evaluate(
            ni_fraction=ni / 100,
            mo_fraction=mo / 100,
        )

        results.append({
            "catalyst": f"Ni{ni}Mo{mo}",
            **response,
        })

    return results


if __name__ == "__main__":

    for result in compare_her_catalysts():

        print(result)