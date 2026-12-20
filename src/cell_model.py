from src.her_simulator import compare_her_catalysts
from src.catalyst_effect import compare_catalysts


FARADAY_CONSTANT = 96485.33
HYDROGEN_MOLAR_MASS = 0.00201588


def estimate_cell_performance(
    her_overpotential_mV,
    oer_overpotential_mV,
    current_density=1.0,
    asr=0.10,
    reversible_voltage=1.23,
):

    if current_density <= 0 or asr < 0:
        raise ValueError("Invalid operating conditions")

    # Convert mV to V

    her_loss = her_overpotential_mV / 1000
    oer_loss = oer_overpotential_mV / 1000

    # Ohmic voltage loss

    ohmic_loss = current_density * asr

    # Estimated cell voltage

    cell_voltage = (
        reversible_voltage
        + her_loss
        + oer_loss
        + ohmic_loss
    )

    # Ideal electrical energy consumption
    # Assuming 100% Faradaic efficiency

    energy_kWh_kg = (
        cell_voltage
        * 2
        * FARADAY_CONSTANT
        / (3.6e6 * HYDROGEN_MOLAR_MASS)
    )

    return {
        "cell_voltage_V": cell_voltage,
        "her_loss_V": her_loss,
        "oer_loss_V": oer_loss,
        "ohmic_loss_V": ohmic_loss,
        "energy_kWh_kg_H2": energy_kWh_kg,
    }


def compare_cell_configurations():

    her_candidates = compare_her_catalysts()
    oer_candidates = compare_catalysts()

    results = []

    for her in her_candidates:

        for oer in oer_candidates:

            performance = estimate_cell_performance(
                her["overpotential_mV"],
                oer["overpotential_mV"],
            )

            results.append({
                "HER_catalyst": her["catalyst"],
                "OER_catalyst": oer["catalyst"],
                **performance,
            })

    return sorted(
        results,
        key=lambda x: x["cell_voltage_V"],
    )


if __name__ == "__main__":

    results = compare_cell_configurations()

    for result in results:

        print(
            f"{result['HER_catalyst']} | "
            f"{result['OER_catalyst']} | "
            f"{result['cell_voltage_V']:.3f} V | "
            f"{result['energy_kWh_kg_H2']:.2f} kWh/kg H2"
        )

    print("\nLowest estimated voltage configuration:")
    print(results[0])