
import json
import random

from dataclasses import asdict
from pathlib import Path

from src.data.scenario_generator import (
    generate_scenario,
    save_scenario,
    DEVICE_CATALOG
)

from src.optimization.reference_solver import (
    load_scenario,
    solve_reference_scenario
)


# --------------------------------------------------
# 1. DATASET CONFIGURATION
# --------------------------------------------------

OUTPUT_DIR = Path("data/shortage_balanced_generated")

SCENARIO_DIR = OUTPUT_DIR / "scenarios"
REFERENCE_DIR = OUTPUT_DIR / "references"

SHORTAGE_LEVELS = (
    ["no_shortage"] * 10
    + ["mild"] * 10
    + ["moderate"] * 10
    + ["severe"] * 10
)

NUM_SCENARIOS = len(SHORTAGE_LEVELS)

NUM_INCIDENTS_RANGE = (2, 5)
NUM_VEHICLES_RANGE = (2, 5)
NUM_STORAGES_RANGE = (1, 3)

BASE_SEED = 300


# --------------------------------------------------
# 2. GENERATE EQUIPMENT SHORTAGES
# --------------------------------------------------


def generate_device_inventory(
    incidents,
    rng,
    num_vehicles,
    shortage_level
):
    """
    Generate available equipment based on incident demand
    and the number of vehicles.

    Radio inventory is generated separately because every
    deployed vehicle requires one Radio.
    """

    total_required = {
        device_type: 0
        for device_type in DEVICE_CATALOG
    }

    # Calculate total incident demand.
    for incident in incidents:
        for device_type, quantity in incident.required_devices.items():
            total_required[device_type] += quantity

    if shortage_level not in {
        "no_shortage",
        "mild",
        "moderate",
        "severe"
    }:
        raise ValueError("Invalid shortage level.")

    inventory = {}

    for device_type, required in total_required.items():

        # Radio is mandatory vehicle equipment.
        # It is not counted as incident-demand fulfilment.
        if device_type == "Radio":

            if shortage_level == "no_shortage":
                available = num_vehicles + rng.randint(0, 2)

            elif shortage_level == "mild":
                available = max(
                    1,
                    num_vehicles - rng.randint(0, 1)
                )

            elif shortage_level == "moderate":
                available = rng.randint(
                    1,
                    max(1, num_vehicles // 2)
                )

            else:  # severe
                available = rng.randint(
                    0,
                    max(0, num_vehicles // 2)
                )

        # Other equipment is based on incident demand.
        elif shortage_level == "no_shortage":
            available = required + rng.randint(0, 2)

        elif shortage_level == "mild":
            available = max(
                0,
                required - rng.randint(0, 1)
            )

        elif shortage_level == "moderate":
            available = rng.randint(
                0,
                required
            ) if required > 0 else 0

        else:  # severe
            available = (
                rng.randint(0, required // 2)
                if required > 0 else 0
            )

        inventory[device_type] = available

    return inventory

# --------------------------------------------------
# 3. GENERATE AND SOLVE ONE SHORTAGE SCENARIO
# --------------------------------------------------

def generate_shortage_example(seed, shortage_level):
    """
    Generate one shortage scenario, solve it using CP-SAT,
    and save its scenario and reference solution.
    """

    rng = random.Random(seed)

    # Generate a unique scenario configuration.
    num_incidents = rng.randint(*NUM_INCIDENTS_RANGE)
    num_vehicles = rng.randint(*NUM_VEHICLES_RANGE)
    num_storages = rng.randint(*NUM_STORAGES_RANGE)

    scenario_id = f"Shortage_Scenario_{seed}"

    print("\n" + "=" * 60)
    print("GENERATING:", scenario_id)
    print("=" * 60)

    # Generate incident requirements and other scenario data.
    scenario_object = generate_scenario(
        scenario_id=scenario_id,
        num_incidents=num_incidents,
        num_storages=num_storages,
        num_vehicles=num_vehicles,
        seed=seed
    )

    # Generate available equipment with shortages.
    inventory = generate_device_inventory(
        scenario_object.incidents,
        rng,
        num_vehicles,
        shortage_level
    )

    print("Shortage level:", shortage_level)
    print("Available inventory:", inventory)

    # Regenerate the scenario with the exact available inventory.
    scenario_object = generate_scenario(
        scenario_id=scenario_id,
        num_incidents=num_incidents,
        num_storages=num_storages,
        num_vehicles=num_vehicles,
        seed=seed,
        device_quantities=inventory
    )

    # Validate scenario.
    is_valid, messages = scenario_object.validate()

    if not is_valid:
        raise ValueError(f"Invalid scenario: {messages}")

    print("Scenario validation: PASSED")

    # Save scenario.
    scenario_path = save_scenario(
        scenario_object,
        output_directory=str(SCENARIO_DIR)
    )

    print("Scenario saved:", scenario_path)

    # Load scenario in dictionary format.
    scenario = load_scenario(scenario_path)

    # Solve using CP-SAT.
    result = solve_reference_scenario(scenario)

    # Prepare reference data.
    reference_data = {
        "scenario_id": scenario_id,
        "scenario_file": str(scenario_path),
        "seed": seed,
        "shortage_level": shortage_level,
        "available_inventory": inventory,
        "reference_solution": asdict(result["solution"]),
        "validation": result["validation"],
        "objective": result["objective"],
        "maximum_coverage": result["maximum_coverage"],
        "maximum_fulfilled": result["maximum_fulfilled"]
    }

    # Save reference solution.
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    reference_path = (
        REFERENCE_DIR / f"{scenario_id}_reference.json"
    )

    with open(reference_path, "w", encoding="utf-8") as file:
        json.dump(reference_data, file, indent=4)

    print("\nREFERENCE SAVED:", reference_path)

    return reference_data


# --------------------------------------------------
# 4. GENERATE THE COMPLETE DATASET
# --------------------------------------------------

def main():

    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSHORTAGE DATASET GENERATION")
    print("=" * 60)

    successful = 0
    failed = 0

    for index, shortage_level in enumerate(SHORTAGE_LEVELS):

        seed = BASE_SEED + index

        try:
            generate_shortage_example(seed, shortage_level)
            successful += 1

        except Exception as error:
            failed += 1

            print("\nSCENARIO GENERATION FAILED")
            print("Seed:", seed)
            print("Error:", type(error).__name__, error)

    print("\n" + "=" * 60)
    print("DATASET GENERATION COMPLETED")
    print("=" * 60)

    print("Requested scenarios:", NUM_SCENARIOS)
    print("Successful scenarios:", successful)
    print("Failed scenarios:", failed)


if __name__ == "__main__":
    main()
