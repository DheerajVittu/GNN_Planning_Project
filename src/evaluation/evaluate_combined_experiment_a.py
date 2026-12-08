
import json
import torch
from pathlib import Path

from src.graph.build_graph import build_graph_from_json
from src.encoder.node_encoder import encode_nodes
from src.encoder.edge_encoder import encode_edges
from src.encoder.normalization import FeatureNormalizer
from src.graph.create_normalized_hetero_graph import (
    create_normalized_hetero_graph
)

from src.models.hetero_gnn_edge_aware import EdgeAwareHeterogeneousGNN
from src.models.prediction_heads import AssignmentPredictionHeads

from src.solution.assignment_decoder_combined_experiment import decode_assignments
from src.solution.solution_schema import (
    PlanningSolution,
    DeviceAssignment,
    VehicleAssignment
)

from src.solution.objective_function import calculate_objective
from src.solution.constraint_validator import validate_solution


TRAIN_DATA_DIR = Path("data/generated")
UNSEEN_DATA_DIR = Path("data/large_unseen_evaluation")
CHECKPOINT_PATH = Path("models/checkpoints/edge_aware_gnn_best.pt")

TRAIN_SEEDS = [42, 43, 44, 45, 46, 47, 49, 51, 52, 53]
EVALUATION_SEEDS = [64]


def get_training_scenario_path(seed):

    if seed == 42:
        name = "Scenario_D20_V4_I3"
    else:
        name = f"Scenario_D20_V4_I3_S{seed}"

    return TRAIN_DATA_DIR / "scenarios" / f"{name}.json"


def get_file_paths(seed):

    name = f"Large_Unseen_D40_V6_I5_S{seed}"

    scenario_path = (
        UNSEEN_DATA_DIR / "scenarios" / f"{name}.json"
    )
    reference_path = (
        UNSEEN_DATA_DIR / "references" / f"{name}_reference.json"
    )

    return scenario_path, reference_path


def reconstruct_reference_solution(reference):

    return PlanningSolution(
        solution_id=reference["solution_id"],
        scenario_id=reference["scenario_id"],
        device_assignments=[
            DeviceAssignment(**item)
            for item in reference["device_assignments"]
        ],
        vehicle_assignments=[
            VehicleAssignment(**item)
            for item in reference["vehicle_assignments"]
        ]
    )


def calculate_demand_metrics(scenario, solution):

    vehicle_to_incident = {
        assignment.vehicle_id: assignment.incident_id
        for assignment in solution.vehicle_assignments
    }

    devices = {
        device["device_id"]: device
        for device in scenario["devices"]
    }

    delivered = {
        incident["incident_id"]: {}
        for incident in scenario["incidents"]
    }

    for assignment in solution.device_assignments:

        incident_id = vehicle_to_incident.get(
            assignment.vehicle_id
        )

        if incident_id is None:
            continue

        device_type = devices[assignment.device_id]["device_type"]

        if device_type == "Radio":
            continue

        delivered[incident_id][device_type] = (
            delivered[incident_id].get(device_type, 0) + 1
        )

    total_required = 0
    total_fulfilled = 0
    incidents_served = 0
    served_incident_ids = []
    fulfilled_by_incident = {}

    for incident in scenario["incidents"]:

        incident_id = incident["incident_id"]

        requirements = {
            device_type: quantity
            for device_type, quantity
            in incident["required_devices"].items()
            if device_type != "Radio"
        }

        incident_fulfilled = 0
        fulfilled_by_incident[incident_id] = {}

        for device_type, required in requirements.items():

            assigned = delivered[incident_id].get(
                device_type, 0
            )

            fulfilled = min(required, assigned)
            fulfilled_by_incident[incident_id][device_type] = fulfilled
            total_required += required
            total_fulfilled += fulfilled
            incident_fulfilled += fulfilled

        if incident_fulfilled > 0:
            incidents_served += 1
            served_incident_ids.append(incident_id)

    coverage_percentage = (
        incidents_served / len(scenario["incidents"]) * 100
    )

    fulfillment_percentage = (
        total_fulfilled / total_required * 100
        if total_required > 0 else 100.0
    )

    return {
        "incidents_served": incidents_served,
        "served_incident_ids": sorted(served_incident_ids),
        "total_incidents": len(scenario["incidents"]),
        "coverage_percentage": coverage_percentage,
        "total_required": total_required,
        "total_fulfilled": total_fulfilled,
        "unmet": total_required - total_fulfilled,
        "fulfillment_percentage": fulfillment_percentage,
        "fulfilled_by_incident": fulfilled_by_incident
    }


def evaluate_solution(scenario, solution):

    objective = calculate_objective(
        scenario,
        solution,
        distance_weight=1.0,
        operating_cost_weight=1.0
    )

    demand = calculate_demand_metrics(
        scenario,
        solution
    )

    validation = validate_solution(
        scenario,
        solution
    )

    return {
        "objective": objective,
        "demand": demand,
        "valid": validation["valid"],
        "hard_constraints_passed": validation[
            "hard_constraints_passed"
        ],
        "demand_matching_passed": validation["checks"][
            "incident_demand_matching"
        ]["passed"]
    }


def main():

    print("\nLOADING TRAINED GNN")
    print("=" * 65)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation loss:", checkpoint["validation_loss"])

    # Reconstruct the training normalizer.
    training_nodes = []
    training_edges = []

    for seed in TRAIN_SEEDS:

        scenario_path = get_training_scenario_path(seed)

        networkx_graph = build_graph_from_json(
            str(scenario_path)
        )

        encoded_nodes = encode_nodes(networkx_graph)
        encoded_edges = encode_edges(
            networkx_graph,
            encoded_nodes
        )

        training_nodes.append(encoded_nodes)
        training_edges.append(encoded_edges)

    normalizer = FeatureNormalizer()
    normalizer.fit(training_nodes, training_edges)

    print("Normalizer reconstructed successfully.")

    results = []

    for seed in EVALUATION_SEEDS:

        print("\n" + "=" * 65)
        print(f"COMPARISON: SCENARIO {seed}")
        print("=" * 65)

        scenario_path, reference_path = get_file_paths(seed)

        with open(scenario_path, "r", encoding="utf-8") as file:
            scenario = json.load(file)

        with open(reference_path, "r", encoding="utf-8") as file:
            reference_data = json.load(file)

        # 1. Reconstruct the CP-SAT reference solution.
        reference_solution = reconstruct_reference_solution(
            reference_data["reference_solution"]
        )

        # 2. Generate the GNN solution.
        graph = create_normalized_hetero_graph(
            str(scenario_path),
            normalizer
        )

        gnn = EdgeAwareHeterogeneousGNN(
            metadata=graph.metadata(),
            input_dimensions=checkpoint["input_dimensions"],
            hidden_channels=checkpoint["hidden_channels"]
        )

        prediction_heads = AssignmentPredictionHeads(
            hidden_channels=checkpoint["hidden_channels"]
        )

        gnn.load_state_dict(checkpoint["gnn_state_dict"])
        prediction_heads.load_state_dict(
            checkpoint["prediction_heads_state_dict"]
        )

        gnn.eval()
        prediction_heads.eval()

        with torch.no_grad():

            embeddings = gnn(graph)
            predictions = prediction_heads(embeddings, graph)

        if seed == 56:
            scores = torch.sigmoid(
                predictions["vehicle_incident_logits"]
            ).detach().cpu().reshape(-1)

            edges = graph[
                "vehicle",
                "can_serve",
                "incident"
            ].edge_index.detach().cpu()

            print(f"\n===== GNN VEHICLE-INCIDENT SCORES: {seed} =====")

            for position in range(edges.shape[1]):
                vehicle_index = int(edges[0, position])
                incident_index = int(edges[1, position])

                print(
                    f"{graph['vehicle'].node_ids[vehicle_index]} -> "
                    f"{graph['incident'].node_ids[incident_index]}: "
                    f"{scores[position].item():.4f}"
                )

        # 3. Evaluate multiple matching trials and select the best valid solution.

        valid_trials = []
        seen_signatures = set()

        for trial in range(4):

            candidate_solution = decode_assignments(
                graph=graph,
                predictions=predictions,
                scenario=scenario,
                solution_id=f"GNN_Comparison_{seed}_Trial_{trial}",
                matching_trial=trial
            )

            # Avoid evaluating duplicate solutions.
            signature = (
                tuple(sorted(
                    (a.vehicle_id, a.incident_id)
                    for a in candidate_solution.vehicle_assignments
                )),
                tuple(sorted(
                    (a.device_id, a.vehicle_id)
                    for a in candidate_solution.device_assignments
                ))
            )

            if signature in seen_signatures:
                continue

            seen_signatures.add(signature)

            candidate_result = evaluate_solution(
                scenario,
                candidate_solution
            )

            objective_value = candidate_result["objective"]["total_objective"]

            print(
                f"[LOOKAHEAD] Scenario {seed} | "
                f"Trial {trial} | "
                f"Valid={candidate_result['valid']} | "
                f"Objective={objective_value:.2f}"
            )

            if (
                candidate_result["valid"]
                and candidate_result["hard_constraints_passed"]
                and candidate_result["demand_matching_passed"]
            ):
                valid_trials.append((
                    objective_value,
                    trial,
                    candidate_solution,
                    candidate_result
                ))

        # Select using the professor's provisional shortage priorities:
        # 1. Maximize incidents receiving at least one non-Radio device.
        # 2. Maximize fulfilled non-Radio device units.
        # 3. Minimize the complete objective.
        if not valid_trials:
            raise RuntimeError(
                f"No valid GNN solution found for scenario {seed}"
            )

        best_objective, best_trial, gnn_solution, gnn_result = min(
            valid_trials,
            key=lambda item: (
                -item[3]["demand"]["incidents_served"],
                -item[3]["demand"]["total_fulfilled"],
                item[0],
                item[1]
            )
        )

        print(
            f"[LOOKAHEAD SELECTED] Scenario {seed} | "
            f"Trial {best_trial} | "
            f"Objective={best_objective:.2f}"
        )

        # Evaluate the CP-SAT reference solution.
        cpsat_result = evaluate_solution(
            scenario,
            reference_solution
        )

        # Detailed assignment comparison
        print("\nCP-SAT VEHICLE ASSIGNMENTS")

        for assignment in reference_solution.vehicle_assignments:
            print(
                assignment.vehicle_id,
                "->",
                assignment.incident_id
            )

        print("\nGNN VEHICLE ASSIGNMENTS")

        for assignment in gnn_solution.vehicle_assignments:
            print(
                assignment.vehicle_id,
                "->",
                assignment.incident_id
            )

        print("\nCP-SAT DEVICE ASSIGNMENTS")

        for assignment in reference_solution.device_assignments:
            print(
                assignment.device_id,
                "->",
                assignment.vehicle_id
            )

        print("\nGNN DEVICE ASSIGNMENTS")

        for assignment in gnn_solution.device_assignments:
            print(
                assignment.device_id,
                "->",
                assignment.vehicle_id
            )

        print("\nVEHICLE DISTANCES - CP-SAT")

        for vehicle, distance in cpsat_result[
            "objective"
        ]["vehicle_distances"].items():
            print(vehicle, ":", round(distance, 2))

        print("\nVEHICLE DISTANCES - GNN")

        for vehicle, distance in gnn_result[
            "objective"
        ]["vehicle_distances"].items():
            print(vehicle, ":", round(distance, 2))

        results.append({
            "scenario": seed,
            "cpsat": cpsat_result,
            "gnn": gnn_result
        })

        # 4. Display comparison.
        print("\nMETRIC COMPARISON")
        print("-" * 65)

        print(
            f"{'Metric':<30}"
            f"{'CP-SAT':>15}"
            f"{'GNN':>15}"
        )

        print("-" * 65)

        rows = [
            (
                "Incidents served",
                f"{cpsat_result['demand']['incidents_served']}/"
                f"{cpsat_result['demand']['total_incidents']}",
                f"{gnn_result['demand']['incidents_served']}/"
                f"{gnn_result['demand']['total_incidents']}"
            ),
            (
                "Coverage (%)",
                f"{cpsat_result['demand']['coverage_percentage']:.2f}",
                f"{gnn_result['demand']['coverage_percentage']:.2f}"
            ),
            (
                "Devices fulfilled",
                f"{cpsat_result['demand']['total_fulfilled']}/"
                f"{cpsat_result['demand']['total_required']}",
                f"{gnn_result['demand']['total_fulfilled']}/"
                f"{gnn_result['demand']['total_required']}"
            ),
            (
                "Fulfilment (%)",
                f"{cpsat_result['demand']['fulfillment_percentage']:.2f}",
                f"{gnn_result['demand']['fulfillment_percentage']:.2f}"
            ),
            (
                "Travel distance",
                f"{cpsat_result['objective']['total_distance']:.2f}",
                f"{gnn_result['objective']['total_distance']:.2f}"
            ),
            (
                "Operating cost",
                f"{cpsat_result['objective']['total_hourly_operating_cost']:.2f}",
                f"{gnn_result['objective']['total_hourly_operating_cost']:.2f}"
            ),
            (
                "Combined objective",
                f"{cpsat_result['objective']['total_objective']:.2f}",
                f"{gnn_result['objective']['total_objective']:.2f}"
            ),
            (
                "Hard constraints",
                str(cpsat_result["hard_constraints_passed"]),
                str(gnn_result["hard_constraints_passed"])
            )
        ]

        for name, cpsat_value, gnn_value in rows:

            print(
                f"{name:<30}"
                f"{cpsat_value:>15}"
                f"{gnn_value:>15}"
            )

        # 5. Calculate objective gap.
        cpsat_objective = cpsat_result[
            "objective"
        ]["total_objective"]

        gnn_objective = gnn_result[
            "objective"
        ]["total_objective"]

        if cpsat_objective > 0:

            gap = (
                (gnn_objective - cpsat_objective)
                / cpsat_objective
            ) * 100

            print("\nGNN objective gap:", f"{gap:.2f}%")

        print(
            "CP-SAT solution valid:",
            cpsat_result["valid"]
        )

        print(
            "GNN solution valid:",
            gnn_result["valid"]
        )

    # 6. Summary across both scenarios.
    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    for result in results:

        seed = result["scenario"]
        cp = result["cpsat"]
        gn = result["gnn"]

        print(f"\nScenario {seed}")

        print(
            "CP-SAT objective:",
            round(cp["objective"]["total_objective"], 2)
        )

        print(
            "GNN objective:",
            round(gn["objective"]["total_objective"], 2)
        )

        print(
            "CP-SAT fulfilled:",
            f"{cp['demand']['total_fulfilled']}/"
            f"{cp['demand']['total_required']}"
        )

        print(
            "GNN fulfilled:",
            f"{gn['demand']['total_fulfilled']}/"
            f"{gn['demand']['total_required']}"
        )

    # 7. Aggregate metrics by dataset split.
    def print_group_summary(group_name, seeds):
        group_results = [
            result for result in results
            if result["scenario"] in seeds
        ]

        comparable_gaps = []
        absolute_gaps = []

        for result in group_results:
            cp = result["cpsat"]
            gn = result["gnn"]

            same_fulfillment_profile = (
                cp["demand"]["fulfilled_by_incident"]
                == gn["demand"]["fulfilled_by_incident"]
            )

            cp_objective = cp["objective"]["total_objective"]
            gn_objective = gn["objective"]["total_objective"]

            if (
                same_fulfillment_profile
                and cp_objective > 0
            ):
                gap = (
                    (gn_objective - cp_objective)
                    / cp_objective
                ) * 100

                comparable_gaps.append(gap)
                absolute_gaps.append(abs(gap))

        count = len(group_results)

        if count == 0:
            print(f"\nNo results found for {group_name}.")
            return

        average = lambda key: sum(
            result["gnn"][key] for result in group_results
        ) / count

        valid_count = sum(
            result["gnn"]["valid"]
            for result in group_results
        )

        print("\n" + "=" * 65)
        print(f"{group_name} AGGREGATE SUMMARY ({count} scenarios)")
        print("=" * 65)

        print(f"Valid GNN solutions: {valid_count}/{count}")
        print(
            "Average incident coverage:",
            f"{average('demand'):.2f}%"
        ) if False else None

        avg_coverage = sum(
            r["gnn"]["demand"]["coverage_percentage"]
            for r in group_results
        ) / count

        avg_fulfillment = sum(
            r["gnn"]["demand"]["fulfillment_percentage"]
            for r in group_results
        ) / count

        avg_distance = sum(
            r["gnn"]["objective"]["total_distance"]
            for r in group_results
        ) / count

        avg_cost = sum(
            r["gnn"]["objective"]["total_hourly_operating_cost"]
            for r in group_results
        ) / count

        print(f"Average incident coverage: {avg_coverage:.2f}%")
        print(f"Average device fulfilment: {avg_fulfillment:.2f}%")
        print(f"Average travel distance: {avg_distance:.2f}")
        print(f"Average operating cost: {avg_cost:.2f}")

        print(
            "Comparable scenarios:",
            f"{len(comparable_gaps)}/{count}"
        )

        if comparable_gaps:
            print(
                "Average objective gap (comparable scenarios):",
                f"{sum(comparable_gaps) / len(comparable_gaps):.2f}%"
            )
            print(
                "Mean absolute objective gap:",
                f"{sum(absolute_gaps) / len(absolute_gaps):.2f}%"
            )

            exact_matches = sum(
                abs(gap) < 0.000001
                for gap in comparable_gaps
            )

            print(
                "Objective matches:",
                f"{exact_matches}/{len(comparable_gaps)}"
            )

    print_group_summary("UNSEEN TEST", EVALUATION_SEEDS)

    print("\nCOMPARISON COMPLETED")


if __name__ == "__main__":
    main()
