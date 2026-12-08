from copy import deepcopy
from collections import defaultdict
from itertools import product

import torch

from src.solution.solution_schema import (
    PlanningSolution,
    DeviceAssignment,
    VehicleAssignment
)
from src.solution.constraint_validator import validate_solution
from src.solution.objective_function import calculate_objective


def build_gnn_lookups(graph, predictions):
    """Build GNN scores and eligibility sets from the input graph."""

    device_ids = graph["device"].node_ids
    vehicle_ids = graph["vehicle"].node_ids
    incident_ids = graph["incident"].node_ids

    device_scores = torch.sigmoid(
        predictions["device_vehicle_logits"]
    ).detach().cpu().reshape(-1)

    vehicle_scores = torch.sigmoid(
        predictions["vehicle_incident_logits"]
    ).detach().cpu().reshape(-1)

    device_edges = graph[
        "device", "can_be_transported_by", "vehicle"
    ].edge_index.detach().cpu()

    vehicle_edges = graph[
        "vehicle", "can_serve", "incident"
    ].edge_index.detach().cpu()

    device_lookup = {}
    device_eligible = set()

    for position in range(device_edges.shape[1]):
        di = int(device_edges[0, position])
        vi = int(device_edges[1, position])

        pair = (device_ids[di], vehicle_ids[vi])
        device_eligible.add(pair)
        device_lookup[pair] = float(device_scores[position])

    vehicle_lookup = {}
    vehicle_eligible = set()

    for position in range(vehicle_edges.shape[1]):
        vi = int(vehicle_edges[0, position])
        ii = int(vehicle_edges[1, position])

        pair = (vehicle_ids[vi], incident_ids[ii])
        vehicle_eligible.add(pair)
        vehicle_lookup[pair] = float(vehicle_scores[position])

    return {
        "device_scores": device_lookup,
        "device_eligible": device_eligible,
        "vehicle_scores": vehicle_lookup,
        "vehicle_eligible": vehicle_eligible
    }


def _solution_signature(solution):
    """Create a stable signature for duplicate detection."""

    vehicles = tuple(sorted(
        (a.vehicle_id, a.incident_id)
        for a in solution.vehicle_assignments
    ))

    devices = tuple(sorted(
        (a.device_id, a.vehicle_id)
        for a in solution.device_assignments
    ))

    return vehicles, devices


def _evaluate_strict(scenario, solution, gnn_scores=None):
    """
    Evaluate a candidate.

    A candidate must pass:
    - All hard constraints.
    - Incident demand matching.

    Ranking:
    1. Maximize incidents served.
    2. Maximize fulfilled non-Radio devices.
    3. Minimize combined objective.
    4. Maximize GNN score only as a final tie-break.
    """

    validation = validate_solution(scenario, solution)

    if not validation["hard_constraints_passed"]:
        return None

    if not validation["checks"]["incident_demand_matching"]["passed"]:
        return None

    coverage = validation["overall_coverage"]

    objective = calculate_objective(
        scenario,
        solution,
        distance_weight=1.0,
        operating_cost_weight=1.0
    )

    gnn_total = 0.0

    if gnn_scores is not None:
        for assignment in solution.device_assignments:
            gnn_total += gnn_scores["device_scores"].get(
                (assignment.device_id, assignment.vehicle_id),
                0.0
            )

        for assignment in solution.vehicle_assignments:
            gnn_total += gnn_scores["vehicle_scores"].get(
                (assignment.vehicle_id, assignment.incident_id),
                0.0
            )

    ranking = (
        coverage["incidents_receiving_devices"],
        coverage["total_fulfilled_excluding_radio"],
        -objective["total_objective"],
        gnn_total
    )

    return {
        "ranking": ranking,
        "incidents_served": coverage["incidents_receiving_devices"],
        "fulfilled_devices": coverage["total_fulfilled_excluding_radio"],
        "total_objective": objective["total_objective"],
        "total_distance": objective["total_distance"],
        "operating_cost": objective["total_hourly_operating_cost"],
        "validation": validation
    }


def optimize_combined_assignments(
    scenario,
    base_solution,
    graph,
    predictions,
    max_passes=10
):
    """
    Bounded joint local search over vehicle and device assignments.

    Operations:
    1. Swap incidents between deployed vehicles.
    2. Relocate a non-Radio device to another deployed vehicle.
    3. Exchange non-Radio devices between deployed vehicles.

    Only currently assigned devices are moved. Mandatory Radios remain
    attached to their original vehicles.

    Every accepted candidate must pass strict validation.
    """

    gnn_scores = build_gnn_lookups(graph, predictions)

    current = deepcopy(base_solution)
    current_eval = _evaluate_strict(scenario, current, gnn_scores)

    if current_eval is None:
        print(
            "[JOINT OPTIMIZER] Initial solution fails strict validation. "
            "Returning the original solution."
        )
        return base_solution

    devices = {
        item["device_id"]: item
        for item in scenario["devices"]
    }

    incidents = {
        item["incident_id"]: item
        for item in scenario["incidents"]
    }

    accepted_moves = 0

    for pass_number in range(1, max_passes + 1):

        best_solution = current
        best_eval = current_eval
        best_description = None
        seen = {_solution_signature(current)}

        def consider(candidate, description):
            nonlocal best_solution, best_eval, best_description

            signature = _solution_signature(candidate)

            if signature in seen:
                return

            seen.add(signature)

            evaluation = _evaluate_strict(
                scenario, candidate, gnn_scores
            )

            if evaluation is None:
                return

            if evaluation["ranking"] > best_eval["ranking"]:
                best_solution = candidate
                best_eval = evaluation
                best_description = description

        # --------------------------------------------------
        # MOVE 1: PAIRWISE VEHICLE-INCIDENT SWAPS
        # --------------------------------------------------

        vehicle_assignments = list(current.vehicle_assignments)

        for i in range(len(vehicle_assignments)):
            for j in range(i + 1, len(vehicle_assignments)):

                first = vehicle_assignments[i]
                second = vehicle_assignments[j]

                if first.incident_id == second.incident_id:
                    continue

                # Both new vehicle-incident combinations must
                # be present in the GNN eligibility graph.
                if (
                    (first.vehicle_id, second.incident_id)
                    not in gnn_scores["vehicle_eligible"]
                    or
                    (second.vehicle_id, first.incident_id)
                    not in gnn_scores["vehicle_eligible"]
                ):
                    continue

                candidate = deepcopy(current)

                by_vehicle = {
                    a.vehicle_id: a
                    for a in candidate.vehicle_assignments
                }

                by_vehicle[first.vehicle_id].incident_id = (
                    second.incident_id
                )
                by_vehicle[second.vehicle_id].incident_id = (
                    first.incident_id
                )

                consider(
                    candidate,
                    f"VEHICLE SWAP: {first.vehicle_id} / "
                    f"{second.vehicle_id}"
                )

        # --------------------------------------------------
        # MOVE 2: RELOCATE A NON-RADIO DEVICE
        # --------------------------------------------------

        vehicle_incident = {
            a.vehicle_id: a.incident_id
            for a in current.vehicle_assignments
        }

        device_assignments = list(current.device_assignments)

        for assignment in device_assignments:

            device = devices[assignment.device_id]

            if device["device_type"].lower() == "radio":
                continue

            source_vehicle = assignment.vehicle_id

            for target_vehicle, target_incident in vehicle_incident.items():

                if target_vehicle == source_vehicle:
                    continue

                device_type = device["device_type"]

                required = incidents[target_incident].get(
                    "required_devices", {}
                )

                if required.get(device_type, 0) <= 0:
                    continue

                if (
                    assignment.device_id,
                    target_vehicle
                ) not in gnn_scores["device_eligible"]:
                    continue

                candidate = deepcopy(current)

                for item in candidate.device_assignments:
                    if (
                        item.device_id == assignment.device_id
                        and item.vehicle_id == source_vehicle
                    ):
                        item.vehicle_id = target_vehicle
                        break

                consider(
                    candidate,
                    f"DEVICE RELOCATION: {assignment.device_id} "
                    f"{source_vehicle} -> {target_vehicle}"
                )

        # --------------------------------------------------
        # MOVE 3: EXCHANGE NON-RADIO DEVICES
        # --------------------------------------------------

        for i in range(len(device_assignments)):
            first = device_assignments[i]
            first_device = devices[first.device_id]

            if first_device["device_type"].lower() == "radio":
                continue

            for j in range(i + 1, len(device_assignments)):
                second = device_assignments[j]
                second_device = devices[second.device_id]

                if second_device["device_type"].lower() == "radio":
                    continue

                if first.vehicle_id == second.vehicle_id:
                    continue

                first_incident = vehicle_incident[first.vehicle_id]
                second_incident = vehicle_incident[second.vehicle_id]

                first_type = first_device["device_type"]
                second_type = second_device["device_type"]

                if (
                    incidents[first_incident]["required_devices"].get(
                        second_type, 0
                    ) <= 0
                    or
                    incidents[second_incident]["required_devices"].get(
                        first_type, 0
                    ) <= 0
                ):
                    continue

                if (
                    (first.device_id, second.vehicle_id)
                    not in gnn_scores["device_eligible"]
                    or
                    (second.device_id, first.vehicle_id)
                    not in gnn_scores["device_eligible"]
                ):
                    continue

                candidate = deepcopy(current)

                by_device = {
                    a.device_id: a
                    for a in candidate.device_assignments
                }

                by_device[first.device_id].vehicle_id = second.vehicle_id
                by_device[second.device_id].vehicle_id = first.vehicle_id

                consider(
                    candidate,
                    f"DEVICE EXCHANGE: {first.device_id} / "
                    f"{second.device_id}"
                )

        # --------------------------------------------------
        # MOVE 4: COMBINED VEHICLE SWAP + DEVICE REDISTRIBUTION
        # --------------------------------------------------

        vehicle_assignments = list(current.vehicle_assignments)

        for i in range(len(vehicle_assignments)):
            for j in range(i + 1, len(vehicle_assignments)):

                first = vehicle_assignments[i]
                second = vehicle_assignments[j]

                if first.incident_id == second.incident_id:
                    continue

                vehicle_a = first.vehicle_id
                vehicle_b = second.vehicle_id

                if (
                    (vehicle_a, second.incident_id)
                    not in gnn_scores["vehicle_eligible"]
                    or
                    (vehicle_b, first.incident_id)
                    not in gnn_scores["vehicle_eligible"]
                ):
                    continue

                # Collect non-Radio devices assigned to either vehicle.
                movable_devices = [
                    assignment
                    for assignment in current.device_assignments
                    if (
                        assignment.vehicle_id in (vehicle_a, vehicle_b)
                        and devices[assignment.device_id][
                            "device_type"
                        ].lower() != "radio"
                    )
                ]

                # Bound the number of combinations per vehicle pair.
                if len(movable_devices) > 8:
                    continue

                # Try every eligible distribution of these devices
                # between the two vehicles after swapping incidents.
                for choices in product(
                    (0, 1), repeat=len(movable_devices)
                ):

                    candidate = deepcopy(current)

                    candidate_by_vehicle = {
                        a.vehicle_id: a
                        for a in candidate.vehicle_assignments
                    }

                    candidate_by_vehicle[vehicle_a].incident_id = (
                        second.incident_id
                    )
                    candidate_by_vehicle[vehicle_b].incident_id = (
                        first.incident_id
                    )

                    candidate_by_device = {
                        a.device_id: a
                        for a in candidate.device_assignments
                    }

                    eligible_distribution = True

                    for assignment, choice in zip(
                        movable_devices, choices
                    ):
                        target_vehicle = (
                            vehicle_b if choice == 1 else vehicle_a
                        )

                        if (
                            assignment.device_id,
                            target_vehicle
                        ) not in gnn_scores["device_eligible"]:
                            eligible_distribution = False
                            break

                        candidate_by_device[
                            assignment.device_id
                        ].vehicle_id = target_vehicle

                    if not eligible_distribution:
                        continue

                    consider(
                        candidate,
                        f"COMBINED SWAP: {vehicle_a} / {vehicle_b} "
                        f"+ redistribution of "
                        f"{len(movable_devices)} devices"
                    )

        if best_solution is current:
            print(
                f"[JOINT OPTIMIZER] No improving move in pass "
                f"{pass_number}."
            )
            break

        current = best_solution
        current_eval = best_eval
        accepted_moves += 1

        print(
            f"[JOINT OPTIMIZER] Pass {pass_number} | "
            f"Move={best_description} | "
            f"Incidents={current_eval['incidents_served']} | "
            f"Devices={current_eval['fulfilled_devices']} | "
            f"Objective={current_eval['total_objective']:.2f}"
        )

    print(
        f"[JOINT OPTIMIZER SUMMARY] Accepted moves={accepted_moves} | "
        f"Incidents={current_eval['incidents_served']} | "
        f"Devices={current_eval['fulfilled_devices']} | "
        f"Objective={current_eval['total_objective']:.2f}"
    )

    return current
