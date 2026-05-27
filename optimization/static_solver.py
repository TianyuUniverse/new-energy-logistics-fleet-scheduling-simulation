from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from typing import Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from simulation.models import SimulationConfig, Task
from simulation.road_network import RoadNetwork


@dataclass
class StaticOptimizationResult:
    solver_name: str
    status: str
    objective_value: float
    score: float
    completed: int
    expired: int
    total_distance: float
    routes: dict[int, list[int]]
    route_task_ids: dict[int, list[int]]
    task_assignments: dict[int, int]


def solve_static_optimal(
    config: SimulationConfig,
    road_network: RoadNetwork,
    tasks: list[Task],
    vehicle_count: int | None = None,
    time_limit_seconds: int = 60,
) -> StaticOptimizationResult:
    solver_name = detect_solver_name()
    if not tasks:
        return StaticOptimizationResult(
            solver_name=solver_name,
            status="empty",
            objective_value=0.0,
            score=0.0,
            completed=0,
            expired=0,
            total_distance=0.0,
            routes={},
            route_task_ids={},
            task_assignments={},
        )

    vehicle_count = vehicle_count or config.vehicle_count
    n = len(tasks)
    nodes = [road_network.warehouse_node] + [task.node for task in tasks]
    distances = _distance_matrix(road_network, nodes)
    travel_times = np.maximum(1.0, np.rint(distances / 12.0))
    travel_times[distances == 0] = 0.0
    max_time = max(config.horizon * 2, int(np.ceil(travel_times.max() * (n + 1))) + 1)
    big_m = max_time + int(np.ceil(travel_times.max())) + 50

    index: dict[tuple, int] = {}
    costs: list[float] = []
    integrality: list[int] = []
    lower: list[float] = []
    upper: list[float] = []

    def add_var(key: tuple, cost: float, integer: bool, lo: float, hi: float) -> int:
        index[key] = len(costs)
        costs.append(cost)
        integrality.append(1 if integer else 0)
        lower.append(lo)
        upper.append(hi)
        return index[key]

    for v in range(vehicle_count):
        for i in range(n + 1):
            for j in range(n + 1):
                if i != j:
                    distance_cost = 0.0 if j == 0 else distances[i, j] * 1.2
                    add_var(("x", v, i, j), distance_cost, True, 0.0, 1.0)
        for k, task in enumerate(tasks, start=1):
            service_value = 150.0 + task.weight * 4.0 + 80.0
            add_var(("y", v, k), -service_value, True, 0.0, 1.0)
            add_var(("arrival", v, k), 2.5, False, 0.0, float(max_time))
            add_var(("order", v, k), 0.0, False, 0.0, float(n))
            add_var(("late", v, k), 8.0, False, 0.0, float(max_time))

    row_specs: list[tuple[dict[int, float], float, float]] = []

    def add_constraint(coeffs: dict[int, float], lb: float, ub: float) -> None:
        row_specs.append((coeffs, lb, ub))

    for task_index in range(1, n + 1):
        add_constraint(
            {index[("y", v, task_index)]: 1.0 for v in range(vehicle_count)},
            0.0,
            1.0,
        )

    for v in range(vehicle_count):
        depot_out = {index[("x", v, 0, j)]: 1.0 for j in range(1, n + 1)}
        depot_in = {index[("x", v, i, 0)]: 1.0 for i in range(1, n + 1)}
        add_constraint(depot_out, 0.0, 1.0)
        add_constraint(depot_in, 0.0, 1.0)
        add_constraint(_merge_coeffs(depot_out, depot_in, -1.0), 0.0, 0.0)

        planned_recharge_budget = config.battery_capacity * (1 + config.station_count)
        add_constraint(
            {
                index[("x", v, i, j)]: distances[i, j] * config.energy_per_distance
                for i in range(n + 1)
                for j in range(n + 1)
                if i != j
            },
            0.0,
            planned_recharge_budget,
        )

        for k in range(1, n + 1):
            incoming = {
                index[("x", v, i, k)]: 1.0
                for i in range(n + 1)
                if i != k
            }
            outgoing = {
                index[("x", v, k, j)]: 1.0
                for j in range(n + 1)
                if j != k
            }
            add_constraint(_merge_coeffs(incoming, {index[("y", v, k)]: -1.0}), 0.0, 0.0)
            add_constraint(_merge_coeffs(outgoing, {index[("y", v, k)]: -1.0}), 0.0, 0.0)
            add_constraint(
                {index[("order", v, k)]: 1.0, index[("y", v, k)]: -1.0},
                0.0,
                np.inf,
            )
            add_constraint(
                {index[("order", v, k)]: 1.0, index[("y", v, k)]: -float(n)},
                -np.inf,
                0.0,
            )
            add_constraint(
                {index[("arrival", v, k)]: 1.0, index[("y", v, k)]: -float(max_time)},
                -np.inf,
                0.0,
            )
            add_constraint(
                {index[("arrival", v, k)]: 1.0, index[("y", v, k)]: -float(tasks[k - 1].created_at)},
                0.0,
                np.inf,
            )
            add_constraint(
                {
                    index[("late", v, k)]: 1.0,
                    index[("arrival", v, k)]: -1.0,
                    index[("y", v, k)]: float(tasks[k - 1].deadline),
                },
                0.0,
                np.inf,
            )
            add_constraint(
                {
                    index[("arrival", v, k)]: 1.0,
                    index[("x", v, 0, k)]: -float(big_m),
                },
                travel_times[0, k] - float(big_m),
                np.inf,
            )

        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if i == j:
                    continue
                add_constraint(
                    {
                        index[("order", v, i)]: 1.0,
                        index[("order", v, j)]: -1.0,
                        index[("x", v, i, j)]: float(n),
                    },
                    -np.inf,
                    float(n - 1),
                )
                add_constraint(
                    {
                        index[("arrival", v, j)]: 1.0,
                        index[("arrival", v, i)]: -1.0,
                        index[("x", v, i, j)]: -float(big_m),
                    },
                    travel_times[i, j] - float(big_m),
                    np.inf,
                )

        for k, task in enumerate(tasks, start=1):
            if task.weight > config.load_capacity:
                add_constraint({index[("y", v, k)]: 1.0}, 0.0, 0.0)

    constraints = _build_constraints(row_specs, len(costs))
    result = milp(
        c=np.array(costs, dtype=float),
        integrality=np.array(integrality, dtype=int),
        bounds=Bounds(np.array(lower, dtype=float), np.array(upper, dtype=float)),
        constraints=constraints,
        options={"time_limit": time_limit_seconds, "mip_rel_gap": 0.0},
    )

    solution = result.x if result.x is not None else np.zeros(len(costs))
    routes, route_task_ids, task_assignments = _extract_routes(
        solution,
        index,
        vehicle_count,
        n,
        tasks,
    )
    total_distance = _route_distance(routes.values(), distances)
    completed = len(task_assignments)
    expired = n - completed
    score = _static_score(solution, index, tasks, vehicle_count, distances, completed, expired)
    status = "optimal" if result.success else f"status_{result.status}"

    return StaticOptimizationResult(
        solver_name=solver_name,
        status=status,
        objective_value=float(result.fun) if result.fun is not None else 0.0,
        score=round(score, 2),
        completed=completed,
        expired=expired,
        total_distance=round(total_distance, 2),
        routes=routes,
        route_task_ids=route_task_ids,
        task_assignments=task_assignments,
    )


def detect_solver_name() -> str:
    return "SciPy HiGHS MILP"


def _distance_matrix(road_network: RoadNetwork, nodes: list[int]) -> np.ndarray:
    n = len(nodes)
    distances = np.zeros((n, n), dtype=float)
    for i, source in enumerate(nodes):
        for j, target in enumerate(nodes):
            if i != j:
                distances[i, j] = road_network.distance(source, target)
    return distances


def _merge_coeffs(a: dict[int, float], b: dict[int, float], b_scale: float = 1.0) -> dict[int, float]:
    merged = a.copy()
    for key, value in b.items():
        merged[key] = merged.get(key, 0.0) + value * b_scale
    return merged


def _build_constraints(row_specs: list[tuple[dict[int, float], float, float]], var_count: int) -> LinearConstraint:
    matrix = lil_matrix((len(row_specs), var_count), dtype=float)
    lower: list[float] = []
    upper: list[float] = []
    for row, (coeffs, lb, ub) in enumerate(row_specs):
        for col, value in coeffs.items():
            if value:
                matrix[row, col] = value
        lower.append(lb)
        upper.append(ub)
    return LinearConstraint(matrix.tocsr(), np.array(lower, dtype=float), np.array(upper, dtype=float))


def _extract_routes(
    solution: np.ndarray,
    index: dict[tuple, int],
    vehicle_count: int,
    task_count: int,
    tasks: list[Task],
) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[int, int]]:
    routes: dict[int, list[int]] = {}
    route_task_ids: dict[int, list[int]] = {}
    assignments: dict[int, int] = {}
    for v in range(vehicle_count):
        route = [0]
        current = 0
        seen: set[int] = set()
        while True:
            next_nodes = [
                j
                for j in range(task_count + 1)
                if j != current and solution[index[("x", v, current, j)]] > 0.5
            ]
            if not next_nodes:
                break
            next_node = next_nodes[0]
            route.append(next_node)
            if next_node == 0 or next_node in seen:
                break
            seen.add(next_node)
            current = next_node
        if len(route) > 1 and route[-1] != 0:
            route.append(0)
        task_ids = [tasks[node - 1].id for node in route if node != 0]
        for task_id in task_ids:
            assignments[task_id] = v
        routes[v] = route
        route_task_ids[v] = task_ids
    return routes, route_task_ids, assignments


def _route_distance(routes: Iterable[list[int]], distances: np.ndarray) -> float:
    total = 0.0
    for route in routes:
        total += sum(distances[i, j] for i, j in zip(route, route[1:]))
    return float(total)


def _static_score(
    solution: np.ndarray,
    index: dict[tuple, int],
    tasks: list[Task],
    vehicle_count: int,
    distances: np.ndarray,
    completed: int,
    expired: int,
) -> float:
    total = -expired * 80.0
    for v in range(vehicle_count):
        for k, task in enumerate(tasks, start=1):
            y = solution[index[("y", v, k)]]
            if y > 0.5:
                arrival = solution[index[("arrival", v, k)]]
                late = max(0.0, arrival - task.deadline)
                inbound_distance = sum(
                    distances[i, k] * solution[index[("x", v, i, k)]]
                    for i in range(len(tasks) + 1)
                    if i != k
                )
                if late > 0:
                    total += -60.0 - late * 8.0 - inbound_distance * 0.5
                else:
                    total += max(
                        10.0,
                        150.0
                        + task.weight * 4.0
                        - (arrival - task.created_at) * 2.5
                        - inbound_distance * 1.2,
                    )
    return total
