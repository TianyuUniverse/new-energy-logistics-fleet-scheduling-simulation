from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Sequence

from simulation.models import ChargingStation, Task, Vehicle
from simulation.road_network import RoadNetwork

from .base import DispatchStrategy
from .heuristics import CompositeScoreStrategy, MaxRewardStrategy, NearestTaskStrategy, available_tasks, estimated_reward


DEFAULT_Q_TABLE: dict[str, dict[str, float]] = {
    "normal": {"nearest": 2.0, "max_reward": 1.3, "composite": 1.7},
    "urgent": {"nearest": 1.0, "max_reward": 1.5, "composite": 2.4},
    "crowded": {"nearest": 2.2, "max_reward": 1.2, "composite": 1.8},
    "low_battery": {"nearest": 1.5, "max_reward": 0.8, "composite": 2.1},
}

DEFAULT_ANNEALING_WEIGHTS = {
    "reward": 1.0,
    "distance": 0.8,
    "urgency": 55.0,
    "energy_risk": 2.8,
}


class QLearningHyperHeuristicStrategy(DispatchStrategy):
    name = "强化学习超启发式策略"

    def __init__(self, q_table_path: str | Path = "reports/q_table.json") -> None:
        self.actions: dict[str, DispatchStrategy] = {
            "nearest": NearestTaskStrategy(),
            "max_reward": MaxRewardStrategy(),
            "composite": CompositeScoreStrategy(),
        }
        self.q_table = _load_json_table(q_table_path, DEFAULT_Q_TABLE)

    def choose_task(
        self,
        vehicle: Vehicle,
        tasks: Sequence[Task],
        road_network: RoadNetwork,
        current_time: int,
    ) -> Task | None:
        state = self._state_key(vehicle, tasks, current_time)
        action_scores = self.q_table.get(state, self.q_table["normal"])
        action = max(action_scores, key=action_scores.get)
        return self.actions[action].choose_task(vehicle, tasks, road_network, current_time)

    def _state_key(self, vehicle: Vehicle, tasks: Sequence[Task], current_time: int) -> str:
        pending = [task for task in tasks if task.is_available(current_time) and vehicle.can_carry(task)]
        if vehicle.battery / max(1.0, vehicle.battery_capacity) < 0.35:
            return "low_battery"
        if len(pending) >= 8:
            return "crowded"
        urgent = [task for task in pending if task.deadline - current_time <= 15]
        if pending and len(urgent) / len(pending) >= 0.35:
            return "urgent"
        return "normal"


class SimulatedAnnealingWeightStrategy(DispatchStrategy):
    name = "模拟退火权重策略"

    def __init__(self, weights_path: str | Path = "reports/annealing_weights.json") -> None:
        self.weights = _load_json_flat(weights_path, DEFAULT_ANNEALING_WEIGHTS)

    def choose_task(
        self,
        vehicle: Vehicle,
        tasks: Sequence[Task],
        road_network: RoadNetwork,
        current_time: int,
    ) -> Task | None:
        candidates = available_tasks(vehicle, tasks, current_time)
        if not candidates:
            return None

        def score(task: Task) -> float:
            distance = road_network.distance(vehicle.current_node, task.node)
            urgency = 1.0 / max(1, task.deadline - current_time)
            reward = estimated_reward(vehicle, task, road_network, current_time)
            energy_risk = max(0.0, distance - vehicle.battery)
            return (
                self.weights["reward"] * reward
                - self.weights["distance"] * distance
                + self.weights["urgency"] * urgency
                - self.weights["energy_risk"] * energy_risk
            )

        return max(candidates, key=score)


class MultiAgentAuctionStrategy(DispatchStrategy):
    name = "多智能体竞价策略"

    def choose_task(
        self,
        vehicle: Vehicle,
        tasks: Sequence[Task],
        road_network: RoadNetwork,
        current_time: int,
    ) -> Task | None:
        candidates = available_tasks(vehicle, tasks, current_time)
        if not candidates:
            return None
        return max(candidates, key=lambda task: self._bid(vehicle, task, road_network, current_time))

    def assign_tasks(
        self,
        vehicles: Sequence[Vehicle],
        tasks: Sequence[Task],
        road_network: RoadNetwork,
        current_time: int,
    ) -> dict[int, int]:
        bids: list[tuple[float, int, int]] = []
        for vehicle in vehicles:
            for task in available_tasks(vehicle, tasks, current_time):
                bids.append((self._bid(vehicle, task, road_network, current_time), vehicle.id, task.id))
        bids.sort(reverse=True)

        assigned_vehicles: set[int] = set()
        assigned_tasks: set[int] = set()
        assignments: dict[int, int] = {}
        for bid, vehicle_id, task_id in bids:
            if bid <= -10_000:
                continue
            if vehicle_id in assigned_vehicles or task_id in assigned_tasks:
                continue
            assignments[vehicle_id] = task_id
            assigned_vehicles.add(vehicle_id)
            assigned_tasks.add(task_id)
        return assignments

    def _bid(
        self,
        vehicle: Vehicle,
        task: Task,
        road_network: RoadNetwork,
        current_time: int,
    ) -> float:
        distance = road_network.distance(vehicle.current_node, task.node)
        home_distance = road_network.distance(task.node, road_network.warehouse_node)
        required = distance + home_distance
        if required > vehicle.battery:
            return -10_000 + vehicle.battery - required
        reward = estimated_reward(vehicle, task, road_network, current_time)
        load_fit = 1.0 - abs(vehicle.load_capacity - task.weight) / max(1.0, vehicle.load_capacity)
        urgency = 30.0 / max(1, task.deadline - current_time)
        return reward - distance * 0.7 + load_fit * 20.0 + urgency


def train_q_table(
    scenarios: Sequence[str],
    episodes: int,
    output_path: Path,
) -> dict[str, dict[str, float]]:
    from simulation.scenarios import create_scheduler

    actions = ["nearest", "max_reward", "composite"]
    q_table = {state: values.copy() for state, values in DEFAULT_Q_TABLE.items()}
    rng = random.Random(2026)
    alpha = 0.35
    epsilon = 0.25

    for episode in range(episodes):
        scenario_name = scenarios[episode % len(scenarios)]
        for state in list(q_table):
            action = rng.choice(actions) if rng.random() < epsilon else max(q_table[state], key=q_table[state].get)
            strategy_name = {
                "nearest": "最近任务优先",
                "max_reward": "最大收益优先",
                "composite": "综合评分策略",
            }[action]
            scheduler = create_scheduler(scenario_name, strategy_name)
            metrics = scheduler.run_until_finished()
            reward = float(metrics["score"]) / max(1.0, float(metrics["distance"]) / 100.0)
            q_table[state][action] = (1 - alpha) * q_table[state][action] + alpha * reward / 100.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(q_table, ensure_ascii=False, indent=2), encoding="utf-8")
    return q_table


def optimize_annealing_weights(
    scenario_name: str,
    iterations: int,
    output_path: Path,
) -> dict[str, float]:
    from simulation.scenarios import create_scheduler

    rng = random.Random(2027)
    current = DEFAULT_ANNEALING_WEIGHTS.copy()
    current_score = _evaluate_weights(scenario_name, current)
    best = current.copy()
    best_score = current_score
    temperature = 80.0

    for _ in range(iterations):
        candidate = current.copy()
        key = rng.choice(list(candidate))
        candidate[key] = max(0.05, candidate[key] * rng.uniform(0.7, 1.3))
        candidate_score = _evaluate_weights(scenario_name, candidate)
        delta = candidate_score - current_score
        if delta > 0 or rng.random() < math.exp(delta / max(1.0, temperature)):
            current = candidate
            current_score = candidate_score
            if candidate_score > best_score:
                best = candidate.copy()
                best_score = candidate_score
        temperature *= 0.94

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: round(value, 4) for key, value in best.items()}
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _evaluate_weights(scenario_name: str, weights: dict[str, float]) -> float:
    from simulation.scenarios import create_scheduler

    scheduler = create_scheduler(
        scenario_name,
        strategy=SimulatedAnnealingWeightStrategy.__new__(SimulatedAnnealingWeightStrategy),
    )
    scheduler.strategy.name = "模拟退火权重策略"
    scheduler.strategy.weights = weights
    metrics = scheduler.run_until_finished()
    return float(metrics["score"]) - float(metrics["avg_charge_wait"]) * 15.0


def _load_json_table(path: str | Path, default: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {state: values.copy() for state, values in default.items()}
    return {
        state: {action: float(value) for action, value in values.items()}
        for state, values in data.items()
        if isinstance(values, dict)
    } or {state: values.copy() for state, values in default.items()}


def _load_json_flat(path: str | Path, default: dict[str, float]) -> dict[str, float]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default.copy()
    merged = default.copy()
    for key, value in data.items():
        if key in merged:
            merged[key] = float(value)
    return merged
