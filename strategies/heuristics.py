from __future__ import annotations

from typing import Sequence

from simulation.models import Task, Vehicle
from simulation.road_network import RoadNetwork

from .base import DispatchStrategy


class NearestTaskStrategy(DispatchStrategy):
    name = "最近任务优先"

    def choose_task(
        self,
        vehicle: Vehicle,
        tasks: Sequence[Task],
        road_network: RoadNetwork,
        current_time: int,
    ) -> Task | None:
        candidates = _available_tasks(vehicle, tasks, current_time)
        if not candidates:
            return None
        return min(candidates, key=lambda task: road_network.distance(vehicle.current_node, task.node))


class MaxRewardStrategy(DispatchStrategy):
    name = "最大收益优先"

    def choose_task(
        self,
        vehicle: Vehicle,
        tasks: Sequence[Task],
        road_network: RoadNetwork,
        current_time: int,
    ) -> Task | None:
        candidates = _available_tasks(vehicle, tasks, current_time)
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda task: _estimated_reward(vehicle, task, road_network, current_time),
        )


class CompositeScoreStrategy(DispatchStrategy):
    name = "综合评分策略"

    def choose_task(
        self,
        vehicle: Vehicle,
        tasks: Sequence[Task],
        road_network: RoadNetwork,
        current_time: int,
    ) -> Task | None:
        candidates = _available_tasks(vehicle, tasks, current_time)
        if not candidates:
            return None

        def score(task: Task) -> float:
            distance = road_network.distance(vehicle.current_node, task.node)
            urgency = max(1, task.deadline - current_time)
            reward = _estimated_reward(vehicle, task, road_network, current_time)
            energy_risk = max(0.0, distance - vehicle.battery) * 2.5
            return reward + 60.0 / urgency - distance * 0.8 - energy_risk

        return max(candidates, key=score)


def _available_tasks(vehicle: Vehicle, tasks: Sequence[Task], current_time: int) -> list[Task]:
    return [
        task
        for task in tasks
        if task.is_available(current_time) and vehicle.can_carry(task)
    ]


def _estimated_reward(
    vehicle: Vehicle,
    task: Task,
    road_network: RoadNetwork,
    current_time: int,
) -> float:
    distance = road_network.distance(vehicle.current_node, task.node)
    eta = current_time + max(1, round(distance / 12.0))
    time_cost = max(0, eta - task.created_at)
    late_penalty = max(0, eta - task.deadline) * 12.0
    return 140.0 + task.weight * 4.0 - distance * 1.1 - time_cost * 2.0 - late_penalty


available_tasks = _available_tasks
estimated_reward = _estimated_reward
