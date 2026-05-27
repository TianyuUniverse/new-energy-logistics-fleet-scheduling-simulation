from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from simulation.models import Task, Vehicle
    from simulation.road_network import RoadNetwork


class DispatchStrategy(ABC):
    name: str

    @abstractmethod
    def choose_task(
        self,
        vehicle: "Vehicle",
        tasks: Sequence["Task"],
        road_network: "RoadNetwork",
        current_time: int,
    ) -> "Task | None":
        raise NotImplementedError

    def assign_tasks(
        self,
        vehicles: Sequence["Vehicle"],
        tasks: Sequence["Task"],
        road_network: "RoadNetwork",
        current_time: int,
    ) -> dict[int, int]:
        assignments: dict[int, int] = {}
        used_tasks: set[int] = set()
        for vehicle in vehicles:
            available = [task for task in tasks if task.id not in used_tasks]
            task = self.choose_task(vehicle, available, road_network, current_time)
            if task is not None:
                assignments[vehicle.id] = task.id
                used_tasks.add(task.id)
        return assignments
