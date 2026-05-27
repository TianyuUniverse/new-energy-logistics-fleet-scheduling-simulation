from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional


@dataclass(frozen=True)
class SimulationConfig:
    name: str
    node_count: int
    vehicle_count: int
    station_count: int
    task_count: int
    horizon: int
    seed: int
    max_weight: float
    battery_capacity: float
    load_capacity: float
    charge_ports: int
    charge_rate: float
    energy_per_distance: float = 1.0


@dataclass
class Task:
    id: int
    created_at: int
    node: int
    weight: float
    deadline: int
    status: str = "future"
    assigned_vehicle_id: Optional[int] = None
    completed_at: Optional[int] = None
    route_distance: float = 0.0
    reward: float = 0.0

    def is_available(self, time: int) -> bool:
        return self.status == "pending" and self.created_at <= time


@dataclass
class Vehicle:
    id: int
    current_node: int
    battery_capacity: float
    load_capacity: float
    battery: float
    status: str = "idle"
    route: list[int] = field(default_factory=list)
    destination_kind: Optional[str] = None
    assigned_task_id: Optional[int] = None
    assigned_station_id: Optional[int] = None
    total_distance: float = 0.0
    total_reward: float = 0.0
    completed_tasks: int = 0
    charge_wait_time: int = 0
    path_history: list[int] = field(default_factory=list)
    current_trip_distance: float = 0.0
    emergency_events: int = 0

    def can_carry(self, task: Task) -> bool:
        return task.weight <= self.load_capacity

    def set_route(
        self,
        path: list[int],
        destination_kind: str,
        task_id: Optional[int] = None,
        station_id: Optional[int] = None,
    ) -> None:
        self.route = path[1:]
        self.destination_kind = destination_kind
        self.assigned_task_id = task_id
        self.assigned_station_id = station_id
        self.status = "traveling"
        self.current_trip_distance = 0.0

    def clear_assignment(self) -> None:
        self.route.clear()
        self.destination_kind = None
        self.assigned_task_id = None
        self.assigned_station_id = None
        self.current_trip_distance = 0.0
        self.status = "idle"


@dataclass
class ChargingStation:
    id: int
    node: int
    ports: int
    charge_rate: float
    queue: Deque[int] = field(default_factory=deque)
    active: set[int] = field(default_factory=set)
    total_wait_time: int = 0
    served_count: int = 0
    load_history: list[float] = field(default_factory=list)

    def enqueue(self, vehicle_id: int) -> None:
        if vehicle_id not in self.queue and vehicle_id not in self.active:
            self.queue.append(vehicle_id)

    def load_pressure(self) -> float:
        return len(self.queue) + len(self.active) / max(1, self.ports)

    def record_load(self) -> None:
        self.load_history.append(self.load_pressure())
