from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Iterable

from strategies.base import DispatchStrategy

from .models import ChargingStation, SimulationConfig, Task, Vehicle
from .road_network import RoadNetwork


class Scheduler:
    def __init__(
        self,
        config: SimulationConfig,
        road_network: RoadNetwork,
        vehicles: list[Vehicle],
        stations: list[ChargingStation],
        tasks: list[Task],
        strategy: DispatchStrategy,
    ) -> None:
        self.config = config
        self.road_network = road_network
        self.vehicles = vehicles
        self.stations = stations
        self.tasks = tasks
        self.strategy = strategy
        self.time = 0
        self.total_score = 0.0
        self.expired_penalty = 0.0
        self.event_log: list[str] = []

    def step(self) -> None:
        if self.is_finished():
            return
        self._release_tasks()
        self._expire_tasks()
        self._update_charging_stations()
        self._move_vehicles()
        self._assign_idle_vehicles()
        self._record_station_load()
        self.time += 1

    def run_until_finished(self, max_steps: int | None = None) -> dict[str, float]:
        limit = max_steps or self.config.horizon * 3
        while not self.is_finished() and self.time < limit:
            self.step()
        return self.metrics()

    def is_finished(self) -> bool:
        terminal = {"completed", "expired"}
        all_tasks_done = all(task.status in terminal for task in self.tasks)
        all_vehicles_idle = all(vehicle.status == "idle" for vehicle in self.vehicles)
        return self.time >= self.config.horizon and all_tasks_done and all_vehicles_idle

    def metrics(self) -> dict[str, float]:
        completed = [task for task in self.tasks if task.status == "completed"]
        expired = [task for task in self.tasks if task.status == "expired"]
        total_wait = sum(vehicle.charge_wait_time for vehicle in self.vehicles)
        total_served = sum(station.served_count for station in self.stations)
        avg_station_load = _mean(
            load for station in self.stations for load in station.load_history
        )
        avg_completion_time = _mean(
            task.completed_at - task.created_at
            for task in completed
            if task.completed_at is not None
        )
        return {
            "time": float(self.time),
            "score": round(self.total_score, 2),
            "completed": float(len(completed)),
            "expired": float(len(expired)),
            "completion_rate": round(len(completed) / max(1, len(self.tasks)), 4),
            "avg_completion_time": round(avg_completion_time, 2),
            "charge_wait_time": float(total_wait),
            "avg_charge_wait": round(total_wait / max(1, total_served), 2),
            "avg_station_load": round(avg_station_load, 2),
            "distance": round(sum(vehicle.total_distance for vehicle in self.vehicles), 2),
            "emergency_events": float(sum(vehicle.emergency_events for vehicle in self.vehicles)),
        }

    def export_task_log(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "task_id",
                    "created_at",
                    "node",
                    "weight",
                    "deadline",
                    "status",
                    "vehicle_id",
                    "completed_at",
                    "route_distance",
                    "reward",
                ]
            )
            for task in self.tasks:
                writer.writerow(
                    [
                        task.id,
                        task.created_at,
                        task.node,
                        task.weight,
                        task.deadline,
                        task.status,
                        task.assigned_vehicle_id,
                        task.completed_at,
                        round(task.route_distance, 2),
                        round(task.reward, 2),
                    ]
                )

    def _release_tasks(self) -> None:
        for task in self.tasks:
            if task.status == "future" and task.created_at <= self.time:
                task.status = "pending"

    def _expire_tasks(self) -> None:
        for task in self.tasks:
            if task.status == "pending" and self.time > task.deadline:
                task.status = "expired"
                task.reward = -80.0
                self.expired_penalty += task.reward
                self.total_score += task.reward
                self.event_log.append(f"t={self.time}: task {task.id} expired")

    def _update_charging_stations(self) -> None:
        station_by_id = {station.id: station for station in self.stations}
        vehicle_by_id = {vehicle.id: vehicle for vehicle in self.vehicles}

        for vehicle in self.vehicles:
            if vehicle.status == "waiting_charge":
                vehicle.charge_wait_time += 1

        for station in self.stations:
            while len(station.active) < station.ports and station.queue:
                vehicle_id = station.queue.popleft()
                vehicle = vehicle_by_id[vehicle_id]
                vehicle.status = "charging"
                station.active.add(vehicle_id)

        for station in self.stations:
            finished: list[int] = []
            for vehicle_id in station.active:
                vehicle = vehicle_by_id[vehicle_id]
                vehicle.battery = min(vehicle.battery_capacity, vehicle.battery + station.charge_rate)
                if vehicle.battery >= vehicle.battery_capacity:
                    finished.append(vehicle_id)
            for vehicle_id in finished:
                station.active.remove(vehicle_id)
                station.served_count += 1
                vehicle_by_id[vehicle_id].clear_assignment()
                self.event_log.append(f"t={self.time}: vehicle {vehicle_id} charged at station {station.id}")

        for vehicle in self.vehicles:
            if vehicle.status == "waiting_charge" and vehicle.assigned_station_id in station_by_id:
                station_by_id[vehicle.assigned_station_id].total_wait_time += 1

    def _move_vehicles(self) -> None:
        for vehicle in self.vehicles:
            if vehicle.status != "traveling":
                continue
            if not vehicle.route:
                self._arrive(vehicle)
                continue
            next_node = vehicle.route.pop(0)
            distance = self.road_network.edge_distance(vehicle.current_node, next_node)
            vehicle.current_node = next_node
            vehicle.path_history.append(next_node)
            vehicle.total_distance += distance
            vehicle.current_trip_distance += distance
            vehicle.battery -= distance * self.config.energy_per_distance
            if vehicle.battery < 0:
                vehicle.emergency_events += 1
                vehicle.battery = 0.0
            if not vehicle.route:
                self._arrive(vehicle)

    def _arrive(self, vehicle: Vehicle) -> None:
        if vehicle.destination_kind == "task" and vehicle.assigned_task_id is not None:
            task = self.tasks[vehicle.assigned_task_id]
            task.status = "completed"
            task.completed_at = self.time
            task.route_distance = vehicle.current_trip_distance
            task.reward = self._calculate_reward(task)
            vehicle.completed_tasks += 1
            vehicle.total_reward += task.reward
            self.total_score += task.reward
            self.event_log.append(f"t={self.time}: vehicle {vehicle.id} completed task {task.id}")
            vehicle.clear_assignment()
        elif vehicle.destination_kind == "charger" and vehicle.assigned_station_id is not None:
            station = self.stations[vehicle.assigned_station_id]
            station.enqueue(vehicle.id)
            vehicle.status = "waiting_charge"
            self.event_log.append(f"t={self.time}: vehicle {vehicle.id} queued at station {station.id}")
        elif vehicle.destination_kind == "warehouse":
            vehicle.clear_assignment()
        else:
            vehicle.clear_assignment()

    def _assign_idle_vehicles(self) -> None:
        idle_vehicles = [vehicle for vehicle in self.vehicles if vehicle.status == "idle"]
        pending_tasks = [task for task in self.tasks if task.is_available(self.time)]
        assignments = self.strategy.assign_tasks(
            idle_vehicles,
            pending_tasks,
            self.road_network,
            self.time,
        )
        task_by_id = {task.id: task for task in self.tasks}
        assigned_task_ids = set(assignments.values())

        for vehicle in idle_vehicles:
            if vehicle.status != "idle":
                continue
            task = task_by_id.get(assignments[vehicle.id]) if vehicle.id in assignments else None
            if task is None:
                fallback_tasks = [task for task in pending_tasks if task.id not in assigned_task_ids]
                task = self.strategy.choose_task(vehicle, fallback_tasks, self.road_network, self.time)
                if task is not None:
                    assigned_task_ids.add(task.id)
            if task is None:
                if vehicle.current_node != self.road_network.warehouse_node and vehicle.battery > 20:
                    self._send_to_warehouse(vehicle)
                continue

            distance_to_task = self.road_network.distance(vehicle.current_node, task.node)
            distance_home = self.road_network.distance(task.node, self.road_network.warehouse_node)
            required_energy = (distance_to_task + distance_home) * self.config.energy_per_distance
            if vehicle.battery >= required_energy:
                self._assign_task(vehicle, task)
            else:
                self._send_to_charge(vehicle)

    def _assign_task(self, vehicle: Vehicle, task: Task) -> None:
        path = self.road_network.shortest_path(vehicle.current_node, task.node)
        task.status = "assigned"
        task.assigned_vehicle_id = vehicle.id
        vehicle.set_route(path, "task", task_id=task.id)
        self.event_log.append(f"t={self.time}: vehicle {vehicle.id} assigned task {task.id}")

    def _send_to_charge(self, vehicle: Vehicle) -> None:
        station = self.road_network.best_charging_station(
            vehicle.current_node,
            self.stations,
            vehicle.battery,
            self.config.energy_per_distance,
        )
        path = self.road_network.shortest_path(vehicle.current_node, station.node)
        vehicle.set_route(path, "charger", station_id=station.id)
        self.event_log.append(f"t={self.time}: vehicle {vehicle.id} heading to station {station.id}")

    def _send_to_warehouse(self, vehicle: Vehicle) -> None:
        path = self.road_network.shortest_path(vehicle.current_node, self.road_network.warehouse_node)
        vehicle.set_route(path, "warehouse")

    def _calculate_reward(self, task: Task) -> float:
        assert task.completed_at is not None
        duration = task.completed_at - task.created_at
        late = max(0, task.completed_at - task.deadline)
        if late:
            return -60.0 - late * 8.0 - task.route_distance * 0.5
        return max(10.0, 150.0 + task.weight * 4.0 - duration * 2.5 - task.route_distance * 1.2)

    def _record_station_load(self) -> None:
        for station in self.stations:
            station.record_load()


def generate_tasks(config: SimulationConfig, road_network: RoadNetwork) -> list[Task]:
    rng = random.Random(config.seed + 2026)
    nodes = road_network.normal_nodes()
    tasks: list[Task] = []
    release_window = max(1, int(config.horizon * 0.72))
    for task_id in range(config.task_count):
        created_at = rng.randint(0, release_window)
        node = rng.choice(nodes)
        weight = round(rng.uniform(5.0, config.max_weight), 1)
        deadline = created_at + rng.randint(18, 45 + config.node_count // 3)
        tasks.append(
            Task(
                id=task_id,
                created_at=created_at,
                node=node,
                weight=weight,
                deadline=deadline,
            )
        )
    tasks.sort(key=lambda task: (task.created_at, task.id))
    for new_id, task in enumerate(tasks):
        task.id = new_id
    return tasks


def create_vehicles(config: SimulationConfig, warehouse_node: int) -> list[Vehicle]:
    return [
        Vehicle(
            id=vehicle_id,
            current_node=warehouse_node,
            battery_capacity=config.battery_capacity,
            battery=config.battery_capacity,
            load_capacity=config.load_capacity,
            path_history=[warehouse_node],
        )
        for vehicle_id in range(config.vehicle_count)
    ]


def create_stations(config: SimulationConfig, road_network: RoadNetwork) -> list[ChargingStation]:
    return [
        ChargingStation(
            id=index,
            node=node,
            ports=config.charge_ports,
            charge_rate=config.charge_rate,
        )
        for index, node in enumerate(road_network.charging_nodes)
    ]


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)
