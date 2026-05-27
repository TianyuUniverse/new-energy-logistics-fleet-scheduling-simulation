from __future__ import annotations

from .models import ChargingStation, SimulationConfig, Task, Vehicle
from .road_network import RoadNetwork

__all__ = [
    "ChargingStation",
    "RoadNetwork",
    "SCENARIOS",
    "Scheduler",
    "SimulationConfig",
    "Task",
    "Vehicle",
    "create_scheduler",
]


def __getattr__(name: str):
    if name == "Scheduler":
        from .scheduler import Scheduler

        return Scheduler
    if name in {"SCENARIOS", "create_scheduler"}:
        from .scenarios import SCENARIOS, create_scheduler

        return {"SCENARIOS": SCENARIOS, "create_scheduler": create_scheduler}[name]
    raise AttributeError(name)
