from __future__ import annotations

from strategies import STRATEGIES
from strategies.base import DispatchStrategy

from .models import SimulationConfig
from .road_network import RoadNetwork
from .scheduler import Scheduler, create_stations, create_vehicles, generate_tasks


SCENARIOS: dict[str, SimulationConfig] = {
    "小规模": SimulationConfig(
        name="小规模",
        node_count=20,
        vehicle_count=3,
        station_count=2,
        task_count=30,
        horizon=120,
        seed=41,
        max_weight=40.0,
        battery_capacity=125.0,
        load_capacity=45.0,
        charge_ports=1,
        charge_rate=18.0,
    ),
    "中规模": SimulationConfig(
        name="中规模",
        node_count=50,
        vehicle_count=6,
        station_count=4,
        task_count=80,
        horizon=180,
        seed=73,
        max_weight=55.0,
        battery_capacity=145.0,
        load_capacity=60.0,
        charge_ports=2,
        charge_rate=20.0,
    ),
    "大规模": SimulationConfig(
        name="大规模",
        node_count=100,
        vehicle_count=10,
        station_count=6,
        task_count=150,
        horizon=260,
        seed=109,
        max_weight=70.0,
        battery_capacity=170.0,
        load_capacity=75.0,
        charge_ports=2,
        charge_rate=22.0,
    ),
}


def create_scheduler(
    scenario_name: str = "小规模",
    strategy_name: str = "综合评分策略",
    strategy: DispatchStrategy | None = None,
) -> Scheduler:
    config = SCENARIOS[scenario_name]
    selected_strategy = strategy or STRATEGIES[strategy_name]
    road_network = RoadNetwork.generate(config.node_count, config.station_count, config.seed)
    vehicles = create_vehicles(config, road_network.warehouse_node)
    stations = create_stations(config, road_network)
    tasks = generate_tasks(config, road_network)
    return Scheduler(config, road_network, vehicles, stations, tasks, selected_strategy)
