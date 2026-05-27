from __future__ import annotations

import math
import random
from dataclasses import dataclass

import networkx as nx

from .models import ChargingStation


@dataclass
class RoadNetwork:
    graph: nx.Graph
    warehouse_node: int
    charging_nodes: list[int]
    positions: dict[int, tuple[float, float]]

    @classmethod
    def generate(cls, node_count: int, station_count: int, seed: int) -> "RoadNetwork":
        rng = random.Random(seed)
        graph = nx.Graph()
        positions: dict[int, tuple[float, float]] = {0: (50.0, 50.0)}

        for node in range(1, node_count):
            positions[node] = (rng.uniform(5, 95), rng.uniform(5, 95))
        for node, pos in positions.items():
            graph.add_node(node, pos=pos)

        for node in range(node_count):
            nearest = sorted(
                (other for other in range(node_count) if other != node),
                key=lambda other: cls._euclidean(positions[node], positions[other]),
            )[:4]
            for other in nearest:
                distance = cls._euclidean(positions[node], positions[other])
                graph.add_edge(node, other, weight=round(distance, 2))

        cls._connect_components(graph, positions)

        candidates = list(range(1, node_count))
        rng.shuffle(candidates)
        charging_nodes = candidates[:station_count]
        graph.nodes[0]["kind"] = "warehouse"
        for node in range(1, node_count):
            graph.nodes[node]["kind"] = "station" if node in charging_nodes else "road"

        return cls(graph=graph, warehouse_node=0, charging_nodes=charging_nodes, positions=positions)

    @staticmethod
    def _euclidean(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @classmethod
    def _connect_components(cls, graph: nx.Graph, positions: dict[int, tuple[float, float]]) -> None:
        while not nx.is_connected(graph):
            components = [list(component) for component in nx.connected_components(graph)]
            first = components[0]
            best_pair: tuple[int, int] | None = None
            best_distance = float("inf")
            for component in components[1:]:
                for a in first:
                    for b in component:
                        distance = cls._euclidean(positions[a], positions[b])
                        if distance < best_distance:
                            best_distance = distance
                            best_pair = (a, b)
            if best_pair is None:
                break
            graph.add_edge(best_pair[0], best_pair[1], weight=round(best_distance, 2))

    def shortest_path(self, source: int, target: int) -> list[int]:
        return nx.shortest_path(self.graph, source=source, target=target, weight="weight")

    def distance(self, source: int, target: int) -> float:
        return float(nx.shortest_path_length(self.graph, source=source, target=target, weight="weight"))

    def path_distance(self, path: list[int]) -> float:
        if len(path) < 2:
            return 0.0
        return sum(float(self.graph.edges[a, b]["weight"]) for a, b in zip(path, path[1:]))

    def edge_distance(self, source: int, target: int) -> float:
        return float(self.graph.edges[source, target]["weight"])

    def best_charging_station(
        self,
        source: int,
        stations: list[ChargingStation],
        battery: float,
        energy_per_distance: float,
    ) -> ChargingStation:
        reachable: list[tuple[float, ChargingStation]] = []
        fallback: list[tuple[float, ChargingStation]] = []
        for station in stations:
            distance = self.distance(source, station.node)
            score = distance + station.load_pressure() * 12.0
            fallback.append((score, station))
            if distance * energy_per_distance <= battery:
                reachable.append((score, station))
        choices = reachable if reachable else fallback
        return min(choices, key=lambda item: item[0])[1]

    def normal_nodes(self) -> list[int]:
        return [
            node
            for node in self.graph.nodes
            if node != self.warehouse_node and node not in self.charging_nodes
        ]
