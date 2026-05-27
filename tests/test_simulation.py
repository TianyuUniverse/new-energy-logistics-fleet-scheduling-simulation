import unittest

from simulation import SCENARIOS, create_scheduler
from strategies import STRATEGIES


class SimulationSmokeTests(unittest.TestCase):
    def test_all_scenarios_can_run_with_all_strategies(self) -> None:
        for scenario_name in SCENARIOS:
            for strategy_name in STRATEGIES:
                with self.subTest(scenario=scenario_name, strategy=strategy_name):
                    scheduler = create_scheduler(scenario_name, strategy_name)
                    metrics = scheduler.run_until_finished()
                    self.assertEqual(
                        metrics["completed"] + metrics["expired"],
                        SCENARIOS[scenario_name].task_count,
                    )
                    self.assertGreaterEqual(metrics["distance"], 0)

    def test_vehicle_capacity_is_respected(self) -> None:
        scheduler = create_scheduler("小规模", "最近任务优先")
        scheduler.run_until_finished()
        vehicle_capacity = scheduler.config.load_capacity
        for task in scheduler.tasks:
            if task.status == "completed":
                self.assertLessEqual(task.weight, vehicle_capacity)

    def test_charging_station_records_load(self) -> None:
        scheduler = create_scheduler("小规模", "综合评分策略")
        scheduler.run_until_finished()
        self.assertTrue(any(station.load_history for station in scheduler.stations))
        self.assertGreaterEqual(scheduler.metrics()["avg_station_load"], 0)

    def test_import_order_is_stable(self) -> None:
        from strategies import STRATEGIES as imported_strategies
        from simulation import create_scheduler as imported_factory

        self.assertIn("强化学习超启发式策略", imported_strategies)
        self.assertIsNotNone(imported_factory("小规模", "多智能体竞价策略"))

    def test_multi_agent_strategy_assigns_unique_tasks(self) -> None:
        scheduler = create_scheduler("小规模", "多智能体竞价策略")
        for _ in range(20):
            scheduler.step()
            assigned = [
                task.id
                for task in scheduler.tasks
                if task.status == "assigned" and task.assigned_vehicle_id is not None
            ]
            self.assertEqual(len(assigned), len(set(assigned)))


if __name__ == "__main__":
    unittest.main()
