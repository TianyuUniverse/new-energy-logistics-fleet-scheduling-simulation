import unittest
import tempfile
from pathlib import Path

from compare_static_optimal import run_comparison
from optimization.static_solver import solve_static_optimal
from simulation import create_scheduler


class StaticSolverTests(unittest.TestCase):
    def test_static_solver_returns_feasible_routes(self) -> None:
        scheduler = create_scheduler("小规模", "最近任务优先")
        tasks = scheduler.tasks[:8]
        result = solve_static_optimal(scheduler.config, scheduler.road_network, tasks, time_limit_seconds=30)

        self.assertIn(result.status, {"optimal", "status_1"})
        self.assertLessEqual(result.completed, len(tasks))
        self.assertEqual(len(result.task_assignments), len(set(result.task_assignments)))
        for route in result.routes.values():
            if len(route) > 1:
                self.assertEqual(route[0], 0)
                self.assertEqual(route[-1], 0)

    def test_static_comparison_outputs_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            rows = run_comparison(
                output_dir=Path(temp_dir),
                task_limit=8,
                scenario_name="小规模",
                strategies=["最近任务优先"],
            )
        self.assertEqual(rows[0]["method"], "静态全局最优")
        self.assertEqual(rows[1]["method"], "最近任务优先")
        self.assertIn("gap_to_static", rows[1])


if __name__ == "__main__":
    unittest.main()
