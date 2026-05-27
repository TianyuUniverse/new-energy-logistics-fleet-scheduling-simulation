from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt

from optimization import solve_static_optimal
from simulation import create_scheduler
from simulation.models import Task
from strategies import STRATEGIES


DEFAULT_STRATEGIES = [
    "最近任务优先",
    "综合评分策略",
    "最大收益优先",
    "多智能体竞价策略",
]


def run_comparison(
    output_dir: Path,
    task_limit: int,
    scenario_name: str,
    strategies: list[str],
) -> list[dict[str, str | float]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    base_scheduler = create_scheduler(scenario_name, "最近任务优先")
    benchmark_tasks = _benchmark_tasks(base_scheduler.tasks, task_limit)

    static_result = solve_static_optimal(
        base_scheduler.config,
        base_scheduler.road_network,
        benchmark_tasks,
        time_limit_seconds=60,
    )

    rows: list[dict[str, str | float]] = [
        {
            "scenario": scenario_name,
            "method": "静态全局最优",
            "solver": static_result.solver_name,
            "status": static_result.status,
            "score": static_result.score,
            "completed": float(static_result.completed),
            "expired": float(static_result.expired),
            "completion_rate": round(static_result.completed / max(1, len(benchmark_tasks)), 4),
            "distance": static_result.total_distance,
            "gap_to_static": 0.0,
        }
    ]

    for strategy_name in strategies:
        scheduler = create_scheduler(scenario_name, strategy_name)
        scheduler.tasks = _benchmark_tasks(scheduler.tasks, task_limit)
        metrics = scheduler.run_until_finished()
        gap = static_result.score - float(metrics["score"])
        rows.append(
            {
                "scenario": scenario_name,
                "method": strategy_name,
                "solver": "dynamic simulation",
                "status": "completed",
                "score": float(metrics["score"]),
                "completed": float(metrics["completed"]),
                "expired": float(metrics["expired"]),
                "completion_rate": float(metrics["completion_rate"]),
                "distance": float(metrics["distance"]),
                "gap_to_static": round(gap, 2),
            }
        )

    _write_comparison(output_dir / "static_optimal_comparison.csv", rows)
    _write_routes(output_dir / "static_optimal_routes.csv", static_result.route_task_ids)
    _write_chart(output_dir / "static_vs_dynamic_score.png", rows)
    return rows


def _benchmark_tasks(tasks: list[Task], task_limit: int) -> list[Task]:
    selected = tasks[:task_limit]
    return [
        replace(
            task,
            id=index,
            status="future",
            assigned_vehicle_id=None,
            completed_at=None,
            route_distance=0.0,
            reward=0.0,
        )
        for index, task in enumerate(selected)
    ]


def _write_comparison(path: Path, rows: list[dict[str, str | float]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "scenario",
                "method",
                "solver",
                "status",
                "score",
                "completed",
                "expired",
                "completion_rate",
                "distance",
                "gap_to_static",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_routes(path: Path, route_task_ids: dict[int, list[int]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["vehicle_id", "task_route"])
        for vehicle_id, task_ids in route_task_ids.items():
            writer.writerow([vehicle_id, " -> ".join(map(str, task_ids)) if task_ids else "(idle)"])


def _write_chart(path: Path, rows: list[dict[str, str | float]]) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    labels = [_short_label(str(row["method"])) for row in rows]
    colors = ["#111827"] + ["#2563eb"] * (len(rows) - 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("静态全局最优与动态策略对比", fontsize=16, fontweight="bold")

    panels = [
        ("总收益", [float(row["score"]) for row in rows], "{:.0f}", "收益越高越好"),
        ("完成任务数", [float(row["completed"]) for row in rows], "{:.0f}", "共 12 个任务"),
        ("总行驶距离", [float(row["distance"]) for row in rows], "{:.0f}", "距离越短越好"),
        ("与静态最优差距", [float(row["gap_to_static"]) for row in rows], "{:.0f}", "差距越小越好"),
    ]

    for ax, (title, values, fmt, subtitle) in zip(axes.flat, panels):
        bars = ax.bar(labels, values, color=colors, width=0.68)
        ax.set_title(f"{title}（{subtitle}）", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=18, labelsize=9)
        upper = max(values) if values else 1.0
        ax.set_ylim(0, upper * 1.18 + 1)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.text(
        0.5,
        0.01,
        "静态全局最优提前知道全部任务并统一规划路径；动态策略只能随任务出现逐步决策。",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _short_label(label: str) -> str:
    replacements = {
        "静态全局最优": "静态最优",
        "最近任务优先": "最近优先",
        "最大收益优先": "最大收益",
        "综合评分策略": "综合评分",
        "模拟退火权重策略": "模拟退火",
        "多智能体竞价策略": "多智能体",
    }
    return replacements.get(label, label)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare static optimal routing with dynamic strategies.")
    parser.add_argument("--output", default="reports", help="Output directory for CSV files and chart.")
    parser.add_argument("--scenario", default="小规模", help="Scenario name.")
    parser.add_argument("--tasks", type=int, default=12, help="Number of known tasks for static MILP benchmark.")
    parser.add_argument("--strategies", nargs="*", default=DEFAULT_STRATEGIES, choices=list(STRATEGIES.keys()))
    args = parser.parse_args()
    rows = run_comparison(Path(args.output), args.tasks, args.scenario, args.strategies)
    print(f"Generated static optimal comparison with {len(rows)} rows in {args.output}")


if __name__ == "__main__":
    main()
