from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from simulation import SCENARIOS, create_scheduler
from strategies import STRATEGIES


def run_experiments(output_dir: Path) -> list[dict[str, str | float]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | float]] = []
    for scenario_name in SCENARIOS:
        for strategy_name in STRATEGIES:
            scheduler = create_scheduler(scenario_name, strategy_name)
            metrics = scheduler.run_until_finished()
            row: dict[str, str | float] = {
                "scenario": scenario_name,
                "strategy": strategy_name,
                **metrics,
            }
            rows.append(row)
            safe_name = f"{scenario_name}_{strategy_name}".replace("/", "_")
            scheduler.export_task_log(output_dir / f"task_log_{safe_name}.csv")
    _write_summary(output_dir / "experiment_summary.csv", rows)
    _write_charts(output_dir, rows)
    return rows


def _write_summary(path: Path, rows: list[dict[str, str | float]]) -> None:
    fieldnames = [
        "scenario",
        "strategy",
        "time",
        "score",
        "completed",
        "expired",
        "completion_rate",
        "avg_completion_time",
        "charge_wait_time",
        "avg_charge_wait",
        "avg_station_load",
        "distance",
        "emergency_events",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_charts(output_dir: Path, rows: list[dict[str, str | float]]) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    scenarios = list(SCENARIOS.keys())
    strategies = list(STRATEGIES.keys())
    metrics = [
        ("score", "总收益", "score_comparison.png"),
        ("completion_rate", "完成率", "completion_rate_comparison.png"),
        ("avg_charge_wait", "平均充电等待", "charge_wait_comparison.png"),
    ]

    for metric_key, title, filename in metrics:
        fig, ax = plt.subplots(figsize=(9, 5))
        x = list(range(len(scenarios)))
        width = min(0.12, 0.72 / max(1, len(strategies)))
        center = (len(strategies) - 1) / 2
        for index, strategy in enumerate(strategies):
            values = [
                float(
                    next(
                        row[metric_key]
                        for row in rows
                        if row["scenario"] == scenario and row["strategy"] == strategy
                    )
                )
                for scenario in scenarios
            ]
            offsets = [position + (index - center) * width for position in x]
            ax.bar(offsets, values, width=width, label=strategy)
        ax.set_title(title)
        ax.set_xticks(x, scenarios)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fleet dispatch experiments.")
    parser.add_argument("--output", default="reports", help="Directory for CSV logs and charts.")
    args = parser.parse_args()
    rows = run_experiments(Path(args.output))
    print(f"Generated {len(rows)} experiment rows in {args.output}")


if __name__ == "__main__":
    main()
