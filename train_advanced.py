from __future__ import annotations

import argparse
import csv
from pathlib import Path

from simulation import SCENARIOS, create_scheduler
from strategies.advanced import optimize_annealing_weights, train_q_table


def train(output_dir: Path, episodes: int, iterations: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    q_path = output_dir / "q_table.json"
    weights_path = output_dir / "annealing_weights.json"

    train_q_table(list(SCENARIOS.keys()), episodes, q_path)
    optimize_annealing_weights("中规模", iterations, weights_path)

    rows: list[dict[str, str | float]] = []
    for strategy_name in ["强化学习超启发式策略", "模拟退火权重策略"]:
        for scenario_name in SCENARIOS:
            scheduler = create_scheduler(scenario_name, strategy_name)
            metrics = scheduler.run_until_finished()
            rows.append({"scenario": scenario_name, "strategy": strategy_name, **metrics})

    with (output_dir / "advanced_training_summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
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
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train advanced dispatch strategy artifacts.")
    parser.add_argument("--output", default="reports", help="Directory for generated JSON and CSV files.")
    parser.add_argument("--episodes", type=int, default=18, help="Q-learning training episodes.")
    parser.add_argument("--iterations", type=int, default=18, help="Simulated annealing iterations.")
    args = parser.parse_args()
    train(Path(args.output), args.episodes, args.iterations)
    print(f"Generated advanced strategy artifacts in {args.output}")


if __name__ == "__main__":
    main()
