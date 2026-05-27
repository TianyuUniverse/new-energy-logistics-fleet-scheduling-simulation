from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from simulation import SCENARIOS, Scheduler, create_scheduler
from strategies import STRATEGIES


class FleetDispatchApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("新能源物流车队协同调度仿真")
        self.root.geometry("1180x760")
        self.running = False
        self.speed_ms = 220

        self.scenario_var = tk.StringVar(value="小规模")
        self.strategy_var = tk.StringVar(value="综合评分策略")
        self.scheduler: Scheduler = create_scheduler(self.scenario_var.get(), self.strategy_var.get())

        self._build_layout()
        self._draw()
        self._refresh_metrics()

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=10)
        container.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(container, bg="#f8fafc", highlightthickness=1, highlightbackground="#cbd5e1")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _event: self._draw())

        panel = ttk.Frame(container, width=280, padding=(12, 0, 0, 0))
        panel.pack(side=tk.RIGHT, fill=tk.Y)
        panel.pack_propagate(False)

        ttk.Label(panel, text="仿真控制", font=("Microsoft YaHei UI", 14, "bold")).pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(panel, text="问题规模").pack(anchor=tk.W)
        ttk.Combobox(
            panel,
            textvariable=self.scenario_var,
            values=list(SCENARIOS.keys()),
            state="readonly",
        ).pack(fill=tk.X, pady=(2, 10))

        ttk.Label(panel, text="调度策略").pack(anchor=tk.W)
        ttk.Combobox(
            panel,
            textvariable=self.strategy_var,
            values=list(STRATEGIES.keys()),
            state="readonly",
        ).pack(fill=tk.X, pady=(2, 12))

        button_row = ttk.Frame(panel)
        button_row.pack(fill=tk.X, pady=(0, 10))
        ttk.Button(button_row, text="开始", command=self.start).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(button_row, text="暂停", command=self.pause).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(button_row, text="重置", command=self.reset).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(panel, text="单步推进", command=self.step_once).pack(fill=tk.X, pady=(0, 12))

        ttk.Separator(panel).pack(fill=tk.X, pady=8)
        ttk.Label(panel, text="运行指标", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor=tk.W)
        self.metric_text = tk.Text(panel, height=15, width=34, state=tk.DISABLED, bg="#ffffff")
        self.metric_text.pack(fill=tk.X, pady=(6, 10))

        ttk.Label(panel, text="最近事件", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor=tk.W)
        self.log_text = tk.Text(panel, height=13, width=34, state=tk.DISABLED, bg="#ffffff")
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

        legend = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        legend.pack(fill=tk.X)
        ttk.Label(
            legend,
            text="图例：红色方块=中央仓库，蓝色圆点=车辆，绿色三角=充电站，橙色圆点=待处理任务，灰线=道路，彩色线=车辆历史路径",
        ).pack(anchor=tk.W)

    def start(self) -> None:
        self.running = True
        self._loop()

    def pause(self) -> None:
        self.running = False

    def reset(self) -> None:
        self.running = False
        self.scheduler = create_scheduler(self.scenario_var.get(), self.strategy_var.get())
        self._draw()
        self._refresh_metrics()

    def step_once(self) -> None:
        if not self.scheduler.is_finished():
            self.scheduler.step()
        self._draw()
        self._refresh_metrics()

    def _loop(self) -> None:
        if not self.running:
            return
        self.step_once()
        if self.scheduler.is_finished():
            self.running = False
            return
        self.root.after(self.speed_ms, self._loop)

    def _draw(self) -> None:
        self.canvas.delete("all")
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        margin = 40

        def screen(node: int) -> tuple[float, float]:
            x, y = self.scheduler.road_network.positions[node]
            return (
                margin + x / 100.0 * (width - margin * 2),
                margin + y / 100.0 * (height - margin * 2),
            )

        graph = self.scheduler.road_network.graph
        for a, b in graph.edges:
            ax, ay = screen(a)
            bx, by = screen(b)
            self.canvas.create_line(ax, ay, bx, by, fill="#cbd5e1", width=1)

        colors = ["#2563eb", "#dc2626", "#7c3aed", "#0891b2", "#ea580c", "#16a34a"]
        for vehicle in self.scheduler.vehicles:
            history = vehicle.path_history[-24:]
            if len(history) >= 2:
                points: list[float] = []
                for node in history:
                    points.extend(screen(node))
                self.canvas.create_line(*points, fill=colors[vehicle.id % len(colors)], width=2, smooth=True)

        pending_nodes = {task.node for task in self.scheduler.tasks if task.status == "pending"}
        assigned_nodes = {task.node for task in self.scheduler.tasks if task.status == "assigned"}
        for node in graph.nodes:
            x, y = screen(node)
            if node == self.scheduler.road_network.warehouse_node:
                self.canvas.create_rectangle(x - 8, y - 8, x + 8, y + 8, fill="#ef4444", outline="#991b1b")
                self.canvas.create_text(x, y - 15, text="仓库", fill="#7f1d1d", font=("Arial", 9, "bold"))
            elif node in self.scheduler.road_network.charging_nodes:
                self.canvas.create_polygon(x, y - 9, x - 9, y + 8, x + 9, y + 8, fill="#22c55e", outline="#166534")
            elif node in pending_nodes:
                self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, fill="#f97316", outline="#9a3412")
            elif node in assigned_nodes:
                self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill="#facc15", outline="#a16207")
            else:
                self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#94a3b8", outline="")

        for vehicle in self.scheduler.vehicles:
            x, y = screen(vehicle.current_node)
            color = colors[vehicle.id % len(colors)]
            self.canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill=color, outline="#0f172a", width=1)
            self.canvas.create_text(x, y + 15, text=f"V{vehicle.id}", fill="#0f172a", font=("Arial", 8, "bold"))

        self.canvas.create_text(
            16,
            16,
            anchor=tk.W,
            text=f"{self.scheduler.config.name} | {self.scheduler.strategy.name} | t={self.scheduler.time}",
            fill="#0f172a",
            font=("Microsoft YaHei UI", 12, "bold"),
        )

    def _refresh_metrics(self) -> None:
        metrics = self.scheduler.metrics()
        labels = [
            ("时间", int(metrics["time"])),
            ("总收益", metrics["score"]),
            ("完成任务", int(metrics["completed"])),
            ("超时任务", int(metrics["expired"])),
            ("完成率", f"{metrics['completion_rate'] * 100:.1f}%"),
            ("平均完成时间", metrics["avg_completion_time"]),
            ("充电等待总时长", int(metrics["charge_wait_time"])),
            ("平均充电等待", metrics["avg_charge_wait"]),
            ("平均站点负载", metrics["avg_station_load"]),
            ("总行驶距离", metrics["distance"]),
            ("应急耗尽次数", int(metrics["emergency_events"])),
        ]
        text = "\n".join(f"{name}: {value}" for name, value in labels)
        self._replace_text(self.metric_text, text)
        events = "\n".join(self.scheduler.event_log[-14:][::-1])
        self._replace_text(self.log_text, events)

    @staticmethod
    def _replace_text(widget: tk.Text, text: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        widget.configure(state=tk.DISABLED)


def main() -> None:
    root = tk.Tk()
    app = FleetDispatchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
