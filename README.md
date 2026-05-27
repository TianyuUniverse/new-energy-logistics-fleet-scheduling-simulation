# 新能源物流车队协同调度仿真

这是一个 Python 桌面仿真项目。系统使用图结构表示城市道路，模拟中央仓库调度新能源物流车队完成动态产生的配送任务，并比较多种调度策略的表现。

## 功能

- 使用 `networkx` 构建城市路网和最短路径。
- 模拟车辆电量、载重、任务截止时间、收益和超时扣分。
- 模拟充电站排队、充电桩占用和负载压力。
- 支持六种调度策略：最近任务优先、最大收益优先、综合评分策略、强化学习超启发式策略、模拟退火权重策略、多智能体竞价策略。
- 支持三种问题规模：小规模、中规模、大规模。
- 提供 Tkinter 图形界面，展示车辆、任务、充电站、路网和历史路径。
- 提供批量实验脚本，生成 CSV 结果和对比图表。

## 运行方式

启动图形界面：

```bash
python main.py
```

运行批量实验并生成报告数据：

```bash
python experiments.py --output reports
```

训练进阶算法参数：

```bash
python train_advanced.py --output reports
```

运行上帝视角静态全局最优对比：

```bash
python compare_static_optimal.py --output reports
```

运行测试：

```bash
python -m unittest discover -s tests
```

## 项目结构

```text
main.py                  # Tkinter 图形界面入口
experiments.py           # 批量实验和图表生成
train_advanced.py        # Q 表训练和模拟退火权重搜索
compare_static_optimal.py # 静态全局最优和动态策略对比
simulation/              # 路网、车辆、任务、充电站和调度器
strategies/              # 调度策略
optimization/            # 静态 MILP 精确求解模型
tests/                   # 基础功能测试
reports/                 # 实验结果、图表和项目报告
```

## 展示视频建议流程

1. 打开 `python main.py`。
2. 选择“小规模 + 综合评分策略”，点击开始，展示任务动态出现、车辆移动和充电站排队。
3. 暂停后切换到“最近任务优先”“最大收益优先”或“多智能体竞价策略”，说明策略差异。
4. 运行 `python train_advanced.py --output reports`，展示 `q_table.json` 和 `annealing_weights.json`。
5. 运行 `python compare_static_optimal.py --output reports`，展示静态全局最优与动态策略差距。
6. 运行 `python experiments.py --output reports`，展示生成的 `experiment_summary.csv` 和三张对比图。
7. 结合报告说明三种规模下不同策略的收益、完成率和充电等待差异。
