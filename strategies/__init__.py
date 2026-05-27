from .base import DispatchStrategy
from .advanced import MultiAgentAuctionStrategy, QLearningHyperHeuristicStrategy, SimulatedAnnealingWeightStrategy
from .heuristics import CompositeScoreStrategy, MaxRewardStrategy, NearestTaskStrategy

STRATEGIES = {
    "最近任务优先": NearestTaskStrategy(),
    "最大收益优先": MaxRewardStrategy(),
    "综合评分策略": CompositeScoreStrategy(),
    "强化学习超启发式策略": QLearningHyperHeuristicStrategy(),
    "模拟退火权重策略": SimulatedAnnealingWeightStrategy(),
    "多智能体竞价策略": MultiAgentAuctionStrategy(),
}

__all__ = [
    "CompositeScoreStrategy",
    "DispatchStrategy",
    "MaxRewardStrategy",
    "MultiAgentAuctionStrategy",
    "NearestTaskStrategy",
    "QLearningHyperHeuristicStrategy",
    "SimulatedAnnealingWeightStrategy",
    "STRATEGIES",
]
