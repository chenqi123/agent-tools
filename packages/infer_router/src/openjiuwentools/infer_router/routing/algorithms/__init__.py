"""路由算法模块"""

from openjiuwentools.infer_router.routing.algorithms.base import LoadBalancingAlgorithm
from openjiuwentools.infer_router.routing.algorithms.round_robin import RoundRobinAlgorithm
from openjiuwentools.infer_router.routing.algorithms.weighted_plugin_scorer import (
    WeightedPluginScorerAlgorithm,
)
from openjiuwentools.infer_router.routing.algorithms.workload_weighted import (
    WorkloadWeightedAlgorithm,
)

__all__ = [
    "LoadBalancingAlgorithm",
    "RoundRobinAlgorithm",
    "WorkloadWeightedAlgorithm",
    "WeightedPluginScorerAlgorithm",
]
