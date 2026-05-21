"""路由负载均衡模块（向后兼容入口）

已将算法拆分为独立文件，此文件保持向后兼容性。
"""

from openjiuwentools.infer_router.routing.algorithms import (
    LoadBalancingAlgorithm,
    RoundRobinAlgorithm,
    WeightedPluginScorerAlgorithm,
    WorkloadWeightedAlgorithm,
)

__all__ = [
    "LoadBalancingAlgorithm",
    "RoundRobinAlgorithm",
    "WorkloadWeightedAlgorithm",
    "WeightedPluginScorerAlgorithm",
]
