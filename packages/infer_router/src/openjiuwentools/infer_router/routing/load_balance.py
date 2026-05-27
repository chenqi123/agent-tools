"""路由负载均衡模块（向后兼容入口）

已将算法拆分为独立文件，此文件保持向后兼容性。
"""

from dataclasses import dataclass

from openjiuwentools.infer_router.routing.algorithms import (
    LoadBalancingAlgorithm,
    RoundRobinAlgorithm,
    WeightedPluginScorerAlgorithm,
    WorkloadWeightedAlgorithm,
)
from openjiuwentools.infer_router.schemas.agent_hints import WorkerInfo


@dataclass
class FeatureParams:
    """特征向量参数"""

    worker: WorkerInfo
    overlap: float
    last_w: str | None
    reuse_after: int
    decode_cost: float
    prefill_cost: float
    iat_factor: float
    last_group: str | None = None


@dataclass
class PrefixUpdateParams:
    """前缀更新参数"""

    prefix_id: str
    worker_id: str
    group_id: str | None = None


__all__ = [
    "LoadBalancingAlgorithm",
    "RoundRobinAlgorithm",
    "WorkloadWeightedAlgorithm",
    "WeightedPluginScorerAlgorithm",
    "FeatureParams",
    "PrefixUpdateParams",
]
