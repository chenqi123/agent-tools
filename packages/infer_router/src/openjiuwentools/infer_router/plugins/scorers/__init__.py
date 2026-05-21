"""Scorer 插件模块 - 提供各种评分器插件

包含Python原生实现和CGO封装的Go实现评分器
"""

# Python原生实现
# CGO封装的Go实现（通过cgo调用llm-d-inference-scheduler中的scorer）
from openjiuwentools.infer_router.plugins.scorers.cgo_scorer import (
    CGOScorer,
    CompositeScorerCGO,
    CompositeScorerNormalizedCGO,
    ContextLengthAwareScorerCGO,
    KVCacheUtilizationScorerCGO,
    LatencyScorerCGO,
    LoadAwareScorerCGO,
    LoraAffinityScorerCGO,
    NoHitLRUScorerCGO,
    PrecisePrefixCacheScorerCGO,
    PrefixCacheScorerCGO,
    QueueDepthScorerCGO,
    RunningRequestsSizeScorerCGO,
    SessionAffinityScorerCGO,
    TokenLoadScorerCGO,
)
from openjiuwentools.infer_router.plugins.scorers.composite_scorer import (
    CompositeScorer,
    WeightedCompositeScorer,
    create_composite_scorer,
    create_weighted_composite_scorer,
)
from openjiuwentools.infer_router.plugins.scorers.kv_cache_utilization import (
    KVCacheUtilizationScorer,
)
from openjiuwentools.infer_router.plugins.scorers.load_aware import LoadAwareScorer
from openjiuwentools.infer_router.plugins.scorers.queue_depth import QueueDepthScorer
from openjiuwentools.infer_router.plugins.scorers.session_affinity import SessionAffinityScorer

__all__ = [
    # Python原生实现
    "LoadAwareScorer",
    "KVCacheUtilizationScorer",
    "SessionAffinityScorer",
    "QueueDepthScorer",
    # 组合评分器
    "CompositeScorer",
    "WeightedCompositeScorer",
    "create_composite_scorer",
    "create_weighted_composite_scorer",
    # CGO封装的Go实现
    "CGOScorer",
    "QueueDepthScorerCGO",
    "LoadAwareScorerCGO",
    "KVCacheUtilizationScorerCGO",
    "ContextLengthAwareScorerCGO",
    "LoraAffinityScorerCGO",
    "NoHitLRUScorerCGO",
    "PrefixCacheScorerCGO",
    "RunningRequestsSizeScorerCGO",
    "SessionAffinityScorerCGO",
    "TokenLoadScorerCGO",
    "LatencyScorerCGO",
    "PrecisePrefixCacheScorerCGO",
    # CGO组合评分器（直接调用llm-d中的scorer插件）
    "CompositeScorerCGO",
    "CompositeScorerNormalizedCGO",
]
