"""插件模块 - 支持动态加载和管理各类插件"""

from openjiuwentools.infer_router.plugins.base import (
    FilterPlugin,
    PluginBase,
    ScorerCategory,
    ScorerPlugin,
    ScoringContext,
)
from openjiuwentools.infer_router.plugins.plugin_router import PluginRouter
from openjiuwentools.infer_router.plugins.predicted_latency import (
    DefaultConfig,
    LatencyConfig,
    LatencyDataProviderPluginType,
    LatencyPredictor,
    LatencyScorer,
    PredictedLatencyPlugin,
)
from openjiuwentools.infer_router.plugins.registry import PluginRegistry, register_plugin
from openjiuwentools.infer_router.plugins.scorers import (
    KVCacheUtilizationScorer,
    LoadAwareScorer,
    QueueDepthScorer,
    QueueDepthScorerCGO,
    SessionAffinityScorer,
)

__all__ = [
    "PluginBase",
    "ScorerPlugin",
    "FilterPlugin",
    "ScorerCategory",
    "ScoringContext",
    "PluginRegistry",
    "register_plugin",
    "PluginRouter",
    "LoadAwareScorer",
    "KVCacheUtilizationScorer",
    "SessionAffinityScorer",
    "QueueDepthScorer",
    "QueueDepthScorerCGO",
    # 延迟预测模块
    "LatencyConfig",
    "LatencyPredictor",
    "LatencyScorer",
    "PredictedLatencyPlugin",
    "DefaultConfig",
    "LatencyDataProviderPluginType",
]
