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
    DEFAULT_PREDICT_IN_PRODUCE,
    LATENCY_DATA_PROVIDER_PLUGIN_TYPE,
    DefaultConfig,
    LatencyConfig,
    LatencyPredictor,
    LatencyScorer,
    PredictedLatencyPlugin,
)
from openjiuwentools.infer_router.plugins.registry import PluginRegistry, register_plugin
from openjiuwentools.infer_router.plugins.scorers import (
    CompositeScorer,
    SpeculativeIndexer,
    SpeculativeIndexerManager,
    WeightedCompositeScorer,
    create_composite_scorer,
    create_weighted_composite_scorer,
    get_speculative_manager,
    pre_request,
    pre_request_with_tokens,
    remove_speculative_entries,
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
    "CompositeScorer",
    "WeightedCompositeScorer",
    "create_composite_scorer",
    "create_weighted_composite_scorer",
    "SpeculativeIndexer",
    "SpeculativeIndexerManager",
    "get_speculative_manager",
    "pre_request",
    "pre_request_with_tokens",
    "remove_speculative_entries",
    # 延迟预测模块
    "LatencyConfig",
    "LatencyPredictor",
    "LatencyScorer",
    "PredictedLatencyPlugin",
    "DefaultConfig",
    "DEFAULT_PREDICT_IN_PRODUCE",
    "LATENCY_DATA_PROVIDER_PLUGIN_TYPE",
]
