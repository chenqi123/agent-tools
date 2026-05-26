"""Scorer 插件模块 - 提供各种评分器插件"""

from openjiuwentools.infer_router.plugins.scorers.composite_scorer import (
    CompositeScorer,
    WeightedCompositeScorer,
    create_composite_scorer,
    create_weighted_composite_scorer,
)
from openjiuwentools.infer_router.plugins.scorers.speculative_indexer import (
    SpeculativeIndexer,
    SpeculativeIndexerManager,
    get_speculative_manager,
    pre_request,
    pre_request_with_tokens,
    remove_speculative_entries,
)

__all__ = [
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
]
