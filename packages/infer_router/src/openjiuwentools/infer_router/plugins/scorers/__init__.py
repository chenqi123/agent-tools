"""Scorer 插件模块 - 提供各种评分器插件"""

from openjiuwentools.infer_router.plugins.scorers.composite_scorer import (
    CompositeScorer,
    WeightedCompositeScorer,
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
    "SpeculativeIndexer",
    "SpeculativeIndexerManager",
    "get_speculative_manager",
    "pre_request",
    "pre_request_with_tokens",
    "remove_speculative_entries",
]
