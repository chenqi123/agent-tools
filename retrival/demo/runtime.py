from __future__ import annotations

import logging
from typing import Any

from config import (
    DEMO_FINDER_METHOD,
    DEMO_FINDER_ALLOW_USER_NODES,
    DEMO_PROGRESSIVE_AUTO_EXPAND_CHILD_THRESHOLD,
    DEMO_PROGRESSIVE_AUTO_TERMINAL_ITEM_THRESHOLD,
    DEMO_FINDER_BATCH_SIZE,
    DEMO_PROGRESSIVE_BRANCH_CANDIDATE_SLACK,
    DEMO_PROGRESSIVE_BRANCH_CHOICE_SLACK,
    DEMO_PROGRESSIVE_BRANCH_MAX_TOKENS,
    DEMO_PROGRESSIVE_COLLAPSE_SINGLE_CHAIN,
    DEMO_FINDER_ENABLE_TRIE_CONSTRAINED_DECODING,
    DEMO_FINDER_FALLBACK_CID,
    DEMO_FINDER_LLM_BASE_URL,
    DEMO_FINDER_LLM_MODEL,
    DEMO_FINDER_MAX_CANDIDATES,
    DEMO_FINDER_MAX_TOKENS,
    DEMO_FINDER_TOP_K,
    DEMO_FLOW_MODE,
    DEMO_INDEX_DIR,
    DEMO_PROGRESSIVE_ENABLE_PARALLEL_BRANCHES,
    DEMO_PROGRESSIVE_ITEM_MAX_TOKENS,
    DEMO_PROGRESSIVE_LEXICAL_PREFILTER_LIMIT,
    DEMO_PROGRESSIVE_LEXICAL_PREFILTER_MIN_CHILDREN,
    DEMO_PROGRESSIVE_MAX_BRANCH_CHOICES,
    DEMO_PROGRESSIVE_MAX_COLLAPSE_STEPS,
    DEMO_PROGRESSIVE_MAX_PARALLEL_BRANCHES,
    DEMO_PROGRESSIVE_ROUND_ROBIN_BRANCH_REDUCE,
    DEMO_ROUTER_MODEL,
    DEFAULT_NODES_YAML,
    EMBEDDING_API_BASE_URL,
    EMBEDDING_API_KEY,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    MODEL_API_BASE_URL,
    MODEL_API_KEY,
)

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover - runtime dependency guard
    OpenAI = None  # type: ignore[assignment]
    _OPENAI_IMPORT_ERROR = exc
else:
    _OPENAI_IMPORT_ERROR = None
from .llm_trace import DemoLLMTracePrinter, TracingOpenAIClient
from .mock_workers import register_all_mock_workers
from orchestrator.orchestrator import Orchestrator, OrchestratorConfig


_DEMO_ENABLE_TASK_ASSISTANT = False
_DEMO_DISCLOSURE_DEPTH = 5
_DEMO_GUARD_RETRY_LIMIT = 3
_DEMO_MAX_STEPS = 12
_DEMO_ROUTING_MAX_TOKENS = 220
def build_demo_runtime(
    logger: logging.Logger | None = None,
    *,
    trace_printer: DemoLLMTracePrinter | None = None,
    preset: str | None = None,
) -> tuple[Orchestrator, Any, Any]:
    if OpenAI is None:
        raise RuntimeError("The 'openai' package is required to run the examples") from _OPENAI_IMPORT_ERROR
    if not MODEL_API_KEY:
        raise RuntimeError("Set MODEL_API_KEY in config.py before running the examples")
    embedding_api_key = str(EMBEDDING_API_KEY or MODEL_API_KEY or "").strip()
    if EMBEDDING_MODEL and not embedding_api_key:
        raise RuntimeError("Set EMBEDDING_API_KEY or MODEL_API_KEY in config.py before using embedding retrieval")

    client = OpenAI(base_url=MODEL_API_BASE_URL, api_key=MODEL_API_KEY)
    flow_mode = str(DEMO_FLOW_MODE or "router").strip().lower()
    draft_client = None
    if flow_mode == "retriever":
        draft_client = OpenAI(base_url=DEMO_FINDER_LLM_BASE_URL or MODEL_API_BASE_URL, api_key=MODEL_API_KEY)
    embedding_client = None
    if EMBEDDING_MODEL:
        embedding_client = OpenAI(
            base_url=EMBEDDING_API_BASE_URL or MODEL_API_BASE_URL,
            api_key=embedding_api_key,
        )
        if trace_printer is not None:
            client = TracingOpenAIClient(client, trace_printer)
        if draft_client is not None:
            draft_client = TracingOpenAIClient(draft_client, trace_printer)
        if embedding_client is not None:
            embedding_client = TracingOpenAIClient(embedding_client, trace_printer)

    orchestrator_config = OrchestratorConfig(
        routing_model=DEMO_ROUTER_MODEL,
        preset=preset or DEFAULT_NODES_YAML,
        flow_mode=flow_mode,
        retriever_model=DEMO_FINDER_LLM_MODEL,
        retriever_method=DEMO_FINDER_METHOD,
        enable_task_assistant=_DEMO_ENABLE_TASK_ASSISTANT,
        disclosure_depth=_DEMO_DISCLOSURE_DEPTH,
        guard_retry_limit=_DEMO_GUARD_RETRY_LIMIT,
        max_steps=max(1, int(_DEMO_MAX_STEPS or 1)),
        routing_max_tokens=_DEMO_ROUTING_MAX_TOKENS,
        retriever_top_k=DEMO_FINDER_TOP_K,
        retriever_batch_size=DEMO_FINDER_BATCH_SIZE,
        retriever_max_tokens=DEMO_FINDER_MAX_TOKENS,
        retriever_trie_constrained_decoding_enabled=DEMO_FINDER_ENABLE_TRIE_CONSTRAINED_DECODING,
        retriever_trie_constraint_allow_user_nodes=DEMO_FINDER_ALLOW_USER_NODES,
        retriever_trie_constraint_max_candidates=DEMO_FINDER_MAX_CANDIDATES,
        retriever_trie_constraint_fallback_cid=DEMO_FINDER_FALLBACK_CID,
        retriever_progressive_max_branch_choices=DEMO_PROGRESSIVE_MAX_BRANCH_CHOICES,
        retriever_progressive_auto_expand_child_threshold=DEMO_PROGRESSIVE_AUTO_EXPAND_CHILD_THRESHOLD,
        retriever_progressive_collapse_single_chain=DEMO_PROGRESSIVE_COLLAPSE_SINGLE_CHAIN,
        retriever_progressive_max_collapse_steps=DEMO_PROGRESSIVE_MAX_COLLAPSE_STEPS,
        retriever_progressive_max_parallel_branches=DEMO_PROGRESSIVE_MAX_PARALLEL_BRANCHES,
        retriever_progressive_enable_parallel_branches=DEMO_PROGRESSIVE_ENABLE_PARALLEL_BRANCHES,
        retriever_progressive_auto_terminal_item_threshold=DEMO_PROGRESSIVE_AUTO_TERMINAL_ITEM_THRESHOLD,
        retriever_progressive_lexical_prefilter_min_children=DEMO_PROGRESSIVE_LEXICAL_PREFILTER_MIN_CHILDREN,
        retriever_progressive_lexical_prefilter_limit=DEMO_PROGRESSIVE_LEXICAL_PREFILTER_LIMIT,
        retriever_progressive_branch_choice_slack=DEMO_PROGRESSIVE_BRANCH_CHOICE_SLACK,
        retriever_progressive_branch_candidate_slack=DEMO_PROGRESSIVE_BRANCH_CANDIDATE_SLACK,
        retriever_progressive_round_robin_branch_reduce=DEMO_PROGRESSIVE_ROUND_ROBIN_BRANCH_REDUCE,
        retriever_progressive_branch_max_tokens=DEMO_PROGRESSIVE_BRANCH_MAX_TOKENS,
        retriever_progressive_item_max_tokens=DEMO_PROGRESSIVE_ITEM_MAX_TOKENS,
        embedding_model=EMBEDDING_MODEL,
        embedding_batch_size=EMBEDDING_BATCH_SIZE,
    )
    orchestrator = Orchestrator(
        client=client,
        config=orchestrator_config,
        logger=logger,
        draft_client=draft_client,
        embedding_client=embedding_client,
    )
    register_all_mock_workers(orchestrator.node_runtime)
    return orchestrator, orchestrator.node_runtime, orchestrator.cid_tree


def runtime_signature() -> tuple[Any, ...]:
    return (
        MODEL_API_KEY,
        MODEL_API_BASE_URL,
        DEMO_FLOW_MODE,
        DEMO_FINDER_METHOD,
        DEMO_ROUTER_MODEL,
        DEMO_FINDER_LLM_BASE_URL,
        DEMO_FINDER_LLM_MODEL,
        _DEMO_DISCLOSURE_DEPTH,
        _DEMO_MAX_STEPS,
        _DEMO_ROUTING_MAX_TOKENS,
        DEMO_FINDER_MAX_TOKENS,
        DEMO_FINDER_ENABLE_TRIE_CONSTRAINED_DECODING,
        DEMO_FINDER_ALLOW_USER_NODES,
        DEMO_FINDER_MAX_CANDIDATES,
        DEMO_FINDER_FALLBACK_CID,
        DEMO_FINDER_TOP_K,
        DEMO_FINDER_BATCH_SIZE,
        DEMO_PROGRESSIVE_MAX_BRANCH_CHOICES,
        DEMO_PROGRESSIVE_AUTO_EXPAND_CHILD_THRESHOLD,
        DEMO_PROGRESSIVE_COLLAPSE_SINGLE_CHAIN,
        DEMO_PROGRESSIVE_MAX_COLLAPSE_STEPS,
        DEMO_PROGRESSIVE_MAX_PARALLEL_BRANCHES,
        DEMO_PROGRESSIVE_ENABLE_PARALLEL_BRANCHES,
        DEMO_PROGRESSIVE_AUTO_TERMINAL_ITEM_THRESHOLD,
        DEMO_PROGRESSIVE_LEXICAL_PREFILTER_MIN_CHILDREN,
        DEMO_PROGRESSIVE_LEXICAL_PREFILTER_LIMIT,
        DEMO_PROGRESSIVE_BRANCH_CHOICE_SLACK,
        DEMO_PROGRESSIVE_BRANCH_CANDIDATE_SLACK,
        DEMO_PROGRESSIVE_ROUND_ROBIN_BRANCH_REDUCE,
        DEMO_PROGRESSIVE_BRANCH_MAX_TOKENS,
        DEMO_PROGRESSIVE_ITEM_MAX_TOKENS,
        str(DEMO_INDEX_DIR),
        EMBEDDING_API_BASE_URL,
        EMBEDDING_API_KEY,
        EMBEDDING_MODEL,
        EMBEDDING_BATCH_SIZE,
    )
