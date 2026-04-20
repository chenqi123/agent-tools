from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterator, List, Tuple

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - allows local tests without the SDK
    OpenAI = Any  # type: ignore[misc,assignment]


class OrchestratorStatus(Enum):
    PLANNING = 0
    EXECUTING = 1
    FINISH = 2


@dataclass
class OrchestratorResponse:
    next_speaker: str | None
    status: OrchestratorStatus
    context: List[Dict[str, str]]
    instruction: str | None
    plan: List[str]
    draft_candidates: List[Dict[str, Any]] = field(default_factory=list)
    draft_elapsed_ms: float | None = None


@dataclass
class OrchestratorConfig:
    routing_model: str
    preset: str
    flow_mode: str = "router"  # one of: router, retriever; retriever means retrieve top-k first, then dispatch top-1
    retriever_model: str = ""
    retriever_method: str = "auto"
    enable_task_assistant: bool = False
    disclosure_depth: int = 1
    guard_retry_limit: int = 3
    max_steps: int = 20
    emit_finish_message: bool = False
    routing_max_tokens: int = 220
    retriever_top_k: int = 1
    retriever_batch_size: int = 1
    retriever_max_tokens: int = 48
    retriever_trie_constrained_decoding_enabled: bool = False
    retriever_trie_constraint_allow_user_nodes: bool = False
    retriever_trie_constraint_max_candidates: int = 512
    retriever_trie_constraint_fallback_cid: str = "User.Chat"
    retriever_progressive_max_branch_choices: int = 3
    retriever_progressive_auto_expand_child_threshold: int = 3
    retriever_progressive_collapse_single_chain: bool = True
    retriever_progressive_max_collapse_steps: int = 8
    retriever_progressive_max_parallel_branches: int = 3
    retriever_progressive_enable_parallel_branches: bool = True
    retriever_progressive_auto_terminal_item_threshold: int = 12
    retriever_progressive_lexical_prefilter_min_children: int = 10
    retriever_progressive_lexical_prefilter_limit: int = 16
    retriever_progressive_branch_choice_slack: int = 1
    retriever_progressive_branch_candidate_slack: int = 1
    retriever_progressive_round_robin_branch_reduce: bool = True
    retriever_progressive_branch_max_tokens: int = 96
    retriever_progressive_item_max_tokens: int = 128
    prefix_audit_path: str = "orchestrator/output/llm_call_audit.jsonl"
    embedding_model: str = ""
    embedding_batch_size: int = 64


from .builtin_nodes import install_builtins
from .cid_tree import CIDTree
from .embedding_ranker import EmbeddingLeafRanker, OpenAIEmbeddingClient
from finder import build_finder_system_prompt
from .llm import LLMClient, load_prompt
from .core import RoutingEngine, NodeRuntime


def _render_prompt_template(template: str, **values: object) -> str:
    rendered = str(template or "")
    for key, value in values.items():
        rendered = rendered.replace("{" + str(key) + "}", str(value))
    return rendered


def _build_routing_system(
    node_runtime: NodeRuntime,
    config: OrchestratorConfig,
    routing_policy: str,
    tree_sketch: str,
) -> str:
    template = load_prompt("routing_system.md")
    root_children = node_runtime.serialize_root_subtree(config.disclosure_depth)
    routing_system = _render_prompt_template(
        template,
        tree_sketch=tree_sketch.strip() or "(no tree sketch)",
        root_children=root_children,
        disclosure_depth=max(1, config.disclosure_depth),
    )
    if routing_policy.strip():
        routing_system = routing_system + "\n\n# Scenario Routing Policy\n\n" + routing_policy.strip()
    return routing_system


def _build_retriever_system(
    node_runtime: NodeRuntime,
    config: OrchestratorConfig,
) -> str:
    return build_finder_system_prompt(
        top_k=max(1, int(config.retriever_top_k or 1)),
        tree_cid_hierarchy=node_runtime.serialize_draft_cid_tree(
            include_user_nodes=False,
            include_system_nodes=False,
            selection_level="leaf",
        ),
    )


class Orchestrator:
    def __init__(
        self,
        client: OpenAI,
        config: OrchestratorConfig,
        logger: logging.Logger | None = None,
        draft_client: OpenAI | None = None,
        embedding_client: OpenAI | None = None,
    ) -> None:
        self._check_config(client, config)
        self._logger = logger or logging.getLogger(__name__)
        self._cid_tree = CIDTree.from_yaml(config.preset, logger=self._logger)
        self._node_runtime = NodeRuntime(cid_tree=self._cid_tree)

        install_builtins(
            cid_tree=self._cid_tree,
            node_runtime=self._node_runtime,
            enable_task_assistant=config.enable_task_assistant,
        )

        embedding_ranker = None
        embedding_model = str(config.embedding_model or "").strip()
        if embedding_model:
            embedding_ranker = EmbeddingLeafRanker(
                cid_tree=self._cid_tree,
                embedding_client=OpenAIEmbeddingClient(
                    client=embedding_client if embedding_client is not None else client,
                    model=embedding_model,
                ),
                batch_size=max(1, int(config.embedding_batch_size or 64)),
            )

        self._engine = RoutingEngine(
            config=config,
            llm=LLMClient(client, log_io=False, logger=self._logger),
            draft_llm=LLMClient(draft_client, log_io=False, logger=self._logger) if draft_client is not None else None,
            node_runtime=self._node_runtime,
            embedding_ranker=embedding_ranker,
            logger=self._logger,
            routing_system=_build_routing_system(
                self._node_runtime,
                config,
                self._cid_tree.routing_policy,
                self._cid_tree.tree_sketch,
            ),
            retriever_system=_build_retriever_system(
                self._node_runtime,
                config,
            ),
        )

    def _check_config(self, client: OpenAI, config: OrchestratorConfig) -> None:
        if client is None:
            raise ValueError("client is required")
        if not isinstance(config, OrchestratorConfig):
            raise TypeError("config must be an OrchestratorConfig instance")
        if not isinstance(config.routing_model, str) or not config.routing_model.strip():
            raise ValueError("routing_model must be a non-empty string")
        if not isinstance(config.preset, str) or not config.preset.strip():
            raise ValueError("preset must be a non-empty string")
        if str(config.flow_mode or "router").strip().lower() not in {"router", "retriever"}:
            raise ValueError("flow_mode must be either 'router' or 'retriever'")
        if not isinstance(config.enable_task_assistant, bool):
            raise TypeError("enable_task_assistant must be a bool")
        if not isinstance(config.disclosure_depth, int) or config.disclosure_depth < 1:
            raise ValueError("disclosure_depth must be an integer >= 1")
        if not isinstance(config.guard_retry_limit, int) or config.guard_retry_limit < 0:
            raise ValueError("guard_retry_limit must be an integer >= 0")
        if not isinstance(config.max_steps, int) or config.max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")
        if not isinstance(config.emit_finish_message, bool):
            raise TypeError("emit_finish_message must be a bool")
        if not isinstance(config.routing_max_tokens, int) or config.routing_max_tokens < 1:
            raise ValueError("routing_max_tokens must be an integer >= 1")
        if not isinstance(config.retriever_top_k, int) or config.retriever_top_k < 1:
            raise ValueError("retriever_top_k must be an integer >= 1")
        if not isinstance(config.retriever_batch_size, int) or config.retriever_batch_size < 1:
            raise ValueError("retriever_batch_size must be an integer >= 1")
        if not isinstance(config.retriever_max_tokens, int) or config.retriever_max_tokens < 1:
            raise ValueError("retriever_max_tokens must be an integer >= 1")
        for name in (
            "retriever_progressive_max_branch_choices",
            "retriever_progressive_auto_expand_child_threshold",
            "retriever_progressive_max_collapse_steps",
            "retriever_progressive_max_parallel_branches",
            "retriever_progressive_auto_terminal_item_threshold",
            "retriever_progressive_lexical_prefilter_min_children",
            "retriever_progressive_lexical_prefilter_limit",
            "retriever_progressive_branch_choice_slack",
            "retriever_progressive_branch_candidate_slack",
            "retriever_progressive_branch_max_tokens",
            "retriever_progressive_item_max_tokens",
        ):
            value = getattr(config, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0")

    @property
    def node_runtime(self) -> NodeRuntime:
        return self._node_runtime

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    @property
    def cid_tree(self) -> CIDTree:
        return self._cid_tree

    def debug_system_prompts(self) -> List[Tuple[str, str]]:
        return [
            ("routing_system", self._engine.routing_system),
            ("retriever_system", self._engine.retriever_system),
        ]

    @property
    def flow_mode(self) -> str:
        return self._engine.flow_mode

    def retrieve_top_k(self, query: str | List[Dict[str, str]], *, top_k: int | None = None) -> List[Dict[str, object]]:
        return self._engine.retrieve_top_k(query, top_k=top_k)

    def reset(self) -> None:
        self._engine.reset_conversation()

    def __call__(self, messages: List[Dict[str, str]], sender: str | None = None) -> OrchestratorResponse:
        last_response: OrchestratorResponse | None = None
        for response in self.stream(messages, sender=sender):
            last_response = response
        if last_response is not None:
            return last_response
        return OrchestratorResponse(
            next_speaker=None,
            status=OrchestratorStatus.PLANNING,
            context=self._engine.public_context(),
            instruction=None,
            plan=self._engine.current_plan(),
        )

    def stream(
        self,
        messages: List[Dict[str, str]],
        sender: str | None = None,
        token_stream: bool = False,
    ) -> Iterator[OrchestratorResponse]:
        self._engine.reset_turn()
        sender_cid = self._engine.resolve_sender_cid(sender)
        self._engine.append_messages(messages, sender_cid=sender_cid)
        yield from self._engine.run(token_stream=token_stream)


__all__ = [
    "Orchestrator",
    "OrchestratorConfig",
    "OrchestratorResponse",
    "OrchestratorStatus",
]


def create_orchestrator(
    client: OpenAI,
    *,
    routing_model: str,
    preset: str,
    flow_mode: str = "router",
    retriever_model: str = "",
    retriever_method: str = "auto",
    logger: logging.Logger | None = None,
    enable_task_assistant: bool = True,
    disclosure_depth: int = 1,
    guard_retry_limit: int = 3,
    max_steps: int = 20,
    emit_finish_message: bool = False,
    routing_max_tokens: int = 220,
    retriever_top_k: int = 1,
    retriever_batch_size: int = 1,
    retriever_max_tokens: int = 48,
    retriever_trie_constrained_decoding_enabled: bool = False,
    retriever_trie_constraint_allow_user_nodes: bool = False,
    retriever_trie_constraint_max_candidates: int = 512,
    retriever_trie_constraint_fallback_cid: str = "User.Chat",
    prefix_audit_path: str = "orchestrator/output/llm_call_audit.jsonl",
    embedding_model: str = "",
    embedding_batch_size: int = 64,
    draft_client: OpenAI | None = None,
    embedding_client: OpenAI | None = None,
) -> Orchestrator:
    config = OrchestratorConfig(
        routing_model=routing_model,
        preset=preset,
        flow_mode=str(flow_mode or "router"),
        retriever_model=str(retriever_model or ""),
        retriever_method=str(retriever_method or "auto"),
        enable_task_assistant=enable_task_assistant,
        disclosure_depth=disclosure_depth,
        guard_retry_limit=guard_retry_limit,
        max_steps=max_steps,
        emit_finish_message=emit_finish_message,
        routing_max_tokens=routing_max_tokens,
        retriever_top_k=max(1, int(retriever_top_k)),
        retriever_batch_size=max(1, int(retriever_batch_size)),
        retriever_max_tokens=max(1, int(retriever_max_tokens)),
        retriever_trie_constrained_decoding_enabled=bool(retriever_trie_constrained_decoding_enabled),
        retriever_trie_constraint_allow_user_nodes=bool(retriever_trie_constraint_allow_user_nodes),
        retriever_trie_constraint_max_candidates=max(1, int(retriever_trie_constraint_max_candidates)),
        retriever_trie_constraint_fallback_cid=str(retriever_trie_constraint_fallback_cid or "User.Chat"),
        prefix_audit_path=prefix_audit_path,
        embedding_model=str(embedding_model or ""),
        embedding_batch_size=max(1, int(embedding_batch_size or 64)),
    )
    return Orchestrator(
        client=client,
        config=config,
        logger=logger,
        draft_client=draft_client,
        embedding_client=embedding_client,
    )


def _build_speculative_draft_system(
    node_runtime: NodeRuntime,
    config: OrchestratorConfig,
    routing_policy: str,
    tree_sketch: str,
) -> str:
    del routing_policy, tree_sketch
    return _build_retriever_system(node_runtime, config)
