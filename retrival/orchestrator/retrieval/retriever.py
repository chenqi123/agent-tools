from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List, Sequence

from ..cid_tree import CIDTree
from ..llm import LLMClient
from finder import (
    EmbeddingClient,
    EmbeddingIndex,
    Finder,
    FinderConfig,
    HybridFinderConfig,
    ProgressiveFinderConfig,
    ProgressiveFinderResult,
    RetrieverChoice,
)
from ..utils.naming import to_pascal_case

if TYPE_CHECKING:
    from ..core.runtime import NodeRuntime


@dataclass(frozen=True)
class RetrieverConfig:
    method: str = "auto"
    top_k: int = 1
    batch_size: int = 1
    max_tokens: int = 48
    trie_constrained_decoding_enabled: bool = False
    trie_constraint_allow_user_nodes: bool = True
    trie_constraint_max_candidates: int = 512
    trie_constraint_fallback_cid: str = "User.Chat"
    progressive_max_branch_choices: int = 3
    progressive_auto_expand_child_threshold: int = 3
    progressive_collapse_single_chain: bool = True
    progressive_max_collapse_steps: int = 8
    progressive_max_parallel_branches: int = 3
    progressive_enable_parallel_branches: bool = True
    progressive_auto_terminal_item_threshold: int = 12
    progressive_lexical_prefilter_min_children: int = 10
    progressive_lexical_prefilter_limit: int = 16
    progressive_branch_choice_slack: int = 1
    progressive_branch_candidate_slack: int = 1
    progressive_round_robin_branch_reduce: bool = True
    progressive_branch_max_tokens: int = 96
    progressive_item_max_tokens: int = 128


@dataclass
class RetrieverResult:
    candidate_records: List[Dict[str, object]]
    summary_lines: List[str]
    selected_cid: str | None
    selected_rank: int
    raw_outputs: List[str]
    request_messages: List[Dict[str, str]]
    elapsed_ms: float = 0.0


class CIDTreeTopKRetriever:
    """
    Adapter from the generic top-k retriever to CIDTree leaf selection.
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        node_runtime: "NodeRuntime",
        system_prompt: str,
        config: RetrieverConfig,
        embedding_client: EmbeddingClient | None = None,
        embedding_index: EmbeddingIndex | None = None,
        debug_event_hook: Callable[[Dict[str, object]], None] | None = None,
        prefix_audit_hook: Callable[[str, str, List[Dict[str, str]]], None] | None = None,
        before_llm_call_hook: Callable[[], None] | None = None,
    ) -> None:
        self._node_runtime = node_runtime
        self._config = config
        self._retriever = Finder(
            llm=llm,
            embedding_client=embedding_client,
            embedding_index=embedding_index,
            config=FinderConfig(
                method=config.method,
                top_k=config.top_k,
                progressive=ProgressiveFinderConfig(
                    top_k=config.top_k,
                    batch_size=config.batch_size,
                    max_tokens=config.max_tokens,
                    trie_constrained_decoding_enabled=config.trie_constrained_decoding_enabled,
                    trie_constraint_allow_user_nodes=config.trie_constraint_allow_user_nodes,
                    trie_constraint_max_candidates=config.trie_constraint_max_candidates,
                    trie_constraint_fallback_payload=config.trie_constraint_fallback_cid,
                    max_branch_choices=config.progressive_max_branch_choices,
                    auto_expand_child_threshold=config.progressive_auto_expand_child_threshold,
                    collapse_single_chain=config.progressive_collapse_single_chain,
                    max_collapse_steps=config.progressive_max_collapse_steps,
                    max_parallel_branches=config.progressive_max_parallel_branches,
                    enable_parallel_branches=config.progressive_enable_parallel_branches,
                    auto_terminal_item_threshold=config.progressive_auto_terminal_item_threshold,
                    lexical_prefilter_min_children=config.progressive_lexical_prefilter_min_children,
                    lexical_prefilter_limit=config.progressive_lexical_prefilter_limit,
                    branch_choice_slack=config.progressive_branch_choice_slack,
                    branch_candidate_slack=config.progressive_branch_candidate_slack,
                    round_robin_branch_reduce=config.progressive_round_robin_branch_reduce,
                    branch_max_tokens=config.progressive_branch_max_tokens,
                    item_max_tokens=config.progressive_item_max_tokens,
                ),
                hybrid=HybridFinderConfig(
                    coarse_top_k=max(config.top_k, min(max(10, config.top_k * 5), config.trie_constraint_max_candidates)),
                    fine_top_k=config.top_k,
                    topk_config=ProgressiveFinderConfig(
                        top_k=config.top_k,
                        batch_size=config.batch_size,
                        max_tokens=config.max_tokens,
                        trie_constrained_decoding_enabled=config.trie_constrained_decoding_enabled,
                        trie_constraint_allow_user_nodes=config.trie_constraint_allow_user_nodes,
                        trie_constraint_max_candidates=config.trie_constraint_max_candidates,
                        trie_constraint_fallback_payload=config.trie_constraint_fallback_cid,
                        max_branch_choices=config.progressive_max_branch_choices,
                        auto_expand_child_threshold=config.progressive_auto_expand_child_threshold,
                        collapse_single_chain=config.progressive_collapse_single_chain,
                        max_collapse_steps=config.progressive_max_collapse_steps,
                        max_parallel_branches=config.progressive_max_parallel_branches,
                        enable_parallel_branches=config.progressive_enable_parallel_branches,
                        auto_terminal_item_threshold=config.progressive_auto_terminal_item_threshold,
                        lexical_prefilter_min_children=config.progressive_lexical_prefilter_min_children,
                        lexical_prefilter_limit=config.progressive_lexical_prefilter_limit,
                        branch_choice_slack=config.progressive_branch_choice_slack,
                        branch_candidate_slack=config.progressive_branch_candidate_slack,
                        round_robin_branch_reduce=config.progressive_round_robin_branch_reduce,
                        branch_max_tokens=config.progressive_branch_max_tokens,
                        item_max_tokens=config.progressive_item_max_tokens,
                    ),
                ),
            ),
            debug_event_hook=debug_event_hook,
            prefix_audit_hook=prefix_audit_hook,
            before_llm_call_hook=before_llm_call_hook,
        )
        self._prefix_audit_hook = prefix_audit_hook
        self._before_llm_call_hook = before_llm_call_hook
        self._system_prompt = str(system_prompt or "")

    def refresh_system_prompt(self, system_prompt: str) -> None:
        self._system_prompt = str(system_prompt or "")

    def retrieve_top_k(
        self,
        *,
        model: str,
        query: str | Sequence[Dict[str, str]],
        top_k: int | None = None,
    ) -> RetrieverResult:
        result = self._retriever.retrieve_top_k(
            model=model,
            query=query,
            choices=self._draft_leaf_choices(),
            resolve_candidate=self._resolve_candidate_to_leaf_cid,
            system_prompt=self._system_prompt,
            top_k=top_k,
        )
        return self._adapt_result(result)

    def _adapt_result(self, result: ProgressiveFinderResult) -> RetrieverResult:
        candidate_records: List[Dict[str, object]] = []
        for item in result.candidate_records:
            record = dict(item)
            record["resolved_cid"] = record.pop("resolved_payload", "")
            if "choice_id" in record:
                record["llm_id"] = record.pop("choice_id")
            candidate_records.append(record)
        return RetrieverResult(
            candidate_records=candidate_records,
            summary_lines=list(result.summary_lines),
            selected_cid=result.selected_payload,
            selected_rank=result.selected_rank,
            raw_outputs=list(result.raw_outputs),
            request_messages=[dict(item) for item in result.request_messages],
            elapsed_ms=result.elapsed_ms,
        )

    def _resolve_candidate_to_leaf_cid(self, raw_candidate: str, choice_id_to_payload: Dict[str, str]) -> str:
        raw = str(raw_candidate or "").strip().strip("`").strip("<>").strip()
        if not raw:
            return ""
        extracted = CIDTree.extract_cid_from_text(raw.replace("/", "."))
        candidate = self._strip_root_alias(extracted or raw)
        if not candidate:
            return ""

        path_match = self._node_runtime.resolve_cid_from_name_path(candidate)
        if path_match and self._is_selectable_leaf(path_match):
            return path_match

        llm_match = choice_id_to_payload.get(candidate) or choice_id_to_payload.get(to_pascal_case(candidate))
        if llm_match and self._is_selectable_leaf(llm_match):
            return llm_match

        leaf_name_matches = self._node_runtime.resolve_leaf_cids_from_name(candidate)
        if len(leaf_name_matches) == 1 and self._is_selectable_leaf(leaf_name_matches[0]):
            return leaf_name_matches[0]

        try:
            parsed = CIDTree.parse_cid(candidate)
        except Exception:
            return ""
        parsed_cid = parsed.to_str()
        if self._is_selectable_leaf(parsed_cid):
            return parsed_cid
        return ""

    def _is_selectable_leaf(self, cid: str) -> bool:
        return self._node_runtime.is_leaf(cid)

    @staticmethod
    def _strip_root_alias(value: str) -> str:
        trimmed = (value or "").strip()
        if trimmed.upper() == "ROOT":
            return ""
        if trimmed.upper().startswith("ROOT."):
            return trimmed[5:]
        return trimmed

    def _draft_leaf_choices(self) -> List[RetrieverChoice]:
        return [
            RetrieverChoice(
                choice_id=str(choice.llm_id),
                payload=str(choice.cid),
                description=str(choice.description),
            )
            for choice in self._node_runtime.list_draft_leaf_choices(
                include_user_nodes=self._config.trie_constraint_allow_user_nodes,
                include_system_nodes=False,
                max_candidates=self._config.trie_constraint_max_candidates,
                selection_level="leaf",
            )
        ]
