from __future__ import annotations

import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Dict, List, Protocol, Sequence

from .bm25 import BM25Document, BM25Finder, BM25FinderConfig, build_bm25_document_text, normalize_query_text as normalize_bm25_query_text


_FROM_PREFIX_RE = re.compile(r"^\s*From\s+[^:]+:\s*", re.IGNORECASE)


class CompletionClient(Protocol):
    def complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: int | None = None,
        stop_sequences: List[str] | None = None,
        extra_body_override: Dict[str, Any] | None = None,
        n: int = 1,
        request_timeout: float | None = None,
    ) -> List[str]: ...


@dataclass(frozen=True)
class FinderItem:
    item_id: str
    payload: str
    label: str = ""
    description: str = ""


@dataclass(frozen=True)
class RetrieverChoice:
    choice_id: str
    payload: str
    description: str = ""


@dataclass(frozen=True)
class FinderNode:
    node_id: str
    label: str
    description: str = ""
    children: tuple["FinderNode", ...] = ()
    items: tuple[FinderItem, ...] = ()


@dataclass(frozen=True)
class FinderTraceEvent:
    event_type: str
    node_id: str
    depth: int
    detail: Dict[str, object] = field(default_factory=dict)


@dataclass
class FinderTrace:
    events: List[FinderTraceEvent] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, event_type: str, *, node_id: str, depth: int, detail: Dict[str, object] | None = None) -> None:
        payload = dict(detail or {})
        with self._lock:
            self.events.append(FinderTraceEvent(event_type=event_type, node_id=node_id, depth=depth, detail=payload))


@dataclass(frozen=True)
class FinderCandidate:
    rank: int
    item_id: str
    payload: str
    branch_path: tuple[str, ...]
    label: str = ""
    description: str = ""


@dataclass(frozen=True)
class _FinderNodeStats:
    subtree_item_count: int = 0
    subtree_depth: int = 0


@dataclass(frozen=True)
class ProgressiveFinderConfig:
    top_k: int = 5
    batch_size: int = 1
    max_tokens: int = 48
    trie_constrained_decoding_enabled: bool = False
    trie_constraint_allow_user_nodes: bool = True
    trie_constraint_max_candidates: int = 512
    trie_constraint_fallback_payload: str = ""
    max_branch_choices: int = 3
    auto_expand_child_threshold: int = 3
    collapse_single_chain: bool = True
    max_collapse_steps: int = 8
    max_parallel_branches: int = 3
    enable_parallel_branches: bool = True
    auto_terminal_item_threshold: int = 12
    lexical_prefilter_min_children: int = 10
    lexical_prefilter_limit: int = 16
    branch_choice_slack: int = 1
    branch_candidate_slack: int = 1
    round_robin_branch_reduce: bool = True
    branch_max_tokens: int = 96
    item_max_tokens: int = 128
    request_timeout: float | None = None


@dataclass
class ProgressiveFinderResult:
    candidates: List[FinderCandidate]
    trace: FinderTrace
    candidate_records: List[Dict[str, object]] = field(default_factory=list)
    summary_lines: List[str] = field(default_factory=list)
    selected_payload: str | None = None
    selected_rank: int = -1
    raw_outputs: List[str] = field(default_factory=list)
    request_messages: List[Dict[str, str]] = field(default_factory=list)
    elapsed_ms: float = 0.0


def _format_sender_message(sender: str, message: str) -> str:
    text = str(message or "").strip()
    if not text:
        return ""
    if _FROM_PREFIX_RE.match(text):
        return text
    sender_text = str(sender or "User").strip() or "User"
    return f"From {sender_text}: {text}"


def _normalize_query_messages(query: str | Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    if isinstance(query, str):
        text = _format_sender_message("User", query)
        return [{"role": "user", "content": text or "From User: (empty)"}]

    lines: List[str] = []
    for message in query:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user").strip().lower()
        content = str(message.get("content") or "").strip()
        if not content or role == "system":
            continue
        if role == "assistant":
            sender = "Assistant"
        elif role == "user":
            sender = "User"
        else:
            sender = role[:1].upper() + role[1:] if role else "Runtime"
        lines.append(_format_sender_message(sender, content))
    if not lines:
        return [{"role": "user", "content": "From User: (empty)"}]
    return [{"role": "user", "content": "\n".join(lines)}]


def _merged_extra_body(extra_body_override: Dict[str, Any] | None = None) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        "thinking": {"type": "disabled"},
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0.0,
        "top_p": 1.0,
    }
    if not extra_body_override:
        return merged
    for key, value in extra_body_override.items():
        if key == "thinking" and isinstance(value, dict) and isinstance(merged.get("thinking"), dict):
            nested = dict(merged["thinking"])
            nested.update(value)
            merged["thinking"] = nested
            continue
        if key == "chat_template_kwargs" and isinstance(value, dict) and isinstance(merged.get("chat_template_kwargs"), dict):
            nested = dict(merged["chat_template_kwargs"])
            nested.update(value)
            merged["chat_template_kwargs"] = nested
            continue
        merged[key] = value
    return merged


def _build_node_selection_prompt(*, node: FinderNode, top_k: int) -> str:
    lines = [
        "/no_think",
        "你是一个 finder，只负责从当前层的 category 中继续下钻选择。",
        "你只根据当前节点的直接子节点做判断，不做规划，不输出解释。",
        f"当前节点: {node.label} ({node.node_id})",
    ]
    if node.description:
        lines.append(f"当前节点描述: {node.description}")
    lines.extend(
        [
            "",
            "规则:",
            f"- 从下列子节点中选出最相关的 {top_k} 个 category。",
            "- 每行只输出 1 个 node id。",
            "- 只能输出列表中的 node id。",
            "- 不要输出编号、解释、JSON、Markdown 或额外文本。",
            "",
            "可选子节点:",
        ]
    )
    for child in node.children:
        detail = f": {child.description}" if child.description else ""
        lines.append(f"- {child.node_id} | {child.label}{detail}")
    return "\n".join(lines)


def _build_item_selection_prompt(*, node: FinderNode, items: Sequence[FinderItem], top_k: int) -> str:
    lines = [
        "/no_think",
        "你是一个 finder，只负责从当前候选中选出最适合执行用户请求的 item。",
        f"当前节点: {node.label} ({node.node_id})",
    ]
    if node.description:
        lines.append(f"当前节点描述: {node.description}")
    lines.extend(
        [
            "",
            "规则:",
            f"- 从下列 item 中选出最相关的 {top_k} 个。",
            "- 每行只输出 1 个 item id。",
            "- 只能输出列表中的 item id。",
            "- 不要输出编号、解释、JSON、Markdown 或额外文本。",
            "",
            "候选 item:",
        ]
    )
    for item in items:
        label = item.label or item.item_id
        detail = f": {item.description}" if item.description else ""
        lines.append(f"- {item.item_id} | {label}{detail}")
    return "\n".join(lines)


class ProgressiveFinder:
    def __init__(
        self,
        *,
        llm: CompletionClient,
        config: ProgressiveFinderConfig | None = None,
        debug_event_hook: Any | None = None,
    ) -> None:
        self._llm = llm
        self._config = config or ProgressiveFinderConfig()
        self._debug_event_hook = debug_event_hook
        self._node_stats_cache: Dict[int, _FinderNodeStats] = {}
        self._node_stats_lock = threading.Lock()

    def retrieve_top_k(
        self,
        *,
        model: str,
        query: str | Sequence[Dict[str, str]],
        choices: Sequence[RetrieverChoice],
        resolve_candidate: Callable[[str, Dict[str, str]], str],
        system_prompt: str,
        top_k: int | None = None,
        prefix_audit_hook: Callable[[str, str, List[Dict[str, str]]], None] | None = None,
        before_llm_call_hook: Callable[[], None] | None = None,
    ) -> ProgressiveFinderResult:
        started = perf_counter()
        with self._node_stats_lock:
            self._node_stats_cache = {}
        resolved_top_k = max(1, int(top_k if top_k is not None else self._config.top_k))
        query_messages = _normalize_query_messages(query)
        messages = [{"role": "system", "content": str(system_prompt or "")}] + query_messages
        if prefix_audit_hook is not None:
            prefix_audit_hook("retriever", model, messages)
        self._record_debug_event(
            {
                "type": "progressive_action",
                "phase": "disclose_candidates",
                "model": model,
                "choice_count": len(choices),
                "top_k": resolved_top_k,
                "batch_size": int(self._config.batch_size),
                "trie_constrained_decoding_enabled": bool(self._config.trie_constrained_decoding_enabled),
            }
        )
        root = FinderNode(
            node_id="flat_root",
            label="Flat Root",
            items=tuple(
                FinderItem(
                    item_id=str(choice.choice_id),
                    payload=str(choice.payload),
                    label=str(choice.choice_id),
                    description=str(choice.description or ""),
                )
                for choice in choices
            ),
        )
        trace = FinderTrace()
        result = self._select_items(
            model=model,
            query_messages=query_messages,
            node=root,
            depth=0,
            top_k=resolved_top_k,
            trace=trace,
            branch_path=(root.node_id,),
            allowed_payloads={str(choice.choice_id): str(choice.payload) for choice in choices},
            resolve_candidate=resolve_candidate,
            system_prompt_override=str(system_prompt or ""),
            before_llm_call_hook=before_llm_call_hook,
        )
        trace.record("search_complete", node_id=root.node_id, depth=0, detail={"candidate_count": len(result.candidates), "top_k": resolved_top_k})
        self._record_debug_event(
            {
                "type": "progressive_action",
                "phase": "selection_complete",
                "model": model,
                "candidate_count": len(result.candidate_records),
                "valid_candidate_count": len(result.candidates),
                "selected_payload": result.selected_payload,
                "selected_rank": result.selected_rank,
            }
        )
        result.trace = trace
        result.request_messages = messages
        result.elapsed_ms = round((perf_counter() - started) * 1000, 2)
        return result

    def search(
        self,
        *,
        model: str,
        query: str | Sequence[Dict[str, str]],
        root: FinderNode,
        top_k: int | None = None,
    ) -> ProgressiveFinderResult:
        started = perf_counter()
        with self._node_stats_lock:
            self._node_stats_cache = {}
        resolved_top_k = max(1, int(top_k if top_k is not None else self._config.top_k))
        query_messages = _normalize_query_messages(query)
        trace = FinderTrace()
        candidates = self._search_node(
            model=model,
            query_messages=query_messages,
            node=root,
            depth=0,
            top_k=resolved_top_k,
            trace=trace,
            branch_path=(root.node_id,),
        )
        ranked = [
            FinderCandidate(
                rank=index,
                item_id=candidate.item_id,
                payload=candidate.payload,
                branch_path=candidate.branch_path,
                label=candidate.label,
                description=candidate.description,
            )
            for index, candidate in enumerate(self._dedupe_candidates(candidates)[:resolved_top_k], start=1)
        ]
        trace.record(
            "search_complete",
            node_id=root.node_id,
            depth=0,
            detail={"candidate_count": len(ranked), "top_k": resolved_top_k},
        )
        return ProgressiveFinderResult(
            candidates=ranked,
            trace=trace,
            candidate_records=[
                {
                    "rank": candidate.rank,
                    "raw_output": candidate.item_id,
                    "resolved_payload": candidate.payload,
                    "valid": True,
                    "selected": candidate.rank == 1,
                    "choice_id": candidate.item_id,
                }
                for candidate in ranked
            ],
            summary_lines=[
                f"{candidate.rank}. {candidate.item_id} -> {candidate.payload} (ok)"
                for candidate in ranked
            ],
            selected_payload=ranked[0].payload if ranked else None,
            selected_rank=ranked[0].rank if ranked else -1,
            raw_outputs=[],
            request_messages=query_messages,
            elapsed_ms=round((perf_counter() - started) * 1000, 2),
        )

    def _search_node(
        self,
        *,
        model: str,
        query_messages: List[Dict[str, str]],
        node: FinderNode,
        depth: int,
        top_k: int,
        trace: FinderTrace,
        branch_path: tuple[str, ...],
    ) -> List[FinderCandidate]:
        current_node, collapsed = self._collapse_unique_chain(node)
        if collapsed:
            trace.record(
                "disclosure_decision",
                node_id=current_node.node_id,
                depth=depth,
                detail={"mode": "collapse_single_chain", "collapsed_node_ids": collapsed},
            )
        children = list(current_node.children)
        if children:
            stats = self._analyze_node(current_node)
            if (
                len(children) == 1
                and 0 < self._config.auto_terminal_item_threshold
                and stats.subtree_item_count <= max(1, int(self._config.auto_terminal_item_threshold))
            ):
                collected_items = self._collect_subtree_items(current_node, branch_path[:-1] + (current_node.node_id,))
                if collected_items:
                    trace.record(
                        "disclosure_decision",
                        node_id=current_node.node_id,
                        depth=depth,
                        detail={
                            "mode": "expose_subtree_items",
                            "subtree_item_count": stats.subtree_item_count,
                            "subtree_depth": stats.subtree_depth,
                        },
                    )
                    return self._select_items(
                        model=model,
                        query_messages=query_messages,
                        node=current_node,
                        depth=depth,
                        top_k=top_k,
                        trace=trace,
                        branch_path=branch_path[:-1] + (current_node.node_id,),
                        items=[item for item, _ in collected_items],
                        item_paths={item.item_id: item_path for item, item_path in collected_items},
                    )
            if len(children) <= self._config.auto_expand_child_threshold:
                trace.record(
                    "disclosure_decision",
                    node_id=current_node.node_id,
                    depth=depth,
                    detail={"mode": "auto_expand_children", "child_count": len(children)},
                )
                selected_children = children[: max(1, int(top_k))]
            else:
                branch_limit = self._resolve_branch_limit(child_count=len(children), top_k=top_k)
                candidate_children = self._prefilter_children(
                    query_messages=query_messages,
                    node=current_node,
                    children=children,
                    depth=depth,
                    branch_limit=branch_limit,
                    trace=trace,
                )
                branch_limit = min(
                    len(candidate_children),
                    branch_limit,
                )
                trace.record(
                    "disclosure_decision",
                    node_id=current_node.node_id,
                    depth=depth,
                    detail={
                        "mode": "llm_select_children",
                        "child_count": len(children),
                        "candidate_child_count": len(candidate_children),
                        "branch_limit": branch_limit,
                    },
                )
                selected_children = self._select_children(
                    model=model,
                    query_messages=query_messages,
                    node=current_node,
                    children=candidate_children,
                    depth=depth,
                    top_k=branch_limit,
                    trace=trace,
                )
            if selected_children:
                return self._search_children(
                    model=model,
                    query_messages=query_messages,
                    node=current_node,
                    selected_children=selected_children,
                    depth=depth,
                    top_k=top_k,
                    trace=trace,
                    branch_path=branch_path,
                )
        trace.record(
            "disclosure_decision",
            node_id=current_node.node_id,
            depth=depth,
            detail={"mode": "expose_terminal_items", "item_count": len(current_node.items)},
        )
        return self._select_items(
            model=model,
            query_messages=query_messages,
            node=current_node,
            depth=depth,
            top_k=top_k,
            trace=trace,
            branch_path=branch_path[:-1] + (current_node.node_id,),
        )

    def _search_children(
        self,
        *,
        model: str,
        query_messages: List[Dict[str, str]],
        node: FinderNode,
        selected_children: List[FinderNode],
        depth: int,
        top_k: int,
        trace: FinderTrace,
        branch_path: tuple[str, ...],
    ) -> List[FinderCandidate]:
        child_ids = [child.node_id for child in selected_children]
        trace.record(
            "branch_fork",
            node_id=node.node_id,
            depth=depth,
            detail={
                "selected_child_ids": child_ids,
                "parallel": len(selected_children) > 1 and self._config.enable_parallel_branches,
                "branch_top_k": self._resolve_branch_top_k(top_k=top_k, branch_count=len(selected_children)),
            },
        )
        branch_top_k = self._resolve_branch_top_k(top_k=top_k, branch_count=len(selected_children))
        if len(selected_children) <= 1 or not self._config.enable_parallel_branches:
            branch_results = [
                self._search_node(
                    model=model,
                    query_messages=query_messages,
                    node=child,
                    depth=depth + 1,
                    top_k=branch_top_k,
                    trace=trace,
                    branch_path=branch_path + (child.node_id,),
                )
                for child in selected_children
            ]
        else:
            max_workers = min(len(selected_children), max(1, int(self._config.max_parallel_branches)))
            branch_results = [None] * len(selected_children)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {
                    executor.submit(
                        self._search_node,
                        model=model,
                        query_messages=query_messages,
                        node=child,
                        depth=depth + 1,
                        top_k=branch_top_k,
                        trace=trace,
                        branch_path=branch_path + (child.node_id,),
                    ): index
                    for index, child in enumerate(selected_children)
                }
                for future, index in future_to_index.items():
                    branch_results[index] = future.result()
        merged: List[FinderCandidate] = []
        for branch_candidates in branch_results:
            if branch_candidates:
                merged.extend(branch_candidates)
        reduced = self._merge_branch_candidates(branch_results=branch_results, top_k=top_k)
        trace.record(
            "reduce_complete",
            node_id=node.node_id,
            depth=depth,
            detail={"input_candidates": len(merged), "output_candidates": len(reduced), "mode": "round_robin" if self._config.round_robin_branch_reduce else "sequential"},
        )
        return reduced

    def _select_children(
        self,
        *,
        model: str,
        query_messages: List[Dict[str, str]],
        node: FinderNode,
        children: Sequence[FinderNode],
        depth: int,
        top_k: int,
        trace: FinderTrace,
    ) -> List[FinderNode]:
        prompt_node = FinderNode(
            node_id=node.node_id,
            label=node.label,
            description=node.description,
            children=tuple(children),
        )
        system_prompt = _build_node_selection_prompt(node=prompt_node, top_k=top_k)
        output = self._complete(
            model=model,
            system_prompt=system_prompt,
            query_messages=query_messages,
            max_tokens=self._config.branch_max_tokens,
            trace=trace,
            node_id=node.node_id,
            depth=depth,
            stage="select_children",
            extra_body_override=None,
            before_llm_call_hook=None,
        )
        allowed = {child.node_id: child for child in children}
        selected_ids = self._parse_ids(output)
        selected_children: List[FinderNode] = []
        seen: set[str] = set()
        for node_id in selected_ids:
            if node_id not in allowed or node_id in seen:
                continue
            selected_children.append(allowed[node_id])
            seen.add(node_id)
            if len(selected_children) >= top_k:
                break
        trace.record(
            "node_selection",
            node_id=node.node_id,
            depth=depth,
            detail={"selected_node_ids": [child.node_id for child in selected_children], "raw_output": output},
        )
        return selected_children

    def _select_items(
        self,
        *,
        model: str,
        query_messages: List[Dict[str, str]],
        node: FinderNode,
        depth: int,
        top_k: int,
        trace: FinderTrace,
        branch_path: tuple[str, ...],
        items: Sequence[FinderItem] | None = None,
        item_paths: Dict[str, tuple[str, ...]] | None = None,
        allowed_payloads: Dict[str, str] | None = None,
        resolve_candidate: Callable[[str, Dict[str, str]], str] | None = None,
        system_prompt_override: str | None = None,
        before_llm_call_hook: Callable[[], None] | None = None,
    ) -> ProgressiveFinderResult | List[FinderCandidate]:
        candidate_items = list(items if items is not None else node.items)
        resolved_item_paths = dict(item_paths or {})
        if not candidate_items:
            return ProgressiveFinderResult(candidates=[], trace=trace) if allowed_payloads is not None else []
        if len(candidate_items) == 1:
            item = candidate_items[0]
            item_branch_path = resolved_item_paths.get(item.item_id, branch_path)
            trace.record(
                "terminal_selection",
                node_id=node.node_id,
                depth=depth,
                detail={"mode": "single_item_shortcut", "selected_item_ids": [item.item_id]},
            )
            single = FinderCandidate(rank=1, item_id=item.item_id, payload=item.payload, branch_path=item_branch_path, label=item.label, description=item.description)
            if allowed_payloads is not None:
                return ProgressiveFinderResult(
                    candidates=[single],
                    trace=trace,
                    candidate_records=[{"rank": 1, "raw_output": item.item_id, "resolved_payload": item.payload, "valid": True, "selected": True, "choice_id": item.item_id}],
                    summary_lines=[f"1. {item.item_id} -> {item.payload} (ok)"],
                    selected_payload=item.payload,
                    selected_rank=1,
                    raw_outputs=[],
                    request_messages=[],
                )
            return [single]

        if allowed_payloads is not None and resolve_candidate is not None:
            return self._select_items_flat(
                model=model,
                query_messages=query_messages,
                node=node,
                depth=depth,
                top_k=top_k,
                trace=trace,
                branch_path=branch_path,
                choice_id_to_payload=allowed_payloads,
                resolve_candidate=resolve_candidate,
                system_prompt=str(system_prompt_override or _build_item_selection_prompt(node=node, items=candidate_items, top_k=top_k)),
                before_llm_call_hook=before_llm_call_hook,
            )

        system_prompt = _build_item_selection_prompt(node=node, items=candidate_items, top_k=top_k)
        output = self._complete(
            model=model,
            system_prompt=system_prompt,
            query_messages=query_messages,
            max_tokens=self._config.item_max_tokens,
            trace=trace,
            node_id=node.node_id,
            depth=depth,
            stage="select_items",
            extra_body_override=None,
            before_llm_call_hook=None,
        )
        allowed = {item.item_id: item for item in candidate_items}
        selected_ids = self._parse_ids(output)
        selected: List[FinderCandidate] = []
        seen: set[str] = set()
        for item_id in selected_ids:
            if item_id not in allowed or item_id in seen:
                continue
            item = allowed[item_id]
            seen.add(item_id)
            selected.append(
                FinderCandidate(
                    rank=len(selected) + 1,
                    item_id=item.item_id,
                    payload=item.payload,
                    branch_path=resolved_item_paths.get(item.item_id, branch_path),
                    label=item.label,
                    description=item.description,
                )
            )
            if len(selected) >= top_k:
                break
        trace.record(
            "terminal_selection",
            node_id=node.node_id,
            depth=depth,
            detail={"selected_item_ids": [item.item_id for item in selected], "raw_output": output},
        )
        return selected

    def _select_items_flat(
        self,
        *,
        model: str,
        query_messages: List[Dict[str, str]],
        node: FinderNode,
        depth: int,
        top_k: int,
        trace: FinderTrace,
        branch_path: tuple[str, ...],
        choice_id_to_payload: Dict[str, str],
        resolve_candidate: Callable[[str, Dict[str, str]], str],
        system_prompt: str,
        before_llm_call_hook: Callable[[], None] | None,
    ) -> ProgressiveFinderResult:
        candidate_records: List[Dict[str, object]] = []
        summary_lines: List[str] = []
        raw_outputs: List[str] = []
        selected_payloads: set[str] = set()
        excluded_choice_ids: List[str] = []
        selected_payload: str | None = None
        selected_rank = -1
        global_rank = 0
        max_rounds = max(1, top_k * 2)
        messages = [{"role": "system", "content": system_prompt}] + list(query_messages)
        for round_index in range(1, max_rounds + 1):
            remaining = max(0, top_k - len(selected_payloads))
            if remaining <= 0:
                break
            if self._config.trie_constrained_decoding_enabled:
                request_k = remaining
            else:
                request_k = min(max(1, int(self._config.batch_size)), remaining)
            extra = self._build_constraint_extra_body(choice_id_to_payload=choice_id_to_payload, excluded_choice_ids=excluded_choice_ids, top_k=request_k)
            output = self._complete(
                model=model,
                system_prompt=system_prompt,
                query_messages=query_messages,
                max_tokens=self._config.max_tokens,
                trace=trace,
                node_id=node.node_id,
                depth=depth,
                stage="select_items",
                extra_body_override=extra,
                before_llm_call_hook=before_llm_call_hook,
                io_event_type="retriever_io",
            )
            if output:
                raw_outputs.append(output)
            parsed_items = self._parse_multi_output(output, limit=request_k, choice_id_to_payload=choice_id_to_payload, resolve_candidate=resolve_candidate)
            if not output:
                self._record_debug_event({"type": "retriever_iteration", "model": model, "round": round_index, "request_k": request_k, "remaining": remaining, "excluded_choice_ids": list(excluded_choice_ids), "outputs": [], "new_valid_payloads": [], "new_excluded_choice_ids": [], "status": "empty"})
                break
            round_new_valid = 0
            round_new_valid_payloads: List[str] = []
            round_new_excluded_choice_ids: List[str] = []
            for raw_output, resolved_payload, matched_choice_id in parsed_items:
                global_rank += 1
                valid = False
                if resolved_payload and resolved_payload not in selected_payloads:
                    valid = True
                    selected_payloads.add(resolved_payload)
                    if matched_choice_id:
                        excluded_choice_ids.append(matched_choice_id)
                        round_new_excluded_choice_ids.append(matched_choice_id)
                    round_new_valid += 1
                    round_new_valid_payloads.append(resolved_payload)
                    if selected_payload is None:
                        selected_payload = resolved_payload
                        selected_rank = global_rank
                candidate_records.append({"rank": global_rank, "raw_output": raw_output, "resolved_payload": resolved_payload, "valid": valid, "selected": False, "choice_id": matched_choice_id})
                label = resolved_payload or "-"
                status = "ok" if valid else "invalid"
                summary_lines.append(f"{global_rank}. {raw_output} -> {label} ({status}, round={round_index})")
            self._record_debug_event({"type": "retriever_iteration", "model": model, "round": round_index, "request_k": request_k, "remaining": remaining, "excluded_choice_ids": list(excluded_choice_ids), "outputs": [item[0] for item in parsed_items], "raw_output": output, "new_valid_payloads": round_new_valid_payloads, "new_excluded_choice_ids": round_new_excluded_choice_ids, "status": "ok" if round_new_valid > 0 else "stalled"})
            if round_new_valid <= 0 or self._config.trie_constrained_decoding_enabled:
                break
        if selected_rank > 0 and 0 <= selected_rank - 1 < len(candidate_records):
            candidate_records[selected_rank - 1]["selected"] = True
        candidates = [
            FinderCandidate(rank=int(item["rank"]), item_id=str(item.get("choice_id") or item.get("raw_output") or ""), payload=str(item.get("resolved_payload") or ""), branch_path=branch_path, label=str(item.get("choice_id") or ""), description="")
            for item in candidate_records
            if item.get("valid")
        ]
        return ProgressiveFinderResult(
            candidates=candidates,
            trace=trace,
            candidate_records=candidate_records,
            summary_lines=summary_lines,
            selected_payload=selected_payload,
            selected_rank=selected_rank,
            raw_outputs=raw_outputs,
            request_messages=messages,
            elapsed_ms=0.0,
        )

    def _complete(
        self,
        *,
        model: str,
        system_prompt: str,
        query_messages: List[Dict[str, str]],
        max_tokens: int,
        trace: FinderTrace,
        node_id: str,
        depth: int,
        stage: str,
        extra_body_override: Dict[str, Any] | None,
        before_llm_call_hook: Callable[[], None] | None,
        io_event_type: str = "finder_io",
    ) -> str:
        messages = [{"role": "system", "content": system_prompt}] + list(query_messages)
        request_detail = {
            "stage": stage,
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "extra_body": _merged_extra_body(extra_body_override),
        }
        trace.record("llm_request", node_id=node_id, depth=depth, detail=request_detail)
        if self._debug_event_hook is not None:
            self._debug_event_hook({"type": io_event_type, "phase": "request", **request_detail})
        if before_llm_call_hook is not None:
            before_llm_call_hook()
        outputs = self._llm.complete(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stop_sequences=None,
            extra_body_override=extra_body_override,
            n=1,
            request_timeout=self._config.request_timeout,
        )
        output = outputs[0] if outputs else ""
        response_detail = {"stage": stage, "model": model, "outputs": list(outputs)}
        trace.record("llm_response", node_id=node_id, depth=depth, detail=response_detail)
        if self._debug_event_hook is not None:
            self._debug_event_hook({"type": io_event_type, "phase": "response", **response_detail})
        return output

    def _build_constraint_extra_body(
        self,
        *,
        choice_id_to_payload: Dict[str, str],
        excluded_choice_ids: List[str] | None,
        top_k: int,
    ) -> Dict[str, object] | None:
        if not self._config.trie_constrained_decoding_enabled:
            return None
        choice_ids = list(choice_id_to_payload.keys())
        excluded = [str(item).strip() for item in (excluded_choice_ids or []) if str(item).strip()]
        digest = hashlib.sha256(json.dumps(choice_ids, ensure_ascii=False).encode("utf-8")).hexdigest()
        return {
            "vllm_xargs": {
                "constraint_type": "leaf_id_multicid_trie",
                "constraint_version": digest,
                "top_k": max(1, int(top_k)),
                "leaf_ids_json": json.dumps(choice_ids, ensure_ascii=False),
                "excluded_leaf_ids_json": json.dumps(excluded, ensure_ascii=False),
                "allow_user_nodes": self._config.trie_constraint_allow_user_nodes,
                "fallback_cid": self._config.trie_constraint_fallback_payload,
                "max_candidates": self._config.trie_constraint_max_candidates,
            }
        }

    def _collapse_unique_chain(self, node: FinderNode) -> tuple[FinderNode, List[str]]:
        if not self._config.collapse_single_chain:
            return node, []
        current = node
        collapsed: List[str] = []
        steps = 0
        while len(current.children) == 1 and not current.items and steps < max(1, int(self._config.max_collapse_steps)):
            current = current.children[0]
            collapsed.append(current.node_id)
            steps += 1
        return current, collapsed

    @staticmethod
    def _parse_ids(output: str) -> List[str]:
        values: List[str] = []
        for line in str(output or "").splitlines():
            cleaned = re.sub(r"^\s*(?:\d+[\).\s:-]+|[-*]\s+)", "", line.strip())
            if not cleaned:
                continue
            values.append(cleaned.split("|", 1)[0].strip())
        if values:
            return values
        return re.findall(r"[A-Za-z][A-Za-z0-9_.-]*", str(output or ""))

    def _parse_multi_output(
        self,
        content: str,
        *,
        limit: int,
        choice_id_to_payload: Dict[str, str],
        resolve_candidate: Callable[[str, Dict[str, str]], str],
    ) -> List[tuple[str, str, str]]:
        raw_candidates = self._parse_ids((content or "").strip().replace("/", "."))
        parsed: List[tuple[str, str, str]] = []
        for raw in raw_candidates:
            resolved_payload = resolve_candidate(raw, choice_id_to_payload)
            matched_choice_id = self._resolve_choice_id(raw, choice_id_to_payload, resolved_payload)
            if not resolved_payload:
                continue
            parsed.append((raw, resolved_payload, matched_choice_id))
            if len(parsed) >= max(1, int(limit)):
                break
        return parsed

    @staticmethod
    def _resolve_choice_id(raw_candidate: str, choice_id_to_payload: Dict[str, str], resolved_payload: str) -> str:
        raw = str(raw_candidate or "").strip().strip("`").strip("<>").strip()
        if raw in choice_id_to_payload and choice_id_to_payload[raw] == resolved_payload:
            return raw
        for choice_id, payload in choice_id_to_payload.items():
            if payload == resolved_payload:
                return choice_id
        return ""

    def _record_debug_event(self, event: Dict[str, object]) -> None:
        if self._debug_event_hook is None:
            return
        self._debug_event_hook(dict(event))

    def _resolve_branch_limit(self, *, child_count: int, top_k: int) -> int:
        return min(
            max(1, int(child_count)),
            max(1, min(int(self._config.max_branch_choices), int(top_k) + max(0, int(self._config.branch_choice_slack)))),
        )

    def _resolve_branch_top_k(self, *, top_k: int, branch_count: int) -> int:
        if branch_count <= 0:
            return max(1, int(top_k))
        slack = max(0, int(self._config.branch_candidate_slack))
        budget = math.ceil(max(1, int(top_k)) / branch_count) + slack
        return min(max(1, int(top_k)), max(1, budget))

    def _prefilter_children(
        self,
        *,
        query_messages: List[Dict[str, str]],
        node: FinderNode,
        children: Sequence[FinderNode],
        depth: int,
        branch_limit: int,
        trace: FinderTrace,
    ) -> List[FinderNode]:
        min_children = max(1, int(self._config.lexical_prefilter_min_children))
        prefilter_limit = max(0, int(self._config.lexical_prefilter_limit))
        if prefilter_limit <= 0 or len(children) < min_children or len(children) <= prefilter_limit:
            return list(children)
        query_text = normalize_bm25_query_text(query_messages)
        bm25 = BM25Finder(
            documents=[
                BM25Document(
                    choice_id=child.node_id,
                    payload=child.node_id,
                    description=child.description,
                    text=build_bm25_document_text(
                        choice_id=child.node_id,
                        payload=child.label or child.node_id,
                        description=f"{child.description}\nsubtree_items={self._analyze_node(child).subtree_item_count}",
                    ),
                )
                for child in children
            ],
            config=BM25FinderConfig(top_k=prefilter_limit),
        )
        hits = bm25.retrieve_top_k(query=query_text, top_k=prefilter_limit).hits
        if len(hits) < branch_limit:
            return list(children)
        allowed_ids = [hit.choice_id for hit in hits]
        child_by_id = {child.node_id: child for child in children}
        reduced: List[FinderNode] = []
        seen: set[str] = set()
        for child_id in allowed_ids:
            child = child_by_id.get(child_id)
            if child is None or child_id in seen:
                continue
            seen.add(child_id)
            reduced.append(child)
        for child in children:
            if len(reduced) >= prefilter_limit:
                break
            if child.node_id in seen:
                continue
            seen.add(child.node_id)
            reduced.append(child)
        if len(reduced) >= len(children):
            return list(children)
        trace.record(
            "candidate_prefilter",
            node_id=node.node_id,
            depth=depth,
            detail={
                "strategy": "bm25",
                "original_child_count": len(children),
                "candidate_child_count": len(reduced),
                "kept_child_ids": [child.node_id for child in reduced],
            },
        )
        return reduced

    def _analyze_node(self, node: FinderNode) -> _FinderNodeStats:
        cache_key = id(node)
        with self._node_stats_lock:
            cached = self._node_stats_cache.get(cache_key)
        if cached is not None:
            return cached
        subtree_item_count = len(node.items)
        subtree_depth = 0
        for child in node.children:
            child_stats = self._analyze_node(child)
            subtree_item_count += child_stats.subtree_item_count
            subtree_depth = max(subtree_depth, child_stats.subtree_depth + 1)
        stats = _FinderNodeStats(subtree_item_count=subtree_item_count, subtree_depth=subtree_depth)
        with self._node_stats_lock:
            self._node_stats_cache[cache_key] = stats
        return stats

    def _collect_subtree_items(
        self,
        node: FinderNode,
        branch_path: tuple[str, ...],
    ) -> List[tuple[FinderItem, tuple[str, ...]]]:
        collected: List[tuple[FinderItem, tuple[str, ...]]] = [(item, branch_path) for item in node.items]
        for child in node.children:
            collected.extend(self._collect_subtree_items(child, branch_path + (child.node_id,)))
        return collected

    def _merge_branch_candidates(
        self,
        *,
        branch_results: Sequence[List[FinderCandidate] | None],
        top_k: int,
    ) -> List[FinderCandidate]:
        if not self._config.round_robin_branch_reduce:
            merged: List[FinderCandidate] = []
            for branch_candidates in branch_results:
                if branch_candidates:
                    merged.extend(branch_candidates)
            return self._dedupe_candidates(merged)[:top_k]
        reduced: List[FinderCandidate] = []
        seen: set[str] = set()
        index = 0
        while len(reduced) < top_k:
            added = False
            for branch_candidates in branch_results:
                if not branch_candidates or index >= len(branch_candidates):
                    continue
                candidate = branch_candidates[index]
                dedupe_key = candidate.payload or candidate.item_id
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                reduced.append(candidate)
                added = True
                if len(reduced) >= top_k:
                    break
            if not added:
                break
            index += 1
        if len(reduced) >= top_k:
            return reduced[:top_k]
        merged: List[FinderCandidate] = []
        for branch_candidates in branch_results:
            if branch_candidates:
                merged.extend(branch_candidates)
        for candidate in self._dedupe_candidates(merged):
            dedupe_key = candidate.payload or candidate.item_id
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            reduced.append(candidate)
            if len(reduced) >= top_k:
                break
        return reduced[:top_k]

    @staticmethod
    def _dedupe_candidates(candidates: List[FinderCandidate]) -> List[FinderCandidate]:
        reduced: List[FinderCandidate] = []
        seen: set[str] = set()
        for candidate in candidates:
            dedupe_key = candidate.payload or candidate.item_id
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            reduced.append(candidate)
        return reduced


__all__ = [
    "FinderCandidate",
    "FinderItem",
    "FinderNode",
    "FinderTrace",
    "FinderTraceEvent",
    "RetrieverChoice",
    "ProgressiveFinder",
    "ProgressiveFinderConfig",
    "ProgressiveFinderResult",
]
