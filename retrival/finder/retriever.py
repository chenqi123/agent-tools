from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from builder import create_openai_embedding_client
from config import (
    EMBEDDING_API_BASE_URL,
    EMBEDDING_API_KEY,
    EMBEDDING_MODEL,
    FINDER_LLM_BASE_URL,
    FINDER_LLM_MODEL,
    MODEL_API_BASE_URL,
    MODEL_API_KEY,
)

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore[assignment]

from orchestrator.llm.client import LLMClient

from .bm25 import BM25Finder, BM25FinderConfig
from .embedding import EmbeddingFinder, EmbeddingFinderConfig
from .hybrid import HybridFinder, HybridFinderConfig, HybridFinderResult
from .loading import LoadedFinderIndex, load_finder_index
from .progressive import FinderTraceEvent, ProgressiveFinder, ProgressiveFinderConfig


@dataclass(frozen=True)
class RetrieverConfig:
    method: str = "auto"
    top_k: int = 10
    bm25: BM25FinderConfig = field(default_factory=BM25FinderConfig)
    embedding: EmbeddingFinderConfig = field(default_factory=EmbeddingFinderConfig)
    hybrid: HybridFinderConfig = field(default_factory=HybridFinderConfig)
    progressive: ProgressiveFinderConfig = field(default_factory=ProgressiveFinderConfig)


@dataclass
class RetrieverSearchResult:
    method: str
    payloads: List[str]
    candidate_records: List[Dict[str, object]]
    summary_lines: List[str]
    selected_payload: str | None
    selected_rank: int
    elapsed_ms: float = 0.0
    trace_events: List[Dict[str, object]] = field(default_factory=list)


class Retriever:
    def __init__(
        self,
        *,
        loaded_index: LoadedFinderIndex,
        config: RetrieverConfig | None = None,
        llm: Any | None = None,
        llm_model: str = "",
        embedding_client: Any | None = None,
        debug_event_hook: Callable[[Dict[str, object]], None] | None = None,
        prefix_audit_hook: Callable[[str, str, List[Dict[str, str]]], None] | None = None,
        before_llm_call_hook: Callable[[], None] | None = None,
    ) -> None:
        self._loaded_index = loaded_index
        self._config = config or RetrieverConfig()
        self._llm = llm
        self._llm_model = str(llm_model or "").strip()
        self._embedding_client = embedding_client
        self._debug_event_hook = debug_event_hook
        self._prefix_audit_hook = prefix_audit_hook
        self._before_llm_call_hook = before_llm_call_hook

    @classmethod
    def from_index(
        cls,
        index_dir: str | Path,
        *,
        method: str = "auto",
        top_k: int = 10,
        item_type: str = "skill",
    ) -> "Retriever":
        loaded_index = load_finder_index(_resolve_typed_index_dir(index_dir=index_dir, item_type=item_type))
        llm, llm_model = _build_default_llm()
        embedding_client = _build_default_embedding_client()
        normalized_method = _normalize_method(method)
        resolved_top_k = max(1, int(top_k or 1))
        return cls(
            loaded_index=loaded_index,
            config=RetrieverConfig(
                method=normalized_method,
                top_k=resolved_top_k,
                bm25=BM25FinderConfig(top_k=resolved_top_k),
                embedding=EmbeddingFinderConfig(top_k=resolved_top_k),
                hybrid=HybridFinderConfig(fine_top_k=resolved_top_k, coarse_top_k=max(resolved_top_k, resolved_top_k * 5)),
                progressive=ProgressiveFinderConfig(top_k=resolved_top_k),
            ),
            llm=llm,
            llm_model=llm_model,
            embedding_client=embedding_client,
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        *,
        method: str | None = None,
    ) -> List[str]:
        return list(self.search_details(query, top_k=top_k, method=method).payloads)

    def search_details(
        self,
        query: str | Sequence[Dict[str, str]],
        top_k: Optional[int] = None,
        *,
        method: str | None = None,
    ) -> RetrieverSearchResult:
        resolved_top_k = max(1, int(top_k if top_k is not None else self._config.top_k))
        requested_method = _normalize_method(method or self._config.method)
        resolved_method = self._resolve_method(requested_method)

        if resolved_method == "progressive":
            return self._search_progressive(query=query, top_k=resolved_top_k)
        if resolved_method == "hybrid":
            return self._search_hybrid(query=query, top_k=resolved_top_k)
        if resolved_method == "embedding":
            return self._search_embedding(query=query, top_k=resolved_top_k)
        return self._search_bm25(query=query, top_k=resolved_top_k)

    def _resolve_method(self, method: str) -> str:
        normalized = _normalize_method(method)
        if normalized != "auto":
            if normalized == "hybrid" and not self._can_run_hybrid():
                return "embedding" if self._can_run_embedding() else "bm25"
            if normalized == "embedding" and not self._can_run_embedding():
                return "bm25"
            if normalized == "progressive" and not self._can_run_progressive():
                return "bm25"
            return normalized

        if self._can_run_hybrid():
            return "hybrid"
        if self._can_run_progressive():
            return "progressive"
        if self._can_run_embedding():
            return "embedding"
        return "bm25"

    def _can_run_progressive(self) -> bool:
        return self._llm is not None and bool(self._llm_model)

    def _can_run_embedding(self) -> bool:
        return self._embedding_client is not None and self._loaded_index.embedding_index is not None

    def _can_run_hybrid(self) -> bool:
        return self._can_run_progressive() and self._can_run_embedding()

    def _search_bm25(
        self,
        *,
        query: str | Sequence[Dict[str, str]],
        top_k: int,
    ) -> RetrieverSearchResult:
        if self._loaded_index.bm25_index is not None:
            finder = BM25Finder.from_index(index=self._loaded_index.bm25_index, config=self._config.bm25)
        else:
            finder = BM25Finder.from_choices(choices=self._loaded_index.choices, config=self._config.bm25)
        result = finder.retrieve_top_k(query=query, top_k=top_k)
        candidate_records = [
            {
                "rank": hit.rank,
                "raw_output": hit.choice_id,
                "resolved_payload": hit.payload,
                "valid": True,
                "selected": hit.rank == 1,
                "choice_id": hit.choice_id,
                "score": float(hit.score),
                "source": "bm25",
            }
            for hit in result.hits
        ]
        return RetrieverSearchResult(
            method="bm25",
            payloads=[hit.payload for hit in result.hits],
            candidate_records=candidate_records,
            summary_lines=[
                f"{hit.rank}. {hit.choice_id} -> {hit.payload} (score={hit.score:.4f}, source=bm25)"
                for hit in result.hits
            ],
            selected_payload=result.hits[0].payload if result.hits else None,
            selected_rank=result.hits[0].rank if result.hits else -1,
            elapsed_ms=float(result.elapsed_ms),
            trace_events=[
                {
                    "event_type": "bm25_retrieval",
                    "node_id": "ROOT",
                    "depth": 0,
                    "detail": {
                        "query_text": result.query_text,
                        "top_k": top_k,
                        "hit_count": len(result.hits),
                        "hits": [_serialize_hit_summary(hit.choice_id, hit.payload, hit.rank, hit.score) for hit in result.hits],
                    },
                }
            ],
        )

    def _search_embedding(
        self,
        *,
        query: str | Sequence[Dict[str, str]],
        top_k: int,
    ) -> RetrieverSearchResult:
        if not self._can_run_embedding():
            return self._search_bm25(query=query, top_k=top_k)
        finder = EmbeddingFinder(
            embedding_client=self._embedding_client,
            index=self._loaded_index.embedding_index,
            config=EmbeddingFinderConfig(top_k=top_k, batch_size=self._config.embedding.batch_size),
        )
        result = finder.retrieve_top_k(query=query, top_k=top_k)
        candidate_records = [
            {
                "rank": hit.rank,
                "raw_output": hit.choice_id,
                "resolved_payload": hit.payload,
                "valid": True,
                "selected": hit.rank == 1,
                "choice_id": hit.choice_id,
                "score": float(hit.score),
                "source": "embedding",
            }
            for hit in result.hits
        ]
        return RetrieverSearchResult(
            method="embedding",
            payloads=[hit.payload for hit in result.hits],
            candidate_records=candidate_records,
            summary_lines=[
                f"{hit.rank}. {hit.choice_id} -> {hit.payload} (score={hit.score:.4f}, source=embedding)"
                for hit in result.hits
            ],
            selected_payload=result.hits[0].payload if result.hits else None,
            selected_rank=result.hits[0].rank if result.hits else -1,
            elapsed_ms=float(result.elapsed_ms),
            trace_events=[
                {
                    "event_type": "embedding_retrieval",
                    "node_id": "ROOT",
                    "depth": 0,
                    "detail": {
                        "query_text": result.query_text,
                        "top_k": top_k,
                        "hit_count": len(result.hits),
                        "hits": [_serialize_hit_summary(hit.choice_id, hit.payload, hit.rank, hit.score) for hit in result.hits],
                    },
                }
            ],
        )

    def _search_hybrid(
        self,
        *,
        query: str | Sequence[Dict[str, str]],
        top_k: int,
    ) -> RetrieverSearchResult:
        if not self._can_run_hybrid():
            if self._can_run_embedding():
                return self._search_embedding(query=query, top_k=top_k)
            return self._search_bm25(query=query, top_k=top_k)
        fine_top_k = max(1, int(top_k))
        coarse_top_k = max(fine_top_k, int(self._config.hybrid.coarse_top_k))
        finder = HybridFinder(
            llm=self._llm,
            embedding_client=self._embedding_client,
            index=self._loaded_index.embedding_index,
            config=HybridFinderConfig(
                coarse_top_k=coarse_top_k,
                fine_top_k=fine_top_k,
                bm25_weight=self._config.hybrid.bm25_weight,
                embedding_weight=self._config.hybrid.embedding_weight,
                expansion_weight=self._config.hybrid.expansion_weight,
                rrf_k=self._config.hybrid.rrf_k,
                enable_query_expansion=self._config.hybrid.enable_query_expansion,
                query_expansion_max_tokens=self._config.hybrid.query_expansion_max_tokens,
                query_expansion_trigger_max_terms=self._config.hybrid.query_expansion_trigger_max_terms,
                query_expansion_min_overlap=self._config.hybrid.query_expansion_min_overlap,
                adaptive_truncation=self._config.hybrid.adaptive_truncation,
                fine_candidate_multiplier=self._config.hybrid.fine_candidate_multiplier,
                adaptive_min_candidates=self._config.hybrid.adaptive_min_candidates,
                adaptive_margin_threshold=self._config.hybrid.adaptive_margin_threshold,
                topk_config=self._config.hybrid.topk_config,
            ),
            debug_event_hook=self._debug_event_hook,
            prefix_audit_hook=self._prefix_audit_hook,
            before_llm_call_hook=self._before_llm_call_hook,
        )
        result = finder.retrieve_top_k(
            model=self._llm_model,
            query=query,
            top_k=fine_top_k,
            coarse_top_k=coarse_top_k,
        )
        candidate_records = []
        for item in result.fine_result.candidate_records:
            record = dict(item)
            record["source"] = "hybrid"
            candidate_records.append(record)
        return RetrieverSearchResult(
            method="hybrid",
            payloads=[str(item.get("resolved_payload") or "") for item in candidate_records if item.get("valid")],
            candidate_records=candidate_records,
            summary_lines=list(result.fine_result.summary_lines),
            selected_payload=result.fine_result.selected_payload,
            selected_rank=result.fine_result.selected_rank,
            elapsed_ms=float(result.elapsed_ms),
            trace_events=_serialize_hybrid_trace(result),
        )

    def _search_progressive(
        self,
        *,
        query: str | Sequence[Dict[str, str]],
        top_k: int,
    ) -> RetrieverSearchResult:
        if not self._can_run_progressive():
            return self._search_bm25(query=query, top_k=top_k)
        finder = ProgressiveFinder(
            llm=self._llm,
            config=ProgressiveFinderConfig(
                top_k=top_k,
                batch_size=self._config.progressive.batch_size,
                max_tokens=self._config.progressive.max_tokens,
                trie_constrained_decoding_enabled=self._config.progressive.trie_constrained_decoding_enabled,
                trie_constraint_allow_user_nodes=self._config.progressive.trie_constraint_allow_user_nodes,
                trie_constraint_max_candidates=self._config.progressive.trie_constraint_max_candidates,
                trie_constraint_fallback_payload=self._config.progressive.trie_constraint_fallback_payload,
                max_branch_choices=self._config.progressive.max_branch_choices,
                auto_expand_child_threshold=self._config.progressive.auto_expand_child_threshold,
                collapse_single_chain=self._config.progressive.collapse_single_chain,
                max_collapse_steps=self._config.progressive.max_collapse_steps,
                max_parallel_branches=self._config.progressive.max_parallel_branches,
                enable_parallel_branches=self._config.progressive.enable_parallel_branches,
                auto_terminal_item_threshold=self._config.progressive.auto_terminal_item_threshold,
                lexical_prefilter_min_children=self._config.progressive.lexical_prefilter_min_children,
                lexical_prefilter_limit=self._config.progressive.lexical_prefilter_limit,
                branch_choice_slack=self._config.progressive.branch_choice_slack,
                branch_candidate_slack=self._config.progressive.branch_candidate_slack,
                round_robin_branch_reduce=self._config.progressive.round_robin_branch_reduce,
                branch_max_tokens=self._config.progressive.branch_max_tokens,
                item_max_tokens=self._config.progressive.item_max_tokens,
                request_timeout=self._config.progressive.request_timeout,
            ),
            debug_event_hook=self._debug_event_hook,
        )
        result = finder.search(
            model=self._llm_model,
            query=query,
            root=self._loaded_index.tree_root,
            top_k=top_k,
        )
        return RetrieverSearchResult(
            method="progressive",
            payloads=[candidate.payload for candidate in result.candidates],
            candidate_records=list(result.candidate_records),
            summary_lines=list(result.summary_lines),
            selected_payload=result.selected_payload,
            selected_rank=result.selected_rank,
            elapsed_ms=float(result.elapsed_ms),
            trace_events=[_serialize_trace_event(event) for event in result.trace.events],
        )



def _resolve_typed_index_dir(*, index_dir: str | Path, item_type: str) -> str | Path:
    raw_dir = str(index_dir).strip()
    normalized_type = str(item_type or "skill").strip().lower()
    if normalized_type not in {"skill", "plugin"}:
        raise ValueError("item_type must be one of: skill, plugin")

    if raw_dir.startswith("obs://"):
        cleaned = raw_dir.rstrip("/")
        if cleaned.endswith(f"/{normalized_type}s"):
            return cleaned
        return f"{cleaned}/{normalized_type}s"

    base_dir = Path(index_dir).resolve()

    direct_manifest = base_dir / "manifest.json"
    if direct_manifest.exists():
        return base_dir

    typed_dir = base_dir / f"{normalized_type}s"
    if (typed_dir / "manifest.json").exists():
        return typed_dir
    return base_dir

def _normalize_method(method: str | None) -> str:
    normalized = str(method or "auto").strip().lower() or "auto"
    if normalized in {"bm25", "embedding", "hybrid", "progressive"}:
        return normalized
    return "auto"


def _build_default_llm() -> tuple[Any | None, str]:
    model_name = str(FINDER_LLM_MODEL or "").strip()
    if OpenAI is None or not model_name or not str(MODEL_API_KEY or "").strip():
        return None, ""
    base_url = str(FINDER_LLM_BASE_URL or MODEL_API_BASE_URL or "").strip()
    client = OpenAI(base_url=base_url, api_key=str(MODEL_API_KEY or "").strip())
    return LLMClient(client, log_io=False), model_name


def _build_default_embedding_client() -> Any | None:
    if not str(EMBEDDING_MODEL or "").strip():
        return None
    api_key = str(EMBEDDING_API_KEY or "").strip()
    if not api_key:
        return None
    return create_openai_embedding_client(
        base_url=str(EMBEDDING_API_BASE_URL or MODEL_API_BASE_URL or "").strip(),
        api_key=api_key,
        model=str(EMBEDDING_MODEL or "").strip(),
    )


def _serialize_trace_event(event: FinderTraceEvent) -> Dict[str, object]:
    return {
        "event_type": str(event.event_type),
        "node_id": str(event.node_id),
        "depth": int(event.depth),
        "detail": dict(event.detail or {}),
    }


def _serialize_hit_summary(choice_id: str, payload: str, rank: int, score: float) -> Dict[str, object]:
    return {
        "choice_id": str(choice_id),
        "payload": str(payload),
        "rank": int(rank),
        "score": float(score),
    }


def _serialize_hybrid_trace(result: HybridFinderResult) -> List[Dict[str, object]]:
    events: List[Dict[str, object]] = [
        {
            "event_type": "hybrid_bm25_retrieval",
            "node_id": "ROOT",
            "depth": 0,
            "detail": {
                "hit_count": len(result.bm25_hits),
                "hits": [_serialize_hit_summary(hit.choice_id, hit.payload, hit.rank, hit.score) for hit in result.bm25_hits],
            },
        },
        {
            "event_type": "hybrid_embedding_retrieval",
            "node_id": "ROOT",
            "depth": 0,
            "detail": {
                "hit_count": len(result.embedding_hits),
                "hits": [_serialize_hit_summary(hit.choice_id, hit.payload, hit.rank, hit.score) for hit in result.embedding_hits],
            },
        },
    ]
    if result.expanded_query:
        events.append(
            {
                "event_type": "hybrid_query_expansion",
                "node_id": "ROOT",
                "depth": 0,
                "detail": {
                    "expanded_query": str(result.expanded_query),
                    "hit_count": len(result.expanded_bm25_hits),
                    "hits": [_serialize_hit_summary(hit.choice_id, hit.payload, hit.rank, hit.score) for hit in result.expanded_bm25_hits],
                },
            }
        )
    events.append(
        {
            "event_type": "hybrid_fusion",
            "node_id": "ROOT",
            "depth": 0,
            "detail": {
                "hit_count": len(result.coarse_hits),
                "hits": [_serialize_hit_summary(hit.choice_id, hit.payload, hit.rank, hit.score) for hit in result.coarse_hits],
            },
        }
    )
    events.extend(_serialize_trace_event(event) for event in result.fine_result.trace.events)
    return events


__all__ = [
    "Retriever",
    "RetrieverConfig",
    "RetrieverSearchResult",
]
