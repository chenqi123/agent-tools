from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, MutableMapping, Sequence

from builder import EmbeddingIndex, EmbeddingRecord, build_embedding_index

from .bm25 import BM25Finder, BM25FinderConfig, BM25FinderResult, build_bm25_document_text
from .embedding import (
    EmbeddingClient,
    EmbeddingFinder,
    EmbeddingFinderConfig,
    EmbeddingFinderResult,
)
from .hybrid import HybridFinder, HybridFinderConfig, HybridFinderResult
from .progressive import CompletionClient, FinderCandidate, FinderTrace, ProgressiveFinder, ProgressiveFinderConfig, ProgressiveFinderResult


FinderMethod = str


@dataclass(frozen=True)
class FinderConfig:
    method: FinderMethod = "auto"
    top_k: int = 10
    bm25: BM25FinderConfig = field(default_factory=BM25FinderConfig)
    progressive: ProgressiveFinderConfig = field(default_factory=ProgressiveFinderConfig)
    embedding: EmbeddingFinderConfig = field(default_factory=EmbeddingFinderConfig)
    hybrid: HybridFinderConfig = field(default_factory=HybridFinderConfig)


class Finder:
    def __init__(
        self,
        *,
        config: FinderConfig | None = None,
        llm: CompletionClient | None = None,
        embedding_client: EmbeddingClient | None = None,
        embedding_index: EmbeddingIndex | None = None,
        debug_event_hook: Any | None = None,
        prefix_audit_hook: Callable[[str, str, list[dict[str, str]]], None] | None = None,
        before_llm_call_hook: Callable[[], None] | None = None,
    ) -> None:
        self._config = config or FinderConfig()
        self._llm = llm
        self._embedding_client = embedding_client
        self._embedding_index = embedding_index
        self._debug_event_hook = debug_event_hook
        self._prefix_audit_hook = prefix_audit_hook
        self._before_llm_call_hook = before_llm_call_hook
        self._embedding_index_cache: MutableMapping[str, EmbeddingIndex] = {}

    def retrieve_top_k(
        self,
        *,
        model: str,
        query: str | Sequence[Dict[str, str]],
        choices: Sequence[object],
        resolve_candidate: Callable[[str, Dict[str, str]], str],
        system_prompt: str,
        top_k: int | None = None,
        method: str | None = None,
    ) -> ProgressiveFinderResult:
        resolved_top_k = max(1, int(top_k if top_k is not None else self._config.top_k))
        resolved_method = self._resolve_method(method=method, model=model)

        if resolved_method == "bm25":
            bm25_finder = BM25Finder.from_choices(choices=choices, config=self._config.bm25)
            return self._adapt_bm25_result(
                method="bm25",
                result=bm25_finder.retrieve_top_k(query=query, top_k=resolved_top_k),
            )

        if resolved_method == "embedding":
            embedding_index = self._ensure_embedding_index(choices)
            if embedding_index is None or self._embedding_client is None:
                return self.retrieve_top_k(
                    model=model,
                    query=query,
                    choices=choices,
                    resolve_candidate=resolve_candidate,
                    system_prompt=system_prompt,
                    top_k=resolved_top_k,
                    method="bm25",
                )
            embedding_finder = EmbeddingFinder(
                embedding_client=self._embedding_client,
                index=embedding_index,
                config=self._config.embedding,
            )
            return self._adapt_embedding_result(
                method="embedding",
                result=embedding_finder.retrieve_top_k(query=query, top_k=resolved_top_k),
            )

        if resolved_method == "hybrid":
            embedding_index = self._ensure_embedding_index(choices)
            if not model or self._llm is None or self._embedding_client is None or embedding_index is None:
                return self.retrieve_top_k(
                    model=model,
                    query=query,
                    choices=choices,
                    resolve_candidate=resolve_candidate,
                    system_prompt=system_prompt,
                    top_k=resolved_top_k,
                    method="bm25",
                )
            hybrid = HybridFinder(
                llm=self._llm,
                embedding_client=self._embedding_client,
                index=embedding_index,
                config=self._config.hybrid,
                debug_event_hook=self._debug_event_hook,
                prefix_audit_hook=self._prefix_audit_hook,
                before_llm_call_hook=self._before_llm_call_hook,
            )
            return self._adapt_hybrid_result(
                result=hybrid.retrieve_top_k(
                    model=model,
                    query=query,
                    top_k=resolved_top_k,
                ),
            )

        if not model or self._llm is None:
            return self.retrieve_top_k(
                model=model,
                query=query,
                choices=choices,
                resolve_candidate=resolve_candidate,
                system_prompt=system_prompt,
                top_k=resolved_top_k,
                method="bm25",
            )
        progressive = ProgressiveFinder(
            llm=self._llm,
            config=self._config.progressive,
            debug_event_hook=self._debug_event_hook,
        )
        result = progressive.retrieve_top_k(
            model=model,
            query=query,
            choices=choices,
            resolve_candidate=resolve_candidate,
            system_prompt=system_prompt,
            top_k=resolved_top_k,
            prefix_audit_hook=self._prefix_audit_hook,
            before_llm_call_hook=self._before_llm_call_hook,
        )
        for record in result.candidate_records:
            record.setdefault("source", "progressive")
        return result

    def _resolve_method(self, *, method: str | None, model: str) -> str:
        requested = str(method or self._config.method or "auto").strip().lower()
        if requested in {"", "auto"}:
            if model and self._llm is not None and self._embedding_client is not None:
                return "hybrid"
            if model and self._llm is not None:
                return "progressive"
            if self._embedding_client is not None:
                return "embedding"
            return "bm25"
        if requested in {"bm25", "embedding", "hybrid", "progressive"}:
            return requested
        return "bm25"

    def _ensure_embedding_index(self, choices: Sequence[object]) -> EmbeddingIndex | None:
        if self._embedding_index is not None:
            return self._embedding_index
        if self._embedding_client is None:
            return None
        cache_key = self._choices_cache_key(choices)
        cached = self._embedding_index_cache.get(cache_key)
        if cached is not None:
            return cached
        records = [
            EmbeddingRecord(
                choice_id=str(getattr(choice, "choice_id", "") or ""),
                payload=str(getattr(choice, "payload", "") or ""),
                text=build_bm25_document_text(
                    choice_id=str(getattr(choice, "choice_id", "") or ""),
                    payload=str(getattr(choice, "payload", "") or ""),
                    description=str(getattr(choice, "description", "") or ""),
                ),
                description=str(getattr(choice, "description", "") or ""),
            )
            for choice in choices
            if str(getattr(choice, "choice_id", "") or "").strip() and str(getattr(choice, "payload", "") or "").strip()
        ]
        if not records:
            return None
        model_name = str(getattr(self._embedding_client, "model", "") or "embedding-model")
        index = build_embedding_index(
            records=records,
            embedding_client=self._embedding_client,
            model_name=model_name,
            batch_size=max(1, int(self._config.embedding.batch_size)),
        )
        self._embedding_index_cache[cache_key] = index
        return index

    @staticmethod
    def _choices_cache_key(choices: Sequence[object]) -> str:
        payload = [
            {
                "choice_id": str(getattr(choice, "choice_id", "") or ""),
                "payload": str(getattr(choice, "payload", "") or ""),
                "description": str(getattr(choice, "description", "") or ""),
            }
            for choice in choices
        ]
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _adapt_bm25_result(*, method: str, result: BM25FinderResult) -> ProgressiveFinderResult:
        candidates = [
            FinderCandidate(
                rank=hit.rank,
                item_id=hit.choice_id,
                payload=hit.payload,
                branch_path=(method,),
                label=hit.choice_id,
                description=hit.description,
            )
            for hit in result.hits
        ]
        return ProgressiveFinderResult(
            candidates=candidates,
            trace=FinderTrace(),
            candidate_records=[
                {
                    "rank": hit.rank,
                    "raw_output": hit.choice_id,
                    "resolved_payload": hit.payload,
                    "valid": True,
                    "selected": hit.rank == 1,
                    "choice_id": hit.choice_id,
                    "score": hit.score,
                    "source": method,
                }
                for hit in result.hits
            ],
            summary_lines=[
                f"{hit.rank}. {hit.choice_id} -> {hit.payload} (score={hit.score:.4f}, source={method})"
                for hit in result.hits
            ],
            selected_payload=result.hits[0].payload if result.hits else None,
            selected_rank=result.hits[0].rank if result.hits else -1,
            raw_outputs=[],
            request_messages=[{"role": "user", "content": result.query_text}],
            elapsed_ms=result.elapsed_ms,
        )

    @staticmethod
    def _adapt_embedding_result(*, method: str, result: EmbeddingFinderResult) -> ProgressiveFinderResult:
        candidates = [
            FinderCandidate(
                rank=hit.rank,
                item_id=hit.choice_id,
                payload=hit.payload,
                branch_path=(method,),
                label=hit.choice_id,
                description=hit.description,
            )
            for hit in result.hits
        ]
        return ProgressiveFinderResult(
            candidates=candidates,
            trace=FinderTrace(),
            candidate_records=[
                {
                    "rank": hit.rank,
                    "raw_output": hit.choice_id,
                    "resolved_payload": hit.payload,
                    "valid": True,
                    "selected": hit.rank == 1,
                    "choice_id": hit.choice_id,
                    "score": hit.score,
                    "source": method,
                }
                for hit in result.hits
            ],
            summary_lines=[
                f"{hit.rank}. {hit.choice_id} -> {hit.payload} (score={hit.score:.4f}, source={method})"
                for hit in result.hits
            ],
            selected_payload=result.hits[0].payload if result.hits else None,
            selected_rank=result.hits[0].rank if result.hits else -1,
            raw_outputs=[],
            request_messages=[{"role": "user", "content": result.query_text}],
            elapsed_ms=result.elapsed_ms,
        )

    @staticmethod
    def _adapt_hybrid_result(*, result: HybridFinderResult) -> ProgressiveFinderResult:
        for record in result.fine_result.candidate_records:
            record.setdefault("source", "hybrid")
        if result.coarse_hits:
            result.fine_result.summary_lines = list(result.fine_result.summary_lines) + [
                f"coarse_top_k={len(result.coarse_hits)}"
            ]
        result.fine_result.elapsed_ms = result.elapsed_ms
        return result.fine_result


__all__ = ["Finder", "FinderConfig", "FinderMethod"]
