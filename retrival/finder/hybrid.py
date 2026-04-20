from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, List, Sequence

from builder.embedding_index import EmbeddingClient, EmbeddingIndex

from .bm25 import BM25Document, BM25Finder, BM25FinderConfig, BM25Hit, lexical_tokenize
from .embedding import EmbeddingFinder, EmbeddingFinderConfig, EmbeddingHit, normalize_query_text
from .fusion import FusionHit, resolve_adaptive_candidate_pool, weighted_reciprocal_rank_fusion
from .progressive import CompletionClient, ProgressiveFinder, ProgressiveFinderConfig, ProgressiveFinderResult, RetrieverChoice
from .prompting import build_finder_catalog_prompt, build_finder_query_expansion_prompt


@dataclass(frozen=True)
class HybridFinderConfig:
    coarse_top_k: int = 50
    fine_top_k: int = 10
    bm25_weight: float = 1.0
    embedding_weight: float = 1.0
    expansion_weight: float = 0.7
    rrf_k: int = 60
    enable_query_expansion: bool = True
    query_expansion_max_tokens: int = 96
    query_expansion_trigger_max_terms: int = 6
    query_expansion_min_overlap: int = 1
    adaptive_truncation: bool = True
    fine_candidate_multiplier: int = 4
    adaptive_min_candidates: int = 4
    adaptive_margin_threshold: float = 0.15
    topk_config: ProgressiveFinderConfig = field(default_factory=ProgressiveFinderConfig)


@dataclass
class HybridFinderResult:
    coarse_hits: List[FusionHit]
    fine_result: ProgressiveFinderResult
    bm25_hits: List[BM25Hit] = field(default_factory=list)
    embedding_hits: List[EmbeddingHit] = field(default_factory=list)
    expanded_query: str = ""
    expanded_bm25_hits: List[BM25Hit] = field(default_factory=list)
    elapsed_ms: float = 0.0


class HybridFinder:
    def __init__(
        self,
        *,
        llm: CompletionClient,
        embedding_client: EmbeddingClient,
        index: EmbeddingIndex,
        config: HybridFinderConfig | None = None,
        debug_event_hook: Any | None = None,
        prefix_audit_hook: Any | None = None,
        before_llm_call_hook: Any | None = None,
    ) -> None:
        self._llm = llm
        self._embedding_finder = EmbeddingFinder(
            embedding_client=embedding_client,
            index=index,
            config=EmbeddingFinderConfig(top_k=max(1, int((config or HybridFinderConfig()).coarse_top_k))),
        )
        self._bm25_finder = BM25Finder(
            documents=[
                BM25Document(
                    choice_id=record.choice_id,
                    payload=record.payload,
                    text=record.text,
                    description=record.description,
                    metadata=dict(record.metadata or {}),
                )
                for record in index.records
            ],
            config=BM25FinderConfig(top_k=max(1, int((config or HybridFinderConfig()).coarse_top_k))),
        )
        self._config = config or HybridFinderConfig()
        self._debug_event_hook = debug_event_hook
        self._prefix_audit_hook = prefix_audit_hook
        self._before_llm_call_hook = before_llm_call_hook

    def retrieve_top_k(
        self,
        *,
        model: str,
        query: str | Sequence[dict[str, str]],
        top_k: int | None = None,
        coarse_top_k: int | None = None,
    ) -> HybridFinderResult:
        started = perf_counter()
        resolved_fine_top_k = max(1, int(top_k if top_k is not None else self._config.fine_top_k))
        resolved_coarse_top_k = max(resolved_fine_top_k, int(coarse_top_k if coarse_top_k is not None else self._config.coarse_top_k))
        query_text = normalize_query_text(query)
        bm25_result = self._bm25_finder.retrieve_top_k(query=query, top_k=resolved_coarse_top_k)
        embedding_result = self._embedding_finder.retrieve_top_k(query=query, top_k=resolved_coarse_top_k)
        expanded_query = ""
        expanded_bm25_hits: List[BM25Hit] = []
        if self._should_expand_query(
            query_text=query_text,
            fine_top_k=resolved_fine_top_k,
            bm25_hits=bm25_result.hits,
            embedding_hits=embedding_result.hits,
        ):
            expanded_query = self._expand_query(model=model, query_text=query_text)
            if expanded_query:
                expanded_bm25_hits = list(self._bm25_finder.retrieve_top_k(query=expanded_query, top_k=resolved_coarse_top_k).hits)

        fused_hits = weighted_reciprocal_rank_fusion(
            ranked_lists={
                "bm25": bm25_result.hits,
                "embedding": embedding_result.hits,
                **({"expanded_bm25": expanded_bm25_hits} if expanded_bm25_hits else {}),
            },
            weights={
                "bm25": float(self._config.bm25_weight),
                "embedding": float(self._config.embedding_weight),
                "expanded_bm25": float(self._config.expansion_weight),
            },
            rrf_k=max(1, int(self._config.rrf_k)),
        )
        rerank_pool_size = self._resolve_rerank_pool_size(
            fused_hits=fused_hits,
            fine_top_k=resolved_fine_top_k,
            coarse_top_k=resolved_coarse_top_k,
            query_text=query_text,
        )
        coarse_choices = [
            RetrieverChoice(
                choice_id=hit.choice_id,
                payload=hit.payload,
                description=self._build_hybrid_choice_description(hit),
            )
            for hit in fused_hits[:rerank_pool_size]
        ]
        system_prompt = build_finder_catalog_prompt(
            choices=coarse_choices,
            top_k=resolved_fine_top_k,
        )
        retriever = ProgressiveFinder(
            llm=self._llm,
            config=ProgressiveFinderConfig(
                top_k=resolved_fine_top_k,
                batch_size=self._config.topk_config.batch_size,
                max_tokens=self._config.topk_config.max_tokens,
                trie_constrained_decoding_enabled=self._config.topk_config.trie_constrained_decoding_enabled,
                trie_constraint_allow_user_nodes=self._config.topk_config.trie_constraint_allow_user_nodes,
                trie_constraint_max_candidates=self._config.topk_config.trie_constraint_max_candidates,
                trie_constraint_fallback_payload=self._config.topk_config.trie_constraint_fallback_payload,
                request_timeout=self._config.topk_config.request_timeout,
            ),
            debug_event_hook=self._debug_event_hook,
        )
        fine_result = retriever.retrieve_top_k(
            model=model,
            query=query,
            choices=coarse_choices,
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
            system_prompt=system_prompt,
            top_k=resolved_fine_top_k,
            prefix_audit_hook=self._prefix_audit_hook,
            before_llm_call_hook=self._before_llm_call_hook,
        )
        return HybridFinderResult(
            coarse_hits=list(fused_hits),
            fine_result=fine_result,
            bm25_hits=list(bm25_result.hits),
            embedding_hits=list(embedding_result.hits),
            expanded_query=expanded_query,
            expanded_bm25_hits=list(expanded_bm25_hits),
            elapsed_ms=round((perf_counter() - started) * 1000, 2),
        )

    def _should_expand_query(
        self,
        *,
        query_text: str,
        fine_top_k: int,
        bm25_hits: Sequence[BM25Hit],
        embedding_hits: Sequence[EmbeddingHit],
    ) -> bool:
        if not self._config.enable_query_expansion:
            return False
        query_terms = lexical_tokenize(query_text)
        if not query_terms or len(query_terms) > max(1, int(self._config.query_expansion_trigger_max_terms)):
            return False
        head = max(1, int(fine_top_k))
        bm25_payloads = {hit.payload for hit in bm25_hits[:head]}
        embedding_payloads = {hit.payload for hit in embedding_hits[:head]}
        overlap = len(bm25_payloads & embedding_payloads)
        return overlap < max(0, int(self._config.query_expansion_min_overlap))

    def _expand_query(self, *, model: str, query_text: str) -> str:
        prompt = build_finder_query_expansion_prompt(query_text=query_text)
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": query_text}]
        request_detail = {
            "type": "finder_io",
            "phase": "request",
            "stage": "expand_query",
            "model": model,
            "messages": messages,
            "max_tokens": int(self._config.query_expansion_max_tokens),
        }
        if self._debug_event_hook is not None:
            self._debug_event_hook(dict(request_detail))
        if self._prefix_audit_hook is not None:
            self._prefix_audit_hook("finder_query_expansion", model, messages)
        if self._before_llm_call_hook is not None:
            self._before_llm_call_hook()
        outputs = self._llm.complete(
            model=model,
            messages=messages,
            max_tokens=int(self._config.query_expansion_max_tokens),
            stop_sequences=None,
            extra_body_override=None,
            n=1,
            request_timeout=self._config.topk_config.request_timeout,
        )
        response_detail = {
            "type": "finder_io",
            "phase": "response",
            "stage": "expand_query",
            "model": model,
            "outputs": list(outputs),
        }
        if self._debug_event_hook is not None:
            self._debug_event_hook(dict(response_detail))
        if not outputs:
            return ""
        return " ".join(str(outputs[0]).split())

    def _resolve_rerank_pool_size(
        self,
        *,
        fused_hits: Sequence[FusionHit],
        fine_top_k: int,
        coarse_top_k: int,
        query_text: str,
    ) -> int:
        default_pool_size = min(
            len(fused_hits),
            max(
                fine_top_k,
                min(
                    coarse_top_k,
                    max(int(self._config.adaptive_min_candidates), fine_top_k * max(1, int(self._config.fine_candidate_multiplier))),
                ),
            ),
        )
        if not self._config.adaptive_truncation:
            return default_pool_size
        if self._looks_multi_intent(query_text):
            default_pool_size = min(len(fused_hits), max(default_pool_size, fine_top_k * (max(1, int(self._config.fine_candidate_multiplier)) + 1)))
        return resolve_adaptive_candidate_pool(
            fused_hits=fused_hits,
            top_k=fine_top_k,
            default_pool_size=default_pool_size,
            min_candidates=max(fine_top_k, int(self._config.adaptive_min_candidates)),
            margin_threshold=float(self._config.adaptive_margin_threshold),
        )

    @staticmethod
    def _looks_multi_intent(query_text: str) -> bool:
        text = f" {str(query_text or '').lower()} "
        markers = [" and ", " then ", " also ", " plus ", " 同时 ", " 并且 ", " 以及 "]
        return any(marker in text for marker in markers)

    @staticmethod
    def _build_hybrid_choice_description(hit: FusionHit) -> str:
        description = str(hit.description or hit.text or "").strip()
        sources = ", ".join(f"{name}#{rank}" for name, rank in sorted(hit.source_ranks.items(), key=lambda item: (item[1], item[0])))
        if sources:
            if description:
                return f"{description} [signals: {sources}]"
            return f"[signals: {sources}]"
        return description


__all__ = ["HybridFinder", "HybridFinderConfig", "HybridFinderResult"]
