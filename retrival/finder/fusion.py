from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence


@dataclass(frozen=True)
class FusionHit:
    rank: int
    choice_id: str
    payload: str
    score: float
    text: str
    description: str = ""
    source_ranks: Dict[str, int] = field(default_factory=dict)
    source_scores: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)


def weighted_reciprocal_rank_fusion(
    *,
    ranked_lists: Mapping[str, Sequence[object]],
    weights: Mapping[str, float] | None = None,
    rrf_k: int = 60,
) -> list[FusionHit]:
    aggregated: Dict[str, Dict[str, object]] = {}
    resolved_weights = {str(name): float(value) for name, value in dict(weights or {}).items()}
    for source_name, ranked_items in ranked_lists.items():
        route_name = str(source_name)
        route_weight = resolved_weights.get(route_name, 1.0)
        for index, item in enumerate(ranked_items, start=1):
            rank = max(1, int(getattr(item, "rank", index) or index))
            payload = str(getattr(item, "payload", "") or "")
            choice_id = str(getattr(item, "choice_id", "") or payload)
            if not payload and not choice_id:
                continue
            key = payload or choice_id
            score = route_weight / (max(1, int(rrf_k)) + rank)
            bucket = aggregated.setdefault(
                key,
                {
                    "choice_id": choice_id,
                    "payload": payload,
                    "text": str(getattr(item, "text", "") or ""),
                    "description": str(getattr(item, "description", "") or ""),
                    "metadata": dict(getattr(item, "metadata", {}) or {}),
                    "score": 0.0,
                    "source_ranks": {},
                    "source_scores": {},
                },
            )
            bucket["score"] = float(bucket["score"]) + score
            bucket["source_ranks"][route_name] = rank
            bucket["source_scores"][route_name] = float(getattr(item, "score", 0.0) or 0.0)
            if not bucket["text"] and getattr(item, "text", None):
                bucket["text"] = str(getattr(item, "text", "") or "")
            if not bucket["description"] and getattr(item, "description", None):
                bucket["description"] = str(getattr(item, "description", "") or "")
    hits = [
        FusionHit(
            rank=0,
            choice_id=str(bucket["choice_id"]),
            payload=str(bucket["payload"]),
            score=float(bucket["score"]),
            text=str(bucket["text"]),
            description=str(bucket["description"]),
            source_ranks=dict(bucket["source_ranks"]),
            source_scores=dict(bucket["source_scores"]),
            metadata=dict(bucket["metadata"]),
        )
        for bucket in aggregated.values()
    ]
    hits.sort(
        key=lambda hit: (
            -hit.score,
            min(hit.source_ranks.values()) if hit.source_ranks else 10**9,
            hit.choice_id,
            hit.payload,
        )
    )
    return [
        FusionHit(
            rank=index,
            choice_id=hit.choice_id,
            payload=hit.payload,
            score=hit.score,
            text=hit.text,
            description=hit.description,
            source_ranks=dict(hit.source_ranks),
            source_scores=dict(hit.source_scores),
            metadata=dict(hit.metadata or {}),
        )
        for index, hit in enumerate(hits, start=1)
    ]


def resolve_adaptive_candidate_pool(
    *,
    fused_hits: Sequence[FusionHit],
    top_k: int,
    default_pool_size: int,
    min_candidates: int,
    margin_threshold: float,
) -> int:
    if not fused_hits:
        return 0
    lower_bound = min(
        len(fused_hits),
        max(1, int(top_k), max(1, int(min_candidates))),
    )
    upper_bound = min(
        len(fused_hits),
        max(lower_bound, int(default_pool_size)),
    )
    if upper_bound <= lower_bound:
        return upper_bound
    resolved_margin = max(0.0, float(margin_threshold))
    for candidate_count in range(lower_bound, upper_bound):
        previous = float(fused_hits[candidate_count - 1].score)
        current = float(fused_hits[candidate_count].score)
        if previous <= 0.0:
            continue
        relative_gap = max(0.0, previous - current) / previous
        if relative_gap >= resolved_margin:
            return candidate_count
    return upper_bound


__all__ = [
    "FusionHit",
    "resolve_adaptive_candidate_pool",
    "weighted_reciprocal_rank_fusion",
]
