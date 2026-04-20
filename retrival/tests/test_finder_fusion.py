from __future__ import annotations

import unittest

from finder.embedding import EmbeddingHit
from finder.fusion import resolve_adaptive_candidate_pool, weighted_reciprocal_rank_fusion


class FinderFusionTests(unittest.TestCase):
    def test_weighted_rrf_fuses_multiple_routes_and_keeps_source_ranks(self) -> None:
        fused = weighted_reciprocal_rank_fusion(
            ranked_lists={
                "bm25": [
                    EmbeddingHit(rank=1, choice_id="Alpha", payload="worker.alpha", score=2.0, text="alpha", description="Alpha"),
                    EmbeddingHit(rank=2, choice_id="Beta", payload="worker.beta", score=1.5, text="beta", description="Beta"),
                ],
                "embedding": [
                    EmbeddingHit(rank=1, choice_id="Beta", payload="worker.beta", score=0.9, text="beta", description="Beta"),
                    EmbeddingHit(rank=2, choice_id="Alpha", payload="worker.alpha", score=0.8, text="alpha", description="Alpha"),
                ],
            },
            weights={"bm25": 1.0, "embedding": 1.0},
            rrf_k=10,
        )

        self.assertEqual([hit.choice_id for hit in fused[:2]], ["Alpha", "Beta"])
        self.assertEqual(fused[0].source_ranks, {"bm25": 1, "embedding": 2})
        self.assertEqual(fused[1].source_ranks, {"bm25": 2, "embedding": 1})

    def test_resolve_adaptive_candidate_pool_cuts_on_large_score_gap(self) -> None:
        fused = weighted_reciprocal_rank_fusion(
            ranked_lists={
                "bm25": [
                    EmbeddingHit(rank=1, choice_id="Alpha", payload="worker.alpha", score=1.0, text="alpha"),
                    EmbeddingHit(rank=2, choice_id="Beta", payload="worker.beta", score=0.9, text="beta"),
                    EmbeddingHit(rank=30, choice_id="Gamma", payload="worker.gamma", score=0.1, text="gamma"),
                ],
                "embedding": [
                    EmbeddingHit(rank=1, choice_id="Alpha", payload="worker.alpha", score=1.0, text="alpha"),
                    EmbeddingHit(rank=2, choice_id="Beta", payload="worker.beta", score=0.9, text="beta"),
                    EmbeddingHit(rank=30, choice_id="Gamma", payload="worker.gamma", score=0.1, text="gamma"),
                ],
            },
            rrf_k=1,
        )

        pool_size = resolve_adaptive_candidate_pool(
            fused_hits=fused,
            top_k=1,
            default_pool_size=3,
            min_candidates=2,
            margin_threshold=0.4,
        )

        self.assertEqual(pool_size, 2)


if __name__ == "__main__":
    unittest.main()
