from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from demo import web_demo


class DemoWebDemoTests(unittest.TestCase):
    def test_normalize_algorithm_supports_new_finder_methods(self) -> None:
        self.assertEqual(web_demo._normalize_algorithm("auto"), "auto")
        self.assertEqual(web_demo._normalize_algorithm("bm25"), "bm25")
        self.assertEqual(web_demo._normalize_algorithm("progressive"), "progressive")
        self.assertEqual(web_demo._normalize_algorithm("embedding"), "embedding")
        self.assertEqual(web_demo._normalize_algorithm("hybrid"), "hybrid")
        self.assertEqual(web_demo._normalize_algorithm("unknown"), "auto")

    def test_iter_finder_mode_turn_events_emits_top_k_and_final(self) -> None:
        fake_candidates = [
            {
                "rank": 1,
                "raw_output": "Alpha",
                "resolved_cid": "worker.alpha",
                "valid": True,
                "selected": True,
                "score": 3.2,
                "source": "bm25",
            }
        ]
        with patch.object(web_demo, "_finder_candidates", return_value=(fake_candidates, 12.5)):
            events = list(web_demo.iter_finder_mode_turn_events("hello", object(), method="bm25"))

        self.assertEqual(events[0]["type"], "log")
        self.assertEqual(events[1]["phase"], "bm25_top_k")
        self.assertEqual(events[1]["candidates"], fake_candidates)
        self.assertEqual(events[-1]["final_message"], "1. Alpha -> worker.alpha (selected, score=3.2000)")

    def test_iter_hybrid_turn_events_emits_route_and_fusion_phases(self) -> None:
        coarse = [{"rank": 1, "raw_output": "Alpha", "resolved_cid": "worker.alpha", "valid": True, "selected": False, "score": 1.2}]
        fine = [{"rank": 1, "raw_output": "Alpha", "resolved_cid": "worker.alpha", "valid": True, "selected": True, "score": None}]
        extras = {
            "bm25_candidates": [{"rank": 1, "raw_output": "Alpha", "resolved_cid": "worker.alpha", "valid": True, "selected": False, "score": 2.0}],
            "embedding_candidates": [{"rank": 1, "raw_output": "Alpha", "resolved_cid": "worker.alpha", "valid": True, "selected": False, "score": 0.9}],
            "expanded_candidates": [{"rank": 1, "raw_output": "Alpha", "resolved_cid": "worker.alpha", "valid": True, "selected": False, "score": 1.8}],
            "expanded_query": "expanded alpha query",
        }
        with patch.object(web_demo, "_hybrid_candidates", return_value=(coarse, fine, 20.0, extras)):
            events = list(web_demo.iter_hybrid_turn_events("hello", object()))

        phases = [event.get("phase") for event in events if event.get("type") == "draft_top_k"]
        self.assertEqual(
            phases,
            [
                "hybrid_bm25_top_k",
                "hybrid_embedding_top_k",
                "hybrid_expanded_bm25_top_k",
                "hybrid_fused_top_k",
                "hybrid_fine_top_k",
            ],
        )
        self.assertEqual(events[-1]["final_message"], "1. Alpha -> worker.alpha (selected)")

    def test_build_demo_retriever_reuses_offline_embedding_index_for_embedding_mode(self) -> None:
        fake_index = object()
        captured: dict[str, object] = {}

        class _FakeRetriever:
            def __init__(self, **kwargs) -> None:
                captured.update(kwargs)

            def refresh_system_prompt(self, system_prompt: str) -> None:
                captured["system_prompt"] = system_prompt

        engine = SimpleNamespace(
            _demo_retriever_cache={},
            _config=SimpleNamespace(
                retriever_top_k=10,
                retriever_batch_size=1,
                retriever_max_tokens=48,
                retriever_trie_constrained_decoding_enabled=False,
                retriever_trie_constraint_allow_user_nodes=True,
                retriever_trie_constraint_max_candidates=512,
                retriever_trie_constraint_fallback_cid="User.Chat",
            ),
            _draft_llm=object(),
            _embedding_ranker=SimpleNamespace(_embedding_client=object()),
            _node_runtime=object(),
            _retriever_system="retriever-system",
            _record_debug_event=None,
            _write_prefix_audit=None,
            _reserve_llm_call=None,
        )
        orchestrator = SimpleNamespace(_engine=engine)

        with patch.object(web_demo, "_ensure_embedding_index", return_value=fake_index), patch.object(
            web_demo, "CIDTreeTopKRetriever", _FakeRetriever
        ):
            web_demo._build_demo_retriever(orchestrator, method="embedding")

        self.assertIs(captured["embedding_index"], fake_index)

    def test_build_demo_retriever_skips_embedding_index_for_progressive_mode(self) -> None:
        captured: dict[str, object] = {}

        class _FakeRetriever:
            def __init__(self, **kwargs) -> None:
                captured.update(kwargs)

            def refresh_system_prompt(self, system_prompt: str) -> None:
                captured["system_prompt"] = system_prompt

        engine = SimpleNamespace(
            _demo_retriever_cache={},
            _config=SimpleNamespace(
                retriever_top_k=10,
                retriever_batch_size=1,
                retriever_max_tokens=48,
                retriever_trie_constrained_decoding_enabled=False,
                retriever_trie_constraint_allow_user_nodes=True,
                retriever_trie_constraint_max_candidates=512,
                retriever_trie_constraint_fallback_cid="User.Chat",
            ),
            _draft_llm=object(),
            _embedding_ranker=SimpleNamespace(_embedding_client=object()),
            _node_runtime=object(),
            _retriever_system="retriever-system",
            _record_debug_event=None,
            _write_prefix_audit=None,
            _reserve_llm_call=None,
        )
        orchestrator = SimpleNamespace(_engine=engine)

        with patch.object(web_demo, "_ensure_embedding_index", side_effect=AssertionError("should not load index")), patch.object(
            web_demo, "CIDTreeTopKRetriever", _FakeRetriever
        ):
            web_demo._build_demo_retriever(orchestrator, method="progressive")

        self.assertIsNone(captured["embedding_index"])

    def test_debug_event_to_log_formats_progressive_disclosure(self) -> None:
        event = {
            "type": "progressive_action",
            "phase": "disclose_candidates",
            "choice_count": 128,
            "top_k": 10,
            "batch_size": 2,
            "trie_constrained_decoding_enabled": True,
        }

        log = web_demo._debug_event_to_log(event)

        self.assertIsNotNone(log)
        assert log is not None
        self.assertEqual(log["kind"], "system_action")
        self.assertEqual(log["title"], "披露候选集")
        self.assertIn("候选数=128", str(log["message"]))
        self.assertIn("trie=on", str(log["message"]))

    def test_debug_event_to_log_formats_retriever_iteration(self) -> None:
        event = {
            "type": "retriever_iteration",
            "round": 2,
            "request_k": 3,
            "remaining": 7,
            "outputs": ["ToolBing", "WeatherForecast"],
            "new_valid_payloads": ["Skills.Tools.weather-forecast"],
            "excluded_choice_ids": ["ToolBing"],
            "status": "ok",
        }

        log = web_demo._debug_event_to_log(event)

        self.assertIsNotNone(log)
        assert log is not None
        self.assertEqual(log["title"], "第 2 轮筛选")
        self.assertIn("request_k=3", str(log["message"]))
        self.assertIn("新增有效=1", str(log["message"]))


if __name__ == "__main__":
    unittest.main()
