from __future__ import annotations

import json
import unittest

from finder import build_finder_system_prompt
from orchestrator.cid_tree import CIDTree
from orchestrator.cid_tree.models import CID, NodeSpec, NodeType
from orchestrator.core import NodeRuntime, RoutingEngine
from orchestrator.orchestrator import OrchestratorConfig, _build_speculative_draft_system
from orchestrator.retrieval import RetrieverResult
from orchestrator.utils.naming import to_camel_case, to_pascal_case
from orchestrator.vllm.leaf_id_trie import LeafIdTokenTrie


class _DummyLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        return [""]


def _build_runtime() -> NodeRuntime:
    tree = CIDTree(
        nodes={
            "ROOT": NodeSpec(cid=CID(()), name="ROOT", description="", node_type=NodeType.BRANCH, worker_id=None),
            "skills": NodeSpec(cid=CID.from_str("skills"), name="Skills", description="", node_type=NodeType.BRANCH, worker_id=None),
            "skills.data-processing": NodeSpec(
                cid=CID.from_str("skills.data-processing"),
                name="Data Processing",
                description="Transform and process datasets",
                node_type=NodeType.LEAF,
                worker_id="data-processing",
            ),
            "skills.web-search": NodeSpec(
                cid=CID.from_str("skills.web-search"),
                name="Web Search",
                description="Search the web",
                node_type=NodeType.LEAF,
                worker_id="web-search",
            ),
            "User.Chat": NodeSpec(
                cid=CID.from_str("User.Chat"),
                name="Chat",
                description="Talk to user",
                node_type=NodeType.SYSTEM,
                worker_id="User",
            ),
            "User.Display": NodeSpec(
                cid=CID.from_str("User.Display"),
                name="Display",
                description="Show progress to user",
                node_type=NodeType.SYSTEM,
                worker_id="User",
            ),
        }
    )
    return NodeRuntime(cid_tree=tree)


def _build_engine(*, top_k: int = 4, trie_enabled: bool = True) -> RoutingEngine:
    runtime = _build_runtime()
    config = OrchestratorConfig(
        routing_model="router-model",
        preset="nodes: []",
        flow_mode="retriever",
        retriever_model="draft-model",
        retriever_top_k=top_k,
        retriever_batch_size=2,
        retriever_trie_constrained_decoding_enabled=trie_enabled,
    )
    return RoutingEngine(
        config=config,
        llm=_DummyLLM(),
        draft_llm=_DummyLLM(),
        node_runtime=runtime,
        routing_system="route",
        retriever_system="draft",
    )


class LeafBeamModeTests(unittest.TestCase):
    def test_finder_prompt_builder_is_owned_by_finder_module(self) -> None:
        prompt = build_finder_system_prompt(
            tree_cid_hierarchy="- Skills [category]\n  - DataProcessing [worker]: Transform and process datasets",
            top_k=2,
        )
        self.assertIn("你是一个 finder", prompt)
        self.assertIn("从给定树中选出最适合当前 query 的 2 个 worker", prompt)
        self.assertIn("DataProcessing [worker]", prompt)

    def test_to_camel_case_exposes_leaf_ids_for_llm(self) -> None:
        self.assertEqual(to_camel_case("data-processing"), "dataProcessing")
        self.assertEqual(to_camel_case("playwright-local"), "playwrightLocal")
        self.assertEqual(to_pascal_case("data-processing"), "DataProcessing")

    def test_retriever_prompt_uses_leaf_catalog_and_pascal_case(self) -> None:
        runtime = _build_runtime()
        config = OrchestratorConfig(
            routing_model="router-model",
            preset="nodes: []",
            flow_mode="retriever",
            retriever_top_k=4,
        )
        prompt = _build_speculative_draft_system(runtime, config, "", "")
        self.assertIn("从 ROOT 可见的树：", prompt)
        self.assertIn("- Skills [category]", prompt)
        self.assertIn("- DataProcessing [worker]: Transform and process datasets", prompt)
        self.assertIn("- WebSearch [worker]: Search the web", prompt)
        self.assertNotIn("- User", prompt)
        self.assertNotIn("User.Chat", prompt)
        self.assertNotIn("User.Display", prompt)
        self.assertNotIn("- Guard", prompt)

    def test_retriever_prompt_uses_unique_llm_ids_for_duplicate_workers(self) -> None:
        tree = CIDTree(
            nodes={
                "ROOT": NodeSpec(cid=CID(()), name="ROOT", description="", node_type=NodeType.BRANCH, worker_id=None),
                "Local": NodeSpec(cid=CID.from_str("Local"), name="Local", description="", node_type=NodeType.BRANCH, worker_id=None),
                "Local.CityInfo": NodeSpec(
                    cid=CID.from_str("Local.CityInfo"),
                    name="City Info",
                    description="Local information worker",
                    node_type=NodeType.LEAF,
                    worker_id="tool.bing",
                ),
                "Weather": NodeSpec(cid=CID.from_str("Weather"), name="Weather", description="", node_type=NodeType.BRANCH, worker_id=None),
                "Weather.Forecast": NodeSpec(
                    cid=CID.from_str("Weather.Forecast"),
                    name="Forecast",
                    description="Weather lookup worker",
                    node_type=NodeType.LEAF,
                    worker_id="tool.bing",
                ),
            }
        )
        runtime = NodeRuntime(cid_tree=tree)
        config = OrchestratorConfig(
            routing_model="router-model",
            preset="nodes: []",
            flow_mode="retriever",
            retriever_top_k=2,
        )
        prompt = _build_speculative_draft_system(runtime, config, "", "")
        self.assertIn("- CityInfo [worker]: Local information worker", prompt)
        self.assertIn("- Forecast [worker]: Weather lookup worker", prompt)
        self.assertNotIn("- ToolBing [worker]", prompt)

    def test_retriever_trie_payload_serializes_exclusions(self) -> None:
        engine = _build_engine(top_k=4, trie_enabled=True)
        payload = engine._build_draft_constraint_extra_body(
            CID(()),
            excluded_leaf_ids=["DataProcessing", "WebSearch"],
        )
        assert payload is not None
        self.assertEqual(payload["vllm_xargs"]["constraint_type"], "leaf_id_multicid_trie")
        self.assertEqual(
            json.loads(payload["vllm_xargs"]["leaf_ids_json"]),
            ["DataProcessing", "WebSearch"],
        )
        self.assertEqual(
            json.loads(payload["vllm_xargs"]["excluded_leaf_ids_json"]),
            ["DataProcessing", "WebSearch"],
        )

    def test_leaf_id_trie_allows_only_valid_next_tokens(self) -> None:
        trie = LeafIdTokenTrie()
        trie.insert([11, 12, 13], leaf_id="dataProcessing")
        trie.insert([11, 22], leaf_id="webSearch")
        self.assertEqual(trie.allowed_next_token_ids([]), {11})
        self.assertEqual(trie.allowed_next_token_ids([11]), {12, 22})
        self.assertTrue(trie.is_terminal([11, 22]))
        self.assertFalse(trie.is_terminal([11]))

    def test_draft_leaf_choices_exclude_system_nodes_by_default(self) -> None:
        engine = _build_engine(top_k=2, trie_enabled=True)
        choices = engine._draft_leaf_choices()
        self.assertEqual([item.cid for item in choices], ["skills.data-processing", "skills.web-search"])

    def test_system_nodes_get_unique_llm_ids_when_included(self) -> None:
        runtime = _build_runtime()
        choices = runtime.list_draft_leaf_choices(
            include_user_nodes=True,
            include_system_nodes=True,
            selection_level="leaf",
        )
        llm_ids = {item.cid: item.llm_id for item in choices}
        self.assertEqual(llm_ids["User.Chat"], "UserChat")
        self.assertEqual(llm_ids["User.Display"], "UserDisplay")

    def test_duplicate_worker_ids_fall_back_to_unique_leaf_terms(self) -> None:
        tree = CIDTree(
            nodes={
                "ROOT": NodeSpec(cid=CID(()), name="ROOT", description="", node_type=NodeType.BRANCH, worker_id=None),
                "Daily": NodeSpec(cid=CID.from_str("Daily"), name="Daily", description="", node_type=NodeType.BRANCH, worker_id=None),
                "Daily.Outing": NodeSpec(cid=CID.from_str("Daily.Outing"), name="Outing", description="", node_type=NodeType.BRANCH, worker_id=None),
                "Daily.Outing.WeekendPlan": NodeSpec(
                    cid=CID.from_str("Daily.Outing.WeekendPlan"),
                    name="Weekend Plan",
                    description="Plan a weekend outing",
                    node_type=NodeType.LEAF,
                    worker_id="tool.life",
                ),
                "Daily.Outing.IndoorFallback": NodeSpec(
                    cid=CID.from_str("Daily.Outing.IndoorFallback"),
                    name="Indoor Fallback",
                    description="Find an indoor alternative",
                    node_type=NodeType.LEAF,
                    worker_id="tool.life",
                ),
            }
        )
        runtime = NodeRuntime(cid_tree=tree)
        choices = runtime.list_draft_leaf_choices(include_user_nodes=False, include_system_nodes=False, selection_level="leaf")
        llm_ids = {item.cid: item.llm_id for item in choices}
        self.assertEqual(llm_ids["Daily.Outing.WeekendPlan"], "WeekendPlan")
        self.assertEqual(llm_ids["Daily.Outing.IndoorFallback"], "IndoorFallback")

    def test_retrieve_top_k_api_remains_available_in_router_mode(self) -> None:
        engine = _build_engine(top_k=2, trie_enabled=True)
        engine._config.flow_mode = "router"

        class _FakeRetriever:
            def refresh_system_prompt(self, system_prompt: str) -> None:
                self.system_prompt = system_prompt

            def retrieve_top_k(self, *, model: str, query, top_k: int):
                self.model = model
                self.query = query
                self.top_k = top_k
                return RetrieverResult(
                    candidate_records=[
                        {"rank": 1, "raw_output": "DataProcessing", "resolved_cid": "skills.data-processing", "valid": True, "selected": True},
                        {"rank": 2, "raw_output": "WebSearch", "resolved_cid": "skills.web-search", "valid": True, "selected": False},
                    ],
                    summary_lines=[],
                    selected_cid="skills.data-processing",
                    selected_rank=1,
                    raw_outputs=["DataProcessing\nWebSearch"],
                    request_messages=[{"role": "system", "content": "draft"}],
                )

        engine._retriever = _FakeRetriever()  # type: ignore[assignment]
        records = engine.retrieve_top_k("From User: process and search", top_k=2)
        self.assertEqual(
            [item["resolved_cid"] for item in records],
            ["skills.data-processing", "skills.web-search"],
        )

    def test_draft_prompt_matches_user_message_format(self) -> None:
        engine = _build_engine(top_k=2, trie_enabled=True)
        engine._conversation.record_user("please process my data")
        routing_prompt = engine.build_routing_prompt(CID(()))
        retriever_prompt = engine.build_retriever_prompt(CID(()))
        self.assertEqual(retriever_prompt, routing_prompt)
        self.assertEqual(retriever_prompt, "From User: please process my data")

    def test_runtime_history_messages_use_from_runtime_prefix(self) -> None:
        engine = _build_engine(top_k=2, trie_enabled=True)
        engine._conversation.record_runtime("Routing State\nUser Goal: test", kind="routing_state")
        messages = engine._conversation.format_history_messages()
        self.assertEqual(
            messages,
            [{"role": "user", "content": "From Runtime: Routing State\nUser Goal: test"}],
        )

    def test_draft_top_k_request_uses_plain_user_message(self) -> None:
        engine = _build_engine(top_k=2, trie_enabled=False)
        recorder = _DummyLLM()
        engine._draft_llm = recorder  # type: ignore[assignment]
        engine.call_draft_model_top_k(
            "draft-model",
            "From User: test",
            CID(()),
            top_k=1,
            record_history=False,
        )
        self.assertEqual(
            recorder.calls[0]["messages"][-1]["content"],
            "From User: test",
        )

    def test_retriever_flow_returns_selected_worker_for_execution(self) -> None:
        engine = _build_engine(top_k=2, trie_enabled=True)
        engine._conversation.record_user("please process my data")

        class _FakeRetriever:
            def refresh_system_prompt(self, system_prompt: str) -> None:
                self.system_prompt = system_prompt

            def retrieve_top_k(self, *, model: str, query, top_k: int):
                return RetrieverResult(
                    candidate_records=[
                        {
                            "rank": 1,
                            "raw_output": "DataProcessing",
                            "resolved_cid": "skills.data-processing",
                            "valid": True,
                            "selected": True,
                        },
                        {
                            "rank": 2,
                            "raw_output": "WebSearch",
                            "resolved_cid": "skills.web-search",
                            "valid": True,
                            "selected": False,
                        },
                    ],
                    summary_lines=[],
                    selected_cid="skills.data-processing",
                    selected_rank=1,
                    raw_outputs=["DataProcessing\nWebSearch"],
                    request_messages=[{"role": "system", "content": "draft"}],
                )

        engine._retriever = _FakeRetriever()  # type: ignore[assignment]
        response = next(engine.run())
        self.assertEqual(response.status.name, "EXECUTING")
        self.assertEqual(response.next_speaker, "data-processing")
        self.assertEqual(response.instruction, "please process my data")
        self.assertEqual(response.draft_candidates[0]["resolved_cid"], "skills.data-processing")


if __name__ == "__main__":
    unittest.main()
