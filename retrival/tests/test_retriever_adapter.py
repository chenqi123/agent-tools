from __future__ import annotations

import unittest

from finder import ProgressiveFinderResult
from orchestrator.cid_tree import CIDTree
from orchestrator.cid_tree.models import CID, NodeSpec, NodeType
from orchestrator.core.runtime import NodeRuntime
from orchestrator.retrieval import CIDTreeTopKRetriever, RetrieverConfig


class _FakeLLM:
    def complete(self, **kwargs):
        return [""]


def _build_runtime() -> NodeRuntime:
    tree = CIDTree(
        nodes={
            "ROOT": NodeSpec(cid=CID(()), name="ROOT", description="", node_type=NodeType.BRANCH, worker_id=None),
            "Skills": NodeSpec(cid=CID.from_str("Skills"), name="Skills", description="", node_type=NodeType.BRANCH, worker_id=None),
            "Skills.Data": NodeSpec(cid=CID.from_str("Skills.Data"), name="Data", description="", node_type=NodeType.BRANCH, worker_id=None),
            "Skills.Data.data-processing": NodeSpec(
                cid=CID.from_str("Skills.Data.data-processing"),
                name="Data Processing",
                description="Transform and process data",
                node_type=NodeType.LEAF,
                worker_id="data-processing",
            ),
            "Skills.web-search": NodeSpec(
                cid=CID.from_str("Skills.web-search"),
                name="Web Search",
                description="Search the web",
                node_type=NodeType.LEAF,
                worker_id="web-search",
            ),
            "User.Chat": NodeSpec(
                cid=CID.from_str("User.Chat"),
                name="Chat",
                description="Talk with user",
                node_type=NodeType.SYSTEM,
                worker_id="User",
            ),
            "User.Display": NodeSpec(
                cid=CID.from_str("User.Display"),
                name="Display",
                description="Display progress",
                node_type=NodeType.SYSTEM,
                worker_id="User",
            ),
        }
    )
    return NodeRuntime(cid_tree=tree)


class RetrieverAdapterTests(unittest.TestCase):
    def _build_retriever(self) -> CIDTreeTopKRetriever:
        return CIDTreeTopKRetriever(
            llm=_FakeLLM(),  # type: ignore[arg-type]
            node_runtime=_build_runtime(),
            system_prompt="retriever-system",
            config=RetrieverConfig(top_k=3, batch_size=2, trie_constraint_allow_user_nodes=True),
        )

    def test_draft_leaf_choices_adapt_runtime_choices(self) -> None:
        retriever = self._build_retriever()

        choices = retriever._draft_leaf_choices()

        self.assertEqual(
            [(choice.choice_id, choice.payload) for choice in choices],
            [
                ("DataProcessing", "Skills.Data.data-processing"),
                ("WebSearch", "Skills.web-search"),
            ],
        )

    def test_resolve_candidate_accepts_name_path_llm_id_leaf_name_and_direct_cid(self) -> None:
        retriever = self._build_retriever()
        choice_map = {choice.choice_id: choice.payload for choice in retriever._draft_leaf_choices()}

        self.assertEqual(
            retriever._resolve_candidate_to_leaf_cid("ROOT.Skills.Data.data-processing", choice_map),
            "Skills.Data.data-processing",
        )
        self.assertEqual(
            retriever._resolve_candidate_to_leaf_cid("DataProcessing", choice_map),
            "Skills.Data.data-processing",
        )
        self.assertEqual(
            retriever._resolve_candidate_to_leaf_cid("data-processing", choice_map),
            "Skills.Data.data-processing",
        )
        self.assertEqual(
            retriever._resolve_candidate_to_leaf_cid("Skills.web-search", choice_map),
            "Skills.web-search",
        )

    def test_resolve_candidate_rejects_root_branch_and_unknown_values(self) -> None:
        retriever = self._build_retriever()
        choice_map = {choice.choice_id: choice.payload for choice in retriever._draft_leaf_choices()}

        self.assertEqual(retriever._resolve_candidate_to_leaf_cid("ROOT", choice_map), "")
        self.assertEqual(retriever._resolve_candidate_to_leaf_cid("Skills", choice_map), "")
        self.assertEqual(retriever._resolve_candidate_to_leaf_cid("NotAWorker", choice_map), "")

    def test_adapt_result_renames_payload_fields_to_cid_fields(self) -> None:
        retriever = self._build_retriever()
        topk_result = ProgressiveFinderResult(
            candidate_records=[
                {
                    "rank": 1,
                    "raw_output": "DataProcessing",
                    "resolved_payload": "Skills.Data.data-processing",
                    "valid": True,
                    "selected": True,
                    "choice_id": "DataProcessing",
                }
            ],
            summary_lines=["1. DataProcessing -> Skills.Data.data-processing (ok)"],
            selected_payload="Skills.Data.data-processing",
            selected_rank=1,
            raw_outputs=["DataProcessing"],
            request_messages=[{"role": "system", "content": "retriever-system"}],
            elapsed_ms=12.5,
            candidates=[],
            trace=None,  # type: ignore[arg-type]
        )

        result = retriever._adapt_result(topk_result)

        self.assertEqual(result.selected_cid, "Skills.Data.data-processing")
        self.assertEqual(result.selected_rank, 1)
        self.assertEqual(result.candidate_records[0]["resolved_cid"], "Skills.Data.data-processing")
        self.assertEqual(result.candidate_records[0]["llm_id"], "DataProcessing")
        self.assertNotIn("resolved_payload", result.candidate_records[0])
        self.assertNotIn("choice_id", result.candidate_records[0])
        self.assertEqual(result.elapsed_ms, 12.5)

    def test_retrieve_top_k_delegates_to_generic_retriever_and_returns_adapted_result(self) -> None:
        retriever = self._build_retriever()

        class _FakeGenericRetriever:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def refresh_system_prompt(self, system_prompt: str) -> None:
                self.system_prompt = system_prompt

            def retrieve_top_k(self, **kwargs):
                self.calls.append({"model": kwargs["model"], "query": kwargs["query"], "top_k": kwargs.get("top_k")})
                return ProgressiveFinderResult(
                    candidate_records=[
                        {
                            "rank": 1,
                            "raw_output": "WebSearch",
                            "resolved_payload": "Skills.web-search",
                            "valid": True,
                            "selected": True,
                            "choice_id": "WebSearch",
                        }
                    ],
                    summary_lines=[],
                    selected_payload="Skills.web-search",
                    selected_rank=1,
                    raw_outputs=["WebSearch"],
                    request_messages=[{"role": "user", "content": "From User: find something"}],
                    elapsed_ms=9.0,
                    candidates=[],
                    trace=None,  # type: ignore[arg-type]
                )

        fake_generic = _FakeGenericRetriever()
        retriever._retriever = fake_generic  # type: ignore[assignment]

        result = retriever.retrieve_top_k(
            model="draft-model",
            query="From User: find something",
            top_k=1,
        )

        self.assertEqual(
            fake_generic.calls,
            [{"model": "draft-model", "query": "From User: find something", "top_k": 1}],
        )
        self.assertEqual(result.selected_cid, "Skills.web-search")
        self.assertEqual(result.candidate_records[0]["resolved_cid"], "Skills.web-search")
        self.assertEqual(result.candidate_records[0]["llm_id"], "WebSearch")


if __name__ == "__main__":
    unittest.main()
