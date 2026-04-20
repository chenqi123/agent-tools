from __future__ import annotations

import json
import unittest

from orchestrator.cid_tree import CIDTree
from orchestrator.cid_tree.models import CID, NodeSpec, NodeType
from orchestrator.core.runtime import NodeRuntime
from orchestrator.retrieval import CIDTreeTopKRetriever, RetrieverConfig
from finder import ProgressiveFinder, ProgressiveFinderConfig, RetrieverChoice


class _FakeLLM:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[dict] = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        index = len(self.calls) - 1
        if index < len(self._outputs):
            return [self._outputs[index]]
        return [""]


def _build_runtime() -> NodeRuntime:
    tree = CIDTree(
        nodes={
            "ROOT": NodeSpec(cid=CID(()), name="ROOT", description="", node_type=NodeType.BRANCH, worker_id=None),
            "Skills": NodeSpec(cid=CID.from_str("Skills"), name="Skills", description="", node_type=NodeType.BRANCH, worker_id=None),
            "Skills.data-processing": NodeSpec(
                cid=CID.from_str("Skills.data-processing"),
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
            "Skills.playwright-local": NodeSpec(
                cid=CID.from_str("Skills.playwright-local"),
                name="Playwright Local",
                description="Browser automation",
                node_type=NodeType.LEAF,
                worker_id="playwright-local",
            ),
        }
    )
    return NodeRuntime(cid_tree=tree)


class RetrieverModuleTests(unittest.TestCase):
    def test_generic_topk_retriever_returns_top_k_payloads(self) -> None:
        fake_llm = _FakeLLM(["Alpha\nBeta"])
        retriever = ProgressiveFinder(
            llm=fake_llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(top_k=2, batch_size=2, trie_constrained_decoding_enabled=True),
        )

        result = retriever.retrieve_top_k(
            model="draft-model",
            query="From User: pick two workers",
            top_k=2,
            choices=[
                RetrieverChoice(choice_id="Alpha", payload="worker.alpha", description="alpha worker"),
                RetrieverChoice(choice_id="Beta", payload="worker.beta", description="beta worker"),
            ],
            resolve_candidate=lambda raw, choice_id_to_payload: choice_id_to_payload.get(raw, ""),
            system_prompt="generic-system",
        )

        valid = [item["resolved_payload"] for item in result.candidate_records if item["valid"]]
        self.assertEqual(valid, ["worker.alpha", "worker.beta"])
        self.assertEqual(result.selected_payload, "worker.alpha")
        self.assertEqual(len(fake_llm.calls), 1)

    def test_retriever_collects_top_k_with_single_aligned_completion(self) -> None:
        fake_llm = _FakeLLM(
            [
                "DataProcessing\nWebSearch\nPlaywrightLocal",
            ]
        )
        retriever = CIDTreeTopKRetriever(
            llm=fake_llm,  # type: ignore[arg-type]
            node_runtime=_build_runtime(),
            system_prompt="retriever-system",
            config=RetrieverConfig(
                top_k=3,
                batch_size=2,
                trie_constrained_decoding_enabled=True,
            ),
        )

        result = retriever.retrieve_top_k(
            model="draft-model",
            query="From User: 帮我查资料然后自动打开页面",
            top_k=3,
        )

        valid = [item["resolved_cid"] for item in result.candidate_records if item["valid"]]
        self.assertEqual(valid, ["Skills.data-processing", "Skills.web-search", "Skills.playwright-local"])
        self.assertEqual(result.selected_cid, "Skills.data-processing")
        self.assertEqual(len(fake_llm.calls), 1)
        first_leaf_ids = json.loads(fake_llm.calls[0]["extra_body_override"]["vllm_xargs"]["leaf_ids_json"])
        self.assertEqual(first_leaf_ids, ["DataProcessing", "PlaywrightLocal", "WebSearch"])
        self.assertEqual(fake_llm.calls[0]["extra_body_override"]["vllm_xargs"]["top_k"], 3)
        first_excluded = json.loads(fake_llm.calls[0]["extra_body_override"]["vllm_xargs"]["excluded_leaf_ids_json"])
        self.assertEqual(first_excluded, [])

    def test_retriever_formats_multi_turn_query(self) -> None:
        fake_llm = _FakeLLM(["WebSearch"])
        retriever = CIDTreeTopKRetriever(
            llm=fake_llm,  # type: ignore[arg-type]
            node_runtime=_build_runtime(),
            system_prompt="retriever-system",
            config=RetrieverConfig(top_k=1, batch_size=1),
        )

        retriever.retrieve_top_k(
            model="draft-model",
            query=[
                {"role": "user", "content": "先帮我看看这个问题"},
                {"role": "assistant", "content": "你希望我关注哪些方面？"},
                {"role": "user", "content": "重点看最新动态"},
            ],
            top_k=1,
        )
        self.assertEqual(len(fake_llm.calls), 1)
        user_payload = fake_llm.calls[0]["messages"][1]["content"]
        self.assertIn("From User: 先帮我看看这个问题", user_payload)
        self.assertIn("From Assistant: 你希望我关注哪些方面？", user_payload)
        self.assertIn("From User: 重点看最新动态", user_payload)


if __name__ == "__main__":
    unittest.main()
