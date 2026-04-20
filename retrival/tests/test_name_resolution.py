from __future__ import annotations

import unittest

from orchestrator.cid_tree import CIDTree
from orchestrator.cid_tree.models import CID, NodeSpec, NodeType
from orchestrator.core import NodeRuntime, RoutingEngine
from orchestrator.embedding_ranker import build_leaf_embedding_text
from orchestrator.orchestrator import OrchestratorConfig


class _DummyLLM:
    pass


def _build_test_engine() -> RoutingEngine:
    tree = CIDTree(
        nodes={
            "ROOT": NodeSpec(cid=CID(()), name="ROOT", description="", node_type=NodeType.BRANCH, worker_id=None),
            "Skills": NodeSpec(cid=CID.from_str("Skills"), name="Skills", description="", node_type=NodeType.BRANCH, worker_id=None),
            "Skills.data-processing": NodeSpec(
                cid=CID.from_str("Skills.data-processing"),
                name="Data Processing",
                description="Transform and process datasets",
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
        }
    )
    runtime = NodeRuntime(cid_tree=tree)
    config = OrchestratorConfig(
        routing_model="router-model",
        preset="nodes: []",
        flow_mode="retriever",
        retriever_model="draft-model",
        retriever_top_k=4,
    )
    return RoutingEngine(
        config=config,
        llm=_DummyLLM(),
        draft_llm=_DummyLLM(),
        node_runtime=runtime,
        routing_system="route",
        retriever_system="draft",
    )


class NameResolutionTests(unittest.TestCase):
    def test_resolve_leaf_cids_from_name_accepts_common_skill_variants(self) -> None:
        engine = _build_test_engine()
        variants = [
            "DataProcessing",
            "dataprocessing",
            "data-processing",
            "Data-Processsing",
        ]
        for variant in variants:
            with self.subTest(variant=variant):
                self.assertEqual(
                    engine._node_runtime.resolve_leaf_cids_from_name(variant),
                    ["Skills.data-processing"],
                )

    def test_parse_cid_only_output_accepts_common_skill_variants(self) -> None:
        engine = _build_test_engine()
        variants = [
            "DataProcessing",
            "dataprocessing",
            "data-processing",
            "Data-Processsing",
        ]
        for variant in variants:
            with self.subTest(variant=variant):
                parsed = engine.parse_cid_only_output(variant, CID(()))
                self.assertEqual(parsed.to_str(), "Skills.data-processing")

    def test_parse_llm_output_accepts_camel_case_worker_path(self) -> None:
        engine = _build_test_engine()
        cid, message = engine.parse_llm_output("To dataProcessing: run it")
        self.assertEqual(cid.to_str(), "Skills.data-processing")
        self.assertEqual(message, "run it")

    def test_embedding_text_uses_kebab_case_skill_name(self) -> None:
        rendered = build_leaf_embedding_text(
            cid="Skills.data-processing",
            worker_id="DataProcessing",
            description="Transform and process datasets",
        )
        self.assertEqual(
            rendered,
            "cid: Skills.data-processing\nworker_id: data-processing\ndescription: Transform and process datasets",
        )


if __name__ == "__main__":
    unittest.main()
