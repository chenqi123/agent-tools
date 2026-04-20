from __future__ import annotations

import unittest
from unittest import mock

from training.build_topk_dataset import build_completion_ids, build_examples_from_report
from training.topk_data import extract_user_query, normalize_user_content


CID_TO_LEAF = {
    "Automation.PlaywrightLocal": type(
        "LeafTarget",
        (),
        {"cid": "Automation.PlaywrightLocal", "llm_id": "PlaywrightLocal", "worker_id": "playwright-local", "description": "Browser automation"},
    )(),
    "Development.WebArtifactsBuilder": type(
        "LeafTarget",
        (),
        {"cid": "Development.WebArtifactsBuilder", "llm_id": "WebArtifactsBuilder", "worker_id": "web-artifacts-builder", "description": "Build web artifacts"},
    )(),
    "Development.WebappTesting": type(
        "LeafTarget",
        (),
        {"cid": "Development.WebappTesting", "llm_id": "WebappTesting", "worker_id": "webapp-testing", "description": "Test web apps"},
    )(),
}


class TopKDatasetBuilderTests(unittest.TestCase):
    def test_normalize_user_content_is_idempotent(self) -> None:
        self.assertEqual(normalize_user_content("查一下天气"), "From User: 查一下天气")
        self.assertEqual(normalize_user_content("From User: 查一下天气"), "From User: 查一下天气")

    def test_extract_user_query_accepts_runtime_format(self) -> None:
        self.assertEqual(
            extract_user_query([{"role": "user", "content": "From User: 查一下天气"}]),
            "查一下天气",
        )
        self.assertEqual(
            extract_user_query([{"role": "user", "content": "直接输入"}]),
            "直接输入",
        )

    def test_build_completion_ids_places_gold_first_and_deduplicates(self) -> None:
        ids = build_completion_ids(
            target_cids=["Automation.PlaywrightLocal"],
            predicted_cids=[
                "Automation.PlaywrightLocal",
                "Development.WebArtifactsBuilder",
                "Development.WebappTesting",
            ],
            cid_to_leaf=CID_TO_LEAF,
            top_k=3,
        )
        self.assertEqual(ids, ["PlaywrightLocal", "WebArtifactsBuilder", "WebappTesting"])

    def test_build_examples_from_report_builds_messages(self) -> None:
        report = {
            "details": [
                {
                    "skill_name": "playwright-local",
                    "query": "我想做本地浏览器自动化并截图网页",
                    "target_cids": ["Automation.PlaywrightLocal"],
                    "predicted_cids_top_k": [
                        "Development.WebArtifactsBuilder",
                        "Development.WebappTesting",
                    ],
                }
            ]
        }
        sft_rows, prompt_rows, stats = build_examples_from_report(
            report,
            cid_to_leaf=CID_TO_LEAF,
            system_prompt="You are a drafter.",
            top_k=3,
        )
        self.assertEqual(stats["generated_sft_rows"], 1)
        self.assertEqual(stats["generated_prompt_rows"], 1)
        self.assertEqual(
            sft_rows[0].messages,
            [
                {"role": "system", "content": "You are a drafter."},
                {"role": "user", "content": "From User: 我想做本地浏览器自动化并截图网页"},
                {"role": "assistant", "content": "PlaywrightLocal\nWebArtifactsBuilder\nWebappTesting"},
            ],
        )
        self.assertEqual(
            prompt_rows[0].messages,
            [
                {"role": "system", "content": "You are a drafter."},
                {"role": "user", "content": "From User: 我想做本地浏览器自动化并截图网页"},
            ],
        )

    def test_build_examples_from_report_skips_ambiguous_by_default(self) -> None:
        report = {
            "details": [
                {
                    "skill_name": "ambiguous",
                    "query": "做点事情",
                    "target_cids": [
                        "Automation.PlaywrightLocal",
                        "Development.WebArtifactsBuilder",
                    ],
                    "predicted_cids_top_k": [],
                }
            ]
        }
        sft_rows, prompt_rows, stats = build_examples_from_report(
            report,
            cid_to_leaf=CID_TO_LEAF,
            system_prompt="",
            top_k=3,
        )
        self.assertEqual(sft_rows, [])
        self.assertEqual(prompt_rows, [])
        self.assertEqual(stats["skipped_ambiguous_target"], 1)

    def test_build_examples_from_report_can_use_embedding_baseline_details(self) -> None:
        report = {
            "details": [
                {
                    "skill_name": "playwright-local",
                    "query": "ignored",
                    "target_cids": ["Automation.PlaywrightLocal"],
                    "predicted_cids_top_k": ["Development.WebArtifactsBuilder"],
                }
            ],
            "embedding_baseline": {
                "enabled": True,
                "details": [
                    {
                        "skill_name": "playwright-local",
                        "query": "我想做本地浏览器自动化并截图网页",
                        "target_cids": ["Automation.PlaywrightLocal"],
                        "predicted_cids_top_k": [
                            "Development.WebappTesting",
                            "Development.WebArtifactsBuilder",
                        ],
                    }
                ],
            },
        }
        sft_rows, prompt_rows, stats = build_examples_from_report(
            report,
            cid_to_leaf=CID_TO_LEAF,
            system_prompt="You are a drafter.",
            top_k=3,
            prediction_source="embedding_baseline",
        )
        self.assertEqual(stats["generated_sft_rows"], 1)
        self.assertEqual(stats["generated_prompt_rows"], 1)
        self.assertEqual(
            sft_rows[0].messages[2]["content"],
            "PlaywrightLocal\nWebappTesting\nWebArtifactsBuilder",
        )
        self.assertEqual(sft_rows[0].metadata["prediction_source"], "embedding_baseline")

    @mock.patch("training.build_topk_dataset.build_default_draft_system_prompt", return_value="REAL DRAFT PROMPT")
    def test_default_system_prompt_builder_can_be_injected(self, mocked_prompt: mock.Mock) -> None:
        report = {
            "details": [
                {
                    "skill_name": "playwright-local",
                    "query": "我想做本地浏览器自动化并截图网页",
                    "target_cids": ["Automation.PlaywrightLocal"],
                    "predicted_cids_top_k": [],
                }
            ]
        }
        sft_rows, _, _ = build_examples_from_report(
            report,
            cid_to_leaf=CID_TO_LEAF,
            system_prompt=mocked_prompt.return_value,
            top_k=3,
        )
        self.assertEqual(sft_rows[0].messages[0]["content"], "REAL DRAFT PROMPT")


if __name__ == "__main__":
    unittest.main()
