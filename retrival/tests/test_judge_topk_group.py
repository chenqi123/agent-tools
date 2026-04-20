from __future__ import annotations

import json
import tempfile
import unittest
from unittest import mock

from training.judge_topk import SkillCard, TopKJudge


class _FakeLLM:
    def __init__(self, payload: str):
        self.payload = payload
        self.calls = 0

    def complete(self, model, messages, max_tokens=None):
        self.calls += 1
        return [self.payload]


class JudgeTopKGroupTests(unittest.TestCase):
    @mock.patch(
        "training.judge_topk.load_skill_cards_from_preset",
        return_value={
            "PlaywrightLocal": SkillCard(
                llm_id="PlaywrightLocal",
                cid="Automation.PlaywrightLocal",
                worker_id="playwright-local",
                description="Browser automation",
            ),
            "WebArtifactsBuilder": SkillCard(
                llm_id="WebArtifactsBuilder",
                cid="Development.WebArtifactsBuilder",
                worker_id="web-artifacts-builder",
                description="Build web artifacts",
            ),
        },
    )
    def test_judge_group_scores_all_candidates_in_single_call(self, _mocked_cards: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            judge = TopKJudge(
                model="judge-model",
                base_url="http://localhost",
                api_key="dummy",
                preset_path="unused.yaml",
                cache_dir=tmpdir,
                client=object(),
            )
            fake_payload = json.dumps(
                {
                    "skills": [
                        {"id": "PlaywrightLocal", "score": 5, "reasoning": "browser automation"},
                        {"id": "WebArtifactsBuilder", "score": 2, "reasoning": "build artifacts"},
                    ]
                }
            )
            fake_llm = _FakeLLM(fake_payload)
            judge._llm = fake_llm  # type: ignore[attr-defined]

            results = judge.judge_group(
                query="我想做浏览器自动化",
                ranked_id_groups=[
                    ["PlaywrightLocal", "WebArtifactsBuilder"],
                    ["WebArtifactsBuilder", "PlaywrightLocal"],
                ],
            )

            self.assertEqual(fake_llm.calls, 1)
            self.assertEqual(len(results), 2)
            self.assertTrue(results[0].format_valid)
            self.assertEqual(results[0].item_scores[0].id, "PlaywrightLocal")
            self.assertEqual(results[1].item_scores[0].id, "WebArtifactsBuilder")
            self.assertGreater(results[0].item_scores[0].score, results[1].item_scores[0].score)


if __name__ == "__main__":
    unittest.main()
