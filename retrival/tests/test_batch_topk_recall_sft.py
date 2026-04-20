from __future__ import annotations

import unittest

from demo.batch_topk_recall import _build_batch_sft_examples, _run_query_with_retries
from training.draft_dataset import DraftTrainingExample, to_runtime_input_sft_examples


class BatchTopKRecallSftTests(unittest.TestCase):
    def test_run_query_with_retries_prefers_retriever_interface(self) -> None:
        class _FakeOrchestrator:
            def __init__(self) -> None:
                self.calls: list[tuple[str, int]] = []

            def retrieve_top_k(self, query: str, *, top_k: int):
                self.calls.append((query, top_k))
                return [{"rank": 1, "raw_output": "PlaywrightLocal", "resolved_cid": "Automation.PlaywrightLocal", "valid": True}]

        fake = _FakeOrchestrator()
        response, attempts, error = _run_query_with_retries(fake, "抓取网页并截图", retries=1, top_k=4)
        self.assertIsNone(error)
        self.assertEqual(attempts, 1)
        self.assertEqual(fake.calls, [("抓取网页并截图", 4)])
        self.assertEqual(response.draft_candidates[0]["resolved_cid"], "Automation.PlaywrightLocal")

    def test_build_batch_sft_examples_skips_ambiguous_targets(self) -> None:
        examples, stats = _build_batch_sft_examples(
            [
                {
                    "skill_name": "playwright-local",
                    "query": "抓取网页并截图",
                    "target_cids": ["Automation.PlaywrightLocal"],
                    "hit": False,
                },
                {
                    "skill_name": "ambiguous-skill",
                    "query": "做点事情",
                    "target_cids": ["A.Skill", "B.Skill"],
                    "hit": True,
                },
            ]
        )

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].runtime_input, "From User: 抓取网页并截图")
        self.assertEqual(examples[0].target_cid, "Automation.PlaywrightLocal")
        self.assertEqual(examples[0].source, "batch_topk_recall_miss")
        self.assertEqual(stats["generated_examples"], 1)
        self.assertEqual(stats["skipped_ambiguous_target"], 1)

    def test_runtime_input_sft_examples_match_live_prompt_shape(self) -> None:
        example = DraftTrainingExample(
            source="batch_topk_recall_hit",
            audit_session_id="batch_topk::playwright-local",
            turn_llm_call_index=1,
            current_prefix="ROOT",
            user_goal="抓取网页并截图",
            latest_observation="",
            output_scope=[],
            runtime_input="From User: 抓取网页并截图",
            target_cid="Automation.PlaywrightLocal",
        )

        sft = list(
            to_runtime_input_sft_examples(
                [example],
                system_prompt="You are a router.",
            )
        )[0]

        self.assertEqual(
            sft.messages,
            [
                {"role": "system", "content": "You are a router."},
                {"role": "user", "content": "From User: 抓取网页并截图"},
                {"role": "assistant", "content": "Automation.PlaywrightLocal"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
