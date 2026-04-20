from __future__ import annotations

import unittest

from training.reward_topk import (
    JudgeItemScore,
    JudgeTopKResult,
    compute_completion_reward,
    compute_format_bonus,
    compute_line_rewards,
    normalize_judge_payload,
    normalize_group_rewards,
    parse_topk_completion,
)


class RewardTopKTests(unittest.TestCase):
    def test_parse_topk_completion_detects_duplicates_and_invalids(self) -> None:
        parsed = parse_topk_completion(
            "PlaywrightLocal\nBadSkill\nPlaywrightLocal\nWebappTesting\n",
            allowed_ids={"PlaywrightLocal", "WebappTesting"},
            top_k=3,
        )
        self.assertEqual(parsed.ids, ["PlaywrightLocal"])
        self.assertEqual(parsed.invalid_lines, ["BadSkill", "WebappTesting"])
        self.assertEqual(parsed.duplicate_ids, ["PlaywrightLocal"])

    def test_compute_completion_reward_prefers_correct_top1(self) -> None:
        parsed = parse_topk_completion(
            "PlaywrightLocal\nWebArtifactsBuilder\nWebappTesting",
            allowed_ids={"PlaywrightLocal", "WebArtifactsBuilder", "WebappTesting"},
            top_k=3,
        )
        judge = JudgeTopKResult(
            format_valid=True,
            duplicates=[],
            item_scores=[
                JudgeItemScore(rank=1, id="PlaywrightLocal", score=5.0),
                JudgeItemScore(rank=2, id="WebArtifactsBuilder", score=3.0),
                JudgeItemScore(rank=3, id="WebappTesting", score=2.0),
            ],
            overall_score=4.0,
            missed_better_skill=False,
            reason="",
        )
        reward = compute_completion_reward(parsed, judge, target_ids=["PlaywrightLocal"], top_k=3)
        self.assertGreater(reward.total_reward, 0.5)

    def test_compute_line_rewards_is_rank_sensitive(self) -> None:
        parsed = parse_topk_completion(
            "PlaywrightLocal\nWebArtifactsBuilder",
            allowed_ids={"PlaywrightLocal", "WebArtifactsBuilder"},
            top_k=2,
        )
        judge = JudgeTopKResult(
            format_valid=True,
            duplicates=[],
            item_scores=[
                JudgeItemScore(rank=1, id="PlaywrightLocal", score=5.0),
                JudgeItemScore(rank=2, id="WebArtifactsBuilder", score=4.0),
            ],
            overall_score=4.0,
            missed_better_skill=False,
            reason="",
        )
        rewards = compute_line_rewards(parsed, judge, target_ids=["PlaywrightLocal"])
        self.assertEqual(len(rewards), 2)
        self.assertGreater(rewards[0], rewards[1])

    def test_normalize_group_rewards_centers_values(self) -> None:
        values = normalize_group_rewards([1.0, 2.0, 3.0])
        self.assertEqual(len(values), 3)
        self.assertAlmostEqual(sum(values), 0.0, places=5)

    def test_normalize_judge_payload_handles_bool_duplicates(self) -> None:
        payload = {
            "format_valid": True,
            "duplicates": False,
            "item_scores": False,
            "overall_score": 3.5,
            "missed_better_skill": False,
            "reason": "ok",
        }
        normalized = normalize_judge_payload(payload)
        self.assertEqual(normalized.duplicates, [])
        self.assertEqual(normalized.item_scores, [])
        self.assertEqual(normalized.overall_score, 3.5)

    def test_format_bonus_requires_exact_topk_and_no_duplicates(self) -> None:
        parsed_short = parse_topk_completion(
            "PlaywrightLocal\nWebArtifactsBuilder",
            allowed_ids={"PlaywrightLocal", "WebArtifactsBuilder", "WebappTesting"},
            top_k=3,
        )
        self.assertEqual(compute_format_bonus(parsed_short, top_k=3), 0.0)

        parsed_dup = parse_topk_completion(
            "PlaywrightLocal\nPlaywrightLocal\nWebArtifactsBuilder",
            allowed_ids={"PlaywrightLocal", "WebArtifactsBuilder", "WebappTesting"},
            top_k=3,
        )
        self.assertEqual(compute_format_bonus(parsed_dup, top_k=3), 0.0)

        parsed_ok = parse_topk_completion(
            "PlaywrightLocal\nWebArtifactsBuilder\nWebappTesting",
            allowed_ids={"PlaywrightLocal", "WebArtifactsBuilder", "WebappTesting"},
            top_k=3,
        )
        self.assertEqual(compute_format_bonus(parsed_ok, top_k=3), 1.0)


if __name__ == "__main__":
    unittest.main()
