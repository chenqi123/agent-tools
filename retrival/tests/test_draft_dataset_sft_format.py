from __future__ import annotations

import unittest

from training.draft_dataset import DraftTrainingExample, to_sft_examples


class DraftDatasetSftFormatTests(unittest.TestCase):
    def test_to_sft_examples_outputs_standard_messages(self) -> None:
        example = DraftTrainingExample(
            source="prefix_audit_draft",
            audit_session_id="session-1",
            turn_llm_call_index=3,
            current_prefix="ROOT",
            user_goal="写个贪吃蛇游戏",
            latest_observation="(none)",
            output_scope=["Prefer going directly to a leaf node."],
            runtime_input="Draft Routing State",
            target_cid="Frontend.WebArtifactsBuilder",
        )

        sft = list(
            to_sft_examples(
                [example],
                system_prompt="You are a node router.",
            )
        )[0]

        self.assertEqual(
            sft.messages,
            [
                {"role": "system", "content": "You are a node router."},
                {
                    "role": "user",
                    "content": (
                        "Draft Routing State\n"
                        "Runtime Input:\n"
                        "Latest User Request: 写个贪吃蛇游戏\n"
                        "Latest Observation: (none)\n"
                        "Current Prefix: ROOT\n"
                        "Output Scope:\n"
                        "- Prefer going directly to a leaf node."
                    ),
                },
                {"role": "assistant", "content": "Frontend.WebArtifactsBuilder"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
