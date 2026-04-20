from __future__ import annotations

import unittest
from unittest import mock

from training.prompt_factory import build_default_draft_system_prompt


class TrainingPromptFactoryTests(unittest.TestCase):
    @mock.patch("training.prompt_factory._build_retriever_system")
    @mock.patch("training.prompt_factory.CIDTree.from_yaml")
    def test_build_default_draft_system_prompt_wires_real_config_without_llm(
        self,
        mocked_from_yaml: mock.Mock,
        mocked_builder: mock.Mock,
    ) -> None:
        fake_tree = mock.Mock()
        mocked_from_yaml.return_value = fake_tree
        mocked_builder.return_value = "PROMPT"

        prompt = build_default_draft_system_prompt(
            preset_path=__file__,
            top_k=3,
        )

        self.assertEqual(prompt, "PROMPT")
        mocked_from_yaml.assert_called_once()
        mocked_builder.assert_called_once()
        _, config = mocked_builder.call_args.args
        self.assertEqual(config.retriever_top_k, 3)
        self.assertEqual(config.flow_mode, "retriever")


if __name__ == "__main__":
    unittest.main()
