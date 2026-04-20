from __future__ import annotations

import unittest

from serving.vllm_draft_constraints.processor import WrappedCIDTrieProcessor


class _DummyTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):  # noqa: ARG002
        return [ord(ch) for ch in text]


def _tokenize(tokenizer: _DummyTokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


class ServingDraftConstraintTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = _DummyTokenizer()
        self.processor = WrappedCIDTrieProcessor(self.tokenizer)
        self.params = {
            "vllm_xargs": {
                "constraint_type": "leaf_id_multicid_trie",
                "top_k": 2,
                "leaf_ids_json": '["DataProcessing","WeatherLookup","RoutePlanning"]',
                "excluded_leaf_ids_json": "[]",
            }
        }

    def test_eos_not_allowed_before_top_k(self) -> None:
        history = _tokenize(self.tokenizer, "DataProcessing")
        self.processor.update_state(history, **self.params)
        allowed = self.processor._allowed_tokens()
        self.assertNotIn(self.tokenizer.eos_token_id, allowed)
        self.assertIn(ord("\n"), allowed)

    def test_eos_allowed_after_exact_top_k(self) -> None:
        history = _tokenize(self.tokenizer, "DataProcessing\nWeatherLookup")
        self.processor.update_state(history, **self.params)
        allowed = self.processor._allowed_tokens()
        self.assertEqual(allowed, {self.tokenizer.eos_token_id})

    def test_used_leaf_id_is_excluded_from_following_lines(self) -> None:
        history = _tokenize(self.tokenizer, "DataProcessing\n")
        self.processor.update_state(history, **self.params)
        allowed = self.processor._allowed_tokens()
        self.assertNotIn(ord("D"), allowed)
        self.assertIn(ord("W"), allowed)
        self.assertIn(ord("R"), allowed)

    def test_global_excluded_leaf_ids_are_respected(self) -> None:
        params = {
            "vllm_xargs": {
                "constraint_type": "leaf_id_multicid_trie",
                "top_k": 1,
                "leaf_ids_json": '["DataProcessing","WeatherLookup"]',
                "excluded_leaf_ids_json": '["WeatherLookup"]',
            }
        }
        self.processor.update_state([], **params)
        allowed = self.processor._allowed_tokens()
        self.assertEqual(allowed, {ord("D")})


if __name__ == "__main__":
    unittest.main()
