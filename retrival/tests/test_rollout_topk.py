from __future__ import annotations

import unittest

from training.rollout_topk import TopKPrefixConstraint


class _CharTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) for char in text]


class RolloutConstraintTests(unittest.TestCase):
    def test_constraint_only_allows_known_ids_at_start(self) -> None:
        tokenizer = _CharTokenizer()
        constraint = TopKPrefixConstraint(tokenizer=tokenizer, allowed_ids=["Foo", "Bar"], top_k=3)
        allowed = {chr(token) for token in constraint.allowed_next_tokens([]) if token != tokenizer.eos_token_id}
        self.assertEqual(allowed, {"F", "B"})

    def test_constraint_moves_to_separator_or_eos_after_full_id(self) -> None:
        tokenizer = _CharTokenizer()
        constraint = TopKPrefixConstraint(tokenizer=tokenizer, allowed_ids=["Foo", "Bar"], top_k=3)
        generated = tokenizer.encode("Foo", add_special_tokens=False)
        allowed = set(constraint.allowed_next_tokens(generated))
        self.assertIn(tokenizer.eos_token_id, allowed)
        self.assertIn(ord("\n"), allowed)

    def test_constraint_excludes_used_id_after_newline(self) -> None:
        tokenizer = _CharTokenizer()
        constraint = TopKPrefixConstraint(tokenizer=tokenizer, allowed_ids=["Foo", "Bar"], top_k=3)
        generated = tokenizer.encode("Foo\n", add_special_tokens=False)
        allowed = {chr(token) for token in constraint.allowed_next_tokens(generated) if token != tokenizer.eos_token_id}
        self.assertEqual(allowed, {"B"})


if __name__ == "__main__":
    unittest.main()
