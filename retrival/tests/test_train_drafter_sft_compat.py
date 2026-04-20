from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from training.train_drafter_sft import _resolve_resume_checkpoint, _rows_to_response_only_dataset


class _FakeDataset:
    @classmethod
    def from_list(cls, rows):
        return list(rows)


class _FakeTokenizer:
    eos_token = "<eos>"
    eos_token_id = 1
    bos_token_id = None
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = []
        for item in messages:
            role = str(item.get("role") or "")
            content = str(item.get("content") or "")
            parts.append(f"<{role}>{content}</{role}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False, truncation=True, max_length=1024):
        token_ids = [ord(ch) % 251 + 2 for ch in str(text)]
        if truncation:
            token_ids = token_ids[: max(1, int(max_length))]
        return {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}


class TrainDrafterSftCompatTests(unittest.TestCase):
    def test_response_only_dataset_masks_prompt_tokens(self) -> None:
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "From User: q"},
                    {"role": "assistant", "content": "SkillA\nSkillB"},
                ]
            }
        ]
        dataset, stats = _rows_to_response_only_dataset(
            rows,
            _FakeTokenizer(),
            _FakeDataset,
            max_seq_length=1024,
        )
        self.assertEqual(len(dataset), 1)
        self.assertEqual(stats["used_rows"], 1)
        record = dataset[0]
        self.assertEqual(len(record["input_ids"]), len(record["labels"]))
        self.assertTrue(any(value == -100 for value in record["labels"]))
        self.assertTrue(any(value != -100 for value in record["labels"]))

    def test_response_only_dataset_uses_last_assistant_not_last_message(self) -> None:
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "From User: q"},
                    {"role": "assistant", "content": "SkillA\nSkillB"},
                    {"role": "user", "content": "ignored tail"},
                ]
            }
        ]
        dataset, stats = _rows_to_response_only_dataset(
            rows,
            _FakeTokenizer(),
            _FakeDataset,
            max_seq_length=1024,
        )
        self.assertEqual(len(dataset), 1)
        self.assertEqual(stats["used_rows"], 1)

    def test_response_only_dataset_accepts_legacy_prompt_completion_format(self) -> None:
        rows = [
            {
                "prompt": "From User: legacy prompt",
                "completion": "PlaywrightLocal\nWebArtifactsBuilder",
            }
        ]
        dataset, stats = _rows_to_response_only_dataset(
            rows,
            _FakeTokenizer(),
            _FakeDataset,
            max_seq_length=1024,
        )
        self.assertEqual(len(dataset), 1)
        self.assertEqual(stats["used_rows"], 1)

    def test_resolve_resume_checkpoint_supports_latest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            (output_dir / "checkpoint-2").mkdir()
            (output_dir / "checkpoint-10").mkdir()
            resolved = _resolve_resume_checkpoint(
                output_dir=output_dir,
                resume_from_checkpoint="latest",
            )
            self.assertTrue(str(resolved).endswith("checkpoint-10"))


if __name__ == "__main__":
    unittest.main()
