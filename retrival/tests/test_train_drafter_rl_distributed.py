from __future__ import annotations

import unittest

from training.train_drafter_rl import shard_prompt_rows


class TrainDrafterRlDistributedTests(unittest.TestCase):
    def test_shard_prompt_rows_returns_full_copy_for_single_process(self) -> None:
        rows = [{"id": idx} for idx in range(5)]
        self.assertEqual(shard_prompt_rows(rows, process_index=0, num_processes=1), rows)

    def test_shard_prompt_rows_evenly_strides_across_processes(self) -> None:
        rows = [{"id": idx} for idx in range(7)]
        self.assertEqual(shard_prompt_rows(rows, process_index=0, num_processes=3), rows[0::3])
        self.assertEqual(shard_prompt_rows(rows, process_index=1, num_processes=3), rows[1::3])
        self.assertEqual(shard_prompt_rows(rows, process_index=2, num_processes=3), rows[2::3])

    def test_shard_prompt_rows_rejects_invalid_rank(self) -> None:
        with self.assertRaises(ValueError):
            shard_prompt_rows([{"id": 1}], process_index=2, num_processes=2)


if __name__ == "__main__":
    unittest.main()
