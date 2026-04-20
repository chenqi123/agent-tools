from __future__ import annotations

import unittest

from training.token_credit import build_token_credit_alignment, line_ranges_from_text


class TokenCreditTests(unittest.TestCase):
    def test_line_ranges_from_text_ignores_empty_lines(self) -> None:
        ranges = line_ranges_from_text("A\n\nBC\n")
        self.assertEqual(ranges, [(0, 1), (3, 5)])

    def test_build_token_credit_alignment_projects_line_rewards(self) -> None:
        text = "PlaywrightLocal\nWebappTesting"
        offsets = [(0, 5), (5, 16), (17, 20), (20, 31)]
        alignment = build_token_credit_alignment(
            text,
            token_offsets=offsets,
            line_rewards=[1.0, 0.5],
        )
        self.assertEqual(len(alignment.token_rewards), 4)
        self.assertAlmostEqual(alignment.token_rewards[0], 1.0, places=5)
        self.assertAlmostEqual(alignment.token_rewards[-1], 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
