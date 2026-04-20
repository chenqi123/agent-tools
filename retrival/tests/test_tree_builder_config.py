from __future__ import annotations

import unittest

from builder.tree_builder.config import _normalize_root_categories


class TreeBuilderConfigTests(unittest.TestCase):
    def test_normalize_root_categories_accepts_string_list(self) -> None:
        categories = _normalize_root_categories(["Research", "Data Processing"])

        self.assertEqual(
            categories,
            {
                "research": {
                    "name": "Research",
                    "description": "Skills related to research.",
                },
                "data-processing": {
                    "name": "Data Processing",
                    "description": "Skills related to data processing.",
                },
            },
        )

    def test_normalize_root_categories_accepts_dict_list(self) -> None:
        categories = _normalize_root_categories(
            [
                {
                    "id": "dev-tools",
                    "name": "Development",
                    "description": "Coding, testing, and developer workflows.",
                }
            ]
        )

        self.assertEqual(
            categories,
            {
                "dev-tools": {
                    "name": "Development",
                    "description": "Coding, testing, and developer workflows.",
                }
            },
        )

    def test_normalize_root_categories_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            _normalize_root_categories(["Research", {"id": "research", "name": "Another Research"}])


if __name__ == "__main__":
    unittest.main()
