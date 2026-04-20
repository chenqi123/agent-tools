from __future__ import annotations

import unittest

from finder.bm25 import (
    BM25Document,
    BM25Finder,
    BM25FinderConfig,
    build_bm25_document_text,
    lexical_tokenize,
    normalize_query_text,
    split_identifier_terms,
)
from finder.progressive import RetrieverChoice


class FinderBM25Tests(unittest.TestCase):
    def test_normalize_query_text_flattens_multi_turn_messages(self) -> None:
        normalized = normalize_query_text(
            [
                {"role": "system", "content": "ignore"},
                {"role": "user", "content": "find a map sdk"},
                {"role": "assistant", "content": "okay"},
                {"role": "tool", "content": "runtime hint"},
            ]
        )
        self.assertEqual(normalized, "find a map sdk\nokay\nruntime hint")

    def test_split_identifier_terms_breaks_pascal_and_paths(self) -> None:
        self.assertEqual(
            split_identifier_terms("AMapWeb-amap_skills.worker"),
            ["amap", "web", "amap", "skills", "worker"],
        )

    def test_lexical_tokenize_emits_ascii_and_cjk_tokens(self) -> None:
        tokens = lexical_tokenize("高德地图 web sdk")
        self.assertIn("web", tokens)
        self.assertIn("sdk", tokens)
        self.assertIn("高德地图", tokens)
        self.assertIn("高德", tokens)
        self.assertIn("地图", tokens)

    def test_build_bm25_document_text_includes_identifier_terms(self) -> None:
        text = build_bm25_document_text(
            choice_id="AMapWebSkill",
            payload="map.web.amap",
            description="AMap web JavaScript SDK and routing",
        )
        self.assertIn("AMapWebSkill", text)
        self.assertIn("web", text.lower())
        self.assertIn("routing", text.lower())

    def test_bm25_finder_from_choices_prefers_best_choice(self) -> None:
        finder = BM25Finder.from_choices(
            choices=[
                RetrieverChoice(
                    choice_id="AMapWebSkill",
                    payload="worker.amap",
                    description="AMap web JavaScript SDK, map display and routing",
                ),
                RetrieverChoice(
                    choice_id="CalendarSkill",
                    payload="worker.calendar",
                    description="calendar schedule and meeting planning",
                ),
                RetrieverChoice(
                    choice_id="SheetSkill",
                    payload="worker.sheet",
                    description="spreadsheet and CSV processing",
                ),
            ],
            config=BM25FinderConfig(top_k=2),
        )

        result = finder.retrieve_top_k(query="need amap web sdk route planning", top_k=2)

        self.assertEqual([item.choice_id for item in result.hits], ["AMapWebSkill", "CalendarSkill"])
        self.assertEqual(result.hits[0].payload, "worker.amap")
        self.assertGreater(result.hits[0].score, result.hits[1].score)

    def test_bm25_finder_supports_exclude_payloads(self) -> None:
        finder = BM25Finder(
            documents=[
                BM25Document(
                    choice_id="Alpha",
                    payload="worker.alpha",
                    text="alpha worker handles maps and routes",
                    description="maps and route planning",
                ),
                BM25Document(
                    choice_id="Beta",
                    payload="worker.beta",
                    text="beta worker handles maps and navigation",
                    description="map search and navigation",
                ),
            ],
            config=BM25FinderConfig(top_k=2),
        )

        result = finder.retrieve_top_k(query="maps and navigation", exclude_payloads={"worker.beta"})

        self.assertEqual([item.choice_id for item in result.hits], ["Alpha"])


if __name__ == "__main__":
    unittest.main()
