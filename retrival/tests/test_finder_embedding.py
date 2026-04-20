from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import builder.embedding_index as embedding_index_module
from builder import (
    EmbeddingRecord,
    build_embedding_index,
    build_embedding_index_from_jsonl,
    load_embedding_index,
    load_embedding_records_jsonl,
    save_embedding_index,
)
from finder import (
    EmbeddingFinder,
    EmbeddingFinderConfig,
    HybridFinder,
    HybridFinderConfig,
    ProgressiveFinderConfig,
    build_finder_catalog_prompt,
    cosine_similarity,
    normalize_query_text,
)


class _FakeEmbeddingClient:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = {str(key): [float(value) for value in vector] for key, vector in mapping.items()}
        self.calls: list[tuple[str, ...]] = []

    def embed_texts(self, texts, *, batch_size: int = 64):
        self.calls.append(tuple(str(text) for text in texts))
        return [list(self._mapping[str(text)]) for text in texts]

    def embed_text(self, text: str):
        self.calls.append((str(text),))
        return list(self._mapping[str(text)])


class _FakeLLM:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[dict] = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        index = len(self.calls) - 1
        if index < len(self._outputs):
            return [self._outputs[index]]
        return [""]


class _FakeFaissIndex:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.rows = []
        self.search_calls = 0

    def add(self, matrix) -> None:
        rows = matrix.tolist() if hasattr(matrix, "tolist") else matrix
        self.rows.extend([list(row) for row in rows])

    def search(self, matrix, top_k: int):
        self.search_calls += 1
        rows = matrix.tolist() if hasattr(matrix, "tolist") else matrix
        query = list(rows[0])
        scored = []
        for index, row in enumerate(self.rows):
            score = sum(left * right for left, right in zip(query, row))
            scored.append((score, index))
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = scored[:top_k]
        return (
            [[float(item[0]) for item in selected]],
            [[int(item[1]) for item in selected]],
        )


class _FakeFaissModule:
    def IndexFlatIP(self, dimensions: int):
        return _FakeFaissIndex(dimensions)

    @staticmethod
    def serialize_index(index) -> bytes:
        payload = {"dimensions": index.dimensions, "rows": index.rows}
        return json.dumps(payload).encode("utf-8")

    @staticmethod
    def deserialize_index(payload: bytes):
        data = json.loads(payload.decode("utf-8"))
        index = _FakeFaissIndex(int(data["dimensions"]))
        index.rows = [list(row) for row in data["rows"]]
        return index


def _build_records() -> list[EmbeddingRecord]:
    return [
        EmbeddingRecord(
            choice_id="Alpha",
            payload="worker.alpha",
            text="alpha worker handles spreadsheets and csv data",
            description="Spreadsheet and CSV processing",
        ),
        EmbeddingRecord(
            choice_id="Beta",
            payload="worker.beta",
            text="beta worker searches the web for news and recent facts",
            description="Web search and recent information",
        ),
        EmbeddingRecord(
            choice_id="Gamma",
            payload="worker.gamma",
            text="gamma worker automates browsers and fills forms",
            description="Browser automation",
        ),
    ]


class FinderEmbeddingTests(unittest.TestCase):
    def test_cosine_similarity_prefers_aligned_vectors(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=5)

    def test_normalize_query_text_flattens_multi_turn_messages(self) -> None:
        normalized = normalize_query_text(
            [
                {"role": "system", "content": "ignore"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "second"},
                {"role": "tool", "content": "third"},
            ]
        )
        self.assertEqual(normalized, "first\nsecond\nthird")

    def test_build_save_and_load_embedding_index(self) -> None:
        client = _FakeEmbeddingClient(
            {
                "alpha worker handles spreadsheets and csv data": [1.0, 0.0],
                "beta worker searches the web for news and recent facts": [0.0, 1.0],
                "gamma worker automates browsers and fills forms": [0.5, 0.5],
            }
        )
        records = _build_records()
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            with tempfile.TemporaryDirectory() as tmpdir:
                index_path = Path(tmpdir) / "finder-index.json"
                index = build_embedding_index(records=records, embedding_client=client, model_name="fake-embed-model")
                save_embedding_index(index, index_path)
                loaded = load_embedding_index(index_path)

        self.assertEqual(index.model_name, "fake-embed-model")
        self.assertEqual(index.dimensions, 2)
        self.assertEqual(len(index.records), 3)
        self.assertEqual(loaded.model_name, "fake-embed-model")
        self.assertEqual(loaded.records[0].choice_id, "Alpha")
        self.assertEqual(list(loaded.records[0].vector), [1.0, 0.0])

    def test_build_embedding_index_from_jsonl_is_decoupled_and_round_trips_records(self) -> None:
        client = _FakeEmbeddingClient(
            {
                "alpha worker handles spreadsheets and csv data": [1.0, 0.0],
                "beta worker searches the web for news and recent facts": [0.0, 1.0],
                "gamma worker automates browsers and fills forms": [0.5, 0.5],
            }
        )
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            with tempfile.TemporaryDirectory() as tmpdir:
                input_path = Path(tmpdir) / "records.jsonl"
                output_path = Path(tmpdir) / "index.json"
                input_path.write_text(
                    "\n".join(json.dumps(record.__dict__, ensure_ascii=False) for record in _build_records()),
                    encoding="utf-8",
                )

                loaded_records = load_embedding_records_jsonl(input_path)
                index = build_embedding_index_from_jsonl(
                    input_path=input_path,
                    output_path=output_path,
                    embedding_client=client,
                    model_name="fake-embed-model",
                )
                reloaded = load_embedding_index(output_path)

        self.assertEqual(len(loaded_records), 3)
        self.assertEqual(loaded_records[1].choice_id, "Beta")
        self.assertEqual(index.dimensions, 2)
        self.assertEqual(reloaded.records[2].payload, "worker.gamma")

    def test_embedding_finder_returns_similarity_top_k(self) -> None:
        client = _FakeEmbeddingClient(
            {
                "alpha worker handles spreadsheets and csv data": [1.0, 0.0],
                "beta worker searches the web for news and recent facts": [0.0, 1.0],
                "gamma worker automates browsers and fills forms": [0.6, 0.8],
                "need latest web news": [0.0, 1.0],
            }
        )
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            index = build_embedding_index(records=_build_records(), embedding_client=client, model_name="fake-embed-model")
            finder = EmbeddingFinder(
                embedding_client=client,
                index=index,
                config=EmbeddingFinderConfig(top_k=2),
            )

            result = finder.retrieve_top_k(query="need latest web news", top_k=2)
            self.assertEqual(finder._faiss_index.search_calls, 1)

        self.assertEqual([hit.choice_id for hit in result.hits], ["Beta", "Gamma"])
        self.assertEqual(result.hits[0].payload, "worker.beta")
        self.assertEqual(result.query_text, "need latest web news")

    def test_hybrid_finder_uses_embedding_for_coarse_filter_then_llm_for_fine_rerank(self) -> None:
        client = _FakeEmbeddingClient(
            {
                "alpha worker handles spreadsheets and csv data": [1.0, 0.0],
                "beta worker searches the web for news and recent facts": [0.0, 1.0],
                "gamma worker automates browsers and fills forms": [0.8, 0.2],
                "I need recent facts from the web": [0.0, 1.0],
            }
        )
        llm = _FakeLLM(["Gamma\nBeta"])
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            index = build_embedding_index(records=_build_records(), embedding_client=client, model_name="fake-embed-model")
            hybrid = HybridFinder(
                llm=llm,  # type: ignore[arg-type]
                embedding_client=client,
                index=index,
                config=HybridFinderConfig(
                    coarse_top_k=2,
                    fine_top_k=2,
                    topk_config=ProgressiveFinderConfig(top_k=2, batch_size=2, trie_constrained_decoding_enabled=True),
                ),
            )

            result = hybrid.retrieve_top_k(
                model="draft-model",
                query="I need recent facts from the web",
                top_k=2,
            )

        self.assertEqual(result.bm25_hits[0].choice_id, "Beta")
        self.assertEqual([hit.choice_id for hit in result.coarse_hits[:2]], ["Beta", "Gamma"])
        self.assertIn("embedding", result.coarse_hits[0].source_ranks)
        self.assertEqual(
            [item["resolved_payload"] for item in result.fine_result.candidate_records if item["valid"]],
            ["worker.gamma", "worker.beta"],
        )
        prompt = llm.calls[0]["messages"][0]["content"]
        self.assertIn("候选列表", prompt)
        self.assertIn("- Beta: Web search and recent information", prompt)
        self.assertIn("- Gamma: Browser automation", prompt)

    def test_hybrid_finder_expands_short_low_consensus_queries_before_rerank(self) -> None:
        records = [
            EmbeddingRecord(
                choice_id="Alpha",
                payload="worker.alpha",
                text="alpha worker academic paper search scholar literature",
                description="Academic paper and scholar search",
            ),
            EmbeddingRecord(
                choice_id="Beta",
                payload="worker.beta",
                text="beta worker recent news and web facts",
                description="Recent news search",
            ),
            EmbeddingRecord(
                choice_id="Gamma",
                payload="worker.gamma",
                text="gamma worker browser automation and form filling",
                description="Browser automation",
            ),
        ]
        client = _FakeEmbeddingClient(
            {
                "alpha worker academic paper search scholar literature": [1.0, 0.0],
                "beta worker recent news and web facts": [0.0, 1.0],
                "gamma worker browser automation and form filling": [0.8, 0.2],
                "papers": [0.8, 0.2],
                "academic paper scholar literature search": [1.0, 0.0],
            }
        )
        llm = _FakeLLM(["academic paper scholar literature search", "Alpha"])
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            index = build_embedding_index(records=records, embedding_client=client, model_name="fake-embed-model")
            hybrid = HybridFinder(
                llm=llm,  # type: ignore[arg-type]
                embedding_client=client,
                index=index,
                config=HybridFinderConfig(
                    coarse_top_k=3,
                    fine_top_k=1,
                    query_expansion_trigger_max_terms=3,
                    query_expansion_min_overlap=1,
                    topk_config=ProgressiveFinderConfig(top_k=1),
                ),
            )

            result = hybrid.retrieve_top_k(
                model="draft-model",
                query="papers",
                top_k=1,
            )

        self.assertEqual(result.expanded_query, "academic paper scholar literature search")
        self.assertEqual([hit.choice_id for hit in result.expanded_bm25_hits[:1]], ["Alpha"])
        self.assertEqual(result.fine_result.selected_payload, "worker.alpha")
        self.assertEqual(len(llm.calls), 2)

    def test_catalog_prompt_lists_candidates_for_fine_rerank(self) -> None:
        prompt = build_finder_catalog_prompt(choices=_build_records()[:2], top_k=2)
        self.assertIn("从给定候选列表中选出最适合当前 query 的 2 个 worker", prompt)
        self.assertIn("- Alpha: Spreadsheet and CSV processing", prompt)
        self.assertIn("- Beta: Web search and recent information", prompt)

    def test_query_expansion_prompt_is_single_text_rewrite(self) -> None:
        from finder import build_finder_query_expansion_prompt

        prompt = build_finder_query_expansion_prompt(query_text="recent web news")
        self.assertIn("retrieval query expander", prompt)
        self.assertIn("recent web news", prompt)


if __name__ == "__main__":
    unittest.main()
