from __future__ import annotations

import unittest
from unittest.mock import patch

import builder.embedding_index as embedding_index_module
from finder import Finder, FinderConfig, HybridFinderConfig, ProgressiveFinderConfig, RetrieverChoice
from finder.bm25 import BM25FinderConfig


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


class _FakeEmbeddingClient:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = {str(key): [float(value) for value in vector] for key, vector in mapping.items()}
        self.calls: list[tuple[str, ...]] = []
        self.model = "fake-embed-model"

    def embed_texts(self, texts, *, batch_size: int = 64):
        self.calls.append(tuple(str(text) for text in texts))
        return [list(self._mapping[str(text)]) for text in texts]

    def embed_text(self, text: str):
        self.calls.append((str(text),))
        return list(self._mapping[str(text)])


class _FakeFaissIndex:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.rows = []

    def add(self, matrix) -> None:
        rows = matrix.tolist() if hasattr(matrix, "tolist") else matrix
        self.rows.extend([list(row) for row in rows])

    def search(self, matrix, top_k: int):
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
        import json

        return json.dumps({"dimensions": index.dimensions, "rows": index.rows}).encode("utf-8")

    @staticmethod
    def deserialize_index(payload: bytes):
        import json

        data = json.loads(payload.decode("utf-8"))
        index = _FakeFaissIndex(int(data["dimensions"]))
        index.rows = [list(row) for row in data["rows"]]
        return index


def _choices() -> list[RetrieverChoice]:
    return [
        RetrieverChoice(choice_id="AMap", payload="worker.amap", description="web map sdk route planning"),
        RetrieverChoice(choice_id="Calendar", payload="worker.calendar", description="calendar scheduling meetings"),
        RetrieverChoice(choice_id="Search", payload="worker.search", description="recent web search and news lookup"),
    ]


class FinderEngineTests(unittest.TestCase):
    def test_progressive_without_model_falls_back_to_bm25(self) -> None:
        finder = Finder(
            config=FinderConfig(
                method="progressive",
                top_k=2,
                bm25=BM25FinderConfig(top_k=2),
                progressive=ProgressiveFinderConfig(top_k=2),
            ),
            llm=_FakeLLM(["Search"]),  # type: ignore[arg-type]
        )

        result = finder.retrieve_top_k(
            model="",
            query="need recent web news",
            choices=_choices(),
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
            system_prompt="system",
        )

        self.assertEqual(result.candidate_records[0]["source"], "bm25")
        self.assertEqual(result.candidate_records[0]["resolved_payload"], "worker.search")

    def test_embedding_method_builds_lazy_index_and_returns_hits(self) -> None:
        records = {
            "AMap\namap\nworker.amap\nworker\namap\nweb map sdk route planning": [1.0, 0.0],
            "Calendar\ncalendar\nworker.calendar\nworker\ncalendar\ncalendar scheduling meetings": [0.2, 0.0],
            "Search\nsearch\nworker.search\nworker\nsearch\nrecent web search and news lookup": [0.0, 1.0],
            "recent web news": [0.0, 1.0],
        }
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            finder = Finder(
                config=FinderConfig(method="embedding", top_k=2),
                embedding_client=_FakeEmbeddingClient(records),  # type: ignore[arg-type]
            )

            result = finder.retrieve_top_k(
                model="",
                query="recent web news",
                choices=_choices(),
                resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
                system_prompt="system",
            )

        self.assertEqual(result.candidate_records[0]["source"], "embedding")
        self.assertEqual(result.candidate_records[0]["resolved_payload"], "worker.search")

    def test_auto_prefers_hybrid_when_model_and_embedding_are_available(self) -> None:
        records = {
            "AMap\namap\nworker.amap\nworker\namap\nweb map sdk route planning": [1.0, 0.0],
            "Calendar\ncalendar\nworker.calendar\nworker\ncalendar\ncalendar scheduling meetings": [0.2, 0.0],
            "Search\nsearch\nworker.search\nworker\nsearch\nrecent web search and news lookup": [0.0, 1.0],
            "need web news": [0.0, 1.0],
        }
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            finder = Finder(
                config=FinderConfig(
                    method="auto",
                    top_k=2,
                    hybrid=HybridFinderConfig(topk_config=ProgressiveFinderConfig(top_k=2, trie_constrained_decoding_enabled=True)),
                ),
                llm=_FakeLLM(["AMap\nSearch"]),  # type: ignore[arg-type]
                embedding_client=_FakeEmbeddingClient(records),  # type: ignore[arg-type]
            )

            result = finder.retrieve_top_k(
                model="draft-model",
                query="need web news",
                choices=_choices(),
                resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
                system_prompt="system",
            )

        self.assertEqual(result.candidate_records[0]["source"], "hybrid")
        self.assertEqual(result.candidate_records[0]["resolved_payload"], "worker.amap")


if __name__ == "__main__":
    unittest.main()
