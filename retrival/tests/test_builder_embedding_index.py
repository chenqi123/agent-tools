from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import builder.embedding_index as embedding_index_module
from builder import (
    EmbeddingRecord,
    OpenAIEmbeddingClient,
    build_embedding_index,
    build_embedding_index_from_jsonl,
    deserialize_faiss_index,
    load_embedding_index,
    load_embedding_records_jsonl,
    save_embedding_index,
)


class _FakeEmbeddingClient:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = {str(key): [float(value) for value in vector] for key, vector in mapping.items()}

    def embed_texts(self, texts, *, batch_size: int = 64):
        return [list(self._mapping[str(text)]) for text in texts]

    def embed_text(self, text: str):
        return list(self._mapping[str(text)])


class _FakeOpenAIClient:
    class _EmbeddingsAPI:
        def create(self, *, model: str, input):
            data = []
            for text in input:
                if str(text) == "alpha text":
                    vector = [1.0, 0.0]
                else:
                    vector = [0.0, 1.0]
                data.append(type("EmbeddingItem", (), {"embedding": vector})())
            return type("EmbeddingResponse", (), {"data": data})()

    def __init__(self) -> None:
        self.embeddings = self._EmbeddingsAPI()


class _FakeFaissIndex:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.rows = []

    def add(self, matrix) -> None:
        rows = matrix.tolist() if hasattr(matrix, "tolist") else matrix
        self.rows.extend([list(row) for row in rows])

    def search(self, matrix, top_k: int):
        query = list(matrix.tolist()[0])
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


class _BufferExpectingFaissModule(_FakeFaissModule):
    @staticmethod
    def deserialize_index(payload):
        if not hasattr(payload, "shape"):
            raise AttributeError("payload must expose shape")
        raw = payload.tobytes() if hasattr(payload, "tobytes") else bytes(payload)
        data = json.loads(raw.decode("utf-8"))
        index = _FakeFaissIndex(int(data["dimensions"]))
        index.rows = [list(row) for row in data["rows"]]
        return index


def _build_records() -> list[EmbeddingRecord]:
    return [
        EmbeddingRecord(choice_id="Alpha", payload="worker.alpha", text="alpha text", description="alpha desc"),
        EmbeddingRecord(choice_id="Beta", payload="worker.beta", text="beta text", description="beta desc"),
    ]


class BuilderEmbeddingIndexTests(unittest.TestCase):
    def test_build_and_save_and_load_embedding_index(self) -> None:
        client = _FakeEmbeddingClient({"alpha text": [1.0, 0.0], "beta text": [0.0, 1.0]})
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            with tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / "index.json"
                index = build_embedding_index(records=_build_records(), embedding_client=client, model_name="fake-model")
                save_embedding_index(index, path)
                loaded = load_embedding_index(path)

        self.assertEqual(index.model_name, "fake-model")
        self.assertEqual(index.dimensions, 2)
        self.assertEqual(len(loaded.records), 2)
        self.assertEqual(loaded.records[0].choice_id, "Alpha")
        self.assertTrue(index.faiss_index_b64)
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            faiss_index = deserialize_faiss_index(loaded)
        self.assertIsNotNone(faiss_index)

    def test_deserialize_faiss_index_supports_numpy_buffer_style_modules(self) -> None:
        client = _FakeEmbeddingClient({"alpha text": [1.0, 0.0], "beta text": [0.0, 1.0]})
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            index = build_embedding_index(records=_build_records(), embedding_client=client, model_name="fake-model")
        with patch.object(embedding_index_module, "faiss", _BufferExpectingFaissModule()):
            faiss_index = deserialize_faiss_index(index)
        self.assertIsNotNone(faiss_index)

    def test_build_embedding_index_from_jsonl_round_trips_records(self) -> None:
        client = _FakeEmbeddingClient({"alpha text": [1.0, 0.0], "beta text": [0.0, 1.0]})
        with patch.object(embedding_index_module, "faiss", _FakeFaissModule()):
            with tempfile.TemporaryDirectory() as tmpdir:
                input_path = Path(tmpdir) / "records.jsonl"
                output_path = Path(tmpdir) / "index.json"
                input_path.write_text(
                    "\n".join(json.dumps(record.__dict__, ensure_ascii=False) for record in _build_records()),
                    encoding="utf-8",
                )

                records = load_embedding_records_jsonl(input_path)
                index = build_embedding_index_from_jsonl(
                    input_path=input_path,
                    output_path=output_path,
                    embedding_client=client,
                    model_name="fake-model",
                )
                loaded = load_embedding_index(output_path)

        self.assertEqual([record.choice_id for record in records], ["Alpha", "Beta"])
        self.assertEqual(index.dimensions, 2)
        self.assertEqual(loaded.records[1].payload, "worker.beta")

    def test_openai_embedding_client_uses_openai_embeddings_api(self) -> None:
        client = OpenAIEmbeddingClient(client=_FakeOpenAIClient(), model="text-embedding-3-small")

        vectors = client.embed_texts(["alpha text", "beta text"], batch_size=1)

        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
