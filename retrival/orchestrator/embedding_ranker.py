from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Sequence

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - runtime dependency guard
    OpenAI = Any  # type: ignore[misc,assignment]

from .cid_tree.models import NodeType
from .utils.naming import to_kebab_case


@dataclass(frozen=True)
class EmbeddingLeafRecord:
    cid: str
    worker_id: str
    name: str
    description: str
    keywords: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class EmbeddingLeafHit:
    cid: str
    worker_id: str
    score: float


def build_leaf_embedding_text(*, cid: str, worker_id: str = "", description: str = "") -> str:
    clean_cid = str(cid or "").strip()
    clean_worker_id = to_kebab_case(worker_id)
    clean_description = str(description or "").strip()
    lines = [f"cid: {clean_cid}"]
    if clean_worker_id:
        lines.append(f"worker_id: {clean_worker_id}")
    if clean_description:
        lines.append(f"description: {clean_description}")
    return "\n".join(lines)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        numerator += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return numerator / ((left_norm ** 0.5) * (right_norm ** 0.5))


class OpenAIEmbeddingClient:
    def __init__(self, *, client: OpenAI, model: str) -> None:
        self._client = client
        self.model = str(model or "").strip()
        if not self.model:
            raise ValueError("Embedding model must be non-empty")

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 64) -> list[list[float]]:
        vectors: list[list[float]] = []
        bs = max(1, int(batch_size))
        for start in range(0, len(texts), bs):
            chunk = list(texts[start : start + bs])
            vectors.extend(self._embed_chunk_with_backoff(chunk))
        return vectors

    def _embed_chunk_with_backoff(self, chunk: Sequence[str]) -> list[list[float]]:
        if not chunk:
            return []
        try:
            response = self._client.embeddings.create(model=self.model, input=list(chunk))
        except Exception as exc:
            message = str(exc).lower()
            if len(chunk) > 1 and ("batch size" in message or "should not be larger than" in message):
                midpoint = max(1, len(chunk) // 2)
                left = self._embed_chunk_with_backoff(chunk[:midpoint])
                right = self._embed_chunk_with_backoff(chunk[midpoint:])
                return left + right
            raise
        return [[float(value) for value in item.embedding] for item in response.data]


class EmbeddingLeafRanker:
    def __init__(
        self,
        *,
        cid_tree,
        embedding_client: OpenAIEmbeddingClient,
        batch_size: int = 64,
    ) -> None:
        self._embedding_client = embedding_client
        self._batch_size = max(1, int(batch_size))
        self._records = self._build_records(cid_tree)
        self._vectors: list[list[float]] | None = None

    def top_k(self, query: str, *, k: int, exclude_cids: Iterable[str] = ()) -> list[EmbeddingLeafHit]:
        clean_query = str(query or "").strip()
        limit = max(0, int(k or 0))
        if not clean_query or limit <= 0 or not self._records:
            return []

        excluded = {str(item or "").strip() for item in exclude_cids if str(item or "").strip()}
        query_vector = self._embedding_client.embed_text(clean_query)
        if self._vectors is None:
            self._vectors = self._embedding_client.embed_texts(
                [record.text for record in self._records],
                batch_size=self._batch_size,
            )

        pairs: list[EmbeddingLeafHit] = []
        for record, vector in zip(self._records, self._vectors):
            if record.cid in excluded:
                continue
            score = cosine_similarity(query_vector, vector)
            pairs.append(
                EmbeddingLeafHit(
                    cid=record.cid,
                    worker_id=record.worker_id,
                    score=max(0.0, float(score)),
                )
            )
        pairs.sort(key=lambda item: (-item.score, item.cid))
        return pairs[:limit]

    @staticmethod
    def _build_records(cid_tree) -> tuple[EmbeddingLeafRecord, ...]:
        records: list[EmbeddingLeafRecord] = []
        for spec in cid_tree.all():
            if spec.node_type != NodeType.LEAF:
                continue
            cid = spec.cid.to_str()
            if not cid or cid == "Guard" or cid.startswith("User."):
                continue
            worker_id = str(spec.worker_id or "").strip()
            if not worker_id:
                continue
            name = str(spec.name or worker_id).strip() or worker_id
            description = str(spec.description or "").strip()
            keywords = tuple(str(item).strip() for item in spec.keywords if str(item).strip())
            records.append(
                EmbeddingLeafRecord(
                    cid=cid,
                    worker_id=worker_id,
                    name=name,
                    description=description,
                    keywords=keywords,
                    text=build_leaf_embedding_text(
                        cid=cid,
                        worker_id=worker_id,
                        description=description,
                    ),
                )
            )
        records.sort(key=lambda item: item.cid)
        return tuple(records)
