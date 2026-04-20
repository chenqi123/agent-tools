from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass
class TopKPromptExample:
    messages: list[dict]
    metadata: dict


@dataclass
class TopKSftExample:
    messages: list[dict]
    metadata: dict


_USER_PREFIX_RE = re.compile(r"^\s*From\s+User:\s*", re.IGNORECASE)


def normalize_user_content(user_content: str) -> str:
    raw = str(user_content or "").strip()
    if not raw:
        return "From User:"
    if _USER_PREFIX_RE.match(raw):
        query = _USER_PREFIX_RE.sub("", raw, count=1).strip()
    else:
        query = raw
    return f"From User: {query}".strip()


def extract_user_query(messages: Sequence[dict]) -> str:
    for item in messages:
        if not isinstance(item, dict):
            continue
        if str(item.get("role") or "").strip().lower() != "user":
            continue
        content = str(item.get("content") or "")
        if _USER_PREFIX_RE.match(content):
            return _USER_PREFIX_RE.sub("", content, count=1).strip()
        return content.strip()
    return ""


def build_messages(*, system_prompt: str = "", user_content: str, assistant_content: str | None = None) -> list[dict]:
    messages: list[dict] = []
    system_text = str(system_prompt or "").strip()
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": normalize_user_content(user_content)})
    if assistant_content is not None:
        messages.append({"role": "assistant", "content": str(assistant_content or "").strip()})
    return messages


def save_jsonl(rows: Iterable[TopKPromptExample | TopKSftExample], output_path: str | Path) -> int:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    for line in file_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        rows.append(json.loads(text))
    return rows


def split_rows_by_metadata_group(
    rows: Sequence[TopKPromptExample | TopKSftExample],
    *,
    group_key: str = "query_group",
    train_ratio: float = 0.9,
    seed: int = 17,
) -> tuple[list[TopKPromptExample | TopKSftExample], list[TopKPromptExample | TopKSftExample]]:
    grouped: dict[str, list[TopKPromptExample | TopKSftExample]] = {}
    for row in rows:
        metadata = getattr(row, "metadata", {}) or {}
        group_value = str(metadata.get(group_key) or metadata.get("query_id") or "")
        if not group_value:
            group_value = f"row::{len(grouped)}::{len(rows)}"
        grouped.setdefault(group_value, []).append(row)

    group_ids = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    if not group_ids:
        return [], []

    train_count = int(len(group_ids) * train_ratio)
    if train_count <= 0:
        train_count = 1
    if train_count >= len(group_ids) and len(group_ids) > 1:
        train_count = len(group_ids) - 1

    train_ids = set(group_ids[:train_count])
    train_rows: list[TopKPromptExample | TopKSftExample] = []
    val_rows: list[TopKPromptExample | TopKSftExample] = []
    for group_id in group_ids:
        if group_id in train_ids:
            train_rows.extend(grouped[group_id])
        else:
            val_rows.extend(grouped[group_id])
    return train_rows, val_rows


def summarize_rows(rows: Sequence[TopKPromptExample | TopKSftExample]) -> dict[str, object]:
    source_counts: dict[str, int] = {}
    for row in rows:
        metadata = getattr(row, "metadata", {}) or {}
        source = str(metadata.get("source") or "unknown")
        source_counts[source] = source_counts.get(source, 0) + 1
    return {
        "row_count": len(rows),
        "sources": dict(sorted(source_counts.items())),
    }
