from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset

from training.topk_data import extract_user_query


def load_rank_grpo_rows(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {file_path}")
    rows: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        payload = json.loads(text)
        messages = list(payload.get("messages") or [])
        metadata = dict(payload.get("metadata") or {})
        query = str(metadata.get("query") or extract_user_query(messages) or "").strip()
        query_id = str(metadata.get("query_id") or metadata.get("id") or f"row::{len(rows)}")
        target_ids = [str(item).strip() for item in (metadata.get("target_ids") or []) if str(item).strip()]
        rows.append(
            {
                "prompt": messages,
                "query": query,
                "query_id": query_id,
                "target_ids": target_ids,
                "metadata": metadata,
            }
        )
    if not rows:
        raise ValueError(f"No prompt rows loaded from: {file_path}")
    return rows


def build_rank_grpo_dataset(path: str | Path) -> Dataset:
    return Dataset.from_list(load_rank_grpo_rows(path))
