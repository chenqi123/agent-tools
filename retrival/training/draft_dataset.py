from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .topk_data import normalize_user_content


@dataclass
class DraftTrainingExample:
    source: str
    audit_session_id: str
    turn_llm_call_index: int
    current_prefix: str
    user_goal: str
    latest_observation: str
    output_scope: list[str]
    runtime_input: str
    target_cid: str


@dataclass
class DraftSFTExample:
    messages: list[dict]
    metadata: dict


def _ensure_output_scope_lines(output_scope: Sequence[str]) -> list[str]:
    lines = [str(item).strip() for item in output_scope if str(item).strip()]
    return lines if lines else ["(none)"]


def _legacy_user_prompt(example: DraftTrainingExample) -> str:
    lines = [str(example.runtime_input or "").strip() or "Draft Routing State"]
    lines.append("Runtime Input:")
    lines.append(f"Latest User Request: {str(example.user_goal or '').strip()}")
    lines.append(f"Latest Observation: {str(example.latest_observation or '').strip()}")
    lines.append(f"Current Prefix: {str(example.current_prefix or '').strip()}")
    lines.append("Output Scope:")
    for item in _ensure_output_scope_lines(example.output_scope):
        lines.append(f"- {item}")
    return "\n".join(lines).strip()


def _runtime_input_user_prompt(example: DraftTrainingExample) -> str:
    runtime_input = str(example.runtime_input or "").strip()
    if runtime_input:
        return normalize_user_content(runtime_input)
    user_goal = str(example.user_goal or "").strip()
    return normalize_user_content(user_goal)


def _build_sft_messages(*, system_prompt: str, user_content: str, assistant_content: str) -> list[dict]:
    messages: list[dict] = []
    system_text = str(system_prompt or "").strip()
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": str(user_content or "").strip()})
    messages.append({"role": "assistant", "content": str(assistant_content or "").strip()})
    return messages


def _example_metadata(example: DraftTrainingExample) -> dict:
    return {
        "source": str(example.source or "").strip(),
        "audit_session_id": str(example.audit_session_id or "").strip(),
        "turn_llm_call_index": int(example.turn_llm_call_index or 0),
        "current_prefix": str(example.current_prefix or "").strip(),
        "target_cid": str(example.target_cid or "").strip(),
    }


def to_sft_examples(
    examples: Iterable[DraftTrainingExample],
    *,
    system_prompt: str,
) -> Iterator[DraftSFTExample]:
    for example in examples:
        if not str(example.target_cid or "").strip():
            continue
        yield DraftSFTExample(
            messages=_build_sft_messages(
                system_prompt=system_prompt,
                user_content=_legacy_user_prompt(example),
                assistant_content=str(example.target_cid or "").strip(),
            ),
            metadata=_example_metadata(example),
        )


def to_runtime_input_sft_examples(
    examples: Iterable[DraftTrainingExample],
    *,
    system_prompt: str,
) -> Iterator[DraftSFTExample]:
    for example in examples:
        if not str(example.target_cid or "").strip():
            continue
        yield DraftSFTExample(
            messages=_build_sft_messages(
                system_prompt=system_prompt,
                user_content=_runtime_input_user_prompt(example),
                assistant_content=str(example.target_cid or "").strip(),
            ),
            metadata=_example_metadata(example),
        )


def _save_jsonl_dicts(rows: Iterable[dict], output_path: str | Path) -> int:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def save_examples_jsonl(examples: Iterable[DraftTrainingExample], output_path: str | Path) -> int:
    return _save_jsonl_dicts((asdict(example) for example in examples), output_path)


def save_sft_examples_jsonl(examples: Iterable[DraftSFTExample], output_path: str | Path) -> int:
    return _save_jsonl_dicts((asdict(example) for example in examples), output_path)


def split_examples_by_session(
    examples: Sequence[DraftTrainingExample],
    *,
    train_ratio: float = 0.9,
    seed: int = 17,
) -> tuple[list[DraftTrainingExample], list[DraftTrainingExample]]:
    grouped: dict[str, list[DraftTrainingExample]] = {}
    for index, example in enumerate(examples):
        key = str(example.audit_session_id or "").strip() or f"row::{index}"
        grouped.setdefault(key, []).append(example)

    group_ids = sorted(grouped)
    if not group_ids:
        return [], []

    rng = random.Random(seed)
    rng.shuffle(group_ids)
    train_count = int(len(group_ids) * float(train_ratio))
    if train_count <= 0:
        train_count = 1
    if train_count >= len(group_ids) and len(group_ids) > 1:
        train_count = len(group_ids) - 1

    train_ids = set(group_ids[:train_count])
    train_examples: list[DraftTrainingExample] = []
    val_examples: list[DraftTrainingExample] = []
    for group_id in group_ids:
        if group_id in train_ids:
            train_examples.extend(grouped[group_id])
        else:
            val_examples.extend(grouped[group_id])
    return train_examples, val_examples


def summarize_examples(examples: Sequence[DraftTrainingExample]) -> dict[str, object]:
    source_counts: dict[str, int] = {}
    sessions: set[str] = set()
    for example in examples:
        source = str(example.source or "").strip() or "unknown"
        source_counts[source] = source_counts.get(source, 0) + 1
        session = str(example.audit_session_id or "").strip()
        if session:
            sessions.add(session)
    return {
        "example_count": len(examples),
        "session_count": len(sessions),
        "sources": dict(sorted(source_counts.items())),
    }

