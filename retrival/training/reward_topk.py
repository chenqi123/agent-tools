from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class ParsedTopKCompletion:
    raw_text: str
    ids: list[str]
    duplicate_ids: list[str]
    invalid_lines: list[str]
    line_count: int


@dataclass(frozen=True)
class JudgeItemScore:
    rank: int
    id: str
    score: float


@dataclass(frozen=True)
class JudgeTopKResult:
    format_valid: bool
    duplicates: list[str]
    item_scores: list[JudgeItemScore]
    overall_score: float
    missed_better_skill: bool
    reason: str = ""


@dataclass(frozen=True)
class RewardBreakdown:
    total_reward: float
    dcg_component: float
    format_bonus: float
    diversity_bonus: float
    missed_penalty: float


def parse_topk_completion(
    text: str,
    *,
    allowed_ids: set[str] | None = None,
    top_k: int = 10,
) -> ParsedTopKCompletion:
    lines = [str(line).strip() for line in str(text or "").splitlines()]
    clean_lines = [line for line in lines if line]
    ids: list[str] = []
    invalid_lines: list[str] = []
    duplicate_ids: list[str] = []
    seen: set[str] = set()
    allowed = set(allowed_ids or [])

    for line in clean_lines[: max(1, int(top_k))]:
        if allowed and line not in allowed:
            invalid_lines.append(line)
            continue
        if line in seen:
            duplicate_ids.append(line)
            continue
        seen.add(line)
        ids.append(line)

    for line in clean_lines[max(1, int(top_k)) :]:
        invalid_lines.append(line)

    return ParsedTopKCompletion(
        raw_text=str(text or ""),
        ids=ids,
        duplicate_ids=duplicate_ids,
        invalid_lines=invalid_lines,
        line_count=len(clean_lines),
    )


def normalize_judge_payload(payload: dict[str, Any]) -> JudgeTopKResult:
    if not isinstance(payload, dict):
        payload = {}

    raw_items = payload.get("item_scores", [])
    if not isinstance(raw_items, list):
        raw_items = []
    item_scores: list[JudgeItemScore] = []
    for index, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            continue
        item_scores.append(
            JudgeItemScore(
                rank=int(item.get("rank") or index),
                id=str(item.get("id") or "").strip(),
                score=float(item.get("score") or 0.0),
            )
        )

    raw_duplicates = payload.get("duplicates", [])
    duplicates: list[str] = []
    if isinstance(raw_duplicates, (list, tuple, set)):
        duplicates = [str(value).strip() for value in raw_duplicates if str(value).strip()]
    elif isinstance(raw_duplicates, str):
        value = raw_duplicates.strip()
        duplicates = [value] if value else []

    return JudgeTopKResult(
        format_valid=bool(payload.get("format_valid")),
        duplicates=duplicates,
        item_scores=item_scores,
        overall_score=float(payload.get("overall_score") or 0.0),
        missed_better_skill=bool(payload.get("missed_better_skill")),
        reason=str(payload.get("reason") or "").strip(),
    )


def compute_dcg(item_scores: Sequence[JudgeItemScore], *, max_grade: float = 5.0) -> float:
    if not item_scores:
        return 0.0
    numerator = 0.0
    denominator = 0.0
    sorted_items = sorted(item_scores, key=lambda item: int(item.rank))
    for item in sorted_items:
        rank = max(1, int(item.rank))
        numerator += max(0.0, float(item.score)) / math.log2(rank + 1)
        denominator += max_grade / math.log2(rank + 1)
    if denominator <= 0.0:
        return 0.0
    return max(0.0, min(1.0, numerator / denominator))


def compute_format_bonus(parsed: ParsedTopKCompletion, *, top_k: int) -> float:
    expected = max(1, int(top_k))
    # Strict format: exactly top_k valid unique ids, no invalid/duplicate lines.
    if parsed.invalid_lines:
        return 0.0
    if parsed.duplicate_ids:
        return 0.0
    if parsed.line_count != expected:
        return 0.0
    if len(parsed.ids) != expected:
        return 0.0
    return 1.0


def compute_diversity_bonus(parsed: ParsedTopKCompletion, *, top_k: int) -> float:
    expected = max(1, int(top_k))
    if not parsed.ids:
        return 0.0
    if parsed.duplicate_ids or parsed.line_count != expected:
        return 0.0
    unique_ratio = min(1.0, len(parsed.ids) / expected)
    return unique_ratio


def compute_completion_reward(
    parsed: ParsedTopKCompletion,
    judge: JudgeTopKResult,
    *,
    target_ids: Sequence[str],
    top_k: int,
) -> RewardBreakdown:
    dcg_component = compute_dcg(judge.item_scores)
    format_bonus = compute_format_bonus(parsed, top_k=top_k)
    diversity_bonus = compute_diversity_bonus(parsed, top_k=top_k)
    missed_penalty = 1.0 if judge.missed_better_skill else 0.0
    total_reward = (
        0.65 * dcg_component
        + 0.25 * format_bonus
        + 0.10 * diversity_bonus
        - 0.05 * missed_penalty
    )
    return RewardBreakdown(
        total_reward=float(total_reward),
        dcg_component=float(dcg_component),
        format_bonus=float(format_bonus),
        diversity_bonus=float(diversity_bonus),
        missed_penalty=float(missed_penalty),
    )


def compute_line_rewards(
    parsed: ParsedTopKCompletion,
    judge: JudgeTopKResult,
    *,
    target_ids: Sequence[str],
) -> list[float]:
    if not parsed.ids:
        return []
    judge_by_id = {str(item.id).strip(): float(item.score) for item in judge.item_scores if str(item.id).strip()}
    rewards: list[float] = []
    for index, leaf_id in enumerate(parsed.ids, start=1):
        rank_weight = 1.0 / math.log2(index + 1)
        relevance = max(0.0, judge_by_id.get(leaf_id, 0.0)) / 5.0
        rewards.append(float(rank_weight * relevance))
    return rewards


def normalize_group_rewards(rewards: Iterable[float], *, epsilon: float = 1e-6) -> list[float]:
    values = [float(item) for item in rewards]
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((item - mean) ** 2 for item in values) / len(values)
    std = math.sqrt(max(0.0, variance))
    if std <= epsilon:
        return [0.0 for _ in values]
    return [(item - mean) / (std + epsilon) for item in values]
