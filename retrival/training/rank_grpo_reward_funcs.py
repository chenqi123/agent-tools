from __future__ import annotations

import math
from collections import defaultdict
from functools import wraps
from typing import Any

from training.judge_topk import TopKJudge
from training.reward_topk import JudgeItemScore, JudgeTopKResult, parse_topk_completion


def _normalize_score(score: Any) -> float:
    try:
        value = float(score)
    except Exception:
        return 0.0
    if value <= 0:
        return 0.0
    return max(0.0, min(1.0, value / 5.0))


def _suffix_log_decay(values: list[float]) -> list[float]:
    rec_num = len(values)
    if rec_num <= 0:
        return []
    discounts = [1.0] + [1.0 / math.log2(idx + 2.0) for idx in range(1, rec_num)]
    gains = [float(v) * float(d) for v, d in zip(values, discounts)]
    total = sum(gains)
    prefix_excl = [0.0]
    running = 0.0
    for gain in gains[:-1]:
        running += gain
        prefix_excl.append(running)
    return [float(total - prev) for prev in prefix_excl]


def _build_exp_inf_rewards(parsed_ids: list[str], judged: JudgeTopKResult, *, rec_num: int) -> list[float]:
    score_by_id: dict[str, float] = {}
    for item in (judged.item_scores or []):
        if not isinstance(item, JudgeItemScore):
            raise TypeError(
                f"judge.item_scores must contain JudgeItemScore entries, got {type(item).__name__}"
            )
        leaf_id = str(item.id or "").strip()
        if not leaf_id:
            continue
        score_by_id[leaf_id] = _normalize_score(item.score)
    rewards = [score_by_id.get(leaf_id, 0.0) for leaf_id in parsed_ids[:rec_num]]
    if len(rewards) < rec_num:
        rewards.extend([0.0] * (rec_num - len(rewards)))
    return rewards


def _build_log_decay_rewards(parsed_ids: list[str], judged: JudgeTopKResult, *, rec_num: int) -> list[float]:
    base = _build_exp_inf_rewards(parsed_ids, judged, rec_num=rec_num)
    return _suffix_log_decay(base)


def _group_indices_by_query(queries: list[str], query_ids: list[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, (query, query_id) in enumerate(zip(queries, query_ids)):
        key = str(query_id or "").strip() or str(query or "").strip() or f"row::{idx}"
        groups[key].append(idx)
    return groups


def _rank_rewards_from_judge(
    *,
    completions: list[Any],
    queries: list[str],
    query_ids: list[str],
    judge: TopKJudge,
    rec_num: int,
    mode: str,
) -> list[list[float]]:
    rewards: list[list[float]] = [[0.0] * rec_num for _ in completions]
    grouped = _group_indices_by_query(queries, query_ids)
    for indices in grouped.values():
        if not indices:
            continue
        query = str(queries[indices[0]] or "").strip()
        ranked_id_groups: list[list[str]] = []
        parsed_by_index: dict[int, list[str]] = {}
        for idx in indices:
            completion = completions[idx]
            if isinstance(completion, list) and completion and isinstance(completion[0], dict):
                completion_text = str(completion[0].get("content") or "")
            else:
                completion_text = str(completion or "")
            parsed = parse_topk_completion(completion_text, top_k=rec_num)
            parsed_ids = [str(item).strip() for item in (parsed.ids or []) if str(item).strip()]
            parsed_by_index[idx] = parsed_ids
            ranked_id_groups.append(parsed_ids)
        judged_groups = judge.judge_group(query=query, ranked_id_groups=ranked_id_groups)
        for local_idx, judged in zip(indices, judged_groups):
            parsed_ids = parsed_by_index.get(local_idx, [])
            if mode == "judge_exp_inf":
                rewards[local_idx] = _build_exp_inf_rewards(parsed_ids, judged, rec_num=rec_num)
            elif mode == "judge_log_decay":
                rewards[local_idx] = _build_log_decay_rewards(parsed_ids, judged, rec_num=rec_num)
            else:
                raise ValueError(f"Unsupported reward mode: {mode}")
    return rewards


def make_judge_reward_func_individual(*, rec_num: int, judge: TopKJudge):
    @wraps(_rank_rewards_from_judge)
    def wrapped(completions, query, query_id, **kwargs):
        return _rank_rewards_from_judge(
            completions=completions,
            queries=[str(item or "") for item in query],
            query_ids=[str(item or "") for item in query_id],
            judge=judge,
            rec_num=int(rec_num),
            mode="judge_exp_inf",
        )

    return wrapped


def make_judge_reward_func_log_decay(*, rec_num: int, judge: TopKJudge):
    @wraps(_rank_rewards_from_judge)
    def wrapped(completions, query, query_id, **kwargs):
        return _rank_rewards_from_judge(
            completions=completions,
            queries=[str(item or "") for item in query],
            query_ids=[str(item or "") for item in query_id],
            judge=judge,
            rec_num=int(rec_num),
            mode="judge_log_decay",
        )

    return wrapped
