from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from config import DEFAULT_LLM_MODEL, MODEL_API_BASE_URL, MODEL_API_KEY, TREE_BUILDER_PRESET_PATH
from training.judge_topk import TopKJudge
from training.reward_topk import JudgeItemScore, JudgeTopKResult


def _load_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("report json must be an object")
    details = payload.get("details")
    if not isinstance(details, list):
        raise ValueError("report json must contain a list field 'details'")
    return payload


def _normalize_item_score(score: float) -> float:
    value = float(score)
    if value <= 0.0:
        return 0.0
    return max(0.0, min(1.0, value / 5.0))


def _judge_precision_payload(
    judged: JudgeTopKResult,
    *,
    predicted_ids: list[str],
    threshold: float,
) -> dict[str, Any]:
    score_by_id: dict[str, float] = {}
    for item in judged.item_scores:
        if not isinstance(item, JudgeItemScore):
            raise TypeError(f"judge.item_scores must contain JudgeItemScore, got {type(item).__name__}")
        leaf_id = str(item.id or "").strip()
        if not leaf_id:
            continue
        score_by_id[leaf_id] = float(item.score)

    ranked_scores = [float(score_by_id.get(leaf_id, 0.0)) for leaf_id in predicted_ids]
    normalized_scores = [_normalize_item_score(score) for score in ranked_scores]
    denom = max(1, len(predicted_ids))
    hit_count = sum(1 for score in ranked_scores if float(score) >= float(threshold))

    return {
        "predicted_count": len(predicted_ids),
        "judge_overall_score": float(judged.overall_score),
        "judge_reason": str(judged.reason or ""),
        "judge_missed_better_skill": bool(judged.missed_better_skill),
        "judge_item_scores": [
            {
                "rank": int(index + 1),
                "id": leaf_id,
                "score": float(score),
                "normalized_score": float(norm_score),
                "is_positive": bool(float(score) >= float(threshold)),
            }
            for index, (leaf_id, score, norm_score) in enumerate(zip(predicted_ids, ranked_scores, normalized_scores))
        ],
        "soft_precision": float(sum(normalized_scores) / denom),
        "binary_precision_at_k": float(hit_count / denom),
        "positive_threshold": float(threshold),
        "positive_count": int(hit_count),
    }


def _summarize(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    soft_values = [float(row[field]["soft_precision"]) for row in rows if isinstance(row.get(field), dict)]
    binary_values = [float(row[field]["binary_precision_at_k"]) for row in rows if isinstance(row.get(field), dict)]
    overall_scores = [float(row[field]["judge_overall_score"]) for row in rows if isinstance(row.get(field), dict)]
    count = len(soft_values)
    if count <= 0:
        return {
            "count": 0,
            "avg_soft_precision": 0.0,
            "avg_binary_precision_at_k": 0.0,
            "avg_judge_overall_score": 0.0,
        }
    return {
        "count": count,
        "avg_soft_precision": float(sum(soft_values) / count),
        "avg_binary_precision_at_k": float(sum(binary_values) / count),
        "avg_judge_overall_score": float(sum(overall_scores) / count),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score batch_topk_recall report JSON with the RL judge and compute precision metrics."
    )
    parser.add_argument("--report", required=True, help="Path to batch_topk_recall report JSON")
    parser.add_argument(
        "--output",
        default="",
        help="Optional output path. Defaults to <report>.precision.json",
    )
    parser.add_argument("--judge-model", default=DEFAULT_LLM_MODEL, help="Judge model name")
    parser.add_argument("--judge-base-url", default=MODEL_API_BASE_URL, help="Judge base URL")
    parser.add_argument("--judge-api-key", default=MODEL_API_KEY, help="Judge API key")
    parser.add_argument(
        "--judge-cache-dir",
        default="training/output/judge_cache_batch_precision",
        help="Judge cache directory",
    )
    parser.add_argument(
        "--judge-threshold",
        type=float,
        default=3.0,
        help="Score threshold for binary precision; scores >= threshold count as positive",
    )
    parser.add_argument(
        "--include-embedding-baseline",
        action="store_true",
        help="Also score embedding baseline predictions if present",
    )
    parser.add_argument(
        "--preset-path",
        default=str(TREE_BUILDER_PRESET_PATH),
        help="Preset path used to load judge skill cards",
    )
    args = parser.parse_args()

    report_path = Path(args.report).expanduser().resolve()
    report = _load_report(report_path)
    details = list(report.get("details") or [])

    judge = TopKJudge(
        model=str(args.judge_model or "").strip(),
        base_url=str(args.judge_base_url or "").strip(),
        api_key=str(args.judge_api_key or "").strip(),
        preset_path=str(args.preset_path or "").strip(),
        cache_dir=str(args.judge_cache_dir or "").strip(),
    )

    scored_rows: list[dict[str, Any]] = []
    for row in details:
        query = str(row.get("query") or "").strip()
        predicted_ids = [str(item).strip() for item in (row.get("predicted_cids_top_k") or []) if str(item).strip()]
        judged = judge.judge(query=query, ranked_ids=predicted_ids)
        scored_row = dict(row)
        scored_row["judge_precision"] = _judge_precision_payload(
            judged,
            predicted_ids=predicted_ids,
            threshold=float(args.judge_threshold),
        )

        if bool(args.include_embedding_baseline):
            baseline_ids = [
                str(item).strip()
                for item in (row.get("embedding_baseline_predicted_cids_top_k") or [])
                if str(item).strip()
            ]
            baseline_judged = judge.judge(query=query, ranked_ids=baseline_ids)
            scored_row["embedding_baseline_judge_precision"] = _judge_precision_payload(
                baseline_judged,
                predicted_ids=baseline_ids,
                threshold=float(args.judge_threshold),
            )
        scored_rows.append(scored_row)

    output_payload = {
        **report,
        "judge_precision_summary": _summarize(scored_rows, "judge_precision"),
        "embedding_baseline_judge_precision_summary": (
            _summarize(scored_rows, "embedding_baseline_judge_precision")
            if bool(args.include_embedding_baseline)
            else {
                "count": 0,
                "avg_soft_precision": 0.0,
                "avg_binary_precision_at_k": 0.0,
                "avg_judge_overall_score": 0.0,
            }
        ),
        "details": scored_rows,
    }

    output_path = (
        Path(args.output).expanduser().resolve()
        if str(args.output or "").strip()
        else report_path.with_name(report_path.stem + ".precision.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(output_path))


if __name__ == "__main__":
    main()
