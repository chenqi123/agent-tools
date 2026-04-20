from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TREE_BUILDER_PRESET_PATH
from orchestrator.utils.naming import to_pascal_case
from training.topk_data import (
    TopKPromptExample,
    TopKSftExample,
    build_messages,
    save_jsonl,
    split_rows_by_metadata_group,
    summarize_rows,
)
from training.prompt_factory import build_default_draft_system_prompt


@dataclass(frozen=True)
class LeafTarget:
    cid: str
    llm_id: str
    worker_id: str
    description: str


def _load_yaml() -> Any:
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to build the top-k dataset") from exc
    return yaml


def load_leaf_targets_from_preset(path: str | Path) -> dict[str, LeafTarget]:
    yaml = _load_yaml()
    preset_path = Path(path)
    payload = yaml.safe_load(preset_path.read_text(encoding="utf-8")) or {}
    nodes = payload.get("nodes", []) if isinstance(payload, dict) else []
    targets: dict[str, LeafTarget] = {}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        if str(node.get("type") or "").strip() != "leaf":
            continue
        cid = str(node.get("cid") or "").strip()
        if not cid:
            continue
        worker_id = str(node.get("worker_id") or "").strip()
        llm_id = to_pascal_case(worker_id or cid.split(".")[-1])
        if not llm_id:
            continue
        targets[cid] = LeafTarget(
            cid=cid,
            llm_id=llm_id,
            worker_id=worker_id,
            description=str(node.get("description") or "").strip(),
        )
    return targets


def build_completion_ids(
    *,
    target_cids: list[str],
    predicted_cids: list[str],
    cid_to_leaf: dict[str, LeafTarget],
    top_k: int,
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def add_cid(cid: str) -> None:
        target = cid_to_leaf.get(str(cid or "").strip())
        if target is None:
            return
        llm_id = str(target.llm_id or "").strip()
        if not llm_id or llm_id in seen:
            return
        seen.add(llm_id)
        ordered.append(llm_id)

    for cid in target_cids:
        add_cid(cid)
    for cid in predicted_cids:
        if len(ordered) >= top_k:
            break
        add_cid(cid)
    return ordered[:top_k]


def _select_detail_rows(report: dict[str, Any], *, prediction_source: str) -> list[dict[str, Any]]:
    if not isinstance(report, dict):
        return []
    source = str(prediction_source or "orchestrator").strip()
    if source == "orchestrator":
        details = report.get("details", [])
        return [item for item in details if isinstance(item, dict)] if isinstance(details, list) else []
    if source != "embedding_baseline":
        raise ValueError(f"Unsupported prediction_source: {source}")

    embedded = report.get("embedding_baseline", {})
    if isinstance(embedded, dict):
        embedded_details = embedded.get("details", [])
        if isinstance(embedded_details, list) and embedded_details:
            return [item for item in embedded_details if isinstance(item, dict)]

    # Fallback: derive baseline predictions from regular details rows.
    details = report.get("details", [])
    if not isinstance(details, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in details:
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "skill_name": item.get("skill_name"),
                "query": item.get("query"),
                "target_cids": item.get("target_cids", []),
                "predicted_cids_top_k": item.get("embedding_baseline_predicted_cids_top_k", []),
                "hit": item.get("embedding_baseline_hit"),
                "error": item.get("embedding_baseline_error"),
            }
        )
    return normalized


def build_examples_from_report(
    report: dict[str, Any],
    *,
    cid_to_leaf: dict[str, LeafTarget],
    system_prompt: str | None,
    top_k: int,
    skip_ambiguous_target: bool = True,
    prediction_source: str = "orchestrator",
) -> tuple[list[TopKSftExample], list[TopKPromptExample], dict[str, int]]:
    details = _select_detail_rows(report, prediction_source=prediction_source)
    sft_rows: list[TopKSftExample] = []
    prompt_rows: list[TopKPromptExample] = []
    stats = {
        "input_rows": 0,
        "generated_sft_rows": 0,
        "generated_prompt_rows": 0,
        "skipped_missing_target": 0,
        "skipped_empty_completion": 0,
        "skipped_ambiguous_target": 0,
    }

    for index, item in enumerate(details, start=1):
        if not isinstance(item, dict):
            continue
        stats["input_rows"] += 1
        query = str(item.get("query") or "").strip()
        target_cids = [str(value).strip() for value in item.get("target_cids", []) if str(value).strip()]
        predicted_cids = [str(value).strip() for value in item.get("predicted_cids_top_k", []) if str(value).strip()]
        target_ids = build_completion_ids(
            target_cids=target_cids,
            predicted_cids=[],
            cid_to_leaf=cid_to_leaf,
            top_k=max(1, int(top_k)),
        )
        if not target_ids:
            stats["skipped_missing_target"] += 1
            continue
        if skip_ambiguous_target and len(target_ids) > 1:
            stats["skipped_ambiguous_target"] += 1
            continue

        completion_ids = build_completion_ids(
            target_cids=target_cids,
            predicted_cids=predicted_cids,
            cid_to_leaf=cid_to_leaf,
            top_k=max(1, int(top_k)),
        )
        if not completion_ids:
            stats["skipped_empty_completion"] += 1
            continue

        query_id = f"{str(item.get('skill_name') or 'unknown').strip()}::{index}"
        metadata = {
            "query_id": query_id,
            "query_group": query_id,
            "source": "batch_topk_recall_embedding" if prediction_source == "embedding_baseline" else "batch_topk_recall",
            "skill_name": str(item.get("skill_name") or "").strip(),
            "target_ids": target_ids,
            "target_cids": target_cids,
            "predicted_cids_top_k": predicted_cids,
            "prediction_source": prediction_source,
        }
        user_content = query
        sft_rows.append(
            TopKSftExample(
                messages=build_messages(
                    system_prompt=str(system_prompt or ""),
                    user_content=user_content,
                    assistant_content="\n".join(completion_ids),
                ),
                metadata=dict(metadata),
            )
        )
        prompt_rows.append(
            TopKPromptExample(
                messages=build_messages(
                    system_prompt=str(system_prompt or ""),
                    user_content=user_content,
                    assistant_content=None,
                ),
                metadata=dict(metadata),
            )
        )

    stats["generated_sft_rows"] = len(sft_rows)
    stats["generated_prompt_rows"] = len(prompt_rows)
    return sft_rows, prompt_rows, stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build top-k SFT and prompt datasets from batch_topk_recall report JSON.")
    parser.add_argument("--report", required=True, help="Path to batch_topk_recall report JSON")
    parser.add_argument("--preset", default=str(TREE_BUILDER_PRESET_PATH), help="Path to orchestrator preset YAML")
    parser.add_argument("--output-dir", default="training/output", help="Output directory")
    parser.add_argument("--system-prompt-file", default="", help="Optional file containing training system prompt")
    parser.add_argument("--top-k", type=int, default=10, help="Maximum top-k IDs to keep in each completion")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train split ratio")
    parser.add_argument("--seed", type=int, default=17, help="Random seed for train/val split")
    parser.add_argument(
        "--prediction-source",
        choices=("orchestrator", "embedding_baseline"),
        default="orchestrator",
        help="Which retrieval result in report to use as training targets.",
    )
    parser.add_argument(
        "--allow-ambiguous-target",
        action="store_true",
        help="Keep rows whose gold target maps to multiple leaf IDs",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    report_path = Path(args.report).expanduser().resolve()
    preset_path = Path(args.preset).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    cid_to_leaf = load_leaf_targets_from_preset(preset_path)
    if args.system_prompt_file:
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8").strip()
    else:
        system_prompt = build_default_draft_system_prompt(preset_path=preset_path, top_k=max(1, int(args.top_k)))

    sft_rows, prompt_rows, build_stats = build_examples_from_report(
        report,
        cid_to_leaf=cid_to_leaf,
        system_prompt=system_prompt,
        top_k=max(1, int(args.top_k)),
        skip_ambiguous_target=not bool(args.allow_ambiguous_target),
        prediction_source=str(args.prediction_source or "orchestrator").strip(),
    )

    train_sft, val_sft = split_rows_by_metadata_group(sft_rows, train_ratio=float(args.train_ratio), seed=int(args.seed))
    train_prompts, val_prompts = split_rows_by_metadata_group(prompt_rows, train_ratio=float(args.train_ratio), seed=int(args.seed))

    paths = {
        "all_sft": output_dir / "draft_topk_all.sft.jsonl",
        "train_sft": output_dir / "draft_topk_train.sft.jsonl",
        "val_sft": output_dir / "draft_topk_val.sft.jsonl",
        "all_prompts": output_dir / "draft_topk_all.prompts.jsonl",
        "train_prompts": output_dir / "draft_topk_train.prompts.jsonl",
        "val_prompts": output_dir / "draft_topk_val.prompts.jsonl",
        "stats": output_dir / "draft_topk_stats.json",
    }

    save_jsonl(sft_rows, paths["all_sft"])
    save_jsonl(train_sft, paths["train_sft"])
    save_jsonl(val_sft, paths["val_sft"])
    save_jsonl(prompt_rows, paths["all_prompts"])
    save_jsonl(train_prompts, paths["train_prompts"])
    save_jsonl(val_prompts, paths["val_prompts"])

    stats = {
        "report_path": str(report_path),
        "preset_path": str(preset_path),
        "top_k": max(1, int(args.top_k)),
        "train_ratio": float(args.train_ratio),
        "seed": int(args.seed),
        "prediction_source": str(args.prediction_source or "orchestrator").strip(),
        "build": build_stats,
        "sft_all": summarize_rows(sft_rows),
        "sft_train": summarize_rows(train_sft),
        "sft_val": summarize_rows(val_sft),
        "prompt_all": summarize_rows(prompt_rows),
        "prompt_train": summarize_rows(train_prompts),
        "prompt_val": summarize_rows(val_prompts),
    }
    paths["stats"].write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote all_sft: {paths['all_sft']}")
    print(f"wrote train_sft: {paths['train_sft']}")
    print(f"wrote val_sft: {paths['val_sft']}")
    print(f"wrote all_prompts: {paths['all_prompts']}")
    print(f"wrote train_prompts: {paths['train_prompts']}")
    print(f"wrote val_prompts: {paths['val_prompts']}")
    print(f"wrote stats: {paths['stats']}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
