from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BENCHMARK_EMBEDDING_MODEL,
    DEMO_FINDER_TOP_K,
    DEMO_INDEX_DIR,
    EMBEDDING_API_BASE_URL,
    EMBEDDING_API_KEY,
    TREE_BUILDER_PRESET_PATH,
)
from training.draft_dataset import (
    DraftTrainingExample,
    save_examples_jsonl,
    save_sft_examples_jsonl,
    split_examples_by_session,
    summarize_examples,
    to_runtime_input_sft_examples,
)

try:
    from .runtime import build_demo_runtime
except ImportError:  # pragma: no cover - supports direct script execution
    from demo.runtime import build_demo_runtime
try:
    from orchestrator.embedding_ranker import build_leaf_embedding_text
except ImportError:  # pragma: no cover - supports direct script execution
    from orchestrator.embedding_ranker import build_leaf_embedding_text

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency in local environments
    OpenAI = None  # type: ignore[assignment]


LOGGER = logging.getLogger("batch_topk_recall")


class _RetrievalOnlyResponse:
    def __init__(self, draft_candidates: List[Dict[str, Any]]) -> None:
        self.draft_candidates = list(draft_candidates)


def _setup_logger(log_file: str | None) -> logging.Logger:
    logger = logging.getLogger("batch_topk_recall")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_value = str(log_file or "").strip()
    if file_value:
        file_path = Path(file_value).expanduser().resolve()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    for name in ("httpx", "openai", "openai._base_client"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return logger


def _load_yaml_module() -> Any:
    return import_module("yaml")


def _load_dataset(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Input json must be a list")
    rows: List[Dict[str, Any]] = []
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Entry #{index} must be an object")
        name = str(item.get("name") or "").strip()
        queries = item.get("queries")
        if not name:
            raise ValueError(f"Entry #{index} missing non-empty 'name'")
        if not isinstance(queries, list):
            raise ValueError(f"Entry #{index} field 'queries' must be a list")
        clean_queries = [str(query).strip() for query in queries if str(query).strip()]
        if not clean_queries:
            continue
        rows.append({"name": name, "queries": clean_queries})
    return rows


def _load_leaf_index_from_preset(preset_text: str) -> tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    yaml = _load_yaml_module()
    data = yaml.safe_load(preset_text) or {}
    if not isinstance(data, dict):
        raise ValueError("Preset yaml must decode to a mapping")
    nodes = data.get("nodes", [])
    if not isinstance(nodes, list):
        raise ValueError("Preset yaml field 'nodes' must be a list")

    worker_to_cids: Dict[str, Set[str]] = {}
    term_to_cids: Dict[str, Set[str]] = {}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_type = str(node.get("type") or "").strip()
        if node_type != "leaf":
            continue
        cid = str(node.get("cid") or "").strip()
        if not cid:
            continue
        worker_id = str(node.get("worker_id") or "").strip()
        if worker_id:
            worker_to_cids.setdefault(worker_id, set()).add(cid)
        term = cid.split(".")[-1].strip()
        if term:
            term_to_cids.setdefault(term, set()).add(cid)
    return worker_to_cids, term_to_cids


def _load_leaf_nodes_from_preset(preset_text: str) -> List[Dict[str, str]]:
    yaml = _load_yaml_module()
    data = yaml.safe_load(preset_text) or {}
    if not isinstance(data, dict):
        raise ValueError("Preset yaml must decode to a mapping")
    nodes = data.get("nodes", [])
    if not isinstance(nodes, list):
        raise ValueError("Preset yaml field 'nodes' must be a list")

    leaves: List[Dict[str, str]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        if str(node.get("type") or "").strip() != "leaf":
            continue
        cid = str(node.get("cid") or "").strip()
        if not cid:
            continue
        leaves.append(
            {
                "cid": cid,
                "worker_id": str(node.get("worker_id") or "").strip(),
                "description": str(node.get("description") or "").strip(),
            }
        )
    leaves.sort(key=lambda item: item["cid"])
    return leaves


def _resolve_target_cids(skill_name: str, worker_to_cids: Dict[str, Set[str]], term_to_cids: Dict[str, Set[str]]) -> Set[str]:
    target: Set[str] = set()

    direct = worker_to_cids.get(skill_name)
    if direct:
        target.update(direct)

    term_direct = term_to_cids.get(skill_name)
    if term_direct:
        target.update(term_direct)

    lowered = skill_name.lower()
    if not target:
        for worker_id, cids in worker_to_cids.items():
            if worker_id.lower() == lowered:
                target.update(cids)
        for term, cids in term_to_cids.items():
            if term.lower() == lowered:
                target.update(cids)
    return target


def _extract_predicted_cids(response: Any) -> List[str]:
    candidates = getattr(response, "draft_candidates", None)
    if not isinstance(candidates, list):
        return []
    ordered = sorted(
        [item for item in candidates if isinstance(item, dict)],
        key=lambda item: int(item.get("rank") or 10**9),
    )
    outputs: List[str] = []
    for item in ordered:
        resolved = str(item.get("resolved_cid") or "").strip()
        if not resolved:
            continue
        outputs.append(resolved)
    return outputs


def _total_query_count(dataset: List[Dict[str, Any]]) -> int:
    return sum(len(item.get("queries", [])) for item in dataset)


def _shorten(text: str, limit: int = 96) -> str:
    raw = str(text or "").strip().replace("\n", " ")
    if len(raw) <= limit:
        return raw
    return raw[: limit - 3] + "..."


def _render_progress(
    *,
    k: int,
    processed: int,
    total: int,
    hit_queries: int,
    skill_name: str,
    query: str,
    hit: bool,
    predicted_cids: List[str],
    target_cids: Set[str],
    recent_misses: List[Dict[str, str]],
) -> None:
    recall = (hit_queries / processed) if processed else 0.0
    ratio = (processed / total) if total else 0.0
    bar_width = 30
    filled = int(round(ratio * bar_width))
    bar = "#" * filled + "-" * (bar_width - filled)
    status = "HIT" if hit else "MISS"
    lines = [
        f"Batch Evaluating Orchestrator Recall@{k}",
        f"[{bar}] {processed}/{total} ({ratio * 100:5.1f}%)",
        f"Current recall@{k}: {recall:.4f} ({hit_queries}/{processed})",
        "-" * 72,
        f"Skill: {skill_name}",
        f"Query: {_shorten(query, 120)}",
        f"Result: {status}",
        f"Target CIDs: {', '.join(sorted(target_cids)) if target_cids else '(none)'}",
        f"Predicted top-{k}: {', '.join(predicted_cids) if predicted_cids else '(none)'}",
    ]
    if recent_misses:
        lines.append("-" * 72)
        lines.append("Recent Misses:")
        for miss in recent_misses[-3:]:
            lines.append(
                f"- [{miss['skill']}] q={_shorten(miss['query'], 72)} | pred={_shorten(miss['pred'], 72)}"
            )
    payload = "\n".join(lines)
    sys.stdout.write("\x1b[2J\x1b[H" + payload + "\n")
    sys.stdout.flush()


def _render_progress_line(
    *,
    k: int,
    processed: int,
    total: int,
    hit_queries: int,
    skill_name: str,
    hit: bool,
    predicted_cids: List[str],
) -> None:
    recall = (hit_queries / processed) if processed else 0.0
    status = "HIT" if hit else "MISS"
    pred = ", ".join(predicted_cids) if predicted_cids else "(none)"
    print(
        f"[{processed}/{total}] recall@{k}={recall:.4f} | {status} | skill={skill_name} | pred={_shorten(pred, 80)}",
        flush=True,
    )


def _run_query_with_retries(orchestrator: Any, query: str, retries: int, *, top_k: int) -> Tuple[Any | None, int, str | None]:
    attempts_total = max(1, retries + 1)
    last_error: str | None = None
    for attempt in range(1, attempts_total + 1):
        try:
            if hasattr(orchestrator, "retrieve_top_k"):
                candidates = orchestrator.retrieve_top_k(query, top_k=top_k)
                response = _RetrievalOnlyResponse(candidates)
            else:
                orchestrator.reset()
                response = orchestrator([{"role": "user", "content": query}])
            return response, attempt, None
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            LOGGER.warning(
                "query invoke failed (attempt %d/%d): %s",
                attempt,
                attempts_total,
                last_error,
            )
    return None, attempts_total, last_error


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_norm(a: List[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    denom = _l2_norm(a) * _l2_norm(b)
    if denom <= 0:
        return 0.0
    return _dot(a, b) / denom


def _build_leaf_embedding_text(leaf: Dict[str, str]) -> str:
    return build_leaf_embedding_text(
        cid=str(leaf.get("cid") or "").strip(),
        worker_id=str(leaf.get("worker_id") or "").strip(),
        description=str(leaf.get("description") or "").strip(),
    )


def _embed_texts(client: Any, model: str, texts: List[str], batch_size: int) -> List[List[float]]:
    vectors: List[List[float]] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(texts), bs):
        chunk = texts[start : start + bs]
        try:
            response = client.embeddings.create(model=model, input=chunk)
            for item in response.data:
                vectors.append([float(v) for v in item.embedding])
        except Exception as exc:
            message = str(exc).lower()
            if len(chunk) > 1 and ("batch size" in message or "should not be larger than" in message):
                midpoint = max(1, len(chunk) // 2)
                vectors.extend(_embed_texts(client, model, list(chunk[:midpoint]), midpoint))
                vectors.extend(_embed_texts(client, model, list(chunk[midpoint:]), len(chunk) - midpoint))
                continue
            raise
    return vectors


def _embedding_top_k(
    query_vector: List[float],
    leaf_cids: List[str],
    leaf_vectors: List[List[float]],
    k: int,
) -> List[str]:
    pairs: List[Tuple[float, str]] = []
    for cid, vec in zip(leaf_cids, leaf_vectors):
        pairs.append((_cosine_similarity(query_vector, vec), cid))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return [cid for _score, cid in pairs[:k]]


def _safe_slug(value: str) -> str:
    lowered = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(value or "").strip())
    cleaned = "-".join(part for part in lowered.split("-") if part)
    return cleaned or "unknown"


def _select_unique_target_cid(target_cids: List[str] | Set[str]) -> str:
    unique = sorted({str(cid).strip() for cid in target_cids if str(cid).strip()})
    if len(unique) != 1:
        return ""
    return unique[0]


def _build_batch_sft_examples(detail_rows: List[Dict[str, Any]]) -> tuple[List[DraftTrainingExample], Dict[str, int]]:
    examples: List[DraftTrainingExample] = []
    skipped_empty_query = 0
    skipped_ambiguous_target = 0

    for index, row in enumerate(detail_rows, start=1):
        query = str(row.get("query") or "").strip()
        target_cid = _select_unique_target_cid(row.get("target_cids") or [])
        skill_name = str(row.get("skill_name") or "").strip() or "unknown"
        if not query:
            skipped_empty_query += 1
            continue
        if not target_cid:
            skipped_ambiguous_target += 1
            continue
        source = "batch_topk_recall_hit" if bool(row.get("hit")) else "batch_topk_recall_miss"
        examples.append(
            DraftTrainingExample(
                source=source,
                audit_session_id=f"batch_topk::{_safe_slug(skill_name)}",
                turn_llm_call_index=index,
                current_prefix="ROOT",
                user_goal=query,
                latest_observation="",
                output_scope=[],
                runtime_input=f"From User: {query}",
                target_cid=target_cid,
            )
        )

    return examples, {
        "generated_examples": len(examples),
        "skipped_empty_query": skipped_empty_query,
        "skipped_ambiguous_target": skipped_ambiguous_target,
    }


def _export_sft_dataset(
    *,
    detail_rows: List[Dict[str, Any]],
    output_dir: Path,
    system_prompt: str,
    train_ratio: float,
    seed: int,
) -> Dict[str, Any]:
    examples, build_stats = _build_batch_sft_examples(detail_rows)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_jsonl = output_dir / "draft_all.jsonl"
    train_jsonl = output_dir / "draft_train.jsonl"
    val_jsonl = output_dir / "draft_val.jsonl"
    train_sft_jsonl = output_dir / "draft_train.sft.jsonl"
    val_sft_jsonl = output_dir / "draft_val.sft.jsonl"
    stats_json = output_dir / "draft_stats.json"
    system_prompt_path = output_dir / "draft_system_prompt.txt"

    save_examples_jsonl(examples, all_jsonl)
    train_examples, val_examples = split_examples_by_session(
        examples,
        train_ratio=train_ratio,
        seed=seed,
    )
    save_examples_jsonl(train_examples, train_jsonl)
    save_examples_jsonl(val_examples, val_jsonl)
    save_sft_examples_jsonl(
        to_runtime_input_sft_examples(train_examples, system_prompt=system_prompt),
        train_sft_jsonl,
    )
    save_sft_examples_jsonl(
        to_runtime_input_sft_examples(val_examples, system_prompt=system_prompt),
        val_sft_jsonl,
    )
    system_prompt_path.write_text(str(system_prompt or "").strip(), encoding="utf-8")

    stats = {
        "all": summarize_examples(examples),
        "train": summarize_examples(train_examples),
        "val": summarize_examples(val_examples),
        "train_ratio": train_ratio,
        "seed": seed,
        "system_prompt_path": str(system_prompt_path),
        "raw_examples_path": str(all_jsonl),
        "train_examples_path": str(train_jsonl),
        "val_examples_path": str(val_jsonl),
        "train_sft_path": str(train_sft_jsonl),
        "val_sft_path": str(val_sft_jsonl),
        **build_stats,
    }
    stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    default_input_path = Path("data/raw_data.json")
    default_preset_path = Path(DEMO_INDEX_DIR) / "tree_index.yaml"
    parser = argparse.ArgumentParser(description="Batch-call orchestrator and compute recall@k from draft top-k results")
    parser.add_argument("--input", default=str(default_input_path), help="Path to input json file")
    parser.add_argument(
        "--preset",
        default=str(default_preset_path if default_preset_path.exists() else TREE_BUILDER_PRESET_PATH),
        help="Path to offline-built tree_index.yaml",
    )
    parser.add_argument(
        "--output",
        default="orchestrator/output/batch_topk_recall_report.json",
        help="Path to output report json",
    )
    parser.add_argument(
        "--progress-mode",
        choices=["auto", "tui", "line", "off"],
        default="auto",
        help="Progress display mode: auto(tty->tui, non-tty->line), tui, line, off",
    )
    parser.add_argument(
        "--log-file",
        default="orchestrator/output/batch_topk_recall.log",
        help="Path to log file (set empty string to disable file logging)",
    )
    parser.add_argument(
        "--query-retries",
        type=int,
        default=2,
        help="Retry count for each query when orchestrator invocation fails; exhausted retries count as miss",
    )
    parser.add_argument(
        "--embedding-baseline",
        action="store_true",
        help="Also compute embedding retrieval baseline recall@k",
    )
    parser.add_argument(
        "--embedding-model",
        default=BENCHMARK_EMBEDDING_MODEL,
        help="Embedding model name used for baseline",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=64,
        help="Batch size used for embedding leaf corpus",
    )
    parser.add_argument(
        "--sft-output-dir",
        default="training/output/batch_topk_recall",
        help="Directory to export drafter SFT data after evaluation; set empty string to disable",
    )
    parser.add_argument(
        "--sft-train-ratio",
        type=float,
        default=0.9,
        help="Train split ratio for exported drafter SFT data",
    )
    parser.add_argument(
        "--sft-seed",
        type=int,
        default=17,
        help="Random seed for exported drafter SFT train/val split",
    )
    args = parser.parse_args()

    _setup_logger(args.log_file)

    input_path = Path(args.input).expanduser().resolve()
    preset_path = Path(args.preset).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    sft_output_dir = Path(str(args.sft_output_dir).strip()).expanduser().resolve() if str(args.sft_output_dir).strip() else None
    LOGGER.info("start batch_topk_recall input=%s preset=%s output=%s progress_mode=%s", input_path, preset_path, output_path, args.progress_mode)
    print("batch_topk_recall started", flush=True)

    dataset = _load_dataset(input_path)
    preset_text = preset_path.read_text(encoding="utf-8")
    worker_to_cids, term_to_cids = _load_leaf_index_from_preset(preset_text)

    k = max(1, int(DEMO_FINDER_TOP_K))
    total_queries_expected = _total_query_count(dataset)
    total_queries = 0
    hit_queries = 0
    detail_rows: List[Dict[str, Any]] = []
    recent_misses: List[Dict[str, str]] = []
    baseline_enabled = bool(args.embedding_baseline)
    baseline_model = str(args.embedding_model or "").strip()
    baseline_hit_queries = 0
    baseline_leaf_cids: List[str] = []
    baseline_leaf_vectors: List[List[float]] = []
    baseline_client: Any | None = None
    baseline_details: List[Dict[str, Any]] = []

    if baseline_enabled:
        if OpenAI is None:
            raise RuntimeError("openai package is required for --embedding-baseline")
        if not baseline_model:
            raise ValueError("--embedding-model is required when --embedding-baseline is enabled")
        if not EMBEDDING_API_KEY:
            raise RuntimeError("EMBEDDING_API_KEY is required for embedding baseline")
        baseline_client = OpenAI(base_url=EMBEDDING_API_BASE_URL, api_key=EMBEDDING_API_KEY)
        leaf_nodes = _load_leaf_nodes_from_preset(preset_text)
        baseline_leaf_cids = [item["cid"] for item in leaf_nodes]
        leaf_texts = [_build_leaf_embedding_text(item) for item in leaf_nodes]
        baseline_leaf_vectors = _embed_texts(
            baseline_client,
            baseline_model,
            leaf_texts,
            batch_size=max(1, int(args.embedding_batch_size)),
        )
        LOGGER.info(
            "embedding baseline initialized model=%s leaf_count=%d",
            baseline_model,
            len(baseline_leaf_cids),
        )
    orchestrator, _node_runtime, _cid_tree = build_demo_runtime(
        logger=LOGGER,
        preset=preset_text,
    )
    prompt_map = dict(orchestrator.debug_system_prompts())
    draft_system_prompt = str(prompt_map.get("retriever_system") or "").strip()

    for item in dataset:
        skill_name = str(item["name"])
        target_cids = _resolve_target_cids(skill_name, worker_to_cids, term_to_cids)
        if not target_cids:
            LOGGER.warning("No leaf cid found for skill name '%s' from preset", skill_name)

        for query in item["queries"]:
            total_queries += 1
            response, attempts_used, invoke_error = _run_query_with_retries(
                orchestrator=orchestrator,
                query=query,
                retries=max(0, int(args.query_retries)),
                top_k=k,
            )
            predicted_cids = _extract_predicted_cids(response)[:k] if response is not None else []
            hit = bool(set(predicted_cids) & target_cids)
            baseline_predicted_cids: List[str] = []
            baseline_hit = False
            baseline_error: str | None = None
            if baseline_enabled and baseline_client is not None:
                try:
                    query_vec = _embed_texts(
                        baseline_client,
                        baseline_model,
                        [query],
                        batch_size=1,
                    )[0]
                    baseline_predicted_cids = _embedding_top_k(
                        query_vec,
                        baseline_leaf_cids,
                        baseline_leaf_vectors,
                        k,
                    )
                    baseline_hit = bool(set(baseline_predicted_cids) & target_cids)
                    if baseline_hit:
                        baseline_hit_queries += 1
                except Exception as exc:  # noqa: BLE001
                    baseline_error = f"{type(exc).__name__}: {exc}"
                    LOGGER.warning("embedding baseline failed for query #%d: %s", total_queries, baseline_error)
            if hit:
                hit_queries += 1
            else:
                recent_misses.append(
                    {
                        "skill": skill_name,
                        "query": query,
                        "pred": ", ".join(predicted_cids) if predicted_cids else "(none)",
                    }
                )
                if len(recent_misses) > 20:
                    recent_misses = recent_misses[-20:]

            detail_rows.append(
                {
                    "skill_name": skill_name,
                    "query": query,
                    "target_cids": sorted(target_cids),
                    "predicted_cids_top_k": predicted_cids,
                    "hit": hit,
                    "invoke_attempts": attempts_used,
                    "invoke_error": invoke_error,
                    "embedding_baseline_predicted_cids_top_k": baseline_predicted_cids,
                    "embedding_baseline_hit": baseline_hit,
                    "embedding_baseline_error": baseline_error,
                }
            )
            if baseline_enabled:
                baseline_details.append(
                    {
                        "skill_name": skill_name,
                        "query": query,
                        "target_cids": sorted(target_cids),
                        "predicted_cids_top_k": baseline_predicted_cids,
                        "hit": baseline_hit,
                        "error": baseline_error,
                    }
                )
            running_recall = (hit_queries / total_queries) if total_queries else 0.0
            baseline_running_recall = (baseline_hit_queries / total_queries) if total_queries else 0.0
            if baseline_enabled:
                LOGGER.info(
                    "[query %d/%d] hit=%s recall@%d=%.6f baseline@%d=%.6f skill=%s query=%s target=%s pred=%s baseline_pred=%s attempts=%d error=%s",
                    total_queries,
                    total_queries_expected,
                    hit,
                    k,
                    running_recall,
                    k,
                    baseline_running_recall,
                    skill_name,
                    query,
                    sorted(target_cids),
                    predicted_cids,
                    baseline_predicted_cids,
                    attempts_used,
                    invoke_error or "",
                )
            else:
                LOGGER.info(
                    "[query %d/%d] hit=%s recall@%d=%.6f skill=%s query=%s target=%s pred=%s attempts=%d error=%s",
                    total_queries,
                    total_queries_expected,
                    hit,
                    k,
                    running_recall,
                    skill_name,
                    query,
                    sorted(target_cids),
                    predicted_cids,
                    attempts_used,
                    invoke_error or "",
                )
            mode = str(args.progress_mode or "auto")
            if mode == "auto":
                mode = "line"
            if mode == "tui":
                _render_progress(
                    k=k,
                    processed=total_queries,
                    total=total_queries_expected,
                    hit_queries=hit_queries,
                    skill_name=skill_name,
                    query=query,
                    hit=hit,
                    predicted_cids=predicted_cids,
                    target_cids=target_cids,
                    recent_misses=recent_misses,
                )
            elif mode == "line":
                _render_progress_line(
                    k=k,
                    processed=total_queries,
                    total=total_queries_expected,
                    hit_queries=hit_queries,
                    skill_name=skill_name,
                    hit=hit,
                    predicted_cids=predicted_cids,
                )
                if baseline_enabled:
                    print(
                        f"           baseline recall@{k}={(baseline_hit_queries / total_queries):.4f} | pred={_shorten(', '.join(baseline_predicted_cids) if baseline_predicted_cids else '(none)', 80)}",
                        flush=True,
                    )

    recall = (hit_queries / total_queries) if total_queries else 0.0
    baseline_recall = (baseline_hit_queries / total_queries) if total_queries else 0.0
    report = {
        "k": k,
        "total_queries": total_queries,
        "hit_queries": hit_queries,
        "recall_at_k": recall,
        "embedding_baseline": {
            "enabled": baseline_enabled,
            "model": baseline_model if baseline_enabled else "",
            "hit_queries": baseline_hit_queries if baseline_enabled else 0,
            "recall_at_k": baseline_recall if baseline_enabled else 0.0,
            "details": baseline_details if baseline_enabled else [],
        },
        "input_path": str(input_path),
        "preset_path": str(preset_path),
        "details": detail_rows,
    }

    if sft_output_dir is not None:
        sft_stats = _export_sft_dataset(
            detail_rows=detail_rows,
            output_dir=sft_output_dir,
            system_prompt=draft_system_prompt,
            train_ratio=float(args.sft_train_ratio),
            seed=int(args.sft_seed),
        )
        report["sft_export"] = {
            "enabled": True,
            "output_dir": str(sft_output_dir),
            "stats": sft_stats,
        }
        LOGGER.info(
            "sft dataset exported output_dir=%s train_examples=%d val_examples=%d skipped_ambiguous=%d",
            sft_output_dir,
            int(sft_stats.get("train", {}).get("example_count", 0)),
            int(sft_stats.get("val", {}).get("example_count", 0)),
            int(sft_stats.get("skipped_ambiguous_target", 0)),
        )
    else:
        report["sft_export"] = {"enabled": False}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("recall@%d = %.6f (%d/%d)", k, recall, hit_queries, total_queries)
    if baseline_enabled:
        LOGGER.info(
            "embedding baseline recall@%d = %.6f (%d/%d) model=%s",
            k,
            baseline_recall,
            baseline_hit_queries,
            total_queries,
            baseline_model,
        )
    LOGGER.info("report saved to %s", output_path)


if __name__ == "__main__":
    main()
