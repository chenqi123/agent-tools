from __future__ import annotations

import argparse
import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from time import perf_counter, strftime
from typing import Any, Iterator
from uuid import uuid4

from builder.embedding_index import EmbeddingIndex, IndexedEmbeddingRecord, load_embedding_index
from config import AD_NODES_YAML, DEFAULT_NODES_YAML, DEMO_INDEX_DIR, DEMO_WEB_HOST, DEMO_WEB_PORT
from finder import HybridFinder, HybridFinderConfig
from .llm_trace import DemoLLMTracePrinter
from .runtime import build_demo_runtime, runtime_signature
from orchestrator.orchestrator import Orchestrator, OrchestratorStatus
from orchestrator.retrieval import CIDTreeTopKRetriever, RetrieverConfig


LOGGER = logging.getLogger("web_demo")
WEB_ROOT = Path(__file__).resolve().parent / "web"
INDEX_DIR = Path(DEMO_INDEX_DIR).resolve()
TREE_BUILDER_SKILLS_DIR = Path(__file__).resolve().parents[1] / "builder" / "tree_builder" / "demo" / "skills"
DEMO_TOP_K = 10


def _normalize_item_type(value: str | None) -> str:
    normalized = str(value or "skill").strip().lower()
    if normalized not in {"skill", "plugin"}:
        return "skill"
    return normalized


def _typed_index_dir(item_type: str) -> Path:
    return INDEX_DIR / f"{_normalize_item_type(item_type)}s"


def _tree_builder_paths(item_type: str) -> tuple[Path, Path, Path]:
    typed_dir = _typed_index_dir(item_type)
    return (
        typed_dir / "tree_index.yaml",
        typed_dir / "demo_result.json",
        typed_dir / "embedding_index.json",
    )


def _load_yaml_module() -> Any:
    return import_module("yaml")


def _preset_text(name: str, *, item_type: str = "skill") -> str:
    if name == "ad":
        return AD_NODES_YAML
    if name == "tree_builder":
        preset_path, _, _ = _tree_builder_paths(item_type)
        if not preset_path.exists():
            legacy_path = INDEX_DIR / "tree_index.yaml"
            if legacy_path.exists():
                return legacy_path.read_text(encoding="utf-8")
            raise FileNotFoundError(f"tree_builder preset not found: {preset_path}")
        return preset_path.read_text(encoding="utf-8")
    return DEFAULT_NODES_YAML


def _preset_payload(name: str, *, item_type: str = "skill") -> dict[str, Any]:
    yaml = _load_yaml_module()
    payload = yaml.safe_load(_preset_text(name, item_type=item_type)) or {}
    if not isinstance(payload, dict):
        return {"routing_policy": [], "nodes": []}
    policy = payload.get("routing_policy", [])
    nodes = payload.get("nodes", [])
    if name == "tree_builder" and isinstance(nodes, list):
        try:
            _, result_path, _ = _tree_builder_paths(item_type)
            result_payload = json.loads(result_path.read_text(encoding="utf-8"))
            node_cards = result_payload.get("node_cards", []) or []
            node_card_by_cid = {str(item.get("cid", "")): item for item in node_cards if item.get("cid")}
            enriched_nodes = []
            for node in nodes:
                if not isinstance(node, dict):
                    enriched_nodes.append(node)
                    continue
                cid = str(node.get("cid", "")).strip()
                node_card = node_card_by_cid.get(cid, {})
                merged = dict(node)
                if node_card.get("source_type") and not merged.get("source_type"):
                    merged["source_type"] = node_card.get("source_type")
                if merged.get("source_type") == "claude_skill" and node_card.get("skill_md") and not merged.get("skill_md"):
                    merged["skill_md"] = node_card.get("skill_md")
                if str(merged.get("type", "")) == "leaf" and not merged.get("skill_md"):
                    worker_id = str(merged.get("worker_id", "")).strip()
                    if worker_id:
                        skill_md = _load_skill_md_for_worker(worker_id)
                        if skill_md:
                            merged["skill_md"] = skill_md
                enriched_nodes.append(merged)
            nodes = enriched_nodes
        except Exception:
            pass
    return {
        "preset": name,
        "routing_policy": policy if isinstance(policy, list) else [str(policy)],
        "nodes": nodes if isinstance(nodes, list) else [],
    }


def _load_skill_md_for_worker(worker_id: str) -> str:
    worker = str(worker_id or "").strip()
    if not worker:
        return ""
    skill_dir = TREE_BUILDER_SKILLS_DIR / worker
    for filename in ("SKILL.md", "skill.md", "Skill.md"):
        path = skill_dir / filename
        if path.exists():
            try:
                return path.read_text(encoding="utf-8")
            except Exception:
                return ""
    return ""


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[tuple[str, str, str], tuple[str, tuple[Any, ...], Orchestrator, Any, list[str]]] = {}

    def get(self, session_id: str, preset: str, item_type: str = "skill") -> tuple[Orchestrator, Any]:
        normalized_type = _normalize_item_type(item_type)
        key = (session_id, preset, normalized_type)
        preset_text = _preset_text(preset, item_type=normalized_type)
        signature = runtime_signature()
        existing = self._sessions.get(key)
        if existing is not None and existing[0] == preset_text and existing[1] == signature:
            return existing[2], existing[3]
        trace_logs: list[str] = []
        trace_printer = DemoLLMTracePrinter(lambda text: trace_logs.append(text))
        orchestrator, node_runtime, _ = build_demo_runtime(
            logger=LOGGER,
            trace_printer=trace_printer,
            preset=preset_text,
        )
        self._sessions[key] = (preset_text, signature, orchestrator, node_runtime, trace_logs)
        return orchestrator, node_runtime

    def reset(self, session_id: str, preset: str, item_type: str = "skill") -> None:
        orchestrator, _ = self.get(session_id, preset, item_type=item_type)
        orchestrator.reset()

    def drain_trace_logs(self, session_id: str, preset: str, item_type: str = "skill") -> list[str]:
        normalized_type = _normalize_item_type(item_type)
        existing = self._sessions.get((session_id, preset, normalized_type))
        if existing is None:
            return []
        logs = list(existing[4])
        existing[4].clear()
        return logs


SESSIONS = SessionStore()


def _now() -> str:
    return strftime("%H:%M:%S")


def _classify_trace_log(text: str) -> tuple[str, str]:
    stripped = (text or "").strip()
    if "Static LLM System Prompts" in stripped:
        return "llm_system", "Static System Prompts"
    if "LLM Request #" in stripped:
        first = next((line.strip() for line in stripped.splitlines() if line.strip().startswith("LLM Request #")), "LLM Request")
        return "llm_request", first
    if "Embedding Request #" in stripped:
        first = next((line.strip() for line in stripped.splitlines() if line.strip().startswith("Embedding Request #")), "Embedding Request")
        return "embedding_request", first
    if stripped.startswith("LLM Response"):
        return "llm_response", "LLM Response"
    if stripped.startswith("Embedding Response"):
        return "embedding_response", "Embedding Response"
    return "runtime", "Runtime Log"


def _conversation_snapshot(orchestrator: Orchestrator) -> list[dict[str, Any]]:
    return list(orchestrator._engine._conversation.snapshot())  # type: ignore[attr-defined]


def _drain_debug_events(orchestrator: Orchestrator) -> list[dict[str, Any]]:
    engine = getattr(orchestrator, "_engine", None)
    if engine is None:
        return []
    drain = getattr(engine, "drain_debug_events", None)
    if not callable(drain):
        return []
    return list(drain())


def _normalize_algorithm(value: str | None) -> str:
    normalized = str(value or "auto").strip().lower()
    if normalized == "auto":
        return "auto"
    if normalized == "bm25":
        return "bm25"
    if normalized in {"orchestrator", "finder", "progressive"}:
        return "progressive"
    if normalized == "embedding":
        return "embedding"
    if normalized == "hybrid":
        return "hybrid"
    return "auto"


def _truncate_debug_text(value: object, limit: int = 120) -> str:
    text = str(value or "").replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _debug_event_to_log(event: dict[str, Any]) -> dict[str, Any] | None:
    event_type = str(event.get("type") or "").strip()
    if not event_type:
        return None
    if event_type == "progressive_action":
        phase = str(event.get("phase") or "").strip()
        if phase == "disclose_candidates":
            return {
                "type": "log",
                "level": "info",
                "kind": "system_action",
                "title": "披露候选集",
                "message": (
                    f"候选数={int(event.get('choice_count') or 0)} · "
                    f"top_k={int(event.get('top_k') or 0)} · "
                    f"batch_size={int(event.get('batch_size') or 0)} · "
                    f"trie={'on' if bool(event.get('trie_constrained_decoding_enabled')) else 'off'}"
                ),
            }
        if phase == "selection_complete":
            selected_payload = str(event.get("selected_payload") or "").strip() or "-"
            return {
                "type": "log",
                "level": "info",
                "kind": "system_action",
                "title": "候选收敛完成",
                "message": (
                    f"有效候选={int(event.get('valid_candidate_count') or 0)} / "
                    f"已解析={int(event.get('candidate_count') or 0)} · "
                    f"selected={selected_payload} · "
                    f"rank={int(event.get('selected_rank') or -1)}"
                ),
            }
    if event_type == "retriever_iteration":
        outputs = list(event.get("outputs") or [])
        new_valid_payloads = list(event.get("new_valid_payloads") or [])
        excluded_choice_ids = list(event.get("excluded_choice_ids") or [])
        summary_parts = [
            f"request_k={int(event.get('request_k') or 0)}",
            f"remaining={int(event.get('remaining') or 0)}",
            f"新增有效={len(new_valid_payloads)}",
            f"已排除={len(excluded_choice_ids)}",
            f"status={str(event.get('status') or '-')}",
        ]
        if outputs:
            summary_parts.append("输出=" + ", ".join(_truncate_debug_text(item, 36) for item in outputs[:5]))
        if new_valid_payloads:
            summary_parts.append("命中=" + ", ".join(_truncate_debug_text(item, 48) for item in new_valid_payloads[:3]))
        return {
            "type": "log",
            "level": "info",
            "kind": "system_action",
            "title": f"第 {int(event.get('round') or 0)} 轮筛选",
            "message": " · ".join(summary_parts),
        }
    if event_type == "retriever_io":
        phase = str(event.get("phase") or "").strip()
        if phase == "request":
            extra_body = event.get("extra_body") if isinstance(event.get("extra_body"), dict) else {}
            vllm_args = extra_body.get("vllm_xargs") if isinstance(extra_body, dict) else {}
            detail_parts = [
                f"stage={str(event.get('stage') or '-')}",
                f"max_tokens={int(event.get('max_tokens') or 0)}",
            ]
            if isinstance(vllm_args, dict) and vllm_args:
                detail_parts.append(f"constraint_top_k={int(vllm_args.get('top_k') or 0)}")
                excluded_json = str(vllm_args.get("excluded_leaf_ids_json") or "[]")
                try:
                    excluded_count = len(json.loads(excluded_json))
                except Exception:
                    excluded_count = 0
                detail_parts.append(f"constraint_excluded={excluded_count}")
            return {
                "type": "log",
                "level": "info",
                "kind": "system_action",
                "title": "调用 LLM 执行筛选",
                "message": " · ".join(detail_parts),
            }
        if phase == "response":
            outputs = list(event.get("outputs") or [])
            output_text = _truncate_debug_text(outputs[0], 120) if outputs else "(empty)"
            return {
                "type": "log",
                "level": "info",
                "kind": "system_action",
                "title": "LLM 返回筛选结果",
                "message": output_text,
            }
    return None


def _node_kind(orchestrator: Orchestrator, cid: str | None) -> str:
    if not cid:
        return "unknown"
    spec = orchestrator.cid_tree.get(cid)
    if spec is None:
        return "unknown"
    return spec.node_type.value


def _serialize_step_event(orchestrator: Orchestrator, item: dict[str, Any], *, elapsed_ms: float | None = None) -> dict[str, Any] | None:
    role = str(item.get("role") or "")
    kind = str(item.get("kind") or "")
    cid = str(item.get("cid") or "").strip() or None

    if role == "Node" and kind == "branch_disclosure" and cid:
        spec = orchestrator.cid_tree.get(cid)
        return {
            "type": "orchestrator_step",
            "phase": "branch_disclosure",
            "status": OrchestratorStatus.PLANNING.name,
            "cid": cid,
            "node_kind": _node_kind(orchestrator, cid),
            "worker_id": spec.worker_id if spec is not None else None,
            "title": cid,
            "subtitle": "Branch Disclosure",
            "elapsed_ms": elapsed_ms,
            "body": str(item.get("message") or ""),
            "disclosure": str(item.get("message") or ""),
        }

    if role == "Orchestrator" and kind == "dispatch" and cid:
        spec = orchestrator.cid_tree.get(cid)
        return {
            "type": "orchestrator_step",
            "phase": "dispatch",
            "status": OrchestratorStatus.EXECUTING.name if spec and spec.worker_id else OrchestratorStatus.PLANNING.name,
            "cid": cid,
            "node_kind": _node_kind(orchestrator, cid),
            "worker_id": str(item.get("next_speaker") or "") or (spec.worker_id if spec is not None else None),
            "title": cid,
            "subtitle": str(item.get("next_speaker") or "") or "Orchestrator",
            "elapsed_ms": elapsed_ms,
            "body": str(item.get("message") or ""),
            "disclosure": "",
        }

    if role == "Orchestrator" and kind == "invalid_attempt":
        return {
            "type": "log",
            "level": "warning",
            "message": f"[{_now()}] invalid attempt\n{str(item.get('message') or '')}",
        }

    if role == "Node" and kind == "system_notice":
        return {
            "type": "log",
            "level": "warning",
            "message": f"[{_now()}] system notice from {cid or 'system'}\n{str(item.get('message') or '')}",
        }
    return None


def run_turn(message: str, orchestrator: Orchestrator, node_runtime: Any) -> dict[str, Any]:
    final_event: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    for event in iter_turn_events(message, orchestrator, node_runtime):
        events.append(event)
        if event.get("type") == "final":
            final_event = event
    if final_event is None:
        raise RuntimeError("No final event produced")
    return {
        "final_status": final_event["final_status"],
        "final_speaker": final_event["final_speaker"],
        "final_message": final_event["final_message"],
        "steps": [event for event in events if event.get("type") in {"orchestrator_step", "worker"}],
    }


def _build_demo_retriever(orchestrator: Orchestrator, *, method: str, item_type: str = "skill") -> CIDTreeTopKRetriever:
    engine = getattr(orchestrator, "_engine", None)
    if engine is None:
        raise RuntimeError("Finder mode is unavailable because the orchestrator engine is missing")
    cache = getattr(engine, "_demo_retriever_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(engine, "_demo_retriever_cache", cache)
    normalized_method = _normalize_algorithm(method)
    cached = cache.get(normalized_method)
    if isinstance(cached, CIDTreeTopKRetriever):
        cached.refresh_system_prompt(str(getattr(engine, "_retriever_system", "") or ""))
        return cached

    config = getattr(engine, "_config", None)
    llm = getattr(engine, "_draft_llm", None) or getattr(engine, "_llm", None)
    if llm is None:
        raise RuntimeError("Finder mode is unavailable because no LLM client is configured")
    embedding_ranker = getattr(engine, "_embedding_ranker", None)
    embedding_index: EmbeddingIndex | None = None
    if normalized_method in {"auto", "embedding", "hybrid"}:
        try:
            embedding_index = _ensure_embedding_index(orchestrator, item_type=item_type)
        except Exception:
            embedding_index = None
    retriever = CIDTreeTopKRetriever(
        llm=llm,
        node_runtime=getattr(engine, "_node_runtime"),
        system_prompt=str(getattr(engine, "_retriever_system", "") or ""),
        config=RetrieverConfig(
            method=normalized_method,
            top_k=max(1, int(getattr(config, "retriever_top_k", DEMO_TOP_K) or DEMO_TOP_K)),
            batch_size=max(1, int(getattr(config, "retriever_batch_size", 1) or 1)),
            max_tokens=max(1, int(getattr(config, "retriever_max_tokens", 48) or 48)),
            trie_constrained_decoding_enabled=bool(getattr(config, "retriever_trie_constrained_decoding_enabled", False)),
            trie_constraint_allow_user_nodes=bool(getattr(config, "retriever_trie_constraint_allow_user_nodes", True)),
            trie_constraint_max_candidates=max(1, int(getattr(config, "retriever_trie_constraint_max_candidates", 512) or 512)),
            trie_constraint_fallback_cid=str(getattr(config, "retriever_trie_constraint_fallback_cid", "User.Chat") or "User.Chat"),
        ),
        embedding_client=getattr(embedding_ranker, "_embedding_client", None),
        embedding_index=embedding_index,
        debug_event_hook=getattr(engine, "_record_debug_event", None),
        prefix_audit_hook=getattr(engine, "_write_prefix_audit", None),
        before_llm_call_hook=getattr(engine, "_reserve_llm_call", None),
    )
    cache[normalized_method] = retriever
    return retriever


def _finder_candidates(orchestrator: Orchestrator, message: str, *, method: str, item_type: str = "skill") -> tuple[list[dict[str, Any]], float]:
    engine = getattr(orchestrator, "_engine", None)
    if engine is None:
        return [], 0.0
    config = getattr(engine, "_config", None)
    model = str(getattr(config, "retriever_model", "") or "").strip() or str(getattr(config, "routing_model", "") or "").strip()
    top_k = max(1, int(getattr(config, "retriever_top_k", DEMO_TOP_K) or DEMO_TOP_K))
    started = perf_counter()
    result = _build_demo_retriever(orchestrator, method=method, item_type=item_type).retrieve_top_k(
        model=model,
        query=message,
        top_k=top_k,
    )
    elapsed_ms = float(getattr(result, "elapsed_ms", 0.0) or round((perf_counter() - started) * 1000, 2))
    candidates = [
        {
            "rank": int(item.get("rank") or 0),
            "raw_output": str(item.get("raw_output") or "-"),
            "resolved_cid": str(item.get("resolved_cid") or ""),
            "valid": bool(item.get("valid")),
            "selected": bool(item.get("selected")),
            "score": item.get("score"),
            "source": str(item.get("source") or _normalize_algorithm(method)),
        }
        for item in list(getattr(result, "candidate_records", []) or [])
    ]
    return candidates, elapsed_ms


def _build_candidate_lines(candidates: list[dict[str, Any]], *, include_scores: bool = False) -> list[str]:
    lines: list[str] = []
    for item in candidates:
        rank = int(item.get("rank") or 0)
        raw_output = str(item.get("raw_output") or "-")
        resolved_cid = str(item.get("resolved_cid") or "-")
        status = "selected" if item.get("selected") else ("ok" if item.get("valid") else "invalid")
        score = item.get("score")
        if include_scores and score is not None:
            try:
                lines.append(f"{rank}. {raw_output} -> {resolved_cid} ({status}, score={float(score):.4f})")
            except Exception:
                lines.append(f"{rank}. {raw_output} -> {resolved_cid} ({status}, score={score})")
        else:
            lines.append(f"{rank}. {raw_output} -> {resolved_cid} ({status})")
    return lines


def _build_topk_final_message(
    candidates: list[dict[str, Any]],
    *,
    include_scores: bool = False,
    empty_message: str = "(no candidates)",
) -> str:
    if not candidates:
        return empty_message
    return "\n".join(_build_candidate_lines(candidates, include_scores=include_scores))


def _ensure_embedding_index(orchestrator: Orchestrator, *, item_type: str = "skill") -> EmbeddingIndex:
    engine = getattr(orchestrator, "_engine", None)
    if engine is None:
        raise RuntimeError("Embedding mode is unavailable because the orchestrator engine is missing")
    cached = getattr(engine, "_demo_embedding_index", None)
    if isinstance(cached, EmbeddingIndex):
        return cached

    _, _, embedding_path = _tree_builder_paths(item_type)
    if embedding_path.exists():
        index = load_embedding_index(embedding_path)
        setattr(engine, "_demo_embedding_index", index)
        return index

    embedding_ranker = getattr(engine, "_embedding_ranker", None)
    if embedding_ranker is None:
        raise RuntimeError("Embedding mode is unavailable because no embedding model is configured")

    records = list(getattr(embedding_ranker, "_records", ()) or ())
    if not records:
        index = EmbeddingIndex(model_name="", dimensions=0, records=(), metadata={"source": "demo"})
        setattr(engine, "_demo_embedding_index", index)
        return index

    vectors = getattr(embedding_ranker, "_vectors", None)
    if vectors is None:
        embedding_client = getattr(embedding_ranker, "_embedding_client", None)
        if embedding_client is None:
            raise RuntimeError("Embedding mode is unavailable because no embedding client is configured")
        texts = [str(record.text or "") for record in records]
        batch_size = max(1, int(getattr(embedding_ranker, "_batch_size", 64) or 64))
        vectors = embedding_client.embed_texts(texts, batch_size=batch_size)
        setattr(embedding_ranker, "_vectors", vectors)

    indexed_records = [
        IndexedEmbeddingRecord(
            choice_id=str(record.worker_id or record.cid),
            payload=str(record.cid),
            text=str(record.text or ""),
            vector=tuple(float(value) for value in vector),
            description=str(record.description or ""),
            metadata={
                "cid": str(record.cid),
                "worker_id": str(record.worker_id),
                "name": str(record.name),
                "keywords": list(record.keywords or ()),
            },
        )
        for record, vector in zip(records, vectors)
    ]
    dimensions = len(indexed_records[0].vector) if indexed_records else 0
    embedding_client = getattr(embedding_ranker, "_embedding_client", None)
    model_name = str(getattr(embedding_client, "model", "") or "")
    index = EmbeddingIndex(
        model_name=model_name,
        dimensions=dimensions,
        records=tuple(indexed_records),
        metadata={"source": "demo_embedding_ranker"},
    )
    setattr(engine, "_demo_embedding_index", index)
    return index


def _hybrid_candidates(orchestrator: Orchestrator, message: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    engine = getattr(orchestrator, "_engine", None)
    if engine is None:
        return [], [], 0.0
    embedding_ranker = getattr(engine, "_embedding_ranker", None)
    if embedding_ranker is None:
        raise RuntimeError("Hybrid mode is unavailable because no embedding model is configured")
    llm = getattr(engine, "_draft_llm", None) or getattr(engine, "_llm", None)
    if llm is None:
        raise RuntimeError("Hybrid mode is unavailable because no draft model is configured")

    config = getattr(engine, "_config", None)
    fine_top_k = max(1, int(getattr(config, "retriever_top_k", DEMO_TOP_K) or DEMO_TOP_K))
    coarse_top_k = max(fine_top_k, fine_top_k * 5)
    model = str(getattr(config, "retriever_model", "") or "").strip() or str(getattr(config, "routing_model", "") or "").strip()
    if not model:
        raise RuntimeError("Hybrid mode is unavailable because no retrieval model is configured")

    hybrid = HybridFinder(
        llm=llm,
        embedding_client=getattr(embedding_ranker, "_embedding_client"),
        index=_ensure_embedding_index(orchestrator),
        config=HybridFinderConfig(coarse_top_k=coarse_top_k, fine_top_k=fine_top_k),
        debug_event_hook=getattr(engine, "_record_debug_event", None),
        prefix_audit_hook=getattr(engine, "_write_prefix_audit", None),
        before_llm_call_hook=getattr(engine, "_reserve_llm_call", None),
    )
    result = hybrid.retrieve_top_k(
        model=model,
        query=message,
        top_k=fine_top_k,
        coarse_top_k=coarse_top_k,
    )

    coarse_candidates = [
        {
            "rank": int(item.rank),
            "raw_output": item.choice_id,
            "resolved_cid": item.payload,
            "valid": True,
            "selected": False,
            "score": float(item.score),
            "source": "hybrid_coarse",
        }
        for item in result.coarse_hits
    ]
    bm25_candidates = [
        {
            "rank": int(item.rank),
            "raw_output": item.choice_id,
            "resolved_cid": item.payload,
            "valid": True,
            "selected": False,
            "score": float(item.score),
            "source": "hybrid_bm25",
        }
        for item in result.bm25_hits
    ]
    embedding_candidates = [
        {
            "rank": int(item.rank),
            "raw_output": item.choice_id,
            "resolved_cid": item.payload,
            "valid": True,
            "selected": False,
            "score": float(item.score),
            "source": "hybrid_embedding",
        }
        for item in result.embedding_hits
    ]
    expanded_candidates = [
        {
            "rank": int(item.rank),
            "raw_output": item.choice_id,
            "resolved_cid": item.payload,
            "valid": True,
            "selected": False,
            "score": float(item.score),
            "source": "hybrid_expanded_bm25",
        }
        for item in result.expanded_bm25_hits
    ]
    fine_candidates: list[dict[str, Any]] = []
    for item in result.fine_result.candidate_records:
        fine_candidates.append(
            {
                "rank": int(item.get("rank") or 0),
                "raw_output": str(item.get("raw_output") or "-"),
                "resolved_cid": str(item.get("resolved_payload") or ""),
                "valid": bool(item.get("valid")),
                "selected": bool(item.get("selected")),
                "score": None,
                "source": "hybrid_fine",
            }
        )
    extras = {
        "bm25_candidates": bm25_candidates,
        "embedding_candidates": embedding_candidates,
        "expanded_candidates": expanded_candidates,
        "expanded_query": str(result.expanded_query or ""),
    }
    return coarse_candidates, fine_candidates, float(result.elapsed_ms), extras


def iter_finder_mode_turn_events(
    message: str,
    orchestrator: Orchestrator,
    *,
    method: str,
    item_type: str = "skill",
) -> Iterator[dict[str, Any]]:
    normalized = _normalize_algorithm(method)
    candidates, elapsed_ms = _finder_candidates(orchestrator, message, method=normalized, item_type=item_type)
    yield {
        "type": "log",
        "level": "info",
        "message": f"[{_now()}] finder retrieval method={normalized} top_k={len(candidates)}",
    }
    for debug_event in _drain_debug_events(orchestrator):
        log_event = _debug_event_to_log(debug_event)
        if log_event is not None:
            yield log_event
    if candidates:
        yield {
            "type": "draft_top_k",
            "phase": f"{normalized}_top_k",
            "status": "ok",
            "top_k": len(candidates),
            "candidates": candidates,
            "elapsed_ms": elapsed_ms,
        }
    yield {
        "type": "final",
        "final_status": OrchestratorStatus.FINISH.name,
        "final_speaker": None,
        "final_message": _build_topk_final_message(
            candidates,
            include_scores=normalized in {"bm25", "embedding", "auto"},
        ),
        "elapsed_ms": elapsed_ms,
    }


def iter_hybrid_turn_events(message: str, orchestrator: Orchestrator) -> Iterator[dict[str, Any]]:
    started = perf_counter()
    coarse_candidates, fine_candidates, elapsed_ms, extras = _hybrid_candidates(orchestrator, message)
    total_elapsed_ms = round((perf_counter() - started) * 1000, 2)
    yield {
        "type": "log",
        "level": "info",
        "message": f"[{_now()}] hybrid retrieval coarse_top_k={len(coarse_candidates)} fine_top_k={len(fine_candidates)}",
    }
    if extras.get("bm25_candidates"):
        yield {
            "type": "draft_top_k",
            "phase": "hybrid_bm25_top_k",
            "status": "ok",
            "top_k": len(extras["bm25_candidates"]),
            "candidates": extras["bm25_candidates"],
            "elapsed_ms": elapsed_ms,
        }
    if extras.get("embedding_candidates"):
        yield {
            "type": "draft_top_k",
            "phase": "hybrid_embedding_top_k",
            "status": "ok",
            "top_k": len(extras["embedding_candidates"]),
            "candidates": extras["embedding_candidates"],
            "elapsed_ms": elapsed_ms,
        }
    if extras.get("expanded_candidates"):
        yield {
            "type": "draft_top_k",
            "phase": "hybrid_expanded_bm25_top_k",
            "status": "ok",
            "top_k": len(extras["expanded_candidates"]),
            "candidates": extras["expanded_candidates"],
            "elapsed_ms": elapsed_ms,
        }
    if coarse_candidates:
        yield {
            "type": "draft_top_k",
            "phase": "hybrid_fused_top_k",
            "status": "ok",
            "top_k": len(coarse_candidates),
            "candidates": coarse_candidates,
            "elapsed_ms": elapsed_ms,
        }
    if fine_candidates:
        yield {
            "type": "draft_top_k",
            "phase": "hybrid_fine_top_k",
            "status": "ok",
            "top_k": len(fine_candidates),
            "candidates": fine_candidates,
            "elapsed_ms": elapsed_ms,
        }
    final_candidates = fine_candidates or coarse_candidates
    yield {
        "type": "final",
        "final_status": OrchestratorStatus.FINISH.name,
        "final_speaker": None,
        "final_message": _build_topk_final_message(final_candidates),
        "elapsed_ms": total_elapsed_ms,
    }


def iter_turn_events(
    message: str,
    orchestrator: Orchestrator,
    node_runtime: Any,
    *,
    item_type: str = "skill",
) -> Iterator[dict[str, Any]]:
    del node_runtime
    yield from iter_finder_mode_turn_events(message, orchestrator, method="progressive", item_type=item_type)


def iter_turn_stream(
    session_id: str,
    preset: str,
    message: str,
    orchestrator: Orchestrator,
    node_runtime: Any,
    *,
    item_type: str = "skill",
) -> Iterator[dict[str, Any]]:
    for event in iter_turn_events(message, orchestrator, node_runtime, item_type=item_type):
        yield event
        for trace in SESSIONS.drain_trace_logs(session_id, preset, item_type=item_type):
            log_kind, title = _classify_trace_log(trace)
            yield {
                "type": "log",
                "level": "info",
                "log_kind": log_kind,
                "title": title,
                "message": trace,
            }


def iter_chat_stream(
    session_id: str,
    preset: str,
    message: str,
    orchestrator: Orchestrator,
    node_runtime: Any,
    *,
    algorithm: str,
    item_type: str = "skill",
) -> Iterator[dict[str, Any]]:
    normalized = _normalize_algorithm(algorithm)
    if normalized in {"auto", "bm25", "progressive", "embedding"}:
        yield {
            "type": "log",
            "level": "info",
            "message": f"[{_now()}] algorithm={normalized} session={session_id[:8]} preset={preset} turn started",
        }
        for event in iter_finder_mode_turn_events(message, orchestrator, method=normalized, item_type=item_type):
            yield event
            for trace in SESSIONS.drain_trace_logs(session_id, preset, item_type=item_type):
                log_kind, title = _classify_trace_log(trace)
                yield {
                    "type": "log",
                    "level": "info",
                    "log_kind": log_kind,
                    "title": title,
                    "message": trace,
                }
        return
    if normalized == "hybrid":
        yield {
            "type": "log",
            "level": "info",
            "message": f"[{_now()}] algorithm=hybrid session={session_id[:8]} preset={preset} turn started",
        }
        for event in iter_hybrid_turn_events(message, orchestrator):
            yield event
            for trace in SESSIONS.drain_trace_logs(session_id, preset, item_type=item_type):
                log_kind, title = _classify_trace_log(trace)
                yield {
                    "type": "log",
                    "level": "info",
                    "log_kind": log_kind,
                    "title": title,
                    "message": trace,
                }
        return
    yield from iter_turn_stream(session_id, preset, message, orchestrator, node_runtime, item_type=item_type)


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "SchedulerAgentDemo/1.0"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            body = (WEB_ROOT / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/api/preset"):
            self._handle_preset()
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/chat":
            self._handle_chat()
            return
        if self.path == "/api/chat/stream":
            self._handle_chat_stream()
            return
        if self.path == "/api/reset":
            self._handle_reset()
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def _handle_preset(self) -> None:
        from urllib.parse import parse_qs, urlparse

        query = parse_qs(urlparse(self.path).query)
        preset = str((query.get("preset") or ["tree_builder"])[0] or "tree_builder")
        item_type = _normalize_item_type(str((query.get("item_type") or ["skill"])[0] or "skill"))
        try:
            self._write_json(_preset_payload(preset, item_type=item_type))
        except Exception as exc:
            LOGGER.exception("failed to load preset payload")
            self._write_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_chat(self) -> None:
        payload = self._read_json()
        session_id = str(payload.get("session_id") or uuid4())
        preset = str(payload.get("preset") or "tree_builder")
        algorithm = _normalize_algorithm(str(payload.get("algorithm") or payload.get("mode") or "progressive"))
        item_type = _normalize_item_type(str(payload.get("item_type") or "skill"))
        message = str(payload.get("message") or "").strip()
        if not message:
            self._write_json({"error": "message is required"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            orchestrator, node_runtime = SESSIONS.get(session_id, preset, item_type=item_type)
            if algorithm == "hybrid":
                events = list(iter_hybrid_turn_events(message, orchestrator))
            else:
                events = list(iter_finder_mode_turn_events(message, orchestrator, method=algorithm, item_type=item_type))
            final_event = next((item for item in reversed(events) if item.get("type") == "final"), None)
            if final_event is None:
                raise RuntimeError("No final event produced")
            data = {
                "final_status": final_event["final_status"],
                "final_speaker": final_event["final_speaker"],
                "final_message": final_event["final_message"],
                "steps": [event for event in events if event.get("type") == "draft_top_k"],
            }
            self._write_json(data)
        except Exception as exc:  # pragma: no cover - demo handler
            LOGGER.exception("web demo request failed")
            self._write_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_chat_stream(self) -> None:
        payload = self._read_json()
        session_id = str(payload.get("session_id") or uuid4())
        preset = str(payload.get("preset") or "tree_builder")
        algorithm = _normalize_algorithm(str(payload.get("algorithm") or payload.get("mode") or "progressive"))
        item_type = _normalize_item_type(str(payload.get("item_type") or "skill"))
        message = str(payload.get("message") or "").strip()
        if not message:
            self._write_json({"error": "message is required"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            orchestrator, node_runtime = SESSIONS.get(session_id, preset, item_type=item_type)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            for event in iter_chat_stream(session_id, preset, message, orchestrator, node_runtime, algorithm=algorithm, item_type=item_type):
                self._write_stream_event(event)
            self.close_connection = True
        except Exception as exc:  # pragma: no cover - demo handler
            LOGGER.exception("web demo streaming request failed")
            try:
                self._write_stream_event({"type": "error", "message": str(exc)})
            except Exception:
                pass

    def _handle_reset(self) -> None:
        payload = self._read_json()
        session_id = str(payload.get("session_id") or "")
        preset = str(payload.get("preset") or "tree_builder")
        item_type = _normalize_item_type(str(payload.get("item_type") or "skill"))
        if session_id:
            SESSIONS.reset(session_id, preset, item_type=item_type)
        self._write_json({"ok": True})

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _write_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _write_stream_event(self, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.wfile.write(body)
        self.wfile.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SchedulerAgent web demo")
    parser.add_argument("--host", default=DEMO_WEB_HOST)
    parser.add_argument("--port", type=int, default=DEMO_WEB_PORT)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    LOGGER.info("Web demo listening on http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - manual stop
        LOGGER.info("Shutting down web demo")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
