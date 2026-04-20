from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from config import AD_NODES_YAML
from .runtime import build_demo_runtime
from orchestrator.orchestrator import Orchestrator, OrchestratorStatus

DEMO_TOP_K = 10

def build_runtime(logger: logging.Logger) -> tuple[Orchestrator, Any, Any]:
    return build_demo_runtime(
        logger=logger,
        preset=AD_NODES_YAML,
    )


def read_queries(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def run_query(
    query: str,
    orchestrator: Orchestrator,
    node_runtime,
    *,
    max_steps: int,
) -> dict[str, Any]:
    orchestrator.reset()
    del node_runtime, max_steps
    candidates = orchestrator.retrieve_top_k(query, top_k=DEMO_TOP_K)
    steps: list[dict[str, Any]] = []
    for item in candidates:
        rank = int(item.get("rank") or 0)
        raw_output = str(item.get("raw_output") or "-")
        resolved_cid = str(item.get("resolved_cid") or "-")
        selected = bool(item.get("selected"))
        valid = bool(item.get("valid"))
        status = "selected" if selected else ("ok" if valid else "invalid")
        steps.append(
            {
                "index": rank,
                "candidate": raw_output,
                "resolved_cid": resolved_cid,
                "status": status,
            }
        )
    final_response = "\n".join(
        f"{item['index']}. {item['candidate']} -> {item['resolved_cid']} ({item['status']})" for item in steps
    )
    return {
        "query": query,
        "status": OrchestratorStatus.FINISH.name.lower(),
        "final_worker_id": "",
        "final_response": final_response,
        "steps": steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-test ad routing queries from a file")
    parser.add_argument("--input", required=True, help="Input file path; one query per line")
    parser.add_argument("--output", required=True, help="Output JSONL file path")
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("ad_batch_test")
    logger.setLevel(logging.WARNING)
    logger.handlers.clear()

    queries = read_queries(input_path)
    orchestrator, node_runtime, _ = build_runtime(logger)

    with output_path.open("w", encoding="utf-8") as handle:
        for query in queries:
            record = run_query(
                query,
                orchestrator,
                node_runtime,
                max_steps=args.max_steps,
            )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
