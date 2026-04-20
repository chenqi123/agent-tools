from __future__ import annotations

import logging
from typing import Any, Callable

try:
    import readline  # noqa: F401
except ImportError:  # pragma: no cover - platform dependent
    readline = None  # type: ignore[assignment]

from .llm_trace import DemoLLMTracePrinter
from orchestrator.orchestrator import Orchestrator, OrchestratorStatus


RuntimeBuilder = Callable[[DemoLLMTracePrinter], tuple[Orchestrator, Any, object]]
DEMO_TOP_K = 10


def _indent_block(text: str, prefix: str = "    ") -> str:
    stripped = (text or "").strip()
    if not stripped:
        return prefix + "(empty)"
    return "\n".join(prefix + line for line in stripped.splitlines())


def build_traced_runtime(builder: RuntimeBuilder, logger: logging.Logger) -> tuple[Orchestrator, Any, object]:
    trace_printer = DemoLLMTracePrinter(logger=logger)
    orchestrator, node_runtime, cid_tree = builder(trace_printer)
    trace_printer.print_static_system_prompts(orchestrator.debug_system_prompts())
    return orchestrator, node_runtime, cid_tree


def print_orchestrator_response(response, logger: logging.Logger) -> None:
    logger.info(
        "\n%s\nFinder Output\n%s\nstatus: %s\nnext_speaker: %s\ninstruction:\n%s",
        "-" * 88,
        "-" * 88,
        response.status.name,
        response.next_speaker,
        _indent_block(response.instruction or ""),
    )


def print_node_result(cid: str, result_text: str, logger: logging.Logger) -> None:
    logger.info(
        "\n%s\nNode Result | %s\n%s\n%s",
        "-" * 88,
        cid,
        "-" * 88,
        _indent_block(result_text),
    )


def run_turn(query: str, orchestrator: Orchestrator, node_runtime: Any) -> None:
    del node_runtime
    logger = orchestrator.logger
    candidates = orchestrator.retrieve_top_k(query, top_k=DEMO_TOP_K)
    lines = []
    for item in candidates:
        rank = int(item.get("rank") or 0)
        raw_output = str(item.get("raw_output") or "-")
        resolved_cid = str(item.get("resolved_cid") or "-")
        valid = bool(item.get("valid"))
        selected = bool(item.get("selected"))
        status = "selected" if selected else ("ok" if valid else "invalid")
        lines.append(f"{rank}. {raw_output} -> {resolved_cid} ({status})")
    response = type(
        "RetrieverDemoResponse",
        (),
        {
            "status": OrchestratorStatus.FINISH,
            "next_speaker": None,
            "instruction": "\n".join(lines) if lines else "(no candidates)",
        },
    )()
    print_orchestrator_response(response, logger)
    logger.info("FINAL: top %d candidates shown", len(candidates))


def interactive_demo(title: str, builder: RuntimeBuilder, logger: logging.Logger) -> None:
    logger.info("%s. Type 'exit' to quit, '/reset' to clear context.", title)
    orchestrator, node_runtime, _ = build_traced_runtime(builder, logger)
    logger.info("Enter your messages. Use '/reset' to clear context.")
    while True:
        query = input("\nUser> ").strip()
        if not query:
            logger.info("Empty query. Try again.")
            continue
        if query.lower() in {"exit", "quit", "q"}:
            return
        if query == "/reset":
            orchestrator.reset()
            logger.info("Context reset.")
            continue
        logger.info("%s\nTurn start\n%s", "=" * 80, "=" * 80)
        run_turn(query, orchestrator, node_runtime)
