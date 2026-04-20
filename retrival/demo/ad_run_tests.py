import argparse
import logging
import time
from typing import Dict, List, Tuple

from config import AD_NODES_YAML
from .runtime import build_demo_runtime
from orchestrator.orchestrator import Orchestrator, OrchestratorStatus


SCENARIOS: List[Dict[str, List[str] | str]] = [
    {"name": "direct_industry", "turns": ["我想看糖果天天消的投放情况"]},
    {"name": "direct_create", "turns": ["帮我创建一个新的广告投放计划，预算先保守一点"]},
    {"name": "direct_auto_rule", "turns": ["当点击量小于等于100时，自动降低出价50元"]},
    {"name": "direct_missing_info", "turns": ["查询任务"]},
    {"name": "direct_creative_generation", "turns": ["给我生成一版广告创意文案，主打低成本获客"]},
    {"name": "metrics_time_series", "turns": ["查看今天每小时的花费和曝光数据"]},
    {"name": "metrics_list_filter_allowed", "turns": ["查询近90天曝光量大于0的任务"]},
    {"name": "metrics_list_filter_forbidden", "turns": ["查询近90天eCPM大于10的任务"]},
    {"name": "performance_then_operation", "turns": ["暂停近3天无消耗的任务"]},
    {"name": "daily_report", "turns": ["生成昨天的投放日报"]},
    {"name": "entity_campaign_batch", "turns": ["将所有计划的日预算提高20%"]},
    {"name": "entity_hierarchy_split", "turns": ["查询投放中计划下状态为启用的任务"]},
    {"name": "entity_effect_phrase_unsupported", "turns": ["启用因品牌活动结束暂停、现需日常投放的任务"]},
    {"name": "multi_operation_same_level", "turns": ["减少鸿蒙元服务任务的出价20并暂停任务"]},
]
DEMO_TOP_K = 10


def build_runtime(logger: logging.Logger) -> Tuple[Orchestrator, object, object]:
    return build_demo_runtime(
        logger=logger,
        preset=AD_NODES_YAML,
    )


def run_turn(query: str, orchestrator: Orchestrator, node_runtime, logger: logging.Logger, max_steps: int = 8) -> Dict[str, str]:
    del node_runtime, max_steps
    candidates = orchestrator.retrieve_top_k(query, top_k=DEMO_TOP_K)
    response_lines = []
    for item in candidates:
        rank = int(item.get("rank") or 0)
        raw_output = str(item.get("raw_output") or "-")
        resolved_cid = str(item.get("resolved_cid") or "-")
        selected = bool(item.get("selected"))
        valid = bool(item.get("valid"))
        status = "selected" if selected else ("ok" if valid else "invalid")
        response_lines.append(f"{rank}. {raw_output} -> {resolved_cid} ({status})")
    response_text = "\n".join(response_lines)
    logger.info("[RETRIEVER] top_k=%s result=%s", len(candidates), response_text.replace("\n", " | "))
    return {
        "status": OrchestratorStatus.FINISH.name.lower(),
        "response": response_text,
        "steps": "1",
        "final_worker": "",
    }


def run_scenario(name: str, turns: List[str], logger: logging.Logger) -> Dict[str, str]:
    orchestrator, node_runtime, _ = build_runtime(logger)
    started = time.time()
    last = {}
    for turn in turns:
        logger.info("\n=== SCENARIO %s | TURN: %s ===", name, turn)
        last = run_turn(turn, orchestrator, node_runtime, logger)
    elapsed = time.time() - started
    last["name"] = name
    last["elapsed_ms"] = f"{elapsed * 1000:.1f}"
    return last


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ad routing demo scenarios")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    logger = logging.getLogger("ad_run_tests")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if args.log_file:
        fh = logging.FileHandler(args.log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger.info("\n===== SUMMARY =====")
    results = [run_scenario(str(item["name"]), list(item["turns"]), logger) for item in SCENARIOS]
    for item in results:
        logger.info(
            "%s | status=%s | steps=%s | final_worker=%s | response=%s",
            item.get("name", ""),
            item.get("status", ""),
            item.get("steps", ""),
            item.get("final_worker", ""),
            (item.get("response", "") or "")[:200],
        )


if __name__ == "__main__":
    main()
