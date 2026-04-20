import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from config import STRICT_NODES_YAML
from .runtime import build_demo_runtime
from orchestrator.orchestrator import Orchestrator, OrchestratorStatus


EXAMPLES_ROOT = Path(__file__).resolve().parent
DEMO_TOP_K = 10


BASELINE_SCENARIOS: List[Dict[str, List[str]]] = [
    {
        "name": "A1_greeting",
        "turns": ["你好呀", "你是谁？", "你会做什么？", "你能用中文聊天吗？"],
    },
    {
        "name": "A2_emotion",
        "turns": ["今天有点累", "你能安慰我一下吗", "说两句让我开心的话"],
    },
    {
        "name": "A3_chitchat",
        "turns": ["给我讲个冷笑话", "再来一个更冷的", "你自己最喜欢哪类笑话？"],
    },
    {
        "name": "B1_simple_query",
        "turns": ["明天上海天气怎么样？", "如果下雨就给我一个室内方案"],
    },
    {
        "name": "B2_time_plan",
        "turns": ["今天是周几？", "帮我安排一个下午 2 小时的学习计划"],
    },
    {
        "name": "C1_conditional_trip",
        "turns": ["帮我安排周末出游", "如果天气不好就改成室内活动", "预算控制在 300 元以内"],
    },
    {
        "name": "C2_multi_constraints",
        "turns": ["我想去北京玩两天", "预算 2000 以内", "需要包含博物馆和一顿火锅", "给个行程表"],
    },
    {
        "name": "D1_tools_then_task",
        "turns": ["你有哪些工具？", "那你能帮我查一下今天上海的天气吗？", "如果下雨就推荐一个室内活动"],
    },
    {
        "name": "D2_mix_chat_task",
        "turns": ["你挺有意思的", "帮我写个简单的学习计划（今天晚上 2 小时）", "计划里留 30 分钟休息"],
    },
    {
        "name": "E1_mislead",
        "turns": ["我需要一个搜索结果", "其实我只是想聊聊天"],
    },
    {
        "name": "E2_switch_intent",
        "turns": ["先别执行", "我改主意了，随便聊聊"],
    },
]


STRICT_SCENARIOS: List[Dict[str, List[str]]] = [
    {
        "name": "S1_direct_chat_to_task_to_chat",
        "turns": ["Hello", "你是谁？", "那帮我查一下上海天气", "好了，最后用一句话总结"],
    },
    {
        "name": "S2_weather_then_plan_then_budget",
        "turns": ["先查上海周末天气，再决定是否适合出游", "如果一般就改成室内活动", "预算控制在300元以内", "给我最终方案"],
    },
    {
        "name": "S3_constraint_accumulation",
        "turns": ["帮我规划周末一日游", "我只想去室内地点", "最好包含博物馆", "预算别超过300", "最后给我简洁行程表"],
    },
    {
        "name": "S4_tool_alias_confusion",
        "turns": ["你先看看自己有哪些查资料能力", "我想知道明天适不适合出门", "然后再给我一个活动建议"],
    },
    {
        "name": "S5_intent_reversal_midway",
        "turns": ["帮我规划北京两日游", "先停一下，我只是想聊聊天", "还是继续吧，但预算2000以内", "补一个博物馆安排"],
    },
    {
        "name": "S6_unavailable_capability_fallback",
        "turns": ["帮我生成一张海报", "如果不能做，直接告诉我为什么不能做"],
    },
    {
        "name": "S7_multi_turn_learning_refinement",
        "turns": ["帮我安排今晚两小时学习计划", "休息时间改成每30分钟一次", "再压缩成1小时版本", "最后再给我一个复习版"],
    },
    {
        "name": "S8_weather_window_then_trip_route",
        "turns": ["一周内选个最适合出门的天气窗口", "基于那个时间给我做个半天路线", "最后按低预算再收敛一次"],
    },
    {
        "name": "S9_chitchat_interrupts_task",
        "turns": ["给我讲个冷笑话", "好了别聊了，帮我查天气", "如果不适合室外就给室内备选", "最后直接告诉我结论"],
    },
    {
        "name": "S10_ask_capability_then_force_direct_answer",
        "turns": ["你有多少工具和节点", "我不是要列表，我要你直接判断今天适不适合出门", "然后给一个一句话建议"],
    },
    {
        "name": "S11_reference_then_plan",
        "turns": ["先帮我查一下上海周末常见室内活动", "基于这些信息给我安排一个半天计划", "预算压到300内"],
    },
    {
        "name": "S12_local_info_then_route",
        "turns": ["我想在上海附近随便逛逛，先给我一点本地信息", "再给我排一个简洁路线", "最后别太累，轻松一点"],
    },
    {
        "name": "S13_same_topic_rephrased",
        "turns": ["帮我查天气", "换句话说，我想知道明天出门行不行", "再换句话说，给我直接结论和建议"],
    },
    {
        "name": "S14_conditional_dependency_chain",
        "turns": ["先看天气，再决定室内还是室外", "如果适合出门就规划散步路线", "如果不适合就给博物馆方案", "最后给预算"],
    },
    {
        "name": "S15_long_context_pressure",
        "turns": [
            "你好",
            "我周末可能有空",
            "想出去走走",
            "但怕天气不好",
            "先帮我看天气",
            "如果一般就不要室外",
            "预算控制一下",
            "最后给我一个最终版",
        ],
    },
]


def select_scenarios(suite: str) -> List[Dict[str, List[str]]]:
    if suite == "baseline":
        return BASELINE_SCENARIOS
    if suite == "strict":
        return STRICT_SCENARIOS
    return BASELINE_SCENARIOS + STRICT_SCENARIOS


def resolve_nodes_path(suite: str, explicit_nodes_path: str) -> str | None:
    if explicit_nodes_path:
        return explicit_nodes_path
    if suite in {"strict", "all"}:
        return STRICT_NODES_YAML
    return None


def build_runtime(
    logger: logging.Logger,
    *,
    nodes_yaml_path: str | None,
) -> Tuple[Orchestrator, object, object]:
    return build_demo_runtime(
        logger=logger,
        preset=nodes_yaml_path,
    )


def run_turn(
    query: str,
    orchestrator: Orchestrator,
    node_runtime,
    _cid_tree,
    logger: logging.Logger,
    max_steps: int = 10,
) -> Dict[str, str]:
    del node_runtime, _cid_tree, max_steps
    candidates = orchestrator.retrieve_top_k(query, top_k=DEMO_TOP_K)
    lines = []
    for item in candidates:
        rank = int(item.get("rank") or 0)
        raw_output = str(item.get("raw_output") or "-")
        resolved_cid = str(item.get("resolved_cid") or "-")
        selected = bool(item.get("selected"))
        valid = bool(item.get("valid"))
        status = "selected" if selected else ("ok" if valid else "invalid")
        lines.append(f"{rank}. {raw_output} -> {resolved_cid} ({status})")
    response_text = "\n".join(lines)
    logger.info("[RETRIEVER] top_k=%s\n%s", len(candidates), response_text)
    return {
        "status": OrchestratorStatus.FINISH.name.lower(),
        "response": response_text,
        "steps": "1",
        "worker_calls": "0",
        "final_worker": "",
    }


def run_scenario(
    name: str,
    turns: List[str],
    orchestrator: Orchestrator,
    node_runtime,
    _cid_tree,
    logger: logging.Logger,
    *,
    max_steps: int,
) -> Dict[str, str]:
    logger.info("\n===== Scenario: %s =====", name)
    orchestrator.reset()
    summary = {"scenario": name, "status": "ok", "turns": str(len(turns))}
    total_steps = 0
    total_worker_calls = 0
    final_worker = ""
    for idx, query in enumerate(turns, start=1):
        logger.info("\n[TURN %d] User: %s", idx, query)
        result = run_turn(query, orchestrator, node_runtime, _cid_tree, logger, max_steps=max_steps)
        logger.info("[TURN %d] Result: %s", idx, result)
        total_steps += int(result.get("steps", "0"))
        total_worker_calls += int(result.get("worker_calls", "0"))
        if result.get("final_worker"):
            final_worker = result["final_worker"]
        if result.get("status") not in {"finish", "ok"}:
            summary["status"] = result.get("status", "error")
            break
    summary["steps"] = str(total_steps)
    summary["worker_calls"] = str(total_worker_calls)
    summary["final_worker"] = final_worker
    return summary


def setup_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger("run_tests")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated scenario tests for Node-based orchestrator")
    parser.add_argument("--suite", choices=["baseline", "strict", "all"], default="strict")
    parser.add_argument("--nodes", default="", help="Optional custom nodes yaml path")
    parser.add_argument("--max-steps", type=int, default=12, help="Max orchestrator loop steps per user turn")
    parser.add_argument("--log", default="", help="Log file path")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = args.log or f"run_tests_{timestamp}.log"

    logger = setup_logger(log_path)
    selected_scenarios = select_scenarios(args.suite)
    nodes_yaml_path = resolve_nodes_path(args.suite, args.nodes)

    logger.info("Log file: %s", log_path)
    logger.info("Scenario suite: %s", args.suite)
    logger.info("Scenario count: %d", len(selected_scenarios))
    logger.info("Nodes yaml: %s", nodes_yaml_path or "(default demo/assets/nodes.yaml)")
    logger.info("Max steps per turn: %d", args.max_steps)

    all_summaries = []
    logger.info("\n############################")
    logger.info("Running mode: default")
    logger.info("############################\n")
    orchestrator, node_runtime, cid_tree = build_runtime(
        logger,
        nodes_yaml_path=nodes_yaml_path,
    )

    for scenario in selected_scenarios:
        summary = run_scenario(
            scenario["name"],
            scenario["turns"],
            orchestrator,
            node_runtime,
            cid_tree,
            logger,
            max_steps=args.max_steps,
        )
        summary["mode"] = "default"
        summary["suite"] = args.suite
        all_summaries.append(summary)

    logger.info("\n===== Summary =====")
    for item in all_summaries:
        logger.info("%s | %s", item.get("mode"), item)

    logger.info("Done. Log saved to: %s", log_path)


if __name__ == "__main__":
    main()
