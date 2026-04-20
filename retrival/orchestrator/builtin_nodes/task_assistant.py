from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

from ..utils.plan import Plan, remove_think_blocks


_PLAN_PREFIXES = ("TaskAssistant.Plan", "Plan")
_FINISH_PREFIXES = ("TaskAssistant.Finish", "Finish")


@dataclass
class _TaskAssistantState:
    steps: list[tuple[str, str]]
    done_steps: set[int]
    all_done: bool


def _strip_think_blocks(text: str) -> str:
    if "<think>" not in text:
        return text
    return remove_think_blocks(text)


def _normalize_text(text: str) -> str:
    cleaned = _strip_think_blocks((text or "").replace("：", ":"))
    return cleaned.strip()


def _strip_prefix(text: str, prefixes: Iterable[str]) -> str | None:
    stripped = _normalize_text(text)
    for prefix in prefixes:
        pattern = re.compile(rf"^\s*{re.escape(prefix)}\s*:\s*", re.IGNORECASE | re.DOTALL)
        if pattern.match(stripped):
            return pattern.sub("", stripped, count=1).strip()
    return None


def _parse_plan_steps(text: str) -> list[tuple[str, str]]:
    payload = _strip_prefix(text, _PLAN_PREFIXES)
    if payload is None:
        payload = _normalize_text(text)
    steps = Plan._parse_plan_str(payload)
    if steps:
        return steps
    # Fallback: accept one step per line with optional blank lines.
    lines = [line.strip() for line in payload.splitlines() if line.strip()]
    merged = " ".join(lines)
    steps = Plan._parse_plan_str(merged)
    if steps:
        return steps
    raise ValueError("TaskAssistant.Plan must contain steps in the form '1. step [CID]'.")


def _parse_finish_payload(text: str) -> tuple[set[int], bool]:
    payload = _strip_prefix(text, _FINISH_PREFIXES)
    if payload is None:
        payload = _normalize_text(text)
    if not payload:
        raise ValueError("TaskAssistant.Finish must specify step indexes or All.")
    if payload.strip().upper() == "ALL":
        return set(), True
    numbers = {int(item) for item in re.findall(r"\d+", payload)}
    if not numbers:
        raise ValueError("TaskAssistant.Finish must contain at least one step index or All.")
    return numbers, False


def _extract_task_assistant_updates(context: List[dict]) -> _TaskAssistantState:
    state = _TaskAssistantState(steps=[], done_steps=set(), all_done=False)
    for item in context or []:
        if item.get("role") != "Orchestrator":
            continue
        if item.get("cid") != "TaskAssistant":
            continue
        message = _normalize_text(str(item.get("message") or ""))
        if not message:
            continue
        plan_payload = _strip_prefix(message, _PLAN_PREFIXES)
        if plan_payload is not None:
            state.steps = _parse_plan_steps(message)
            state.done_steps = set()
            state.all_done = False
            continue
        finish_payload = _strip_prefix(message, _FINISH_PREFIXES)
        if finish_payload is None or not state.steps:
            continue
        finished, finish_all = _parse_finish_payload(message)
        if finish_all:
            state.done_steps = set(range(1, len(state.steps) + 1))
            state.all_done = True
            continue
        for step_index in finished:
            if 1 <= step_index <= len(state.steps):
                state.done_steps.add(step_index)
        state.all_done = len(state.done_steps) == len(state.steps)
    return state


def _render_status(state: _TaskAssistantState) -> str:
    if not state.steps:
        return "TaskAssistant Status:\n(empty)"
    lines = ["TaskAssistant Status:"]
    for idx, (desc, cid) in enumerate(state.steps, start=1):
        status = "done" if idx in state.done_steps else "pending"
        lines.append(f"- [{status}] {idx}. {desc} [{cid}]")
    if state.all_done:
        lines.append("")
        lines.append("All steps finished.")
    return "\n".join(lines)


def task_assistant_handler(instruction: str, context: List[dict]) -> str:
    state = _extract_task_assistant_updates(context)
    text = _normalize_text(instruction)
    if not text:
        return _render_status(state)

    if _strip_prefix(text, _PLAN_PREFIXES) is not None:
        state.steps = _parse_plan_steps(text)
        state.done_steps = set()
        state.all_done = False
        return _render_status(state)

    if _strip_prefix(text, _FINISH_PREFIXES) is not None:
        if not state.steps:
            return "TaskAssistant Status:\n(empty)"
        finished, finish_all = _parse_finish_payload(text)
        if finish_all:
            state.done_steps = set(range(1, len(state.steps) + 1))
            state.all_done = True
            return _render_status(state)
        for step_index in finished:
            if 1 <= step_index <= len(state.steps):
                state.done_steps.add(step_index)
        state.all_done = len(state.done_steps) == len(state.steps)
        return _render_status(state)

    # Be permissive: if it looks like a plan, treat it as a plan.
    try:
        state.steps = _parse_plan_steps(text)
        state.done_steps = set()
        state.all_done = False
        return _render_status(state)
    except ValueError:
        return _render_status(state)
