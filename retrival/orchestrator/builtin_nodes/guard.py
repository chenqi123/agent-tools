from __future__ import annotations

from typing import Iterable


def build_guard_message(
    reason: str,
    current_prefix: str,
    allowed_children: Iterable[str],
    retries_left: int,
    *,
    previous_output: str = "",
    problem_detail: str = "",
    fix_hint: str = "",
) -> str:
    children_text = ", ".join(sorted(allowed_children)) if allowed_children else "(none)"
    prefix = current_prefix or "ROOT"
    lines = [
        "Guard Notice:\n"
        f"- Reason: {reason}\n",
        f"- Current prefix: {prefix}\n",
        f"- Allowed children: {children_text}\n",
    ]
    if previous_output.strip():
        lines.append(f"- Previous model output: {previous_output.strip()}\n")
    if problem_detail.strip():
        lines.append(f"- Problem detail: {problem_detail.strip()}\n")
    if fix_hint.strip():
        lines.append(f"- Fix required: {fix_hint.strip()}\n")
    lines.extend(
        [
            f"- Retries left: {retries_left}\n",
            "Please output exactly one line in the form '<existing node path>: <message>'.",
        ]
    )
    return "".join(lines)


def guard_handler(instruction: str, context: list[dict]) -> str:
    del context
    return (instruction or "").strip()
