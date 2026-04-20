#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List


_GENERIC_TERMS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "tool",
    "tools",
    "use",
    "used",
    "using",
    "when",
    "with",
}


def _require_yaml_module():
    try:
        import yaml
        return {
            "load": lambda text: yaml.safe_load(text),
            "dump": lambda data: yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        }
    except ModuleNotFoundError:
        pass

    try:
        from ruamel.yaml import YAML
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "transform.py requires either PyYAML (`yaml`) or `ruamel.yaml` to be installed."
        ) from exc

    yaml_rt = YAML(typ="safe")
    yaml_rt.default_flow_style = False
    yaml_rt.allow_unicode = True

    def _load(text: str) -> Any:
        return yaml_rt.load(text)

    def _dump(data: Any) -> str:
        from io import StringIO

        buffer = StringIO()
        yaml_rt.dump(data, buffer)
        return buffer.getvalue()

    return {"load": _load, "dump": _dump}


def _slug_term(value: str, fallback: str = "node") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", str(value or ""))
    cleaned = cleaned.replace("_", "-").lower()
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    if not cleaned:
        cleaned = fallback
    if not cleaned[0].isalpha():
        cleaned = f"n-{cleaned}"
    return cleaned


def _join_cid(parent: str, child: str) -> str:
    return f"{parent}.{child}" if parent else child


def _parent_cid(cid: str) -> str:
    if "." not in cid:
        return ""
    return cid.rsplit(".", 1)[0]


def _unique_child_cid(parent_cid: str, segment: str, used: set[str]) -> str:
    base = _join_cid(parent_cid, segment)
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}-{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _truncate(text: str, limit: int) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def _extract_keywords(*values: str, limit: int = 8) -> List[str]:
    seen: set[str] = set()
    result: List[str] = []
    for value in values:
        for token in re.findall(r"[A-Za-z0-9]+", str(value or "").lower()):
            if len(token) < 3 or token in _GENERIC_TERMS:
                continue
            if token in seen:
                continue
            seen.add(token)
            result.append(token)
            if len(result) >= limit:
                return result
    return result


def _iter_root_children(tree: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    if str(tree.get("id", "")).strip().lower() == "root":
        return list(tree.get("children", []) or [])
    return [tree]


def _flatten_capability_tree(tree: Dict[str, Any]) -> List[Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []
    used_cids: set[str] = set()

    def walk_category(node: Dict[str, Any], parent_cid: str, top_category_id: str) -> None:
        branch_id = str(node.get("id") or node.get("name") or "category")
        branch_name = str(node.get("name") or branch_id)
        branch_description = str(node.get("description") or branch_name)
        branch_segment = _slug_term(branch_id, fallback="category")
        branch_cid = _unique_child_cid(parent_cid, branch_segment, used_cids)

        nodes.append(
            {
                "cid": branch_cid,
                "type": "branch",
                "description": branch_description,
                "keywords": _extract_keywords(branch_id, branch_name, branch_description),
                "examples": [],
                "category": top_category_id,
                "source_type": "capability_group",
            }
        )

        for child in list(node.get("children", []) or []):
            if isinstance(child, dict):
                walk_category(child, branch_cid, top_category_id)

        for skill in list(node.get("skills", []) or []):
            if not isinstance(skill, dict):
                continue
            skill_id = str(skill.get("id") or skill.get("name") or "skill").strip()
            skill_name = str(skill.get("name") or skill_id).strip()
            skill_description = str(skill.get("description") or skill_name).strip()
            leaf_segment = _slug_term(skill_id or skill_name, fallback="skill")
            leaf_cid = _unique_child_cid(branch_cid, leaf_segment, used_cids)
            nodes.append(
                {
                    "cid": leaf_cid,
                    "type": "leaf",
                    "skill_id": skill_id,
                    "worker_id": skill_id,
                    "description": skill_description,
                    "keywords": _extract_keywords(skill_id, skill_name, skill_description),
                    "examples": [],
                    "category": top_category_id,
                    "source_type": "capability_tree_skill",
                    "skill_md": str(skill.get("content") or ""),
                    "skill_path": str(skill.get("skill_path") or ""),
                    "github_url": str(skill.get("github_url") or ""),
                    "author": str(skill.get("author") or ""),
                    "stars": int(skill.get("stars") or 0),
                    "is_official": bool(skill.get("is_official", False)),
                }
            )

    root_children = sorted(
        [item for item in _iter_root_children(tree) if isinstance(item, dict)],
        key=lambda item: str(item.get("id") or item.get("name") or ""),
    )
    for root_child in root_children:
        top_category_id = _slug_term(str(root_child.get("id") or root_child.get("name") or "category"), fallback="category")
        walk_category(root_child, "", top_category_id)
    return nodes


def _build_routing_policy(nodes: List[Dict[str, Any]]) -> str:
    root_entries = sorted([item for item in nodes if "." not in str(item.get("cid", ""))], key=lambda item: str(item.get("cid", "")))
    lines = [
        "Route by descending the node tree one level at a time.",
        "Treat a user request as potentially multi-step unless the latest observation already fully satisfies every explicit requirement.",
        "Prefer leaves whose descriptions best match the next unmet sub-problem in the user request.",
        "After a worker returns, check whether unmet requirements still remain; if they do, continue routing instead of finishing early.",
        "Do not jump to User.Final after a single worker call when the user asked for multiple actions, dependencies, or deliverables.",
        "Use worker observations as intermediate state: one skill may gather facts or create prerequisites for a later skill.",
        "When multiple branches overlap, use the child descriptions as the local decision surface.",
        "Choose User.Final only when the latest observation set is sufficient to answer the whole user request, not just one subtask.",
    ]
    for item in root_entries:
        lines.append(f"If the request matches '{item['cid']}', continue under that branch.")
    return "\n".join(f"- {line}" for line in lines)


def _build_tree_sketch(nodes: List[Dict[str, Any]]) -> str:
    if not nodes:
        return ""

    by_cid = {str(item.get("cid", "")): item for item in nodes if item.get("cid")}
    children_by_parent: Dict[str, List[Dict[str, Any]]] = {}
    for node in nodes:
        cid = str(node.get("cid", "")).strip()
        if not cid:
            continue
        children_by_parent.setdefault(_parent_cid(cid), []).append(node)

    leaf_count_cache: Dict[str, int] = {}

    def descendant_leaf_count(cid: str) -> int:
        cached = leaf_count_cache.get(cid)
        if cached is not None:
            return cached
        node = by_cid.get(cid, {})
        if str(node.get("type", "")) != "branch":
            leaf_count_cache[cid] = 1
            return 1
        total = 0
        for child in children_by_parent.get(cid, []):
            child_cid = str(child.get("cid", ""))
            if child_cid:
                total += descendant_leaf_count(child_cid)
        leaf_count_cache[cid] = total
        return total

    def branch_children(cid: str) -> List[Dict[str, Any]]:
        return sorted(
            [item for item in children_by_parent.get(cid, []) if str(item.get("type", "")) == "branch"],
            key=lambda item: str(item.get("cid", "")),
        )

    def leaf_children(cid: str) -> List[Dict[str, Any]]:
        return sorted(
            [item for item in children_by_parent.get(cid, []) if str(item.get("type", "")) != "branch"],
            key=lambda item: str(item.get("cid", "")),
        )

    lines: List[str] = [
        "Global Tree Sketch",
        "- Use this sketch only for global orientation across the whole tree.",
        "- When selecting a concrete node path, prefer the current local state over globally similar nodes.",
    ]

    def render_branch(cid: str, indent: int) -> None:
        node = by_cid.get(cid)
        if not node:
            return
        prefix = "  " * indent
        description = _truncate(str(node.get("description", "")), 120) or "No summary"
        child_branches = branch_children(cid)
        child_leaves = leaf_children(cid)
        details = [description, f"descendant_leaves={descendant_leaf_count(cid)}"]
        if child_branches:
            details.append(
                "child_branches="
                + ", ".join(str(item.get("cid", "")).split(".")[-1] for item in child_branches[:5] if item.get("cid"))
            )
        if child_leaves:
            details.append(
                "representative_leaves="
                + ", ".join(str(item.get("cid", "")).split(".")[-1] for item in child_leaves[:3] if item.get("cid"))
            )
        lines.append(f"{prefix}- {cid}: " + " | ".join(details))
        for child in child_branches:
            render_branch(str(child.get("cid", "")), indent + 1)

    root_branches = sorted(
        [item for item in children_by_parent.get("", []) if str(item.get("type", "")) == "branch"],
        key=lambda item: str(item.get("cid", "")),
    )
    for branch in root_branches:
        render_branch(str(branch.get("cid", "")), 0)
    return "\n".join(lines).strip()


def _transform_tree_to_preset(tree: Dict[str, Any]) -> Dict[str, Any]:
    nodes = _flatten_capability_tree(tree)
    return {
        "routing_policy": _build_routing_policy(nodes),
        "tree_sketch": _build_tree_sketch(nodes),
        "nodes": nodes,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transform a capability tree YAML into orchestrator preset YAML."
    )
    parser.add_argument("input", type=Path, help="Path to capability tree YAML.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output path for orchestrator preset YAML. Defaults to <input>.orchestrator.yaml",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    yaml = _require_yaml_module()

    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input tree YAML not found: {input_path}")

    output_path = args.output.expanduser().resolve() if args.output else input_path.with_suffix(".orchestrator.yaml")

    tree = yaml["load"](input_path.read_text(encoding="utf-8")) or {}
    if not isinstance(tree, dict):
        raise ValueError("Input tree YAML must deserialize to a mapping.")

    preset = _transform_tree_to_preset(tree)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml["dump"](preset), encoding="utf-8")

    leaf_count = sum(1 for item in preset["nodes"] if item.get("type") == "leaf")
    branch_count = sum(1 for item in preset["nodes"] if item.get("type") == "branch")
    print(f"Wrote orchestrator preset: {output_path}")
    print(f"Branches: {branch_count} | Leaves: {leaf_count} | Total nodes: {len(preset['nodes'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
