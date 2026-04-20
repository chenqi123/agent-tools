from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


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


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _cid_term(value: str, fallback: str = "Category") -> str:
    raw = str(value or "")
    parts = [part for part in re.split(r"[^A-Za-z0-9]+", raw) if part]
    if not parts:
        # Preserve determinism for non-ASCII-only labels by appending a short hash.
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        parts = [fallback, digest]
    token = "".join(part[:1].upper() + part[1:] for part in parts)
    if not token:
        token = fallback
    if not token[0].isalpha():
        token = "N" + token
    return token


def _join_cid(parent: str, child: str) -> str:
    return f"{parent}.{child}" if parent else child


def _extract_keywords(*values: str, limit: int = 8) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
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


def _pick_worker_id(service: dict) -> str:
    metadata = service.get("metadata", {}) if isinstance(service.get("metadata"), dict) else {}
    skill_path = str(metadata.get("skill_path") or "").strip()
    if skill_path:
        path_obj = Path(skill_path.replace("\\", "/"))
        if path_obj.name:
            return path_obj.name
    name = str(service.get("name") or "").strip()
    if name:
        return name
    return str(service.get("id") or "").strip() or "unknown-skill"


def convert_public_skill(
    *,
    service_path: Path,
    taxonomy_path: Path,
    class_path: Path,
    output_path: Path,
    emit_root_branch: bool = False,
    strict_association: bool = False,
) -> dict:
    services_data = _read_json(service_path)
    taxonomy_data = _read_json(taxonomy_path)
    class_data = _read_json(class_path)

    if not isinstance(services_data, list):
        raise ValueError("service.json must be a JSON array.")
    categories = taxonomy_data.get("categories", {})
    class_categories = class_data.get("categories", {})
    root_category_id = str(taxonomy_data.get("root") or "").strip()
    if not root_category_id:
        raise ValueError("taxonomy.json must include non-empty 'root'.")
    if root_category_id not in categories:
        raise ValueError(f"taxonomy root '{root_category_id}' not found in taxonomy categories.")

    service_by_id: dict[str, dict] = {}
    for item in services_data:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or "").strip()
        if sid:
            service_by_id[sid] = item

    used_cids: set[str] = set()
    nodes: list[dict] = []
    seen_worker_ids: set[str] = set()
    category_path_to_cid: dict[tuple[str, str], str] = {}
    missing_class_category_ids: set[str] = set()
    missing_taxonomy_category_refs: set[str] = set()
    missing_service_ids: set[str] = set()
    referenced_service_ids: set[str] = set()

    def unique_child_cid(parent_cid: str, segment_seed: str) -> str:
        segment = _cid_term(segment_seed, fallback="Category")
        base = _join_cid(parent_cid, segment)
        candidate = base
        suffix = 2
        while candidate in used_cids:
            candidate = f"{base}-{suffix}"
            suffix += 1
        used_cids.add(candidate)
        return candidate

    def add_branch(parent_cid: str, category_id: str) -> str:
        path_key = (parent_cid, category_id)
        existing = category_path_to_cid.get(path_key)
        if existing:
            return existing
        meta_raw = class_categories.get(category_id)
        if not isinstance(meta_raw, dict):
            missing_class_category_ids.add(category_id)
            meta = {}
        else:
            meta = meta_raw
        category_name = str(meta.get("name") or category_id).strip() or category_id
        category_description = str(meta.get("description") or category_name).strip()
        cid_seed = category_name or category_id or "Category"
        cid = unique_child_cid(parent_cid, cid_seed)
        category_path_to_cid[path_key] = cid
        nodes.append(
            {
                "cid": cid,
                "type": "branch",
                "description": category_description,
                "keywords": _extract_keywords(category_id, category_name, category_description),
                "examples": [],
                "source_type": "public_skill_taxonomy",
            }
        )
        return cid

    def add_leaf(parent_cid: str, service_id: str) -> None:
        referenced_service_ids.add(service_id)
        service = service_by_id.get(service_id)
        if not isinstance(service, dict):
            missing_service_ids.add(service_id)
            return
        worker_id = _pick_worker_id(service)
        if worker_id in seen_worker_ids:
            # Keep first occurrence to avoid duplicate leaf workers in preset.
            return
        seen_worker_ids.add(worker_id)
        service_name = str(service.get("name") or worker_id).strip() or worker_id
        service_description = str(service.get("description") or service_name).strip()
        cid_seed = service_name or worker_id or service_id or "Skill"
        cid = unique_child_cid(parent_cid, cid_seed)
        nodes.append(
            {
                "cid": cid,
                "type": "leaf",
                "worker_id": worker_id,
                "description": service_description,
                "keywords": _extract_keywords(service_name, worker_id, service_description),
                "examples": [],
            }
        )

    def visit_category(category_id: str, parent_cid: str) -> None:
        category = categories.get(category_id, {})
        if not isinstance(category, dict):
            missing_taxonomy_category_refs.add(category_id)
            return
        is_root = category_id == root_category_id
        current_cid = parent_cid
        if not is_root or emit_root_branch:
            current_cid = add_branch(parent_cid, category_id)

        for child_category_id in list(category.get("children", []) or []):
            if isinstance(child_category_id, str) and child_category_id.strip():
                visit_category(child_category_id.strip(), current_cid)

        for service_id in list(category.get("services", []) or []):
            if isinstance(service_id, str) and service_id.strip():
                add_leaf(current_cid, service_id.strip())

    visit_category(root_category_id, "")

    nodes.sort(key=lambda item: str(item.get("cid") or ""))

    preset = {
        "routing_policy": "",
        "tree_sketch": (
            "PublicSkill Imported Tree\n"
            "- Converted from publicSkill/service.json + taxonomy/taxonomy.json + taxonomy/class.json.\n"
            "- Branches come from taxonomy categories; leaves map to skills from service.json."
        ),
        "nodes": nodes,
    }

    unreferenced_service_ids = set(service_by_id.keys()) - referenced_service_ids
    summary_lines = [
        f"service_count={len(service_by_id)}",
        f"referenced_service_count={len(referenced_service_ids)}",
        f"unreferenced_service_count={len(unreferenced_service_ids)}",
        f"missing_service_count={len(missing_service_ids)}",
        f"missing_class_category_count={len(missing_class_category_ids)}",
        f"missing_taxonomy_category_ref_count={len(missing_taxonomy_category_refs)}",
        f"leaf_node_count={sum(1 for n in nodes if n.get('type') == 'leaf')}",
        f"branch_node_count={sum(1 for n in nodes if n.get('type') == 'branch')}",
    ]
    summary_text = "; ".join(summary_lines)
    print(f"[convert_public_skill_tree] {summary_text}")
    if missing_service_ids:
        print(
            "[convert_public_skill_tree] missing service ids (first 20): "
            + ", ".join(sorted(missing_service_ids)[:20])
        )
    if missing_class_category_ids:
        print(
            "[convert_public_skill_tree] categories missing class metadata (first 20): "
            + ", ".join(sorted(missing_class_category_ids)[:20])
        )
    if missing_taxonomy_category_refs:
        print(
            "[convert_public_skill_tree] missing taxonomy category refs (first 20): "
            + ", ".join(sorted(missing_taxonomy_category_refs)[:20])
        )
    if unreferenced_service_ids:
        print(
            "[convert_public_skill_tree] unreferenced services (first 20): "
            + ", ".join(sorted(unreferenced_service_ids)[:20])
        )
    if strict_association and (
        missing_service_ids
        or missing_taxonomy_category_refs
        or unreferenced_service_ids
    ):
        raise ValueError(
            "Association check failed (use non-strict mode or fix taxonomy/service mappings)."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yaml  # type: ignore

        output_path.write_text(
            yaml.dump(
                preset,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
                width=120,
            ),
            encoding="utf-8",
        )
    except ModuleNotFoundError:
        try:
            from ruamel.yaml import YAML  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError("A YAML writer is required. Install PyYAML (`yaml`) or `ruamel.yaml`.") from exc
        yml = YAML()
        yml.default_flow_style = False
        yml.allow_unicode = True
        with output_path.open("w", encoding="utf-8") as f:
            yml.dump(preset, f)

    return preset


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert publicSkill taxonomy format to orchestrator preset YAML format."
    )
    parser.add_argument(
        "--service",
        type=Path,
        default=Path("publicSkill/service.json"),
        help="Path to service.json",
    )
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=Path("publicSkill/taxonomy/taxonomy.json"),
        help="Path to taxonomy.json",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        default=Path("publicSkill/taxonomy/class.json"),
        help="Path to class.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("publicSkill/orchestrator_preset.yaml"),
        help="Output YAML path",
    )
    parser.add_argument(
        "--emit-root-branch",
        action="store_true",
        help="Emit root category as a branch node instead of flattening root-level services to top-level leaves.",
    )
    parser.add_argument(
        "--strict-association",
        action="store_true",
        help="Fail conversion if taxonomy->service/category associations are incomplete.",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    preset = convert_public_skill(
        service_path=args.service,
        taxonomy_path=args.taxonomy,
        class_path=args.classes,
        output_path=args.output,
        emit_root_branch=bool(args.emit_root_branch),
        strict_association=bool(args.strict_association),
    )
    print(f"Converted {len(preset.get('nodes', []))} nodes -> {args.output}")


if __name__ == "__main__":
    main()
