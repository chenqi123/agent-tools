from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List


@dataclass(frozen=True)
class LeafIdEntry:
    llm_id: str
    cid: str = ""


class LeafIdCatalog:
    def __init__(self, entries: List[LeafIdEntry]) -> None:
        deduped: dict[str, LeafIdEntry] = {}
        for entry in entries:
            llm_id = str(entry.llm_id or "").strip()
            if not llm_id:
                continue
            deduped[llm_id] = LeafIdEntry(llm_id=llm_id, cid=str(entry.cid or "").strip())
        self._entries = [deduped[key] for key in sorted(deduped)]

    @classmethod
    def from_config(cls) -> "LeafIdCatalog":
        """
        Load aligned draft leaf ids from config.py.

        Priority:
        1) DRAFT_LEAF_ID_JSON
        2) DRAFT_LEAF_ID_PATH
        3) DRAFT_LEAF_ID_PRESET_PATH
        4) fallback to ["UserChat"]
        """
        raw_json = cls._config_value("DRAFT_LEAF_ID_JSON", "")
        if raw_json:
            parsed = cls._decode_json_entries(raw_json)
            if parsed:
                return cls(parsed)

        catalog_path = cls._as_path(cls._config_value("DRAFT_LEAF_ID_PATH", ""))
        if catalog_path is not None:
            loaded = cls._load_catalog_file(catalog_path)
            if loaded:
                return cls(loaded)

        preset_path = cls._as_path(cls._config_value("DRAFT_LEAF_ID_PRESET_PATH", ""))
        if preset_path is not None:
            loaded = cls._load_preset_nodes(preset_path)
            if loaded:
                return cls(loaded)

        return cls([LeafIdEntry(llm_id="UserChat", cid="User.Chat")])

    @classmethod
    def from_env(cls) -> "LeafIdCatalog":
        # Backward-compatible alias. The source of truth now lives in config.py.
        return cls.from_config()

    @staticmethod
    def _config_value(name: str, default: Any) -> Any:
        try:
            from config import __dict__ as config_values  # type: ignore
        except Exception:
            return default
        return config_values.get(name, default)

    @staticmethod
    def _as_path(value: Any) -> Path | None:
        text = str(value or "").strip()
        if not text:
            return None
        return Path(text).expanduser()

    @classmethod
    def _decode_json_entries(cls, raw_json: Any) -> List[LeafIdEntry]:
        try:
            payload = json.loads(str(raw_json))
        except Exception:
            return []
        return cls._normalize_entries(payload)

    @classmethod
    def _load_catalog_file(cls, path: Path) -> List[LeafIdEntry]:
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8")
        suffix = path.suffix.lower()
        if suffix == ".json":
            try:
                payload = json.loads(text)
            except Exception:
                payload = None
            normalized = cls._normalize_entries(payload)
            if normalized:
                return normalized
        if suffix in {".yaml", ".yml"}:
            payload = cls._safe_yaml_load(text)
            normalized = cls._normalize_entries(payload)
            if normalized:
                return normalized
        return [LeafIdEntry(llm_id=line.strip()) for line in text.splitlines() if line.strip()]

    @classmethod
    def _normalize_entries(cls, payload: Any) -> List[LeafIdEntry]:
        if isinstance(payload, list):
            entries: List[LeafIdEntry] = []
            for item in payload:
                if isinstance(item, dict):
                    llm_id = str(item.get("llm_id") or item.get("leaf_id") or item.get("id") or "").strip()
                    cid = str(item.get("cid") or "").strip()
                    if llm_id:
                        entries.append(LeafIdEntry(llm_id=llm_id, cid=cid))
                else:
                    text = str(item or "").strip()
                    if text:
                        entries.append(LeafIdEntry(llm_id=text))
            return entries
        if isinstance(payload, dict):
            if isinstance(payload.get("leaf_ids"), list):
                return cls._normalize_entries(payload.get("leaf_ids"))
            if isinstance(payload.get("entries"), list):
                return cls._normalize_entries(payload.get("entries"))
        return []

    @classmethod
    def _load_preset_nodes(cls, path: Path) -> List[LeafIdEntry]:
        if not path.exists():
            return []
        try:
            from orchestrator.cid_tree import CIDTree
            from orchestrator.core.runtime import NodeRuntime
        except Exception:
            return []
        try:
            preset_text = path.read_text(encoding="utf-8")
            cid_tree = CIDTree.from_yaml(preset_text)
            runtime = NodeRuntime(cid_tree=cid_tree)
            choices = runtime.list_draft_leaf_choices(
                include_user_nodes=bool(cls._config_value("DEMO_FINDER_ALLOW_USER_NODES", False)),
                include_system_nodes=False,
                max_candidates=int(cls._config_value("DEMO_FINDER_MAX_CANDIDATES", 0) or 0) or None,
                selection_level="leaf",
            )
            return [LeafIdEntry(llm_id=str(choice.llm_id), cid=str(choice.cid)) for choice in choices]
        except Exception:
            return []

    @staticmethod
    def _safe_yaml_load(text: str) -> Any:
        try:
            import yaml  # type: ignore
        except Exception:
            return {}
        try:
            return yaml.safe_load(text)
        except Exception:
            return {}

    def all_leaf_ids(self, *, allow_user_nodes: bool = True, max_candidates: int = 0) -> List[str]:
        entries = self._entries
        if not allow_user_nodes:
            entries = [entry for entry in entries if not str(entry.cid or "").startswith("User.")]
        leaf_ids = [entry.llm_id for entry in entries if entry.llm_id and entry.llm_id != "Guard"]
        if max_candidates > 0:
            return leaf_ids[:max_candidates]
        return list(leaf_ids)


# Backward-compatible export name.
CIDCatalog = LeafIdCatalog
