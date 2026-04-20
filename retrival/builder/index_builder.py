from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Sequence
from urllib.parse import urlparse

from config import EMBEDDING_API_BASE_URL, EMBEDDING_API_KEY, EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL

from .bm25_index import BM25Index, build_bm25_index, save_bm25_index
from .embedding_index import (
    EmbeddingIndex,
    EmbeddingRecord,
    build_embedding_index,
    create_openai_embedding_client,
    save_embedding_index,
)
from .retrieval_text import BM25Document, build_bm25_document_text, build_embedding_record_text
from .tree_builder import build_tree
from .tree_builder.skill_scanner import SkillScanner


INDEX_MANIFEST_FILENAME = "manifest.json"
TREE_INDEX_FILENAME = "tree_index.yaml"
TREE_HTML_FILENAME = "tree_index.html"
CATALOG_FILENAME = "catalog.jsonl"
EMBEDDING_RECORDS_FILENAME = "embedding_records.jsonl"
EMBEDDING_INDEX_FILENAME = "embedding_index.json"
BM25_INDEX_FILENAME = "bm25_index.json"

ItemType = Literal["skill", "plugin"]


@dataclass(frozen=True)
class CatalogRecord:
    skill_id: str
    worker_id: str
    cid: str
    name: str
    description: str
    skill_path: str
    branch_path: tuple[str, ...]
    category: str
    retrieval_text: str
    metadata: Dict[str, object]


@dataclass(frozen=True)
class ResolvedItemPath:
    source_path: str
    source_type: str
    materialized_dir: Path


class IndexBuilder:
    @staticmethod
    def build(item_paths: List[str], output_dir: str | Path, *, item_type: ItemType = "skill") -> str | Path:
        normalized_output = str(output_dir).strip()
        resolved_item_type = _normalize_item_type(item_type)
        if _is_obs_uri(normalized_output):
            return _build_and_upload_obs_index(
                item_paths=_normalize_item_paths(item_paths),
                output_uri=normalized_output,
                item_type=resolved_item_type,
            )
        builder = _IndexBuildWorkflow(
            item_paths=_normalize_item_paths(item_paths),
            output_dir=Path(output_dir),
            item_type=resolved_item_type,
        )
        return builder.build()

    @staticmethod
    def add(
        item_paths: List[str],
        base_index_dir: str | Path,
        output_dir: str | Path,
        *,
        item_type: ItemType = "skill",
    ) -> str | Path:
        resolved_item_type = _normalize_item_type(item_type)
        manifest = _load_manifest_from_any(base_index_dir, resolved_item_type)
        existing = [str(path) for path in manifest.get("item_paths") or ()]
        combined = _normalize_item_paths([*existing, *item_paths])
        return IndexBuilder.build(combined, output_dir, item_type=resolved_item_type)

    @staticmethod
    def delete(
        item_paths: List[str],
        base_index_dir: str | Path,
        output_dir: str | Path,
        *,
        item_type: ItemType = "skill",
    ) -> str | Path:
        resolved_item_type = _normalize_item_type(item_type)
        manifest = _load_manifest_from_any(base_index_dir, resolved_item_type)
        existing = [str(path) for path in manifest.get("item_paths") or ()]
        removed = set(_normalize_item_paths(item_paths))
        remaining = [path for path in existing if path not in removed]
        return IndexBuilder.build(remaining, output_dir, item_type=resolved_item_type)


class _IndexBuildWorkflow:
    def __init__(self, *, item_paths: Sequence[str], output_dir: Path, item_type: ItemType) -> None:
        self._item_paths = list(item_paths)
        self._output_root = output_dir.resolve()
        self._item_type = item_type
        self._output_dir = _resolve_typed_output_dir(output_dir=self._output_root, item_type=item_type)

    def build(self) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"finder-{self._item_type}-index-build-") as tmpdir:
            tmp_root = Path(tmpdir)
            aggregate_dir = tmp_root / f"{self._item_type}s"
            aggregate_dir.mkdir(parents=True, exist_ok=True)
            resolved_items = _resolve_materialized_item_paths(self._item_paths, work_dir=tmp_root)
            self._materialize_item_dirs(aggregate_dir, resolved_items)

            tree_output_path = self._output_dir / TREE_INDEX_FILENAME
            build_tree(
                skills_dir=aggregate_dir,
                output_path=tree_output_path,
                verbose=False,
                show_tree=False,
                generate_html=True,
                display_skills_dir=self._infer_display_skills_dir(resolved_items),
            )

            catalog_records = self._build_catalog_records(aggregate_dir, tree_output_path)
            self._write_catalog(catalog_records, self._output_dir / CATALOG_FILENAME)
            embedding_records = self._write_embedding_records(catalog_records, self._output_dir / EMBEDDING_RECORDS_FILENAME)
            self._build_embedding_index(embedding_records, self._output_dir / EMBEDDING_INDEX_FILENAME)
            self._build_bm25_index(catalog_records, self._output_dir / BM25_INDEX_FILENAME)
            self._write_manifest(catalog_records, resolved_items)
        return self._output_dir

    def _materialize_item_dirs(self, aggregate_dir: Path, resolved_items: Sequence[ResolvedItemPath]) -> None:
        for item in resolved_items:
            destination = aggregate_dir / item.materialized_dir.name
            if destination.exists():
                raise ValueError(f"Duplicate {self._item_type} directory name detected: {item.materialized_dir.name}")
            try:
                destination.symlink_to(item.materialized_dir, target_is_directory=True)
            except Exception:
                shutil.copytree(item.materialized_dir, destination)

    def _infer_display_skills_dir(self, resolved_items: Sequence[ResolvedItemPath]) -> Path | None:
        parents = {item.materialized_dir.parent.resolve() for item in resolved_items}
        if len(parents) == 1:
            return next(iter(parents))
        return None

    def _build_catalog_records(self, aggregate_dir: Path, tree_output_path: Path) -> List[CatalogRecord]:
        scanner = SkillScanner(aggregate_dir)
        scanned = {str(item["id"]): item for item in scanner.to_dict_list()}
        payload = _load_tree_preset(tree_output_path)
        nodes = payload.get("nodes") or []
        records: List[CatalogRecord] = []
        for node in nodes:
            if str(node.get("type") or "").strip().lower() != "leaf":
                continue
            cid = str(node.get("cid") or "").strip()
            worker_id = str(node.get("worker_id") or "").strip()
            if not cid or not worker_id:
                continue
            skill = scanned.get(worker_id) or {}
            description = str(node.get("description") or skill.get("description") or "").strip()
            name = str(skill.get("name") or worker_id).strip() or worker_id
            skill_path = str(skill.get("skill_path") or "")
            branch_path = tuple(part for part in cid.split(".")[:-1] if part)
            category = branch_path[0] if branch_path else worker_id
            content = str(skill.get("content") or "").strip()
            retrieval_text = _build_retrieval_text(
                skill_id=worker_id,
                name=name,
                description=description,
                content=content,
                cid=cid,
            )
            records.append(
                CatalogRecord(
                    skill_id=worker_id,
                    worker_id=worker_id,
                    cid=cid,
                    name=name,
                    description=description,
                    skill_path=skill_path,
                    branch_path=branch_path,
                    category=category,
                    retrieval_text=retrieval_text,
                    metadata={
                        "skill_path": skill_path,
                        "branch_path": list(branch_path),
                        "category": category,
                        "item_type": self._item_type,
                    },
                )
            )
        records.sort(key=lambda item: item.cid)
        return records

    def _write_catalog(self, records: Sequence[CatalogRecord], path: Path) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(
                        {
                            "skill_id": record.skill_id,
                            "worker_id": record.worker_id,
                            "cid": record.cid,
                            "name": record.name,
                            "description": record.description,
                            "skill_path": record.skill_path,
                            "branch_path": list(record.branch_path),
                            "category": record.category,
                            "item_type": self._item_type,
                            "retrieval_text": record.retrieval_text,
                            "retrieval_text_version": "v1",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def _write_embedding_records(self, records: Sequence[CatalogRecord], path: Path) -> List[EmbeddingRecord]:
        embedding_records: List[EmbeddingRecord] = []
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                embedding_record = EmbeddingRecord(
                    choice_id=record.worker_id,
                    payload=record.cid,
                    text=build_embedding_record_text(
                        name=record.name,
                        description=record.description,
                    ),
                    description=record.description,
                    metadata=dict(record.metadata or {}),
                )
                embedding_records.append(embedding_record)
                handle.write(
                    json.dumps(
                        {
                            "choice_id": embedding_record.choice_id,
                            "payload": embedding_record.payload,
                            "text": embedding_record.text,
                            "description": embedding_record.description,
                            "metadata": dict(embedding_record.metadata or {}),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return embedding_records

    def _build_embedding_index(self, records: Sequence[EmbeddingRecord], output_path: Path) -> EmbeddingIndex:
        if not EMBEDDING_MODEL:
            raise RuntimeError("EMBEDDING_MODEL must be configured before building embedding indexes")
        if not EMBEDDING_API_KEY:
            raise RuntimeError("EMBEDDING_API_KEY must be configured before building embedding indexes")
        embedding_client = create_openai_embedding_client(
            base_url=str(EMBEDDING_API_BASE_URL or "").strip(),
            api_key=str(EMBEDDING_API_KEY or "").strip(),
            model=str(EMBEDDING_MODEL or "").strip(),
        )
        index = build_embedding_index(
            records=records,
            embedding_client=embedding_client,
            model_name=str(EMBEDDING_MODEL),
            batch_size=max(1, int(EMBEDDING_BATCH_SIZE or 1)),
            metadata={"source": "index_builder"},
        )
        save_embedding_index(index, output_path)
        return index

    def _build_bm25_index(self, records: Sequence[CatalogRecord], output_path: Path) -> BM25Index:
        documents = [
            BM25Document(
                choice_id=record.worker_id,
                payload=record.cid,
                text=build_bm25_document_text(
                    choice_id=record.worker_id,
                    payload=record.cid,
                    description=record.description,
                    text=record.retrieval_text,
                ),
                description=record.description,
                metadata=dict(record.metadata or {}),
            )
            for record in records
        ]
        index = build_bm25_index(documents=documents, metadata={"source": "index_builder"})
        save_bm25_index(index, output_path)
        return index

    def _write_manifest(self, records: Sequence[CatalogRecord], resolved_items: Sequence[ResolvedItemPath]) -> None:
        source_stats: Dict[str, int] = {}
        for item in resolved_items:
            source_stats[item.source_type] = source_stats.get(item.source_type, 0) + 1
        manifest = {
            "version": 2,
            "item_type": self._item_type,
            "item_paths": [item.source_path for item in resolved_items],
            "count": len(records),
            "source_stats": source_stats,
            "artifacts": {
                "tree_index": TREE_INDEX_FILENAME,
                "tree_html": TREE_HTML_FILENAME,
                "catalog": CATALOG_FILENAME,
                "embedding_records": EMBEDDING_RECORDS_FILENAME,
                "embedding_index": EMBEDDING_INDEX_FILENAME,
                "bm25_index": BM25_INDEX_FILENAME,
            },
        }
        (self._output_dir / INDEX_MANIFEST_FILENAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _resolve_materialized_item_paths(item_paths: Sequence[str], *, work_dir: Path) -> List[ResolvedItemPath]:
    resolved: List[ResolvedItemPath] = []
    extracted_root = work_dir / "materialized"
    extracted_root.mkdir(parents=True, exist_ok=True)

    for index, raw_path in enumerate(item_paths):
        raw_text = str(raw_path).strip()
        if raw_text.startswith("obs://"):
            archive_path = _download_obs_zip(raw_text, extracted_root / f"item-{index}.zip")
            item_dir = _extract_item_zip(archive_path, extracted_root / f"item-{index}")
            resolved.append(ResolvedItemPath(source_path=raw_text, source_type="obs_zip", materialized_dir=item_dir))
            continue

        local_path = Path(raw_text).resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"Item path not found: {local_path}")
        if local_path.is_dir():
            item_dir = _validate_item_dir(local_path)
            resolved.append(ResolvedItemPath(source_path=str(local_path), source_type="local_dir", materialized_dir=item_dir))
            continue
        if local_path.is_file() and local_path.suffix.lower() == ".zip":
            item_dir = _extract_item_zip(local_path, extracted_root / f"item-{index}")
            resolved.append(ResolvedItemPath(source_path=str(local_path), source_type="local_zip", materialized_dir=item_dir))
            continue
        raise ValueError(f"Unsupported item path: {raw_text}. Only local dir/zip and obs://...zip are supported")

    names: set[str] = set()
    for item in resolved:
        if item.materialized_dir.name in names:
            raise ValueError(f"Duplicate item directory name detected: {item.materialized_dir.name}")
        names.add(item.materialized_dir.name)
    return resolved


def _download_obs_zip(obs_uri: str, destination_path: Path) -> Path:
    parsed = _parse_obs_uri(obs_uri)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    client = _create_obs_s3_client()
    client.download_file(parsed["bucket"], parsed["key"], str(destination_path))
    return destination_path


def _create_obs_s3_client(
    *,
    payload_signing_enabled: bool | None = None,
    addressing_style: str | None = None,
):
    try:
        import boto3  # type: ignore
        from botocore.config import Config  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("boto3/botocore is required for obs:// item paths") from exc

    endpoint = (os.getenv("MARKET_S3_ENDPOINT") or os.getenv("OBS_ENDPOINT") or "").strip()
    access_key = (os.getenv("MARKET_S3_ACCESS_KEY") or os.getenv("OBS_ACCESS_KEY") or "").strip()
    secret_key = (os.getenv("MARKET_S3_SECRET_KEY") or os.getenv("OBS_SECRET_KEY") or "").strip()
    region = (os.getenv("MARKET_S3_REGION") or os.getenv("OBS_REGION") or "us-east-1").strip()
    if not endpoint:
        raise RuntimeError("MARKET_S3_ENDPOINT (or OBS_ENDPOINT) is required for obs:// item paths")
    if not access_key or not secret_key:
        raise RuntimeError("MARKET_S3_ACCESS_KEY and MARKET_S3_SECRET_KEY (or OBS_ACCESS_KEY/OBS_SECRET_KEY) are required")

    use_ssl_raw = (os.getenv("MARKET_S3_USE_SSL") or "").strip().lower()
    if use_ssl_raw in {"1", "true", "yes", "on"}:
        use_ssl = True
    elif use_ssl_raw in {"0", "false", "no", "off"}:
        use_ssl = False
    else:
        use_ssl = endpoint.startswith("https://")

    resolved_payload_signing = payload_signing_enabled
    if resolved_payload_signing is None:
        payload_signing_raw = (
            os.getenv("MARKET_S3_PAYLOAD_SIGNING_ENABLED")
            or os.getenv("OBS_S3_PAYLOAD_SIGNING_ENABLED")
            or "false"
        ).strip().lower()
        resolved_payload_signing = payload_signing_raw in {"1", "true", "yes", "on"}

    resolved_addressing_style = addressing_style or _resolve_obs_addressing_style_from_env()

    s3_subconfig: Dict[str, object] = {
        "addressing_style": resolved_addressing_style,
        "payload_signing_enabled": resolved_payload_signing,
    }
    botocore_config = _new_obs_botocore_config(Config, s3_subconfig=s3_subconfig)

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
        use_ssl=use_ssl,
        config=botocore_config,
    )


def _new_obs_botocore_config(config_cls, *, s3_subconfig: Dict[str, object]):
    try:
        return config_cls(
            signature_version="s3v4",
            s3=s3_subconfig,
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        )
    except TypeError:
        return config_cls(signature_version="s3v4", s3=s3_subconfig)


def _parse_obs_uri(uri: str) -> Dict[str, str]:
    parsed = urlparse(uri)
    bucket = (parsed.netloc or "").strip()
    key = (parsed.path or "").lstrip("/").strip()
    if parsed.scheme != "obs" or not bucket or not key:
        raise ValueError(f"Invalid OBS uri: {uri}")
    if not key.lower().endswith(".zip"):
        raise ValueError(f"OBS item path must point to a zip file: {uri}")
    return {"bucket": bucket, "key": key}


def _extract_item_zip(zip_path: Path, target_dir: Path) -> Path:
    if zip_path.suffix.lower() != ".zip":
        raise ValueError(f"Zip path expected, got: {zip_path}")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target_dir)

    direct_candidate = _try_validate_item_root(target_dir)
    if direct_candidate is not None:
        return direct_candidate

    child_dirs = [path for path in sorted(target_dir.iterdir()) if path.is_dir() and not path.name.startswith(".")]
    if len(child_dirs) == 1:
        nested_candidate = _try_validate_item_root(child_dirs[0])
        if nested_candidate is not None:
            return nested_candidate

    skill_md_candidates: List[Path] = []
    for candidate_name in ("SKILL.md", "skill.md", "Skill.md"):
        skill_md_candidates.extend(
            path
            for path in target_dir.rglob(candidate_name)
            if path.is_file() and "__MACOSX" not in path.parts
        )

    unique_parents = sorted({path.parent.resolve() for path in skill_md_candidates})
    if len(unique_parents) == 1:
        return unique_parents[0]
    if len(unique_parents) > 1:
        pretty = ", ".join(str(path.relative_to(target_dir)) for path in unique_parents[:5])
        raise ValueError(
            "Zip archive contains multiple SKILL.md roots; unable to choose one: "
            f"{pretty}"
        )
    raise ValueError(f"Zip archive does not contain SKILL.md: {zip_path}")


def _try_validate_item_root(path: Path) -> Path | None:
    for filename in ("SKILL.md", "skill.md", "Skill.md"):
        if (path / filename).exists():
            return path
    return None


def _validate_item_dir(path: Path) -> Path:
    candidate = _try_validate_item_root(path)
    if candidate is None:
        raise ValueError(f"Item directory does not contain SKILL.md: {path}")
    return candidate


def _normalize_item_type(item_type: str) -> ItemType:
    value = str(item_type or "skill").strip().lower()
    if value not in {"skill", "plugin"}:
        raise ValueError("item_type must be one of: skill, plugin")
    return value  # type: ignore[return-value]


def _normalize_item_paths(item_paths: Iterable[str | Path]) -> List[str]:
    normalized: List[str] = []
    seen: set[str] = set()
    for item in item_paths:
        raw = str(item).strip()
        if not raw:
            continue
        if raw.startswith("obs://"):
            key = raw
        else:
            key = str(Path(raw).resolve())
        if key in seen:
            continue
        seen.add(key)
        normalized.append(key)
    if not normalized:
        raise ValueError("item_paths must contain at least one item path")
    return normalized


def _resolve_typed_output_dir(*, output_dir: Path, item_type: ItemType) -> Path:
    return output_dir / f"{item_type}s"


def _is_obs_uri(value: str | Path) -> bool:
    return str(value).strip().startswith("obs://")


def _build_and_upload_obs_index(*, item_paths: List[str], output_uri: str, item_type: ItemType) -> str:
    with tempfile.TemporaryDirectory(prefix=f"finder-{item_type}-obs-output-") as tmpdir:
        local_out_root = Path(tmpdir) / "index-output"
        builder = _IndexBuildWorkflow(
            item_paths=item_paths,
            output_dir=local_out_root,
            item_type=item_type,
        )
        local_typed_dir = builder.build()
        typed_output_uri = _typed_obs_output_uri(output_uri, item_type=item_type)
        _upload_local_dir_to_obs(local_typed_dir, typed_output_uri)
        return typed_output_uri


def _typed_obs_output_uri(output_uri: str, *, item_type: ItemType) -> str:
    cleaned = output_uri.rstrip("/")
    if cleaned.endswith(f"/{item_type}s"):
        return cleaned
    return f"{cleaned}/{item_type}s"


def _upload_local_dir_to_obs(local_dir: Path, output_uri: str) -> None:
    parsed = _parse_obs_dir_uri(output_uri)
    primary_signing = _resolve_payload_signing_enabled_from_env()
    primary_addressing = _resolve_obs_addressing_style_from_env()
    alternative_addressing = "path" if primary_addressing == "virtual" else "virtual"
    clients: Dict[tuple[bool, str], object] = {}

    def _get_client(signing: bool, style: str):
        key = (signing, style)
        if key not in clients:
            clients[key] = _create_obs_s3_client(payload_signing_enabled=signing, addressing_style=style)
        return clients[key]

    for path in sorted(local_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(local_dir)).replace("\\", "/")
        key = _join_obs_key(parsed["key_prefix"], rel)
        body = path.read_bytes()
        attempts = [
            (primary_signing, primary_addressing),
            (not primary_signing, primary_addressing),
            (primary_signing, alternative_addressing),
            (not primary_signing, alternative_addressing),
        ]
        last_error: Exception | None = None
        for signing, style in attempts:
            client = _get_client(signing, style)
            try:
                client.put_object(Bucket=parsed["bucket"], Key=key, Body=body)
                last_error = None
                break
            except Exception as exc:
                if not _is_retryable_obs_put_error(exc):
                    raise
                last_error = exc
        if last_error is not None:
            raise last_error


def _resolve_payload_signing_enabled_from_env() -> bool:
    payload_signing_raw = (
        os.getenv("MARKET_S3_PAYLOAD_SIGNING_ENABLED")
        or os.getenv("OBS_S3_PAYLOAD_SIGNING_ENABLED")
        or "false"
    ).strip().lower()
    return payload_signing_raw in {"1", "true", "yes", "on"}


def _resolve_obs_addressing_style_from_env() -> str:
    raw = (os.getenv("MARKET_S3_ADDRESSING_STYLE") or os.getenv("OBS_S3_ADDRESSING_STYLE") or "virtual").strip().lower()
    if raw not in {"virtual", "path"}:
        return "virtual"
    return raw


def _is_retryable_obs_put_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error")
        if isinstance(error, dict):
            code = str(error.get("Code") or "").strip()
            if code in {"XAmzContentSHA256Mismatch", "VirtualHostDomainRequired"}:
                return True
    text = str(exc)
    return "XAmzContentSHA256Mismatch" in text or "VirtualHostDomainRequired" in text


def _parse_obs_dir_uri(uri: str) -> Dict[str, str]:
    parsed = urlparse(uri)
    bucket = (parsed.netloc or "").strip()
    key_prefix = (parsed.path or "").lstrip("/").rstrip("/")
    if parsed.scheme != "obs" or not bucket:
        raise ValueError(f"Invalid OBS directory uri: {uri}")
    return {"bucket": bucket, "key_prefix": key_prefix}


def _join_obs_key(prefix: str, name: str) -> str:
    clean_name = str(name).lstrip("/")
    if not prefix:
        return clean_name
    return f"{prefix.rstrip('/')}/{clean_name}"


def _resolve_typed_index_dir(base_dir: Path, item_type: ItemType) -> Path:
    resolved = base_dir.resolve()
    direct_manifest = resolved / INDEX_MANIFEST_FILENAME
    if direct_manifest.exists():
        payload = _load_manifest(resolved)
        manifest_type = _normalize_item_type(str(payload.get("item_type") or "skill"))
        if manifest_type != item_type:
            raise ValueError(f"Base index item_type={manifest_type} does not match requested item_type={item_type}")
        return resolved

    typed_dir = resolved / f"{item_type}s"
    typed_manifest = typed_dir / INDEX_MANIFEST_FILENAME
    if typed_manifest.exists():
        return typed_dir
    raise FileNotFoundError(f"Index manifest not found: {direct_manifest} or {typed_manifest}")


def _resolve_typed_obs_index_uri(base_uri: str, item_type: ItemType) -> str:
    cleaned = base_uri.rstrip("/")
    if cleaned.endswith(f"/{item_type}s"):
        return cleaned
    return f"{cleaned}/{item_type}s"


def _load_manifest_from_any(base_index_dir: str | Path, item_type: ItemType) -> Dict[str, object]:
    raw = str(base_index_dir).strip()
    if _is_obs_uri(raw):
        typed_uri = _resolve_typed_obs_index_uri(raw, item_type)
        parsed = _parse_obs_dir_uri(typed_uri)
        key = _join_obs_key(parsed["key_prefix"], INDEX_MANIFEST_FILENAME)
        payload = _download_obs_object_text(bucket=parsed["bucket"], key=key)
        manifest = json.loads(payload)
        manifest_type = _normalize_item_type(str(manifest.get("item_type") or "skill"))
        if manifest_type != item_type:
            raise ValueError(f"Base index item_type={manifest_type} does not match requested item_type={item_type}")
        return manifest
    base_dir = _resolve_typed_index_dir(Path(base_index_dir), item_type)
    return _load_manifest(base_dir)


def _download_obs_object_text(*, bucket: str, key: str) -> str:
    client = _create_obs_s3_client()
    response = client.get_object(Bucket=bucket, Key=key)
    body = response.get("Body")
    if body is None:
        raise RuntimeError(f"OBS object body is empty: obs://{bucket}/{key}")
    try:
        return body.read().decode("utf-8")
    finally:
        try:
            body.close()
        except Exception:
            pass


def _build_retrieval_text(*, skill_id: str, name: str, description: str, content: str, cid: str) -> str:
    lines = [f"Skill: {name} ({skill_id})"]
    if description:
        lines.append(f"Summary: {description}")
    if cid:
        lines.append(f"CID: {cid}")
    snippet = _compact_text(content, limit=1200)
    if snippet:
        lines.append(f"Content: {snippet}")
    return "\n".join(lines)


def _compact_text(text: str, *, limit: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 3)].rstrip() + "..."


def _load_manifest(index_dir: Path) -> Dict[str, object]:
    manifest_path = index_dir / INDEX_MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Index manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _load_tree_preset(path: Path) -> Dict[str, object]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(text) or {}
        if isinstance(payload, dict):
            return payload
    except Exception:
        pass
    return _parse_simple_nodes_yaml(text)


def _parse_simple_nodes_yaml(text: str) -> Dict[str, object]:
    nodes: List[Dict[str, str]] = []
    current: Dict[str, str] | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped == "nodes:":
            continue
        if stripped.startswith("- "):
            if current:
                nodes.append(current)
            current = {}
            stripped = stripped[2:]
        if current is None:
            continue
        if ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        current[key.strip()] = value.strip()
    if current:
        nodes.append(current)
    return {"nodes": nodes}


__all__ = [
    "BM25_INDEX_FILENAME",
    "CATALOG_FILENAME",
    "EMBEDDING_INDEX_FILENAME",
    "EMBEDDING_RECORDS_FILENAME",
    "INDEX_MANIFEST_FILENAME",
    "IndexBuilder",
    "TREE_HTML_FILENAME",
    "TREE_INDEX_FILENAME",
]
