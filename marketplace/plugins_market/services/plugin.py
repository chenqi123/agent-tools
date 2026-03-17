"""Plugin publish, validation, and conflict handling."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import uuid
import zipfile
import hashlib
import re
from typing import Any

import yaml
from sqlalchemy.orm import Session

from plugins_market.core.errors import PublishError
from plugins_market.core.s3_storage_client import S3StorageClient
from plugins_market.repositories import (
    MarketAssetRepository,
    MarketAssetVersionRepository,
)
from plugins_market.schemas.plugin import AssetCreate, AssetVersionCreate, PluginPublishResult


MAX_FILE_SIZE = 100 * 1024 * 1024
VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


def _find_plugin_yaml_path(zf: zipfile.ZipFile) -> str | None:
    """Return first path like '<prefix>/plugin.yaml' (one-level dir)."""
    for name in zf.namelist():
        parts = name.split("/")
        if len(parts) == 2 and parts[1] == "plugin.yaml":
            return name
    return None


def _plugin_prefix(plugin_yaml_path: str) -> str:
    """Return dir prefix of plugin.yaml (e.g. 'datetime/')."""
    return plugin_yaml_path.rsplit("/", 1)[0] + "/"


def _readme_path_in_zip(zf: zipfile.ZipFile, plugin_yaml_path: str) -> str | None:
    """Return zip member path for README.md in same dir as plugin.yaml, or root README.md."""
    prefix = _plugin_prefix(plugin_yaml_path)
    candidates = [prefix + "README.md", "README.md"]
    names = set(zf.namelist())
    for c in candidates:
        if c in names:
            return c
    return None


def _icon_path_in_zip(zf: zipfile.ZipFile, plugin_yaml_path: str) -> str | None:
    """Return zip member path for icon.png in same dir as plugin.yaml, or root."""
    prefix = _plugin_prefix(plugin_yaml_path)
    candidates = [prefix + "icon.png", "icon.png"]
    names = set(zf.namelist())
    for c in candidates:
        if c in names:
            return c
    return None


def _parse_manifest_from_zip(content: bytes) -> str:
    """Extract plugin.yaml text from zip; raises PublishError if missing or invalid."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            plugin_yaml_name = _find_plugin_yaml_path(zf)
            if not plugin_yaml_name:
                raise PublishError(
                    code=422,
                    error="manifest_validation_failed",
                    message="plugin.yaml 文件缺失或路径不正确",
                )
            raw = zf.read(plugin_yaml_name).decode("utf-8")
            return raw
    except PublishError:
        raise
    except Exception as e:
        raise PublishError(
            code=422,
            error="manifest_validation_failed",
            message="无法解析插件包，请检查 zip 文件是否损坏",
        ) from e


def _parse_name_version_from_yaml(raw: str) -> tuple[str | None, str | None]:
    """Parse name and version from YAML lines."""
    manifest_name: str | None = None
    manifest_version: str | None = None
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("name:"):
            manifest_name = stripped.split(":", 1)[1].strip().strip("'\"")
        elif stripped.startswith("version:"):
            manifest_version = stripped.split(":", 1)[1].strip().strip("'\"")
    return manifest_name, manifest_version


def _extract_plugin_metadata(content: bytes) -> dict[str, Any]:
    """
    Parse plugin zip: plugin.yaml (description, metadata.tag, runtime), README.md, icon.png.
    Returns dict with name, version, short_desc, detail_desc, tags, run_time, icon_bytes.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            plugin_yaml_path = _find_plugin_yaml_path(zf)
            if not plugin_yaml_path:
                raise PublishError(
                    code=422,
                    error="manifest_validation_failed",
                    message="plugin.yaml 文件缺失或路径不正确",
                )
            raw = zf.read(plugin_yaml_path).decode("utf-8")
            readme_path = _readme_path_in_zip(zf, plugin_yaml_path)
            detail_desc = None
            if readme_path:
                detail_desc = zf.read(readme_path).decode("utf-8", errors="replace")
            icon_path = _icon_path_in_zip(zf, plugin_yaml_path)
            icon_bytes = zf.read(icon_path) if icon_path else None
    except PublishError:
        raise
    except Exception as e:
        raise PublishError(
            code=422,
            error="manifest_validation_failed",
            message="无法解析插件包，请检查 zip 文件是否损坏",
        ) from e

    try:
        data = yaml.safe_load(raw) or {}
    except yaml.YAMLError as e:
        raise PublishError(
            code=422,
            error="manifest_validation_failed",
            message=f"plugin.yaml 格式错误: {e}",
        ) from e

    name = data.get("name") or ""
    if isinstance(name, str):
        name = name.strip()
    version_raw = data.get("version")
    version = str(version_raw).strip() if version_raw is not None else ""

    description = data.get("description")
    short_desc = (description.strip() if isinstance(description, str) else None) or None

    metadata = data.get("metadata") or {}
    tag_raw = metadata.get("tag") if isinstance(metadata, dict) else None
    if isinstance(tag_raw, list):
        tags = [str(t).strip() for t in tag_raw if t]
    elif isinstance(tag_raw, str):
        tags = [tag_raw.strip()] if tag_raw.strip() else []
    else:
        tags = []

    runtime = data.get("runtime")
    run_time = None
    if runtime is not None:
        try:
            run_time = yaml.safe_dump(runtime, default_flow_style=False, allow_unicode=True).strip()
        except Exception:
            run_time = str(runtime)

    return {
        "name": name,
        "version": version,
        "short_desc": short_desc,
        "detail_desc": detail_desc,
        "tags": tags,
        "run_time": run_time,
        "icon_bytes": icon_bytes,
    }


def _normalize_version(version: str) -> str:
    """Strip optional leading 'v' so 1.0.0 and v1.0.0 both become 1.0.0."""
    return version.strip().lstrip("vV").strip()


def _validate_version(version: str) -> None:
    """Ensure version matches <major>.<minor>.<patch> (no v prefix)."""
    if not VERSION_PATTERN.match(version):
        raise PublishError(
            code=422,
            error="manifest_validation_failed",
            message=(
                "版本号格式错误，必须为 <主版本号>.<次版本号>.<修订号>，"
                "例如 1.0.0、1.0.1（不应有 v 前缀）"
            ),
        )


def _version_dir_prefix(publisher_id: str, asset_id: str, version: str) -> str:
    """Version directory key prefix: plugins/{publisher_id}/{asset_id}/{version}/"""
    return f"plugins/{publisher_id}/{asset_id}/{version}/"


def _build_storage_path(
    *,
    publisher_id: str,
    asset_id: str,
    version: str,
    asset_name: str,
) -> str:
    """Build object-key for zip: plugins/{publisher_id}/{asset_id}/{version}/{name}_{version}.zip"""
    prefix = _version_dir_prefix(publisher_id, asset_id, version)
    safe_name = asset_name.strip().replace(" ", "-")
    return f"{prefix}{safe_name}_{version}.zip"


def _compute_checksum(content: bytes) -> str:
    """SHA256 of content (for future client checksum comparison)."""
    return hashlib.sha256(content).hexdigest()


def publish(
    *,
    user_id: str,
    content: bytes,
    filename: str | None,
    expected_checksum: str,
    plugin_id: str | None,
    plugin_version: str | None,
    version_desc: str | None,
    force: bool,
    db: Session,
    storage: S3StorageClient,
) -> PluginPublishResult:
    """Validate, resolve conflicts, upload to S3, write asset/version, return result. Raises PublishError on failure."""
    if not filename or not filename.lower().endswith(".zip"):
        raise PublishError(
            code=400,
            error="invalid_file_format",
            message="仅支持 .zip 格式的插件包文件",
        )

    if len(content) > MAX_FILE_SIZE:
        raise PublishError(
            code=413,
            error="file_too_large",
            message="文件大小超过限制（最大100MB）",
        )

    computed = _compute_checksum(content)
    if computed != expected_checksum.lower():
        raise PublishError(
            code=400,
            error="checksum_mismatch",
            message="文件校验和不匹配，文件可能在传输过程中损坏",
        )

    meta = _extract_plugin_metadata(content)
    name = (meta["name"] or "").strip()
    manifest_version = (meta["version"] or "").strip()

    if not name:
        raise PublishError(
            code=422,
            error="manifest_validation_failed",
            message="plugin.yaml 文件格式错误：缺少必需的 name 字段",
        )

    if plugin_version is None:
        if not manifest_version:
            raise PublishError(
                code=422,
                error="manifest_validation_failed",
                message="plugin.yaml 文件格式错误：缺少必需的 version 字段",
            )
        version = _normalize_version(manifest_version)
    else:
        version = _normalize_version(plugin_version)

    _validate_version(version)

    asset_id = plugin_id or uuid.uuid4().hex
    short_desc = meta.get("short_desc")
    detail_desc = meta.get("detail_desc")
    tags = meta.get("tags") or []
    run_time = meta.get("run_time")
    icon_bytes = meta.get("icon_bytes")

    asset_repo = MarketAssetRepository(db)
    version_repo = MarketAssetVersionRepository(db)

    existing_asset = asset_repo.get_by_asset_id(asset_id)
    existing_version = version_repo.get_version(asset_id=asset_id, version=version)

    if existing_version and not force:
        raise PublishError(
            code=409,
            error="version_conflict",
            message=f"插件 '{name}' 版本 '{version}' 已存在，如需覆盖请设置 force=true",
            data={
                "existing_plugin": {
                    "plugin_id": existing_asset.asset_id if existing_asset else asset_id,
                    "version": existing_version.version,
                }
            },
        )

    version_dir = _version_dir_prefix(user_id, asset_id, version)
    file_path = _build_storage_path(
        publisher_id=user_id,
        asset_id=asset_id,
        version=version,
        asset_name=name,
    )

    upload_result = storage.upload_bytes(content, file_path)
    if not upload_result.get("success"):
        raise PublishError(
            code=500,
            error="storage_error",
            message=upload_result.get("error", "插件包上传失败"),
        )

    if icon_bytes:
        icon_key = f"{version_dir}icon.png"
        r = storage.upload_bytes(icon_bytes, icon_key)
        if not r.get("success"):
            pass
    if detail_desc:
        readme_key = f"{version_dir}readme.md"
        storage.upload_bytes(detail_desc.encode("utf-8"), readme_key)
    if version_desc:
        change_key = f"{version_dir}change.log"
        storage.upload_bytes((version_desc or "").encode("utf-8"), change_key)

    icon_uri = storage.public_url_for_key(f"{version_dir}icon.png") if icon_bytes else None

    if not existing_asset:
        asset_params = AssetCreate(
            asset_id=asset_id,
            name=name,
            asset_type="plugin",
            short_desc=short_desc,
            detail_desc=detail_desc,
            tags=tags if tags else None,
            publisher_id=user_id,
            publisher_name="",
            run_time=run_time,
            latest_version=version,
        )
        asset = asset_repo.create_asset(asset_params)
    else:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        asset_repo.update(
            existing_asset,
            {
                "latest_version": version,
                "update_time": now_ms,
                "short_desc": short_desc,
                "detail_desc": detail_desc,
                "tags": tags if tags else None,
                "run_time": run_time,
            },
        )
        asset = asset_repo.get_by_asset_id(asset_id)
        assert asset is not None

    version_id = (
        existing_version.version_id if (existing_version and force) else f"ver_{uuid.uuid4().hex}"
    )

    if existing_version and force:
        version_repo.update(
            existing_version,
            {
                "changelog": version_desc,
                "status": "pending_review",
                "file_path": file_path,
                "icon_uri": icon_uri,
            },
        )
        version_row = version_repo.get_version(asset_id=asset_id, version=version)
    else:
        version_params = AssetVersionCreate(
            version_id=version_id,
            asset_id=asset_id,
            version=version,
            source_publish_id=user_id,
            changelog=version_desc,
            status="pending_review",
            file_path=file_path,
            icon_uri=icon_uri,
        )
        version_row = version_repo.create_version(version_params)

    storage_url = file_path
    published_at = datetime.fromtimestamp(
        (version_row.create_time or asset.create_time) / 1000, tz=timezone.utc
    ).isoformat()

    return PluginPublishResult(
        plugin_id=asset.asset_id,
        name=asset.name,
        version=version_row.version,
        status=version_row.status or "pending_review",
        published_at=published_at,
        storage_url=storage_url,
    )
