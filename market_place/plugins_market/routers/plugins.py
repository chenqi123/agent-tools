from datetime import datetime, timezone
import io
from typing import Optional
import uuid
import zipfile

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, Form, status
from sqlalchemy.orm import Session

from plugins_market.core.database import get_db
from plugins_market.core.manager.repositories import (
    MarketAssetRepository,
    MarketAssetVersionRepository,
)
from plugins_market.schemas.common import ResponseModel
from plugins_market.schemas.publish import PluginPublishResult


plugins_router = APIRouter(prefix="/plugin", tags=["plugins"])


MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB


@plugins_router.post(
    "",
    response_model=ResponseModel[PluginPublishResult],
)
async def publish_plugin(
    space_id: str = Form(...),
    file: UploadFile = File(...),
    plugin_id: Optional[str] = Form(None),
    plugin_version: Optional[str] = Form(None),
    version_desc: Optional[str] = Form(None),
    force: bool = Form(False),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": status.HTTP_400_BAD_REQUEST,
                "data": None,
                "error": "invalid_file_format",
                "message": "Only .zip format is supported",
            },
        )

    content = await file.read()

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "code": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                "data": None,
                "error": "file_too_large",
                "message": "File size exceeds limit (max 100MB)",
            },
        )

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            plugin_yaml_name = None
            for name in zf.namelist():
                parts = name.split("/")
                if len(parts) == 2 and parts[1] == "plugin.yaml":
                    plugin_yaml_name = name
                    break

            if not plugin_yaml_name:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={
                        "code": status.HTTP_422_UNPROCESSABLE_ENTITY,
                        "data": None,
                        "error": "manifest_validation_failed",
                        "message": "plugin.yaml file missing or incorrect path",
                    },
                )

            raw = zf.read(plugin_yaml_name).decode("utf-8")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": status.HTTP_422_UNPROCESSABLE_ENTITY,
                "data": None,
                "error": "manifest_validation_failed",
                "message": "Unable to parse plugin package, please check if zip file is corrupted",
            },
        )

    manifest_name: Optional[str] = None
    manifest_version: Optional[str] = None
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("name:"):
            manifest_name = stripped.split(":", 1)[1].strip().strip("'\"")
        elif stripped.startswith("version:"):
            manifest_version = stripped.split(":", 1)[1].strip().strip("'\"")

    if not manifest_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": status.HTTP_422_UNPROCESSABLE_ENTITY,
                "data": None,
                "error": "manifest_validation_failed",
                "message": "plugin.yaml format error: missing required 'name' field",
            },
        )

    if plugin_version is None:
        if not manifest_version:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "data": None,
                    "error": "manifest_validation_failed",
                    "message": "plugin.yaml format error: missing required 'version' field",
                },
            )
        version = manifest_version
    else:
        version = plugin_version

    asset_id = plugin_id or f"asset_{uuid.uuid4().hex}"
    name = manifest_name

    asset_repo = MarketAssetRepository(db)
    version_repo = MarketAssetVersionRepository(db)

    existing_asset = asset_repo.get_by_asset_id(asset_id)
    existing_version = version_repo.get_version(asset_id=asset_id, version=version)

    if existing_version and not force:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": status.HTTP_409_CONFLICT,
                "data": {
                    "existing_plugin": {
                        "plugin_id": existing_asset.asset_id if existing_asset else asset_id,
                        "version": existing_version.version,
                    }
                },
                "error": "version_conflict",
                "message": f"Plugin '{name}' version '{version}' already exists, set force=true to overwrite",
            },
        )

    if not existing_asset:
        asset = asset_repo.create_asset(
            asset_id=asset_id,
            name=name,
            asset_type="plugin",
            short_desc=version_desc,
            publisher_id="",
            publisher_name="",
            category_id="",
            latest_version=version,
        )
    else:
        asset = asset_repo.update_latest_version(existing_asset, version)

    version_id = (
        existing_version.version_id if (existing_version and force) else f"ver_{uuid.uuid4().hex}"
    )

    if existing_version and force:
        version_repo.update(
            existing_version,
            {
                "changelog": version_desc,
                "status": "pending_review",
            },
        )
        version_row = version_repo.get_version(asset_id=asset_id, version=version)
    else:
        version_row = version_repo.create_version(
            version_id=version_id,
            asset_id=asset_id,
            version=version,
            source_publish_id=asset.publisher_id,
            changelog=version_desc,
            status="pending_review",
        )

    storage_url = f"openjiuwen-market/plugins/{space_id}/{asset_id}/plugin.zip"

    published_at = datetime.fromtimestamp(
        (version_row.create_time or asset.create_time) / 1000, tz=timezone.utc
    ).isoformat()

    result = PluginPublishResult(
        plugin_id=asset.asset_id,
        name=asset.name,
        version=version_row.version,
        status=version_row.status or "pending_review",
        published_at=published_at,
        storage_url=storage_url,
    )

    return ResponseModel[PluginPublishResult](
        code=status.HTTP_200_OK,
        message="Publish plugin successfully",
        data=result,
    )


router = plugins_router
