from datetime import datetime, timezone
import io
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
    plugin_id: str | None = Form(None),
    plugin_version: str | None = Form(None),
    version_desc: str | None = Form(None),
    force: bool = Form(False),
    db: Session = Depends(get_db),
):
    # 文件后缀校验
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": status.HTTP_400_BAD_REQUEST,
                "data": None,
                "error": "invalid_file_format",
                "message": "仅支持 .zip 格式的插件包文件",
            },
        )

    # 读取文件内容（用于大小校验与 plugin.yaml 解析）
    content = await file.read()

    # 大小校验：100MB
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "code": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                "data": None,
                "error": "file_too_large",
                "message": "文件大小超过限制（最大100MB）",
            },
        )

    # 解析 zip，查找并校验 plugin.yaml
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            # 找到根目录下的 plugin.yaml
            plugin_yaml_name = None
            for name in zf.namelist():
                # 形如 "my-plugin/plugin.yaml"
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
                        "message": "plugin.yaml 文件缺失或路径不正确",
                    },
                )

            raw = zf.read(plugin_yaml_name).decode("utf-8")
    except HTTPException:
        # 透传上面的业务异常
        raise
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": status.HTTP_422_UNPROCESSABLE_ENTITY,
                "data": None,
                "error": "manifest_validation_failed",
                "message": "无法解析插件包，请检查 zip 文件是否损坏",
            },
        )

    # 极简 YAML 解析：只抽取 name / version 两个字段
    manifest_name: str | None = None
    manifest_version: str | None = None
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
                "message": "plugin.yaml 文件格式错误：缺少必需的 name 字段",
            },
        )

    # plugin_version 未显式指定时，从 manifest 读取
    if plugin_version is None:
        if not manifest_version:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "data": None,
                    "error": "manifest_validation_failed",
                    "message": "plugin.yaml 文件格式错误：缺少必需的 version 字段",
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
                "message": f"插件 '{name}' 版本 '{version}' 已存在，如需覆盖请设置 force=true",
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

    # 实际存储逻辑（MinIO/OBS）暂未实现，这里只生成规范化存储路径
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

