from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from plugins_market.core.database import get_db
from plugins_market.core.s3_storage_client import get_storage_client
from plugins_market.schemas.common import ResponseModel
from plugins_market.schemas.plugin import PluginPublishForm, PluginPublishResult
from plugins_market.services import PublishError, publish as plugin_publish


plugin_router = APIRouter(prefix="/plugins", tags=["plugins"])


def valid_checksum(
    checksum: str = Header(..., alias="X-Checksum-SHA256"),
) -> str:
    value = checksum.strip().lower()
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise HTTPException(
            status_code=400,
            detail={
                "code": 400,
                "data": None,
                "error": "checksum_required",
                "message": "请求头 X-Checksum-SHA256 必填，且为 64 位小写十六进制字符串",
            },
        )
    return value


async def get_publish_form(
    user_id: str = Form(..., description="用户ID"),
    file: UploadFile = File(..., description="插件包文件（.zip 格式）"),
    plugin_id: Optional[str] = Form(
        None,
        description="已存在插件发新版本时必填；首次发布请勿填写，由系统生成 plugin_id",
    ),
    plugin_version: Optional[str] = Form(None),
    version_desc: Optional[str] = Form(None),
    force: bool = Form(False),
    checksum: str = Depends(valid_checksum),
) -> PluginPublishForm:
    return PluginPublishForm(
        user_id=user_id.strip(),
        file=file,
        checksum=checksum,
        plugin_id=plugin_id.strip() if plugin_id else None,
        plugin_version=plugin_version.strip() if plugin_version else None,
        version_desc=version_desc.strip() if version_desc else None,
        force=force,
    )


@plugin_router.post("", response_model=ResponseModel[PluginPublishResult])
async def publish_plugin(
    form: PluginPublishForm = Depends(get_publish_form),
    db: Session = Depends(get_db),
    storage=Depends(get_storage_client),
):
    content = await form.file.read()
    try:
        result = plugin_publish(
            user_id=form.user_id,
            content=content,
            filename=form.file.filename,
            expected_checksum=form.checksum,
            plugin_id=form.plugin_id,
            plugin_version=form.plugin_version,
            version_desc=form.version_desc,
            force=form.force,
            db=db,
            storage=storage,
        )
    except PublishError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail) from e

    return ResponseModel(
        code=status.HTTP_200_OK,
        message="Publish plugin successfully",
        data=result,
    )


router = plugin_router
