from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from plugins_market.core.database import get_db
from plugins_market.schemas.common import ResponseModel
from plugins_market.schemas.plugin import PluginPublishForm, PluginPublishResult
from plugins_market.services import PublishError, publish as plugin_publish


plugin_router = APIRouter(prefix="/plugin", tags=["plugin"])


async def get_publish_form(
    space_id: str = Form(...),
    file: UploadFile = File(...),
    plugin_id: str | None = Form(None),
    plugin_version: str | None = Form(None),
    version_desc: str | None = Form(None),
    force: bool = Form(False),
) -> PluginPublishForm:
    return PluginPublishForm(
        space_id=space_id,
        file=file,
        plugin_id=plugin_id,
        plugin_version=plugin_version,
        version_desc=version_desc,
        force=force,
    )


@plugin_router.post(
    "",
    response_model=ResponseModel[PluginPublishResult],
)
async def publish_plugin(
    form: PluginPublishForm = Depends(get_publish_form),
    db: Session = Depends(get_db),
):
    content = await form.file.read()
    try:
        result = plugin_publish(
            space_id=form.space_id,
            content=content,
            filename=form.file.filename,
            plugin_id=form.plugin_id,
            plugin_version=form.plugin_version,
            version_desc=form.version_desc,
            force=form.force,
            db=db,
        )
    except PublishError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail) from e

    return ResponseModel(
        code=status.HTTP_200_OK,
        message="Publish plugin successfully",
        data=result,
    )


router = plugin_router
