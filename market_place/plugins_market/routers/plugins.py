from typing import List

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from plugins_market.core.database import get_db
from plugins_market.core.manager import plugins as plugins_manager
from plugins_market.schemas.common import ResponseModel
from plugins_market.schemas.plugins import PluginCreate, PluginRead


plugins_router = APIRouter(prefix="/plugins", tags=["plugins"])


@plugins_router.post("/", response_model=ResponseModel[PluginRead])
def create_plugin(payload: PluginCreate, db: Session = Depends(get_db)):
    """创建 Plugin。"""
    obj = plugins_manager.create_plugin(db, payload)
    return ResponseModel(code=200, data=obj)


@plugins_router.get("/", response_model=ResponseModel[List[PluginRead]])
def list_plugins(db: Session = Depends(get_db)):
    """列出所有 Plugin。"""
    plugins = plugins_manager.list_plugins(db)
    return ResponseModel(code=200, data=plugins)


# Backwards-compatible alias expected by routers.register
router = plugins_router

