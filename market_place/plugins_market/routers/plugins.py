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
    obj = plugins_manager.create_plugin(db, payload)
    return ResponseModel(code=200, message="Create successfully", data=obj)


@plugins_router.get("/", response_model=ResponseModel[List[PluginRead]])
def list_plugins(db: Session = Depends(get_db)):
    plugins = plugins_manager.list_plugins(db)
    return ResponseModel(code=200, message="Get list successfully", data=plugins)


router = plugins_router
