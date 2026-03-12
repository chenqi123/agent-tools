from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from plugins_market.schemas.plugins import PluginCreate
from plugins_market.core.manager.repositories import plugins_repository


def create_plugin(db: Session, payload: PluginCreate):
    return plugins_repository.create_plugin(
        db=db,
        name=payload.name,
        description=payload.description,
    )


def list_plugins(db: Session):
    return plugins_repository.list_plugins(db)

