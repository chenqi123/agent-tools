from sqlalchemy.orm import Session

from plugins_market.schemas.plugins import PluginCreate
from plugins_market.core.manager.repositories import PluginRepository


def create_plugin(db: Session, payload: PluginCreate):
    repo = PluginRepository(db)
    result = repo.create_plugin(name=payload.name, description=payload.description)
    if result.code != 200:
        raise Exception(result.message)
    return result.data


def list_plugins(db: Session):
    repo = PluginRepository(db)
    return repo.list_all()
