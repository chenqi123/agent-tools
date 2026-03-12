from sqlalchemy.orm import Session

from plugins_market.models.plugins import Plugin


def create_plugin(db: Session, name: str, description: str | None) -> Plugin:
    obj = Plugin(name=name, description=description)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj


def list_plugins(db: Session) -> list[Plugin]:
    return db.query(Plugin).order_by(Plugin.id.desc()).all()
