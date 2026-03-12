from sqlalchemy import Column, DateTime, Integer, String, func

from .base import Base


class Plugin(Base):
    """插件实体模型。"""

    __tablename__ = "plugins"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), nullable=False, index=True)
    description = Column(String(512), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

