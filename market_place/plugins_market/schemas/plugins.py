from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class PluginCreate(BaseModel):
    name: str
    description: Optional[str] = None


class PluginRead(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True

