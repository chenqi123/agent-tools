from typing import Generic, Optional, TypeVar

from pydantic import BaseModel
from pydantic.generics import GenericModel


T = TypeVar("T")


class ResponseModel(GenericModel, Generic[T]):
    """通用响应模型。"""

    code: int = 200
    data: Optional[T] = None
    error: Optional[str] = None
    message: Optional[str] = None


class PageMeta(BaseModel):
    """分页元数据。"""

    page: int = 1
    page_size: int = 10
    total: int = 0

