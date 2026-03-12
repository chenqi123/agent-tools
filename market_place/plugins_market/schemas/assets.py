from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class MarketAsset(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    asset_id: str
    asset_type: str
    name: str
    short_desc: Optional[str] = None
    detail_desc: Optional[str] = None
    icon_uri: Optional[str] = None
    publisher_id: str
    publisher_name: str
    category_id: str
    tags: Optional[Any] = None
    status: Optional[str] = None
    certification: Optional[str] = None
    latest_version: Optional[str] = None
    view_count: int
    install_count: int
    like_count: int
    create_time: Optional[int] = None
    update_time: Optional[int] = None
    review_count: int
    average_rating: float


class MarketAssetVersion(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    version_id: str
    asset_id: str
    version: str
    source_publish_id: str
    changelog: Optional[str] = None
    status: Optional[str] = None
    create_time: Optional[int] = None

