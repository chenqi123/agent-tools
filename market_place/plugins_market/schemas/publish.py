from pydantic import BaseModel


class PluginPublishResult(BaseModel):
    plugin_id: str
    name: str
    version: str
    status: str
    published_at: str
    storage_url: str

