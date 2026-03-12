from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from plugins_market.models.plugins import Plugin
from plugins_market.schemas.common import ResponseModel
from .base_repository import MarketBaseRepository


class PluginRepository(MarketBaseRepository[Plugin]):
    """Plugin data access layer.

    Inherits from MarketBaseRepository and provides Plugin-specific database operations.
    """

    def __init__(self, db: Session):
        super().__init__(db, Plugin)

    def get_by_name(self, name: str) -> Optional[Plugin]:
        """Get plugin by name.

        Args:
            name: Plugin name

        Returns:
            Plugin instance or None
        """
        return self.filter_by(name=name).first()

    def list_all(self, order_desc: bool = True) -> List[Plugin]:
        """Get all plugins.

        Args:
            order_desc: Whether to order by ID in descending order

        Returns:
            List of Plugin instances
        """
        query = self.query()
        if order_desc:
            query = query.order_by(Plugin.id.desc())
        return query.all()

    def search_by_name_or_description(self, keyword: str) -> List[Plugin]:
        """Search plugins by name or description.

        Args:
            keyword: Search keyword

        Returns:
            List of matching Plugin instances
        """
        return self.query().filter(
            (Plugin.name.ilike(f"%{keyword}%")) |
            (Plugin.description.ilike(f"%{keyword}%"))
        ).all()

    def create_plugin(self, name: str, description: Optional[str] = None) -> ResponseModel[Plugin]:
        """Create a new plugin.

        Args:
            name: Plugin name
            description: Plugin description

        Returns:
            ResponseModel containing the created plugin
        """
        return self.create_with_response({
            "name": name,
            "description": description
        })

    def list_plugins_with_pagination(
        self,
        page: int = 1,
        page_size: int = 20,
        search: Optional[str] = None
    ) -> ResponseModel[Dict[str, Any]]:
        """Get paginated plugin list.

        Args:
            page: Page number
            page_size: Number of items per page
            search: Search keyword

        Returns:
            ResponseModel containing paginated data
        """
        return self.get_list_with_pagination(
            page=page,
            page_size=page_size,
            order_by="id",
            order_desc=True,
            search=search,
            search_fields=["name", "description"]
        )
