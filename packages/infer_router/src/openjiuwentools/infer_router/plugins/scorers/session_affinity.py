"""Session Affinity Scorer - 会话亲和性评分器

参考 llm-d-inference-scheduler/pkg/epp/framework/plugins/scheduling/scorer/sessionaffinity
"""

from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import ScorerCategory, ScorerPlugin


class SessionAffinityScorer(ScorerPlugin):
    """
    会话亲和性评分器

    如果当前请求属于某个会话，且该会话之前路由到过某个工作器，
    则该工作器获得额外的亲和性分数奖励。
    """

    DEFAULT_AFFINITY_BONUS = 0.5

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)
        self.affinity_bonus = self.config.get("affinity_bonus", self.DEFAULT_AFFINITY_BONUS)

    def initialize(self) -> None:
        logger.info(f"SessionAffinityScorer initialized with affinity_bonus={self.affinity_bonus}")
        super().initialize()

    def shutdown(self) -> None:
        logger.info("SessionAffinityScorer shutdown")
        super().shutdown()

    def category(self) -> ScorerCategory:
        return ScorerCategory.AFFINITY

    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        根据会话亲和性计算分数

        Args:
            worker_id: 工作器 ID
            context: 评分上下文，需包含 session_id 和 affinity_map

        Returns:
            分数 [0, affinity_bonus]，有亲和性则返回 affinity_bonus，否则返回 0
        """
        session_id = context.get("session_id")
        if not session_id:
            return 0.0

        # 获取会话亲和性映射
        affinity_map = self._get_affinity_map(context)
        if not affinity_map:
            return 0.0

        # 检查当前工作器是否与会话相关联
        if session_id in affinity_map:
            affinity_worker = affinity_map[session_id]
            if affinity_worker == worker_id:
                return self.affinity_bonus

        return 0.0

    def _get_affinity_map(self, context: dict[str, Any]) -> dict[str, str]:
        """从上下文中获取会话亲和性映射"""
        # 尝试从 kv_cache_manager 获取
        kv_cache_manager = context.get("kv_cache_manager")
        if kv_cache_manager and hasattr(kv_cache_manager, "get_session_affinity"):
            # 这里需要完整的映射，而不是单个会话
            if hasattr(kv_cache_manager, "_session_affinity"):
                return kv_cache_manager._session_affinity

        # 直接从 context 获取
        return context.get("affinity_map", {})
