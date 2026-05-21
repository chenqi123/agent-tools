"""KV Cache Utilization Scorer - KV缓存利用率评分器

参考 llm-d-inference-scheduler/pkg/epp/framework/plugins/scheduling/scorer/kvcacheutilization
"""

from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import ScorerCategory, ScorerPlugin


class KVCacheUtilizationScorer(ScorerPlugin):
    """
    基于 KV 缓存利用率的评分器

    分数 = 1 - KV缓存使用率
    缓存使用率越低，分数越高，越优先选择
    """

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)

    def initialize(self) -> None:
        logger.info("KVCacheUtilizationScorer initialized")
        super().initialize()

    def shutdown(self) -> None:
        logger.info("KVCacheUtilizationScorer shutdown")
        super().shutdown()

    def category(self) -> ScorerCategory:
        return ScorerCategory.DISTRIBUTION

    def consumes(self) -> dict[str, Any]:
        return {"kv_cache_usage_percent": float}

    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        根据 KV 缓存利用率计算分数

        Args:
            worker_id: 工作器 ID
            context: 评分上下文，需包含 kv_cache_usage_percent

        Returns:
            分数 [0, 1]，缓存利用率越低分数越高
        """
        usage_percent = self._get_kv_cache_usage(worker_id, context)
        # 确保在有效范围内
        usage_percent = max(0.0, min(1.0, usage_percent))
        return 1.0 - usage_percent

    def _get_kv_cache_usage(self, worker_id: str, context: dict[str, Any]) -> float:
        """从上下文中获取 KV 缓存使用率"""
        # 优先从 context 直接获取
        if "kv_cache_usage_percent" in context:
            return context["kv_cache_usage_percent"]

        # 尝试从 metrics 获取
        metrics = context.get("metrics", {})
        if "kv_cache_usage_percent" in metrics:
            return metrics["kv_cache_usage_percent"]
        if "kvcache_usage" in metrics:
            return metrics["kvcache_usage"]

        # 尝试从 worker_info 获取
        worker_info = context.get("worker_info")
        if worker_info:
            if hasattr(worker_info, "kv_cache_usage_percent"):
                return worker_info.kv_cache_usage_percent
            if hasattr(worker_info, "current_load"):
                # 如果没有缓存使用率，使用当前负载作为近似
                return worker_info.current_load / 100.0

        # 尝试从 worker_status 获取
        worker_status = context.get("worker_status")
        if worker_status and hasattr(worker_status, "kv_cache_usage_percent"):
            return worker_status.kv_cache_usage_percent

        # 尝试从 worker 字典获取
        workers = context.get("workers", {})
        if worker_id in workers:
            worker = workers[worker_id]
            if hasattr(worker, "kv_cache_usage_percent"):
                return worker.kv_cache_usage_percent

        return 0.0
