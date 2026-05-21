"""Load Aware Scorer - 基于负载的评分器

参考 llm-d-inference-scheduler/pkg/epp/framework/plugins/scheduling/scorer/loadaware
"""

from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import ScorerCategory, ScorerPlugin


class LoadAwareScorer(ScorerPlugin):
    """
    基于负载的评分器

    Pod 队列中没有等待请求时得分为 0.5
    队列中有请求时得分在 0.5 到 0 之间
    当队列中的请求数等于阈值时，得分为 0
    """

    DEFAULT_THRESHOLD = 128

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)
        self.threshold = self.config.get("threshold", self.DEFAULT_THRESHOLD)
        if self.threshold <= 0:
            self.threshold = self.DEFAULT_THRESHOLD
            logger.warning(
                f"Queue threshold {self.threshold} should be positive, using default {self.DEFAULT_THRESHOLD}"
            )

    def initialize(self) -> None:
        logger.info(f"LoadAwareScorer initialized with threshold={self.threshold}")
        super().initialize()

    def shutdown(self) -> None:
        logger.info("LoadAwareScorer shutdown")
        super().shutdown()

    def category(self) -> ScorerCategory:
        return ScorerCategory.DISTRIBUTION

    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        根据工作器队列深度计算分数

        Args:
            worker_id: 工作器 ID
            context: 评分上下文，需包含 worker_info 或 queue_depth

        Returns:
            分数 [0, 0.5]，队列越短分数越高
        """
        # 获取队列深度
        queue_depth = self._get_queue_depth(worker_id, context)

        if queue_depth == 0:
            return 0.5
        else:
            # 限制队列深度不超过阈值
            limited_depth = min(queue_depth, self.threshold)
            return 0.5 * (1.0 - (limited_depth / self.threshold))

    def _get_queue_depth(self, worker_id: str, context: dict[str, Any]) -> int:
        """从上下文中获取队列深度"""
        # 优先从 worker_info 获取
        worker_info = context.get("worker_info")
        if worker_info and hasattr(worker_info, "queue_depth"):
            return worker_info.queue_depth

        # 尝试从 worker_status 获取
        worker_status = context.get("worker_status")
        if worker_status and hasattr(worker_status, "queue_depth"):
            return worker_status.queue_depth

        # 尝试从 metrics 获取
        metrics = context.get("metrics", {})
        if "queue_depth" in metrics:
            return metrics["queue_depth"]

        # 尝试从 worker 字典获取
        workers = context.get("workers", {})
        if worker_id in workers:
            worker = workers[worker_id]
            if hasattr(worker, "queue_depth"):
                return worker.queue_depth

        return 0
