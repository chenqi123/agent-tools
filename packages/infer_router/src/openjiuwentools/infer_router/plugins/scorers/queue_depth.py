"""Queue Depth Scorer - 队列深度评分器

参考 llm-d-inference-scheduler/pkg/epp/framework/plugins/scheduling/scorer/queuedepth
"""

from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import ScorerCategory, ScorerPlugin


class QueueDepthScorer(ScorerPlugin):
    """
    队列深度评分器

    基于等待队列的深度进行评分，队列越短得分越高。
    支持配置指数衰减或线性衰减策略。
    """

    DEFAULT_DECAY_TYPE = "linear"  # 可选: "linear", "exponential"
    DEFAULT_SCALE = 100.0

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)
        self.decay_type = self.config.get("decay_type", self.DEFAULT_DECAY_TYPE).lower()
        self.scale = self.config.get("scale", self.DEFAULT_SCALE)

        if self.decay_type not in ["linear", "exponential"]:
            logger.warning(f"Unknown decay_type '{self.decay_type}', using 'linear'")
            self.decay_type = "linear"

    def initialize(self) -> None:
        logger.info(
            f"QueueDepthScorer initialized with decay_type={self.decay_type}, scale={self.scale}"
        )
        super().initialize()

    def shutdown(self) -> None:
        logger.info("QueueDepthScorer shutdown")
        super().shutdown()

    def category(self) -> ScorerCategory:
        return ScorerCategory.DISTRIBUTION

    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        根据队列深度计算分数

        Args:
            worker_id: 工作器 ID
            context: 评分上下文，需包含队列深度信息

        Returns:
            分数 [0, 1]，队列越短分数越高
        """
        queue_depth = self._get_queue_depth(worker_id, context)

        if self.decay_type == "exponential":
            # 指数衰减：score = exp(-queue_depth / scale)
            import math

            return math.exp(-queue_depth / self.scale)
        else:
            # 线性衰减：score = max(0, 1 - queue_depth / scale)
            return max(0.0, 1.0 - queue_depth / self.scale)

    def _get_queue_depth(self, worker_id: str, context: dict[str, Any]) -> int:
        """从上下文中获取队列深度"""
        # 优先从 worker_info 获取
        worker_info = context.get("worker_info")
        if worker_info and hasattr(worker_info, "queue_depth"):
            return worker_info.queue_depth

        # 尝试从 metrics 获取
        metrics = context.get("metrics", {})
        if "waiting_queue_size" in metrics:
            return metrics["waiting_queue_size"]
        if "queue_depth" in metrics:
            return metrics["queue_depth"]

        # 尝试从 worker_status 获取
        worker_status = context.get("worker_status")
        if worker_status:
            if hasattr(worker_status, "queue_depth"):
                return worker_status.queue_depth
            if hasattr(worker_status, "waiting_queue_size"):
                return worker_status.waiting_queue_size

        # 尝试从 worker 字典获取
        workers = context.get("workers", {})
        if worker_id in workers:
            worker = workers[worker_id]
            if hasattr(worker, "queue_depth"):
                return worker.queue_depth

        return 0
