"""Queue Depth Scorer (CGO版本) - 通过cgo调用Go实现的队列深度评分器

参考 llm-d-inference-scheduler/pkg/epp/framework/plugins/scheduling/scorer/queuedepth

使用cgo将Go的QueueScorer封装为Python可用的插件
"""

import ctypes
import json
import os
from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import ScorerCategory, ScorerPlugin


class QueueDepthScorerCGO(ScorerPlugin):
    """
    通过CGO调用Go实现的队列深度评分器

    基于等待队列的深度进行评分，队列越短得分越高。
    这是对Go版本QueueScorer的直接封装，保持算法一致性。
    """

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)
        self._lib = None
        self._lib_path = self.config.get("lib_path", self._find_library())

    def _find_library(self) -> str:
        """查找共享库路径（在 agent-tools 中编译）"""
        # 获取当前文件目录（scorers 目录）
        scorers_dir = os.path.dirname(__file__)
        # 获取包根目录
        package_dir = os.path.dirname(os.path.dirname(os.path.dirname(scorers_dir)))

        # 尝试多个可能的路径（优先查找 agent-tools 内部编译的库）
        possible_paths = [
            # agent-tools/go/scorers/ 目录
            os.path.join(package_dir, "go", "scorers", "libscorers.so"),
            os.path.join(package_dir, "go", "scorers", "libscorers.dll"),
            # scorers 目录
            os.path.join(scorers_dir, "libscorers.so"),
            os.path.join(scorers_dir, "libscorers.dll"),
            # 根目录
            os.path.join(package_dir, "libscorers.so"),
            os.path.join(package_dir, "libscorers.dll"),
            # 系统路径
            "./libscorers.so",
            "./libscorers.dll",
            "/usr/local/lib/libscorers.so",
        ]

        for path in possible_paths:
            expanded_path = os.path.expanduser(path)
            if os.path.exists(expanded_path):
                return expanded_path

        # 返回默认名称，让系统查找
        return "libscorers.so"

    def initialize(self) -> None:
        """初始化CGO库"""
        if self._lib is not None:
            logger.info("CGO QueueDepthScorer already initialized")
            super().initialize()
            return

        try:
            # 加载共享库
            self._lib = ctypes.CDLL(self._lib_path)

            # 设置函数签名
            # QueueScorerScoreJSON(input: char*) -> char*
            self._lib.QueueScorerScoreJSON.argtypes = [ctypes.c_char_p]
            self._lib.QueueScorerScoreJSON.restype = ctypes.c_char_p

            # QueueScorerFreeString(str: char*) -> void
            self._lib.QueueScorerFreeString.argtypes = [ctypes.c_char_p]
            self._lib.QueueScorerFreeString.restype = None

            # QueueScorerCategory() -> char*
            self._lib.QueueScorerCategory.argtypes = []
            self._lib.QueueScorerCategory.restype = ctypes.c_char_p

            logger.info(f"CGO QueueDepthScorer initialized with library: {self._lib_path}")
        except Exception as e:
            logger.error(f"Failed to initialize CGO QueueDepthScorer: {e}")
            self._lib = None
            raise

        super().initialize()

    def shutdown(self) -> None:
        """关闭CGO库"""
        if self._lib is not None:
            logger.info("CGO QueueDepthScorer shutdown")
            # C库不需要显式卸载，由操作系统管理
            self._lib = None
        super().shutdown()

    def category(self) -> ScorerCategory:
        """返回评分器类别"""
        if self._lib is None:
            return ScorerCategory.DISTRIBUTION

        try:
            result = self._lib.QueueScorerCategory()
            category_str = ctypes.string_at(result).decode("utf-8")
            self._lib.QueueScorerFreeString(result)

            if category_str == "Affinity":
                return ScorerCategory.AFFINITY
            elif category_str == "Distribution":
                return ScorerCategory.DISTRIBUTION
            else:
                return ScorerCategory.BALANCE
        except Exception as e:
            logger.warning(f"Failed to get category from CGO: {e}")
            return ScorerCategory.DISTRIBUTION

    def _call_go_scorer(self, workers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """调用Go实现的评分函数"""
        if self._lib is None:
            raise RuntimeError("CGO library not initialized")

        # 构建输入JSON
        input_data = [{"worker_id": w["worker_id"], "queue_size": w["queue_size"]} for w in workers]
        input_json = json.dumps(input_data).encode("utf-8")

        # 调用Go函数
        result_ptr = self._lib.QueueScorerScoreJSON(ctypes.c_char_p(input_json))

        try:
            # 获取结果
            result_json = ctypes.string_at(result_ptr).decode("utf-8")
            return json.loads(result_json)
        finally:
            # 释放内存
            self._lib.QueueScorerFreeString(result_ptr)

    def _get_queue_size(self, worker_id: str, context: dict[str, Any]) -> int:
        """从上下文中获取队列大小"""
        # 优先从 worker_info 获取
        worker_info = context.get("worker_info")
        if worker_info and hasattr(worker_info, "queue_depth"):
            return worker_info.queue_depth
        if worker_info and hasattr(worker_info, "waiting_queue_size"):
            return worker_info.waiting_queue_size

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
            if hasattr(worker, "waiting_queue_size"):
                return worker.waiting_queue_size

        return 0

    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        根据队列深度计算分数（单个工作器）

        Args:
            worker_id: 工作器 ID
            context: 评分上下文，需包含队列深度信息

        Returns:
            分数 [0, 1]，队列越短分数越高
        """
        queue_size = self._get_queue_size(worker_id, context)

        # 如果CGO库未加载，使用本地降级实现
        if self._lib is None:
            logger.warning("CGO library not available, using fallback implementation")
            return self._fallback_score(queue_size, context)

        # 调用CGO实现
        workers = [{"worker_id": worker_id, "queue_size": queue_size}]
        results = self._call_go_scorer(workers)

        if results and len(results) > 0:
            return results[0]["score"]

        return 0.0

    def batch_score(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """
        批量评分（使用CGO实现获得更好性能）

        Args:
            worker_ids: 工作器 ID 列表
            context: 评分上下文

        Returns:
            工作器 ID -> 分数 的字典
        """
        # 如果CGO库未加载，调用父类实现（逐个评分）
        if self._lib is None:
            logger.warning("CGO library not available, using fallback batch_score")
            return super().batch_score(worker_ids, context)

        # 构建工作器队列信息
        workers = []
        for worker_id in worker_ids:
            queue_size = self._get_queue_size(worker_id, context)
            workers.append({"worker_id": worker_id, "queue_size": queue_size})

        # 调用CGO实现
        results = self._call_go_scorer(workers)

        # 转换结果格式
        scores = {}
        for result in results:
            scores[result["worker_id"]] = result["score"]

        return scores

    def _fallback_score(self, queue_size: int, context: dict[str, Any]) -> float:
        """
        降级评分实现（当CGO库不可用时使用）

        实现与Go版本相同的算法：
        - 找到所有工作器中的最小和最大队列大小
        - score = (maxQueueSize - queueSize) / (maxQueueSize - minQueueSize)
        - 如果所有队列大小相同，返回1.0
        """
        workers = context.get("workers", {})

        # 找到最小和最大队列大小
        queue_sizes = []
        for worker_id, _worker in workers.items():
            qs = self._get_queue_size(worker_id, context)
            queue_sizes.append(qs)

        if not queue_sizes:
            return 1.0

        min_queue = min(queue_sizes)
        max_queue = max(queue_sizes)

        if max_queue == min_queue:
            return 1.0

        return float(max_queue - queue_size) / float(max_queue - min_queue)
