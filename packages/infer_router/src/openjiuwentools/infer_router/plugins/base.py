"""插件基类定义"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any


class ScorerCategory(Enum):
    """
    Scorer 类别枚举，对应 llm-d-inference-scheduler 中的 scorer 分类

    - Affinity: 亲和性评分器，基于缓存命中、会话亲和性等偏好选择
    - Distribution: 分布评分器，基于负载分布进行评分
    - Balance: 平衡评分器，综合考虑多种因素进行平衡
    """

    AFFINITY = "affinity"
    DISTRIBUTION = "distribution"
    BALANCE = "balance"


class PluginBase(ABC):
    """插件基类"""

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        self.name = name
        self.config = config or {}
        self._initialized = False

    @abstractmethod
    def initialize(self) -> None:
        """初始化插件"""
        self._initialized = True

    @abstractmethod
    def shutdown(self) -> None:
        """关闭插件"""
        self._initialized = False

    @property
    def plugin_type(self) -> str:
        """插件类型"""
        return self.__class__.__name__

    @property
    def initialized(self) -> bool:
        """插件是否已初始化"""
        return self._initialized


class ScorerPlugin(PluginBase):
    """
    Scorer 插件基类 - 用于对工作器进行评分

    参考 llm-d-inference-scheduler 的 scheduling.Scorer 接口设计
    """

    @abstractmethod
    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        对工作器进行评分

        Args:
            worker_id: 工作器 ID
            context: 评分上下文，包含请求信息、工作器状态等

        Returns:
            工作器分数（越高越好，范围通常在 [0, 1]）
        """
        pass

    def batch_score(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """
        批量对多个工作器进行评分

        Args:
            worker_ids: 工作器 ID 列表
            context: 评分上下文

        Returns:
            工作器 ID -> 分数 的字典
        """
        results = {}
        for worker_id in worker_ids:
            results[worker_id] = self.score(worker_id, context)
        return results

    def category(self) -> ScorerCategory:
        """
        返回 scorer 的类别

        子类可以重写此方法以指定自己的类别
        """
        return ScorerCategory.BALANCE

    def consumes(self) -> dict[str, Any]:
        """
        返回此 scorer 消费的数据键

        用于声明此 scorer 需要哪些上下文数据
        """
        return {}


class FilterPlugin(PluginBase):
    """
    Filter 插件基类 - 用于过滤工作器

    参考 llm-d-inference-scheduler 的 scheduling.Filter 接口设计
    """

    @abstractmethod
    def filter(self, worker_ids: list[str], context: dict[str, Any]) -> list[str]:
        """
        过滤工作器列表

        Args:
            worker_ids: 待过滤的工作器 ID 列表
            context: 过滤上下文

        Returns:
            过滤后的工作器 ID 列表
        """
        pass


class ScoringContext:
    """
    评分上下文类，封装评分所需的所有信息

    参考 llm-d-inference-scheduler 的 CycleState 和 InferenceRequest
    """

    def __init__(self):
        self.request_id: str | None = None
        self.model: str | None = None
        self.token_ids: list[int] | None = None
        self.prefix_id: str | None = None
        self.estimated_output_tokens: int | None = None
        self.priority: int = 0
        self.extra: dict[str, Any] = {}

    def to_dict(self) -> dict[str, Any]:
        """转换为字典格式"""
        return {
            "request_id": self.request_id,
            "model": self.model,
            "token_ids": self.token_ids,
            "prefix_id": self.prefix_id,
            "estimated_output_tokens": self.estimated_output_tokens,
            "priority": self.priority,
            **self.extra,
        }
