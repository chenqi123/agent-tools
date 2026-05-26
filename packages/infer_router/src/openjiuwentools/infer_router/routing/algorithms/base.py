"""路由算法基类"""

from abc import ABC, abstractmethod

from openjiuwentools.infer_router.schemas.agent_hints import RouteHint, WorkerInfo


class LoadBalancingAlgorithm(ABC):
    """负载均衡算法基类"""

    @abstractmethod
    def select_worker(
        self,
        workers: list[WorkerInfo],
        route_hint: RouteHint,
        latency_predictions: dict[str, dict[str, float]] | None = None,
    ) -> WorkerInfo:
        """选择工作器

        Args:
            workers: 工作器列表
            route_hint: 路由提示信息
            latency_predictions: 延迟预测结果 {worker_id: {"ttft": ms, "tpot": ms}}
        """
        pass

    @abstractmethod
    def select_worker_pair(
        self,
        workers: dict[str, WorkerInfo],
        groups: dict[str, list[str]],
        route_hint: RouteHint,
        latency_predictions: dict[str, dict[str, float]] | None = None,
    ) -> tuple[WorkerInfo, WorkerInfo]:
        """选择最佳的prefill-decode工作器对

        Args:
            workers: 所有可用工作器字典（worker_id -> WorkerInfo）
            groups: group字典（group_name -> list[worker_id]）
            route_hint: 路由提示信息
            latency_predictions: 延迟预测结果 {worker_id: {"ttft": ms, "tpot": ms}}
        """
        pass
