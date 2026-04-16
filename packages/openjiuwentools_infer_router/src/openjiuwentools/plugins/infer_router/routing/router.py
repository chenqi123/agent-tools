from loguru import logger

from openjiuwentools.plugins.infer_router.config.config import settings
from openjiuwentools.plugins.infer_router.kv_cache.kv_cache import KVCacheManager
from openjiuwentools.plugins.infer_router.monitoring.monitoring import metrics
from openjiuwentools.plugins.infer_router.schedule.scheduler import Scheduler
from openjiuwentools.plugins.infer_router.schemas.agent_hints import RouteHint, WorkerInfo
from openjiuwentools.plugins.infer_router.worker.worker_manager import WorkerManager


class LoadBalancingAlgorithm:
    """负载均衡算法基类"""

    def select_worker(self, workers: list[WorkerInfo], route_hint: RouteHint) -> WorkerInfo:
        """选择工作器"""
        pass


class WeightedRoundRobinAlgorithm(LoadBalancingAlgorithm):
    """加权轮询算法"""

    def __init__(self):
        self.current_index = -1
        self.current_weight = 0

    def select_worker(self, workers: list[WorkerInfo], route_hint: RouteHint) -> WorkerInfo:
        # 基于负载计算权重，负载越低权重越高
        weights = [100 - worker.current_load for worker in workers]
        total_weight = sum(weights)

        if total_weight == 0:
            return workers[0]

        while True:
            self.current_index = (self.current_index + 1) % len(workers)
            if self.current_index == 0:
                self.current_weight -= min(self.current_weight, total_weight)
                if self.current_weight <= 0:
                    self.current_weight = weights[self.current_index]
                    if self.current_weight > 0:
                        return workers[self.current_index]
            else:
                if weights[self.current_index] > self.current_weight:
                    return workers[self.current_index]


class LeastConnectionAlgorithm(LoadBalancingAlgorithm):
    """最小连接数算法"""

    def select_worker(self, workers: list[WorkerInfo], route_hint: RouteHint) -> WorkerInfo:
        # 选择负载最低的工作器
        return min(workers, key=lambda w: w.current_load)


class KVCacheAwareAlgorithm(LoadBalancingAlgorithm):
    """KV Cache 感知算法"""

    def __init__(self, kv_cache_manager: KVCacheManager):
        self.kv_cache_manager = kv_cache_manager
        self.cache_weight = 0.4
        self.load_weight = 0.3
        self.memory_weight = 0.2
        self.priority_weight = 0.1
        self.temperature = 0.0  # 0.0表示贪心选择，大于0表示Softmax采样

    def select_worker(self, workers: list[WorkerInfo], route_hint: RouteHint) -> WorkerInfo:
        """选择工作器，考虑 KV Cache 匹配度

        Args:
            workers: 工作器列表
            route_hint: 路由提示

        Returns:
            选中的工作器
        """
        scored_workers = []

        for worker in workers:
            score = 0.0

            # 负载因子 (越低越好)
            load_factor = 1 - (worker.current_load / 100)
            score += load_factor * self.load_weight

            # 内存因子 (越高越好)
            memory_factor = min(worker.available_memory / (1000000 * 2), 1.0)
            score += memory_factor * self.memory_weight

            # 优先级因子 (优先级越高越好)
            priority_factor = route_hint.priority / 10
            score += priority_factor * self.priority_weight

            # 缓存匹配分数 (越高越好)
            cache_score = self._calculate_cache_score(worker, route_hint)
            score += cache_score * self.cache_weight

            # 计算综合分数
            total_score = score
            scored_workers.append((worker, total_score))

        # 选择工作器
        if self.temperature <= 0.0:
            # 贪心选择：选择分数最高的工作器
            return self._greedy_selection(scored_workers)
        else:
            # Softmax采样：基于分数概率分布进行采样
            return self._softmax_selection(scored_workers)

    def _calculate_cache_score(self, worker: WorkerInfo, route_hint: RouteHint) -> float:
        """计算缓存匹配分数

        Args:
            worker: 工作器信息
            route_hint: 路由提示

        Returns:
            缓存匹配分数 (0-1)
        """
        if not route_hint.estimated_output_tokens:
            return 0.0

        # 模拟token IDs（实际实现中应该从请求中提取）
        token_ids = list(range(route_hint.estimated_output_tokens))
        prefix_hash = self.kv_cache_manager.compute_prefix_hash(token_ids)

        # 检查工作器是否有匹配的前缀
        workers_with_prefix = self.kv_cache_manager.get_workers_with_prefix(prefix_hash)

        if worker.worker_id in workers_with_prefix:
            return 1.0

        return 0.0

    def _greedy_selection(self, scored_workers: list[tuple[WorkerInfo, float]]) -> WorkerInfo:
        """贪心选择：选择分数最高的工作器

        Args:
            scored_workers: 带分数的工作器列表

        Returns:
            选中的工作器
        """
        if not scored_workers:
            raise ValueError("No workers available")

        # 按分数降序排序
        scored_workers.sort(key=lambda x: x[1], reverse=True)

        # 获取最高分
        highest_score = scored_workers[0][1]

        # 找出所有分数等于最高分的工作器（平局）
        tie_workers = [worker for worker, score in scored_workers if score == highest_score]

        if len(tie_workers) == 1:
            # 只有一个最高分工作器，直接返回
            return tie_workers[0]
        else:
            # 平局处理：选择负载最低的工作器
            return self._break_tie(tie_workers)

    def _softmax_selection(self, scored_workers: list[tuple[WorkerInfo, float]]) -> WorkerInfo:
        """Softmax采样：基于分数概率分布进行采样

        Args:
            scored_workers: 带分数的工作器列表

        Returns:
            选中的工作器
        """
        import math
        import random

        if not scored_workers:
            raise ValueError("No workers available")

        # 计算Softmax概率
        scores = [score for _, score in scored_workers]
        max_score = max(scores)

        # 计算指数并求和
        exp_scores = [math.exp((score - max_score) / self.temperature) for score in scores]
        sum_exp = sum(exp_scores)

        # 计算概率分布
        probabilities = [exp / sum_exp for exp in exp_scores]

        # 根据概率分布选择工作器
        workers = [worker for worker, _ in scored_workers]
        selected_worker = random.choices(workers, weights=probabilities, k=1)[0]

        return selected_worker

    def _break_tie(self, workers: list[WorkerInfo]) -> WorkerInfo:
        """平局处理：选择负载最低的工作器

        Args:
            workers: 平局的工作器列表

        Returns:
            选中的工作器
        """
        if not workers:
            raise ValueError("No workers available")

        # 选择负载最低的工作器
        return min(workers, key=lambda w: w.current_load)


class WeightedLeastConnectionAlgorithm(LoadBalancingAlgorithm):
    """加权最小连接数算法"""

    def select_worker(self, workers: list[WorkerInfo], route_hint: RouteHint) -> WorkerInfo:
        # 基于负载和内存计算综合权重
        scored_workers = []
        for worker in workers:
            # 负载因子 (越低越好)
            load_factor = worker.current_load / 100

            # 内存因子 (越高越好)
            memory_factor = worker.available_memory / (1000000 * 2)  # 假设总内存为2GB

            # 优先级因子 (优先级越高，越优先分配到负载低的节点)
            priority_factor = route_hint.priority / 10

            # 预期输出长度因子 (输出越长，越优先分配到内存充足的节点)
            output_length_factor = route_hint.estimated_output_tokens / 1000

            # 缓存匹配因子 (如果有缓存匹配，加分)
            cache_factor = (
                0.2
                if any(prefix in worker.cached_prefixes for prefix in ["prefix-1", "prefix-2"])
                else 0
            )

            # GPU利用率因子 (假设通过其他方式获取，这里模拟)
            gpu_utilization_factor = 0.8  # 模拟GPU利用率为20%

            # 网络延迟因子 (假设通过其他方式获取，这里模拟)
            network_latency_factor = 0.9  # 模拟网络延迟较低

            # 综合评分
            score = (
                (1 - load_factor) * 0.3
                + memory_factor * 0.2
                + priority_factor * 0.15
                + output_length_factor * 0.1
                + cache_factor * 0.1
                + gpu_utilization_factor * 0.1
                + network_latency_factor * 0.05
            )

            scored_workers.append((worker, score))

        # 选择分数最高的工作器
        return max(scored_workers, key=lambda x: x[1])[0]


class Router:
    """路由决策层，基于路由提示和KV缓存状态选择最佳推理服务节点"""

    def __init__(
        self, scheduler: Scheduler, kvcache_manager: KVCacheManager, worker_manager: WorkerManager
    ):
        self.scheduler = scheduler
        self.kvcache_manager = kvcache_manager
        self.worker_manager = worker_manager

        # 初始化负载均衡算法
        self.algorithms = {
            "weighted_round_robin": WeightedRoundRobinAlgorithm(),
            "least_connection": LeastConnectionAlgorithm(),
            "weighted": WeightedLeastConnectionAlgorithm(),
            "kv_cache_aware": KVCacheAwareAlgorithm(kvcache_manager),
        }
        self.current_algorithm = self.algorithms.get(
            settings.load_balancing_algorithm, KVCacheAwareAlgorithm(kvcache_manager)
        )

    def set_algorithm(self, algorithm_name: str):
        """设置负载均衡算法"""
        if algorithm_name in self.algorithms:
            self.current_algorithm = self.algorithms[algorithm_name]
            logger.info(f"Load balancing algorithm changed to {algorithm_name}")
        else:
            logger.warning(f"Unknown algorithm {algorithm_name}, using kv_cache_aware instead")
            self.current_algorithm = KVCacheAwareAlgorithm(self.kvcache_manager)

    def _check_session_affinity(self, session_id: str | None) -> str | None:
        """检查会话亲和性

        Args:
            session_id: 会话 ID

        Returns:
            工作器 ID 或 None

        """
        if not session_id:
            return None

        affinity_worker = self.kvcache_manager.get_session_affinity(session_id)
        if not affinity_worker:
            return None

        worker = self.worker_manager.get_worker(affinity_worker)
        if not worker:
            return None

        status = self.worker_manager.get_worker_status(affinity_worker)
        if not status or not status.is_healthy:
            return None

        logger.info(f"Session affinity: routing to {affinity_worker}")
        return affinity_worker

    def _find_cache_aware_worker(
        self, token_ids: list[int] | None, model: str, session_id: str | None
    ) -> str | None:
        """查找缓存感知的工作器

        Args:
            token_ids: token ID 列表
            model: 模型名称
            session_id: 会话 ID

        Returns:
            工作器 ID 或 None

        """
        if not token_ids:
            return None

        best_worker = self.kvcache_manager.get_best_worker_for_prefix(
            token_ids=token_ids,
            model=model,
        )

        if not best_worker:
            return None

        status = self.worker_manager.get_worker_status(best_worker)
        if not status or not status.is_healthy:
            return None

        logger.info(f"KV Cache aware routing: selected {best_worker}")
        if session_id:
            self.kvcache_manager.set_session_affinity(session_id, best_worker)
        return best_worker

    def route(
        self,
        route_hint: RouteHint,
        token_ids: list[int] | None = None,
        session_id: str | None = None,
    ) -> str:
        """路由决策逻辑

        Args:
            route_hint: 路由提示
            token_ids: token ID 列表（用于 KV Cache 匹配）
            session_id: 会话 ID（用于会话亲和性）

        Returns:
            工作器 ID

        """
        logger.debug(
            f"Routing request {route_hint.request_id} with hint: {route_hint.model_dump()}"
        )

        # 1. 解析 jiuwenext.agent_hints
        logger.debug(
            f"Step 1: Parsed agent hints - priority={route_hint.priority}, estimated_output_tokens={route_hint.estimated_output_tokens}"
        )

        # 2. 转换为 RoutingHints
        logger.debug(
            f"Step 2: Converted to routing hints - request_id={route_hint.request_id}, model={route_hint.model}"
        )

        # 3. 检查会话亲和性
        logger.debug(f"Step 3: Checking session affinity for session_id={session_id}")
        affinity_worker = self._check_session_affinity(session_id)
        if affinity_worker:
            logger.debug(f"Step 3: Session affinity matched - routing to {affinity_worker}")
            return affinity_worker

        # 4. 如果提供了 token_ids，使用 KV Cache 感知路由
        logger.debug(f"Step 4: KV Cache aware routing with token_ids={token_ids}")
        cache_worker = self._find_cache_aware_worker(token_ids, route_hint.model, session_id)
        if cache_worker:
            logger.debug(f"Step 4: KV Cache aware routing matched - selected {cache_worker}")
            return cache_worker

        # 5. 获取健康的工作器列表
        logger.debug(f"Step 5: Getting healthy workers for model {route_hint.model}")
        eligible_workers = self.worker_manager.get_healthy_workers(route_hint.model)

        if not eligible_workers:
            logger.error(f"No healthy workers available for model {route_hint.model}")
            raise ValueError(f"No healthy workers available for model {route_hint.model}")

        # 6. 使用当前负载均衡算法选择工作器
        logger.debug(
            f"Step 6: Selecting worker using {self.current_algorithm.__class__.__name__} algorithm"
        )
        best_worker = self.current_algorithm.select_worker(eligible_workers, route_hint)

        # 7. 设置会话亲和性
        if session_id:
            logger.debug(
                f"Step 7: Setting session affinity for session_id={session_id} to {best_worker.worker_id}"
            )
            self.kvcache_manager.set_session_affinity(session_id, best_worker.worker_id)

        # 8. 记录路由指标
        logger.debug(f"Step 8: Recording routing metrics for worker {best_worker.worker_id}")
        metrics.record_routed_request(best_worker.worker_id, route_hint.model)

        logger.info(f"Selected worker {best_worker.worker_id} for request {route_hint.request_id}")
        return best_worker.worker_id
