import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from loguru import logger

from openjiuwentools.plugins.infer_router.kv_cache.kv_cache import KVCacheManager
from openjiuwentools.plugins.infer_router.schemas.agent_hints import RouteHint


@dataclass
class ScheduledRequest:
    """调度请求数据类"""

    route_hint: RouteHint
    worker_id: str
    arrival_time: float
    priority: int
    estimated_output_tokens: int
    timeout: float = 30.0  # 默认超时时间（秒）
    cancel_event: asyncio.Event | None = None


class SchedulingStrategy(ABC):
    """调度策略抽象基类"""

    @abstractmethod
    def select_next(self, queue: list[ScheduledRequest]) -> ScheduledRequest:
        """选择下一个要执行的请求"""
        pass


class FCFSStrategy(SchedulingStrategy):
    """First-Come-First-Served 策略"""

    def select_next(self, queue: list[ScheduledRequest]) -> ScheduledRequest:
        return min(queue, key=lambda x: x.arrival_time)


class LCFSStrategy(SchedulingStrategy):
    """Last-Come-First-Served 策略"""

    def select_next(self, queue: list[ScheduledRequest]) -> ScheduledRequest:
        return max(queue, key=lambda x: x.arrival_time)


class WSPTStrategy(SchedulingStrategy):
    """Weighted Shortest Processing Time 策略"""

    def select_next(self, queue: list[ScheduledRequest]) -> ScheduledRequest:
        # 权重 = 优先级 / 预期处理时间
        # 这里简化处理，假设处理时间与输出token数成正比
        return max(queue, key=lambda x: x.priority / max(1, x.estimated_output_tokens))


class PriorityQueueStrategy(SchedulingStrategy):
    """优先级队列策略"""

    def select_next(self, queue: list[ScheduledRequest]) -> ScheduledRequest:
        # 优先选择优先级高的请求
        return max(queue, key=lambda x: (x.priority, -x.arrival_time))


class Scheduler:
    """调度系统，应用优先级策略管理请求队列"""

    def __init__(self, kvcache_manager: KVCacheManager, strategy: str = None):
        self.kvcache_manager = kvcache_manager
        self.request_queues: dict[str, list[ScheduledRequest]] = {}  # worker_id -> queue
        self.strategies = {
            "FCFS": FCFSStrategy(),
            "LCFS": LCFSStrategy(),
            "WSPT": WSPTStrategy(),
            "PRIORITY": PriorityQueueStrategy(),
        }
        # 从配置获取默认策略
        from openjiuwentools.plugins.infer_router.config.config import settings

        default_strategy = strategy or settings.default_scheduling_strategy
        self.current_strategy = self.strategies.get(default_strategy, FCFSStrategy())

        # 任务统计
        self.task_stats = {
            "total_tasks": 0,
            "completed_tasks": 0,
            "failed_tasks": 0,
            "timed_out_tasks": 0,
        }

    def set_strategy(self, strategy: str):
        """设置调度策略"""
        if strategy in self.strategies:
            self.current_strategy = self.strategies[strategy]
            logger.info(f"Scheduling strategy changed to {strategy}")
        else:
            logger.warning(f"Unknown strategy {strategy}, using FCFS instead")
            self.current_strategy = FCFSStrategy()

    def schedule(self, route_hint: RouteHint, worker_id: str, timeout: float = 30.0):
        """调度请求到指定工作器"""
        logger.debug(f"Scheduling request {route_hint.request_id} to worker {worker_id}")

        # 创建调度请求
        scheduled_request = ScheduledRequest(
            route_hint=route_hint,
            worker_id=worker_id,
            arrival_time=time.time(),
            priority=route_hint.priority,
            estimated_output_tokens=route_hint.estimated_output_tokens,
            timeout=timeout,
            cancel_event=asyncio.Event(),
        )

        # 初始化工作器队列（如果不存在）
        if worker_id not in self.request_queues:
            self.request_queues[worker_id] = []

        # 添加到队列
        self.request_queues[worker_id].append(scheduled_request)

        # 如果启用了下一轮预填充，预热KV缓存
        if route_hint.next_turn_prefill:
            logger.debug(f"Triggering next turn prefill for request {route_hint.request_id}")
            self._handle_next_turn_prefill(route_hint, worker_id)

        # 记录调度指标
        from openjiuwentools.plugins.infer_router.monitoring import metrics

        metrics.record_scheduled_request(self.current_strategy.__class__.__name__, worker_id)

        # 更新队列大小指标
        metrics.update_queue_size(worker_id, len(self.request_queues[worker_id]))

        # 更新任务统计
        self.task_stats["total_tasks"] += 1

        logger.info(
            f"Request {route_hint.request_id} added to queue for worker {worker_id}. Queue size: {len(self.request_queues[worker_id])}"
        )

    def _handle_next_turn_prefill(self, route_hint: RouteHint, worker_id: str):
        """处理下一轮预填充"""
        # 生成前缀哈希
        prefix_hash = f"prefix-{route_hint.request_id[:8]}"

        # 预热KV缓存
        self.kvcache_manager.warm_cache(prefix_hash, route_hint.model, worker_id)

        # 启动异步预填充任务
        asyncio.create_task(self._perform_async_prefill(route_hint, worker_id, prefix_hash))

    async def _perform_async_prefill(self, route_hint: RouteHint, worker_id: str, prefix_hash: str):
        """执行异步预填充"""
        try:
            logger.debug(
                f"Starting async prefill for request {route_hint.request_id} on worker {worker_id}"
            )

            # 实际实现中，这里应该：
            # 1. 包装原始响应流，累积助手响应文本
            # 2. 构建包含完整对话历史的预填充请求
            # 3. 设置add_generation_prompt=False
            # 4. 设置max_tokens=1以最小化资源消耗

            # 模拟构建预填充请求
            prefill_request = {
                "model": route_hint.model,
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "This is a test response"},
                ],
                "max_tokens": 1,
                "add_generation_prompt": False,
                "temperature": 0.0,
            }

            # 模拟预填充延迟
            await asyncio.sleep(0.1)

            # 记录预填充完成
            logger.debug(
                f"Async prefill completed for request {route_hint.request_id} on worker {worker_id}"
            )
            logger.debug(f"Prefill request: {prefill_request}")

        except Exception as e:
            logger.error(f"Error during async prefill: {e}")

    def get_next_request(self, worker_id: str) -> ScheduledRequest | None:
        """获取下一个要执行的请求"""
        if worker_id not in self.request_queues or not self.request_queues[worker_id]:
            return None

        # 清理超时的请求
        current_time = time.time()
        self.request_queues[worker_id] = [
            req
            for req in self.request_queues[worker_id]
            if current_time - req.arrival_time < req.timeout
        ]

        if not self.request_queues[worker_id]:
            return None

        # 使用当前策略选择下一个请求
        next_request = self.current_strategy.select_next(self.request_queues[worker_id])

        # 从队列中移除
        self.request_queues[worker_id].remove(next_request)

        logger.info(
            f"Dispatching request {next_request.route_hint.request_id} from worker {worker_id} queue. Remaining queue size: {len(self.request_queues[worker_id])}"
        )
        return next_request

    def get_queue_size(self, worker_id: str) -> int:
        """获取指定工作器的队列大小"""
        if worker_id not in self.request_queues:
            return 0
        return len(self.request_queues[worker_id])

    def get_all_queue_sizes(self) -> dict[str, int]:
        """获取所有工作器的队列大小"""
        return {worker_id: len(queue) for worker_id, queue in self.request_queues.items()}

    def cancel_request(self, worker_id: str, request_id: str) -> bool:
        """取消指定的请求"""
        if worker_id not in self.request_queues:
            return False

        for req in self.request_queues[worker_id]:
            if req.route_hint.request_id == request_id:
                if req.cancel_event:
                    req.cancel_event.set()
                self.request_queues[worker_id].remove(req)
                logger.info(f"Cancelled request {request_id} from worker {worker_id} queue")
                return True

        return False

    def get_queue_stats(self, worker_id: str) -> dict:
        """获取队列统计信息"""
        if worker_id not in self.request_queues:
            return {
                "queue_size": 0,
                "avg_priority": 0,
                "avg_estimated_tokens": 0,
                "oldest_request_age": 0,
            }

        queue = self.request_queues[worker_id]
        if not queue:
            return {
                "queue_size": 0,
                "avg_priority": 0,
                "avg_estimated_tokens": 0,
                "oldest_request_age": 0,
            }

        current_time = time.time()
        avg_priority = sum(req.priority for req in queue) / len(queue)
        avg_estimated_tokens = sum(req.estimated_output_tokens for req in queue) / len(queue)
        oldest_request_age = current_time - min(req.arrival_time for req in queue)

        return {
            "queue_size": len(queue),
            "avg_priority": avg_priority,
            "avg_estimated_tokens": avg_estimated_tokens,
            "oldest_request_age": oldest_request_age,
        }

    def get_stats(self) -> dict:
        """获取调度器统计信息"""
        total_queue_size = sum(len(queue) for queue in self.request_queues.values())

        return {
            "total_tasks": self.task_stats["total_tasks"],
            "completed_tasks": self.task_stats["completed_tasks"],
            "failed_tasks": self.task_stats["failed_tasks"],
            "timed_out_tasks": self.task_stats["timed_out_tasks"],
            "total_queue_size": total_queue_size,
            "active_workers": len(self.request_queues),
            "current_strategy": self.current_strategy.__class__.__name__,
        }

    def mark_task_completed(self):
        """标记任务完成"""
        self.task_stats["completed_tasks"] += 1

    def mark_task_failed(self):
        """标记任务失败"""
        self.task_stats["failed_tasks"] += 1

    def mark_task_timed_out(self):
        """标记任务超时"""
        self.task_stats["timed_out_tasks"] += 1
