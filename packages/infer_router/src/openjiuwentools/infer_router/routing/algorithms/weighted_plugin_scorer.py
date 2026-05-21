"""Weighted Plugin Scorer Algorithm - 基于 WeightedCompositeScorer 的负载均衡算法

参考 llm-d-inference-scheduler 的 runScorerPlugins 实现，
调用多个 scorer plugin 进行评分，根据综合分数选择最优工作器。

评分算法：
综合得分 = Σ(各个 scorer 的分数 × scorer 的权重) / 总权重

所有 scorer 的分数会先被限制在 [0, 1] 范围内。
"""

import time
from typing import Any

from loguru import logger

from openjiuwentools.infer_router.kv_cache.kv_cache import KVCacheManager
from openjiuwentools.infer_router.plugins.scorers import WeightedCompositeScorer
from openjiuwentools.infer_router.routing.algorithms.base import LoadBalancingAlgorithm
from openjiuwentools.infer_router.schemas.agent_hints import RouteHint, WorkerInfo


class WeightedPluginScorerAlgorithm(LoadBalancingAlgorithm):
    """基于 WeightedCompositeScorer 的负载均衡算法"""

    def __init__(
        self,
        scorer_config: dict[str, Any] | None = None,
        kv_cache_manager: KVCacheManager | None = None,
    ):
        """
        初始化算法

        Args:
            scorer_config: scorer 配置，包含 scorers 列表和 debug 选项
            kv_cache_manager: KV 缓存管理器（可选，用于构建上下文）
        """
        self.kv_cache_manager = kv_cache_manager
        self.scorer_config = scorer_config or {}

        # 初始化组合评分器
        self.composite_scorer: WeightedCompositeScorer | None = None
        self._initialize_scorer()

    def _initialize_scorer(self):
        """初始化组合评分器"""
        try:
            self.composite_scorer = WeightedCompositeScorer(
                name="weighted_plugin_scorer",
                config=self.scorer_config,
            )
            self.composite_scorer.initialize()
            logger.info(
                f"[ALGO: WPSA] WeightedCompositeScorer initialized with {len(self.composite_scorer.get_scorers())} scorers"
            )
        except Exception as e:
            logger.error(f"[ALGO: WPSA] Failed to initialize composite scorer: {e}")
            self.composite_scorer = None

    def _build_context(
        self,
        workers: dict[str, WorkerInfo],
        route_hint: RouteHint,
        latency_predictions: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        """构建评分上下文

        Args:
            workers: 工作器字典
            route_hint: 路由提示
            latency_predictions: 延迟预测结果 {worker_id: {"ttft": ms, "tpot": ms}}
        """
        context: dict[str, Any] = {}

        # 添加请求信息
        context["request"] = {
            "request_id": route_hint.request_id,
            "model": route_hint.model,
            "token_ids": route_hint.token_ids,
            "prefix_id": route_hint.prefix_id,
            "estimated_output_tokens": route_hint.estimated_output_tokens,
            "total_requests": route_hint.total_requests,
            "priority": route_hint.priority,
            "iat": route_hint.iat,
        }

        # 添加工作器信息
        workers_data = {}
        for worker_id, worker_info in workers.items():
            workers_data[worker_id] = {
                "worker_id": worker_id,
                "queue_depth": worker_info.queue_depth,
                "current_load": worker_info.current_load,
                "running_requests": worker_info.running_requests,
                "worker_type": worker_info.worker_type.value if worker_info.worker_type else None,
                "group": worker_info.group,
                "kv_cache_usage_percent": getattr(worker_info, "kv_cache_usage_percent", 0.0),
                "context_length": len(route_hint.token_ids) if route_hint.token_ids else 0,
                "match_blocks": 0,
                "total_blocks": 0,
                "latency": getattr(worker_info, "latency", 0),
                "lru_position": getattr(worker_info, "lru_position", -1),
                "is_cold_request": False,
                "active_models": {},
                "waiting_models": {},
                "max_active_models": getattr(worker_info, "max_active_models", 0),
                "target_model": route_hint.model,
                "extra": {},
            }

        context["workers"] = workers_data
        context["worker_info"] = workers

        # 添加延迟预测结果
        if latency_predictions:
            context["latency_predictions"] = latency_predictions
            logger.debug(
                f"[ALGO: WPSA] Added latency predictions for {len(latency_predictions)} workers"
            )

        # 如果有 KV 缓存管理器，添加缓存匹配信息
        if self.kv_cache_manager and route_hint.token_ids:
            try:
                overlap_scores = self.kv_cache_manager.find_matches(
                    token_ids=route_hint.token_ids,
                    model=route_hint.model,
                )
                context["overlap_scores"] = overlap_scores

                # 更新工作器的匹配块数
                for worker_id, overlap in overlap_scores.items():
                    if worker_id in workers_data:
                        workers_data[worker_id]["match_blocks"] = overlap
                        workers_data[worker_id]["total_blocks"] = len(route_hint.token_ids)
            except Exception as e:
                logger.warning(f"[ALGO: WPSA] Failed to get KV cache matches: {e}")

        return context

    def select_worker(
        self,
        workers: list[WorkerInfo],
        route_hint: RouteHint,
        latency_predictions: dict[str, dict[str, float]] | None = None,
    ) -> WorkerInfo:
        """选择工作器（单个工作器模式）"""
        if not workers:
            raise ValueError("[ALGO: WPSA] No workers available")

        t0 = time.perf_counter()

        # 构建工作器字典
        workers_dict = {w.worker_id: w for w in workers}

        # 构建评分上下文
        context = self._build_context(workers_dict, route_hint, latency_predictions)

        # 获取工作器 ID 列表
        worker_ids = [w.worker_id for w in workers]

        # 使用组合评分器进行评分
        if self.composite_scorer:
            scores = self.composite_scorer.batch_score(worker_ids, context)
        else:
            scores = self._fallback_score(workers)

        # 选择分数最高的工作器
        best_worker_id = max(scores, key=scores.get)
        best_score = scores[best_worker_id]

        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000

        logger.info(
            f"[ALGO: WPSA] Selected worker: {best_worker_id}, score={best_score:.4f}, "
            f"time={total_ms:.2f}ms"
        )

        return workers_dict[best_worker_id]

    def select_worker_pair(
        self,
        workers: dict[str, WorkerInfo],
        groups: dict[str, list[str]],
        route_hint: RouteHint,
        latency_predictions: dict[str, dict[str, float]] | None = None,
    ) -> tuple[WorkerInfo, WorkerInfo]:
        """选择最佳的 prefill-decode 工作器对"""
        from openjiuwentools.infer_router.schemas.agent_hints import WorkerType

        logger.info(f"[ALGO: WPSA] Starting worker pair selection for {len(groups)} groups")

        if not groups:
            raise ValueError("[ALGO: WPSA] No groups available")

        t0 = time.perf_counter()

        # 构建评分上下文（包含延迟预测）
        context = self._build_context(workers, route_hint, latency_predictions)

        best_pair = None
        best_score = float("-inf")

        for group_name, worker_ids in groups.items():
            workers_in_group = [workers[wid] for wid in worker_ids if wid in workers]

            prefill_workers = [
                w
                for w in workers_in_group
                if w.worker_type in (WorkerType.PREFILL, WorkerType.COMBINED)
            ]
            decode_workers = [
                w
                for w in workers_in_group
                if w.worker_type in (WorkerType.DECODE, WorkerType.COMBINED)
            ]

            if not prefill_workers or not decode_workers:
                continue

            # 为 prefill 和 decode 工作器分别评分
            prefill_ids = [w.worker_id for w in prefill_workers]
            decode_ids = [w.worker_id for w in decode_workers]

            if self.composite_scorer:
                prefill_scores = self.composite_scorer.batch_score(prefill_ids, context)
                decode_scores = self.composite_scorer.batch_score(decode_ids, context)
            else:
                prefill_scores = self._fallback_score(prefill_workers)
                decode_scores = self._fallback_score(decode_workers)

            # 选择每个类型中分数最高的工作器
            prefill_best_id = max(prefill_scores, key=prefill_scores.get)
            decode_best_id = max(decode_scores, key=decode_scores.get)

            prefill_best_score = prefill_scores[prefill_best_id]
            decode_best_score = decode_scores[decode_best_id]

            # 使用调和平均数作为组合分数
            if prefill_best_score + decode_best_score > 0:
                average_score = (2 * prefill_best_score * decode_best_score) / (
                    prefill_best_score + decode_best_score
                )
            else:
                average_score = 0.0

            logger.info(
                f"[ALGO: WPSA] Group {group_name}: prefill={prefill_best_id}({prefill_best_score:.4f}), "
                f"decode={decode_best_id}({decode_best_score:.4f}), avg_score={average_score:.4f}"
            )

            if average_score > best_score:
                best_score = average_score
                best_pair = (workers[prefill_best_id], workers[decode_best_id])

        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000

        if not best_pair:
            raise ValueError("[ALGO: WPSA] No valid worker pair found")

        logger.info(
            f"[ALGO: WPSA] Selected {best_pair[0].worker_id} + {best_pair[1].worker_id}, "
            f"score={best_score:.4f}, time={total_ms:.2f}ms"
        )

        return best_pair

    def _fallback_score(self, workers: list[WorkerInfo]) -> dict[str, float]:
        """降级评分实现（当 scorer 未初始化时使用）"""
        scores = {}
        if not workers:
            return scores

        queue_depths = [w.queue_depth for w in workers]
        min_queue = min(queue_depths)
        max_queue = max(queue_depths)

        if max_queue == min_queue:
            for w in workers:
                scores[w.worker_id] = 1.0
        else:
            for w in workers:
                scores[w.worker_id] = float(max_queue - w.queue_depth) / float(
                    max_queue - min_queue
                )

        return scores

    def update_scorer_config(self, scorer_config: dict[str, Any]):
        """更新 scorer 配置"""
        logger.info("[ALGO: WPSA] Updating scorer configuration")
        self.scorer_config = scorer_config

        # 重新初始化 scorer
        if self.composite_scorer:
            self.composite_scorer.shutdown()

        self._initialize_scorer()

    def add_scorer(
        self, scorer_class, name: str, weight: float = 1.0, config: dict[str, Any] | None = None
    ):
        """动态添加一个 scorer"""
        if self.composite_scorer:
            scorer = scorer_class(name, config or {})
            self.composite_scorer.add_scorer(scorer, weight)
            logger.info(f"[ALGO: WPSA] Added scorer: {name} (weight: {weight})")

    def remove_scorer(self, scorer_name: str) -> bool:
        """动态移除一个 scorer"""
        if self.composite_scorer:
            return self.composite_scorer.remove_scorer(scorer_name)
        return False
