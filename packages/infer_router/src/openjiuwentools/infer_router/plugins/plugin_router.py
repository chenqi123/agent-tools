"""Plugin Router - 插件化路由评分系统

参考 llm-d-inference-scheduler 的 Filter-Score-Pick 管道设计
支持动态加载多个 scorer 插件并进行加权评分
"""

import time
from typing import Any

from loguru import logger

from openjiuwentools.infer_router.kv_cache.kv_cache import KVCacheManager
from openjiuwentools.infer_router.plugins.base import (
    FilterPlugin,
    ScorerPlugin,
    ScoringContext,
)
from openjiuwentools.infer_router.plugins.registry import get_registry
from openjiuwentools.infer_router.schemas.agent_hints import RouteHint, WorkerInfo
from openjiuwentools.infer_router.worker.worker_manager import WorkerManager


class PluginRouter:
    """
    插件化路由评分系统

    实现类似 llm-d-inference-scheduler 的 Filter-Score-Pick 管道：
    1. Filter 阶段：过滤掉不符合条件的工作器
    2. Score 阶段：使用多个 scorer 插件对候选工作器进行评分
    3. Pick 阶段：根据加权分数选择最佳工作器

    支持的配置项：
    - scorers: 列表，包含 scorer 插件配置（type, name, weight, config）
    - filters: 列表，包含 filter 插件配置（type, name, config）
    - normalize_scores: 是否归一化分数
    - combine_method: 分数组合方法（weighted_sum, weighted_product）
    """

    def __init__(self, kv_cache_manager: KVCacheManager, worker_manager: WorkerManager):
        self.kv_cache_manager = kv_cache_manager
        self.worker_manager = worker_manager
        self.registry = get_registry()

        # 加载的 scorer 插件实例及其权重
        self.scorers: list[tuple[ScorerPlugin, float]] = []
        # 加载的 filter 插件实例
        self.filters: list[FilterPlugin] = []

        # 配置选项
        self.normalize_scores = True
        self.combine_method = "weighted_sum"

        logger.info("PluginRouter initialized")

    def load_plugins(self, config: dict[str, Any]) -> None:
        """
        从配置加载插件

        Args:
            config: 插件配置字典，包含 scorers 和 filters 配置
        """
        logger.info(f"Loading plugins from config: {config}")

        # 加载 scorer 插件
        scorer_configs = config.get("scorers", [])
        for scorer_config in scorer_configs:
            self._load_scorer(scorer_config)

        # 加载 filter 插件
        filter_configs = config.get("filters", [])
        for filter_config in filter_configs:
            self._load_filter(filter_config)

        # 设置全局选项
        self.normalize_scores = config.get("normalize_scores", True)
        self.combine_method = config.get("combine_method", "weighted_sum")

        logger.info(f"Loaded {len(self.scorers)} scorers and {len(self.filters)} filters")

    def _load_scorer(self, scorer_config: dict[str, Any]) -> None:
        """加载单个 scorer 插件"""
        scorer_type = scorer_config.get("type")
        scorer_name = scorer_config.get("name", scorer_type)
        weight = scorer_config.get("weight", 1.0)
        scorer_plugin_config = scorer_config.get("config", {})

        if not scorer_type:
            logger.warning("Skipping scorer without type")
            return

        try:
            # 尝试从注册表创建插件实例
            scorer = self.registry.create_instance(
                plugin_type=scorer_type, name=scorer_name, config=scorer_plugin_config
            )
            self.scorers.append((scorer, weight))
            logger.info(f"Loaded scorer: {scorer_type} (name={scorer_name}, weight={weight})")
        except ValueError as e:
            logger.warning(f"Failed to load scorer {scorer_type}: {e}")

    def _load_filter(self, filter_config: dict[str, Any]) -> None:
        """加载单个 filter 插件"""
        filter_type = filter_config.get("type")
        filter_name = filter_config.get("name", filter_type)
        filter_plugin_config = filter_config.get("config", {})

        if not filter_type:
            logger.warning("Skipping filter without type")
            return

        try:
            # 尝试从注册表创建插件实例
            filter_plugin = self.registry.create_instance(
                plugin_type=filter_type, name=filter_name, config=filter_plugin_config
            )
            if isinstance(filter_plugin, FilterPlugin):
                self.filters.append(filter_plugin)
                logger.info(f"Loaded filter: {filter_type} (name={filter_name})")
            else:
                logger.warning(f"Plugin {filter_type} is not a FilterPlugin")
        except ValueError as e:
            logger.warning(f"Failed to load filter {filter_type}: {e}")

    def filter_workers(self, worker_ids: list[str], context: dict[str, Any]) -> list[str]:
        """
        过滤工作器列表

        Args:
            worker_ids: 待过滤的工作器 ID 列表
            context: 过滤上下文

        Returns:
            过滤后的工作器 ID 列表
        """
        if not self.filters:
            return worker_ids

        filtered = worker_ids.copy()
        for filter_plugin in self.filters:
            filtered = filter_plugin.filter(filtered, context)
            if not filtered:
                logger.warning(f"Filter {filter_plugin.name} filtered out all workers")
                break

        return filtered

    def score_workers(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """
        使用所有 scorer 插件对工作器进行评分

        Args:
            worker_ids: 工作器 ID 列表
            context: 评分上下文

        Returns:
            工作器 ID -> 综合分数 的字典
        """
        if not self.scorers:
            logger.warning("No scorers loaded, returning uniform scores")
            return {worker_id: 1.0 / len(worker_ids) for worker_id in worker_ids}

        # 获取每个 scorer 的分数
        all_scores: list[dict[str, float]] = []
        weights: list[float] = []

        for scorer, weight in self.scorers:
            try:
                scores = scorer.batch_score(worker_ids, context)
                all_scores.append(scores)
                weights.append(weight)
                logger.debug(f"Scorer {scorer.name} scores: {scores}")
            except Exception as e:
                logger.error(f"Scorer {scorer.name} failed: {e}")

        if not all_scores:
            logger.warning("No valid scorer results, returning uniform scores")
            return {worker_id: 1.0 / len(worker_ids) for worker_id in worker_ids}

        # 归一化每个 scorer 的分数
        if self.normalize_scores:
            normalized_scores = self._normalize_scores(all_scores, worker_ids)
        else:
            normalized_scores = all_scores

        # 组合分数
        combined = self._combine_scores(normalized_scores, weights, worker_ids)

        return combined

    def _normalize_scores(
        self, all_scores: list[dict[str, float]], worker_ids: list[str]
    ) -> list[dict[str, float]]:
        """
        归一化每个 scorer 的分数到 [0, 1] 范围

        Args:
            all_scores: 多个 scorer 的分数列表
            worker_ids: 工作器 ID 列表

        Returns:
            归一化后的分数列表
        """
        normalized = []

        for scores in all_scores:
            values = [scores.get(wid, 0.0) for wid in worker_ids]
            min_val = min(values)
            max_val = max(values)
            range_val = max_val - min_val

            if range_val == 0:
                # 所有分数相同，设为 0.5
                norm = dict.fromkeys(worker_ids, 0.5)
            else:
                norm = {wid: (scores.get(wid, 0.0) - min_val) / range_val for wid in worker_ids}

            normalized.append(norm)

        return normalized

    def _combine_scores(
        self, normalized_scores: list[dict[str, float]], weights: list[float], worker_ids: list[str]
    ) -> dict[str, float]:
        """
        组合多个 scorer 的分数

        Args:
            normalized_scores: 归一化后的分数列表
            weights: 每个 scorer 的权重
            worker_ids: 工作器 ID 列表

        Returns:
            综合分数字典
        """
        combined: dict[str, float] = {}

        if self.combine_method == "weighted_product":
            # 加权乘积：score = product(scorer_i^weight_i)
            for wid in worker_ids:
                score = 1.0
                for i, scores in enumerate(normalized_scores):
                    score *= scores.get(wid, 0.0) ** weights[i]
                combined[wid] = score
        else:
            # 加权求和：score = sum(scorer_i * weight_i) / sum(weights)
            total_weight = sum(weights)
            if total_weight == 0:
                total_weight = 1.0

            for wid in worker_ids:
                score = 0.0
                for i, scores in enumerate(normalized_scores):
                    score += scores.get(wid, 0.0) * weights[i]
                combined[wid] = score / total_weight

        return combined

    def select_best_worker(self, worker_ids: list[str], context: dict[str, Any]) -> str | None:
        """
        选择最佳工作器

        Args:
            worker_ids: 工作器 ID 列表
            context: 评分上下文

        Returns:
            最佳工作器 ID，如果没有可用工作器返回 None
        """
        if not worker_ids:
            return None

        scores = self.score_workers(worker_ids, context)
        if not scores:
            return None

        # 选择分数最高的工作器
        best_worker = max(scores, key=scores.get)
        logger.info(f"Selected best worker: {best_worker} (score={scores[best_worker]:.4f})")

        return best_worker

    def select_best_worker_pair(
        self, prefill_workers: list[str], decode_workers: list[str], context: dict[str, Any]
    ) -> tuple[str | None, str | None]:
        """
        选择最佳的 prefill-decode 工作器对

        Args:
            prefill_workers: prefill 工作器 ID 列表
            decode_workers: decode 工作器 ID 列表
            context: 评分上下文

        Returns:
            (prefill_worker_id, decode_worker_id)
        """
        if not prefill_workers or not decode_workers:
            return None, None

        # 分别为 prefill 和 decode 工作器评分
        prefill_scores = self.score_workers(prefill_workers, context)
        decode_scores = self.score_workers(decode_workers, context)

        if not prefill_scores or not decode_scores:
            return None, None

        best_prefill = max(prefill_scores, key=prefill_scores.get)
        best_decode = max(decode_scores, key=decode_scores.get)

        logger.info(
            f"Selected worker pair: prefill={best_prefill}({prefill_scores[best_prefill]:.4f}), "
            f"decode={best_decode}({decode_scores[best_decode]:.4f})"
        )

        return best_prefill, best_decode

    def build_context(
        self, route_hint: RouteHint, worker_info: WorkerInfo | None = None
    ) -> dict[str, Any]:
        """
        构建评分上下文

        Args:
            route_hint: 路由提示
            worker_info: 当前工作器信息（可选）

        Returns:
            完整的评分上下文字典
        """
        context = ScoringContext()
        context.request_id = route_hint.request_id
        context.model = route_hint.model
        context.token_ids = route_hint.token_ids
        context.prefix_id = route_hint.prefix_id
        context.estimated_output_tokens = route_hint.estimated_output_tokens
        context.priority = route_hint.priority

        # 添加额外信息
        context.extra.update(
            {
                "kv_cache_manager": self.kv_cache_manager,
                "worker_manager": self.worker_manager,
                "worker_info": worker_info,
                "session_id": route_hint.session_id,
            }
        )

        return context.to_dict()

    def route(self, route_hint: RouteHint) -> tuple[str | None, str | None]:
        """
        完整的路由流程：Filter -> Score -> Pick

        Args:
            route_hint: 路由提示

        Returns:
            (prefill_worker_id, decode_worker_id) 或 (combined_worker_id, None)
        """
        t_start = time.perf_counter()
        logger.info(f"[PLUGIN_ROUTER: START] Routing request {route_hint.request_id}")

        # 获取健康工作器
        healthy_workers = self.worker_manager.get_healthy_workers(route_hint.model)
        if not healthy_workers:
            logger.error(f"No healthy workers found for model {route_hint.model}")
            return None, None

        worker_ids = [w.worker_id for w in healthy_workers]

        # 构建上下文
        context = self.build_context(route_hint)

        # Filter 阶段
        filtered_ids = self.filter_workers(worker_ids, context)
        logger.debug(f"[PLUGIN_ROUTER: FILTER] Filtered workers: {filtered_ids}")

        if not filtered_ids:
            logger.warning("No workers passed filters, using original list")
            filtered_ids = worker_ids

        # 获取工作器信息用于后续评分
        workers_dict = {w.worker_id: w for w in healthy_workers}
        context["workers"] = workers_dict

        # 判断是否为组合模式
        from openjiuwentools.infer_router.schemas.agent_hints import WorkerType

        combined_workers = [w for w in healthy_workers if w.worker_type == WorkerType.COMBINED]
        non_combined_workers = [w for w in healthy_workers if w.worker_type != WorkerType.COMBINED]

        if combined_workers and not non_combined_workers:
            # 纯组合模式
            combined_ids = [w.worker_id for w in combined_workers]
            filtered_combined = [wid for wid in combined_ids if wid in filtered_ids]

            if filtered_combined:
                best_combined = self.select_best_worker(filtered_combined, context)
                if best_combined:
                    total_ms = (time.perf_counter() - t_start) * 1000
                    logger.info(
                        f"[PLUGIN_ROUTER: END] Selected combined worker {best_combined} in {total_ms:.2f}ms"
                    )
                    return best_combined, None
        else:
            # Prefill/Decode 分离模式
            prefill_workers = [
                w
                for w in healthy_workers
                if w.worker_type in (WorkerType.PREFILL, WorkerType.COMBINED)
            ]
            decode_workers = [
                w
                for w in healthy_workers
                if w.worker_type in (WorkerType.DECODE, WorkerType.COMBINED)
            ]

            prefill_ids = [w.worker_id for w in prefill_workers]
            decode_ids = [w.worker_id for w in decode_workers]

            filtered_prefill = [wid for wid in prefill_ids if wid in filtered_ids]
            filtered_decode = [wid for wid in decode_ids if wid in filtered_ids]

            if filtered_prefill and filtered_decode:
                best_prefill, best_decode = self.select_best_worker_pair(
                    filtered_prefill, filtered_decode, context
                )
                if best_prefill and best_decode:
                    total_ms = (time.perf_counter() - t_start) * 1000
                    logger.info(
                        f"[PLUGIN_ROUTER: END] Selected pair {best_prefill} + {best_decode} in {total_ms:.2f}ms"
                    )
                    return best_prefill, best_decode

        logger.error("Failed to select worker")
        return None, None

    def get_scorer_info(self) -> list[dict[str, Any]]:
        """获取已加载的 scorer 信息"""
        info = []
        for scorer, weight in self.scorers:
            info.append(
                {
                    "name": scorer.name,
                    "type": scorer.plugin_type,
                    "category": scorer.category().value,
                    "weight": weight,
                    "initialized": scorer.initialized,
                }
            )
        return info

    def shutdown(self) -> None:
        """关闭所有插件"""
        logger.info("Shutting down PluginRouter")
        for scorer, _ in self.scorers:
            scorer.shutdown()
        for filter_plugin in self.filters:
            filter_plugin.shutdown()
        logger.info("PluginRouter shutdown completed")
