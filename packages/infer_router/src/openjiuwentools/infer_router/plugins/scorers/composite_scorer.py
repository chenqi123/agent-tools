"""Composite Scorer - 组合评分器

参考 llm-d-inference-scheduler/pkg/epp/scheduling/scheduler_profile.go 的 runScorerPlugins 实现

组合评分器不是一个 Plugin，而是一个评分器管理器，
内部加载多个 scorer plugins 进行综合评分。

评分算法：
综合得分 = Σ(各个 scorer 的分数 × scorer 的权重)
"""

import ctypes
import json
import os
from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import ScorerCategory

try:
    from importlib.resources import files
except ImportError:
    from importlib_resources import files


class CompositeScorer:
    """
    组合评分器 - 不是 Plugin，而是一个评分器管理器

    内部加载多个 scorer plugins，调用它们进行评分并综合结果。

    评分算法：
    综合得分 = Σ(各个 scorer 的分数 × scorer 的权重)

    每个 scorer 的分数会先经过范围限制 [0, 1]，然后乘以权重累加。

    参考 llm-d-inference-scheduler 的 runScorerPlugins 实现逻辑。
    """

    def __init__(self, name: str, config: dict[str, Any] = None):
        self.name = name
        self.config = config or {}

        # 解析配置中的 scorer 列表
        self._scorer_configs = self.config.get("scorers", [])
        self._debug_enabled = self.config.get("debug", False)

        # CGO 相关
        self._lib = None
        self._lib_path = self.config.get("lib_path", self._find_library())

        # 构建 Go 端需要的配置
        self._go_config = self._build_go_config()

        # Python scorer 插件实例列表（初始化时创建，打分时复用）
        self._scorers = []

        # 是否已初始化
        self._initialized = False

    def _find_library(self) -> str:
        """查找 CGO 共享库，优先从包内资源查找"""
        # 优先从包内资源查找（wheel 安装时会打包到这里）
        try:
            pkg_path = files("openjiuwentools.infer_router.plugins.scorers")
            for lib_name in ["libscorers.so", "libscorers.dll"]:
                lib_path = pkg_path.joinpath(lib_name)
                if lib_path.exists():
                    return str(lib_path)
        except Exception as e:
            logger.debug(f"Failed to find library from package resources: {e}")

        # 开发模式下从项目目录查找
        possible_paths = [
            "libscorers.so",
            "libscorers.dll",
            "./go/scorers/libscorers.so",
            "./go/scorers/libscorers.dll",
            "../go/scorers/libscorers.so",
            "../go/scorers/libscorers.dll",
            "../../go/scorers/libscorers.so",
            "../../go/scorers/libscorers.dll",
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return os.path.abspath(path)

        # 环境变量指定路径
        env_path = os.environ.get("SCORERS_LIB_PATH")
        if env_path and os.path.exists(env_path):
            return env_path

        # 默认返回包内路径（wheel 安装时应该存在）
        return str(pkg_path.joinpath("libscorers.so"))

    def _build_go_config(self) -> str:
        """构建 Go 端需要的配置 JSON"""
        go_scorers = []
        for scorer_config in self._scorer_configs:
            scorer_type = scorer_config.get("type", "")
            scorer_inner_config = scorer_config.get("config", {})

            if scorer_type == "CGOScorer":
                scorer_type = scorer_inner_config.get("scorer_type", scorer_type)

            go_scorer = {
                "type": scorer_type,
                "name": scorer_config.get("name", scorer_type),
                "weight": scorer_config.get("weight", 1.0),
                "config": json.dumps(scorer_inner_config),
            }
            go_scorers.append(go_scorer)

        return json.dumps(
            {
                "scorers": go_scorers,
                "debug": self._debug_enabled,
            }
        )

    def _init_library(self):
        """初始化 CGO 库"""
        if self._lib is not None:
            return

        if os.environ.get("DISABLE_CGO", "").lower() in ("1", "true", "yes"):
            logger.info("CGO disabled via DISABLE_CGO environment variable")
            self._lib = None
            return

        try:
            self._lib = ctypes.CDLL(self._lib_path)

            self._lib.CompositeScorerScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            self._lib.CompositeScorerScoreJSON.restype = ctypes.POINTER(ctypes.c_char)

            self._lib.CompositeScorerScoreNormalizedJSON.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._lib.CompositeScorerScoreNormalizedJSON.restype = ctypes.POINTER(ctypes.c_char)

            self._lib.ScorerFreeString.argtypes = [ctypes.POINTER(ctypes.c_char)]
            self._lib.ScorerFreeString.restype = None

            logger.info(f"Loaded CGO library: {self._lib_path}")
        except Exception as e:
            logger.warning(f"Failed to load CGO library: {e}.  path: {self._lib_path}")
            self._lib = None

    def _build_worker_info(self, worker_ids: list[str], context: dict[str, Any]) -> str:
        """构建工作器信息 JSON（供 Go 端使用）"""
        workers_data = []

        worker_info = context.get("worker_info", {})
        workers_ctx = context.get("workers", {})

        # 辅助函数：同时支持字典和对象
        def get_worker_attr(w, key, default):
            if isinstance(w, dict):
                return w.get(key, default)
            return getattr(w, key, default)

        for worker_id in worker_ids:
            if worker_id in worker_info:
                w = worker_info[worker_id]
                worker_dict = {
                    "worker_id": worker_id,
                    "queue_size": get_worker_attr(w, "queue_depth", 0)
                    or get_worker_attr(w, "queue_size", 0),
                    "kv_cache_usage_percent": get_worker_attr(w, "kv_cache_usage_percent", 0.0),
                    "context_length_range": get_worker_attr(w, "context_length_range", ""),
                    "context_length": context.get("request", {}).get("context_length", 0),
                    "active_models": get_worker_attr(w, "active_models", {}),
                    "waiting_models": get_worker_attr(w, "waiting_models", {}),
                    "max_active_models": get_worker_attr(w, "max_active_models", 0),
                    "target_model": context.get("request", {}).get("model", ""),
                    "match_blocks": get_worker_attr(w, "match_blocks", 0),
                    "total_blocks": get_worker_attr(w, "total_blocks", 0),
                    "running_requests": get_worker_attr(w, "running_requests", 0),
                    "token_load": get_worker_attr(w, "token_load", 0),
                    "lru_position": get_worker_attr(w, "lru_position", -1),
                    "is_cold_request": get_worker_attr(w, "is_cold_request", False),
                    "latency": get_worker_attr(w, "latency", 0),
                    "precise_match_blocks": get_worker_attr(w, "precise_match_blocks", 0),
                }
            elif worker_id in workers_ctx:
                worker_dict = workers_ctx[worker_id].copy()
                worker_dict["worker_id"] = worker_id
            else:
                worker_dict = {
                    "worker_id": worker_id,
                    "queue_size": 0,
                    "kv_cache_usage_percent": 0.0,
                    "context_length_range": "",
                    "context_length": 0,
                    "active_models": {},
                    "waiting_models": {},
                    "max_active_models": 0,
                    "target_model": "",
                    "match_blocks": 0,
                    "total_blocks": 0,
                    "running_requests": 0,
                    "token_load": 0,
                    "lru_position": -1,
                    "is_cold_request": False,
                    "latency": 0,
                    "precise_match_blocks": 0,
                }

            workers_data.append(worker_dict)

        return json.dumps(workers_data)

    def initialize(self) -> None:
        """初始化组合评分器"""
        if self._initialized:
            return

        logger.info(f"Initializing CompositeScorer: {self.name}")

        self._init_library()

        if self._lib:
            logger.info(
                f"CompositeScorer {self.name} using CGO implementation with {len(self._scorer_configs)} scorers"
            )
        else:
            logger.warning(f"CompositeScorer {self.name} using Python fallback implementation")
            self._init_python_scorers()

        self._initialized = True

    def _init_python_scorers(self) -> None:
        """初始化所有 Python scorer 插件（在 initialize 时调用）"""
        from openjiuwentools.infer_router.plugins.scorers import (
            CGOScorer,
            KVCacheUtilizationScorer,
            LoadAwareScorer,
            QueueDepthScorer,
            SessionAffinityScorer,
        )

        scorer_classes = {
            "QueueDepthScorer": QueueDepthScorer,
            "LoadAwareScorer": LoadAwareScorer,
            "KVCacheUtilizationScorer": KVCacheUtilizationScorer,
            "SessionAffinityScorer": SessionAffinityScorer,
            "CGOScorer": CGOScorer,
        }

        self._scorers = []
        for scorer_config in self._scorer_configs:
            scorer_type = scorer_config.get("type", "")
            scorer_weight = scorer_config.get("weight", 1.0)
            scorer_params = scorer_config.get("config", {})

            if scorer_type not in scorer_classes:
                logger.warning(f"Unknown scorer type: {scorer_type}, skipping")
                continue

            try:
                scorer_class = scorer_classes[scorer_type]
                scorer = scorer_class(scorer_type, scorer_params)
                scorer.initialize()
                self._scorers.append((scorer, scorer_weight))
                logger.info(f"Initialized scorer: {scorer_type} with weight {scorer_weight}")
            except Exception as e:
                logger.error(f"Failed to load scorer {scorer_type}: {e}")

    def shutdown(self) -> None:
        """关闭组合评分器"""
        logger.info(f"Shutting down CompositeScorer: {self.name}")

        for scorer, _ in self._scorers:
            try:
                scorer.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down scorer {scorer.name}: {e}")

        self._scorers = []
        self._lib = None
        self._initialized = False

    @property
    def initialized(self) -> bool:
        """返回是否已初始化"""
        return self._initialized

    def category(self) -> ScorerCategory:
        """返回评分器类别"""
        return ScorerCategory.BALANCE

    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        对单个工作器进行综合评分

        Args:
            worker_id: 工作器 ID
            context: 评分上下文

        Returns:
            综合分数（越高越好）
        """
        scores = self.batch_score([worker_id], context)
        return scores.get(worker_id, 0.0)

    def batch_score(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """
        批量对多个工作器进行综合评分

        Args:
            worker_ids: 工作器 ID 列表
            context: 评分上下文

        Returns:
            工作器 ID -> 综合分数 的字典
        """
        if not worker_ids:
            return {}

        if not self._scorer_configs:
            logger.warning("No scorers configured in CompositeScorer")
            return dict.fromkeys(worker_ids, 0.5)

        # 如果 CGO 库可用，使用 Go 端实现
        if self._lib:
            return self._batch_score_cgo(worker_ids, context)

        # 降级到 Python 实现
        return self._batch_score_fallback(worker_ids, context)

    def _batch_score_cgo(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """使用 CGO 调用 Go 端的组合评分器"""
        try:
            workers_json = self._build_worker_info(worker_ids, context)

            config_bytes = self._go_config.encode("utf-8")
            workers_bytes = workers_json.encode("utf-8")

            config_cstr = ctypes.c_char_p(config_bytes)
            workers_cstr = ctypes.c_char_p(workers_bytes)

            result_cstr = self._lib.CompositeScorerScoreJSON(config_cstr, workers_cstr)

            if result_cstr:
                result_str = ctypes.string_at(result_cstr).decode("utf-8")
                self._lib.ScorerFreeString(result_cstr)

                try:
                    results = json.loads(result_str)
                    scores = {item["worker_id"]: item["score"] for item in results}

                    if self._debug_enabled:
                        logger.debug(f"CGO Composite scores: {scores}")

                    return scores
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse CGO result: {e}")

        except Exception as e:
            logger.error(f"Error calling CGO CompositeScorer: {e}")

        return self._batch_score_fallback(worker_ids, context)

    def _batch_score_fallback(
        self, worker_ids: list[str], context: dict[str, Any]
    ) -> dict[str, float]:
        """Python 降级实现 - 使用已初始化的 scorer 插件进行评分"""
        if not self._scorers:
            logger.warning("No scorers initialized in CompositeScorer")
            return dict.fromkeys(worker_ids, 0.5)

        weighted_scores = dict.fromkeys(worker_ids, 0.0)

        for scorer, weight in self._scorers:
            try:
                scores = scorer.batch_score(worker_ids, context)

                for worker_id, score in scores.items():
                    score = self._enforce_score_range(score)
                    weighted_scores[worker_id] += score * weight

                if self._debug_enabled:
                    logger.debug(f"Scorer {scorer.name} completed, weight={weight}")
            except Exception as e:
                logger.error(f"Error running scorer {scorer.name}: {e}")

        return weighted_scores

    @staticmethod
    def _enforce_score_range(score: float) -> float:
        """强制分数在 [0, 1] 范围内"""
        if score < 0:
            return 0.0
        if score > 1:
            return 1.0
        return score

    def get_scorers(self) -> list[str]:
        """获取配置的 scorer 列表"""
        return [s.get("name", s.get("type", "")) for s in self._scorer_configs]


class WeightedCompositeScorer(CompositeScorer):
    """
    加权组合评分器 - 对综合得分进行归一化处理

    与 CompositeScorer 的区别：
    - CompositeScorer: 综合得分 = Σ(分数 × 权重)
    - WeightedCompositeScorer: 综合得分 = Σ(分数 × 权重) / 总权重

    归一化后的分数范围更稳定，便于比较。
    """

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)

    def batch_score(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """
        批量对多个工作器进行综合评分，并归一化结果

        Args:
            worker_ids: 工作器 ID 列表
            context: 评分上下文

        Returns:
            工作器 ID -> 归一化综合分数 的字典
        """
        if not worker_ids:
            return {}

        if not self._scorer_configs:
            logger.warning("No scorers configured in WeightedCompositeScorer")
            return dict.fromkeys(worker_ids, 0.0)

        # 如果 CGO 库可用，使用归一化版本
        if self._lib:
            return self._batch_score_cgo_normalized(worker_ids, context)

        # 降级到 Python 实现
        return self._batch_score_fallback_normalized(worker_ids, context)

    def _batch_score_cgo_normalized(
        self, worker_ids: list[str], context: dict[str, Any]
    ) -> dict[str, float]:
        """使用 CGO 调用 Go 端的归一化组合评分器"""
        try:
            workers_json = self._build_worker_info(worker_ids, context)

            config_cstr = ctypes.c_char_p(self._go_config.encode("utf-8"))
            workers_cstr = ctypes.c_char_p(workers_json.encode("utf-8"))

            result_cstr = self._lib.CompositeScorerScoreNormalizedJSON(config_cstr, workers_cstr)

            if result_cstr:
                result_str = ctypes.string_at(result_cstr).decode("utf-8")
                self._lib.ScorerFreeString(result_cstr)

                try:
                    results = json.loads(result_str)
                    scores = {item["worker_id"]: item["score"] for item in results}

                    if self._debug_enabled:
                        logger.debug(f"CGO Normalized Composite scores: {scores}")

                    return scores
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse CGO result: {e}")

        except Exception as e:
            logger.error(f"Error calling CGO CompositeScorer (normalized): {e}")

        return self._batch_score_fallback_normalized(worker_ids, context)

    def _batch_score_fallback_normalized(
        self, worker_ids: list[str], context: dict[str, Any]
    ) -> dict[str, float]:
        """Python 降级实现 - 归一化版本"""
        scores = self._batch_score_fallback(worker_ids, context)
        total_weight = self.get_total_weight()

        if total_weight == 0:
            return dict.fromkeys(worker_ids, 0.5)

        normalized_scores = {worker_id: score / total_weight for worker_id, score in scores.items()}
        return normalized_scores

    def get_total_weight(self) -> float:
        """获取所有 scorer 的权重总和"""
        return sum(s.get("weight", 1.0) for s in self._scorer_configs)


def create_composite_scorer(name: str, config: dict[str, Any] | None = None) -> CompositeScorer:
    """创建组合评分器实例"""
    return CompositeScorer(name, config)


def create_weighted_composite_scorer(
    name: str, config: dict[str, Any] | None = None
) -> WeightedCompositeScorer:
    """创建加权组合评分器实例"""
    return WeightedCompositeScorer(name, config)
