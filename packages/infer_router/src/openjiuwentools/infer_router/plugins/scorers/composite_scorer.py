"""Composite Scorer - 组合评分器

组合评分器不是一个 Plugin，而是一个评分器管理器，
作为 C++ CompositeScorer 的代理，调用 C++ 实现进行综合评分。

评分算法：
综合得分 = Σ(各个 scorer 的分数 × scorer 的权重)
"""

import json
import os
from pathlib import Path
from typing import Any

from loguru import logger

# 默认分数常量
DEFAULT_SCORE = 0.5
DEFAULT_WEIGHTED_SCORE = 0.0


class CompositeScorer:
    """
    组合评分器 - C++ CompositeScorer 的 Python 代理

    通过 pybind11 调用 C++ 端的 CompositeScorer 实现进行综合评分。

    评分算法：
    综合得分 = Σ(各个 scorer 的分数 × scorer 的权重)
    """

    _lib = None
    _lib_path = None

    def __init__(self, name: str, config: dict[str, Any] = None):
        self.name = name
        self.config = config or {}

        self._scorer_configs = self.config.get("scorers", [])
        self._debug_enabled = self.config.get("debug", False)

        if CompositeScorer._lib is None:
            CompositeScorer._init_library()

        self._cpp_config = self._build_cpp_config()

        # 创建 C++ CompositeScorer 对象
        self._cpp_scorer = None
        if CompositeScorer._lib:
            try:
                self._cpp_scorer = CompositeScorer._lib.CompositeScorer(self._cpp_config)
                logger.info(f"Created C++ CompositeScorer object for: {self.name}")
            except (RuntimeError, TypeError) as e:
                logger.error(f"Failed to create C++ CompositeScorer: {e}")

        self._initialized = True

    @classmethod
    def _init_library(cls):
        """初始化 pybind11 库"""
        if cls._lib is not None:
            return

        if os.environ.get("DISABLE_CGO", "").lower() in ("1", "true", "yes"):
            logger.info("CGO disabled via DISABLE_CGO environment variable")
            cls._lib = None
            return

        lib_ext = ".pyd" if os.name == "nt" else ".so"
        base_lib_name = f"infer_router_python{lib_ext}"

        scorers_dir = Path(__file__).resolve().parent
        project_root = scorers_dir.parents[5]

        # 优先检查环境变量指定的路径
        env_path = os.environ.get("SCORERS_LIB_PATH")
        if env_path:
            if os.path.isfile(env_path):
                cls._lib_path = env_path
                return
            elif os.path.isdir(env_path):
                for filename in os.listdir(env_path):
                    if filename.startswith("infer_router_python") and filename.endswith(lib_ext):
                        cls._lib_path = os.path.join(env_path, filename)
                        return
            else:
                # 如果路径不存在，仍然设置 _lib_path（用于测试或后续验证）
                cls._lib_path = env_path
                return

        # 默认搜索路径
        possible_dirs = [
            os.path.join(project_root, "csrc", "build"),
            scorers_dir,
            project_root,
            ".",
        ]

        for search_dir in possible_dirs:
            if not os.path.exists(search_dir):
                continue
            for filename in os.listdir(search_dir):
                if filename.startswith("infer_router_python") and filename.endswith(lib_ext):
                    cls._lib_path = os.path.join(search_dir, filename)
                    break
            if cls._lib_path:
                break

        if cls._lib_path is None:
            logger.error(f"Could not find pybind11 library: {base_lib_name}")
            cls._lib = None
            return

        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("infer_router_python", cls._lib_path)
            cls._lib = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls._lib)

            logger.info(f"Loaded pybind11 library: {cls._lib_path}")
        except (ImportError, OSError) as e:
            logger.warning(f"Failed to load pybind11 library: {e}. path: {cls._lib_path}")
            cls._lib = None

    def _build_cpp_config(self) -> str:
        """构建 C++ 端需要的配置 JSON"""
        cpp_scorers = []
        for scorer_config in self._scorer_configs:
            scorer_type = scorer_config.get("type", "")
            scorer_inner_config = scorer_config.get("config", {})

            if scorer_type == "CGOScorer":
                scorer_type = scorer_inner_config.get("scorer_type", scorer_type)

            cpp_type = scorer_type

            cpp_scorer = {
                "type": cpp_type,
                "name": scorer_config.get("name", scorer_type),
                "weight": scorer_config.get("weight", 1.0),
                "config": json.dumps(scorer_inner_config),
            }
            cpp_scorers.append(cpp_scorer)

        return json.dumps(
            {
                "scorers": cpp_scorers,
                "debug": self._debug_enabled,
            }
        )

    @staticmethod
    def _get_worker_attr(worker, key: str, default):
        """获取工作器属性，支持 dict 和对象两种形式"""
        if isinstance(worker, dict):
            return worker.get(key, default)
        return getattr(worker, key, default)

    @staticmethod
    def _build_worker_info(worker_ids: list[str], context: dict[str, Any]) -> str:
        """
        构建工作器信息 JSON（供 C++ 端使用）

        Args:
            worker_ids: 工作器 ID 列表
            context: 评分上下文

        Returns:
            工作器信息的 JSON 字符串
        """
        workers_data = []

        worker_info = context.get("worker_info", {})
        workers_ctx = context.get("workers", {})
        request_ctx = context.get("request", {})

        for worker_id in worker_ids:
            if worker_id in worker_info:
                w = worker_info[worker_id]
                worker_dict = {
                    "worker_id": worker_id,
                    "queue_size": CompositeScorer._get_worker_attr(w, "queue_depth", 0)
                    or CompositeScorer._get_worker_attr(w, "queue_size", 0),
                    "kv_cache_usage_percent": CompositeScorer._get_worker_attr(
                        w, "kv_cache_usage_percent", 0.0
                    ),
                    "context_length_range": CompositeScorer._get_worker_attr(
                        w, "context_length_range", ""
                    ),
                    "context_length": request_ctx.get("context_length", 0),
                    "active_models": CompositeScorer._get_worker_attr(w, "active_models", {}),
                    "waiting_models": CompositeScorer._get_worker_attr(w, "waiting_models", {}),
                    "max_active_models": CompositeScorer._get_worker_attr(
                        w, "max_active_models", 0
                    ),
                    "target_model": request_ctx.get("model", ""),
                    "match_blocks": CompositeScorer._get_worker_attr(w, "match_blocks", 0),
                    "total_blocks": CompositeScorer._get_worker_attr(w, "total_blocks", 0),
                    "running_requests": CompositeScorer._get_worker_attr(w, "running_requests", 0),
                    "token_load": CompositeScorer._get_worker_attr(w, "token_load", 0),
                    "lru_position": CompositeScorer._get_worker_attr(w, "lru_position", -1),
                    "is_cold_request": CompositeScorer._get_worker_attr(
                        w, "is_cold_request", False
                    ),
                    "latency": CompositeScorer._get_worker_attr(w, "latency", 0),
                    "precise_match_blocks": CompositeScorer._get_worker_attr(w, "match_blocks", 0),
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

        if CompositeScorer._lib:
            logger.info(
                f"CompositeScorer {self.name} using C++ implementation "
                f"with {len(self._scorer_configs)} scorers"
            )
        else:
            logger.error(f"CompositeScorer {self.name} failed to load C++ library")

        self._initialized = True

    def shutdown(self) -> None:
        """关闭组合评分器"""
        logger.info(f"Shutting down CompositeScorer: {self.name}")
        self._initialized = False

    @property
    def initialized(self) -> bool:
        """返回是否已初始化"""
        return self._initialized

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
            return dict.fromkeys(worker_ids, DEFAULT_SCORE)

        if not CompositeScorer._lib:
            logger.error("pybind11 library not loaded, cannot perform scoring")
            return dict.fromkeys(worker_ids, DEFAULT_SCORE)

        return self._batch_score_cpp(worker_ids, context)

    def _batch_score_cpp(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """调用 C++ 端的组合评分器"""
        try:
            workers_json = self._build_worker_info(worker_ids, context)

            if self._cpp_scorer:
                result_json = self._cpp_scorer.score(workers_json)
            else:
                logger.error("C++ CompositeScorer object not initialized")
                return dict.fromkeys(worker_ids, DEFAULT_SCORE)

            if result_json:
                try:
                    results = json.loads(result_json)
                    scores = {item["worker_id"]: item["score"] for item in results}

                    if self._debug_enabled:
                        logger.debug(f"C++ Composite scores: {scores}")

                    return scores
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse C++ result: {e}")

        except RuntimeError as e:
            logger.error(f"Runtime error calling C++ CompositeScorer: {e}")
        except json.JSONDecodeError as e:
            logger.error(f"Failed to serialize worker info: {e}")

        return dict.fromkeys(worker_ids, DEFAULT_SCORE)

    def get_scorers(self) -> list[str]:
        """获取配置的 scorer 列表"""
        return [s.get("name", s.get("type", "")) for s in self._scorer_configs]

    def list_scorers(self) -> list[str]:
        """获取所有已注册的 scorer 类型"""
        if self._cpp_scorer and CompositeScorer._lib:
            try:
                result_json = self._cpp_scorer.list_scorers()
                if result_json:
                    return json.loads(result_json)
            except RuntimeError as e:
                logger.error(f"Runtime error listing scorers: {e}")
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse scorer list: {e}")
        return []


class WeightedCompositeScorer(CompositeScorer):
    """
    加权组合评分器 - C++ CompositeScorer 的 Python 代理（归一化版本）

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
            return dict.fromkeys(worker_ids, DEFAULT_WEIGHTED_SCORE)

        if not CompositeScorer._lib:
            logger.error("pybind11 library not loaded, cannot perform scoring")
            return dict.fromkeys(worker_ids, DEFAULT_SCORE)

        return self._batch_score_cpp_normalized(worker_ids, context)

    def _batch_score_cpp_normalized(
        self, worker_ids: list[str], context: dict[str, Any]
    ) -> dict[str, float]:
        """调用 C++ 端的归一化组合评分器"""
        try:
            workers_json = self._build_worker_info(worker_ids, context)

            if self._cpp_scorer:
                result_json = self._cpp_scorer.score_normalized(workers_json)
            else:
                logger.error("C++ CompositeScorer object not initialized")
                return dict.fromkeys(worker_ids, DEFAULT_SCORE)

            if result_json:
                try:
                    results = json.loads(result_json)
                    scores = {item["worker_id"]: item["score"] for item in results}

                    if self._debug_enabled:
                        logger.debug(f"C++ Normalized Composite scores: {scores}")

                    return scores
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse C++ result: {e}")

        except RuntimeError as e:
            logger.error(f"Runtime error calling C++ CompositeScorer (normalized): {e}")
        except json.JSONDecodeError as e:
            logger.error(f"Failed to serialize worker info: {e}")

        return dict.fromkeys(worker_ids, DEFAULT_SCORE)

    def get_total_weight(self) -> float:
        """获取所有 scorer 的权重总和"""
        return sum(s.get("weight", 1.0) for s in self._scorer_configs)
