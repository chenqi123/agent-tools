"""CGO Scorer Plugin - 通过cgo调用Go实现的所有Scorer

参考 llm-d-inference-scheduler/pkg/epp/framework/plugins/scheduling/scorer

支持的Scorer类型:
- queue-depth-scorer: 队列深度评分器
- load-aware-scorer: 负载感知评分器
- kv-cache-utilization-scorer: KV缓存利用率评分器
- context-length-aware: 上下文长度感知评分器
- lora-affinity-scorer: LoRA亲和性评分器
- no-hit-lru-scorer: 冷请求LRU评分器
- prefix-cache-scorer: 前缀缓存评分器
- running-requests-size-scorer: 运行中请求数评分器
- session-affinity-scorer: 会话亲和性评分器
- token-load-scorer: Token负载评分器
"""

import ctypes
import json
import os
from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import ScorerCategory, ScorerPlugin


class CGOScorer(ScorerPlugin):
    """
    通过CGO调用Go实现的通用评分器

    这是一个统一的封装，支持所有类型的Go实现评分器。
    保持与llm-d-inference-scheduler中scorer算法的一致性。
    """

    # 支持的scorer类型映射
    SCORER_TYPES = {
        "queue-depth-scorer": "队列深度评分器",
        "load-aware-scorer": "负载感知评分器",
        "kv-cache-utilization-scorer": "KV缓存利用率评分器",
        "context-length-aware": "上下文长度感知评分器",
        "lora-affinity-scorer": "LoRA亲和性评分器",
        "no-hit-lru-scorer": "冷请求LRU评分器",
        "prefix-cache-scorer": "前缀缓存评分器",
        "running-requests-size-scorer": "运行中请求数评分器",
        "session-affinity-scorer": "会话亲和性评分器",
        "token-load-scorer": "Token负载评分器",
        "latency-scorer": "延迟评分器",
        "precise-prefix-cache-scorer": "精确前缀缓存评分器",
        "composite-scorer": "组合评分器",
        "composite-scorer-normalized": "组合评分器（归一化）",
    }

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)
        self._lib = None
        self._lib_path = self.config.get("lib_path", self._find_library())
        self._scorer_type = self.config.get("scorer_type", "queue-depth-scorer")

        if self._scorer_type not in self.SCORER_TYPES:
            raise ValueError(
                f"Unsupported scorer type: {self._scorer_type}. "
                f"Supported types: {list(self.SCORER_TYPES.keys())}"
            )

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
            logger.info(f"CGO {self.SCORER_TYPES[self._scorer_type]} already initialized")
            super().initialize()
            return

        try:
            # 加载共享库
            self._lib = ctypes.CDLL(self._lib_path)

            # 设置函数签名
            # ScorerScoreJSON(scorerType: char*, configJSON: char*, workersJSON: char*) -> char*
            self._lib.ScorerScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
            self._lib.ScorerScoreJSON.restype = ctypes.c_char_p

            # ScorerFreeString(str: char*) -> void
            self._lib.ScorerFreeString.argtypes = [ctypes.c_char_p]
            self._lib.ScorerFreeString.restype = None

            # ScorerCategory(scorerType: char*) -> char*
            self._lib.ScorerCategory.argtypes = [ctypes.c_char_p]
            self._lib.ScorerCategory.restype = ctypes.c_char_p

            # ScorerListTypes() -> char*
            self._lib.ScorerListTypes.argtypes = []
            self._lib.ScorerListTypes.restype = ctypes.c_char_p

            logger.info(
                f"CGO {self.SCORER_TYPES[self._scorer_type]} initialized with library: {self._lib_path}"
            )
        except Exception as e:
            logger.error(f"Failed to initialize CGO {self.SCORER_TYPES[self._scorer_type]}: {e}")
            self._lib = None
            raise

        super().initialize()

    def shutdown(self) -> None:
        """关闭CGO库"""
        if self._lib is not None:
            logger.info(f"CGO {self.SCORER_TYPES[self._scorer_type]} shutdown")
            self._lib = None
        super().shutdown()

    def category(self) -> ScorerCategory:
        """返回评分器类别"""
        if self._lib is None:
            return self._fallback_category()

        try:
            scorer_type_bytes = self._scorer_type.encode("utf-8")
            result = self._lib.ScorerCategory(ctypes.c_char_p(scorer_type_bytes))
            category_str = ctypes.string_at(result).decode("utf-8")
            self._lib.ScorerFreeString(result)

            if category_str == "Affinity":
                return ScorerCategory.AFFINITY
            elif category_str == "Distribution":
                return ScorerCategory.DISTRIBUTION
            else:
                return ScorerCategory.BALANCE
        except Exception as e:
            logger.warning(f"Failed to get category from CGO: {e}")
            return self._fallback_category()

    def _fallback_category(self) -> ScorerCategory:
        """降级返回类别"""
        affinity_types = [
            "context-length-aware",
            "lora-affinity-scorer",
            "prefix-cache-scorer",
            "session-affinity-scorer",
            "precise-prefix-cache-scorer",
        ]
        if self._scorer_type in affinity_types:
            return ScorerCategory.AFFINITY
        return ScorerCategory.DISTRIBUTION

    def _call_go_scorer(
        self, workers: list[dict[str, Any]], config: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """调用Go实现的评分函数"""
        if self._lib is None:
            raise RuntimeError("CGO library not initialized")

        # 构建配置JSON
        config_json = json.dumps(config or {}).encode("utf-8")

        # 构建工作器JSON
        workers_json = json.dumps(workers).encode("utf-8")

        # 调用Go函数
        scorer_type_bytes = self._scorer_type.encode("utf-8")
        result_ptr = self._lib.ScorerScoreJSON(
            ctypes.c_char_p(scorer_type_bytes),
            ctypes.c_char_p(config_json),
            ctypes.c_char_p(workers_json),
        )

        try:
            # 获取结果
            result_json = ctypes.string_at(result_ptr).decode("utf-8")
            return json.loads(result_json)
        finally:
            # 释放内存
            self._lib.ScorerFreeString(result_ptr)

    def _build_worker_info(self, worker_id: str, context: dict[str, Any]) -> dict[str, Any]:
        """从上下文中构建工作器信息"""
        worker_info = {
            "worker_id": worker_id,
            "queue_size": self._get_queue_size(worker_id, context),
            "kv_cache_usage_percent": self._get_kv_cache_usage(worker_id, context),
            "context_length_range": self._get_context_length_range(worker_id, context),
            "context_length": self._get_context_length(context),
            "active_models": self._get_active_models(worker_id, context),
            "waiting_models": self._get_waiting_models(worker_id, context),
            "max_active_models": self._get_max_active_models(worker_id, context),
            "target_model": self._get_target_model(context),
            "match_blocks": self._get_match_blocks(worker_id, context),
            "total_blocks": self._get_total_blocks(worker_id, context),
            "running_requests": self._get_running_requests(worker_id, context),
            "token_load": self._get_token_load(worker_id, context),
            "lru_position": self._get_lru_position(worker_id, context),
            "is_cold_request": self._is_cold_request(context),
            "extra": self._get_extra(context),
            # 新增字段
            "latency": self._get_latency(worker_id, context),
            "precise_match_blocks": self._get_precise_match_blocks(worker_id, context),
        }
        return worker_info

    # ===== 获取工作器信息的辅助方法 =====

    def _get_queue_size(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取队列大小"""
        return self._get_metric(
            worker_id, context, "queue_size", "queue_depth", "waiting_queue_size"
        )

    def _get_kv_cache_usage(self, worker_id: str, context: dict[str, Any]) -> float:
        """获取KV缓存使用率"""
        return self._get_metric(worker_id, context, "kv_cache_usage_percent", "kv_cache_usage")

    def _get_context_length_range(self, worker_id: str, context: dict[str, Any]) -> str:
        """获取上下文长度范围"""
        return self._get_string_metric(worker_id, context, "context_length_range")

    def _get_context_length(self, context: dict[str, Any]) -> int:
        """获取请求上下文长度"""
        return self._get_request_metric(context, "context_length", "token_count", "input_tokens")

    def _get_active_models(self, worker_id: str, context: dict[str, Any]) -> dict[str, int]:
        """获取活跃模型"""
        return self._get_dict_metric(worker_id, context, "active_models")

    def _get_waiting_models(self, worker_id: str, context: dict[str, Any]) -> dict[str, int]:
        """获取等待中的模型"""
        return self._get_dict_metric(worker_id, context, "waiting_models")

    def _get_max_active_models(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取最大活跃模型数"""
        return self._get_metric(worker_id, context, "max_active_models")

    def _get_target_model(self, context: dict[str, Any]) -> str:
        """获取目标模型"""
        return self._get_request_metric(context, "target_model", "model", "model_name")

    def _get_match_blocks(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取匹配的缓存块数"""
        return self._get_metric(worker_id, context, "match_blocks", "prefix_match_blocks")

    def _get_total_blocks(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取总缓存块数"""
        return self._get_metric(worker_id, context, "total_blocks", "prefix_total_blocks")

    def _get_running_requests(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取运行中的请求数"""
        return self._get_metric(worker_id, context, "running_requests", "active_requests")

    def _get_token_load(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取Token负载"""
        return self._get_metric(worker_id, context, "token_load", "total_tokens")

    def _get_lru_position(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取LRU位置"""
        return self._get_metric(worker_id, context, "lru_position", "lru_rank")

    def _is_cold_request(self, context: dict[str, Any]) -> bool:
        """判断是否为冷请求"""
        return bool(self._get_request_metric(context, "is_cold_request", "cold_start", "is_new"))

    def _get_extra(self, context: dict[str, Any]) -> dict[str, Any]:
        """获取额外信息"""
        return context.get("extra", {})

    def _get_latency(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取延迟（毫秒）"""
        return self._get_metric(worker_id, context, "latency", "response_time", "latency_ms")

    def _get_precise_match_blocks(self, worker_id: str, context: dict[str, Any]) -> int:
        """获取精确匹配的缓存块数"""
        return self._get_metric(worker_id, context, "precise_match_blocks", "precise_match")

    # ===== 通用辅助方法 =====

    def _get_metric(self, worker_id: str, context: dict[str, Any], *keys) -> int:
        """从上下文中获取整数值指标"""
        # 从 worker_info 获取
        worker_info = context.get("worker_info")
        if worker_info:
            for key in keys:
                if hasattr(worker_info, key):
                    return int(getattr(worker_info, key))

        # 从 metrics 获取
        metrics = context.get("metrics", {})
        if isinstance(metrics, dict) and worker_id in metrics:
            worker_metrics = metrics[worker_id]
            for key in keys:
                if key in worker_metrics:
                    return int(worker_metrics[key])

        # 从 worker_status 获取
        worker_status = context.get("worker_status")
        if worker_status and hasattr(worker_status, worker_id):
            worker = getattr(worker_status, worker_id)
            for key in keys:
                if hasattr(worker, key):
                    return int(getattr(worker, key))

        # 从 workers 字典获取
        workers = context.get("workers", {})
        if worker_id in workers:
            worker = workers[worker_id]
            for key in keys:
                if hasattr(worker, key):
                    return int(getattr(worker, key))
                if isinstance(worker, dict) and key in worker:
                    return int(worker[key])

        return 0

    def _get_string_metric(self, worker_id: str, context: dict[str, Any], *keys) -> str:
        """从上下文中获取字符串指标"""
        worker_info = context.get("worker_info")
        if worker_info:
            for key in keys:
                if hasattr(worker_info, key):
                    return str(getattr(worker_info, key))

        workers = context.get("workers", {})
        if worker_id in workers:
            worker = workers[worker_id]
            for key in keys:
                if hasattr(worker, key):
                    return str(getattr(worker, key))
                if isinstance(worker, dict) and key in worker:
                    return str(worker[key])

        return ""

    def _get_dict_metric(self, worker_id: str, context: dict[str, Any], *keys) -> dict[str, int]:
        """从上下文中获取字典指标"""
        workers = context.get("workers", {})
        if worker_id in workers:
            worker = workers[worker_id]
            for key in keys:
                if hasattr(worker, key):
                    val = getattr(worker, key)
                    if isinstance(val, dict):
                        return val
                if isinstance(worker, dict) and key in worker:
                    val = worker[key]
                    if isinstance(val, dict):
                        return val

        return {}

    def _get_request_metric(self, context: dict[str, Any], *keys) -> Any:
        """从请求上下文中获取指标"""
        request = context.get("request")
        if request:
            for key in keys:
                if hasattr(request, key):
                    return getattr(request, key)

        for key in keys:
            if key in context:
                return context[key]

        return (
            "" if keys[0] in ["target_model", "model", "model_name", "context_length_range"] else 0
        )

    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        对工作器进行评分（单个工作器）

        Args:
            worker_id: 工作器 ID
            context: 评分上下文，需包含工作器状态信息

        Returns:
            分数 [0, 1]
        """
        # 如果CGO库未加载，使用本地降级实现
        if self._lib is None:
            logger.warning("CGO library not available, using fallback implementation")
            return self._fallback_score(worker_id, context)

        # 调用CGO实现
        worker = self._build_worker_info(worker_id, context)
        config = self.config.get("scorer_config", {})
        results = self._call_go_scorer([worker], config)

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

        # 构建工作器信息列表
        workers = []
        for worker_id in worker_ids:
            worker_info = self._build_worker_info(worker_id, context)
            workers.append(worker_info)

        # 调用CGO实现
        config = self.config.get("scorer_config", {})
        results = self._call_go_scorer(workers, config)

        # 转换结果格式
        scores = {}
        for result in results:
            scores[result["worker_id"]] = result["score"]

        return scores

    def _fallback_score(self, worker_id: str, context: dict[str, Any]) -> float:
        """
        降级评分实现（当CGO库不可用时使用）

        实现与Go版本相同的算法
        """
        workers = context.get("workers", {})
        worker_ids = list(workers.keys()) if workers else []

        if self._scorer_type == "queue-depth-scorer":
            return self._fallback_queue_depth(worker_id, context, worker_ids)
        elif self._scorer_type == "load-aware-scorer":
            return self._fallback_load_aware(worker_id, context)
        elif self._scorer_type == "kv-cache-utilization-scorer":
            return self._fallback_kv_cache(worker_id, context)
        elif self._scorer_type == "running-requests-size-scorer":
            return self._fallback_running_requests(worker_id, context, worker_ids)
        elif self._scorer_type == "token-load-scorer":
            return self._fallback_token_load(worker_id, context)

        # 默认返回中性分数
        return 0.5

    def _fallback_queue_depth(
        self, worker_id: str, context: dict[str, Any], worker_ids: list[str]
    ) -> float:
        """队列深度降级实现"""
        queue_sizes = []
        for wid in worker_ids:
            queue_sizes.append(self._get_queue_size(wid, context))

        if not queue_sizes:
            return 1.0

        min_queue = min(queue_sizes)
        max_queue = max(queue_sizes)

        if max_queue == min_queue:
            return 1.0

        queue_size = self._get_queue_size(worker_id, context)
        return float(max_queue - queue_size) / float(max_queue - min_queue)

    def _fallback_load_aware(self, worker_id: str, context: dict[str, Any]) -> float:
        """负载感知降级实现"""
        threshold = self.config.get("threshold", 128)
        queue_size = self._get_queue_size(worker_id, context)

        if queue_size == 0:
            return 0.5

        if queue_size > threshold:
            queue_size = threshold

        return 0.5 * (1.0 - float(queue_size) / float(threshold))

    def _fallback_kv_cache(self, worker_id: str, context: dict[str, Any]) -> float:
        """KV缓存利用率降级实现"""
        usage = self._get_kv_cache_usage(worker_id, context)
        score = 1.0 - usage
        return max(0.0, score)

    def _fallback_running_requests(
        self, worker_id: str, context: dict[str, Any], worker_ids: list[str]
    ) -> float:
        """运行中请求数降级实现"""
        running_requests_list = []
        for wid in worker_ids:
            running_requests_list.append(self._get_running_requests(wid, context))

        if not running_requests_list:
            return 1.0

        min_rr = min(running_requests_list)
        max_rr = max(running_requests_list)

        if max_rr == min_rr:
            return 1.0

        rr = self._get_running_requests(worker_id, context)
        return float(max_rr - rr) / float(max_rr - min_rr)

    def _fallback_token_load(self, worker_id: str, context: dict[str, Any]) -> float:
        """Token负载降级实现"""
        threshold = self.config.get("queue_threshold_tokens", 4194304)
        token_load = self._get_token_load(worker_id, context)

        if token_load <= 0:
            return 1.0

        if token_load > threshold:
            token_load = threshold

        return 1.0 - float(token_load) / float(threshold)


# ===== 各个具体Scorer的便捷类 =====


class QueueDepthScorerCGO(CGOScorer):
    """队列深度评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "queue-depth-scorer"
        super().__init__(name, config)


class LoadAwareScorerCGO(CGOScorer):
    """负载感知评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "load-aware-scorer"
        super().__init__(name, config)


class KVCacheUtilizationScorerCGO(CGOScorer):
    """KV缓存利用率评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "kv-cache-utilization-scorer"
        super().__init__(name, config)


class ContextLengthAwareScorerCGO(CGOScorer):
    """上下文长度感知评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "context-length-aware"
        super().__init__(name, config)


class LoraAffinityScorerCGO(CGOScorer):
    """LoRA亲和性评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "lora-affinity-scorer"
        super().__init__(name, config)


class NoHitLRUScorerCGO(CGOScorer):
    """冷请求LRU评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "no-hit-lru-scorer"
        super().__init__(name, config)


class PrefixCacheScorerCGO(CGOScorer):
    """前缀缓存评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "prefix-cache-scorer"
        super().__init__(name, config)


class RunningRequestsSizeScorerCGO(CGOScorer):
    """运行中请求数评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "running-requests-size-scorer"
        super().__init__(name, config)


class SessionAffinityScorerCGO(CGOScorer):
    """会话亲和性评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "session-affinity-scorer"
        super().__init__(name, config)


class TokenLoadScorerCGO(CGOScorer):
    """Token负载评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "token-load-scorer"
        super().__init__(name, config)


class LatencyScorerCGO(CGOScorer):
    """延迟评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "latency-scorer"
        super().__init__(name, config)


class PrecisePrefixCacheScorerCGO(CGOScorer):
    """精确前缀缓存评分器（CGO版本）"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "precise-prefix-cache-scorer"
        super().__init__(name, config)


class CompositeScorerCGO(CGOScorer):
    """组合评分器（CGO版本）- 调用多个scorer进行综合评分

    参考 llm-d-inference-scheduler/pkg/epp/scheduling/scheduler_profile.go 的 runScorerPlugins 实现

    配置示例:
    {
        "scorers": [
            {"type": "queue-depth-scorer", "name": "queue_depth", "weight": 0.3, "config": "{}"},
            {"type": "load-aware-scorer", "name": "load_aware", "weight": 0.3, "config": "{}"},
            {"type": "kv-cache-utilization-scorer", "name": "kv_cache", "weight": 0.4, "config": "{}"}
        ],
        "debug": false
    }
    """

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "composite-scorer"
        super().__init__(name, config)


class CompositeScorerNormalizedCGO(CGOScorer):
    """组合评分器（归一化版本，CGO实现）

    与 CompositeScorerCGO 类似，但会对最终分数进行归一化处理，使分数范围在 [0, 1] 之间。
    """

    def __init__(self, name: str, config: dict[str, Any] = None):
        config = config or {}
        config["scorer_type"] = "composite-scorer-normalized"
        super().__init__(name, config)
