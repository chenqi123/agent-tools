import logging
import re
from typing import Optional

from prometheus_client import CollectorRegistry, Gauge, REGISTRY, generate_latest
from vllm.config import VllmConfig
from vllm.v1.metrics.loggers import StatLoggerBase
from vllm.v1.metrics.stats import IterationStats, SchedulerStats

logger = logging.getLogger("jiuwen.metrics")

JIUWEN_COMPONENT_REGISTRY = CollectorRegistry()

_VLLM_PREFIX_RE = re.compile(r"^(# (HELP|TYPE) )?(vllm:)")

_LABEL_MODEL = "model"
_LABEL_COMPONENT = "jiuwen_component"
_LABEL_DP_RANK = "dp_rank"


class JiuwenBackendMetrics:
    """Prometheus metrics for Jiuwen vLLM backend."""

    def __init__(
        self,
        registry: Optional[CollectorRegistry] = JIUWEN_COMPONENT_REGISTRY,
        model_name: str = "",
        component_name: str = "",
    ) -> None:
        self.model_name = model_name
        self.component_name = component_name

        self.total_blocks = Gauge(
            "jiuwen_component_kv_cache_total_blocks",
            "Total number of KV cache blocks available on the worker.",
            labelnames=[_LABEL_MODEL, _LABEL_COMPONENT, _LABEL_DP_RANK],
            registry=registry,
        )
        self.gpu_cache_usage_percent = Gauge(
            "jiuwen_component_gpu_cache_usage_percent",
            "GPU cache usage as a percentage (0.0-1.0).",
            labelnames=[_LABEL_MODEL, _LABEL_COMPONENT, _LABEL_DP_RANK],
            registry=registry,
        )
        self.model_load_time = Gauge(
            "jiuwen_component_model_load_time_seconds",
            "Model load time in seconds.",
            labelnames=[_LABEL_MODEL, _LABEL_COMPONENT],
            registry=registry,
        )

    def _rank_labels(self, dp_rank: str) -> dict:
        return {
            _LABEL_MODEL: self.model_name,
            _LABEL_COMPONENT: self.component_name,
            _LABEL_DP_RANK: dp_rank,
        }

    def set_total_blocks(self, dp_rank: str, value: int) -> None:
        self.total_blocks.labels(**self._rank_labels(dp_rank)).set(value)

    def set_gpu_cache_usage(self, dp_rank: str, value: float) -> None:
        self.gpu_cache_usage_percent.labels(**self._rank_labels(dp_rank)).set(value)

    def set_model_load_time(self, value: float) -> None:
        self.model_load_time.labels(
            **{_LABEL_MODEL: self.model_name, _LABEL_COMPONENT: self.component_name}
        ).set(value)


class JiuwenStatLogger(StatLoggerBase):
    """Stat logger that publishes KV cache metrics to Prometheus."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        dp_rank: int = 0,
        component_gauges: Optional[JiuwenBackendMetrics] = None,
    ) -> None:
        self.vllm_config = vllm_config
        self.dp_rank = dp_rank
        self.component_gauges = component_gauges or JiuwenBackendMetrics()
        self.num_gpu_block = 1
        self.kv_cache_usage = 0.0
        self.num_running_reqs = 0
        self.num_waiting_reqs = 0

    def set_num_gpu_block(self, num_blocks: int) -> None:
        self.num_gpu_block = num_blocks

    def record(
        self,
        scheduler_stats: SchedulerStats | None = None,
        iteration_stats: IterationStats | None = None,
        mm_cache_stats=None,
        engine_idx: int = 0,
    ) -> None:
        if scheduler_stats is None:
            return
        self.kv_cache_usage = scheduler_stats.kv_cache_usage
        self.num_running_reqs = scheduler_stats.num_running_reqs
        self.num_waiting_reqs = scheduler_stats.num_waiting_reqs
        dp_rank_str = str(self.dp_rank)
        self.component_gauges.set_total_blocks(dp_rank_str, self.num_gpu_block)
        self.component_gauges.set_gpu_cache_usage(
            dp_rank_str, self.kv_cache_usage
        )

    def get_metrics(self) -> dict:
        active_decode_blocks = int(self.num_gpu_block * self.kv_cache_usage)
        return {
            "num_gpu_block": self.num_gpu_block,
            "kv_cache_usage": self.kv_cache_usage,
            "active_decode_blocks": active_decode_blocks,
            "num_running_reqs": self.num_running_reqs,
            "num_waiting_reqs": self.num_waiting_reqs,
        }

    def init_publish(self) -> None:
        dp_rank_str = str(self.dp_rank)
        self.component_gauges.set_total_blocks(dp_rank_str, 0)
        self.component_gauges.set_gpu_cache_usage(dp_rank_str, 0.0)

    def log_engine_initialized(self) -> None:
        num_gpu_blocks = self.vllm_config.cache_config.num_gpu_blocks
        if num_gpu_blocks:
            self.num_gpu_block = num_gpu_blocks
        logger.info(
            "JiuwenStatLogger ready, num_gpu_blocks=%d, Prometheus metrics active",
            self.num_gpu_block,
        )


class StatLoggerFactory:
    """Factory for creating stat logger instances. Required by vLLM."""

    def __init__(
        self,
        component_gauges: Optional[JiuwenBackendMetrics] = None,
    ) -> None:
        self.component_gauges = component_gauges
        self.created_logger: Optional[JiuwenStatLogger] = None

    def __call__(self, vllm_config: VllmConfig, dp_rank: int) -> StatLoggerBase:
        stat_logger = JiuwenStatLogger(
            vllm_config=vllm_config,
            dp_rank=dp_rank,
            component_gauges=self.component_gauges,
        )
        self.created_logger = stat_logger
        return stat_logger

    def get_metrics(self) -> dict:
        if self.created_logger:
            return self.created_logger.get_metrics()
        return {}

    def set_num_gpu_blocks_all(self, num_blocks: int) -> None:
        if self.created_logger:
            self.created_logger.set_num_gpu_block(num_blocks)

    def init_publish(self) -> None:
        if self.created_logger:
            self.created_logger.init_publish()


def collect_all_metrics() -> bytes:
    """收集 jiuwen 自定义指标 + vLLM 内置指标（vllm: 前缀），合并返回。"""
    jiuwen_output = generate_latest(JIUWEN_COMPONENT_REGISTRY)

    vllm_raw = generate_latest(REGISTRY).decode("utf-8")
    vllm_lines = [
        line for line in vllm_raw.split("\n")
        if line.strip() and _VLLM_PREFIX_RE.match(line)
    ]
    vllm_output = ("\n".join(vllm_lines) + "\n").encode("utf-8") if vllm_lines else b""

    return jiuwen_output + vllm_output
