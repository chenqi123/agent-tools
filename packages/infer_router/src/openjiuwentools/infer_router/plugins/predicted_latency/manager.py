"""延迟预测管理器 - 管理全局 PredictedLatencyPlugin 实例

集成到路由流程:
1. 路由前调用 produce 获取延迟预测
2. 响应返回后调用 record_response 收集训练数据
"""

from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.predicted_latency.config import (
    LatencyConfig,
    parse_config,
)
from openjiuwentools.infer_router.plugins.predicted_latency.plugin import PredictedLatencyPlugin


class LatencyManager:
    """延迟预测管理器"""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = parse_config(config) if config else LatencyConfig()
        self.plugin: PredictedLatencyPlugin | None = None
        self._started = False

    def start(self) -> None:
        """启动延迟预测管理器"""
        if self._started:
            return

        self.plugin = PredictedLatencyPlugin(
            name="latency-prediction-plugin",
            config=self.config.to_dict() if hasattr(self.config, "to_dict") else {},
        )
        self.plugin.start()
        self._started = True
        logger.info("LatencyManager started")

    def stop(self) -> None:
        """停止延迟预测管理器"""
        if not self._started:
            return

        if self.plugin:
            self.plugin.stop()
            self.plugin = None
        self._started = False
        logger.info("LatencyManager stopped")

    def produce(
        self,
        request: dict[str, Any],
        endpoints: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """批量预测延迟

        Args:
            request: 请求信息，包含 request_id, model, input_tokens, output_tokens 等
            endpoints: 候选端点列表

        Returns:
            包含 predictions 的字典，格式: {endpoint_name: {"ttft": ms, "tpot": ms}}
        """
        if not self._started or not self.plugin:
            logger.warning("LatencyManager not started, skipping produce")
            return {}

        try:
            return self.plugin.produce(request, endpoints)
        except (RuntimeError, ValueError) as e:
            logger.error(f"Error in produce: {e}")
            return {}

    def record_response(
        self,
        request: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        """记录响应数据，收集训练样本

        Args:
            request: 请求信息
            response: 响应信息，包含 ttft, tpot_observations 等
        """
        if not self._started or not self.plugin:
            logger.warning("LatencyManager not started, skipping record_response")
            return

        try:
            self.plugin.record_response(request, response)
        except (RuntimeError, ValueError) as e:
            logger.error(f"Error in record_response: {e}")

    def pre_request(
        self,
        request: dict[str, Any],
        scheduling_result: dict[str, Any],
    ) -> None:
        """调度决策后的记录

        Args:
            request: 请求信息
            scheduling_result: 调度结果，包含选中的 endpoint
        """
        if not self._started or not self.plugin:
            return

        try:
            self.plugin.pre_request(request, scheduling_result)
        except (RuntimeError, ValueError) as e:
            logger.error(f"Error in pre_request: {e}")


_latency_manager: LatencyManager | None = None


def get_latency_manager() -> LatencyManager | None:
    """获取全局延迟管理器实例"""
    return _latency_manager


def init_latency_manager(config: dict[str, Any] | None = None) -> LatencyManager:
    """初始化全局延迟管理器"""
    global _latency_manager
    _latency_manager = LatencyManager(config)
    return _latency_manager
