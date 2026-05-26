"""延迟预测模块配置类"""

from typing import Any

from openjiuwentools.infer_router.plugins.predicted_latency.constants import (
    DEFAULT_CONTEXT_TTL,
    DEFAULT_MAX_DECODE_TOKEN_SAMPLES_FOR_PREDICTION,
    DEFAULT_PREDICT_IN_PRODUCE,
    DEFAULT_SAMPLING_MEAN,
    DEFAULT_SIDECAR_HOST,
    DEFAULT_SIDECAR_PORT,
    DEFAULT_SLO_BUFFER_FACTOR,
)


class SidecarConfig:
    """Sidecar 配置 - 支持训练和预测不同URL，支持预测多URL负载均衡"""

    def __init__(
        self,
        host: str = None,
        port: int = None,
        prediction_urls: list[str] | None = None,
        training_url: str | None = None,
    ):
        self.host = host or DEFAULT_SIDECAR_HOST
        self.port = port or DEFAULT_SIDECAR_PORT
        self.prediction_urls = prediction_urls or []
        self.training_url = training_url

    @property
    def url(self) -> str:
        """获取 sidecar 基础 URL（向后兼容）"""
        return f"http://{self.host}:{self.port}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "prediction_urls": self.prediction_urls,
            "training_url": self.training_url,
        }


class LatencyConfig:
    """延迟预测模块配置"""

    def __init__(
        self,
        sampling_mean: float = None,
        max_decode_token_samples_for_prediction: int = None,
        slo_buffer_factor: float = None,
        context_ttl: int = None,
        streaming_mode: bool = False,
        predict_in_produce: bool = None,
        prefix_match_info_producer_name: str = "",
        sidecar_config: SidecarConfig | None = None,
    ):
        self.sampling_mean = sampling_mean or DEFAULT_SAMPLING_MEAN
        self.max_decode_token_samples_for_prediction = (
            max_decode_token_samples_for_prediction
            or DEFAULT_MAX_DECODE_TOKEN_SAMPLES_FOR_PREDICTION
        )
        self.slo_buffer_factor = slo_buffer_factor or DEFAULT_SLO_BUFFER_FACTOR
        self.context_ttl = context_ttl or DEFAULT_CONTEXT_TTL
        self.streaming_mode = streaming_mode
        self.predict_in_produce = (
            predict_in_produce if predict_in_produce is not None else DEFAULT_PREDICT_IN_PRODUCE
        )
        self.prefix_match_info_producer_name = prefix_match_info_producer_name
        self.sidecar_config = sidecar_config or SidecarConfig()

    def validate(self) -> None:
        """验证配置有效性"""
        errors = []

        if self.sampling_mean <= 0:
            errors.append(f"sampling_mean must be > 0, got {self.sampling_mean}")

        if self.max_decode_token_samples_for_prediction < 0:
            errors.append(
                f"max_decode_token_samples_for_prediction must be >= 0, "
                f"got {self.max_decode_token_samples_for_prediction}"
            )

        if self.slo_buffer_factor <= 0:
            errors.append(f"slo_buffer_factor must be > 0, got {self.slo_buffer_factor}")

        if self.context_ttl <= 0:
            errors.append(f"context_ttl must be > 0, got {self.context_ttl}")

        if errors:
            raise ValueError("Invalid LatencyConfig: " + ", ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampling_mean": self.sampling_mean,
            "max_decode_token_samples_for_prediction": (
                self.max_decode_token_samples_for_prediction
            ),
            "slo_buffer_factor": self.slo_buffer_factor,
            "context_ttl": self.context_ttl,
            "streaming_mode": self.streaming_mode,
            "predict_in_produce": self.predict_in_produce,
            "prefix_match_info_producer_name": self.prefix_match_info_producer_name,
            "sidecar_config": self.sidecar_config.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LatencyConfig":
        """从字典创建配置"""
        sidecar_data = data.get("sidecar_config", {})
        return cls(
            sampling_mean=data.get("sampling_mean"),
            max_decode_token_samples_for_prediction=data.get(
                "max_decode_token_samples_for_prediction"
            ),
            slo_buffer_factor=data.get("slo_buffer_factor"),
            context_ttl=data.get("context_ttl"),
            streaming_mode=data.get("streaming_mode", False),
            predict_in_produce=data.get("predict_in_produce"),
            prefix_match_info_producer_name=data.get("prefix_match_info_producer_name", ""),
            sidecar_config=SidecarConfig(
                host=sidecar_data.get("host"),
                port=sidecar_data.get("port"),
                prediction_urls=sidecar_data.get("prediction_urls", []),
                training_url=sidecar_data.get("training_url"),
            ),
        )


# 默认配置
DefaultConfig = LatencyConfig()


def parse_config(raw_config: dict | None) -> LatencyConfig:
    """解析配置"""
    if not raw_config:
        return DefaultConfig

    config = LatencyConfig.from_dict(raw_config)
    config.validate()
    return config
