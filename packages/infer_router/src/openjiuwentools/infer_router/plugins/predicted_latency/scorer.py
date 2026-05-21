"""延迟评分器 - 使用预测的延迟对端点进行评分

参考: llm-d-inference-scheduler/pkg/epp/framework/plugins/scheduling/scorer/latency

评分策略:
- 基于预测的 TTFT（Time To First Token）进行评分
- 延迟越低，评分越高
- 支持多种归一化策略
"""

import math
from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import ScorerCategory, ScorerPlugin
from openjiuwentools.infer_router.plugins.predicted_latency.plugin import PredictedLatencyPlugin


class LatencyScorer(ScorerPlugin):
    """延迟评分器

    使用预测的延迟对端点进行评分，延迟越低评分越高。

    配置参数:
    - normalize: 是否归一化（默认 True）
    - min_score: 最小分数（默认 0.0）
    - max_score: 最大分数（默认 1.0）
    - penalty_factor: 惩罚因子（默认 1.0）
    - strategy: 评分策略（'linear' | 'exponential' | 'logarithmic'）
    - scale: 缩放因子（用于指数和对数策略）
    """

    category = ScorerCategory.BALANCE

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)

        self.normalize = self.config.get("normalize", True)
        self.min_score = self.config.get("min_score", 0.0)
        self.max_score = self.config.get("max_score", 1.0)
        self.penalty_factor = self.config.get("penalty_factor", 1.0)
        self.strategy = self.config.get("strategy", "linear")
        self.scale = self.config.get("scale", 1000.0)

        self.prediction_plugin: PredictedLatencyPlugin | None = None

        self._validate_config()

    def _validate_config(self):
        """验证配置"""
        if self.min_score >= self.max_score:
            raise ValueError("min_score must be less than max_score")

        if self.penalty_factor <= 0:
            raise ValueError("penalty_factor must be > 0")

        if self.strategy not in ["linear", "exponential", "logarithmic"]:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        if self.scale <= 0:
            raise ValueError("scale must be > 0")

    def initialize(self) -> None:
        """初始化评分器"""
        self._initialized = True
        logger.info(f"LatencyScorer '{self.name}' initialized")

    def set_prediction_plugin(self, plugin: PredictedLatencyPlugin):
        """设置延迟预测插件"""
        self.prediction_plugin = plugin

    def _score_single(self, predicted_ttft: float) -> float:
        """计算单个端点的延迟分数"""
        if predicted_ttft <= 0:
            return self.max_score

        if self.strategy == "linear":
            raw_score = max(0.0, 1.0 - (predicted_ttft / self.scale))
        elif self.strategy == "exponential":
            raw_score = math.exp(-predicted_ttft / self.scale)
        elif self.strategy == "logarithmic":
            raw_score = max(0.0, 1.0 - math.log(1 + predicted_ttft) / math.log(1 + self.scale))
        else:
            raw_score = 0.0

        raw_score *= self.penalty_factor

        return raw_score

    def _normalize_scores(self, scores: dict[str, float]) -> dict[str, float]:
        """归一化分数到 [min_score, max_score] 范围"""
        if not scores:
            return scores

        values = list(scores.values())
        min_val = min(values)
        max_val = max(values)

        if max_val == min_val:
            return dict.fromkeys(scores, self.max_score)

        normalized = {}
        for key, val in scores.items():
            norm = (val - min_val) / (max_val - min_val)
            normalized[key] = self.min_score + norm * (self.max_score - self.min_score)

        return normalized

    def score(self, worker_id: str, context: dict[str, Any]) -> float:
        """对单个 worker 进行评分"""
        predictions = context.get("latency_predictions", {})

        if worker_id in predictions:
            ttft = predictions[worker_id].get("ttft", 0.0)
            score = self._score_single(ttft)
        else:
            score = self.min_score

        return score

    def batch_score(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """对多个 worker 进行批量评分"""
        scores = {}

        predictions = context.get("latency_predictions", {})

        for worker_id in worker_ids:
            if worker_id in predictions:
                ttft = predictions[worker_id].get("ttft", 0.0)
                scores[worker_id] = self._score_single(ttft)
            else:
                scores[worker_id] = self.min_score

        if self.normalize:
            scores = self._normalize_scores(scores)

        logger.debug(f"Latency scores: {scores}")

        return scores

    def shutdown(self) -> None:
        """关闭评分器"""
        self.prediction_plugin = None
        logger.info(f"LatencyScorer '{self.name}' shutdown")


class LatencyScorerCGO(LatencyScorer):
    """基于 CGO 的延迟评分器"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        super().__init__(name, config)
        self._cgo_enabled = False
        self._cgo_scorer = None

    def initialize(self) -> None:
        """初始化 CGO 库"""
        try:
            from openjiuwentools.infer_router.plugins.scorers.cgo_scorer import CGOScorer

            self._cgo_scorer = CGOScorer(
                name=f"{self.name}_cgo",
                config={"scorer_type": "latency-scorer", **self.config},
            )
            self._cgo_scorer.initialize()
            self._cgo_enabled = True
            logger.info("LatencyScorerCGO initialized successfully")
        except Exception as e:
            logger.warning(
                f"Failed to initialize CGO latency scorer: {e}, falling back to native implementation"
            )
            self._cgo_enabled = False

    def batch_score(self, worker_ids: list[str], context: dict[str, Any]) -> dict[str, float]:
        """使用 CGO 进行批量评分，如果失败则回退到原生实现"""
        if self._cgo_enabled and self._cgo_scorer:
            try:
                return self._cgo_scorer.batch_score(worker_ids, context)
            except Exception as e:
                logger.error(f"CGO scoring failed: {e}, falling back to native implementation")

        return super().batch_score(worker_ids, context)

    def shutdown(self) -> None:
        """关闭评分器"""
        if self._cgo_scorer:
            self._cgo_scorer.shutdown()
        super().shutdown()
