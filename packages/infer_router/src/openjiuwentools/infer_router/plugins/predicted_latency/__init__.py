"""延迟预测模块 - 基于 XGBoost 模型的推理延迟预测

参考: llm-d-inference-scheduler/pkg/epp/framework/plugins/requestcontrol/dataproducer/predictedlatency

功能:
1. 通过 sidecar 调用 XGBoost 模型进行批量延迟预测
2. 收集训练数据（TTFT/TPOT）用于模型训练
3. 维护运行中的请求队列和 token 计数器
4. 支持 SLO 上下文管理

模块结构:
- predictor.py: 延迟预测器客户端，调用 sidecar
- plugin.py: 数据生产者插件
- scorer.py: 延迟评分器（使用预测结果）
- manager.py: 延迟管理器（全局实例管理）
- config.py: 配置类
- constants.py: 常量定义
"""

from openjiuwentools.infer_router.plugins.predicted_latency.config import (
    DefaultConfig,
    LatencyConfig,
)
from openjiuwentools.infer_router.plugins.predicted_latency.constants import (
    LatencyDataProviderPluginType,
    TPOTSLOHeaderKey,
    TTFTSLOHeaderKey,
)
from openjiuwentools.infer_router.plugins.predicted_latency.manager import (
    LatencyManager,
    get_latency_manager,
    init_latency_manager,
)
from openjiuwentools.infer_router.plugins.predicted_latency.plugin import PredictedLatencyPlugin
from openjiuwentools.infer_router.plugins.predicted_latency.predictor import (
    LatencyPredictor,
    PredictionRequest,
    PredictionResponse,
    TrainingSample,
)
from openjiuwentools.infer_router.plugins.predicted_latency.scorer import LatencyScorer

__all__ = [
    # 预测器
    "LatencyPredictor",
    "PredictionRequest",
    "PredictionResponse",
    "TrainingSample",
    # 插件
    "PredictedLatencyPlugin",
    # 评分器
    "LatencyScorer",
    # 管理器
    "LatencyManager",
    "get_latency_manager",
    "init_latency_manager",
    # 配置
    "LatencyConfig",
    "DefaultConfig",
    # 常量
    "LatencyDataProviderPluginType",
    "TTFTSLOHeaderKey",
    "TPOTSLOHeaderKey",
]
