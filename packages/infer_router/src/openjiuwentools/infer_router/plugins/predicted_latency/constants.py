"""延迟预测模块常量定义

参考: llm-d-inference-scheduler/pkg/epp/framework/plugins/requestcontrol/dataproducer/predictedlatency/constants
"""

# 插件类型名称
LatencyDataProviderPluginType = "predicted-latency-producer"

# SLO 头部键名
TTFTSLOHeaderKey = "x-slo-ttft-ms"  # Time To First Token SLO
TPOTSLOHeaderKey = "x-slo-tpot-ms"  # Time Per Output Token SLO

# 默认配置值
DefaultSamplingMean = 1000
DefaultMaxDecodeTokenSamplesForPrediction = 0
DefaultSLOBufferFactor = 1.0
DefaultContextTTL = 5 * 60  # 5分钟（秒）
DefaultPredictInProduce = True

# Sidecar 默认配置
DefaultSidecarHost = "localhost"
DefaultSidecarPort = 8080
DefaultPredictEndpoint = "/predict"
DefaultTrainEndpoint = "/train"
