"""延迟预测器客户端 - 调用 sidecar 进行 XGBoost 延迟预测

参考: llm-d-inference-scheduler/pkg/epp/framework/plugins/requestcontrol/dataproducer/predictedlatency/latencypredictorclient
"""

from urllib.parse import urljoin

import httpx
from loguru import logger


class PredictionRequest:
    """延迟预测请求"""

    def __init__(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        endpoint_name: str = "",
        streaming: bool = False,
        kv_cache_percentage: float = 0.0,  # 范围: 0.0 - 1.0 (必需)
        num_request_waiting: int = 0,  # 必需
        num_request_running: int = 0,  # 必需
        prefix_cache_score: float = 0.0,  # 范围: 0.0 - 1.0 (必需)
        pod_type: str = "",  # 'prefill', 'decode', 或 ''
        prefill_tokens_in_flight: int = 0,
        decode_tokens_in_flight: int = 0,
        **kwargs,
    ):
        self.model_name = model_name
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.endpoint_name = endpoint_name
        self.streaming = streaming
        self.kv_cache_percentage = kv_cache_percentage
        self.num_request_waiting = num_request_waiting
        self.num_request_running = num_request_running
        self.prefix_cache_score = prefix_cache_score
        self.pod_type = pod_type
        self.prefill_tokens_in_flight = prefill_tokens_in_flight
        self.decode_tokens_in_flight = decode_tokens_in_flight
        self.extra_features = kwargs

    def to_dict(self) -> dict:
        """转换为字典 - 匹配预测服务期望的字段格式"""
        return {
            "input_token_length": self.input_tokens,
            "num_tokens_generated": self.output_tokens,
            "kv_cache_percentage": self.kv_cache_percentage,
            "num_request_waiting": self.num_request_waiting,
            "num_request_running": self.num_request_running,
            "prefix_cache_score": self.prefix_cache_score,
            "pod_type": self.pod_type,
            "prefill_tokens_in_flight": self.prefill_tokens_in_flight,
            "decode_tokens_in_flight": self.decode_tokens_in_flight,
        }


class PredictionResponse:
    """延迟预测响应"""

    def __init__(self, ttft: float, tpot: float):
        self.ttft = ttft  # Time To First Token (ms)
        self.tpot = tpot  # Time Per Output Token (ms)

    @classmethod
    def from_dict(cls, data: dict) -> "PredictionResponse":
        # 服务返回的字段名是 ttft_ms 和 tpot_ms
        return cls(
            ttft=data.get("ttft_ms", 0.0),
            tpot=data.get("tpot_ms", 0.0),
        )


class TrainingSample:
    """训练样本"""

    def __init__(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        ttft: float,
        tpot: float,
        endpoint_name: str = "",
        streaming: bool = False,
        kv_cache_percentage: float = 0.0,  # 范围: 0.0 - 1.0
        num_request_waiting: int = 0,
        num_request_running: int = 0,
        prefix_cache_score: float = 0.0,  # 范围: 0.0 - 1.0
        **kwargs,
    ):
        self.model_name = model_name
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.ttft = ttft
        self.tpot = tpot
        self.endpoint_name = endpoint_name
        self.streaming = streaming
        self.kv_cache_percentage = kv_cache_percentage
        self.num_request_waiting = num_request_waiting
        self.num_request_running = num_request_running
        self.prefix_cache_score = prefix_cache_score
        self.extra_features = kwargs

    def to_dict(self) -> dict:
        """转换为字典 - 匹配训练服务期望的字段格式"""
        return {
            "model_name": self.model_name,
            "input_token_length": self.input_tokens,  # 服务期望的字段名
            "num_tokens_generated": self.output_tokens,  # 服务期望的字段名
            "actual_ttft_ms": self.ttft,  # 服务期望的字段名
            "actual_tpot_ms": self.tpot,  # 服务期望的字段名
            "endpoint_name": self.endpoint_name,
            "streaming": self.streaming,
            "kv_cache_percentage": self.kv_cache_percentage,
            "num_request_waiting": self.num_request_waiting,
            "num_request_running": self.num_request_running,
            "prefix_cache_score": self.prefix_cache_score,
        }


class LatencyPredictor:
    """延迟预测器客户端 - 支持训练和预测不同URL，支持预测多URL负载均衡"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8080,
        timeout: int = 30,
        prediction_urls: list[str] | None = None,
        training_url: str | None = None,
    ):
        """
        初始化延迟预测器

        Args:
            host: 主机名（向后兼容参数）
            port: 端口号（向后兼容参数）
            timeout: 请求超时时间（秒）
            prediction_urls: 预测服务URL列表，支持多个URL进行负载均衡
            training_url: 训练服务URL，与预测服务可不同

        如果提供了 prediction_urls，则使用 prediction_urls 进行预测；
        否则使用 host:port 构造默认的预测URL。
        如果提供了 training_url，则使用 training_url 进行训练；
        否则使用 host:port 构造默认的训练URL。
        """
        self.host = host
        self.port = port
        self.timeout = timeout

        # 预测URL列表 - 支持多URL负载均衡
        if prediction_urls and len(prediction_urls) > 0:
            self.prediction_urls = prediction_urls
        else:
            self.prediction_urls = [f"http://{host}:{port}"]

        # 训练URL - 可与预测URL不同
        if training_url:
            self.training_url = training_url
        else:
            self.training_url = f"http://{host}:{port}"

        # 负载均衡索引
        self._prediction_index = 0

        self.client = None
        self._started = False

    def _get_next_prediction_url(self) -> str:
        """获取下一个预测URL（轮询负载均衡）"""
        url = self.prediction_urls[self._prediction_index]
        self._prediction_index = (self._prediction_index + 1) % len(self.prediction_urls)
        return url

    def start(self) -> None:
        """启动预测器"""
        if self._started:
            return

        self.client = httpx.Client(
            timeout=httpx.Timeout(self.timeout),
            limits=httpx.Limits(max_keepalive_connections=100),
        )
        self._started = True
        logger.info(
            f"LatencyPredictor started. Prediction URLs: {self.prediction_urls}, Training URL: {self.training_url}"
        )

    def stop(self) -> None:
        """停止预测器"""
        if self.client:
            self.client.close()
            self.client = None
        self._started = False
        logger.info("LatencyPredictor stopped")

    def predict(self, requests: list[PredictionRequest]) -> list[PredictionResponse]:
        """批量预测延迟

        Args:
            requests: 预测请求列表

        Returns:
            预测响应列表，与请求顺序对应
        """
        if not self._started:
            self.start()

        if not requests:
            return []

        # 尝试所有预测URL
        for _attempt in range(len(self.prediction_urls)):
            prediction_url = self._get_next_prediction_url()

            try:
                # 按照服务期望的格式发送数据：{"requests": [...]}
                data = {"requests": [req.to_dict() for req in requests]}
                response = self.client.post(
                    urljoin(prediction_url, "/predict/bulk"),
                    json=data,
                    headers={"Content-Type": "application/json"},
                )

                if response.status_code != 200:
                    logger.warning(
                        f"Prediction failed: {response.status_code} - {response.text}, trying next server"
                    )
                    continue

                results = response.json()
                # 服务返回的格式是 {"predictions": [...], "errors": [...], ...}
                predictions = results.get("predictions", [])
                return [
                    PredictionResponse.from_dict(p) if p else PredictionResponse(0, 0)
                    for p in predictions
                ]

            except httpx.TimeoutException:
                logger.warning(
                    f"Prediction request timed out to {prediction_url}, trying next server"
                )
                continue
            except httpx.ConnectError:
                logger.warning(
                    f"Failed to connect to prediction server at {prediction_url}, trying next server"
                )
                continue

        # 所有URL都失败
        logger.error(
            f"All prediction servers failed ({self.prediction_urls}), using fallback values"
        )
        return [PredictionResponse(0, 0) for _ in requests]

    def predict_single(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        endpoint_name: str = "",
        streaming: bool = False,
    ) -> PredictionResponse:
        """单次预测"""
        requests = [
            PredictionRequest(
                model_name=model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                endpoint_name=endpoint_name,
                streaming=streaming,
            )
        ]
        results = self.predict(requests)
        return results[0] if results else PredictionResponse(0, 0)

    def train(self, samples: list[TrainingSample]) -> bool:
        """提交训练样本

        Args:
            samples: 训练样本列表

        Returns:
            是否成功
        """
        if not self._started:
            self.start()

        if not samples:
            return True

        try:
            # 按照服务期望的格式发送数据：{"entries": [...]}
            data = {"entries": [sample.to_dict() for sample in samples]}
            response = self.client.post(
                urljoin(self.training_url, "/add_training_data_bulk"),
                json=data,
                headers={"Content-Type": "application/json"},
            )

            # 训练端点返回 202 Accepted
            if response.status_code not in [200, 202]:
                logger.error(f"Training failed: {response.status_code} - {response.text}")
                return False

            return True

        except httpx.TimeoutException:
            logger.error(f"Training request timed out to {self.training_url}")
            return False
        except httpx.ConnectError:
            logger.error(f"Failed to connect to training server at {self.training_url}")
            return False
        except Exception as e:
            logger.error(f"Training request failed: {e}")
            return False

    def health_check(self) -> bool:
        """健康检查 - 检查所有预测服务"""
        if not self._started:
            self.start()

        for url in self.prediction_urls:
            try:
                response = self.client.get(urljoin(url, "/health"))
                if response.status_code == 200:
                    return True
            except Exception as e:
                logger.debug(f"Health check failed for {url}: {e}")

        # 检查训练服务
        try:
            response = self.client.get(urljoin(self.training_url, "/health"))
            if response.status_code == 200:
                return True
        except Exception as e:
            logger.debug(f"Health check failed for training server {self.training_url}: {e}")

        return False


class AsyncLatencyPredictor:
    """异步版本的延迟预测器 - 支持训练和预测不同URL，支持预测多URL负载均衡"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8080,
        timeout: int = 30,
        prediction_urls: list[str] | None = None,
        training_url: str | None = None,
    ):
        """
        初始化异步延迟预测器

        Args:
            host: 主机名（向后兼容参数）
            port: 端口号（向后兼容参数）
            timeout: 请求超时时间（秒）
            prediction_urls: 预测服务URL列表，支持多个URL进行负载均衡
            training_url: 训练服务URL，与预测服务可不同
        """
        self.host = host
        self.port = port
        self.timeout = timeout

        # 预测URL列表 - 支持多URL负载均衡
        if prediction_urls and len(prediction_urls) > 0:
            self.prediction_urls = prediction_urls
        else:
            self.prediction_urls = [f"http://{host}:{port}"]

        # 训练URL - 可与预测URL不同
        if training_url:
            self.training_url = training_url
        else:
            self.training_url = f"http://{host}:{port}"

        # 负载均衡索引
        self._prediction_index = 0

        self.client = None
        self._started = False

    def _get_next_prediction_url(self) -> str:
        """获取下一个预测URL（轮询负载均衡）"""
        url = self.prediction_urls[self._prediction_index]
        self._prediction_index = (self._prediction_index + 1) % len(self.prediction_urls)
        return url

    async def start(self) -> None:
        """启动预测器"""
        if self._started:
            return

        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout),
            limits=httpx.Limits(max_keepalive_connections=100),
        )
        self._started = True
        logger.info(
            f"AsyncLatencyPredictor started. Prediction URLs: {self.prediction_urls}, Training URL: {self.training_url}"
        )

    async def stop(self) -> None:
        """停止预测器"""
        if self.client:
            await self.client.aclose()
            self.client = None
        self._started = False
        logger.info("AsyncLatencyPredictor stopped")

    async def predict(self, requests: list[PredictionRequest]) -> list[PredictionResponse]:
        """批量预测延迟"""
        if not self._started:
            await self.start()

        if not requests:
            return []

        # 尝试所有预测URL
        for _attempt in range(len(self.prediction_urls)):
            prediction_url = self._get_next_prediction_url()

            try:
                # 按照服务期望的格式发送数据：{"requests": [...]}
                data = {"requests": [req.to_dict() for req in requests]}
                response = await self.client.post(
                    urljoin(prediction_url, "/predict/bulk"),
                    json=data,
                    headers={"Content-Type": "application/json"},
                )

                if response.status_code != 200:
                    logger.warning(
                        f"Prediction failed: {response.status_code} - {response.text}, trying next server"
                    )
                    continue

                results = response.json()
                # 服务返回的格式是 {"predictions": [...], "errors": [...], ...}
                predictions = results.get("predictions", [])
                return [
                    PredictionResponse.from_dict(p) if p else PredictionResponse(0, 0)
                    for p in predictions
                ]

            except httpx.TimeoutException:
                logger.warning(
                    f"Prediction request timed out to {prediction_url}, trying next server"
                )
                continue
            except httpx.ConnectError:
                logger.warning(
                    f"Failed to connect to prediction server at {prediction_url}, trying next server"
                )
                continue

        # 所有URL都失败
        logger.error(
            f"All prediction servers failed ({self.prediction_urls}), using fallback values"
        )
        return [PredictionResponse(0, 0) for _ in requests]

    async def predict_single(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        endpoint_name: str = "",
        streaming: bool = False,
    ) -> PredictionResponse:
        """单次预测"""
        requests = [
            PredictionRequest(
                model_name=model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                endpoint_name=endpoint_name,
                streaming=streaming,
            )
        ]
        results = await self.predict(requests)
        return results[0] if results else PredictionResponse(0, 0)

    async def train(self, samples: list[TrainingSample]) -> bool:
        """提交训练样本"""
        if not self._started:
            await self.start()

        if not samples:
            return True

        try:
            # 按照服务期望的格式发送数据：{"entries": [...]}
            data = {"entries": [sample.to_dict() for sample in samples]}
            response = await self.client.post(
                urljoin(self.training_url, "/add_training_data_bulk"),
                json=data,
                headers={"Content-Type": "application/json"},
            )

            # 训练端点返回 202 Accepted
            if response.status_code not in [200, 202]:
                logger.error(f"Training failed: {response.status_code} - {response.text}")
                return False

            return True

        except httpx.TimeoutException:
            logger.error(f"Training request timed out to {self.training_url}")
            return False
        except httpx.ConnectError:
            logger.error(f"Failed to connect to training server at {self.training_url}")
            return False
        except Exception as e:
            logger.error(f"Training request failed: {e}")
            return False

    async def health_check(self) -> bool:
        """健康检查 - 检查所有预测服务"""
        if not self._started:
            await self.start()

        for url in self.prediction_urls:
            try:
                response = await self.client.get(urljoin(url, "/health"))
                if response.status_code == 200:
                    return True
            except Exception as e:
                logger.debug(f"Health check failed for {url}: {e}")

        # 检查训练服务
        try:
            response = await self.client.get(urljoin(self.training_url, "/health"))
            if response.status_code == 200:
                return True
        except Exception as e:
            logger.debug(f"Health check failed for training server {self.training_url}: {e}")

        return False
