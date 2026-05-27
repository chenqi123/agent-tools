"""延迟预测数据生产者插件

功能:
1. Produce: 批量预测延迟
2. PreRequest: 调度时的记录（token计数器、请求队列）
3. ResponseHeader/ResponseBody: 训练数据收集（TTFT/TPOT）
4. 维护请求级别的延迟预测上下文
"""

import threading
import time
from collections import OrderedDict
from threading import Lock
from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.predicted_latency.config import parse_config
from openjiuwentools.infer_router.plugins.predicted_latency.constants import (
    LATENCY_DATA_PROVIDER_PLUGIN_TYPE,
    TPOT_SLO_HEADER_KEY,
    TTFT_SLO_HEADER_KEY,
)
from openjiuwentools.infer_router.plugins.predicted_latency.predictor import (
    LatencyPredictor,
    PredictionRequest,
    TrainingSample,
)


class PredictedLatencyContext:
    """每个请求的延迟预测上下文"""

    def __init__(self, request_id: str):
        self.request_id = request_id
        self.scheduling_request = None
        self.target_metadata = None
        self.prefill_target_metadata = None
        self.scheduling_result = None
        self.last_seen_metrics = {}
        self.last_token_timestamp = time.time()
        self.request_received_timestamp = time.time()
        self.generated_token_count = 0
        self.incoming_model_name = ""
        self.ttft = 0.0  # 实际 TTFT (ms)
        self.predicted_ttft = 0.0  # 预测的 TTFT (ms)
        self.avg_tpot = 0.0  # 实际平均 TPOT (ms)
        self.avg_predicted_tpot = 0.0  # 预测的平均 TPOT (ms)
        self.tpot_observations = []
        self.predicted_tpot_observations = []

        self.prompt_text = ""
        self.input_token_count = 0

        self.prefix_cache_scores_for_endpoints = {}
        self.predictions_for_scheduling = {}

        self.ttft_slo = 0.0
        self.avg_tpot_slo = 0.0

        # 调度时的 token 计数
        self.prefill_tokens_at_dispatch = 0
        self.prefill_tokens_at_dispatch_on_prefill = 0
        self.decode_tokens_at_dispatch = 0


class PriorityQueueItem:
    """优先级队列项"""

    def __init__(self, request_id: str, tpot: float, timestamp: float = None):
        self.request_id = request_id
        self.tpot = tpot
        self.timestamp = timestamp or time.time()


class RequestPriorityQueue:
    """请求优先级队列（按 TPOT SLO 排序）"""

    def __init__(self):
        self._items = OrderedDict()  # request_id -> PriorityQueueItem
        self._lock = Lock()

    def add(self, item: PriorityQueueItem):
        """添加项"""
        with self._lock:
            self._items[item.request_id] = item
            self._items = OrderedDict(sorted(self._items.items(), key=lambda x: x[1].tpot))

    def remove(self, request_id: str):
        """移除项"""
        with self._lock:
            if request_id in self._items:
                del self._items[request_id]

    def peek(self) -> PriorityQueueItem | None:
        """获取优先级最高的项（TPOT最小）"""
        with self._lock:
            if not self._items:
                return None
            return next(iter(self._items.values()))

    def get_size(self) -> int:
        """获取队列大小"""
        with self._lock:
            return len(self._items)


class PredictedLatencyPlugin:
    """延迟预测数据生产者插件"""

    def __init__(self, name: str, config: dict[str, Any] = None):
        self.name = name
        self.config = parse_config(config)
        self.typed_name = {"type": LATENCY_DATA_PROVIDER_PLUGIN_TYPE, "name": name}

        self.predictor = LatencyPredictor(
            host=self.config.sidecar_config.host,
            port=self.config.sidecar_config.port,
            prediction_urls=self.config.sidecar_config.prediction_urls,
            training_url=self.config.sidecar_config.training_url,
        )

        self.running_request_lists: dict[str, RequestPriorityQueue] = {}
        self._running_requests_lock = Lock()

        self.slo_context_store: dict[str, tuple[PredictedLatencyContext, float]] = {}
        self._slo_context_lock = Lock()

        self.prefill_tokens_in_flight: dict[str, int] = {}
        self._tokens_in_flight_lock = Lock()

        self._started = False
        self._cleanup_thread = None
        self._cleanup_running = False

    def start(self) -> None:
        """启动插件"""
        if self._started:
            return

        self.predictor.start()
        self._started = True
        self._cleanup_running = True
        self._cleanup_thread = self._start_cleanup_loop()

        logger.info(f"PredictedLatencyPlugin '{self.name}' started")

    def stop(self) -> None:
        """停止插件"""
        if not self._started:
            return

        self._cleanup_running = False
        if self._cleanup_thread:
            self._cleanup_thread.join(timeout=2.0)

        self.predictor.stop()
        self._started = False
        logger.info(f"PredictedLatencyPlugin '{self.name}' stopped")

    def _start_cleanup_loop(self) -> threading.Thread:
        """启动清理循环线程"""

        def cleanup_loop():
            while self._cleanup_running:
                try:
                    self._clean_expired_contexts()
                except (RuntimeError, KeyError) as e:
                    logger.error(f"Error cleaning expired contexts: {e}")
                time.sleep(1.0)

        thread = threading.Thread(target=cleanup_loop, daemon=True)
        thread.start()
        return thread

    def _clean_expired_contexts(self):
        """清理过期的 SLO 上下文"""
        current_time = time.time()
        with self._slo_context_lock:
            expired_ids = [
                req_id
                for req_id, (ctx, expiry) in self.slo_context_store.items()
                if expiry < current_time
            ]
            for req_id in expired_ids:
                ctx = self.slo_context_store.pop(req_id)[0]
                self._remove_request_from_queue(req_id, ctx)
                self._decrement_prefill_tokens(ctx)

    def _get_or_create_context(self, request_id: str) -> PredictedLatencyContext:
        """获取或创建请求上下文"""
        with self._slo_context_lock:
            if request_id in self.slo_context_store:
                ctx, _ = self.slo_context_store[request_id]
                return ctx

            ctx = PredictedLatencyContext(request_id)
            expiry = time.time() + self.config.context_ttl
            self.slo_context_store[request_id] = (ctx, expiry)
            return ctx

    def _get_context(self, request_id: str) -> PredictedLatencyContext | None:
        """获取请求上下文"""
        with self._slo_context_lock:
            if request_id in self.slo_context_store:
                return self.slo_context_store[request_id][0]
            return None

    def _delete_context(self, request_id: str) -> PredictedLatencyContext | None:
        """删除请求上下文"""
        with self._slo_context_lock:
            if request_id in self.slo_context_store:
                ctx, _ = self.slo_context_store.pop(request_id)
                return ctx
            return None

    def _update_context_expiry(self, request_id: str):
        """更新上下文过期时间"""
        with self._slo_context_lock:
            if request_id in self.slo_context_store:
                ctx, _ = self.slo_context_store[request_id]
                self.slo_context_store[request_id] = (ctx, time.time() + self.config.context_ttl)

    def _get_or_create_request_queue(self, endpoint_name: str) -> RequestPriorityQueue:
        """获取或创建端点的请求队列"""
        with self._running_requests_lock:
            if endpoint_name not in self.running_request_lists:
                self.running_request_lists[endpoint_name] = RequestPriorityQueue()
            return self.running_request_lists[endpoint_name]

    def _remove_request_from_queue(self, request_id: str, ctx: PredictedLatencyContext):
        """从队列中移除请求"""
        if not ctx or not ctx.target_metadata:
            return

        endpoint_name = ctx.target_metadata.get("namespaced_name", "")
        with self._running_requests_lock:
            if endpoint_name in self.running_request_lists:
                self.running_request_lists[endpoint_name].remove(request_id)
                if self.running_request_lists[endpoint_name].get_size() == 0:
                    del self.running_request_lists[endpoint_name]

    def _increment_prefill_tokens(self, endpoint_name: str, tokens: int):
        """增加 prefill tokens 计数"""
        with self._tokens_in_flight_lock:
            if endpoint_name not in self.prefill_tokens_in_flight:
                self.prefill_tokens_in_flight[endpoint_name] = 0
            self.prefill_tokens_in_flight[endpoint_name] += tokens

    def _decrement_prefill_tokens(self, ctx: PredictedLatencyContext):
        """减少 prefill tokens 计数"""
        if (
            ctx.prefill_target_metadata
            and ctx.ttft == 0
            and ctx.prefill_tokens_at_dispatch_on_prefill > 0
        ):
            endpoint_key = ctx.prefill_target_metadata.get("namespaced_name", "")
            self._safe_decrement_tokens(endpoint_key, ctx.prefill_tokens_at_dispatch_on_prefill)

        if ctx.target_metadata and ctx.prefill_tokens_at_dispatch > 0:
            endpoint_key = ctx.target_metadata.get("namespaced_name", "")
            self._safe_decrement_tokens(endpoint_key, ctx.prefill_tokens_at_dispatch)

    def _safe_decrement_tokens(self, endpoint_key: str, delta: int):
        """安全地减少 tokens 计数（防止负数）"""
        with self._tokens_in_flight_lock:
            if endpoint_key not in self.prefill_tokens_in_flight:
                return

            current = self.prefill_tokens_in_flight[endpoint_key]
            next_val = max(0, current - delta)
            self.prefill_tokens_in_flight[endpoint_key] = next_val

            if next_val == 0:
                del self.prefill_tokens_in_flight[endpoint_key]

    @staticmethod
    def _parse_slo_headers(request_headers: dict[str, str], ctx: PredictedLatencyContext):
        """解析 SLO 头部"""
        try:
            if TTFT_SLO_HEADER_KEY in request_headers:
                ctx.ttft_slo = float(request_headers[TTFT_SLO_HEADER_KEY])
        except (ValueError, TypeError):
            logger.debug(f"Invalid {TTFT_SLO_HEADER_KEY} header value")

        try:
            if TPOT_SLO_HEADER_KEY in request_headers:
                ctx.avg_tpot_slo = float(request_headers[TPOT_SLO_HEADER_KEY])
        except (ValueError, TypeError):
            logger.debug(f"Invalid {TPOT_SLO_HEADER_KEY} header value")

    def produce(self, request: dict[str, Any], endpoints: list[dict[str, Any]]) -> dict[str, Any]:
        """批量预测延迟（Produce 阶段）"""
        if not self.config.predict_in_produce:
            return {}

        request_id = request.get("request_id", "")
        ctx = self._get_or_create_context(request_id)

        self._parse_slo_headers(request.get("headers", {}), ctx)

        input_tokens = request.get("input_tokens", 0)
        output_tokens = request.get("output_tokens", 1)
        model_name = request.get("model", "")

        ctx.input_token_count = input_tokens
        ctx.incoming_model_name = model_name
        ctx.prompt_text = request.get("prompt", "")

        predictions = {}
        if endpoints and input_tokens > 0:
            requests = []
            for endpoint in endpoints:
                endpoint_name = endpoint.get("name", endpoint.get("id", ""))
                req = PredictionRequest(
                    model_name=model_name,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    endpoint_name=endpoint_name,
                    streaming=self.config.streaming_mode,
                )
                requests.append(req)

            responses = self.predictor.predict(requests)

            for i, endpoint in enumerate(endpoints):
                endpoint_name = endpoint.get("name", endpoint.get("id", ""))
                if i < len(responses):
                    pred = responses[i]
                    predictions[endpoint_name] = {
                        "ttft": pred.ttft * self.config.slo_buffer_factor,
                        "tpot": pred.tpot * self.config.slo_buffer_factor,
                    }

            ctx.predictions_for_scheduling = predictions

        self._update_context_expiry(request_id)

        return {"predictions": predictions}

    def pre_request(self, request: dict[str, Any], scheduling_result: dict[str, Any]):
        """调度决策后的记录（PreRequest 阶段）"""
        request_id = request.get("request_id", "")
        ctx = self._get_context(request_id)
        if not ctx:
            logger.debug(f"No context found for request {request_id}")
            return

        target_endpoint = scheduling_result.get("endpoint")
        if target_endpoint:
            ctx.target_metadata = {
                "namespaced_name": target_endpoint.get("name", ""),
                "address": target_endpoint.get("address", ""),
                "port": target_endpoint.get("port", 0),
            }

        ctx.scheduling_result = scheduling_result
        ctx.prefill_tokens_at_dispatch = ctx.input_token_count

        if ctx.target_metadata and ctx.avg_tpot_slo > 0:
            endpoint_name = ctx.target_metadata["namespaced_name"]
            queue = self._get_or_create_request_queue(endpoint_name)
            queue.add(PriorityQueueItem(request_id, ctx.avg_tpot_slo))

        if ctx.target_metadata:
            endpoint_key = ctx.target_metadata["namespaced_name"]
            self._increment_prefill_tokens(endpoint_key, ctx.input_token_count)

        self._update_context_expiry(request_id)

    def record_response(self, request: dict[str, Any], response: dict[str, Any]):
        """记录响应数据，收集训练样本"""
        request_id = request.get("request_id", "")
        ctx = self._get_context(request_id)
        if not ctx:
            logger.debug(f"No context found for request {request_id}")
            return

        ttft = response.get("ttft", 0.0)
        tpot_observations = response.get("tpot_observations", [])

        if ttft > 0:
            ctx.ttft = ttft

        if tpot_observations:
            ctx.tpot_observations.extend(tpot_observations)
            ctx.avg_tpot = sum(tpot_observations) / len(tpot_observations)

        if ctx.ttft > 0 and len(ctx.tpot_observations) >= 1:
            sample = TrainingSample(
                model_name=ctx.incoming_model_name,
                input_tokens=ctx.input_token_count,
                output_tokens=len(ctx.tpot_observations),
                ttft=ctx.ttft,
                tpot=ctx.avg_tpot,
                endpoint_name=ctx.target_metadata.get("namespaced_name", "")
                if ctx.target_metadata
                else "",
                streaming=self.config.streaming_mode,
            )
            self.predictor.train([sample])

        self._remove_request_from_queue(request_id, ctx)
        self._decrement_prefill_tokens(ctx)
        self._delete_context(request_id)

    def get_endpoint_min_tpot_slo(self, endpoint_name: str) -> float:
        """获取端点的最小 TPOT SLO"""
        queue = self._get_or_create_request_queue(endpoint_name)
        item = queue.peek()
        return item.tpot if item else 0.0

    def get_endpoint_running_request_count(self, endpoint_name: str) -> int:
        """获取端点的运行中请求数"""
        queue = self._get_or_create_request_queue(endpoint_name)
        return queue.get_size()

    def get_prefill_tokens_in_flight(self, endpoint_name: str) -> int:
        """获取端点的 prefill tokens 计数"""
        with self._tokens_in_flight_lock:
            return self.prefill_tokens_in_flight.get(endpoint_name, 0)
