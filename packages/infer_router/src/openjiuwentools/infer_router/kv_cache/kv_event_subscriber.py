"""ZMQ 事件订阅器，用于接收 worker 上报的 KV cache 事件和负载指标。

当 kv_event_mode = "worker_event" 时，router 通过 ZMQ SUB 订阅每个 worker
的 KvEventPublisher PUB 端点。通过 ZMQ topic 区分消息类型：
  - kv_events: KV cache 事件（BlockStored / BlockRemoved / AllBlocksCleared）
  - kv_metrics: 负载指标（pending_tokens, gpu_usage 等）

流程：
  vLLM 引擎 → KvEventPublisher（worker 侧，ZMQ PUB）
      → KVEventSubscriber（router 侧，ZMQ SUB）→ CacheEvent / Metrics
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from loguru import logger

from openjiuwentools.infer_router.kv_cache.event import CacheEvent

if TYPE_CHECKING:
    from openjiuwentools.infer_router.kv_cache.kv_cache import KVCacheManager
    from openjiuwentools.infer_router.kv_cache.kv_event_manager import KVEventManager

TOPIC_KV_EVENTS = "kv_events"
TOPIC_KV_METRICS = "kv_metrics"


class KVEventSubscriber:
    """KV 事件订阅器，订阅 worker 的 ZMQ 事件端点并将事件送入 router 处理

    支持按 topic 过滤：
      - 订阅 kv_events topic 接收 KV cache 事件
      - 订阅 kv_metrics topic 接收负载指标
      - 默认订阅所有 topic
    """

    def __init__(
        self,
        event_manager: KVEventManager,
        kvcache_manager: KVCacheManager,
        metrics_handler=None,
    ) -> None:
        self.event_manager = event_manager
        self.kvcache_manager = kvcache_manager
        self.metrics_handler = metrics_handler
        self._tasks: dict[str, asyncio.Task] = {}

    def subscribe(
        self,
        worker_id: str,
        endpoint: str,
        topics: list[str] | None = None,
    ) -> None:
        """订阅指定 worker 的事件

        Args:
            worker_id: 工作器 ID
            endpoint: ZMQ PUB 端点地址（如 tcp://127.0.0.1:9010）
            topics: 要订阅的 topic 列表，默认订阅 kv_events 和 kv_metrics

        """
        if worker_id in self._tasks:
            logger.warning(f"Already subscribed to worker {worker_id}, skipping")
            return
        if topics is None:
            topics = [TOPIC_KV_EVENTS, TOPIC_KV_METRICS]
        task = asyncio.create_task(self._subscribe_loop(worker_id, endpoint, topics))
        self._tasks[worker_id] = task
        logger.info(
            f"KVEventSubscriber: subscribed to worker {worker_id} at {endpoint}, "
            f"topics={topics}"
        )

    def unsubscribe(self, worker_id: str) -> None:
        """取消订阅指定 worker 的事件"""
        task = self._tasks.pop(worker_id, None)
        if task:
            task.cancel()
            logger.info(f"KVEventSubscriber: unsubscribed from worker {worker_id}")

    async def stop(self) -> None:
        """停止所有订阅"""
        for worker_id in list(self._tasks):
            self.unsubscribe(worker_id)
        logger.info("KVEventSubscriber stopped")

    async def _subscribe_loop(
        self, worker_id: str, endpoint: str, topics: list[str]
    ) -> None:
        """订阅循环，持续接收并处理来自 worker 的消息

        Args:
            worker_id: 工作器 ID
            endpoint: ZMQ PUB 端点地址
            topics: 订阅的 topic 列表

        """
        import msgspec
        import zmq
        import zmq.asyncio

        ctx = zmq.asyncio.Context()
        sub_sock = ctx.socket(zmq.SUB)
        sub_sock.connect(endpoint)

        for topic in topics:
            sub_sock.setsockopt(zmq.SUBSCRIBE, topic.encode())
            logger.debug(f"KVEventSubscriber: subscribing to topic '{topic}' for {worker_id}")

        decoder = msgspec.msgpack.Decoder()
        logger.info(
            f"KVEventSubscriber: listening on {endpoint} for worker {worker_id}, "
            f"topics={topics}"
        )

        try:
            while True:
                parts = await sub_sock.recv_multipart()
                if len(parts) < 2:
                    continue
                topic_bytes = parts[0]
                payload = parts[-1]

                topic_str = topic_bytes.decode("utf-8", errors="replace")

                try:
                    msg = decoder.decode(payload)
                except Exception as e:
                    logger.error(f"Failed to decode message from {worker_id}: {e}")
                    continue

                if topic_str == TOPIC_KV_EVENTS:
                    self._process_kv_event(worker_id, msg)
                elif topic_str == TOPIC_KV_METRICS:
                    self._process_metrics(worker_id, msg)
                else:
                    self._process_kv_event(worker_id, msg)

        except asyncio.CancelledError:
            logger.info(f"KVEventSubscriber: subscription cancelled for worker {worker_id}")
        except Exception as e:
            logger.error(f"KVEventSubscriber: error in subscription loop for {worker_id}: {e}")
        finally:
            sub_sock.close()
            ctx.term()

    def _process_kv_event(self, worker_id: str, msg: dict) -> None:
        """处理 KV cache 事件消息（topic=kv_events）"""
        events = msg.get("events", [])
        logger.info(
            f"[KV_SUB] Received {len(events)} kv_events from worker {worker_id}"
        )
        for event_data in events:
            event_type_name = event_data.get("type", "")
            data = event_data.get("data", {})

            cache_event = self._convert_to_cache_event(worker_id, event_type_name, data)
            if cache_event:
                logger.info(
                    f"[KV_SUB] Worker {worker_id} event: type={cache_event.event_type}, "
                    f"token_ids_len={len(cache_event.token_ids)}, "
                    f"block_hashes={cache_event.block_hashes}"
                )
                self.event_manager.process_event(cache_event)
                self.kvcache_manager.update_cache_state(
                    worker_id=worker_id,
                    event_type=cache_event.event_type,
                    token_ids=cache_event.token_ids,
                    token_count=cache_event.token_count,
                )

    def _process_metrics(self, worker_id: str, msg: dict) -> None:
        """处理负载指标消息（topic=kv_metrics）"""
        # logger.info(f"[KV_SUB] Received kv_metrics from worker {worker_id}: {msg}")
        if self.metrics_handler:
            try:
                self.metrics_handler(worker_id, msg)
            except Exception as e:
                logger.error(f"Error processing metrics from {worker_id}: {e}")

    def _convert_to_cache_event(
        self, worker_id: str, event_type_name: str, data: dict
    ) -> CacheEvent | None:
        """将 vLLM KV 事件转换为 CacheEvent

        将 vLLM 原生事件类型映射到 router 内部事件类型：
        - BlockStored → store
        - BlockRemoved → evict
        - BlockCleared → Cleared

        """
        type_mapping = {
            "BlockStored": "store",
            "BlockRemoved": "evict",
            "BlockCleared": "Cleared",
        }

        event_type = type_mapping.get(event_type_name)
        if not event_type:
            logger.debug(f"Ignoring unknown KV event type: {event_type_name}")
            return None

        block_hashes = data.get("block_hashes", [])
        block_hashes = [str(h) for h in block_hashes]

        token_ids = data.get("token_ids", [])
        block_size = data.get("block_size", 16)

        return CacheEvent(
            event_type=event_type,
            block_hashes=block_hashes,
            token_ids=token_ids,
            worker_id=worker_id,
            token_count=len(token_ids) if token_ids else block_size,
            engine_specific={
                "worker_id": worker_id,
                "parent_block_hash": str(data.get("parent_block_hash", "")) if data.get("parent_block_hash") else None,
                "block_size": block_size,
                "medium": data.get("medium", "GPU"),
            },
        )
