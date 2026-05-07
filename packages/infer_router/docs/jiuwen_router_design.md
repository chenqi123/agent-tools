
# KV Cache 感知路由系统设计文档

## 1. 系统概述

### 1.1 设计目标

构建一个兼容 **vLLM** 和 **SGLang** 的 KV Cache 感知路由系统，实现智能请求调度，
最大化缓存复用率，降低 TTFT（Time To First Token）。

### 1.2 核心特性

| 特性 | 描述 |
|------|------|
| **双引擎兼容** | 同时支持 vLLM (PagedAttention) 和 SGLang (RadixAttention) |
| **实时缓存感知** | 通过事件流实时同步各实例的 KV Cache 状态 |
| **智能前缀匹配** | 基于提示内容计算前缀相似度，选择最优实例 |
| **P/D 分离支持** | 支持 Prefill/Decode 分离架构的缓存流转 |
| **无侵入集成** | 通过 Sidecar 模式与推理引擎交互，无需修改引擎核心代码 |

---

## 2. 架构设计

### 2.1 整体架构图

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Client Request                                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Gateway (Envoy/Istio)                                 │
│                    ┌─────────────────────────┐                              │
│                    │  External Processing    │                              │
│                    │  (ExtProc Filter)       │                              │
│                    └─────────────────────────┘                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    EPP (Endpoint Picker Plugin)                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │   Filter     │  │   Scorer     │  │   Scraper    │  │   Picker     │   │
│  │  (Role/Load) │  │(Prefix/Load) │  │(Metrics/KV)  │  │ (Max Score)  │   │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    KV Cache State Index (In-Memory)                          │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │  Pod ID → [Token Hash Sequence] → [Block IDs] → [GPU/CPU/Remote]       ││
│  │  Session ID → Pod Affinity Mapping                                      ││
│  │  Model Version → Compatible Pod Sets                                  ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Inference Pool (vLLM / SGLang Pods)                     │
│  ┌─────────────────────────┐    ┌─────────────────────────┐                │
│  │      vLLM Pod 1         │    │      SGLang Pod 1       │                │
│  │  ┌─────────────────┐    │    │  ┌─────────────────┐    │                │
│  │  │   vLLM Engine   │    │    │  │  SGLang Engine  │    │                │
│  │  │  (PagedAttn)    │    │    │  │  (RadixAttn)    │    │                │
│  │  └─────────────────┘    │    │  └─────────────────┘    │                │
│  │  ┌─────────────────┐    │    │  ┌─────────────────┐    │                │
│  │  │  KV Cache       │    │    │  │  KV Cache       │    │                │
│  │  │  Sidecar        │◄───┼────┼──►│  Sidecar        │    │                │
│  │  │  (Event Pub/Sub)│    │    │  │  (Event Pub/Sub)│    │                │
│  │  └─────────────────┘    │    │  └─────────────────┘    │                │
│  └─────────────────────────┘    └─────────────────────────┘                │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 核心组件说明

#### 2.2.1 router
实现智能路由决策 。

#### 2.2.2 KV Cache 状态索引
维护全局缓存视图，支持快速前缀查找。

**数据结构：**
```python
class KVCacheIndex:
    # 全局前缀树（Radix Tree）
    prefix_tree: RadixTree[TokenHash, List[PodLocation]]

    # Pod 级缓存状态
    pod_states: Dict[PodID, PodCacheState]

    # 会话亲和性映射
    session_affinity: Dict[SessionID, PodID]

    # 模型版本兼容性
    model_versions: Dict[ModelID, Set[PodID]]

class PodCacheState:
    pod_id: str
    engine_type: EngineType  # VLLM | SGLANG
    cached_blocks: Dict[BlockHash, CacheLocation]
    gpu_usage_percent: float
    cpu_usage_percent: float
    queue_depth: int
    running_requests: int
```

---

## 3. 与 vLLM 的深度集成

### 3.1 vLLM KV Cache 机制分析

vLLM 使用 **PagedAttention** 管理 KV Cache，支持通过 `--enable-prefix-caching` 启用前缀缓存 。

**关键特性：**
- **块大小（Block Size）**：默认 16 tokens，可通过 `--block-size` 配置
- **前缀哈希**：使用 LRU 策略管理缓存块
- **Prometheus 指标** ：
  - `vllm:gpu_prefix_cache_hit_rate` - GPU 前缀缓存命中率
  - `vllm:prefix_cache_hits_total` - 缓存命中计数器（v0.8+）
  - `vllm:prefix_cache_queries_total` - 缓存查询计数器
  - `vllm:gpu_cache_usage_perc` - GPU KV Cache 使用率

### 3.2 vLLM 事件集成方案

#### 方案：ZMQ 事件流（推荐，精确同步）
vLLM 计划通过 ZMQ 发布 KV Events ，包含以下事件类型：

```python
# vLLM KV Event 定义（基于社区 RFC）
class BlockStoredEvent:
    token_ids: List[int]           # 完整 token 序列
    block_size: int                # 块大小（如 16）
    hashes: List[str]              # 每块的前缀哈希
    parent_hash: Optional[str]     # 父块哈希（用于树结构）
    layer_idx: Optional[int]       # 层索引（用于分层缓存）

class BlockRemovedEvent:
    block_hash: str
    eviction_reason: str           # "lru" | "capacity" | "explicit"

class CacheTransferredEvent:
    block_hash: str
    source: str                    # "gpu" | "cpu" | "remote"
    target: str
    transfer_size_bytes: int
```

**Sidecar 实现：**
```python
# vllm-kv-sidecar/main.py
import zmq
import msgpack
from dataclasses import asdict

class VLLMEventSubscriber:
    def __init__(self, vllm_pod_ip: str, event_port: int = 5555):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.connect(f"tcp://{vllm_pod_ip}:{event_port}")
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "kv@")

    def listen(self, callback):
        while True:
            topic, payload = self.socket.recv_multipart()
            event = msgpack.unpackb(payload, raw=False)
            #  topic format: kv@{pod_id}@{model_id}
            pod_id = topic.decode().split("@")[1]
            callback(pod_id, event)
```

### 3.3 vLLM 配置要求

```bash
# 启动参数
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --enable-prefix-caching \
    --block-size 16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --kv-cache-dtype auto \
    --enable-chunked-prefill \  # 支持长上下文分块
    --enable-kv-events \         # 启用 ZMQ 事件（未来版本）
    --kv-events-port 5555
```

---

## 4. 与 SGLang 的深度集成

### 4.1 SGLang KV Cache 机制分析

SGLang 使用 **RadixAttention** 管理 KV Cache，通过 Radix Tree 实现高效前缀匹配 。

**关键特性：**
- **Radix Tree 结构**：全局共享前缀树，支持跨请求复用
- **LRU 淘汰策略**：基于使用频率的缓存管理
- **缓存固定（Cache Pinning）**：支持通过 `nvext.cache_control` 固定高价值前缀
- **多轮对话优化**：自动累积对话历史缓存

**SGLang 指标端点** ：
- `sglang:cache_hit_rate` - 缓存命中率（注意：decode 步骤会重置为 0）
- `sglang:cache_hit_count` / `sglang:cache_query_count` - 计数器（推荐）

### 4.2 SGLang 事件集成方案

SGLang 通过 Scheduler 广播请求状态，Sidecar 需要对接其内部通信机制 。

#### 方案 A：Scheduler ZMQ 接口（直接集成）

```python
# sglang-kv-sidecar/main.py
import zmq
import json

class SGLangSchedulerInterface:
    """
    连接到 SGLang Scheduler 的 ZMQ 接口
    SGLang 内部使用 ZMQ 进行 Tokenizer → Scheduler → Engine 通信
    """
    def __init__(self, scheduler_addr: str):
        self.context = zmq.Context()
        # 连接到 Scheduler 的广播端口
        self.socket = self.context.socket(zmq.SUB)
        self.socket.connect(f"tcp://{scheduler_addr}:6000")
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "")

    def monitor_cache_events(self):
        """
        监听 Scheduler 的缓存相关事件
        注意：需要 SGLang 暴露相关接口或修改源码
        """
        while True:
            msg = self.socket.recv_json()
            if msg.get('type') in ['cache_store', 'cache_evict', 'cache_hit']:
                yield self.parse_cache_event(msg)

    def parse_cache_event(self, msg: dict) -> CacheEvent:
        return CacheEvent(
            event_type=msg['type'],
            token_ids=msg.get('token_ids', []),
            node_id=msg.get('radix_node_id'),  # Radix Tree 节点 ID
            ref_count=msg.get('ref_count', 0),  # 引用计数
            gpu_blocks=msg.get('gpu_blocks', []),
            cpu_blocks=msg.get('cpu_blocks', [])
        )
```

#### 方案 B：HTTP API 轮询（使用 SGLang 内置端点）

```python
class SGLangHTTPScraper:
    def __init__(self, base_url: str):
        self.base_url = base_url

    async def get_radix_tree_state(self) -> RadixTreeSnapshot:
        """
        获取 Radix Tree 状态快照
        注意：需要 SGLang 版本支持 /get_cache_state 端点
        """
        resp = await fetch(f"{self.base_url}/get_cache_state")
        data = resp.json()

        return RadixTreeSnapshot(
            tree_structure=data['radix_tree'],
            cached_tokens=data['total_cached_tokens'],
            gpu_nodes=data['gpu_node_count'],
            cpu_nodes=data.get('cpu_node_count', 0),
            hit_rate=data['hit_rate']
        )

    async def get_detailed_metrics(self) -> Dict:
        """
        从 /metrics 端点获取 Prometheus 格式指标
        """
        metrics_text = await fetch(f"{self.base_url}/metrics")
        return parse_prometheus_metrics(metrics_text)
```

### 4.3 SGLang 配置要求

```bash
# 基础启动（启用 RadixAttention）
python -m sglang.launch_server \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --port 8000 \
    --mem-fraction-static 0.92 \        # 静态内存分配比例
    --enable-hierarchical-cache \        # 启用分层缓存（HiCache）
    --enable-cache-report \              # 返回缓存命中详情
    --max-prefill-tokens 8192

# 对于多轮对话优化，启用缓存固定
export SGLANG_HICACHE_MAX_PINNED_RATIO=0.3  # 允许 30% GPU 内存用于固定缓存

# 启用 Dynamo 集成（如使用）
export DYN_REQUEST_PLANE=nats
export NATS_SERVER=nats://nats-cluster:4222
```

---

## 5. 统一路由决策算法

### 5.1 请求处理流程

```python
class KVCacheAwareRouter:
    def __init__(self, config: RouterConfig):
        self.index = KVCacheIndex()
        self.filters = [
            RoleFilter(),           # 根据 llm-d.ai/role 标签过滤
            CapacityFilter(),       # 排除过载 Pod
            VersionFilter()         # 确保模型版本兼容
        ]
        self.scorers = [
            PrefixCacheScorer(weight=config.cache_weight),
            LoadAwareScorer(weight=config.load_weight),
            SessionAffinityScorer(weight=config.session_weight)
        ]

    async def route_request(self, request: InferenceRequest) -> RoutingDecision:
        # 1. 提取请求特征
        tokens = await self.tokenize(request.prompt)
        session_id = request.headers.get("x-session-id")
        model_id = request.model

        # 2. 获取候选 Pod
        candidates = self.discovery.get_pods_for_model(model_id)

        # 3. 过滤阶段
        for f in self.filters:
            candidates = f.apply(candidates, request)

        if not candidates:
            raise NoAvailablePodError("All pods filtered out")

        # 4. 评分阶段
        scores = {}
        for pod in candidates:
            score = 0.0
            for scorer in self.scorers:
                component = await scorer.score(pod, tokens, session_id)
                score += component * scorer.weight
            scores[pod.id] = score

        # 5. 选择最优 Pod
        best_pod = max(scores, key=scores.get)

        # 6. P/D 分离决策（如启用）
        if self.config.enable_pd_disaggregation:
            prefill_pod = await self.select_prefill_pod(best_pod, tokens)
            if prefill_pod and prefill_pod.id != best_pod.id:
                return RoutingDecision(
                    decode_pod=best_pod,
                    prefill_pod=prefill_pod,
                    headers={"x-prefiller-host-port": f"{prefill_pod.ip}:8000"}
                )

        return RoutingDecision(decode_pod=best_pod)
```

### 5.2 前缀缓存评分算法

```python
class PrefixCacheScorer:
    """
    计算请求与 Pod 缓存的匹配度
    同时支持 vLLM（块哈希）和 SGLang（Radix Tree 节点）
    """

    def __init__(self, hash_block_size: int = 16):
        self.block_size = hash_block_size

    async def score(self, pod: PodInfo, tokens: List[int], session_id: str) -> float:
        if pod.engine_type == EngineType.VLLM:
            return self._score_vllm(pod, tokens)
        else:
            return self._score_sglang(pod, tokens)

    def _score_vllm(self, pod: PodInfo, tokens: List[int]) -> float:
        """
        vLLM 评分：基于块级前缀匹配
        """
        # 将 tokens 分块
        num_blocks = len(tokens) // self.block_size
        if num_blocks == 0:
            return 0.0

        matched_blocks = 0
        total_cached_tokens = 0

        # 逐块检查缓存命中
        for i in range(num_blocks):
            block_tokens = tokens[i*self.block_size : (i+1)*self.block_size]
            block_hash = self.compute_block_hash(block_tokens)

            if block_hash in pod.state.cached_blocks:
                matched_blocks += 1
                total_cached_tokens += self.block_size

        # 计算加权分数：
        # - 完全匹配：1.0
        # - 部分匹配：按匹配比例
        # - 考虑缓存位置（GPU > CPU > Remote）
        if matched_blocks == 0:
            return 0.0

        match_ratio = matched_blocks / num_blocks

        # 位置加权：GPU 缓存权重 1.0，CPU 0.7，Remote 0.4
        location_weights = {"gpu": 1.0, "cpu": 0.7, "remote": 0.4}
        avg_location_weight = sum(
            location_weights.get(pod.state.cached_blocks[h].location, 0)
            for h in [self.compute_block_hash(tokens[i*self.block_size:(i+1)*self.block_size])
                      for i in range(matched_blocks)]
        ) / matched_blocks

        return match_ratio * avg_location_weight

    def _score_sglang(self, pod: PodInfo, tokens: List[int]) -> float:
        """
        SGLang 评分：基于 Radix Tree 最长前缀匹配
        """
        # 查询 Radix Tree 获取最长匹配前缀
        radix_tree = pod.state.radix_tree_snapshot

        # 遍历 Radix Tree 找到最长匹配
        matched_len = 0
        current_node = radix_tree.root

        for token in tokens:
            if token in current_node.children:
                current_node = current_node.children[token]
                matched_len += 1
            else:
                break

        if matched_len == 0:
            return 0.0

        match_ratio = matched_len / len(tokens)

        # 检查节点是否被固定（pinned）
        pin_bonus = 1.2 if current_node.is_pinned else 1.0

        # 检查引用计数（高引用表示热点数据）
        ref_count_bonus = min(current_node.ref_count / 10, 0.5)

        return match_ratio * pin_bonus + ref_count_bonus
```

---

## 6. P/D 分离架构下的缓存流转

### 6.1 架构流程

当启用 Prefill/Decode 分离时，缓存需要在两个阶段间流转 ：

```text
Client Request
     │
     ▼
┌─────────────────┐
│   Gateway       │
│  (Envoy)        │
└─────────────────┘
     │
     ▼
┌─────────────────────────────────────────┐
│  路由决策：                              │
│  1. 选择 Decode Pod（基于缓存状态）      │
│  2. 选择 Prefill Pod（基于负载/位置）    │
└─────────────────────────────────────────┘
     │
     ├──────────────────────────────────────┐
     │                                      │
     ▼                                      ▼
┌─────────────────┐               ┌─────────────────┐
│  Prefill Pod    │               │  Decode Pod     │
│  (计算 KV)      │               │  (已有缓存?)     │
│                 │               │                 │
│  ┌───────────┐  │               │  ┌───────────┐  │
│  │ 计算新    │  │               │  │ 检查本地   │  │
│  │ tokens    │  │               │  │ 缓存       │  │
│  │ 的 KV     │  │               │  │            │  │
│  └───────────┘  │               │  └───────────┘  │
│        │        │               │        │        │
│        ▼        │               │        ▼        │
│  ┌───────────┐  │               │  ┌───────────┐  │
│  │ 传输 KV   │◄─┼───────────────┼──┤ 若缺失    │  │
│  │ 到 Decode │  │   (RDMA/     │  │ 请求传输  │  │
│  │           │  │    NVLink)    │  │           │  │
│  └───────────┘  │               │  └───────────┘  │
└─────────────────┘               └─────────────────┘
                                         │
                                         ▼
                                  ┌─────────────────┐
                                  │  Decode Pod     │
                                  │  合并 KV        │
                                  │  生成 tokens    │
                                  └─────────────────┘
```

### 6.2 缓存传输优化

```python
class KVCacheTransferManager:
    """
    管理跨 Pod 的 KV Cache 传输
    支持 RDMA、NVLink、TCP 等多种传输方式
    """

    async def transfer_if_needed(
        self,
        prefill_pod: PodInfo,
        decode_pod: PodInfo,
        token_range: TokenRange
    ) -> TransferResult:
        """
        检查 decode_pod 是否已有缓存，若无则触发传输
        """
        # 检查 decode_pod 是否已有部分缓存
        existing_blocks = self.index.get_blocks_in_pod(
            decode_pod.id, token_range.hashes
        )

        missing_blocks = [
            b for b in token_range.blocks
            if b.hash not in existing_blocks
        ]

        if not missing_blocks:
            return TransferResult(status="cache_hit_local")

        # 检查 prefill_pod 是否有缺失的块
        available_blocks = self.index.get_blocks_in_pod(
            prefill_pod.id, [b.hash for b in missing_blocks]
        )

        # 选择传输方式
        if self._is_same_node(prefill_pod, decode_pod):
            transport = NVLinkTransfer()  # 使用 NVLink
        elif self._is_rdma_capable(prefill_pod, decode_pod):
            transport = RDMATransport()   # 使用 RDMA
        else:
            transport = TCPTransport()    # 回退到 TCP

        # 执行传输
        transfer_id = await transport.transfer(
            source=prefill_pod,
            target=decode_pod,
            blocks=available_blocks
        )

        # 更新索引
        self.index.update_pod_cache(decode_pod.id, available_blocks)

        return TransferResult(
            status="transferred",
            blocks_transferred=len(available_blocks),
            transfer_time_ms=transfer_id.duration_ms
        )
```

---

## 7. Sidecar 实现细节

### 7.1 统一 Sidecar 架构

```python
# unified-kv-sidecar/main.py

import asyncio
from typing import Dict, Type
from enum import Enum

class EngineType(Enum):
    VLLM = "vllm"
    SGLANG = "sglang"

class UnifiedKVCacheSidecar:
    """
    统一的 KV Cache Sidecar，自动检测引擎类型并适配
    """

    def __init__(self):
        self.engine_type = self._detect_engine()
        self.adapter = self._create_adapter()
        self.event_publisher = ZMQEventPublisher()
        self.metrics_server = MetricsServer(port=9090)

    def _detect_engine(self) -> EngineType:
        """
        通过环境变量或进程检测引擎类型
        """
        if os.environ.get("VLLM_MODEL_NAME"):
            return EngineType.VLLM
        elif os.environ.get("SGLANG_MODEL_PATH"):
            return EngineType.SGLANG
        else:
            # 通过检查端口或进程名
            return self._detect_by_process()

    def _create_adapter(self):
        adapters: Dict[EngineType, Type[EngineAdapter]] = {
            EngineType.VLLM: VLLMAdapter,
            EngineType.SGLANG: SGLangAdapter
        }
        return adapters[self.engine_type]()

    async def run(self):
        """
        主循环：监控引擎状态并发布事件
        """
        await asyncio.gather(
            self.adapter.monitor_events(self._on_cache_event),
            self.metrics_server.serve(),
            self._health_check_loop()
        )

    async def _on_cache_event(self, event: CacheEvent):
        """
        处理引擎缓存事件，标准化后发布
        """
        # 标准化为通用事件格式
        unified_event = self._normalize_event(event)

        # 发布到 EPP
        await self.event_publisher.publish(
            topic=f"kv@{self.pod_id}@{self.model_id}",
            payload=unified_event.to_msgpack()
        )

        # 更新本地 Prometheus 指标
        self.metrics_server.update(unified_event)

    def _normalize_event(self, event: CacheEvent) -> UnifiedCacheEvent:
        """
        将引擎特定事件转换为统一格式
        """
        return UnifiedCacheEvent(
            event_type=event.type,  # store | evict | hit | transfer
            block_hashes=event.hashes,
            token_count=event.token_count,
            location=event.location,  # gpu | cpu | remote
            timestamp=time.time(),
            engine_specific=event.raw_data  # 保留原始数据
        )
```

### 7.2 vLLM 适配器实现

```python
class VLLMAdapter(EngineAdapter):
    """
    vLLM 专用适配器
    """

    def __init__(self):
        self.zmq_sub = None
        self.metrics_scraper = None
        self.use_events = os.environ.get("VLLM_ENABLE_KV_EVENTS", "false") == "true"

    async def monitor_events(self, callback):
        if self.use_events and self._check_vllm_version() >= (0, 9, 0):
            # 使用原生 ZMQ 事件（v0.9+）
            await self._monitor_zmq_events(callback)
        else:
            # 回退到 Prometheus 轮询
            await self._poll_metrics(callback)

    async def _monitor_zmq_events(self, callback):
        """
        监听 vLLM 的 ZMQ KV 事件
        """
        self.zmq_sub = zmq.asyncio.Context().socket(zmq.SUB)
        self.zmq_sub.connect("tcp://localhost:5555")
        self.zmq_sub.setsockopt_string(zmq.SUBSCRIBE, "kv@")

        while True:
            topic, payload = await self.zmq_sub.recv_multipart()
            event = msgpack.unpackb(payload)

            # 转换为标准格式
            cache_event = CacheEvent(
                type=event['event_type'],  # BlockStored | BlockRemoved
                hashes=event['hashes'],
                token_count=len(event['token_ids']),
                location='gpu',  # vLLM 事件默认 GPU
                raw_data=event
            )
            await callback(cache_event)

    async def _poll_metrics(self, callback):
        """
        通过 Prometheus 指标推断缓存状态
        """
        self.metrics_scraper = PrometheusScraper("http://localhost:8000/metrics")

        while True:
            metrics = await self.metrics_scraper.scrape()

            # 从指标变化推断事件
            current_hits = metrics.get('vllm:prefix_cache_hits_total', 0)
            if current_hits > self._last_hits:
                # 推断有缓存命中
                await callback(CacheEvent(
                    type="cache_hit",
                    hits=current_hits - self._last_hits,
                    location="gpu"
                ))
                self._last_hits = current_hits

            await asyncio.sleep(1)  # 1秒轮询间隔
```

### 7.3 SGLang 适配器实现

```python
class SGLangAdapter(EngineAdapter):
    """
    SGLang 专用适配器
    """

    def __init__(self):
        self.scheduler_conn = None
        self.use_dynamo = os.environ.get("DYN_REQUEST_PLANE") is not None

    async def monitor_events(self, callback):
        if self.use_dynamo:
            # 使用 NVIDIA Dynamo 事件平面
            await self._monitor_dynamo_events(callback)
        else:
            # 直接连接 SGLang Scheduler
            await self._monitor_scheduler_events(callback)

    async def _monitor_scheduler_events(self, callback):
        """
        连接到 SGLang Scheduler 的 ZMQ 接口
        注意：需要 SGLang 版本支持外部事件订阅
        """
        # SGLang Scheduler 通常在 rank 0 上
        scheduler_addr = os.environ.get("SGLANG_SCHEDULER_ADDR", "localhost")

        self.scheduler_conn = zmq.asyncio.Context().socket(zmq.SUB)
        self.scheduler_conn.connect(f"tcp://{scheduler_addr}:6000")

        while True:
            msg = await self.scheduler_conn.recv_json()

            # 解析 SGLang 特定事件
            if msg.get('type') == 'radix_tree_update':
                event = CacheEvent(
                    type='store' if msg['action'] == 'insert' else 'evict',
                    hashes=[msg['node_hash']],
                    token_count=msg['token_count'],
                    location='gpu' if msg['on_gpu'] else 'cpu',
                    ref_count=msg.get('ref_count', 0),
                    is_pinned=msg.get('pinned', False),
                    raw_data=msg
                )
                await callback(event)

    async def _monitor_dynamo_events(self, callback):
        """
        通过 Dynamo 的事件平面订阅
        """
        from dynamo.runtime import DistributedRuntime

        runtime = DistributedRuntime()
        event_plane = runtime.event_plane()

        async for event in event_plane.subscribe(f"kv.{self.model_name}.events"):
            await callback(CacheEvent(
                type=event.operation,
                hashes=event.hashes,
                token_count=event.token_count,
                location=event.location,
                raw_data=event
            ))
```

---

## 9. 性能监控与调优

### 9.1 关键指标

| 指标类别 | 指标名称 | 说明 | 目标值 |
|---------|---------|------|--------|
| **缓存效率** | `kv_cache_hit_rate` | 前缀缓存命中率 | > 80% |
| | `kv_cache_reuse_ratio` | 跨请求缓存复用率 | > 70% |
| **路由性能** | `routing_decision_latency_ms` | 路由决策延迟 | < 5ms |
| | `prefix_match_duration_ms` | 前缀匹配耗时 | < 1ms |
| **系统健康** | `pod_cache_sync_lag_ms` | 缓存状态同步延迟 | < 100ms |
| | `kv_transfer_rate_mbps` | 缓存传输速率 | > 1000 (RDMA) |

### 9.2 调优建议

1. **块大小选择**：对于长上下文（>4K），使用 32 或 64 的块大小减少管理开销；短上下文保持 16
2. **缓存权重平衡**：当负载不均时，降低 `prefix-cache-scorer` 权重，提高 `load-aware-scorer` 权重
3. **P/D 分离阈值**：当提示长度 > 512 tokens 且缓存命中率 < 50% 时，触发远程 prefill
4. **SGLang 内存分配**：`--mem-fraction-static` 建议 0.88-0.92，为激活值保留足够空间

---

## 10. 总结

本设计文档详细阐述了如何构建兼容 vLLM 和 SGLang 的 KV Cache 感知路由系统。核心要点包括：

1. **统一抽象层**：通过 Sidecar 模式屏蔽引擎差异，向上层提供标准化的缓存事件和指标
2. **实时状态同步**：优先使用 ZMQ 事件流实现毫秒级缓存状态同步，回退到 Prometheus 轮询
3. **智能评分算法**：针对 vLLM 的块级缓存和 SGLang 的 Radix Tree 分别优化前缀匹配算法
4. **P/D 分离支持**：在分离架构中实现高效的跨阶段缓存流转，避免重复计算

该设计可直接用于实现生产级的 LLM 推理路由系统，显著提升多轮对话、RAG 等场景的性能。
