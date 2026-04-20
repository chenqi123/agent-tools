# Finder

`finder/` 是当前仓库中的在线检索 SDK。

它的职责不是执行 worker，也不是离线构建索引，而是：

- 接收用户 query
- 在候选空间中做在线检索 / 排序 / 下钻
- 返回 top-k 候选与检索 trace

当前 `finder` 已经收敛成三条主线：

1. LLM 驱动检索
   - 由 `ProgressiveFinder` 负责
2. Sparse / dense 单路检索
   - 由 `BM25Finder` 和 `EmbeddingFinder` 负责
3. 多路融合检索
   - 由 `HybridFinder` 负责

`finder` 不负责离线 embedding 索引构建；这部分已经放到 `builder/`。

## 目录结构

当前目录下的核心文件有：

- [engine.py](/home/doujzc/codes/Demo/finder/engine.py)
- [bm25.py](/home/doujzc/codes/Demo/finder/bm25.py)
- [progressive.py](/home/doujzc/codes/Demo/finder/progressive.py)
- [embedding.py](/home/doujzc/codes/Demo/finder/embedding.py)
- [fusion.py](/home/doujzc/codes/Demo/finder/fusion.py)
- [hybrid.py](/home/doujzc/codes/Demo/finder/hybrid.py)
- [prompting.py](/home/doujzc/codes/Demo/finder/prompting.py)

另外 [__init__.py](/home/doujzc/codes/Demo/finder/__init__.py) 负责统一导出对外 API。

## 设计目标

`finder` 当前的设计目标有 5 个：

1. 统一在线检索入口
2. 同时支持 sparse、dense、hybrid、progressive 多种在线检索
3. 同时支持平铺检索与层级检索
4. 支持多路融合粗筛 + LLM 精筛
5. 保留结构化 trace，便于调试、展示和评估

换句话说，`finder` 不是单一算法，而是一个在线检索框架。

## 模块职责

### `prompting.py`

这个文件只负责 prompt 模板和 prompt builder。

当前有两个 builder：

- `build_finder_system_prompt(...)`
  - 面向“树 / 层级候选”的 prompt
- `build_finder_catalog_prompt(...)`
  - 面向“候选列表精筛”的 prompt
- `build_finder_query_expansion_prompt(...)`
  - 面向“短 query 改写”的 prompt

这两个 prompt 都属于 `finder` 自己，不依赖 `orchestrator` 的 prompt 文件。

### `progressive.py`

这是 `finder` 当前最核心的 LLM 检索实现。

它定义了：

- `RetrieverChoice`
- `FinderItem`
- `FinderNode`
- `FinderCandidate`
- `FinderTrace`
- `FinderTraceEvent`
- `ProgressiveFinderConfig`
- `ProgressiveFinderResult`
- `ProgressiveFinder`

它同时承载两种执行方式：

1. `search(...)`
   - 树状、渐进式披露、逐层下钻
2. `retrieve_top_k(...)`
   - 平铺候选列表上的 top-k 检索

也就是说，之前单独存在的 `TopKRetriever` 已经被吸收到 `ProgressiveFinder` 里。

### `embedding.py`

这个文件负责 dense retrieval 本身。

它定义了：

- `EmbeddingHit`
- `EmbeddingFinderConfig`
- `EmbeddingFinderResult`
- `EmbeddingFinder`

它消费的是 `builder` 产出的 `EmbeddingIndex`。

注意：

- 离线索引构建逻辑不在这里
- 这里只负责 dense online retrieval

### `fusion.py`

这个文件负责 route fusion 与 candidate pool 截断。

它定义了：

- `FusionHit`
- `weighted_reciprocal_rank_fusion(...)`
- `resolve_adaptive_candidate_pool(...)`

它不关心具体 route 是 BM25 还是 embedding，只处理“多路有序候选怎么合并”。

### `hybrid.py`

这个文件负责 Hybrid retrieval pipeline。

它定义了：

- `HybridFinderConfig`
- `HybridFinderResult`
- `HybridFinder`

当前 `HybridFinder` 的执行流程是：

1. BM25 coarse retrieval
2. embedding coarse retrieval
3. 可选 query expansion
4. weighted RRF 融合
5. adaptive truncation
6. LLM catalog rerank

## 核心数据模型

### 1. 平铺候选

平铺检索用 `RetrieverChoice` 表示：

```python
RetrieverChoice(
    choice_id="WebSearch",
    payload="skills.web-search",
    description="Search the web",
)
```

语义上：

- `choice_id`：给 LLM 看的短 id
- `payload`：返回给调用方的真实值
- `description`：候选描述

### 2. 树状候选

层级检索用：

- `FinderNode`
- `FinderItem`

其中：

- `FinderNode` 表示中间节点或终端节点
- `FinderItem` 表示当前节点下可直接返回的终端候选

### 3. 检索结果

无论平铺还是树状，最终都会落到 `ProgressiveFinderResult`：

- `candidates`
- `trace`
- `candidate_records`
- `summary_lines`
- `selected_payload`
- `selected_rank`
- `raw_outputs`
- `request_messages`
- `elapsed_ms`

这份结构兼容了：

- 旧 flat top-k 风格结果
- 新 progressive tree search 风格结果

### 4. Embedding 结果

embedding 侧的单条结果用 `EmbeddingHit` 表示：

- `rank`
- `choice_id`
- `payload`
- `score`
- `text`
- `description`
- `metadata`

## 执行模式

当前 `finder` 有 3 种主要在线执行模式。

### 模式一：平铺 LLM top-k

入口：

- `ProgressiveFinder.retrieve_top_k(...)`

适用场景：

- 候选已经是平铺列表
- 希望直接从候选集中选 top-k

执行流程：

1. 调用方传入 `choices`
2. 构造 `system + user messages`
3. 调 LLM 输出候选 id
4. 解析输出
5. 去重、补齐 top-k
6. 返回 `ProgressiveFinderResult`

如果配置了 `trie_constrained_decoding_enabled=True`，则会走受约束的单轮 top-k。

这就是现在对旧 `TopKRetriever` 的承接方式。

### 模式二：渐进式层级检索

入口：

- `ProgressiveFinder.search(...)`

适用场景：

- 候选空间天然是树
- 希望做渐进式披露
- 希望分支可以并行搜索

执行流程：

1. 从根节点开始
2. 根据当前子节点数量决定披露方式
3. 如果子节点少，直接展开
4. 如果子节点多，先让 LLM 选 branch
5. 如果选中多个 branch，可并行下钻
6. 到终端后再选 item
7. 合并、去重、返回结果

关键配置项：

- `auto_expand_child_threshold`
- `max_branch_choices`
- `enable_parallel_branches`
- `max_parallel_branches`
- `collapse_single_chain`

### 模式三：embedding 粗筛 + 精筛

入口：

- `EmbeddingFinder.retrieve_top_k(...)`
- `HybridFinder.retrieve_top_k(...)`

其中：

- `EmbeddingFinder`
  - 只做 embedding 检索
- `HybridFinder`
  - 先 embedding 粗筛
  - 再 LLM 精筛

`HybridFinder` 的执行流程是：

1. 用 `EmbeddingFinder` 取 coarse top-N
2. 把 coarse 结果转成 `RetrieverChoice`
3. 生成 catalog prompt
4. 调 `ProgressiveFinder.retrieve_top_k(...)` 做 LLM 精筛
5. 返回 `coarse_hits + fine_result`

## ProgressiveFinder 的设计

### 1. 为什么保留 `search(...)` 和 `retrieve_top_k(...)`

这是为了统一模型，而不是为了拆成两个类。

- `search(...)`
  - 表示树状检索
- `retrieve_top_k(...)`
  - 表示平铺检索

本质上它们都属于同一个 finder：

- 一个是“逐层披露”
- 一个是“把披露深度拉满后的平铺选择”

所以删除 `TopKRetriever` 后，`ProgressiveFinder` 成了唯一的 LLM finder。

### 2. 动态渐进式披露

`ProgressiveFinder` 的关键不是“固定每次下一层”，而是动态决定当前怎么披露。

当前实现支持：

- `auto_expand_children`
  - 子节点少时直接展开
- `llm_select_children`
  - 子节点多时先选 branch
- `collapse_single_chain`
  - 单链路自动下钻
- `expose_terminal_items`
  - 到终端时直接暴露 item

这套决策都会记录到 `FinderTrace`。

### 3. 并行 branch 搜索

当某一层选中多个 branch 时，`ProgressiveFinder` 会使用 `ThreadPoolExecutor` 并行继续搜索。

当前实现目标是：

- 尽量减少端到端时延
- 不改变单分支的行为语义

这部分主要由：

- `enable_parallel_branches`
- `max_parallel_branches`

控制。

### 4. 结构化 trace

`FinderTrace` 不是简单日志，而是结构化事件流。

当前会记录的典型事件包括：

- `disclosure_decision`
- `node_selection`
- `branch_fork`
- `reduce_complete`
- `terminal_selection`
- `llm_request`
- `llm_response`
- `search_complete`

这让 `finder` 可以直接接：

- Web demo
- 评估脚本
- 调试工具
- 可视化层

## EmbeddingFinder 的设计

### 1. 输入

`EmbeddingFinder` 在线侧依赖两个输入：

- `embedding_client`
- `EmbeddingIndex`

其中 `EmbeddingIndex` 来自 `builder`。

### 2. 检索逻辑

在线检索时：

1. 规范化 query 文本
2. 计算 query embedding
3. 优先使用 FAISS 索引做相似度搜索
4. 如果索引里没有 FAISS blob，则退回线性相似度扫描
5. 返回 `EmbeddingFinderResult`

这里的分层目的是：

- 新索引走 FAISS
- 老索引不至于完全失效

### 3. 为什么 `finder` 仍然导出 embedding build 相关名字

当前 `finder/__init__.py` 仍然 re-export 了：

- `EmbeddingRecord`
- `EmbeddingIndex`
- `build_embedding_index(...)`
- `load_embedding_index(...)`

这些名字底层已经来自 `builder`。

保留 re-export 的原因只是兼容现有调用。

从职责上讲：

- 离线构建属于 `builder`
- 在线检索属于 `finder`

所以新增代码应该优先直接从 `builder` 导入离线构建 API。

## 与 builder 的边界

`finder` 和 `builder` 的边界现在是：

- `builder`
  - 负责离线 embedding 索引构建
  - 负责 JSONL -> index
  - 负责 OpenAI embedding client / FAISS 索引序列化
- `finder`
  - 负责在线检索
  - 负责 FAISS 在线查询
  - 负责 LLM 精筛

也就是说：

- `builder` 产资产
- `finder` 消费资产

## 与 orchestrator 的边界

`finder` 和 `orchestrator` 的关系是：

- `finder` 不做 worker 执行
- `finder` 只返回候选
- `orchestrator` 决定后续调度与执行

当前 `orchestrator/retrieval/retriever.py` 已经是 `finder` 的适配层：

- 它把 `CIDTree` 候选转成 `RetrieverChoice`
- 调 `ProgressiveFinder.retrieve_top_k(...)`
- 再把结果转回 `CID` 语义

所以：

- `finder` 是通用在线检索层
- `orchestrator` 是业务调度层

## 当前公开 API

当前最重要的对外对象是：

- `ProgressiveFinder`
- `ProgressiveFinderConfig`
- `ProgressiveFinderResult`
- `RetrieverChoice`
- `FinderNode`
- `FinderItem`
- `EmbeddingFinder`
- `EmbeddingFinderConfig`
- `EmbeddingFinderResult`
- `HybridFinder`
- `HybridFinderConfig`
- `HybridFinderResult`
- `build_finder_system_prompt(...)`
- `build_finder_catalog_prompt(...)`

## 推荐用法

### 1. 纯平铺候选

用：

- `ProgressiveFinder.retrieve_top_k(...)`

### 2. 树状能力空间

用：

- `ProgressiveFinder.search(...)`

### 3. 语义粗筛 + LLM 精筛

用：

- `HybridFinder.retrieve_top_k(...)`

### 4. 只做 embedding baseline

用：

- `EmbeddingFinder.retrieve_top_k(...)`

## 当前限制

当前实现有几个明确限制：

1. `ProgressiveFinder` 同时承载 flat 与 tree 两种逻辑
   - 这保证了统一性
   - 但内部实现会比拆成两个类更复杂

2. `finder` 仍然为了兼容 re-export 一部分 `builder` API
   - 这不是理想边界
   - 但目前有利于平滑迁移

3. embedding 侧虽然已经使用 FAISS
   - 但索引类型当前固定为 `IndexFlatIP`
   - 还没有引入 IVF/HNSW/PQ 等更复杂的 ANN 索引

4. `search(...)` 和 `retrieve_top_k(...)` 的结果结构已经统一
   - 但字段里仍带有对旧 top-k 兼容的痕迹

## 一句话总结

当前 `finder` 的真实定位是：

一个统一的在线检索 SDK，内部同时支持：

- 平铺 LLM top-k
- 渐进式层级检索
- embedding 检索
- embedding 粗筛 + LLM 精筛

其中：

- `ProgressiveFinder` 是唯一的 LLM 检索核心
- `EmbeddingFinder` / `HybridFinder` 是 embedding 侧扩展
- `prompting.py` 提供 finder 自己的 prompt 体系
