# Finder Survey: Agent Skill / Tool Retrieval

更新日期：2026-04-16

## 1. 目标

这份综述围绕 `finder` 的两个核心问题展开：

1. 如何在大规模 skill / tool 库中提升检索效果。
2. 如何在不显著增加时延与 token 消耗的前提下，把检索做得更稳。

我们的代码库里，`finder` 不是通用网页检索，而是面向 agent skill / tool routing 的检索器。它和普通 RAG 的差异在于：

- 候选是结构化 skill / worker / tool，而不是自然文档。
- 查询往往是“任务意图”，不是事实问句。
- top-k 的作用是后续调度，不只是展示文档。
- 检索错误会直接引发错误工具调用。

因此，最优方案通常不是单一路 sparse 或 dense，而是：

- 分层渐进式披露
- sparse + dense 多路粗筛
- 小候选集上的精筛 / rerank

## 2. 本地系统的直接启发

### AgentSkillOS

代码位置：

- `/home/doujzc/codes/AgentSkillOS/src/skill_retriever/search/searcher.py`
- `/home/doujzc/codes/AgentSkillOS/src/skill_retriever/tree/prompts.py`

直接启发：

- 子节点少时直接展开，不必每层都调用 LLM。
- 单分支且总 skill 数较少时，应该 early-stop，直接在终端 skill 集上做选择。
- 多个分支可以并行继续搜索，以换时延。

这直接推动了 `finder` 的 Progressive 优化：

- 宽层先做廉价预筛，再让 LLM 选。
- 单分支小子树直接暴露终端 item。
- 多分支下钻时做预算分配和并行搜索。

### A2X-registry

代码位置：

- `/home/doujzc/codes/A2X-registry/src/a2x/search/navigator.py`
- `/home/doujzc/codes/A2X-registry/src/a2x/search/selector.py`

直接启发：

- category navigation 和 terminal service selection 应拆成两阶段。
- 命中多个 terminal groups 后，应做 dedup / merge / rerank，而不是简单拼接。
- 某些节点自身的 direct services 不应因继续下钻而完全丢失。

这推动了 `finder` 的 Hybrid 重设计：

- coarse retrieval 与 fine rerank 解耦。
- coarse 候选不依赖单一路召回，而是多路融合。
- fine rerank 的候选池应自适应截断，而不是固定大小。

## 3. 近期文献综述

### 3.1 Tool / Skill Retrieval 直接相关

- ToolRerank: Adaptive and Hierarchy-Aware Reranking for Tool Retrieval, 2024  
  链接：https://arxiv.org/abs/2403.06551  
  关键信号：tool retrieval 不能只看一轮粗召回；single-tool 和 multi-tool query 需要不同的 rerank 策略；自适应截断和层级感知能显著提升工具检索质量。

- Re-Invoke: Tool Invocation Rewriting for Zero-Shot Tool Retrieval, EMNLP Findings 2024  
  链接：https://aclanthology.org/2024.findings-emnlp.270/  
  关键信号：离线索引时用 synthetic queries 覆盖工具语义空间，在线时对用户 query 做 intent rewriting / multi-view ranking，可显著提升 zero-shot tool retrieval。

- Improving Tool Retrieval by Leveraging Large Language Models for Query Generation, COLING 2025  
  链接：https://arxiv.org/abs/2412.03573  
  关键信号：与其一味增强召回器，不如先让 LLM 把原始任务意图改写成更适合检索的 retrieval query；对 seen / unseen tools 都有效。

- Tools are under-documented: Simple Document Expansion Boosts Tool Retrieval, 2025  
  链接：https://arxiv.org/abs/2510.22670  
  关键信号：工具文档本身经常过短、字段异构、信息缺失；高质量 document expansion 对 dense retriever 与 reranker 都有直接收益。

### 3.2 检索增强与混合检索

- Blended RAG: Improving RAG Accuracy with Semantic Search and Hybrid Query-Based Retrievers, 2024  
  链接：https://arxiv.org/abs/2404.07220  
  关键信号：dense + sparse + hybrid query strategy 的组合通常优于单一路召回；对大语料下的准确率更稳。

- PromptReps: Prompting Large Language Models to Generate Dense and Sparse Representations for Zero-Shot Document Retrieval, EMNLP 2024  
  链接：https://aclanthology.org/2024.emnlp-main.250/  
  关键信号：dense 与 sparse 表示不是互斥的；同一个 LLM 可同时提供 dense / sparse 信号，混合检索比单一路更可靠。

### 3.3 Query Expansion / Query Rewriting

- Query2doc: Query Expansion with Large Language Models, 2023  
  链接：https://arxiv.org/abs/2303.07678  
  关键信号：LLM 生成 pseudo-document 再做 query expansion，可以同时提升 BM25 和 dense retrieval，尤其适合歧义 query。

- Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE), 2022  
  链接：https://arxiv.org/abs/2212.10496  
  关键信号：先生成 hypothetical document，再做 dense retrieval，可显著提升 zero-shot dense 检索。

- Generative Relevance Feedback with Large Language Models, 2023  
  链接：https://arxiv.org/abs/2304.13157  
  关键信号：当初始检索结果质量不高时，LLM 生成式反馈比传统 PRF 更稳；但代价是额外时延。

### 3.4 Benchmark 与系统性结论

- BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval, 2024/2025  
  链接：https://arxiv.org/abs/2407.12883  
  关键信号：很多真实检索任务不是“关键词匹配”问题，而是 reasoning-intensive retrieval；显式 query reasoning 能显著提升效果。

## 4. 对 finder 的设计结论

综合本地系统与文献，`finder` 最重要的结论不是“换一个模型”，而是“换一条检索链路”。

### 4.1 Progressive 的最优方向

最优策略不是固定逐层，而是动态渐进式披露：

- 小 fanout：直接展开
- 大 fanout：先做廉价预筛，再让 LLM 选
- 单分支小子树：直接暴露终端 item
- 多分支：并行继续搜索，但每个分支只给有限 budget
- 合并结果：不应简单拼接，应保留分支多样性

因此，当前代码里已经实现：

- BM25 child prefilter
- single-branch small-subtree shortcut
- branch-level top-k budgeting
- round-robin branch reduction

### 4.2 Hybrid 的最优方向

对 skill / tool retrieval，单一路 embedding coarse retrieval 不够稳，原因包括：

- query 往往短、歧义强
- 描述字段稀疏，embedding 可能遗漏关键词约束
- unseen tools / under-documented tools 更依赖 lexical signals

因此 Hybrid 应改成：

1. sparse coarse retrieval  
   使用 BM25 保住精确 lexical / identifier / acronym / keyword 命中。

2. dense coarse retrieval  
   使用 embedding 检索保住语义相似性与 paraphrase 能力。

3. route fusion  
   用 weighted reciprocal rank fusion 融合多路粗筛结果，而不是单路先验。

4. adaptive truncation  
   不把所有 coarse 候选都送进 reranker；当 fused score 在前几名后快速衰减时，提前截断，节省 token。

5. optional query expansion  
   仅在“query 很短且 sparse / dense 结果分歧明显”时，才调用 LLM 做 query expansion，避免无意义增加时延。

6. final rerank  
   在小候选池上做 LLM 精筛，保留复杂任务意图理解能力。

## 5. 当前实现决策

基于以上结论，当前实现采用：

- Progressive
  - 宽层先用 BM25 对子节点做预筛
  - 小单分支子树直接暴露终端 item
  - 分支搜索采用更紧的 `branch_top_k`
  - 多分支合并用 round-robin，避免头部分支吞掉全部 top-k

- Hybrid v2
  - BM25 coarse route
  - embedding coarse route
  - optional short-query expansion route
  - weighted RRF 融合
  - adaptive candidate pool truncation
  - LLM catalog rerank

## 6. 为什么没有直接采用训练型 Tool-Embed / Tool-Rank

虽然 Tool-DE 证明了 document expansion + specialized retriever/reranker 的上限更高，但当前仓库的目标是：

- 低耦合 SDK
- 不引入训练管线依赖
- 可以在现有线上环境中立即使用

因此这一版不直接上训练型 dense retriever / reranker，而是先采用：

- inference-time query expansion
- sparse + dense fusion
- adaptive rerank pool

这条路径更适合现有代码仓的工程目标。

## 7. 后续仍值得继续尝试的方向

- 离线 synthetic query generation  
  参考 Re-Invoke，把每个 skill/tool 离线扩展成 query set，用于 BM25 与 embedding 索引增强。

- 离线 document expansion  
  参考 Tool-DE，把 skill 描述扩成结构化 profile，再重建 BM25 / embedding 索引。

- learned reranker  
  如果后续有标注数据，可引入轻量 cross-encoder / instruction reranker。

- reasoning-triggered retrieval  
  参考 BRIGHT，仅在复杂 query 上触发显式 reasoning / rewrite，而不是全量 query 一律多一步。

## 8. 对 finder 的最终判断

对 agent skill retrieval 来说，最稳的工程路径不是“更强单模型”，而是：

- Progressive：层级空间上的动态搜索控制
- Hybrid：sparse + dense + optional rewrite + small-pool rerank

这也是当前 `finder` 后续继续演进的主线。
