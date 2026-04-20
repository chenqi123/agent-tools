# Finder：面向 Agent Skill 路由的统一检索框架

## 摘要

本文介绍 `Finder`，一个面向 agent skill 路由场景的统一在线检索框架。`Finder` 的目标不是提供单一检索算法，而是在统一接口下整合多种互补的检索范式，以同时优化检索效果、时延与 token 消耗。当前实现包含四条主路径：词法检索 `BM25Finder`、稠密向量检索 `EmbeddingFinder`、渐进式层级检索 `ProgressiveFinder`，以及粗筛与精筛结合的 `HybridFinder`。与传统“单路召回”或“全量候选一次性重排”方案不同，`Finder` 将检索问题视为一种受控搜索过程：系统可以根据候选空间形态、模型可用性与预算约束，自适应地选择词法、向量、层级导航与 LLM 精排等不同操作。

`Finder` 的系统设计强调三点。第一，离线构建与在线检索严格解耦：离线资产由 `builder` 产出，在线检索只消费标准化索引与候选描述。第二，统一入口与专用内部并存：用户通过单一配置接口选择或自动分派检索方法，而不同方法内部保留最适合该范式的执行机制。第三，渐进式披露与混合信号融合被视为核心优化方向：`ProgressiveFinder` 采用动态披露、宽层词法预筛、分支并行搜索与轮转归并，`HybridFinder` 则融合 BM25 与 embedding 两路粗筛，并通过自适应候选池裁剪后交给 LLM 精筛。

从工程角度看，`Finder` 被组织为高内聚、低耦合的模块集：[engine.py](/home/doujzc/codes/Demo/finder/engine.py) 负责统一调度，[bm25.py](/home/doujzc/codes/Demo/finder/bm25.py) 与 [embedding.py](/home/doujzc/codes/Demo/finder/embedding.py) 负责轻量召回，[progressive.py](/home/doujzc/codes/Demo/finder/progressive.py) 负责层级搜索，[fusion.py](/home/doujzc/codes/Demo/finder/fusion.py) 负责结果融合，[hybrid.py](/home/doujzc/codes/Demo/finder/hybrid.py) 负责粗筛加精筛的复合管线，[prompting.py](/home/doujzc/codes/Demo/finder/prompting.py) 负责 LLM 提示构造。本文系统阐述该框架的设计动机、算法结构、模块边界、复杂度权衡与后续演进方向。

## 1. 引言

随着 agent skill 数量、能力树规模与工具注册表复杂度不断提升，“给定用户请求，如何在大规模候选能力空间中快速、准确地找出最相关的 top-k 技能”已经成为 agent 系统中的关键基础问题。这个问题表面上看像信息检索，但在真实系统里它比经典文档检索更复杂，主要体现在三个方面。

第一，候选空间通常不是单一的平铺列表，而是带有层级结构、分组关系与局部专门性的能力树。一个技能节点既可能是可直接执行的叶子能力，也可能是承载多个下层分支的中间节点。检索过程因此不仅是“找文档”，更是“在结构化能力空间中逐步缩小决策范围”。

第二，系统必须同时面对效果、时延与成本三重目标。单纯依赖 LLM 在全量候选上做一次性选择，可能带来较强的语义理解能力，但当候选树足够大时，prompt 会迅速膨胀，token 成本与选择噪声也会明显上升。纯向量检索虽然速度快、成本低，但对词面约束、专门术语与细粒度意图差异的区分能力并不总是稳定。纯词法方法在某些技能检索场景中具有极高的性价比，但对语义泛化能力又相对有限。

第三，agent 路由系统通常还必须兼容不同的上层执行环境。例如，某些系统希望在线检索本身就是最终输出；另一些系统则希望检索仅作为路由器的前置候选提供器。因此，一个可复用的检索框架必须与离线构建、路由调度与 demo 展示层保持清晰边界，而不应把这些职责混杂在一起。

在此背景下，`Finder` 被设计为统一检索框架，而不是单个检索器。它的核心问题定义是：在给定 query、候选空间、预算约束与可用模型资源的情况下，如何以尽可能低的在线成本，输出高质量 top-k 候选结果，并在必要时提供结构化 trace 以支持分析、调试与上层系统集成。

## 2. 问题形式化

设用户查询为 `q`，候选技能集合为 `C = {c_1, c_2, ..., c_n}`。每个候选可以是平铺项，也可以属于一棵层级树 `T` 中的某个节点。检索系统的目标是输出一个有序候选列表 `R_k(q)`，其长度不超过 `k`，并尽可能满足以下优化目标：

1. 相关性最大化：输出结果应覆盖用户显式意图，并优先返回更直接、更专门、更可执行的技能。
2. 时延最小化：在线总耗时应尽量低，尤其要控制 LLM 调用次数与串行依赖链长度。
3. 成本最小化：系统应尽可能减少 token 消耗、模型调用开销与不必要的分支展开。
4. 可解释性：系统应能记录检索路径、粗筛结果、精筛结果与关键决策事件。

在这个问题下，`Finder` 支持两种基础形态。

### 2.1 平铺检索

当候选空间可自然表示为列表时，任务是从 `n` 个候选中直接找出 top-k。此时系统可以采用 BM25、embedding 相似度、LLM 排序，或这些方法的组合。

### 2.2 层级检索

当候选空间为树状结构时，系统不仅需要输出叶子候选，还需要决定“是否继续向下展开某个中间节点、一次披露多少子节点、是否并行探索多个分支、何时终止搜索并直接在终端候选上排序”。这类问题更适合用受控搜索而非单轮排序来建模。

## 3. 设计原则

### 3.1 检索是控制问题，而不只是搜索问题

`Finder` 认为 agent skill 检索的本质不是“从大语料中查找近邻”，而是“在有限预算内控制搜索过程，使系统逐步接近最有价值的终端候选”。因此，检索框架需要显式建模披露、筛选、展开、归并与重排等行为。

### 3.2 离线与在线严格解耦

离线构建由 `builder` 负责，在线检索由 `finder` 负责。离线阶段可以构建 embedding 索引、能力树与候选 catalog；在线阶段只依赖这些标准化资产，而不依赖具体构建流程。这种边界降低了模块耦合，也让在线系统可以复用不同来源的离线资产。

### 3.3 统一表面接口，内部保留专用策略

统一接口对接入方非常重要，因为上层调用方不应理解每种检索方法的内部差异。与此同时，内部实现不应被迫“形式统一”到牺牲算法效果。`Finder` 因此采用“统一入口 + 专用执行器”的设计：外部通过单一配置项指定方法，内部再进入最适合该方法的流程。

### 3.4 搜索策略必须是自适应的

静态规则在 skill 检索里往往不够。宽层节点与窄层节点、浅树与深树、强词面约束 query 与强语义泛化 query，适合的搜索行为并不相同。`ProgressiveFinder` 因而把“动态渐进式披露”设为核心：是否全展开、是否先做局部筛选、是否直接暴露终端项，都由当前候选规模与配置共同决定。

### 3.5 混合信号优于单一信号

BM25、embedding 与 LLM 在 agent skill 检索中各有优势。BM25 对专门术语、API 名称、函数名、产品名等词面信号极为敏感；embedding 擅长语义泛化；LLM 在细粒度语义判别与最终排序上具有显著优势。`Finder` 的整体设计明确拥抱这种互补性，而不是试图用单一路径覆盖所有场景。

### 3.6 工程透明性是必要属性

检索质量优化需要能够看见系统到底做了什么。`Finder` 因此为渐进式搜索提供结构化 trace，为 hybrid 管线保留粗筛与精筛的中间结果，并在 demo 中暴露模型调用输入输出。这些设计并非附属功能，而是后续调参与性能分析的基础。

## 4. 系统总览

当前 `finder` 目录中的核心实现如下。

### 4.1 [engine.py](/home/doujzc/codes/Demo/finder/engine.py)

`engine.py` 提供统一入口与方法分派逻辑。它根据调用时配置选择 `bm25`、`embedding`、`progressive`、`hybrid` 或 `auto`。其中 `auto` 在没有可用模型配置时会优先退化到 BM25，确保系统即使在无 LLM、无 embedding 服务时仍具备基本能力。

### 4.2 [bm25.py](/home/doujzc/codes/Demo/finder/bm25.py)

该模块提供基于词法统计的轻量检索能力，用于零模型依赖场景、词面强约束场景，以及作为 hybrid 粗筛的一路信号。

### 4.3 [embedding.py](/home/doujzc/codes/Demo/finder/embedding.py)

该模块提供基于 embedding 索引的在线检索能力，并消费由 `builder` 产生的向量索引。当前索引使用 FAISS 作为近似最近邻基础设施。

### 4.4 [progressive.py](/home/doujzc/codes/Demo/finder/progressive.py)

这是 `Finder` 中最重要的结构化搜索模块。它同时承载两类能力：一类是在平铺候选上进行 top-k 选择；另一类是在层级树上执行动态披露、局部选择、并行下钻与结果归并。

### 4.5 [fusion.py](/home/doujzc/codes/Demo/finder/fusion.py)

该模块实现多路检索结果的融合逻辑，当前主要服务于 hybrid 管线中的加权 reciprocal rank fusion。

### 4.6 [hybrid.py](/home/doujzc/codes/Demo/finder/hybrid.py)

该模块实现完整的“粗筛 + 精筛”管线：先进行 BM25 与 embedding 双路粗筛，再做结果融合、候选池裁剪，最后交给 LLM 精筛。

### 4.7 [prompting.py](/home/doujzc/codes/Demo/finder/prompting.py)

该模块集中维护 `Finder` 自身的 prompt 构造逻辑，包括树状 prompt、catalog prompt 与 query expansion prompt。提示词属于 `finder` 自己，而不再由上层 `orchestrator` 持有。

## 5. 统一接口

### 5.1 配置

`Finder` 的统一入口允许用户通过配置项直接指定检索方法，而不是依赖不同模块的不同调用方式。这保证了 demo、orchestrator 与未来其他接入方都可以使用一致接口。

### 5.2 分派语义

方法分派遵循以下原则：

1. 如果用户显式指定检索方法，则优先按显式配置执行。
2. 如果用户选择 `auto`，则系统根据当前可用资源决定最佳路径。
3. 当缺失 LLM 或 embedding 模型配置时，系统退化到 BM25，以确保最小可用性。

### 5.3 统一输出

虽然内部方法不同，但外部都尽量收敛到统一结果视图：top-k 候选、必要的中间结果、可选 trace，以及在 hybrid 模式下保留粗筛与精筛的双层输出。

## 6. 词法检索：BM25Finder

### 6.1 动机

BM25 常常被低估，但在 skill 检索场景里它极具价值。大量技能描述包含稳定的词面锚点，例如 API 名称、服务名称、产品名、技术栈、协议名与参数关键词。对这类 query，BM25 往往能以极低成本给出高质量候选。

### 6.2 表示

`BM25Finder` 将每个候选表示为词法文档，文档文本由标题、描述、补充元数据等字段组合而成。文档构建过程尽可能简单直接，以保证索引构造与在线评分的透明性。

### 6.3 分词

当前分词策略并不复杂，但已足以覆盖中英文 token、标点切分与常见代码/路径片段。BM25 在本框架中的角色不是替代深语义模型，而是提供高性价比的词法先验。

### 6.4 评分

给定 query，BM25 对每个候选计算标准词法相关度得分，并返回 top-k 结果。由于方法轻量，它也适合作为宽层节点的局部预筛，减少后续 LLM 需要看到的子节点数量。

## 7. 稠密检索：EmbeddingFinder

### 7.1 动机

Embedding 检索适合处理词面不完全重合但语义接近的 query，例如用户说“帮我抓地图地点附近的 POI”，技能说明中可能写的是“place search around geolocation”。这类场景下，单纯词法匹配不够稳健。

### 7.2 索引假设

在线 embedding 检索依赖离线构建好的索引。当前索引由 `builder` 负责生成，并包含向量、元数据与 FAISS 序列化结果。`Finder` 在线只负责加载索引与执行近邻搜索，不承担索引构建职责。

### 7.3 搜索行为

给定 query，`EmbeddingFinder` 先得到 query 向量，再在离线索引中执行近邻搜索并返回 top-k 命中。若索引缺失 FAISS 结构，系统仍保留线性相似度作为兜底路径，但主设计目标是使用 FAISS 获得更好的检索效率。

## 8. 渐进式检索：ProgressiveFinder

`ProgressiveFinder` 是 `Finder` 框架中最能体现“检索即控制”的模块。它把检索视为一个逐步暴露局部候选空间、在必要时并行展开多个分支、最终归并为 top-k 结果的过程。

## 8.1 平铺 Top-k 检索

在没有树结构时，`ProgressiveFinder` 仍可以执行平铺 top-k 选择。此时它会在 catalog prompt 下让 LLM 直接从候选列表中选择最相关的结果。可以把它理解为“ProgressiveFinder 的退化形态”：当一次披露全部候选且不再继续下钻时，它就等价于平铺重排器。

## 8.2 层级搜索

在树状空间中，`ProgressiveFinder` 执行真正的渐进式检索。

### 8.2.1 动态披露

与固定“每层只向下走一步”的树搜索不同，`ProgressiveFinder` 的披露粒度是动态的。当前节点的子节点数量、是否存在单链路、终端候选规模以及配置阈值，共同决定以下行为：

1. 直接全展开当前 children；
2. 先让 LLM 从 children 中选择更相关的若干分支；
3. 折叠单链路并自动继续下钻；
4. 跳过中间层，直接暴露终端 items。

这种动态披露明显借鉴并统一了以往系统中的经验规则，但在 `Finder` 中被提升为显式执行逻辑，而不是散落在多个项目中的隐式 if/else。

### 8.2.2 宽层节点的词法预筛

当某层 children 很多时，直接把全部子节点送给 LLM 会增加 token 与选择噪声。`ProgressiveFinder` 因而在宽层分支上加入 BM25 预筛：先用词法方法挑出一个较小候选子集，再让 LLM 在这个局部空间中做语义选择。该设计同时改善时延与 token 消耗，并在很多带强词面锚点的场景中提升稳定性。

### 8.2.3 分支并行搜索

当当前层选中多个中间节点时，系统不是串行依次搜索这些分支，而是可以并行 fork 多个分支任务。该设计直接吸收了层级搜索系统中的一个关键经验：如果多个分支都可能包含高价值终端候选，那么并行探索可以显著降低总时延。

### 8.2.4 轮转归并

并行分支返回结果后，系统不会简单把一个分支的全部结果排在前面，而是执行 round-robin 风格的归并，使不同分支中的高质量候选都能进入最终 top-k，避免单一路径垄断输出。

### 8.2.5 Trace

`ProgressiveFinder` 记录结构化 trace，包括披露决策、LLM 请求与响应、节点选择、分支 fork、归并完成等事件。这些 trace 被用于 demo 展示、性能分析与后续调优。

## 9. 混合检索：HybridFinder

### 9.1 动机

单一路径往往难以在所有 query 分布上取得最优结果。BM25 擅长词法匹配，embedding 擅长语义近邻，LLM 擅长最终精排。`HybridFinder` 的设计目标是把三者放进统一管线中，让每一路信号只承担自己最擅长的阶段。

### 9.2 执行管线

`HybridFinder` 的标准流程为：

1. BM25 粗筛；
2. embedding 粗筛；
3. 可选 query expansion；
4. 对多路粗筛结果做融合；
5. 根据预算裁剪候选池；
6. 使用 LLM 对裁剪后的候选做精筛。

因此，`HybridFinder` 是 `Finder` 中最完整的 coarse-to-fine 实现。

### 9.3 Query Expansion

当前 `HybridFinder` 支持轻量 query expansion。其目标不是让 LLM 重写用户意图，而是在不扭曲原始需求的前提下，补出可能有助于召回的同义短语、领域术语或常见别名。扩展 query 主要服务于粗筛阶段，尤其适用于语义表达较口语化、而技能描述较技术化的场景。

### 9.4 融合

粗筛阶段产生多路候选列表后，`HybridFinder` 使用加权 reciprocal rank fusion 进行融合。该方法的优势在于：它不要求不同打分空间严格可比，只利用“排序位置”这一更稳健的信号完成聚合。对于多路异构检索结果，这是比简单分数归一化更稳妥的默认策略。

### 9.5 自适应裁剪

粗筛结果融合后，系统不会把过大的候选池全部交给 LLM。`HybridFinder` 会根据最终需要输出的 `top_k`、当前粗筛候选规模与配置预算，自适应截断 rerank pool。这个步骤对控制精筛 token 成本极为关键。

### 9.6 最终精筛

在裁剪后的候选池上，`HybridFinder` 调用 `ProgressiveFinder` 的平铺 top-k 能力进行 LLM 精筛。这里的精筛 prompt 不再描述整棵树，而是仅呈现 coarse candidate catalog，让模型专注于在小范围内做高精度判断。

## 10. Prompt 策略

### 10.1 树状 Prompt

树状 prompt 用于 `ProgressiveFinder` 的层级搜索。其设计重点是：只向模型暴露当前必要的局部结构，而不是把整棵树无差别塞进上下文。模型在每一步只需要理解当前分支摘要、children 列表与选择规则。

### 10.2 Catalog Prompt

catalog prompt 用于平铺候选精筛。它将候选集合组织为可读的 catalog，并要求模型输出 top-k 结果。相较全树 prompt，这种形式在 hybrid 精筛中更紧凑、更高效。

### 10.3 Query Expansion Prompt

query expansion prompt 的核心原则是保守：扩展只用于补充召回线索，而不应引入偏离原意的新任务。当前实现属于轻量提示式扩展，而不是训练型重写器。

## 11. 与 Builder 和 Orchestrator 的集成边界

### 11.1 Builder 边界

`builder` 负责离线资产，包括 embedding 索引与能力树构建；`finder` 只读取这些资产。该边界的意义在于，离线资产的生成频率远低于在线查询频率，因此它们应当被独立管理、独立演化。

### 11.2 Orchestrator 边界

`orchestrator` 负责任务级路由调度与 worker 执行，而 `finder` 负责在给定 query 下输出 top-k 候选。前者可以调用后者，但后者不应依赖前者的运行时状态。这个方向有助于让 `finder` 成为真正可复用的在线检索 SDK。

## 12. 复杂度与成本分析

### 12.1 BM25

BM25 的在线成本最低，且完全不依赖模型 API。其主要开销来自文档评分与排序，适合作为兜底方法和粗筛一路。

### 12.2 Embedding

Embedding 检索的在线成本由 query embedding 与近邻搜索组成。若向量索引良好，该路径通常比 LLM 路径稳定且便宜，但需要依赖离线索引与 embedding 服务。

### 12.3 Progressive

`ProgressiveFinder` 的成本与树宽、树深、LLM 调用轮数、分支并行度与披露阈值直接相关。其优势在于：通过动态披露和预筛，它通常不必在每一步都暴露大量候选；其风险在于：若阈值设置不当，仍可能引入不必要的模型调用。

### 12.4 Hybrid

`HybridFinder` 在粗筛阶段引入多路检索，因此在线执行路径更复杂，但它把昂贵的 LLM 精筛限定在较小候选池上，从整体上看常常比“全量 LLM 直选”更高效，也更稳。

## 13. 与既有工作的关系

### 13.1 与 AgentSkillOS 的关系

`AgentSkillOS` 中的技能检索逻辑已经体现出“渐进式披露、逐层筛选、必要时 early stop”的思想。`Finder` 吸收了这一类系统的经验，但进一步统一为独立 SDK，并在宽层预筛、分支并行与统一入口方面做了更清晰的工程化收口。

### 13.2 与 A2X-registry 的关系

`A2X-registry` 的检索逻辑突出“两阶段层级检索”：先做 category navigation，再对 terminal nodes 内的 services 做选择。`HybridFinder` 与 `ProgressiveFinder` 的设计明显受到此类 coarse-to-fine 思路启发，但在 `Finder` 中，这种方法被抽象为更通用的候选融合与精筛框架。

### 13.3 与近期检索研究的关系

近期关于 agent skill/tool retrieval 的研究普遍强调几个方向：多信号融合、层级检索、候选压缩、结构化 reranking 与低成本高精度路由。`Finder` 当前实现虽然尚未引入训练式 reranker 或完整 benchmark 套件，但其整体架构与这些研究方向高度一致。

## 14. 局限性

### 14.1 还没有完整的端到端 Benchmark 套件

当前系统具备较完整的算法结构，但尚未配套大规模系统化 benchmark 来衡量不同 query 分布下的 recall、precision、latency 与 token 成本。这限制了方法比较的严谨性。

### 14.2 Query Expansion 仍是 Prompt-Based

当前 query expansion 依赖提示式生成，而非离线训练或统计学习模型。这使其实现简单，但在稳定性与可控性上仍有改进空间。

### 14.3 还没有学习型轻量 Reranker

当前最终精筛主要由 LLM 完成。若后续需要进一步降低成本，一个高质量的轻量学习型 reranker 可能成为重要补充。

### 14.4 渐进式搜索仍含启发式阈值

`ProgressiveFinder` 的多项决策目前依赖启发式阈值，例如何时全展开、何时做预筛、何时折叠单链。这些规则是有效的工程起点，但未必在所有数据分布上最优。

## 15. 后续工作

### 15.1 离线 Query Augmentation

可以考虑在离线阶段为技能候选补充更丰富的 query alias、FAQ 风格短句与术语扩展，从而提升 BM25 与 embedding 的召回覆盖。

### 15.2 离线 Document Expansion

除 query expansion 外，还可以对候选文档本身做离线扩展，以增强对口语 query、缩写、别名与领域术语的适配能力。

### 15.3 学习型轻量 Reranker

在 coarse-to-fine 框架中引入一个小型训练式 reranker，有望在不显著增加时延的前提下减少 LLM 精筛负担。

### 15.4 面向推理预算的触发策略

未来可以进一步让 `auto` 模式感知 query 难度、预算与模型可用性，从而更智能地决定是走 BM25、embedding、progressive 还是 hybrid。

### 15.5 完整 Benchmark 体系

后续应建立覆盖不同 query 类型、不同树规模与不同预算条件的 benchmark，包括效果、时延、token、调用次数与稳定性等指标。

## 16. 可复现性说明

本文描述的方法均已映射到当前代码仓中的具体实现文件：

1. 统一入口与自动分派： [engine.py](/home/doujzc/codes/Demo/finder/engine.py)
2. 词法检索： [bm25.py](/home/doujzc/codes/Demo/finder/bm25.py)
3. 稠密检索： [embedding.py](/home/doujzc/codes/Demo/finder/embedding.py)
4. 渐进式检索： [progressive.py](/home/doujzc/codes/Demo/finder/progressive.py)
5. 结果融合： [fusion.py](/home/doujzc/codes/Demo/finder/fusion.py)
6. 混合检索： [hybrid.py](/home/doujzc/codes/Demo/finder/hybrid.py)
7. Prompt 构造： [prompting.py](/home/doujzc/codes/Demo/finder/prompting.py)

离线索引构建位于 `builder` 目录，在线展示位于 `demo` 目录。由于本文不虚构实验结果，因此没有附带捏造的数值结论；所有关于方法效果的论述都基于实现结构、系统比较与可验证的工程逻辑。

## 17. 结论

`Finder` 不是单一检索算法，而是一个统一的 agent skill 在线检索框架。它把词法检索、稠密检索、渐进式层级搜索与 coarse-to-fine 混合精筛纳入统一体系，并通过清晰的模块边界、统一入口、动态披露与多信号融合，实现了效果、时延与成本之间更稳健的平衡。

从当前实现看，`BM25Finder` 提供了最小依赖与强词面兜底能力，`EmbeddingFinder` 提供了语义近邻搜索能力，`ProgressiveFinder` 提供了结构化层级导航能力，`HybridFinder` 则在这些基础上形成了面向高质量 top-k 输出的综合方案。更重要的是，这些方法并未各自孤立存在，而是被组织成一个清晰、可扩展、适合继续优化的统一系统。

对于 agent skill 路由问题而言，真正重要的不是押注某一种“唯一最优”的检索器，而是构建一个能够根据场景灵活调度多种检索信号与搜索策略的框架。`Finder` 当前的设计正是朝这一目标迈出的系统性一步。
