# 能力树驱动的生成式分发系统设计白皮书

## 摘要

本文档面向项目使用者、研发工程师与新接手维护该系统的同学，旨在以尽可能低的领域门槛，说明当前代码框架的基本原理与设计逻辑。

本项目围绕一个核心目标展开：在技能数量持续增长的前提下，仍然能够稳定地把用户自然语言请求分发到最合适的能力节点，并支持多步执行、结果回流与最终交付。为实现这一目标，系统采用“两阶段架构”：

1. `树构建`
   将离散的 `Claude Skill` 或 `SKILL.md` 组织为一棵可计算、可解释、可维护的能力树。
2. `生成式分发`
   在运行时加载该能力树，由大语言模型沿树结构进行逐步决策，定位目标节点并驱动 worker 执行。

从系统视角看，前者解决“能力空间如何组织”的问题，后者解决“用户请求如何落到正确能力上”的问题。两者分工明确，但在数据结构上天然衔接：`tree_builder` 的输出直接成为 `orchestrator` 的输入。

---

## 1. 背景与目标

在典型 Agent 系统中，随着能力数量增加，系统很快会遇到三类问题：

- 候选能力过多，模型无法稳定选择
- prompt 持续膨胀，成本和延迟显著上升
- 能力之间缺乏结构，系统难以调试、扩展与评估

如果把所有 skill 平铺后直接交给模型做路由，短期内实现简单，但长期会面临明显的稳定性与可维护性瓶颈。因此，本项目采用“离线组织能力、在线做生成式决策”的架构，将问题拆分为两个更稳定的子问题：

- 离线阶段：构造能力树
- 在线阶段：基于能力树做分发

这一设计的直接收益包括：

- 降低运行时候选空间复杂度
- 提升路由行为的可解释性
- 支持基于树结构的约束解码、投机式路由和检索增强
- 让能力扩展从“修改 prompt”转变为“更新能力树”

---

## 2. 总体架构

系统总体链路可概括如下：

```text
SKILL.md / Skills Directory
    -> Tree Builder
    -> Orchestrator Preset
    -> CID Tree
    -> Routing Engine
    -> Worker Dispatch
    -> User Delivery
```

从工程实现上看，对应的核心模块分别是：

- `builder/tree_builder/skill_scanner.py`
- `builder/tree_builder/builder.py`
- `orchestrator/orchestrator.py`
- `orchestrator/cid_tree/cid_tree.py`
- `orchestrator/core/runtime.py`
- `orchestrator/core/router.py`

为便于理解，下文将分别介绍这两部分。

### 2.1 架构图

下面的图给出了当前系统的核心模块关系。它强调两条主线：

- 上半部分是离线的“树构建链路”
- 下半部分是在线的“生成式分发链路”

![总体架构图](docs/figures/architecture-overview.svg)

### 2.2 L1 模块图

下面的 L1 模块图从系统分层角度概括当前大框架。最外层只有两大能力域：

- `能力树构建`
- `层次化分发`

其中，前者负责把离散技能组织成结构化能力空间，后者负责在运行时沿该空间进行受约束的生成式决策。

![L1 模块图](docs/figures/l1-modules.svg)

### 2.3 L2 模块架构图

如果把上一层再展开一层，可以得到当前代码框架对应的 L2 模块视图。  
这张图更强调“系统内部如何分工”，也更适合作为读代码时的导航图。

![L2 模块架构图](docs/figures/l2-modules.svg)

---

## 3. 第一部分：树构建

### 3.1 目标定义

树构建模块的职责，是将一组相互独立的 skill 转换为一棵结构化的能力树。该能力树既要能反映“能力之间的语义组织关系”，又要能直接服务于运行时调度。

换句话说，这一阶段不是在做简单分类，而是在建立一个可执行的能力空间。

其核心输出不是“展示用的树图”，而是一份供 orchestrator 直接加载的 preset。

### 3.2 输入来源

树构建的原始输入是 skills 目录中的技能定义文件。扫描逻辑位于 [skill_scanner.py](/home/doujzc/codes/Demo/builder/tree_builder/skill_scanner.py)。

扫描阶段会从每个 skill 的 `SKILL.md` 中提取统一字段，包括：

- `id`
- `name`
- `description`
- `content`
- `skill_path`

这一阶段的意义是，将原本面向人阅读的 markdown 技能文档，转换成面向程序处理的结构化技能记录。

### 3.3 树构建方法

树构建主流程位于 [builder.py](/home/doujzc/codes/Demo/builder/tree_builder/builder.py)，核心入口是 `TreeBuilder.build()`。

从方法论上看，它采用的是一种“分层归纳、逐步细化”的策略，而不是让模型一次性生成整棵树。

整体流程可以概括为四个步骤。

#### 3.3.1 技能扫描

系统首先扫描所有可用 skill，并形成统一的技能列表。这一步只做标准化与提取，不做分类判断。

#### 3.3.2 递归分组

构树过程从根节点开始。对于一个给定节点，如果其下属 skill 数量过多，系统会尝试把它拆分成多个更小的能力组；如果 skill 数量已经足够小，则停止拆分，并将该节点视为叶子。

这一策略意味着：

- 上层节点用于表达大的能力域
- 下层节点用于表达更具体的任务能力
- 最终叶子节点承载实际 skill

#### 3.3.3 LLM 参与的两阶段分类

当前 Tree Builder 并不依赖单轮生成整棵树，而是将问题拆成两个更可控的任务，这些 prompt 定义在 [prompts.py](/home/doujzc/codes/Demo/builder/tree_builder/prompts.py)。

第一阶段是“发现组”：

- 给模型一批 skill
- 要求提出若干合理能力组
- 输出组的 `id`、`name` 和 `description`

第二阶段是“分配 skill”：

- 给定已经发现好的组
- 要求模型将每个 skill 映射到一个组

这种设计有两个优势：

- 比一次性生成整棵树更稳定
- 更容易在失败时局部重试和修复

### 3.4 一级节点策略

一级节点并不是完全自由生成的。当前系统支持两种模式：

- 使用默认固定根分类
- 通过 `DynamicTreeConfig.root_categories` 自定义根分类

默认一级节点定义在 [schema.py](/home/doujzc/codes/Demo/builder/tree_builder/schema.py) 的 `FIXED_ROOT_CATEGORIES` 中，例如：

- `content-creation`
- `data-processing`
- `development`
- `automation`
- `domain-specific`

这一机制的设计目的，是为整棵树提供稳定的顶层骨架，避免根部结构在不同构建轮次之间大幅漂移。

### 3.5 后处理修正

即使采用分阶段分类，局部错分仍然是现实问题。为此，系统在初步建树完成后，引入了专门的后处理修正阶段。

该阶段当前主要关注三类问题：

- 兄弟子树之间的明显错分
- skill 移动后留下的空节点
- 规模过小、稳定性不足的叶子组

它的设计原则是“保守修复，而非整体推翻”：

- 尽量保留已有树结构
- 优先做局部重分配
- 避免因一次修正导致整棵树大幅波动

这一点非常关键。Tree Builder 的目标不是每次都生成“理论最优树”，而是逐步得到一棵在结构质量与稳定性之间平衡较好的工程可用树。

### 3.6 输出形态

Tree Builder 最重要的输出是 orchestrator preset，生成逻辑位于 [builder.py](/home/doujzc/codes/Demo/builder/tree_builder/builder.py) 的 `_tree_to_orchestrator_preset()`，运行入口位于 [run_tree_builder.py](/home/doujzc/codes/Demo/run_tree_builder.py)。

preset 的核心组成包括：

- `tree_sketch`
- `nodes`

其中：

- `branch` 节点描述能力域
- `leaf` 节点绑定 `worker_id`

也就是说，Tree Builder 输出的是“运行时能力配置”，而非仅供浏览的静态分类结果。

### 3.7 树构建部分的价值

树构建模块的本质价值，在于把大量离散 skill 转换为一个有层次、有边界、可解释的能力空间。

它为运行时系统带来的核心收益包括：

- 将大规模技能集合压缩为结构化树形空间
- 降低在线路由时的候选复杂度
- 让树结构本身成为稳定的产品与工程接口
- 为后续评测、检索与约束解码提供统一基础

---

## 4. 第二部分：生成式分发

### 4.1 目标定义

生成式分发模块的目标，是在运行时读取能力树，并根据用户当前请求、历史状态与执行结果，动态决定下一步应该进入哪个节点。

这一模块不是单纯“调用某个 worker”，而是在维护一条持续推进的决策链：

- 当前最适合走向哪个能力域
- 是否已经到达具体执行节点
- 节点执行后的结果是否足以结束任务
- 如果尚未完成，下一步应如何继续推进

因此，orchestrator 更准确的定义是：一个基于能力树的生成式调度器。

### 4.2 运行时装配

运行时装配入口在 [orchestrator.py](/home/doujzc/codes/Demo/orchestrator/orchestrator.py)。

系统启动时，`Orchestrator` 会完成以下工作：

- 加载 preset
- 将 preset 解析为 `CIDTree`
- 创建 `NodeRuntime`
- 安装系统内置节点
- 构造 `RoutingEngine`

这意味着运行时并不直接依赖原始 `SKILL.md`，而是依赖 Tree Builder 产出的中间结构。

### 4.3 CIDTree：静态树结构的运行时化

`CIDTree` 定义在 [cid_tree.py](/home/doujzc/codes/Demo/orchestrator/cid_tree/cid_tree.py)。

它的职责是把 preset 中的静态节点列表转换为可查询、可验证、可序列化的运行时树对象。

它至少承担以下能力：

- 加载并注册节点
- 自动补齐祖先分支
- 获取子节点与后代叶子
- 判断节点是否合法
- 序列化树结构供 LLM 阅读
- 将模型输出的名称或路径映射回真实 CID

可以把 `CIDTree` 理解为运行时路由的结构底座。  
没有这一层，模型输出的只是文本；有了这一层，模型输出才能被系统稳定解释和执行。

### 4.4 NodeRuntime：树与执行器的适配层

`NodeRuntime` 定义在 [runtime.py](/home/doujzc/codes/Demo/orchestrator/core/runtime.py)。

它负责将“树上的叶子节点”映射到“可实际调用的 handler”。

这一层的必要性在于：

- `CIDTree` 只知道某个 leaf 对应哪个 `worker_id`
- `NodeRuntime` 才知道这个 `worker_id` 具体如何执行

因此，NodeRuntime 是从“能力表示”到“执行行为”的桥梁。

### 4.5 RoutingEngine：生成式分发的核心决策器

`RoutingEngine` 定义在 [router.py](/home/doujzc/codes/Demo/orchestrator/core/router.py)。

它是整个在线系统的核心，负责：

- 管理会话上下文
- 构造 system / user messages
- 发起 LLM 调用
- 解析模型输出
- 驱动节点执行
- 记录执行结果
- 决定是否继续下一轮路由

与传统“单轮问答”不同，RoutingEngine 工作在一个闭环中：

```text
理解输入 -> 选择节点 -> 执行节点 -> 写回结果 -> 再次决策
```

### 4.6 基本路由机制

在最基础的工作模式下，一次请求大致会经历以下步骤：

1. 用户发送自然语言请求
2. RoutingEngine 构造 prompt
3. LLM 生成下一跳节点
4. 系统将输出解析为目标 CID
5. 若命中 branch，则继续下探
6. 若命中 leaf，则调用对应 worker
7. worker 返回结果后写回上下文
8. 系统判断是否继续路由或直接交付用户

这一机制之所以称为“生成式分发”，是因为节点选择不是基于静态 if-else 规则，而是由模型在树结构约束下动态生成。

### 4.7 Prompt 组织原则

当前 prompt 模板位于 `orchestrator/resources/prompts/` 目录下，其中包括：

- `routing_system.md`
- `routing_speculative_draft_system_leaf_multicid.md`
- `routing_speculative_draft_system_leaf_ids.md`

当前实现中，prompt 组织遵循清晰分工：

- `system message`
  - 提供树结构、节点规则、路由协议
- `user message`
  - 仅保留用户输入，格式为 `From User: ...`

这种设计体现了一个重要原则：  
结构信息应尽可能稳定，用户输入应尽可能简洁。这样既有利于提高路由稳定性，也更适合后续使用 trie 约束解码和前缀缓存。

### 4.8 多步执行闭环

本系统并不把 worker 调用视为终点，而是将其看作下一轮路由的输入。

因此，一个典型任务可能表现为：

```text
用户请求
-> 选择第一个 worker
-> 获得中间结果
-> 选择第二个 worker
-> 汇总或转换结果
-> 交付用户
```

这使得系统天然适合处理：

- 多阶段任务
- 依赖前一步结果的任务
- 需要中间展示和最终交付分离的任务

### 4.9 投机式路由与约束解码

在基础路由之外，当前系统还支持更高阶的运行模式，包括：

- `draft + validator` 投机式路由
- `top-k` 候选生成
- `multi_cid` 与 `n_samples` 两类草稿模式
- vLLM `trie decoding`
- embedding 检索补位

这些增强机制的共同目标是：

- 提升速度
- 提升稳定性
- 提升候选结果的可控性

其中，trie decoding 的意义尤其明确：  
当候选集合已知时，系统可以限制模型只输出合法节点，从而把“开放式文本生成”转化为“受限空间内的生成式检索”。

### 4.10 生成式分发部分的价值

相较于纯规则路由，当前框架具备更好的泛化能力；相较于把所有 skill 平铺给模型，它又拥有更强的结构化约束与可扩展性。

其核心价值体现在：

- 让复杂能力空间变得可路由
- 让多步任务可以在统一框架内推进
- 让模型决策行为具备更强的结构边界
- 为草稿路由、约束解码与评测对比提供统一接口

---

## 5. 端到端工作流

从系统角度，一个完整的端到端流程如下：

### 阶段一：离线构建

```text
skills 目录
-> SkillScanner 提取技能元数据
-> TreeBuilder 分组与分类
-> 后处理修正
-> 输出 orchestrator preset
```

### 阶段二：在线加载

```text
preset
-> Orchestrator 加载
-> 构造成 CIDTree
-> NodeRuntime 注册 worker
-> RoutingEngine 完成初始化
```

### 阶段三：在线决策与执行

```text
用户请求
-> 生成式路由
-> 命中 branch 或 leaf
-> 调用 worker
-> 结果回流到上下文
-> 继续路由或结束交付
```

这个流程说明了一件重要事实：  
系统的价值并不只在“选对一个 worker”，而在于持续维护一个可推进的执行过程。

### 5.1 时序图

下面的时序图展示了一次典型请求从进入系统到返回用户的过程。它描述的是主干路径：先加载树，再由路由引擎调用模型选择节点，必要时触发 worker，最后把结果回流到 orchestrator。

```mermaid
sequenceDiagram
    autonumber
    participant User as 用户
    participant Orch as Orchestrator
    participant Tree as CIDTree
    participant Engine as RoutingEngine
    participant LLM as LLM / Draft
    participant Runtime as NodeRuntime
    participant Worker as Worker / Built-in Node

    Note over Orch,Tree: 系统启动阶段
    Orch->>Tree: 加载 preset
    Tree-->>Orch: 可查询的能力树

    Note over User,Worker: 单次请求执行阶段
    User->>Orch: 自然语言请求
    Orch->>Engine: 追加消息并启动本轮路由
    Engine->>Tree: 序列化当前可见树结构
    Tree-->>Engine: subtree / tree_sketch
    Engine->>LLM: 发送 system + user messages
    LLM-->>Engine: 生成下一跳节点
    Engine->>Tree: 解析并校验节点

    alt 命中 branch
        Tree-->>Engine: 返回子树信息
        Engine->>LLM: 继续下一轮路由
        LLM-->>Engine: 新的目标节点
    else 命中 leaf / system node
        Engine->>Runtime: 分发到目标节点
        Runtime->>Worker: 调用 handler
        Worker-->>Runtime: 执行结果
        Runtime-->>Engine: 节点输出
    end

    Engine->>Orch: 回传本轮结果与状态
    alt 任务已完成
        Orch-->>User: 最终结果
    else 任务未完成
        Orch->>Engine: 发起下一轮路由
    end
```

---

## 6. 设计原则总结

从当前代码框架可以归纳出以下几条核心设计原则。

### 6.1 离线组织，在线推理

能力结构在离线阶段构建，运行时只负责使用和推理，从而避免把大规模分类问题压到每一次在线请求中。

### 6.2 结构优先于平铺

通过树结构组织技能集合，可以显著降低模型一次性面对的候选空间规模，提高路由可解释性。

### 6.3 生成式决策，但带边界

系统采用大模型做生成式选择，但通过 `CIDTree`、prompt 结构和 trie decoding 等手段，为生成结果施加边界约束。

### 6.4 执行结果是新上下文

worker 的输出不是终点，而是下一轮调度输入的一部分。这使系统天然支持多步任务与链式执行。

### 6.5 局部修复优于整体推翻

无论是树构建阶段的后处理，还是运行时的纠偏逻辑，系统都更偏向局部修复，而非对整体结构进行高频重建。

---

## 7. 对新读者的理解建议

如果你是第一次阅读这个项目，建议先建立如下心智模型：

- `tree_builder` 负责“定义能力空间”
- `orchestrator` 负责“在能力空间中做决策”
- `CIDTree` 是两者之间的结构接口
- `RoutingEngine` 是在线路由闭环的核心

只要先理解这四点，再阅读具体实现时就不会被细节淹没。

推荐阅读顺序如下：

1. [run_tree_builder.py](/home/doujzc/codes/Demo/run_tree_builder.py)
2. [builder/tree_builder/skill_scanner.py](/home/doujzc/codes/Demo/builder/tree_builder/skill_scanner.py)
3. [builder/tree_builder/builder.py](/home/doujzc/codes/Demo/builder/tree_builder/builder.py)
4. [orchestrator/orchestrator.py](/home/doujzc/codes/Demo/orchestrator/orchestrator.py)
5. [orchestrator/core/runtime.py](/home/doujzc/codes/Demo/orchestrator/core/runtime.py)
6. [orchestrator/core/router.py](/home/doujzc/codes/Demo/orchestrator/core/router.py)

---

## 8. 结语

本项目并非简单的 prompt 路由器，也不是纯粹的静态技能目录，而是一套“以能力树为中间表示、以生成式分发为运行机制”的 Agent 基础设施。

它的核心创新点不在于单一算法，而在于架构分层：

- 用树构建解决能力组织问题
- 用生成式分发解决运行时决策问题

这种分层方式使系统具备了更好的扩展性、可解释性和工程可维护性，也为后续继续引入检索增强、模型蒸馏、离线评测和在线优化提供了清晰的演进路径。
