# 代码结构

```text
system_agents/orchestrator/
├── __init__.py                     # 包入口；对外导出 Orchestrator、Config、Response、Status、create_orchestrator
├── orchestrator.py                 # 对外门面与公开类型定义；负责装配 CIDTree、NodeRuntime、RoutingEngine
├── README.md                       # 当前模块的结构说明文档
│
├── cid_tree/
│   ├── __init__.py                 # cid_tree 包入口；导出 CIDTree 和基础类型
│   ├── cid_tree.py                 # CID 树核心实现；负责 YAML 构建、路径解析、节点查询、树序列化与路径校验
│   └── models.py                   # CID 树基础数据类型；定义 CID、NodeSpec、NodeType
│
├── core/
│   ├── __init__.py                 # core 包入口；导出 RoutingEngine 与 NodeRuntime
│   ├── router.py                   # 编排核心；维护会话、构造 routing prompt、调用 LLM、执行单轮路由循环
│   └── runtime.py                  # 执行核心；管理 worker 映射并负责 branch / builtin / worker dispatch
│
├── builtin_nodes/
│   ├── __init__.py                 # builtin_nodes 包入口；导出内建节点安装入口
│   ├── bootstrap.py                # 内建节点安装器；把 Guard、TaskAssistant、User 子树注册进树和运行时
│   ├── guard.py                    # Guard 内建节点实现；用于格式错误、非法路径等场景下的纠偏
│   └── task_assistant.py           # TaskAssistant 内建节点实现；用于计划、进度与完成态辅助
│
├── llm/
│   ├── __init__.py                 # llm 包入口；导出当前 LLM 层公开对象
│   ├── client.py                   # LLM 调用封装；负责普通/流式调用和日志、提早停止控制接入
│   ├── early_stop.py               # 流式提前终止控制；封装何时 stop / close 流式请求
│   └── prompt_loader.py            # prompt 资源加载器；从 resources/prompts 读取模板
│
├── utils/
│   ├── __init__.py                 # utils 包入口
│   └── plan.py                     # 计划相关工具；处理计划文本解析与状态辅助
│
└── resources/
    └── prompts/
        ├── routing_system.md                           # router 模式 system prompt；定义 To <CID>: <Message> 协议与路由约束
        ├── routing_speculative_draft_system_leaf_ids.md      # retriever top-1 prompt；要求模型输出单个 leaf worker id
        └── routing_speculative_draft_system_leaf_multicid.md # retriever top-k prompt；要求模型输出多个 leaf worker id


```

- `Orchestrator`
  - 作为唯一对外门面，外部只需要和它交互，不需要直接操作内部模块。
- `CIDTree`
  - 负责定义“世界里有哪些节点、节点之间怎么组织、哪些路径合法”。
  - 处理树和节点语义，不负责实际执行。
- `RoutingEngine`
  - 负责根据上下文决定“下一步该走到哪个节点”。
  - 它持有会话状态、调用模型、解析模型输出，并驱动单轮编排过程。
- `NodeRuntime`
  - 负责把已经选中的节点落到实际执行。
  - 它不负责决策，只负责根据 `worker_id` 找到 handler，或者对 branch / builtin node 做调度。
- `builtin_nodes/`
  - 提供框架自带能力，例如纠错、计划辅助、用户交付节点。
  - 这些能力通过 `bootstrap.py` 安装进 `CIDTree` 和 `NodeRuntime`。
- `llm/`
  - 负责模型调用和 prompt 资源访问，把 LLM SDK、流式控制、prompt 加载等细节从编排层隔离出去。
