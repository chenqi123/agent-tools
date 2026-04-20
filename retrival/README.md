# Demo

## Quick Start

- 构建：
`python3 demo/build_index.py --skills-dir data/skills --output-dir data/index`
- 检索：
`python -m demo.web_demo`

这个仓库当前包含三块主要内容：

- `orchestrator/`：路由与执行
- `builder/tree_builder/`：基于技能目录构建能力树，并直接输出 `orchestrator` 可读取的 preset
- `training/`：训练数据与训练相关脚本

## 运行 Tree Builder

### 输入目录

`tree_builder` 默认从下面的目录扫描技能：

- [`builder/tree_builder/demo/skills`](/home/doujzc/codes/Demo/builder/tree_builder/demo/skills)

每个技能目录下应至少包含一个 `SKILL.md`。

### 输出文件

构建完成后，默认输出到：

- [`builder/tree_builder/demo/output/orchestrator_preset.yaml`](/home/doujzc/codes/Demo/builder/tree_builder/demo/output/orchestrator_preset.yaml)

这个文件就是 `orchestrator` 可以直接读取的 preset。

如果开启 HTML 输出，还会在同目录生成一个 `.html` 文件用于可视化查看树结构。

构建时每次实际发给 LLM 的请求会记录到：

- [`builder/tree_builder/demo/output/llm_call_audit.jsonl`](/home/doujzc/codes/Demo/builder/tree_builder/demo/output/llm_call_audit.jsonl)

### 依赖

至少需要这些 Python 包：

```bash
pip install openai pyyaml
```

可选但推荐：

```bash
pip install rich
```

### 模型配置

`tree_builder` 当前复用根目录 [`config.py`](/home/doujzc/codes/Demo/config.py) 里的共享模型配置，主要是：

- `BASE_URL`
- `API_KEY`
- `ROUTER_MODEL`

直接修改 [`config.py`](/home/doujzc/codes/Demo/config.py) 即可，例如：

```python
BASE_URL = "https://your-openai-compatible-endpoint/v1"
API_KEY = "your-api-key"
ROUTER_MODEL = "your-model-name"
```

### 执行命令

在仓库根目录执行：

```bash
python - <<'PY'
from builder.tree_builder import build_tree

build_tree(
    skills_dir="builder/tree_builder/demo/skills",
    output_path="builder/tree_builder/demo/output/orchestrator_preset.yaml",
    verbose=True,
    show_tree=True,
)
PY
```

### 说明

- `build_tree(...)` 会扫描技能目录，调用 LLM 构建能力树，并直接写出 `orchestrator` preset
- `show_tree=True` 时，会在终端打印树
- 如果你不想打印树，可以改成 `show_tree=False`

最小调用形式：

```bash
python - <<'PY'
from builder.tree_builder import build_tree
build_tree(show_tree=False)
PY
```

这种写法会使用默认配置：

- 输入：[`builder/tree_builder/demo/skills`](/home/doujzc/codes/Demo/builder/tree_builder/demo/skills)
- 输出：[`builder/tree_builder/demo/output/orchestrator_preset.yaml`](/home/doujzc/codes/Demo/builder/tree_builder/demo/output/orchestrator_preset.yaml)

## 开启 Draft Trie / Beam Top-K 检索

当前仓库里 `draft` 侧有两种 top-k 工作模式。现在统一通过 [`config.py`](/home/doujzc/codes/Demo/config.py) 配置，不再依赖环境变量：

- `multi_cid`
  - 旧逻辑。
  - drafter 使用 [`routing_speculative_draft_system_leaf_multicid.md`](/home/doujzc/codes/Demo/orchestrator/resources/prompts/routing_speculative_draft_system_leaf_multicid.md)
  - 模型单次输出多行结果。
  - 约束处理器使用旧的 CID trie 插件：`serving.vllm_draft_constraints:WrappedCIDTrieProcessor`
  - 这种模式下，draft vLLM 服务会从 [`config.py`](/home/doujzc/codes/Demo/config.py) 里的 `DRAFT_CID_CATALOG_PATH` 或 `DRAFT_CID_CATALOG_PRESET_PATH` 读取 CID catalog
- `n_samples`
  - 新逻辑。
  - drafter 使用新的 leaf-id prompt：[`routing_speculative_draft_system_leaf_ids.md`](/home/doujzc/codes/Demo/orchestrator/resources/prompts/routing_speculative_draft_system_leaf_ids.md)
  - 暴露给 LLM 的候选统一是 `camelCase`，例如 `data-processing -> dataProcessing`
  - draft 请求会带上 `leaf_id_token_trie` 约束；当 `top_k > 1` 且 `drafter_only=True` 时，还会打开 vLLM `beam search`
  - 这种模式下，不需要 `draft_leaf_cids.json`；draft vLLM 会在启动时从 [`config.py`](/home/doujzc/codes/Demo/config.py) 的 `DRAFT_LEAF_ID_PRESET_PATH` 读取 preset，并固化全量 leafId

下面先把两种模式共同的前置步骤说清楚，再重点说明新的 `n_samples` 模式。

### 0) 先确认你实际在用哪份 preset

这一步很重要，因为 draft 的可选节点集合来自当前 orchestrator 载入的 preset。

- `python -m demo.demo`
  - 默认使用 [`config.py`](/home/doujzc/codes/Demo/config.py#L79) 里的 `DEFAULT_NODES_YAML`
  - 当前默认值是 [`demo/assets/nodes.yaml`](/home/doujzc/codes/Demo/demo/assets/nodes.yaml)
- `python -m demo.web_demo`
  - 可以切 `default` / `ad` / `tree_builder`
  - `tree_builder` 对应 [`builder/tree_builder/demo/output/orchestrator_preset.yaml`](/home/doujzc/codes/Demo/builder/tree_builder/demo/output/orchestrator_preset.yaml)

建议你先决定要跑哪份 preset，然后保证：

- orchestrator 读的是这份 preset
- 如果你使用旧的 `multi_cid` 模式，draft vLLM 的 `draft_leaf_cids.json` 也必须从同一份 preset 生成

### 1) 先确认 `config.py`

当前这些项直接写在 [`config.py`](/home/doujzc/codes/Demo/config.py) 里：

```python
DRAFTER_ONLY = True
DRAFT_TOP_K = 4
DRAFT_TOP_K_BATCH_SIZE = 2
DRAFT_LEAF_CID_ONLY = True
```

推荐保持为：

- `DRAFTER_ONLY = True`
  - 这样会直接把 `draft_candidates` 当作 top-k 检索结果返回
- `DRAFT_TOP_K = k`
  - 这里的 `k` 就是你想要的 top-k 数量
- `DRAFT_TOP_K_BATCH_SIZE = x`
  - `n_samples` 迭代式检索时，每一轮最多取 `x` 个候选，再排除已选 leaf 继续补齐
- `DRAFT_LEAF_CID_ONLY = True`
  - `n_samples` 新逻辑要求 drafter 只输出叶子标识

`DRAFT_TOP_K_DRAFTER_COUNT` 的语义：

- 不设置：默认等于 `DRAFT_TOP_K`
  - 这表示 top-k 全部来自 drafter
- 设置为 `x`，且 `0 < x < k`
  - 前 `x` 个来自 drafter，后 `k-x` 个由 embedding 结果补齐
- 设置为 `0`
  - 纯 embedding，完全跳过 drafter
  - 这时下面的 trie/beam drafter 检索不会生效

如果你要使用本文这套 `n_samples + trie + beam` drafter top-k 检索，建议：

```python
DRAFT_TOP_K_DRAFTER_COUNT = 4
```

或者干脆不设，让它默认等于 `DRAFT_TOP_K`。

### 2) 如果你要使用旧 `multi_cid`，先准备 `draft_leaf_cids.json`

这一小节只对 `multi_cid` 有用。

`draft_leaf_cids.json` 的来源不是仓库里固定附带的文件，而是你当前这份 preset 中的所有可选 leaf / system CID。因为旧的 `WrappedCIDTrieProcessor` 运行在 draft vLLM 服务里，它看不到 orchestrator 进程内存中的 `CIDTree`，所以必须额外给它一份静态 catalog。

下面给一个可直接执行的生成命令。示例里使用 tree_builder 产出的 preset，并把结果写到 [`builder/tree_builder/demo/output/draft_leaf_cids.json`](/home/doujzc/codes/Demo/builder/tree_builder/demo/output/draft_leaf_cids.json)：

```bash
cd /home/doujzc/codes/Demo

python - <<'PY'
import json
from pathlib import Path

import yaml

preset_path = Path("/home/doujzc/codes/Demo/builder/tree_builder/demo/output/orchestrator_preset.yaml")
output_path = Path("/home/doujzc/codes/Demo/builder/tree_builder/demo/output/draft_leaf_cids.json")

payload = yaml.safe_load(preset_path.read_text(encoding="utf-8")) or {}
nodes = payload.get("nodes", []) if isinstance(payload, dict) else []

cids = []
for node in nodes:
    if not isinstance(node, dict):
        continue
    cid = str(node.get("cid", "")).strip()
    node_type = str(node.get("type", "")).strip().lower()
    if node_type not in {"leaf", "system"}:
        continue
    if not cid or cid == "Guard":
        continue
    cids.append(cid)

output_path.write_text(
    json.dumps(sorted(set(cids)), ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"wrote {output_path} with {len(set(cids))} CIDs")
PY
```

如果你跑的是默认 demo preset，可以把 `preset_path` 改成：

- [`demo/assets/nodes.yaml`](/home/doujzc/codes/Demo/demo/assets/nodes.yaml)

生成完后，确认 [`config.py`](/home/doujzc/codes/Demo/config.py) 里这项指向同一个文件：

```python
DRAFT_CID_CATALOG_PATH = TREE_BUILDER_OUTPUT_ROOT / "draft_leaf_cids.json"
```

补充说明：

- 旧 `multi_cid` 插件会优先读取 `DRAFT_CID_CATALOG_PATH`
- 如果这个文件不存在，它会回退到 `DRAFT_CID_CATALOG_PRESET_PATH`，直接从 preset 推导 leaf / system CID
- 如果你使用的是新的 `n_samples` 模式，这一步可以跳过

### 3) 编辑 `config.py`

把下面这些项改成你的实际值：

```python
# 共享 API / 模型
API_KEY = "你的 key"
BASE_URL = "http://127.0.0.1:8000/v1"
ROUTER_MODEL = "<router-model>"
DRAFT_ROUTER_MODEL = "<draft-model>"
VALIDATOR_ROUTER_MODEL = "<validator-model>"

# draft / validator endpoint
DRAFT_ROUTER_BASE_URL = "http://127.0.0.1:8001/v1"
VALIDATOR_ROUTER_BASE_URL = "http://127.0.0.1:8002/v1"

# draft trie constrained decoding
ENABLE_DRAFT_TRIE_CONSTRAINED_DECODING = True
DRAFT_TRIE_CONSTRAINT_SCOPE = "leaf"
DRAFT_TRIE_CONSTRAINT_ALLOW_USER_NODES = True
DRAFT_TRIE_CONSTRAINT_MAX_CANDIDATES = 512
DRAFT_TRIE_CONSTRAINT_FALLBACK_CID = "User.Chat"

# draft top-k 模式
DRAFT_TOP_K_MODE = "n_samples"
DRAFT_TOP_K_BATCH_SIZE = 2
DRAFT_TOP_K_DRAFTER_COUNT = 4
```

关键点：

- `DRAFT_TOP_K_MODE = "n_samples"`
  - 会让 drafter 使用新的 leaf-id prompt
- `ENABLE_DRAFT_TRIE_CONSTRAINED_DECODING = True`
  - 会让 orchestrator 给 draft 请求附带 trie 约束参数
- 如果你把 `DRAFT_TOP_K_DRAFTER_COUNT = 0`
  - 将切到纯 embedding，不再使用 drafter beam top-k

### 4) 启动 draft vLLM 服务

推荐让 draft 服务统一加载新的 draft trie logits processor。它同时兼容：

- `leaf_id_token_trie`：供 `n_samples` 使用
- `cid_trie_global_leaf`：供 `multi_cid` 使用

启动命令：

```bash
cd /home/doujzc/codes/Demo
export PYTHONPATH=/home/doujzc/codes/Demo:$PYTHONPATH

vllm serve <draft-model> \
  --port 8001 \
  --logits-processors orchestrator.vllm.leaf_id_logits_processor:LeafIdTrieLogitsProcessor
```

说明：

- 这一步只需要加在 `draft` 服务上
- `router` / `validator` 服务不需要加载这个 processor
- 该 processor 文件在：
  - [`orchestrator/vllm/leaf_id_logits_processor.py`](/home/doujzc/codes/Demo/orchestrator/vllm/leaf_id_logits_processor.py)
- 它内部会同时维护：
  - `camelCase leafId` 的 token trie
  - `cid_trie_global_leaf` 所需的 CID token trie

运行这个 draft 服务的环境至少要能导入：

- `vllm`
- `transformers`
- `torch`

`n_samples` 这条 processor 不再从每次请求里接收整份 `leaf_ids` 列表，而是会直接读取 [`config.py`](/home/doujzc/codes/Demo/config.py) 里的 [`DRAFT_LEAF_ID_PRESET_PATH`](/home/doujzc/codes/Demo/config.py) 对应 preset，并在服务启动时固化全量可选 leaf ids。这样可以避免某些 vLLM 版本对 `vllm_xargs` 中列表值的类型校验问题。

如果你仍然想沿用旧的独立 processor，`multi_cid` 也仍然可以启动成：

```bash
cd /home/doujzc/codes/Demo
export PYTHONPATH=/home/doujzc/codes/Demo:$PYTHONPATH

vllm serve <draft-model> \
  --port 8001 \
  --logits-processors serving.vllm_draft_constraints:WrappedCIDTrieProcessor
```

这里不需要再额外 `export DRAFT_CID_CATALOG_PATH`，旧插件会直接读取 [`config.py`](/home/doujzc/codes/Demo/config.py) 里的 `DRAFT_CID_CATALOG_PATH` / `DRAFT_CID_CATALOG_PRESET_PATH`。

使用如下请求体调试 vllm:

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "your-draft-model",
    "messages": [
      {"role": "system", "content": "你的 system prompt"},
      {"role": "user", "content": "帮我处理数据表"}
    ],
    "stream": false,
    "max_tokens": 48,
    "stop": ["\n"],
    "thinking": {"type": "disabled"},
    "vllm_xargs": {
      "constraint_type": "leaf_id_token_trie",
      "constraint_version": "debug-v1",
      "excluded_leaf_ids_json": "[]"
    }
  }'

```

如果你想验证“排除已选 leaf 后是否会变”，只改 `excluded_leaf_ids_json` 即可，例如：

```json
"vllm_xargs": {
  "constraint_type": "leaf_id_token_trie",
  "constraint_version": "debug-v1",
  "excluded_leaf_ids_json": "[\"dataProcessing\"]"
}
```

### 5) 启动 router / validator 服务

如果你是三路模型分开部署，router / validator 可以普通启动：

```bash
vllm serve <router-model> --port 8000
vllm serve <validator-model> --port 8002
```

如果你当前只跑 `drafter_only=True` 的检索场景，validator 实际不会参与，但保留这个 endpoint 配置也没问题。

### 6) 运行 demo

```bash
python -m demo.demo
```

或：

```bash
python -m demo.web_demo --port 8787
```

补充说明：

- `python -m demo.demo`
  - 会使用 [`config.py`](/home/doujzc/codes/Demo/config.py#L79) 当前配置的默认 preset
- `python -m demo.web_demo --port 8787`
  - 页面里可以直接切换 `tree_builder` preset，更适合验证大规模 skill 集合

### 7) 这个模式下实际会发生什么

当以下条件同时满足时：

- `DRAFTER_ONLY = True`
- `DRAFT_TOP_K > 1`
- `DRAFT_LEAF_CID_ONLY = True`
- `DRAFT_TOP_K_MODE = "n_samples"`
- `ENABLE_DRAFT_TRIE_CONSTRAINED_DECODING = True`
- `DRAFT_TOP_K_DRAFTER_COUNT > 0`

orchestrator 会走新的 beam top-k 检索链路：

1. drafter system prompt 切到 [`routing_speculative_draft_system_leaf_ids.md`](/home/doujzc/codes/Demo/orchestrator/resources/prompts/routing_speculative_draft_system_leaf_ids.md)
2. 暴露给 LLM 的候选目录来自 [`NodeRuntime.list_draft_leaf_choices()`](/home/doujzc/codes/Demo/orchestrator/core/runtime.py#L79)
3. 所有 leafId 都是由 `worker_id` 转成 `camelCase`
4. draft 请求会附带：
   - `extra_body.vllm_xargs.constraint_type=leaf_id_token_trie`
   - `extra_body.vllm_xargs.excluded_leaf_ids_json="[...]"`
5. 并额外附带 beam 参数：
   - `use_beam_search=true`
   - `temperature=0.0`
   - `length_penalty=1.0`
6. vLLM 输出的每个 beam 都应该是一个 `camelCase leafId`
7. orchestrator 会把它解析回真实 CID，并填入 `draft_candidates`

返回结果里你会看到：

- `raw_output`
  - drafter 原始输出，通常是 `camelCase leafId`
- `resolved_cid`
  - 解析后的真实 CID
- `rank`
  - 排名
- `selected`
  - 第一名为 `true`

### 8) 如何确认新功能真的生效

最容易确认的几种方法：

- 看 draft prompt
  - 应该出现 `Available Leaf IDs:`，而不是 `Node Name Hierarchy:`
- 看 draft 候选
  - `raw_output` 应该更像 `dataProcessing`、`playwrightLocal`
- 看 draft 请求体
  - 应该包含 `constraint_type=leaf_id_token_trie`
  - 在 top-k 场景下还应包含 `use_beam_search=true`

如果你跑的是旧 `multi_cid`：

- draft 请求体里应看到 `constraint_type=cid_trie_global_leaf`
- draft vLLM 实际读取的 CID catalog 应与 [`config.py`](/home/doujzc/codes/Demo/config.py) 里 `DRAFT_CID_CATALOG_PATH` / `DRAFT_CID_CATALOG_PRESET_PATH` 一致

### 9) 常见问题

`Q: 为什么我设置了 n_samples，但还是没走 beam top-k？`

常见原因：

- `DRAFTER_ONLY` 不是 `True`
- `DRAFT_TOP_K <= 1`
- `ENABLE_DRAFT_TRIE_CONSTRAINED_DECODING` 没开
- `DRAFT_TOP_K_DRAFTER_COUNT = 0`
  - 这会直接切到纯 embedding

`Q: 为什么启动时会报 duplicate draft leaf id？`

因为新模式暴露给 LLM 的 leafId 使用 `camelCase`。如果两个不同叶子在转成 `camelCase` 后撞名，运行时会直接报错，避免把错误候选暴露给 LLM。

`Q: multi_cid 会不会被这次改动影响？`

不会。`multi_cid` 仍然走旧 prompt 和旧 trie 逻辑。

如果你要切回旧模式：

```python
DRAFT_TOP_K_MODE = "multi_cid"
```

同时：

1. 确保已经生成 `draft_leaf_cids.json`
2. 确认 [`config.py`](/home/doujzc/codes/Demo/config.py) 里的 `DRAFT_CID_CATALOG_PATH` 或 `DRAFT_CID_CATALOG_PRESET_PATH` 指向正确的候选集
3. draft vLLM 改回旧 processor

旧 processor 的说明在：

- [`serving/vllm_draft_constraints/README.md`](/home/doujzc/codes/Demo/serving/vllm_draft_constraints/README.md)

## Batch Recall 与 SFT 导出

`batch_topk_recall` 现在除了评测 `recall@k`，还会顺手把一份 drafter SFT 数据集落盘，默认输出到：

- [`training/output/batch_topk_recall`](/home/doujzc/codes/Demo/training/output/batch_topk_recall)

### 用法

最常见的调用方式：

```bash
python -m demo.batch_topk_recall \
  --input /path/to/dataset.json
```

运行完成后会同时产出两类结果：

- 评测报告：
  - [`orchestrator/output/batch_topk_recall_report.json`](/home/doujzc/codes/Demo/orchestrator/output/batch_topk_recall_report.json)
- SFT 数据：
  - [`training/output/batch_topk_recall/draft_all.jsonl`](/home/doujzc/codes/Demo/training/output/batch_topk_recall/draft_all.jsonl)
  - [`training/output/batch_topk_recall/draft_train.jsonl`](/home/doujzc/codes/Demo/training/output/batch_topk_recall/draft_train.jsonl)
  - [`training/output/batch_topk_recall/draft_val.jsonl`](/home/doujzc/codes/Demo/training/output/batch_topk_recall/draft_val.jsonl)
  - [`training/output/batch_topk_recall/draft_train.sft.jsonl`](/home/doujzc/codes/Demo/training/output/batch_topk_recall/draft_train.sft.jsonl)
  - [`training/output/batch_topk_recall/draft_val.sft.jsonl`](/home/doujzc/codes/Demo/training/output/batch_topk_recall/draft_val.sft.jsonl)
  - [`training/output/batch_topk_recall/draft_stats.json`](/home/doujzc/codes/Demo/training/output/batch_topk_recall/draft_stats.json)
  - [`training/output/batch_topk_recall/draft_system_prompt.txt`](/home/doujzc/codes/Demo/training/output/batch_topk_recall/draft_system_prompt.txt)

### 导出规则

- SFT prompt 复用了当前运行时的真实 drafter system prompt
- user message 形状与当前线上 drafter 一致：
  - `From User: <query>`
- SFT 每条样本保存为标准 `messages`：
  - `system`
  - `user`
  - `assistant`
- assistant 消息内容是唯一的 gold CID
- 如果某条样本的 `target_cids` 不唯一，这条样本会被跳过，不进入 SFT 集合

### 常用参数

自定义 SFT 输出目录：

```bash
python -m demo.batch_topk_recall \
  --input /path/to/dataset.json \
  --sft-output-dir training/output/my_batch_sft
```

关闭 SFT 导出：

```bash
python -m demo.batch_topk_recall \
  --input /path/to/dataset.json \
  --sft-output-dir ""
```

自定义 train/val 划分：

```bash
python -m demo.batch_topk_recall \
  --input /path/to/dataset.json \
  --sft-train-ratio 0.95 \
  --sft-seed 23
```

### 后续训练

导出完成后，可以直接用现有训练入口检查数据：

```bash
python training/train_drafter.py \
  --train-file training/output/batch_topk_recall/draft_train.sft.jsonl \
  --val-file training/output/batch_topk_recall/draft_val.sft.jsonl \
  --dry-run
```


## Finder 索引构建（skills/plugins + OBS）

离线索引构建新增 `item_type` 与 OBS zip 输入支持：

```bash
# 本地目录（默认 skill）
python3 demo/build_index.py --skills-dir data/skills --output-dir data/index

# plugin 本地 zip
python3 demo/build_index.py   --item-type plugin   --item-path /path/to/plugin.zip   --output-dir data/index

# OBS zip（生产主路径）
MARKET_S3_ENDPOINT="https://your-obs-endpoint" MARKET_S3_ACCESS_KEY="xxx" MARKET_S3_SECRET_KEY="yyy" python3 demo/build_index.py   --item-type skill   --item-path 'obs://bucket/path/to/skill.zip'   --output-dir data/index
```

输出会按类型隔离：
- `data/index/skills`
- `data/index/plugins`

每个输入项（skills/plugins）都要求最终可解析到包含 `SKILL.md` 的目录。
