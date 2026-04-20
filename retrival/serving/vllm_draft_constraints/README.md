# vLLM Draft Constrained Decoding

这套 processor 现在与 `MVP2 / MVP3` 的训练 rollout 约束保持一致：

- 向模型暴露的是 `PascalCase` 的叶子 worker id
- 输出必须是 `top_k` 行
- 每行一个合法 leaf id
- 同一个 completion 内不允许重复
- 只有在第 `top_k` 个 id 输出完成后才允许 `eos`

换句话说，这里实现的是训练阶段 `TopKPrefixConstraint` 的 serving 版本，而不是旧的 `CID trie` 版本。

## 1) 启动 vLLM

```bash
cd /home/doujzc/codes/Demo
export PYTHONPATH=/home/doujzc/codes/Demo:$PYTHONPATH

vllm serve <draft-model> \
  --port 8001 \
  --logits-processors serving.vllm_draft_constraints:WrappedCIDTrieProcessor
```

## 2) 配置 leaf id 来源

processor 默认从 [`config.py`](/home/doujzc/codes/Demo/config.py) 读取叶子 worker id。优先级如下：

1. `DRAFT_LEAF_ID_JSON`
2. `DRAFT_LEAF_ID_PATH`
3. `DRAFT_LEAF_ID_PRESET_PATH`

推荐直接使用 preset：

```python
DRAFT_LEAF_ID_PRESET_PATH = TREE_BUILDER_PRESET_PATH
```

这样 serving 与 orchestrator / training 使用的是同一份树。

## 3) 请求体参数

请求时在 `extra_body.vllm_xargs` 中传：

- `constraint_type=leaf_id_multicid_trie`
- `top_k=<目标输出长度>`
- `leaf_ids_json="[...]"`
  这项可选；不传时 processor 会从 `config.py` 读取
- `excluded_leaf_ids_json="[...]"`
  这项可选；用于全局排除某些 id
- `allow_user_nodes=true|false`
- `max_candidates=512`

其中，`top_k` 是这套对齐配置的关键参数。没有它时，serving 端无法严格复现 `MVP2 / MVP3` 的“固定长度 top-k 列表”约束。

## 4) 与 MVP2 / MVP3 完全对齐的最小调试请求

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "your-draft-model",
    "messages": [
      {"role": "system", "content": "你的 retriever system prompt"},
      {"role": "user", "content": "From User: 帮我查一下明天北京天气并给出出行建议"}
    ],
    "stream": false,
    "n": 1,
    "max_tokens": 96,
    "thinking": {"type": "disabled"},
    "vllm_xargs": {
      "constraint_type": "leaf_id_multicid_trie",
      "constraint_version": "debug-v1",
      "top_k": 4,
      "excluded_leaf_ids_json": "[]",
      "allow_user_nodes": false,
      "max_candidates": 512
    }
  }'
```

预期返回形式类似：

```text
WeatherLookup
RoutePlanning
CalendarCheck
IndoorFallback
```

这里应该是一个 completion，内部包含 `top_k` 行，而不是 `n=top_k` 个单独 completion。

## 5) 关键对齐点

如果你想验证 serving 是否真的与训练对齐，检查这几件事：

- `constraint_type` 使用的是 `leaf_id_multicid_trie`
- 请求里显式包含 `top_k`
- `n=1`
- 不传 `stop=["\n"]`
- prompt 要求输出的是一组 top-k leaf ids，而不是“单个最优 worker”

如果你在推理时仍然使用：

- `n=top_k`
- 或 `stop=["\n"]`
- 或 prompt 只要求一个最佳 worker

那么即使模型是用 `MVP3` 训练出来的，也会重新退化成“只输出一个 id”的行为。
