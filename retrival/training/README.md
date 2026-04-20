# training 训练说明

## 1. 目录目标

`training/` 目录用于训练 drafter 模型，使其直接完成“用户 query -> top-k 叶子 skill id 排序”的任务。

当前目标输出协议：

- 输入：
  - orchestrator 当前真实使用的 drafter `system prompt`
  - 一条 `user` 消息，格式固定为 `From User: <query>`
- 输出：
  - 多个叶子 skill id
  - 每行一个
  - 按相关性排序
  - 不输出解释、不输出编号、不输出其它文本

示例：

```text
PlaywrightLocal
WebArtifactsBuilder
WebappTesting
```

当前训练路线分成三阶段：

- `MVP1`：Top-k SFT
- `MVP2`：completion-level 的 judge-based RL
- `MVP3`：line / token-level reward assignment

---

## 2. 当前代码实现了什么

### 已实现

- 从 `batch_topk_recall` 的 report JSON 生成 top-k 训练数据
- 默认渲染**真实 drafter system prompt**
- Top-k SFT 训练入口
- 本地 rollout 的受约束生成
- 强模型 judge + 本地 cache
- completion-level reward
- line/token-level reward 对齐
- MVP2 / MVP3 训练入口
- 一组不连接 LLM、不加载真实模型的本地单测

### 仍然属于工程实验版的部分

- RL 主循环目前是串行实现，吞吐不高
- judge 仍依赖外部强模型 API
- 没有做分布式 rollout / 大规模并发
- `sample_topk_completions_with_openai()` 这条 rollout 路径还没有接上与本地完全一致的约束生成

也就是说：

- **MVP1 可以直接工程使用**
- **MVP2 / MVP3 可以做正式实验**
- 但目前还不是一个完整的大规模 RLHF 平台

---

## 3. 文件说明

主要文件如下：

- [build_topk_dataset.py](/home/doujzc/codes/Demo/training/build_topk_dataset.py)
  - 从 `batch_topk_recall` report 生成 SFT / RL prompt 数据
- [prompt_factory.py](/home/doujzc/codes/Demo/training/prompt_factory.py)
  - 根据 `config.py + preset` 生成当前真实 drafter `system prompt`
- [topk_data.py](/home/doujzc/codes/Demo/training/topk_data.py)
  - 数据结构、消息构造、JSONL 读写
- [train_drafter_sft.py](/home/doujzc/codes/Demo/training/train_drafter_sft.py)
  - MVP1 的训练入口
- [rollout_topk.py](/home/doujzc/codes/Demo/training/rollout_topk.py)
  - rollout 与受约束 top-k 生成
- [judge_topk.py](/home/doujzc/codes/Demo/training/judge_topk.py)
  - 强模型 judge、skill card 构造、cache
- [reward_topk.py](/home/doujzc/codes/Demo/training/reward_topk.py)
  - completion reward / line reward
- [token_credit.py](/home/doujzc/codes/Demo/training/token_credit.py)
  - 字符级到 token 级 reward 对齐
- [train_drafter_rl.py](/home/doujzc/codes/Demo/training/train_drafter_rl.py)
  - MVP2 / MVP3 训练入口

相关测试：

- [test_topk_dataset_builder.py](/home/doujzc/codes/Demo/tests/test_topk_dataset_builder.py)
- [test_rollout_topk.py](/home/doujzc/codes/Demo/tests/test_rollout_topk.py)
- [test_reward_topk.py](/home/doujzc/codes/Demo/tests/test_reward_topk.py)
- [test_token_credit.py](/home/doujzc/codes/Demo/tests/test_token_credit.py)
- [test_training_prompt_factory.py](/home/doujzc/codes/Demo/tests/test_training_prompt_factory.py)

---

## 4. 算法设计

### 4.1 总体思路

这套方案不是普通生成式微调，而是“结构化 top-k 检索训练”。

核心思想：

1. 先让模型学会输出合法的 leaf id 列表
2. 再让模型在多个候选 completion 之间，通过强模型 judge 的反馈学会更好的排序
3. 最后把 reward 从 completion 级细化到 line/token 级

可以理解成：

- `MVP1` 解决“会不会输出合法结果”
- `MVP2` 解决“整个列表排得好不好”
- `MVP3` 解决“奖励该分给哪一行、哪一段 token”

### 4.2 MVP1：Top-k SFT

MVP1 的目标：

- 学会 one-line-per-id 的输出格式
- 学会合法 PascalCase leaf id
- 学会把 gold target 放在更前的位置

训练样本格式：

```json
{
  "messages": [
    {"role": "system", "content": "<真实 drafter system prompt>"},
    {"role": "user", "content": "From User: <query>"},
    {"role": "assistant", "content": "SkillA\nSkillB\nSkillC"}
  ],
  "metadata": {...}
}
```

当前数据构造策略：

- 先把 `target_cids` 映射成 leaf id
- gold target 永远优先放在 completion 最前面
- 再用 `predicted_cids_top_k` 补齐
- 形成最多 `top_k` 行输出

对应实现：

- [build_topk_dataset.py](/home/doujzc/codes/Demo/training/build_topk_dataset.py)
- [train_drafter_sft.py](/home/doujzc/codes/Demo/training/train_drafter_sft.py)

### 4.3 MVP2：Completion-Level Judge-Based RL

#### 任务与约束

给定 query $x$，policy $\pi_\theta$ 生成长度为 $K$ 的 skill 列表  
$y = (y_1, \ldots, y_K)$，其中 $K = \texttt{top\_k}$。

当前实现采用硬约束输出空间：

- 每行必须是合法 leaf skill id
- 输出长度必须恰好为 `top_k`
- 列表中不允许重复 id

合法性信号通过奖励函数中的格式项与多样性项显式建模。

#### 组采样与统一 Judge

对同一 query，采样 $G$ 个 rollout：

$$
\mathcal{Y}(x) = \{y^{(1)}, \ldots, y^{(G)}\}
$$

将这 $G$ 个结果中的 skill 合并、去重、打乱，得到候选集合 $C_x$。Judge 对 $C_x$ 一次性评分，输出每个 skill 的分数 $s(c)\in[0,5]$ 与 reasoning。系统再将 $s(c)$ 反向映射到每个 rollout 的每一行。

#### Completion 奖励函数

对 rollout $y$ 的总奖励定义为：

$$
R(y)=
0.65\,R_{\text{dcg}}
+0.25\,R_{\text{fmt}}
+0.10\,R_{\text{div}}
-0.05\,R_{\text{miss}}.
$$

其中：

- $R_{\text{dcg}}$：基于 Judge 行级分数的归一化 DCG，取值范围为 $[0,1]$；
- $R_{\text{fmt}}$：格式奖励；仅当“恰好 top-k + 无重复 + 无非法行”时为 1，否则为 0；
- $R_{\text{div}}$：多样性奖励；短输出或重复时为 0；
- $R_{\text{miss}}$：Judge 判定漏掉更优 skill 时记惩罚 1。

#### Group-Normalized Advantage

在同一 query 的 rollout 组内，对 $\{R^{(g)}\}_{g=1}^{G}$ 做 z-score 归一化：

$$
A^{(g)}=\frac{R^{(g)}-\mu_R}{\sigma_R+\epsilon}.
$$
这与 GRPO 类方法的组内归一化一致，可降低不同 query 间 reward 尺度差异。

对应实现：

- rollout：[rollout_topk.py](/home/doujzc/codes/Demo/training/rollout_topk.py)
- judge：[judge_topk.py](/home/doujzc/codes/Demo/training/judge_topk.py)
- reward：[reward_topk.py](/home/doujzc/codes/Demo/training/reward_topk.py)
- RL 入口：[train_drafter_rl.py](/home/doujzc/codes/Demo/training/train_drafter_rl.py)

### 4.4 MVP3：Line / Token-Level Credit Assignment（细粒度奖励分配）

MVP2 的 completion-level reward 无法细分“哪一行贡献更大”。MVP3 在同一训练框架上引入 token 级 credit：

1. 为每行 $y_i$ 计算行级奖励 $r_i$（由相关性分数、rank 权重、命中 bonus 组成）；
2. 将 $r_i$ 投影到对应文本行的字符区间；
3. 基于 tokenizer offset mapping，将字符级奖励映射到 token 权重 $w_t$。

#### 每行奖励（实现细节）

设一个 rollout 的输出行为 $y_1,\dots,y_m$。在当前实现中，生成阶段通过受约束解码尽量保证输出只包含合法且不重复的 leaf skill id，并满足固定的 `top_k` 长度；解析器主要作为统一读取与安全兜底层，对异常输出进行识别与记录。下面记第 $i$ 行对应的 skill 为 $y_i$。

Judge 会给部分 skill 返回相关性分数 $s(y_i)\in[0,5]$。若某行 skill 不在 Judge 返回中，则默认分数为 0。

当前实现中第 $i$ 行奖励定义为：

$$
r_i =
\frac{1}{\log_2(i+1)}
\cdot
\frac{\max(0, s(y_i))}{5}.
$$

说明：

- 第一项 $\frac{1}{\log_2(i+1)}$ 是 rank 折扣，越靠前权重越大；
- 第二项是 Judge 分数归一化到 $[0,1]$；
- 当前版本不再使用 target-hit 额外 bonus（即不含 $R_{\text{hit}}$ 相关项）。

#### 从行奖励到 token 奖励

令 completion 文本的第 $i$ 行字符区间为 $\mathcal{C}_i$，则该区间内字符共享同一个行奖励 $r_i$。  
再利用 tokenizer 的 offset mapping，将字符区间映射到 token 区间，得到 token 权重 $w_t$：

- token 与某行字符区间有重叠，则继承该行奖励；
- token 不属于任何有效行，则权重为 0。

因此 $w_t$ 是由行级奖励分段常值投影得到的 token 级权重。

随后使用加权策略梯度项：

$$
\mathcal{L}_{\text{pg}}
=
-\frac{\sum_t w_t\log \pi_\theta(a_t \mid x, a_{<t})}{\sum_t |w_t|}.
$$

对应实现：

- 行级奖励：[reward_topk.py](/home/doujzc/codes/Demo/training/reward_topk.py)
- token 对齐：[token_credit.py](/home/doujzc/codes/Demo/training/token_credit.py)

### 4.5 Judge 设计

Judge 输入：

- 用户 query
- 一次 rollout 组内合并后的候选 skill 列表（去重、打乱）
- 每个候选 skill 的 `name: description`

Judge 输出 JSON（主 schema）：

- `skills: [{id, score, reasoning}, ...]`

Judge 设计原则：

- 先 reasoning，后评分（每个 skill 独立）
- 评分语义是“该 skill 是否能完成 query（end-to-end）”
- 严格结构化 JSON 解析
- 相同候选集合命中本地 cache

### 4.6 Reward 设计（实现对齐）

当前 reward 可分为三部分：

- 相关性排序质量：`dcg_component`
- 结构合规质量：`format_bonus` + `diversity_bonus`

其中结构合规已严格对齐线上协议：

- 长度必须等于 `top_k`
- 输出不允许重复
- 非法行直接判为不合格

这使 RL 训练目标与在线检索接口的输出约束一致，减少“训练时可行但线上不可用”的偏差。

### 4.7 为什么是 MVP1 -> MVP2 -> MVP3

先做 `MVP1` 是因为必须先收敛输出空间。

先做 `MVP2` 再做 `MVP3`，是因为：

- 先验证 judge reward 本身是否有效
- 再优化 reward 在 token 级别的分配

否则一开始就很难判断问题出在：

- rollout
- judge
- reward 公式
- token 对齐
- RL 更新逻辑

---

## 5. 环境部署

### 5.1 Python 版本

推荐：

- Python `3.10`
- Python `3.11`

不推荐：

- Python `3.13`

原因：

- `bitsandbytes`
- `vllm`
- 某些 `transformers` 扩展依赖

在 `3.10/3.11` 上更稳。

### 5.2 硬件建议

MVP1 最低可用：

- 1 张 GPU
- 24GB+ 显存

更舒适的配置：

- 1 张 48GB+ GPU
- 或 QLoRA + `bitsandbytes`

MVP2 / MVP3 额外需要：

- 本地训练 GPU
- 一个通过 OpenAI-compatible API 可访问的强模型作为 judge

### 5.3 创建虚拟环境

`conda` 示例：

```bash
cd /home/doujzc/codes/Demo
conda create -n demo-training python=3.11 -y
conda activate demo-training
```

`venv` 示例：

```bash
cd /home/doujzc/codes/Demo
python3.11 -m venv .venv-training
source .venv-training/bin/activate
```

### 5.4 安装依赖

先安装 MVP1 依赖：

```bash
pip install -r training/requirements-mvp1.txt
```

再安装 MVP2 / MVP3 依赖：

```bash
pip install -r training/requirements-mvp23.txt
```

当前依赖拆分如下：

- `requirements-mvp1.txt`
  - `PyYAML`
  - `torch`
  - `transformers`
  - `datasets`
  - `accelerate`
  - `peft`
  - `trl`
  - `bitsandbytes`
  - `sentencepiece`
- `requirements-mvp23.txt`
  - `accelerate`
  - `openai`
  - `orjson`
  - `tenacity`
  - `numpy`
  - `wandb`
  - `vllm`

### 5.5 多卡支持说明

当前多卡支持分成两类：

- `MVP1`
  - 直接复用 `transformers + trl + accelerate` 的标准多卡能力
  - 推荐使用 `accelerate launch` 或 `torchrun`
- `MVP2 / MVP3`
  - 当前已经接入 `accelerate` 的数据并行
  - 每个 rank 会处理自己分片后的 prompt 子集
  - `policy model / reference model / optimizer` 由 `accelerate` 统一准备
  - rollout 日志会按 rank 分文件写出，例如 `rl_rollout_log.rank0.jsonl`

需要注意：

- 这不是分布式 rollout 服务，也不是完整的 FSDP / DeepSpeed 方案
- 当前是最小侵入的 data parallel 版本，优先解决“能直接用框架完成多卡训练”
- judge API 仍然会由每个 rank 独立调用，所以多卡时外部 judge 的 QPS / 并发限制要提前确认

### 5.6 验证环境

基础验证：

```bash
python - <<'PY'
import yaml
import torch
import transformers
import peft
import trl
print("training env ok")
PY
```

如果要跑 RL，再验证：

```bash
python - <<'PY'
import openai
import numpy
print("rl extras ok")
PY
```

也可以直接运行仓库内置自检脚本：

```bash
cd /home/doujzc/codes/Demo
python training/check_env.py
```

它会输出：

- Python 版本是否推荐
- `torch / transformers / peft / trl / vllm / bitsandbytes` 是否安装
- CUDA 是否可用
- 当前 `trl.SFTTrainer` 支持的是 `tokenizer` 还是 `processing_class`

---

## 6. 训练前需要确认的配置

本仓库统一使用 [config.py](/home/doujzc/codes/Demo/config.py) 作为配置入口。

至少确认这些字段：

- `TREE_BUILDER_PRESET_PATH`
- `DRAFT_TOP_K_MODE`
- `DRAFT_LEAF_CID_ONLY`
- `DRAFTER_ONLY`
- `DISCLOSURE_DEPTH`
- `ROUTER_MODEL`
- `BASE_URL`
- `API_KEY`

特别说明：

- `build_topk_dataset.py` 默认不会使用空 `system prompt`
- 如果不传 `--system-prompt-file`，它会根据当前 `config.py + preset` 生成**真实默认 drafter system prompt**

---

## 7. 数据格式与产物

### 7.1 SFT 样本

```json
{
  "messages": [
    {"role": "system", "content": "<真实 drafter system prompt>"},
    {"role": "user", "content": "From User: 我想做本地浏览器自动化并截图网页"},
    {"role": "assistant", "content": "PlaywrightLocal\nWebArtifactsBuilder\nWebappTesting"}
  ],
  "metadata": {
    "query_id": "playwright-local::1",
    "query_group": "playwright-local::1",
    "source": "batch_topk_recall",
    "skill_name": "playwright-local",
    "target_ids": ["PlaywrightLocal"]
  }
}
```

### 7.2 RL Prompt 样本

```json
{
  "messages": [
    {"role": "system", "content": "<真实 drafter system prompt>"},
    {"role": "user", "content": "From User: 这个 bug 别急着修，先找到根因"}
  ],
  "metadata": {
    "query_id": "systematic-debugging::3",
    "target_ids": ["SystematicDebugging"]
  }
}
```

### 7.3 `build_topk_dataset.py` 的输出

默认输出到 `training/output/`：

- `draft_topk_all.sft.jsonl`
- `draft_topk_train.sft.jsonl`
- `draft_topk_val.sft.jsonl`
- `draft_topk_all.prompts.jsonl`
- `draft_topk_train.prompts.jsonl`
- `draft_topk_val.prompts.jsonl`
- `draft_topk_stats.json`

---

## 8. 完整使用流程

### Step 1：先跑 offline eval

先用 orchestrator 生成 `batch_topk_recall` 报告：

```bash
cd /home/doujzc/codes/Demo
python -m demo.batch_topk_recall \
  --input /path/to/your_eval_dataset.json \
  --output orchestrator/output/batch_topk_recall_report.json \
  --log-file orchestrator/output/batch_topk_recall.log
```

如果还想顺手导出旧格式的 drafter SFT 数据，可以加：

```bash
  --sft-output-dir training/output/batch_topk_recall
```

通常会产出：

- [batch_topk_recall_report.json](/home/doujzc/codes/Demo/orchestrator/output/batch_topk_recall_report.json)
- [batch_topk_recall.log](/home/doujzc/codes/Demo/orchestrator/output/batch_topk_recall.log)

### Step 2：构建 top-k 训练数据

```bash
cd /home/doujzc/codes/Demo
python training/build_topk_dataset.py \
  --report orchestrator/output/batch_topk_recall_report.json \
  --output-dir training/output \
  --top-k 10
```

这一步会：

- 读取 recall report
- 将 `target_cids` 与 `predicted_cids_top_k` 映射成 PascalCase leaf id
- 生成真实默认 drafter prompt
- 产出 SFT 样本和 RL prompt 样本

如果你希望直接用 embedding baseline 的检索结果生成样本：

```bash
python training/build_topk_dataset.py \
  --report orchestrator/output/batch_topk_recall_report.json \
  --output-dir training/output_embedding \
  --top-k 10 \
  --prediction-source embedding_baseline
```

其中：

- `--prediction-source orchestrator`：使用 orchestrator 的 `predicted_cids_top_k`（默认）
- `--prediction-source embedding_baseline`：使用 report 中 embedding baseline 的预测结果

如果你想强制指定 `system prompt`：

```bash
python training/build_topk_dataset.py \
  --report orchestrator/output/batch_topk_recall_report.json \
  --output-dir training/output \
  --system-prompt-file /path/to/custom_prompt.txt
```

### Step 3：先检查数据

```bash
cd /home/doujzc/codes/Demo
python training/train_drafter_sft.py \
  --train-file training/output/draft_topk_train.sft.jsonl \
  --val-file training/output/draft_topk_val.sft.jsonl \
  --dry-run
```

重点检查：

- `system prompt` 是否符合当前线上 drafter
- `user` 是否严格为 `From User: ...`
- `assistant` 是否每行一个 leaf id

### Step 4：训练 MVP1

```bash
cd /home/doujzc/codes/Demo
python training/train_drafter_sft.py \
  --train-file training/output/draft_topk_train.sft.jsonl \
  --val-file training/output/draft_topk_val.sft.jsonl \
  --model-name-or-path /path/to/base-model \
  --output-dir training/output/model_topk_sft \
  --max-seq-length 1024 \
  --learning-rate 2e-4 \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8
```

如果要从上次训练断点继续（恢复 optimizer / scheduler 状态），可使用：

```bash
python training/train_drafter_sft.py \
  --train-file training/output/draft_topk_train.sft.jsonl \
  --val-file training/output/draft_topk_val.sft.jsonl \
  --model-name-or-path /path/to/base-model \
  --output-dir training/output/model_topk_sft \
  --resume-from-checkpoint latest
```

也可以把 `latest` 换成具体 checkpoint 路径，例如：

```bash
--resume-from-checkpoint training/output/model_topk_sft/checkpoint-400
```

如果你在较大 `max_seq_length` 下容易 OOM，可以优先尝试（不降 `max_seq_length`）：

```bash
cd /home/doujzc/codes/Demo
accelerate launch --num_processes 2 training/train_drafter_sft.py \
  --train-file training/output/draft_topk_train.sft.jsonl \
  --val-file training/output/draft_topk_val.sft.jsonl \
  --model-name-or-path /path/to/base-model \
  --output-dir training/output/model_topk_sft \
  --max-seq-length 2048 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --gradient-checkpointing \
  --ddp-find-unused-parameters false \
  --load-in-4bit \
  --bf16
```

如果你遇到 DDP 报错：

```text
RuntimeError: Expected to mark a variable ready only once
```

优先确认：

- `--ddp-find-unused-parameters false`
- 使用默认的非重入 checkpoint（不要加 `--gradient-checkpointing-use-reentrant`）

如果还需要进一步降显存，可以叠加 DeepSpeed（例如 ZeRO-3）：

```bash
accelerate launch --num_processes 2 training/train_drafter_sft.py \
  --train-file training/output/draft_topk_train.sft.jsonl \
  --val-file training/output/draft_topk_val.sft.jsonl \
  --model-name-or-path /path/to/base-model \
  --output-dir training/output/model_topk_sft \
  --max-seq-length 2048 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --gradient-checkpointing \
  --load-in-4bit \
  --bf16 \
  --deepspeed-config /home/doujzc/codes/Demo/training/deepspeed/zero3.json
```

如果要用多卡训练 `MVP1`，推荐：

```bash
cd /home/doujzc/codes/Demo
accelerate launch --num_processes 2 training/train_drafter_sft.py \
  --train-file training/output/draft_topk_train.sft.jsonl \
  --val-file training/output/draft_topk_val.sft.jsonl \
  --model-name-or-path /path/to/base-model \
  --output-dir training/output/model_topk_sft \
  --max-seq-length 1024 \
  --learning-rate 2e-4 \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8
```

### Step 5：先 dry-run MVP2

```bash
cd /home/doujzc/codes/Demo
python training/train_drafter_rl.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path training/output/model_topk_sft \
  --adapter-path /path/to/mvp1_adapter_optional \
  --preset builder/tree_builder/demo/output/orchestrator_preset.yaml \
  --output-dir training/output/model_topk_rl_dryrun \
  --rollout-count 4 \
  --top-k 10 \
  --credit-assignment sequence \
  --dry-run
```

这一步会检查：

- rollout 是否正常
- 受约束 top-k 生成是否工作
- judge 是否能打分
- reward 是否正常写出

请注意：

- `--dry-run` 只是不执行参数更新
- **它仍然会加载本地 policy / reference 模型**
- **它仍然可能调用外部 judge API**

### Step 6：训练 MVP2

```bash
cd /home/doujzc/codes/Demo
python training/train_drafter_rl.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path training/output/model_topk_sft \
  --adapter-path /path/to/mvp1_adapter_optional \
  --preset builder/tree_builder/demo/output/orchestrator_preset.yaml \
  --output-dir training/output/model_topk_rl \
  --rollout-count 8 \
  --top-k 10 \
  --temperature 0.8 \
  --top-p 0.95 \
  --learning-rate 1e-5 \
  --epochs 1 \
  --save-every-steps 200 \
  --kl-coef 0.02 \
  --credit-assignment sequence
```

如果 RL 训练 OOM，优先使用以下组合（不改算法逻辑）：

```bash
accelerate launch --num_processes 2 training/train_drafter_rl.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path /path/to/base-model \
  --adapter-path /path/to/mvp1_adapter_optional \
  --preset builder/tree_builder/demo/output/orchestrator_preset.yaml \
  --output-dir training/output/model_topk_rl \
  --rollout-count 4 \
  --top-k 10 \
  --temperature 0.8 \
  --top-p 0.95 \
  --learning-rate 1e-5 \
  --epochs 1 \
  --save-every-steps 200 \
  --kl-coef 0.02 \
  --credit-assignment sequence \
  --load-in-4bit \
  --reference-load-in-4bit \
  --gradient-checkpointing \
  --bf16
```

如果仍然 OOM，可再加：

```bash
--reference-on-cpu
```

这会明显变慢，但通常能把显存压下来。

如果你有多张 24GB 卡，推荐使用“策略模型和参考模型分置到不同 GPU”的单进程模式：

```bash
accelerate launch --num_processes 1 training/train_drafter_rl.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path /path/to/base-model \
  --adapter-path /path/to/mvp1_adapter_optional \
  --preset builder/tree_builder/demo/output/orchestrator_preset.yaml \
  --output-dir training/output/model_topk_rl \
  --rollout-count 4 \
  --top-k 10 \
  --temperature 0.8 \
  --top-p 0.95 \
  --learning-rate 1e-5 \
  --epochs 1 \
  --kl-coef 0.02 \
  --credit-assignment sequence \
  --load-in-4bit \
  --reference-load-in-4bit \
  --gradient-checkpointing \
  --bf16 \
  --policy-device cuda:0 \
  --reference-device cuda:1
```

注意：`--policy-device/--reference-device` 仅支持 `--num_processes 1`。

如果要多卡训练 `MVP2`，推荐直接用 `accelerate`：

```bash
cd /home/doujzc/codes/Demo
accelerate launch --num_processes 2 training/train_drafter_rl.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path training/output/model_topk_sft \
  --adapter-path /path/to/mvp1_adapter_optional \
  --preset builder/tree_builder/demo/output/orchestrator_preset.yaml \
  --output-dir training/output/model_topk_rl \
  --rollout-count 8 \
  --top-k 10 \
  --temperature 0.8 \
  --top-p 0.95 \
  --learning-rate 1e-5 \
  --epochs 1 \
  --save-every-steps 200 \
  --kl-coef 0.02 \
  --credit-assignment sequence
```

如果你要在多张 24GB 卡上跑 4B 模型，推荐直接用 DeepSpeed ZeRO（例如 ZeRO-3）：

```bash
accelerate launch --num_processes 2 training/train_drafter_rl.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path /path/to/base-model \
  --adapter-path /path/to/mvp1_adapter_optional \
  --preset builder/tree_builder/demo/output/orchestrator_preset.yaml \
  --output-dir training/output/model_topk_rl \
  --rollout-count 4 \
  --top-k 10 \
  --max-new-tokens 32 \
  --temperature 0.8 \
  --top-p 0.95 \
  --learning-rate 1e-5 \
  --epochs 1 \
  --save-every-steps 200 \
  --kl-coef 0.02 \
  --credit-assignment sequence \
  --load-in-4bit \
  --reference-load-in-4bit \
  --gradient-checkpointing \
  --bf16 \
  --deepspeed-config /home/doujzc/codes/Demo/training/deepspeed/zero3.json
```

注意：

- 开启 `--deepspeed-config` 后，不要再同时使用 `--policy-device/--reference-device` 分置模式
- 如果显存仍紧张，建议额外加 `--reference-on-cpu`

输出包括：

- RL checkpoint
- `checkpoint-*`（当 `--save-every-steps > 0` 时）
- `judge_cache/`
- `rl_rollout_log.rank0.jsonl`
- `rl_rollout_log.rank1.jsonl`
- 其它 rank 对应的 `rl_rollout_log.rankN.jsonl`

`--adapter-path` 说明：

- 如果 MVP1 产物是未 merge 的 LoRA adapter：
  - `--model-name-or-path` 传基座模型
  - `--adapter-path` 传 MVP1 adapter 目录
- 如果 MVP1 产物已经 merge 成完整模型，可不传 `--adapter-path`

### Step 7：训练 MVP3

```bash
cd /home/doujzc/codes/Demo
python training/train_drafter_rl.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path training/output/model_topk_sft \
  --adapter-path /path/to/mvp1_adapter_optional \
  --preset builder/tree_builder/demo/output/orchestrator_preset.yaml \
  --output-dir training/output/model_topk_rl_token \
  --rollout-count 8 \
  --top-k 10 \
  --temperature 0.8 \
  --top-p 0.95 \
  --learning-rate 1e-5 \
  --epochs 1 \
  --save-every-steps 200 \
  --kl-coef 0.02 \
  --credit-assignment line
```

多卡训练 `MVP3` 的启动方法与 `MVP2` 相同，只是把 `credit_assignment` 改为 `line`：

```bash
cd /home/doujzc/codes/Demo
accelerate launch --num_processes 2 training/train_drafter_rl.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path training/output/model_topk_sft \
  --adapter-path /path/to/mvp1_adapter_optional \
  --preset builder/tree_builder/demo/output/orchestrator_preset.yaml \
  --output-dir training/output/model_topk_rl_token \
  --rollout-count 8 \
  --top-k 10 \
  --temperature 0.8 \
  --top-p 0.95 \
  --learning-rate 1e-5 \
  --epochs 1 \
  --save-every-steps 200 \
  --kl-coef 0.02 \
  --credit-assignment line
```

### Step 8：使用 vLLM 部署 MVP1 / MVP2 / MVP3 产物

这一节非常重要：

- 当前 `MVP1 / MVP2 / MVP3` 训练脚本默认都是 **LoRA / PEFT 形式保存**
- 也就是说，产物目录通常是 **adapter 权重**
- 不是一个已经 merge 完成的全量基座模型目录

因此，使用 `vllm serve` 时，推荐有两种方式：

1. **直接加载基座模型，并通过 vLLM 挂载 LoRA adapter**
2. **先把 adapter merge 回基座模型，再把 merge 后目录交给 vLLM**

当前 README 先给出第 1 种方式，因为它更贴近当前训练产物。

#### 8.1 MVP1 模型如何部署

假设：

- 基座模型目录是 `/path/to/base-model`
- `MVP1` 训练结果目录是 `training/output/model_topk_sft`

推荐启动方式：

```bash
cd /home/doujzc/codes/Demo
vllm serve /path/to/base-model \
  --port 8001 \
  --enable-lora \
  --lora-modules mvp1=training/output/model_topk_sft
```

如果你想把 orchestrator 的 draft 模型切到这份 `MVP1` adapter，推荐：

- `config.py` 中的 `DRAFT_ROUTER_MODEL` 使用基座模型名
- 部署层通过 `vllm serve + --enable-lora + --lora-modules` 挂载 `mvp1`
- 请求时让服务端默认使用该 LoRA，或在接入层固定选择该 LoRA

#### 8.2 MVP2 模型如何部署

假设：

- 基座模型目录仍然是 `/path/to/base-model`
- `MVP2` 训练结果目录是 `training/output/model_topk_rl`

推荐启动方式：

```bash
cd /home/doujzc/codes/Demo
vllm serve /path/to/base-model \
  --port 8002 \
  --enable-lora \
  --lora-modules mvp2=training/output/model_topk_rl
```

如果你想单独对比 `MVP1` 和 `MVP2`，推荐分别起两个端口：

- `8001`：挂 `mvp1`
- `8002`：挂 `mvp2`

这样最容易做 A/B。

#### 8.3 MVP3 模型如何部署

假设：

- 基座模型目录仍然是 `/path/to/base-model`
- `MVP3` 训练结果目录是 `training/output/model_topk_rl_token`

推荐启动方式：

```bash
cd /home/doujzc/codes/Demo
vllm serve /path/to/base-model \
  --port 8003 \
  --enable-lora \
  --lora-modules mvp3=training/output/model_topk_rl_token
```

#### 8.4 用于 drafter 的推荐部署方式

如果这些模型最终是给 orchestrator 的 drafter 使用，推荐你把它们都部署成 **draft 专用服务**：

- `MVP1`：更适合做稳定基线
- `MVP2`：更适合做第一版 judge-based RL 提升
- `MVP3`：更适合进一步优化 top-k 排序质量

推荐服务划分：

- `http://127.0.0.1:8001/v1` -> MVP1
- `http://127.0.0.1:8002/v1` -> MVP2
- `http://127.0.0.1:8003/v1` -> MVP3

然后按实验目标修改 [config.py](/home/doujzc/codes/Demo/config.py)：

- `DRAFT_ROUTER_BASE_URL`
- `DRAFT_ROUTER_MODEL`

#### 8.5 和当前 orchestrator 的 trie / constrained decoding 如何配合

如果你要把这些模型直接接回当前 orchestrator drafter，建议继续保留现有的 vLLM draft 配置：

- `n_samples` 路径：
  - 使用 leaf-id / worker-id 约束
- `multi_cid` 路径：
  - 使用 multi-cid prompt
  - 并保留 draft trie processor

也就是说，训练后的 `MVP1 / MVP2 / MVP3` 只是替换 **drafter 模型权重**，不替换你当前的：

- prompt 协议
- trie decoding
- top-k 路由逻辑

#### 8.6 如果想 merge 后再部署

如果你不想让 vLLM 在服务时动态挂 LoRA，也可以采用：

1. 先把 adapter merge 回基座模型
2. 再把 merge 后目录直接交给 `vllm serve`

示意流程：

```bash
python your_merge_script.py \
  --base-model /path/to/base-model \
  --adapter training/output/model_topk_sft \
  --output-dir /path/to/merged-mvp1

vllm serve /path/to/merged-mvp1 --port 8001
```

当前仓库里还没有专门的 merge 脚本，所以如果你准备走这条路线，建议后续再补一个统一的 `merge_lora.py`。

#### 8.7 部署前检查

在正式启动 `vllm serve` 之前，建议先检查产物目录里是否包含：

- `adapter_config.json`
- `adapter_model.safetensors` 或类似 adapter 权重文件
- tokenizer 相关文件（如果你单独保存了）

如果只有 adapter 文件而没有完整基座权重，这是正常现象。

#### 8.8 一个完整示例

例如你训练完 `MVP2` 后，想把它作为 draft 服务跑起来：

```bash
cd /home/doujzc/codes/Demo
vllm serve /path/to/qwen3-1.7b-base \
  --port 8002 \
  --enable-lora \
  --lora-modules mvp2=training/output/model_topk_rl
```

然后把 [config.py](/home/doujzc/codes/Demo/config.py) 中的：

- `DRAFT_ROUTER_BASE_URL = "http://127.0.0.1:8002/v1"`
- `DRAFT_ROUTER_MODEL = "/path/to/qwen3-1.7b-base"`

再重启 orchestrator 即可。

---

## 9. 推荐首轮实验参数

### MVP1

推荐：

- 基座模型：7B instruct/chat 模型
- 微调方式：优先 LoRA
- `max_seq_length = 1024`
- `learning_rate = 2e-4`
- `num_train_epochs = 1`
- `per_device_train_batch_size = 1`
- `gradient_accumulation_steps = 8`

### MVP2

推荐：

- 从 `MVP1` checkpoint 开始
- `rollout_count = 4`
- `top_k = 10`
- `temperature = 0.8`
- `top_p = 0.95`
- `learning_rate = 1e-5`
- `epochs = 1`
- `kl_coef = 0.02`
- `credit_assignment = sequence`

### MVP3

推荐：

- 仅在 `MVP2` 的 reward 曲线和 offline eval 稳定后再开
- 除 `credit_assignment` 外，其它参数先与 `MVP2` 保持一致

---

## 10. 单元测试

以下测试都不连接 LLM，也不加载真实模型：

- [test_topk_dataset_builder.py](/home/doujzc/codes/Demo/tests/test_topk_dataset_builder.py)
- [test_rollout_topk.py](/home/doujzc/codes/Demo/tests/test_rollout_topk.py)
- [test_reward_topk.py](/home/doujzc/codes/Demo/tests/test_reward_topk.py)
- [test_token_credit.py](/home/doujzc/codes/Demo/tests/test_token_credit.py)
- [test_training_prompt_factory.py](/home/doujzc/codes/Demo/tests/test_training_prompt_factory.py)
- [test_train_drafter_rl_distributed.py](/home/doujzc/codes/Demo/tests/test_train_drafter_rl_distributed.py)

运行命令：

```bash
cd /home/doujzc/codes/Demo
python -m unittest \
  tests.test_topk_dataset_builder \
  tests.test_rollout_topk \
  tests.test_reward_topk \
  tests.test_token_credit \
  tests.test_training_prompt_factory \
  tests.test_train_drafter_rl_distributed
```

---

## 11. 当前代码检视结论

当前 `training/` 代码整体是可用的，尤其是：

- `MVP1` 主链已经完整
- 本地 rollout 受约束生成已就位
- `README` 中最容易踩坑的参数不一致问题已修正

但仍然要注意这几个点：

- `train_drafter_rl.py` 会同时驻留 policy base model 和 reference model，显存压力较高
- RL 主循环虽然已经支持 `accelerate` 多卡数据并行，但 judge 仍是每个 rank 独立串行调用，吞吐瓶颈依然主要在 judge
- `sample_topk_completions_with_openai()` 还没有和本地 rollout 完全对齐
- judge 依赖外部强模型 API，不适合完全离线训练环境

也就是说，当前更适合：

- 正式工程实验
- reward 设计迭代
- retrieval drafter 的训练验证

但不适合直接当作大规模生产级 RLHF 平台使用。

---

## 12. 常见问题

### 12.1 `No module named yaml`

说明缺少 `PyYAML`：

```bash
pip install -r training/requirements-mvp1.txt
```

### 12.2 judge API 报错

检查 [config.py](/home/doujzc/codes/Demo/config.py) 中：

- `BASE_URL`
- `API_KEY`
- `ROUTER_MODEL`

### 12.3 默认生成的 `system prompt` 不对

检查：

- `TREE_BUILDER_PRESET_PATH`
- 当前 draft 相关配置

如果要强制覆盖，传：

```bash
--system-prompt-file /path/to/prompt.txt
```

### 12.4 rollout 输出异常文本

当前本地 rollout 已使用受约束生成。

如果仍异常，优先检查：

- preset 中是否存在重复的 PascalCase leaf id
- tokenizer 是否有正常的 `eos_token_id`
- tokenizer 是否能正确编码换行符

### 12.5 `batch_topk_recall` 不支持 `--output-dir`

`batch_topk_recall.py` 用的是：

- `--output`
- `--log-file`
- `--sft-output-dir`

不要传 `--output-dir`。

---

## 13. 建议执行顺序

推荐按这个顺序推进：

1. 先跑 `batch_topk_recall`
2. 再构建 top-k 训练数据
3. 先跑 `train_drafter_sft.py --dry-run`
4. 训练 MVP1
5. 再跑 `train_drafter_rl.py --dry-run`
6. 训练 MVP2
7. 最后再尝试 MVP3

这是当前最稳、最容易定位问题的一条路径。

---

## 14. Stage3 Rank-GRPO（新实验入口）

为便于对照论文版 `Rank-GRPO`，当前新增了一个独立入口：

- [train_stage3_rank_grpo.py](/home/doujzc/codes/Demo/training/train_stage3_rank_grpo.py)

设计原则：

- 尽量贴近 `~/codes/Rank-GRPO` 原始 trainer 结构
- 默认关闭 constrained decoding
- 只适配两处：
  - reward 来源改为强 LLM judge
  - 数据输入改为我们现有的 prompt jsonl

核心差异：

- 原论文 / 原代码使用可验证 reward（ground-truth hit）
- 当前版本使用 judge 版 rank reward：
  - `judge_exp_inf`
  - `judge_log_decay`

最小示例：

```bash
accelerate launch --config_file training/accelerate/stage3_rank_grpo_zero3.yaml \
  training/train_stage3_rank_grpo.py \
  --prompt-file training/output/draft_topk_train.prompts.jsonl \
  --model-name-or-path Qwen/Qwen2.5-1.5B-Instruct \
  --use-lora \
  --reward-func judge_exp_inf \
  --top-k 10 \
  --judge-model your-judge-model \
  --judge-base-url http://127.0.0.1:8000/v1 \
  --judge-api-key dummy \
  --use-vllm \
  --vllm-mode colocate
```

说明：

- 当前支持三种模式：
  - 传 `--adapter-path`：继续训练已有 PEFT adapter
  - 不传 `--adapter-path`，但传 `--use-lora`：基于 base model 新建 LoRA 训练
  - 两者都不传：走全参数训练
- `--enable-constrained-decoding` 当前仅作为预留开关，第一版默认仍走 unconstrained rollout
- 训练主干使用 vendored 的 Rank-GRPO trainer，位置在：
  - [trainer.py](/home/doujzc/codes/Demo/training/rank_grpo/trainer.py)

### 14.1 参数说明

下面列出 `train_stage3_rank_grpo.py` 当前支持的全部参数。

必填参数：

- `--prompt-file`
  - 默认值：无
  - 含义：训练 prompt jsonl 文件路径
- `--model-name-or-path`
  - 默认值：无
  - 含义：base model 路径或 Hugging Face 模型名
- `--judge-model`
  - 默认值：无
  - 含义：judge 模型名
- `--judge-base-url`
  - 默认值：无
  - 含义：judge 服务地址
- `--judge-api-key`
  - 默认值：无
  - 含义：judge 服务 API key

可选参数：

- `--adapter-path`
  - 默认值：`""`
  - 含义：可选的 PEFT/LoRA adapter 路径；传入后从 adapter 继续训练
- `--use-lora`
  - 默认值：关闭
  - 含义：未提供 `--adapter-path` 时，基于 base model 新建 LoRA 训练；如果也不传，则走全参数训练
- `--reward-func`
  - 默认值：`judge_exp_inf`
  - 可选值：`judge_exp_inf`, `judge_log_decay`
  - 含义：rank reward 形式
- `--top-k`
  - 默认值：`10`
  - 含义：每条 rollout 生成的 skill 数
- `--output-dir`
  - 默认值：`training/output/model_topk_rank_grpo`
  - 含义：训练输出目录

- `--judge-timeout-seconds`
  - 默认值：`120.0`
  - 含义：judge 单次请求超时秒数
- `--judge-max-retries`
  - 默认值：`2`
  - 含义：judge 最大重试次数
- `--judge-cache-dir`
  - 默认值：`training/output/judge_cache_rank_grpo`
  - 含义：judge 本地缓存目录

- `--lr`
  - 默认值：`1e-6`
  - 含义：学习率
- `--adam-beta1`
  - 默认值：`0.9`
  - 含义：Adam beta1
- `--adam-beta2`
  - 默认值：`0.99`
  - 含义：Adam beta2
- `--kl-beta`
  - 默认值：`1e-3`
  - 含义：KL penalty 系数
- `--gradient-accumulation-steps`
  - 默认值：`12`
  - 含义：梯度累积步数
- `--optim`
  - 默认值：`paged_adamw_8bit`
  - 含义：优化器类型

- `--lora-r`
  - 默认值：`32`
  - 含义：LoRA rank
- `--lora-alpha`
  - 默认值：`64`
  - 含义：LoRA alpha
- `--lora-dropout`
  - 默认值：`0.05`
  - 含义：LoRA dropout
- `--lora-target-modules`
  - 默认值：`q_proj,v_proj`
  - 含义：LoRA target modules，逗号分隔

- `--per-device-train-batch-size`
  - 默认值：`8`
  - 含义：每卡训练 batch size
- `--per-device-eval-batch-size`
  - 默认值：`8`
  - 含义：每卡评估 batch size
- `--num-train-epochs`
  - 默认值：`2`
  - 含义：训练 epoch 数
- `--mu`
  - 默认值：`1`
  - 含义：GRPO iteration 数

- `--max-prompt-length`
  - 默认值：`2048`
  - 含义：prompt 最大 token 长度
- `--max-completion-length`
  - 默认值：`256`
  - 含义：completion 最大 token 长度
- `--num-generations`
  - 默认值：`8`
  - 含义：每个 prompt 采样的 completion 数
- `--gradient-checkpointing`
  - 默认值：关闭
  - 含义：是否开启 gradient checkpointing
- `--temperature`
  - 默认值：`1.0`
  - 含义：采样温度
- `--top-p`
  - 默认值：`1.0`
  - 含义：top-p 采样参数

- `--use-vllm`
  - 默认值：关闭
  - 含义：是否使用 vLLM 做 rollout
- `--vllm-mode`
  - 默认值：`colocate`
  - 含义：vLLM 模式
- `--vllm-gpu-memory-utilization`
  - 默认值：`0.5`
  - 含义：vLLM 使用的 GPU 显存比例
- `--vllm-tensor-parallel-size`
  - 默认值：`1`
  - 含义：vLLM tensor parallel size
- `--enable-constrained-decoding`
  - 默认值：关闭
  - 含义：预留开关；当前第一版尚未真正接入 constrained decoding，开启后只会打印提示并继续走 unconstrained rollout

- `--wandb-project`
  - 默认值：`rank_grpo_stage3`
  - 含义：W&B 项目名
- `--logging-steps`
  - 默认值：`10`
  - 含义：日志打印步数间隔
- `--save-strategy`
  - 默认值：`steps`
  - 含义：checkpoint 保存策略
- `--save-steps`
  - 默认值：`200`
  - 含义：按步保存 checkpoint 的间隔
- `--resume-from-checkpoint`
  - 默认值：`""`
  - 含义：恢复训练的 checkpoint 路径

- `--seed`
  - 默认值：`3407`
  - 含义：随机种子
- `--bf16`
  - 默认值：关闭
  - 含义：是否启用 bfloat16
- `--verbose`
  - 默认值：关闭
  - 含义：是否输出更多调试信息
