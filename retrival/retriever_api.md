## 4. 离线构建接口

建议统一为一个 builder 类：

```python
from pathlib import Path
from typing import List

class IndexBuilder:
    @staticmethod
    def build(item_paths: List[str], output_dir: str | Path) -> Path:
        ...

    @staticmethod
    def add(item_paths: List[str], base_index_dir: str | Path, output_dir: str | Path) -> Path:
        ...

    @staticmethod
    def delete(item_paths: List[str], base_index_dir: str | Path, output_dir: str | Path) -> Path:
        ...
```

## 5. 在线接口

建议统一为一个检索器类：

```python
from pathlib import Path
from typing import Optional, List

class Retriever:
    @classmethod
    def from_index(cls, index_dir: str | Path) -> "Retriever":
        ...

    def search(self, query: str, top_k: Optional[int] = None) -> List[str]:
        ...
```


## 6. item_type 与索引隔离（新增）

### 6.1 语义
- `item_type` 仅允许：`skill | plugin`。
- 离线构建与在线检索必须使用同一语义。

### 6.2 离线构建
- `IndexBuilder.build(..., item_type="skill"|"plugin")`
- 产物目录按类型隔离：
  - `.../index/skills/`
  - `.../index/plugins/`
- `output_dir` 支持本地目录与 OBS 目录：
  - 本地：`data/index`
  - OBS：`obs://bucket/plugins/index`（构建后会写入 `.../skills` 或 `.../plugins` 子目录）
- `item_paths` 支持：
  - 本地目录（包含 `SKILL.md`）
  - 本地 zip（解压后包含 `SKILL.md`）
  - `obs://bucket/key.zip`（下载后解压并校验 `SKILL.md`）

### 6.3 在线检索接口约定
- 检索接口显式接收 `item_type`（推荐放在 query 参数，保持幂等检索语义）：
  - `GET /search?query=...&item_type=skill&top_k=10`
  - `GET /search?query=...&item_type=plugin&top_k=10`
- 服务端必须根据 `item_type` 加载对应索引树；当 `item_type=plugin` 时，禁止回退到 `skills` 索引。

### 6.3.1 Demo Web API（当前实现）

> 当前 `demo.web_demo` 的检索接口为 `POST /api/chat` 与 `POST /api/chat/stream`，`item_type` 放在 **body**。

请求示例（skill）：

```bash
curl -s http://127.0.0.1:8787/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "帮我生成一张夏天风格图片",
    "algorithm": "bm25",
    "item_type": "skill",
    "preset": "tree_builder"
  }'
```

请求示例（plugin）：

```bash
curl -s http://127.0.0.1:8787/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "找一个自动化网页操作插件",
    "algorithm": "bm25",
    "item_type": "plugin",
    "preset": "tree_builder"
  }'
```

说明：
- `item_type` 缺省值为 `skill`（demo 默认）。  
- `preset` 缺省值为 `tree_builder`（demo 默认，便于直接验证离线新构建树）。

### 6.4 manifest 建议字段
- `item_type`
- `item_paths`
- `source_stats`（可选）
- `artifacts`

### 6.5 迁移说明
- 旧版本仅单目录索引（`index/`）可继续读取；
- 新版本默认按类型写入子目录（`index/skills`、`index/plugins`），调用方需要在检索时显式传 `item_type`。

### 6.6 对调用方的影响（与原版对比）

- 离线构建：
  - 旧：`build(item_paths, output_dir)`（无类型概念）
  - 新：`build(item_paths, output_dir, item_type)`（`skill|plugin`）
- 在线检索：
  - 旧：默认只查一套索引
  - 新：按 `item_type` 选择索引；未传时按默认值（demo 为 `skill`）
- 目录结构：
  - 旧：`index/*`
  - 新：`index/skills/*` 与 `index/plugins/*` 隔离

### 6.7 在线检索器类调用示例（from_index / search）

`item_type` 在 `from_index(...)` 里指定，`search(...)` 本身不再重复传类型。

```python
from finder.retriever import Retriever

# 1) skills 检索器
skill_retriever = Retriever.from_index(
    "data/index",
    item_type="skill",
    method="bm25",
    top_k=5,
)
skill_payloads = skill_retriever.search("帮我生成图片")

# 2) plugins 检索器
plugin_retriever = Retriever.from_index(
    "data/index",
    item_type="plugin",
    method="bm25",
    top_k=5,
)
plugin_payloads = plugin_retriever.search("找一个自动化插件")
```

如果一个服务同时支持 skill/plugin 两类检索，建议维护两个 retriever 实例（或按请求动态创建）。

当索引构建结果写在 OBS 时，`from_index` 同样支持 `obs://` 目录：

```python
from finder.retriever import Retriever

r = Retriever.from_index(
    "obs://openjiuwen-market-test/plugins/index",
    item_type="plugin",
    method="bm25",
    top_k=5,
)
payloads = r.search("找自动化插件")
```
