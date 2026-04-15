# 插件市场 Registry 设计

marketplace 将 **多个上游目录**（首期 **ClawHub**）适配为 **统一** `GET /api/v1/registry/*`，与 **`/api/v1/plugins`**（自有库）并列。网页与 CLI **只打 marketplace**；外源 URL 与部署密钥 **不出现在客户端**。

**扩展新源**：注册 **ref 前缀 + Adapter + 配置**；**§3、§5、§9** 约束不变。

---

## 1. 目标与非目标

### 1.1 目标

| ID | 内容 |
|----|------|
| G1 | Registry HTTP 契约稳定、可版本化；屏蔽各上游 URL/字段差异。 |
| G2 | 支持 **search / item / artifact**；**`kind`**：`skill` \| `plugin`。 |
| G3 | 支持与自有库 **联邦检索**；单源失败 **降级**（`partial` + `errors`）。 |
| G4 | **Dispatcher + ref 前缀** 增源；**三条路径**不变：`search`、`items/{ref_enc}`、`artifacts/{ref_enc}`。 |
| G5 | 终端用户 **不配置** 外源 Token；密钥仅 **部署环境**。 |
| G6 | CLI 与网页 **同一套** `ref` + `source` + 上述三接口；禁止把某源 Base URL 暴露为对用户必填项。 |

### 1.2 非目标（首期）

- 向外源 **上传/发布**。
- 全量 **镜像** 外源目录进 DB（可后续单独做 worker）。
- 替代现有 **`/plugins`** 发布、删除、OAuth。

---

## 2. 术语

| 术语 | 含义 |
|------|------|
| **Registry** | 多上游目录 + 取包；对外即 `/api/v1/registry/*`。 |
| **source** | 条目来源：`openjiuwen`、首期外源 `clawhub`、后续新源。**OpenAPI 用 `string`**（见 §10）。 |
| **kind** | `skill` \| `plugin`；本地安装/校验 **只按 kind 分支**，不按 source 硬编码。 |
| **ref** | 跨源引用明文；路径里用 **ref_enc**（§5）。 |
| **Adapter** | 单源出站 HTTP + 原始 JSON；**mapper** 转统一 DTO。 |
| **Dispatcher** | `ref` / `source` → 路由到 Adapter 或自有逻辑。 |

---

## 3. 架构

### 3.1 拓扑

```
客户端 → HTTPS → marketplace
           ├── /api/v1/plugins/...     自有库（现有）
           └── /api/v1/registry/...     Registry
                    ├── openjiuwen（DB）
                    └── Adapter 按源 → HTTPS → 外源 API
```

### 3.2 分层

| 层 | 职责 |
|----|------|
| router | 参数校验、`ResponseModel`。 |
| service | 联邦：`include` / `sources` 展开源列表、`gather`、合并、`partial` / `errors`。 |
| dispatcher | 解码 `ref` → 前缀 → Adapter；未知前缀 **400**。 |
| adapter + mapper | 一源一包；单测以 mapper 为主。 |

### 3.3 多源约定

- **search**：对 `include` 或 `sources` 展开的 **每个已启用源** 调用 search；未启用源 **跳过**。
- **Adapter 最小接口**：`search(q, page, page_size, kind)`；`get_item(subkey)`；`get_artifact(subkey)` → **302 URL** 或 **body 流**（密钥不得进 URL）。
- **配置**：每源 **独立前缀**（如 `CLAWHUB_*`、`FOO_*`）+ **`_*_ENABLED`**；Token **不混用**。
- **演进**：`sources=a,b,c` 与 `include=both` 并存时，**`both` 语义**（例如 ≡ 自有 + 全部已启用外源）须在文档 **写死**。
- **errors[]**：每项含 **`source`（string）**、`message`；无 Token。
- **韧性**：超时/重试/限流 **按 source**；`gather` 可设总超时。
- **可观测**：日志/metrics 带 `registry_source`、`ref_prefix`；日志 **不打** Token。

### 3.4 与 `GET /api/v1/artifacts/{id}`

| 接口 | 标识 |
|------|------|
| `GET /api/v1/artifacts/{id}` | 自有 `asset_id`，行为不变。 |
| `GET /api/v1/registry/artifacts/{ref_enc}` | **ref**；与上表 **同一 artifact 语义**，不同命名空间。 |

---

## 4. HTTP API（首期）

**前缀**：`/api/v1/registry`。不改 **`/plugins`**。

### 4.1 `GET .../search`

| Query | 说明 |
|-------|------|
| `q` | 关键词；空串行为文档约定。 |
| `page` | 默认 `1`。 |
| `page_size` | 默认 `20`，最大 `100`。 |
| `kind` | `all` \| `skill` \| `plugin`。 |
| `include` | `openjiuwen` \| `clawhub` \| `both`；多源后可加 **`sources`**，与 `include` 优先级文档约定。 |

**`data`**

| 字段 | 说明 |
|------|------|
| `page`, `page_size`, `total` | `total` 为 **联邦近似** 或本页上界，**§6** 写明算法。 |
| `items` | 见 **4.4**。 |
| `partial` | 可选；有源失败但仍有结果时为 `true`。 |
| `errors` | 可选；`{ "source": string, "message": string }[]`。 |

**HTTP**：全失败 **502/503**；部分失败 **200** + `partial`；非法参数 **422**。

### 4.2 `GET .../items/{ref_enc}`

Dispatcher 解析 → 自有读 DB / 外源 Adapter → 统一详情 DTO。**400** 未知 ref；**404** 无条目；上游问题 **502/503**。

### 4.3 `GET .../artifacts/{ref_enc}`

与 **4.2** 同 ref 规则。交付方式二选一（文档写死或协商）：**302 + Location**（大文件优先）或 **200 流**。响应 **不含** 任何部署密钥。

### 4.4 `items[]` 元素

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `source` | **string** | 是 | 见 §2；**允许未来新取值**。 |
| `kind` | string | 是 | `skill` \| `plugin`。 |
| `ref` | string | 是 | 明文；路径用 **ref_enc**。 |
| `name` | string | 是 | |
| `display_name` … `tags`, `extra` | 可选 | 与展示、上游扩展一致；`extra` 非敏感、控体积。 |

与 **`GET /plugins`** 的统计字段差异在 **用户文档** 说明，避免前端误用。

---

## 5. `ref` 与路径编码

### 5.1 规则

- marketplace 内 **全局唯一**；**每源唯一前缀**（第一段 `:` 前），登记在 Dispatcher + 文档。
- 无明文 Token、无不可编码二进制。

### 5.2 明文示例

| source | kind | ref（示例） |
|--------|------|-------------|
| clawhub | skill | `clawhub:skill:<slug>` |
| clawhub | plugin | `clawhub:package:<name>` |
| openjiuwen | plugin | `openjiuwen:plugin:<asset_id>` |
| openjiuwen | skill | `openjiuwen:skill:<asset_id>` 或统一 `openjiuwen:asset:<id>` + `kind`（二选一写死） |
| 新源 | … | `<prefix>:...`（**prefix** 由产品定） |

第一段 = **路由键**；后续段由各源 Adapter 文档定义。

### 5.3 `ref_enc`

禁止裸 `ref` 进 path。推荐 **base64url(utf8(ref)) 去 padding**，或 **单次 quote**；`items` 与 `artifacts` **同一规则**。

---

## 6. 联邦搜索与分页

- **并行**：自有列表 + 各已启用 Adapter（§3.3）。
- **合并**：**配额制**（如每源各取 `ceil(page_size/2)` 再合并截断）；**`total` 算法**写进用户文档（近似值可接受）。
- **排序**：文档约定（如自有优先再按名称）；不保证与上游全局相关度一致。
- **降级**：一侧失败 → 另一侧照常 + `partial` + `errors[].source`。
- **缓存（可选）**：key 含 `q,page,page_size,kind,include|sources`；TTL 如 30～120s。

---

## 7. 首期 ClawHub 实现要点

多源时 **每源一节配置**，结构对称本节。

| 变量 | 必填 | 说明 |
|------|------|------|
| `CLAWHUB_REGISTRY` | 否 | 默认 `https://clawhub.ai`。 |
| `CLAWHUB_TOKEN` | 否 | 仅服务端；公开读可不配。 |
| `REGISTRY_CLAWHUB_ENABLED` | 否 | 产品定默认。 |

- **HTTP**：`httpx.AsyncClient`；search 短超时、artifact 长超时；**429/5xx** 有限重试+退避。
- **路径**：以 ClawHub 官方 OpenAPI 为准；变更时改 adapter 版本即可。
- **测试**：mapper 用 **脱敏 fixture JSON**。

---

## 8. 安全

| 项 | 要求 |
|----|------|
| Token | 仅环境变量/Secret；响应与日志 **不出现**。 |
| 读接口鉴权 | 匿名或与现有 GitCode Bearer（产品定）；私有 ref 另案。 |
| 限流 | 出站 **按 source**；可对 `registry` 按 IP 限流。 |
| 审计 | `ref`、`source`、耗时、成败；无 Token。 |
| 展示 | UI 标明外源 **来源**（合规需要时）。 |

---

## 9. CLI

- **基址**：仅 marketplace；**仅调** `/api/v1/registry/*`。**默认**不写死各外源域名（除非产品另批「直连模式」）。
- **子命令示例**：`registry search`；`registry show <ref|ref_enc>`；`registry pull <ref|ref_enc> -o ...`
- **本地逻辑**：**仅 `kind`** 决定 plugin zip（如 `plugin.yaml`）与 skill 解压分支。
- **多源**：列表 **打印 `source`**；`--include` / `--sources` 与市场 query **对齐**并写 README；错误读 **`errors[].source`**；**禁止** `if source == clawhub` 驱动安装逻辑。

`validate` / `pack` / `publish` 仍只针对 **自有工程与自有市场**，与 `registry pull` 分离。

---

## 10. OpenAPI 与文档

| 项 | 约定 |
|----|------|
| **`items[].source`、`errors[].source`** | **`type: string`**；`description` / `examples` 列当前已知值；**写明可出现新值，客户端须容错**。 |
| **请求 `include` 等闭集** | 可用 **`enum`**；扩展 `sources` 时用 **string 列表** 或小版本 + changelog。 |
| 用户文档 | `docs/zh/接口文档/v1/` 增加 Registry；与 `插件市场.md` 互链。 |
| API 版本 | `v1` 冻结字段语义；大变更走 `v2` 或 Header。 |

---

## 11. 前端

- 列表：**`source` + `kind`** 角标；**`source` 不写死为固定枚举 UI**（未知 source 通用展示）。
- 详情 / 下载：`items/{ref_enc}`、`artifacts/{ref_enc}`；302 则跟随。
- 错误：`partial`、`errors` 分源提示。

---

## 12. Backlog

- 新源：Adapter + mapper + env + ref 前缀 → Dispatcher；OpenAPI 更新 **`source` 仍为 string**。
- `sources` 与 `include` / `both` 语义表。
- 外源元数据 **定时同步** 进 DB（可选）。
- `registry/resolve`（模糊输入 → ref）。
- 私有包、每源鉴权细化。

---

## 13. 验收（建议）

- [ ] `include=clawhub` 且上游可用：`search` 有 **items**。
- [ ] 同一 **ref**：`items` 与 `artifacts` 解析一致。
- [ ] `include=both` 一侧挂：仍有自有数据 + **`partial`** + **`errors[].source`**。
- [ ] 响应与日志 **无 Token**。
- [ ] **skill** / **plugin** 下载后校验路径 **文档化**且实现分支为 **kind**。
- [ ] Mock **第二源**：`search` 出现 **两种 `source`**；联邦下 **errors** 分源。
- [ ] **未知 ref 前缀** → **400**，不调 Adapter。

---

## 14. 修订记录

| 日期 | 说明 |
|------|------|
| 2026-04-15 | 初稿及多源、OpenAPI 讨论。 |
| 2026-04-15 | **全文收紧**：定稿 **`source` = string**；合并重复表述；修正章节交叉引用。 |
