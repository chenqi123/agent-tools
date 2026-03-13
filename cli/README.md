# openjiuwen-plugin-cli

openJiuwen Plugin CLI utilities (MVP).

## Implemented Commands

- `plugin init` — 生成插件脚手架（--type: tools | mcp-stdio | restful-api）
- `plugin validate` — 校验插件目录与元数据
- `plugin pack` — 按类型打包：tools=先打 wheel 再 zip(yaml+tools.json+README+whl)；mcp/restful-api=整目录 zip
- `plugin publish` — 打包后上传到插件市场（需 token、user-id、market-url）
- `plugin info [path]` — 展示 README、CHANGELOG、name/version
- `plugin search [query]` — 搜索市场插件（需 --market-url）
- `plugin delete <plugin_id>` — 删除市场插件（需 --market-url、token）
- `openjiuwen plugin <subcommand>` 同上（兼容）

## Install

当前仅支持从源码安装。在 **cli 目录**下执行一次，之后可在任意目录（含仓库根 agent-tools）运行 `plugin`：

```bash
cd cli
pip install -e .   # 可编辑安装，适合开发；或 pip install .
```

若包已发布到 PyPI，可直接：`pip install openjiuwen-plugin-cli`。

## Tests

在**仓库根目录（agent-tools）**下执行：

```bash
python -m unittest cli.tests.test_plugin_commands -v
```

## Usage

```bash
plugin init demo-weather
plugin init demo-mcp --type mcp-stdio
plugin init my-api --type restful-api
plugin validate ./demo-weather
plugin pack ./demo-weather          # tools 会先打 wheel 再 zip；mcp/restful-api 整目录 zip
plugin info ./demo-weather          # 展示 README、CHANGELOG

# 发布到市场（必须：user-id、token、market 地址，缺一不可；不填会报错，发不到任何地方）
# market-url 填基础地址（即域名+端口，不含 /api/v1/plugins），例如本地：http://localhost:8000
plugin publish --user-id user_001 --token <your_token> --market-url http://localhost:8000 ./demo-weather
# token 也可用环境变量 OPENJIUWEN_PUBLISH_TOKEN（未设时会提示输入）；市场地址也可用 OPENJIUWEN_MARKET_URL
```

### 打包与发布

1. **打包**：在插件目录下执行 `plugin pack`。pack 会先执行校验。**tools** 类型会先 build wheel，再仅将 plugin.yaml、README.md、icon.png、schemas/tools.json、dist/*.whl 打入 zip；**mcp-stdio / restful-api** 为整目录打包。
2. **产物**：默认在 `out/` 下生成 `{name}-{version}.zip` 及同名 `.sha256`。zip 内顶层目录为 `{name}-{version}`。（tools 类型构建 wheel 时仍会使用插件下的 `dist/` 存放 whl，仅打包阶段把 zip 放到 `out/`。）
3. **发布**：执行 `plugin publish --user-id <user_id>`，会先打包再上传。`--market-url` 填市场服务基础地址（如 `http://localhost:8000`），CLI 会请求该地址下的 `POST /api/v1/plugins`。token 优先从 `--token` 传入，否则读环境变量或提示输入；市场地址也可用 `OPENJIUWEN_MARKET_URL`。上传时在请求头中带 `X-Checksum-SHA256` 供服务端校验。首版上传可不传 `--plugin-id`；后续发布新版本时需传 `--plugin-id <已存在的插件ID>`。**获取 plugin_id**：① 首版发布成功时终端会打印返回的 plugin_id，可复制保存；② 若未保存，执行 `plugin search <关键词>` 在市场上查到该插件，结果中会显示 plugin_id。
4. **安装/使用**：终端用户从市场下载 zip 后，解压到本地插件目录由 openJiuwen 平台加载；或由平台提供“从 zip 安装”等入口。

## Generated Plugin Structure

`plugin init <plugin-name>` generates:

```text
plugin-name/
  plugin.yaml
  README.md
  icon.png
  schemas/
    tools.json
  src/
    plugin_name/
      __init__.py
      plugin.py
```

`plugin_name` is derived from `plugin-name` by replacing `-` with `_`.

**mcp-stdio** (`plugin init demo-mcp --type mcp-stdio`) 默认目录：

```text
demo-mcp/
  plugin.yaml
  README.md
  icon.png
  src/
    demo_mcp/
      __init__.py
      mcp_server.py
```

`plugin.yaml` 中 `runtime.type` 为 `mcp-stdio`，`mcp.command` 为 `["python", "-m", "demo_mcp.mcp_server"]`。`mcp_server.py` 使用 [FastMCP](https://github.com/PrefectHQ/fastmcp) 模板，需在运行前安装：`pip install fastmcp`。入口为 `mcp = FastMCP("demo_mcp")` 与 `if __name__ == "__main__": mcp.run()`。

**restful-api**：scaffold 为 `rest_api.py` 与 `plugin.yaml` 中的 `api.base_url`，无 `schemas/` 或 `pyproject.toml`。

## Plugin Spec (MVP)

This section defines the `plugin.yaml` and `schemas/tools.json` formats used by `plugin init` and `plugin validate`.

### `plugin.yaml`

- `name`: `^[a-z][a-z0-9-]*$`
- `version`: semver
- `display_name`, `description`: non-empty string
- `runtime.type`: `tools` | `mcp-stdio` | `restful-api`
- `metadata.author`, `metadata.tags`: required
- `compatibility.python`, `compatibility.openjiuwen`: version specifiers
- `tools_schema`: required for `tools`, path `schemas/tools.json`
- `mcp`: required for `mcp-stdio` (transport, command)
- `api`: required for `restful-api` (base_url)

### `schemas/tools.json`

- `tools`: non-empty array; each tool has `name`, `description`, `input_schema`, `output_schema` (JSON Schema object type).

### Runtime Consistency

- **tools**: Tool names in `@tool(name="...")` in `plugin.py` must match `schemas/tools.json` (one-to-one).
- **mcp-stdio**: `mcp_server.py` must exist; `mcp.transport` = `stdio`, `mcp.command` non-empty array.
- **restful-api**: `rest_api.py` must exist; `api.base_url` non-empty string.
