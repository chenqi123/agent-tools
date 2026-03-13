# openjiuwen-cli

CLI utilities for OpenJiuwen plugins (MVP).

## Implemented Commands

- `plugin init`
- `plugin validate`
- `plugin pack`
- `openjiuwen plugin init` / `validate` / `pack` (compatible)

## Install

```bash
pip install -e .
```

## Tests

在仓库根目录（agent-tools）下执行，无需设置 `PYTHONPATH`（当前目录会在 `sys.path` 里，`cli` 作为子目录会被识别为包）：

```bash
python -m unittest cli.tests.test_plugin_commands -v
```

## Usage

```bash
plugin init demo-weather
plugin init demo-mcp --type mcp-stdio
plugin validate ./demo-weather
plugin pack ./demo-weather
plugin pack ./demo-weather -o dist
```

### 打包后如何使用

1. **打包**：在插件目录下执行 `plugin pack`（先会执行 `validate`，不通过则不会打 zip）。
2. **产物**：默认在插件目录下的 `dist/` 中生成 `{name}-{version}.zip`，例如 `demo-weather-0.1.0.zip`。zip 内顶层目录为 `{name}-{version}`，解压即得到标准插件目录。
3. **上传**：将该 zip 上传到插件市场；市场侧按自己的流程存储、展示。
4. **安装/使用**：终端用户从市场下载 zip 后，可解压到本地插件目录，由 OpenJiuwen 平台加载；或由平台提供“从 zip 安装”的入口（如后续实现 `plugin install <zip>`）。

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

When `--type mcp-stdio` is used, scaffold changes to:

```text
plugin-name/
  plugin.yaml
  README.md
  icon.png
  src/
    plugin_name/
      __init__.py
      mcp_server.py
```

## Plugin Spec (MVP)

This section defines the `plugin.yaml` and `schemas/tools.json` formats used by `plugin init` and `plugin validate`.

### `plugin.yaml`

- `name`: `^[a-z][a-z0-9-]*$`
- `version`: semver
- `display_name`, `description`: non-empty string
- `runtime.type`: `tools` or `mcp-stdio`
- `metadata.author`, `metadata.tags`: required
- `compatibility.python`, `compatibility.openjiuwen`: version specifiers
- `tools_schema`: required for `tools`, path `schemas/tools.json`

### `schemas/tools.json`

- `version`: `"1.0"`
- `tools`: non-empty array; each tool has `name`, `description`, `timeout_ms`, `input_schema`, `output_schema` (JSON Schema object type).

### Runtime Consistency

- Tool names in `@tool(name="...")` in `plugin.py` must exist in `schemas/tools.json`.
- For `mcp-stdio`, `mcp_server.py` must exist; `mcp.transport` must be `stdio`, `mcp.command` non-empty array.
