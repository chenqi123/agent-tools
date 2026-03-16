from __future__ import annotations

import json
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cli.logging_config import get_logger

logger = get_logger(__name__)

NAME_PATTERN = re.compile(r"^[a-z][a-z0-9-]*$")
SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
TOOL_NAME_PATTERN = re.compile(r'@tool\([^)]*name\s*=\s*["\']([a-z][a-z0-9-]*)["\']', re.DOTALL)
PYTHON_SPEC_PART_PATTERN = re.compile(r"^(<=|>=|<|>|==|!=|~=)\s*\d+(?:\.\d+){1,2}(?:[A-Za-z0-9._-]*)$")
OPENJIUWEN_SPEC_PART_PATTERN = re.compile(r"^(<=|>=|<|>|==|!=|~=)\s*\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
SUPPORTED_PLUGIN_TYPES = {"tools", "mcp-stdio"}
# tools 类型下 plugin.yaml 的 tools_schema 约定路径
TOOLS_SCHEMA_PATH = "schemas/tools.json"


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str]
    warnings: list[str]


def init_plugin(plugin_name: str, base_path: Path, force: bool = False, plugin_type: str = "tools") -> Path:
    if not NAME_PATTERN.match(plugin_name):
        raise ValueError("plugin name must match ^[a-z][a-z0-9-]*$")
    if plugin_type not in SUPPORTED_PLUGIN_TYPES:
        supported = ", ".join(sorted(SUPPORTED_PLUGIN_TYPES))
        raise ValueError(f"plugin type must be one of: {supported}")

    plugin_root = (base_path / plugin_name).resolve()
    if plugin_root.exists() and any(plugin_root.iterdir()) and not force:
        raise FileExistsError(f"{plugin_root} already exists and is not empty. Use --force to continue.")

    package_name = plugin_name.replace("-", "_")
    package_dir = plugin_root / "src" / package_name
    schemas_dir = plugin_root / "schemas"

    dirs = [package_dir]
    if plugin_type == "tools":
        dirs.append(schemas_dir)
    for path in dirs:
        path.mkdir(parents=True, exist_ok=True)

    (plugin_root / "README.md").write_text(
        _render_readme(plugin_name, plugin_type),
        encoding="utf-8",
    )
    (plugin_root / "icon.png").write_bytes(b"")
    (package_dir / "__init__.py").write_text(
        '"""Plugin package."""\n',
        encoding="utf-8",
    )
    if plugin_type == "tools":
        (package_dir / "plugin.py").write_text(
            _render_plugin_impl(plugin_name, package_name),
            encoding="utf-8",
        )
        (schemas_dir / "tools.json").write_text(
            json.dumps(_default_tools_schema(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        (package_dir / "mcp_server.py").write_text(
            _render_mcp_stdio_impl(plugin_name, package_name),
            encoding="utf-8",
        )
    (plugin_root / "plugin.yaml").write_text(
        yaml.safe_dump(
            _default_plugin_yaml(plugin_name, plugin_type, package_name),
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return plugin_root


def validate_plugin(plugin_path: Path) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    root = plugin_path.resolve()
    if not root.exists():
        return ValidationResult(False, [f"plugin path not found: {root}"], warnings)

    required_entries = [
        "plugin.yaml",
        "README.md",
        "icon.png",
        "src",
    ]
    plugin_yaml_path = root / "plugin.yaml"
    plugin_data: dict[str, Any] | None = None
    if plugin_yaml_path.exists():
        plugin_data = _load_yaml(plugin_yaml_path, errors)

    runtime_type = _runtime_type(plugin_data)
    if runtime_type != "mcp-stdio":
        required_entries.append("schemas/tools.json")

    for rel in required_entries:
        if not (root / rel).exists():
            errors.append(f"missing required entry: {rel}")

    tools_rel = "schemas/tools.json"
    tools_schema_path = root / tools_rel
    tools_data: dict[str, Any] | None = None
    if runtime_type != "mcp-stdio" and tools_schema_path.exists():
        tools_data = _load_json(tools_schema_path, errors)

    if plugin_data is not None:
        _validate_plugin_yaml(plugin_data, root, errors, warnings)

    if tools_data is not None and runtime_type != "mcp-stdio":
        _validate_tools_json(tools_data, errors)
        _validate_tool_names_consistency(plugin_data, tools_data, root, errors, warnings)

    return ValidationResult(ok=not errors, errors=errors, warnings=warnings)


_PACK_IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", ".eggs", "dist"}
_PACK_IGNORE_SUFFIXES = (".pyc", ".pyo", ".egg-info")


def pack_plugin(plugin_path: Path, output_dir: Path | None = None) -> Path:
    """将插件目录打成 zip，便于上传或分发。不执行校验，建议先运行 plugin validate。"""
    root = plugin_path.resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"plugin path not found or not a directory: {root}")

    plugin_yaml_path = root / "plugin.yaml"
    if not plugin_yaml_path.exists():
        raise ValueError("plugin.yaml not found")
    plugin_data = yaml.safe_load(plugin_yaml_path.read_text(encoding="utf-8"))
    if not isinstance(plugin_data, dict):
        raise ValueError("plugin.yaml must be an object")
    name = plugin_data.get("name")
    version = plugin_data.get("version")
    if not isinstance(name, str) or not isinstance(version, str):
        raise ValueError("plugin.yaml name and version required")

    out = (output_dir or (root / "dist")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    zip_name = f"{name}-{version}.zip"
    zip_path = out / zip_name

    prefix = f"{name}-{version}"

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fpath in root.rglob("*"):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(root)
            parts = rel.parts
            if any(p in _PACK_IGNORE_DIRS or p.endswith(".egg-info") for p in parts):
                continue
            if fpath.suffix in _PACK_IGNORE_SUFFIXES:
                continue
            arcname = str(Path(prefix) / rel).replace("\\", "/")
            zf.write(fpath, arcname)

    return zip_path


PUBLISH_API_PATH = "/api/v1/plugin"

def _strip_version_prefix(version: str) -> str:
    """去掉版本号前的 v/V，与 plugin.yaml 及市场 SemVer 约定一致。"""
    s = version.strip()
    if len(s) > 1 and s[0] in ("v", "V"):
        return s[1:].strip()
    return s


class PublishError(Exception):
    """发布失败：网络或市场返回错误。"""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code  # 0 表示本地/网络错误
        self.detail = detail
        super().__init__(f"{detail} (status={status_code})")


def _publish_error_detail(resp) -> str:
    """从市场错误响应中取可读信息：优先 message，其次 detail。"""
    try:
        j = resp.json()
        if not isinstance(j, dict):
            return resp.text or f"HTTP {resp.status_code}"
        for key in ("message", "detail"):
            val = j.get(key)
            if val is None:
                continue
            if isinstance(val, str) and val.strip():
                return val
            if isinstance(val, list) and val:
                return "; ".join(str(x) for x in val)
        if j.get("error"):
            return str(j["error"])
    except Exception:
        pass
    return resp.text or f"HTTP {resp.status_code}"


def publish_plugin(
    plugin_path: Path,
    market_url: str,
    token: str,
    space_id: str,
    *,
    plugin_id: str | None = None,
    plugin_version: str | None = None,
    version_desc: str | None = None,
    force: bool = False,
) -> dict:
    """
    对 plugin_path 执行 pack 得到 zip，再 POST 到 market 上传接口。
    使用 Authorization: Bearer {token}，表单字段与 market 约定一致。
    成功返回市场响应 data 字典；失败抛出 PublishError。
    """
    import requests

    root = plugin_path.resolve()
    if not root.exists():
        raise PublishError(400, f"plugin path not found: {root}")
    if not root.is_dir():
        raise PublishError(400, f"plugin path must be a directory: {root}")

    base = market_url.rstrip("/")
    url = f"{base}{PUBLISH_API_PATH}"

    with tempfile.TemporaryDirectory(prefix="openjiuwen_publish_") as tmp:
        out_dir = Path(tmp)
        zip_path = pack_plugin(root, out_dir)

        with open(zip_path, "rb") as f:
            files = {"file": (zip_path.name, f, "application/zip")}
            data = {
                "space_id": space_id,
                "force": "true" if force else "false",
            }
            if plugin_id is not None:
                data["plugin_id"] = plugin_id
            if plugin_version is not None:
                data["plugin_version"] = _strip_version_prefix(plugin_version)
            if version_desc is not None:
                data["version_desc"] = version_desc

            headers = {"Authorization": f"Bearer {token}"}

            try:
                resp = requests.post(url, data=data, files=files, headers=headers, timeout=60)
            except requests.RequestException as e:
                logger.error("publish request failed: %s", e)
                raise PublishError(0, f"network error: {e}") from e

        if not resp.ok:
            detail = _publish_error_detail(resp)
            logger.error("publish failed %s: %s", resp.status_code, detail)
            raise PublishError(resp.status_code, detail)

    body = resp.json()
    if isinstance(body, dict) and "data" in body:
        return body["data"]
    return body


def _load_yaml(path: Path, errors: list[str]) -> dict[str, Any] | None:
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"failed to parse YAML {path}: {exc}")
        return None
    if not isinstance(loaded, dict):
        errors.append(f"YAML root must be object: {path}")
        return None
    return loaded


def _load_json(path: Path, errors: list[str]) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"failed to parse JSON {path}: {exc}")
        return None
    if not isinstance(loaded, dict):
        errors.append(f"JSON root must be object: {path}")
        return None
    return loaded


def _runtime_type(plugin_data: dict[str, Any] | None) -> str:
    if not isinstance(plugin_data, dict):
        return "tools"
    runtime = plugin_data.get("runtime")
    if not isinstance(runtime, dict):
        return "tools"
    runtime_type = runtime.get("type")
    if isinstance(runtime_type, str) and runtime_type in SUPPORTED_PLUGIN_TYPES:
        return runtime_type
    return "tools"


def _find_package_dir(root: Path, plugin_name: str) -> Path | None:
    pkg_candidates = [root / "src" / plugin_name, root / "src" / plugin_name.replace("-", "_")]
    return next((p for p in pkg_candidates if p.exists()), None)


def _is_specifier_set(value: str, part_pattern: re.Pattern[str]) -> bool:
    parts = [p.strip() for p in value.split(",")]
    if not parts or any(not p for p in parts):
        return False
    return all(part_pattern.match(part) for part in parts)


def _validate_plugin_yaml(
    plugin_data: dict[str, Any],
    root: Path,
    errors: list[str],
    warnings: list[str],
) -> None:
    runtime_type = _runtime_type(plugin_data)
    expected_tools_path = TOOLS_SCHEMA_PATH
    name = plugin_data.get("name")
    if not isinstance(name, str) or not NAME_PATTERN.match(name):
        errors.append("plugin.yaml name must match ^[a-z][a-z0-9-]*$")

    version = plugin_data.get("version")
    if not isinstance(version, str) or not SEMVER_PATTERN.match(version):
        errors.append("plugin.yaml version must be semver, e.g. 1.2.3")

    display_name = plugin_data.get("display_name")
    if not isinstance(display_name, str) or not display_name.strip():
        errors.append("plugin.yaml display_name must be non-empty string")

    description = plugin_data.get("description")
    if not isinstance(description, str) or not description.strip():
        errors.append("plugin.yaml description must be non-empty string")

    runtime = plugin_data.get("runtime")
    if not isinstance(runtime, dict):
        errors.append("plugin.yaml runtime must be object")
    else:
        declared_type = runtime.get("type")
        if declared_type not in SUPPORTED_PLUGIN_TYPES:
            supported = ", ".join(sorted(SUPPORTED_PLUGIN_TYPES))
            errors.append(f"runtime.type must be one of: {supported}")

    metadata = plugin_data.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("plugin.yaml metadata must be object")
    else:
        author = metadata.get("author")
        if not isinstance(author, str) or not author.strip():
            errors.append("metadata.author must be non-empty string")
        tags = metadata.get("tags")
        if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
            errors.append("metadata.tags must be array of non-empty strings")

    compatibility = plugin_data.get("compatibility")
    if not isinstance(compatibility, dict):
        errors.append("plugin.yaml compatibility must be object")
    else:
        py_compat = compatibility.get("python")
        if not isinstance(py_compat, str) or not _is_specifier_set(py_compat, PYTHON_SPEC_PART_PATTERN):
            errors.append("compatibility.python must be version specifiers, e.g. '>=3.11, <3.14'")

        openjiuwen = compatibility.get("openjiuwen")
        legacy_openjiuwen = compatibility.get("openJiuwen")
        agent_core = compatibility.get("agent_core")
        if openjiuwen is None and legacy_openjiuwen is not None:
            warnings.append("compatibility.openJiuwen is deprecated; use compatibility.openjiuwen instead")
            openjiuwen = legacy_openjiuwen
        if openjiuwen is None and agent_core is not None:
            warnings.append("compatibility.agent_core is deprecated; use compatibility.openjiuwen instead")
            openjiuwen = agent_core

        if openjiuwen is None:
            warnings.append("compatibility.openjiuwen is optional; omit if not applicable")
        elif not isinstance(openjiuwen, str) or not _is_specifier_set(openjiuwen, OPENJIUWEN_SPEC_PART_PATTERN):
            errors.append("compatibility.openjiuwen must be semver specifiers, e.g. '>=0.1.0, <0.2.0'")

    if runtime_type == "tools":
        tools_schema = plugin_data.get("tools_schema")
        if tools_schema is None:
            warnings.append(f"plugin.yaml tools_schema missing, defaulting to {expected_tools_path}")
        elif not isinstance(tools_schema, str):
            errors.append("plugin.yaml tools_schema must be string path")
        elif tools_schema != expected_tools_path:
            errors.append(f"plugin.yaml tools_schema must be '{expected_tools_path}'")
        elif not (root / tools_schema).exists():
            errors.append(f"tools schema file not found: {tools_schema}")
    else:
        mcp_data = plugin_data.get("mcp")
        if not isinstance(mcp_data, dict):
            errors.append("plugin.yaml mcp must be object for mcp-stdio type")
        else:
            if mcp_data.get("transport") != "stdio":
                errors.append("mcp.transport must be 'stdio'")
            command = mcp_data.get("command")
            if (
                not isinstance(command, list)
                or not command
                or not all(isinstance(x, str) and x.strip() for x in command)
            ):
                errors.append("mcp.command must be non-empty string array")

    if isinstance(name, str) and NAME_PATTERN.match(name):
        package_dir = _find_package_dir(root, name)
        if package_dir is None:
            errors.append(f"missing package directory: src/{name.replace('-', '_')}")
            return
        if not (package_dir / "__init__.py").exists():
            errors.append(f"missing required entry: {package_dir.relative_to(root) / '__init__.py'}")
        if runtime_type == "tools":
            if not (package_dir / "plugin.py").exists():
                errors.append(f"missing required entry: {package_dir.relative_to(root) / 'plugin.py'}")
        else:
            if not (package_dir / "mcp_server.py").exists():
                errors.append(f"missing required entry: {package_dir.relative_to(root) / 'mcp_server.py'}")


def _validate_tools_json(tools_data: dict[str, Any], errors: list[str]) -> None:
    tools = tools_data.get("tools")
    if not isinstance(tools, list) or not tools:
        errors.append("tools.json tools must be non-empty array")
        return

    seen_names: set[str] = set()
    for i, tool in enumerate(tools):
        path = f"tools[{i}]"
        if not isinstance(tool, dict):
            errors.append(f"{path} must be object")
            continue

        name = tool.get("name")
        if not isinstance(name, str) or not NAME_PATTERN.match(name):
            errors.append(f"{path}.name must match ^[a-z][a-z0-9-]*$")
        elif name in seen_names:
            errors.append(f"duplicate tool name: {name}")
        else:
            seen_names.add(name)

        description = tool.get("description")
        if not isinstance(description, str) or not description.strip():
            errors.append(f"{path}.description must be non-empty string")

        timeout_ms = tool.get("timeout_ms")
        if not isinstance(timeout_ms, int) or timeout_ms <= 0:
            errors.append(f"{path}.timeout_ms must be positive integer")

        for schema_key in ("input_schema", "output_schema"):
            schema_obj = tool.get(schema_key)
            if not isinstance(schema_obj, dict):
                errors.append(f"{path}.{schema_key} must be object")
                continue
            if schema_obj.get("type") != "object":
                errors.append(f"{path}.{schema_key}.type must be 'object'")


def _validate_tool_names_consistency(
    plugin_data: dict[str, Any] | None,
    tools_data: dict[str, Any],
    root: Path,
    errors: list[str],
    warnings: list[str],
) -> None:
    if not isinstance(plugin_data, dict):
        return
    plugin_name = plugin_data.get("name")
    if not isinstance(plugin_name, str) or not NAME_PATTERN.match(plugin_name):
        return

    package_path = root / "src" / plugin_name / "plugin.py"
    fallback_path = root / "src" / plugin_name.replace("-", "_") / "plugin.py"
    plugin_py = package_path if package_path.exists() else fallback_path
    if not plugin_py.exists():
        return

    tools = tools_data.get("tools")
    if not isinstance(tools, list):
        return

    schema_tool_names = {t["name"] for t in tools if isinstance(t.get("name"), str)}

    text = plugin_py.read_text(encoding="utf-8")
    code_tool_names = set(TOOL_NAME_PATTERN.findall(text))
    if not code_tool_names:
        warnings.append(f"no @tool(name=...) found in {plugin_py.relative_to(root)}")
        return

    missing_in_schema = sorted(code_tool_names - schema_tool_names)
    if missing_in_schema:
        errors.append(f"tools missing in schemas/tools.json: {', '.join(missing_in_schema)}")


def _default_plugin_yaml(plugin_name: str, plugin_type: str, package_name: str) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": plugin_name,
        "version": "0.1.0",
        "display_name": plugin_name.replace("-", " ").title(),
        "description": "TODO: describe your plugin",
        "runtime": {
            "type": plugin_type,
        },
        "metadata": {
            "author": "TODO: your name",
            "tags": ["demo"],
        },
        "compatibility": {
            "python": ">=3.11, <3.14",
            "openjiuwen": ">=0.1.0, <0.2.0",
        },
    }
    if plugin_type == "tools":
        base["tools_schema"] = "schemas/tools.json"
    else:
        base["mcp"] = {
            "transport": "stdio",
            "command": ["python", "-m", f"{package_name}.mcp_server"],
        }
    return base


def _default_tools_schema() -> dict[str, Any]:
    return {
        "tools": [
            {
                "name": "example",
                "description": "TODO: describe your tool",
                "timeout_ms": 10000,
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
                "output_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            }
        ],
    }


def _render_plugin_impl(plugin_name: str, package_name: str) -> str:
    return f'''"""Plugin implementation for {plugin_name}."""

from openjiuwen.core.foundation.tool import tool


@tool(
    name="example",
    description="TODO: describe your tool",
    input_params={{}},
)
def example() -> dict:
    return {{}}
'''


def _render_mcp_stdio_impl(plugin_name: str, package_name: str) -> str:
    return f'''"""MCP stdio server for {plugin_name}."""

import json
import sys


def main() -> None:
    for line in sys.stdin:
        request = line.strip()
        if not request:
            continue
        response = {{"ok": True, "plugin": "{package_name}", "echo": request}}
        sys.stdout.write(json.dumps(response) + "\\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
'''


def _render_readme(plugin_name: str, plugin_type: str) -> str:
    if plugin_type == "mcp-stdio":
        type_notes = "- `src/<package>/mcp_server.py`: MCP stdio entrypoint\n"
    else:
        type_notes = "- `schemas/tools.json`: tool definitions\n- `src/<package>/plugin.py`: tool implementation\n"
    return f"""# {plugin_name}

openjiuwen plugin scaffold.

## Structure

- `plugin.yaml`: plugin metadata and compatibility
{type_notes}"""
