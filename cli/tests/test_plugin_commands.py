import tempfile
import unittest
import zipfile
from pathlib import Path

from cli.main import main
from cli.plugin import init_plugin, pack_plugin, validate_plugin


class PluginCommandsTest(unittest.TestCase):
    def test_init_and_validate_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("demo-plugin", Path(tmp))
            self.assertTrue((plugin_root / "schemas" / "tools.json").exists())
            self.assertTrue((plugin_root / "src" / "demo_plugin" / "plugin.py").exists())
            result = validate_plugin(plugin_root)
            self.assertTrue(result.ok, msg=f"errors: {result.errors}")

    def test_init_and_validate_mcp_stdio_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("demo-mcp", Path(tmp), plugin_type="mcp-stdio")
            self.assertFalse((plugin_root / "schemas" / "tools.json").exists())
            self.assertTrue((plugin_root / "src" / "demo_mcp" / "mcp_server.py").exists())
            result = validate_plugin(plugin_root)
            self.assertTrue(result.ok, msg=f"errors: {result.errors}")

    def test_validate_fails_with_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "broken"
            root.mkdir(parents=True)
            (root / "plugin.yaml").write_text("name: broken-plugin\nversion: 0.1.0\n", encoding="utf-8")
            result = validate_plugin(root)
            self.assertFalse(result.ok)
            self.assertGreater(len(result.errors), 0)

    def test_validate_detects_tool_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("mismatch-plugin", Path(tmp))
            plugin_py = plugin_root / "src" / "mismatch_plugin" / "plugin.py"
            plugin_py.write_text(
                """from openjiuwen.core.foundation.tool import tool

@tool(name="another-tool", description="x", input_params={})
def another_tool() -> dict:
    return {"ok": True}
""",
                encoding="utf-8",
            )
            result = validate_plugin(plugin_root)
            self.assertFalse(result.ok)
            self.assertTrue(any("another-tool" in e for e in result.errors))

    def test_validate_fails_with_invalid_compatibility_specifiers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("compat-plugin", Path(tmp))
            plugin_yaml = plugin_root / "plugin.yaml"
            content = plugin_yaml.read_text(encoding="utf-8")
            content = content.replace(">=3.11, <3.14", "3.11")
            content = content.replace(">=0.1.0, <0.2.0", "latest")
            plugin_yaml.write_text(content, encoding="utf-8")

            result = validate_plugin(plugin_root)
            self.assertFalse(result.ok)
            self.assertTrue(any("compatibility.python" in e for e in result.errors))
            self.assertTrue(any("compatibility.openjiuwen" in e for e in result.errors))

    def test_validate_allows_missing_openjiuwen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("no-openjiuwen", Path(tmp))
            plugin_yaml = plugin_root / "plugin.yaml"
            content = plugin_yaml.read_text(encoding="utf-8")
            content = "\n".join(line for line in content.splitlines() if "openjiuwen:" not in line) + "\n"
            plugin_yaml.write_text(content, encoding="utf-8")

            result = validate_plugin(plugin_root)
            self.assertTrue(result.ok, msg=f"errors: {result.errors}")

    def test_validate_allows_deprecated_agent_core_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("deprecated-agent-core", Path(tmp))
            plugin_yaml = plugin_root / "plugin.yaml"
            content = plugin_yaml.read_text(encoding="utf-8")
            content = content.replace("openjiuwen:", "agent_core:")
            plugin_yaml.write_text(content, encoding="utf-8")

            result = validate_plugin(plugin_root)
            self.assertTrue(result.ok, msg=f"errors: {result.errors}")
            self.assertTrue(any("deprecated" in w for w in result.warnings))

    def test_validate_allows_deprecated_openjiuwen_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("deprecated-openjiuwen", Path(tmp))
            plugin_yaml = plugin_root / "plugin.yaml"
            content = plugin_yaml.read_text(encoding="utf-8")
            content = content.replace("openjiuwen:", "openJiuwen:")
            plugin_yaml.write_text(content, encoding="utf-8")

            result = validate_plugin(plugin_root)
            self.assertTrue(result.ok, msg=f"errors: {result.errors}")
            self.assertTrue(any("openJiuwen is deprecated" in w for w in result.warnings))

    def test_cli_compatibility_with_openjiuwen_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = main(["plugin", "init", "demo-plugin", "--path", tmp])
            self.assertEqual(code, 0)

    def test_cli_init_with_mcp_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = main(["init", "demo-mcp", "--path", tmp, "--type", "mcp-stdio"])
            self.assertEqual(code, 0)

    def test_pack_success(self) -> None:
        """mcp-stdio 类型整目录打包，不依赖 wheel。"""
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("pack-demo", Path(tmp), plugin_type="mcp-stdio")
            out_dir = Path(tmp) / "out"
            zip_path = pack_plugin(plugin_root, out_dir)
            self.assertTrue(zip_path.exists())
            self.assertEqual(zip_path.name, "pack-demo-0.1.0.zip")
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
            self.assertTrue(any("plugin.yaml" in n for n in names))
            self.assertTrue(any("pack-demo-0.1.0" in n for n in names))

    def test_init_restful_api_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("demo-api", Path(tmp), plugin_type="restful-api")
            self.assertFalse((plugin_root / "schemas" / "tools.json").exists())
            self.assertTrue((plugin_root / "src" / "demo_api" / "rest_api.py").exists())
            result = validate_plugin(plugin_root)
            self.assertTrue(result.ok, msg=f"errors: {result.errors}")

    def test_info_reads_readme_local(self) -> None:
        """本地插件目录读取（plugin.info_plugin），非 CLI 市场接口。"""
        from cli.plugin import info_plugin
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("info-demo", Path(tmp))
            info = info_plugin(plugin_root)
            self.assertEqual(info.get("name"), "info-demo")
            self.assertEqual(info.get("version"), "0.1.0")
            self.assertIsNotNone(info.get("readme"))
            self.assertIn("info-demo", info["readme"])

    def test_info_from_market(self) -> None:
        """plugin info 从市场 GET /api/v1/plugins/{name}/version/{v} 拉取详情。"""
        from unittest.mock import patch
        from cli.main import main
        with patch("cli.market.get_plugin_detail") as m:
            m.return_value = {"name": "demo", "version": "1.0.0", "description": "A demo plugin"}
            code = main(["info", "demo", "--version", "1.0.0", "--market-url", "http://localhost:8000"])
            self.assertEqual(code, 0)
            m.assert_called_once()
            call_kw = m.call_args
            self.assertEqual(call_kw[0][1], "demo")
            self.assertEqual(call_kw[0][2], "1.0.0")

    def test_pack_tools_wheel_zip(self) -> None:
        """tools 类型：先 build wheel，zip 内仅含 plugin.yaml、tools.json、README.md、dist/*.whl。"""
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("wheel-demo", Path(tmp))
            out_dir = Path(tmp) / "out"
            zip_path = pack_plugin(plugin_root, out_dir)
            self.assertTrue(zip_path.exists())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
            self.assertTrue(any("plugin.yaml" in n for n in names))
            self.assertTrue(any("schemas/tools.json" in n for n in names))
            self.assertTrue(any("README.md" in n for n in names))
            self.assertTrue(any("dist/" in n and n.endswith(".whl") for n in names))

    def test_pack_fails_when_plugin_yaml_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "empty"
            root.mkdir(parents=True)
            with self.assertRaises(ValueError) as ctx:
                pack_plugin(root)
            self.assertIn("plugin.yaml", str(ctx.exception))

    def test_pack_fails_when_validation_fails(self) -> None:
        """pack 会先执行校验，校验不通过则不打 zip。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "minimal"
            root.mkdir(parents=True)
            (root / "plugin.yaml").write_text(
                "name: minimal-pack\nversion: 0.1.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                pack_plugin(root, Path(tmp) / "out")
            self.assertIn("validation failed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
