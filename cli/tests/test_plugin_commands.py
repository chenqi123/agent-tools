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
                """from openJiuwen.core.foundation.tool import tool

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

    def test_validate_allows_deprecated_openJiuwen_key(self) -> None:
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
        with tempfile.TemporaryDirectory() as tmp:
            plugin_root = init_plugin("pack-demo", Path(tmp))
            out_dir = Path(tmp) / "out"
            zip_path = pack_plugin(plugin_root, out_dir)
            self.assertTrue(zip_path.exists())
            self.assertEqual(zip_path.name, "pack-demo-0.1.0.zip")
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
            self.assertTrue(any("plugin.yaml" in n for n in names))
            self.assertTrue(any("pack-demo-0.1.0" in n for n in names))

    def test_pack_fails_when_plugin_yaml_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "empty"
            root.mkdir(parents=True)
            with self.assertRaises(ValueError) as ctx:
                pack_plugin(root)
            self.assertIn("plugin.yaml", str(ctx.exception))

    def test_pack_does_not_run_validate(self) -> None:
        """pack 不执行完整校验，仅有 plugin.yaml 且含 name/version 即可打 zip。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "minimal"
            root.mkdir(parents=True)
            (root / "plugin.yaml").write_text(
                "name: minimal-pack\nversion: 0.1.0\n",
                encoding="utf-8",
            )
            zip_path = pack_plugin(root, Path(tmp) / "out")
            self.assertTrue(zip_path.exists())
            self.assertEqual(zip_path.name, "minimal-pack-0.1.0.zip")


if __name__ == "__main__":
    unittest.main()
