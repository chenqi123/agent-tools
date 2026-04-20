from __future__ import annotations

import tempfile
import unittest
import types
import sys
from pathlib import Path
from unittest.mock import patch


if "rich" not in sys.modules:
    rich_module = types.ModuleType("rich")
    console_module = types.ModuleType("rich.console")
    panel_module = types.ModuleType("rich.panel")
    progress_module = types.ModuleType("rich.progress")
    tree_module = types.ModuleType("rich.tree")

    class _DummyConsole:
        def __init__(self, *args, **kwargs):
            pass

        def print(self, *args, **kwargs):
            return None

    class _DummyProgress:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def add_task(self, *args, **kwargs):
            return 1

        def advance(self, *args, **kwargs):
            return None

        def update(self, *args, **kwargs):
            return None

    class _DummyPanel:
        def __init__(self, *args, **kwargs):
            pass

    class _DummyTree:
        def __init__(self, *args, **kwargs):
            pass

        def add(self, *args, **kwargs):
            return self

    class _DummyColumn:
        def __init__(self, *args, **kwargs):
            pass

    console_module.Console = _DummyConsole
    panel_module.Panel = _DummyPanel
    tree_module.Tree = _DummyTree
    progress_module.Progress = _DummyProgress
    progress_module.SpinnerColumn = _DummyColumn
    progress_module.TextColumn = _DummyColumn
    progress_module.BarColumn = _DummyColumn
    progress_module.TaskProgressColumn = _DummyColumn

    rich_module.console = console_module
    rich_module.panel = panel_module
    rich_module.progress = progress_module
    rich_module.tree = tree_module

    sys.modules["rich"] = rich_module
    sys.modules["rich.console"] = console_module
    sys.modules["rich.panel"] = panel_module
    sys.modules["rich.progress"] = progress_module
    sys.modules["rich.tree"] = tree_module

from finder.retriever import Retriever


class RetrieverItemTypeTests(unittest.TestCase):
    def test_from_index_resolves_typed_index_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plugin_dir = root / "plugins"
            plugin_dir.mkdir(parents=True, exist_ok=True)
            (plugin_dir / "manifest.json").write_text("{}", encoding="utf-8")

            with patch("finder.retriever.load_finder_index") as mocked_load:
                mocked_load.return_value = object()
                with patch("finder.retriever._build_default_llm", return_value=(None, "")):
                    with patch("finder.retriever._build_default_embedding_client", return_value=None):
                        Retriever.from_index(root, item_type="plugin")

            self.assertEqual(mocked_load.call_count, 1)
            called_path = Path(mocked_load.call_args.args[0]).resolve()
            self.assertEqual(called_path, plugin_dir.resolve())

    def test_from_index_keeps_obs_uri_and_appends_typed_suffix(self) -> None:
        with patch("finder.retriever.load_finder_index") as mocked_load:
            mocked_load.return_value = object()
            with patch("finder.retriever._build_default_llm", return_value=(None, "")):
                with patch("finder.retriever._build_default_embedding_client", return_value=None):
                    Retriever.from_index("obs://bucket/index", item_type="plugin")
        self.assertEqual(mocked_load.call_args.args[0], "obs://bucket/index/plugins")


if __name__ == "__main__":
    unittest.main()
