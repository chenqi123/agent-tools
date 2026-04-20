from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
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

import builder.index_builder as index_builder_module
from builder import EmbeddingIndex, IndexBuilder, load_bm25_index


def _write_item_dir(root: Path, name: str, description: str) -> Path:
    item_dir = root / name
    item_dir.mkdir(parents=True, exist_ok=True)
    (item_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{name} body content.\n",
        encoding="utf-8",
    )
    return item_dir


def _zip_item_dir(item_dir: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in item_dir.rglob("*"):
            archive.write(path, arcname=str(path.relative_to(item_dir.parent)))
    return zip_path


def _fake_build_tree(*, skills_dir, output_path, verbose=False, show_tree=False, generate_html=True, display_skills_dir=None):
    skills_root = Path(skills_dir)
    nodes = [{"cid": "development", "type": "branch", "description": "development branch"}]
    for skill_dir in sorted(path for path in skills_root.iterdir() if path.is_dir()):
        worker_id = skill_dir.name
        nodes.append(
            {
                "cid": f"development.{worker_id}",
                "type": "leaf",
                "description": f"{worker_id} description",
                "worker_id": worker_id,
            }
        )
    output_path = Path(output_path)
    output_path.write_text(
        "nodes:\n"
        + "\n".join(
            [
                f"  - cid: {node['cid']}\n"
                f"    type: {node['type']}\n"
                f"    description: {node['description']}"
                + (f"\n    worker_id: {node['worker_id']}" if "worker_id" in node else "")
                for node in nodes
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    if generate_html:
        output_path.with_suffix(".html").write_text("<html></html>", encoding="utf-8")
    return {"nodes": nodes}


class _FakeEmbeddingClient:
    model = "fake-embedding-model"

    def embed_text(self, text: str):
        return [1.0, 0.0]

    def embed_texts(self, texts, *, batch_size: int = 64):
        return [[1.0, 0.0] for _ in texts]


class _FakeObsClient:
    def __init__(self, source_zip: Path) -> None:
        self._source_zip = source_zip
        self.uploads: list[tuple[str, str]] = []

    def download_file(self, bucket: str, key: str, destination: str) -> None:
        Path(destination).write_bytes(self._source_zip.read_bytes())

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:  # noqa: N803
        self.uploads.append((Bucket, Key))


class IndexBuilderTests(unittest.TestCase):
    def test_build_writes_tree_bm25_embedding_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alpha = _write_item_dir(root, "alpha", "alpha description")
            beta = _write_item_dir(root, "beta", "beta description")
            output_dir = root / "index"

            fake_embedding_index = EmbeddingIndex(model_name="fake-embedding-model", dimensions=2, records=())
            with patch.object(index_builder_module, "build_tree", side_effect=_fake_build_tree):
                with patch.object(index_builder_module, "create_openai_embedding_client", return_value=_FakeEmbeddingClient()):
                    with patch.object(index_builder_module, "build_embedding_index", return_value=fake_embedding_index):
                        result = IndexBuilder.build([str(alpha), str(beta)], output_dir, item_type="skill")

            self.assertEqual(result, (output_dir / "skills").resolve())
            self.assertTrue((result / "tree_index.yaml").exists())
            self.assertTrue((result / "tree_index.html").exists())
            self.assertTrue((result / "catalog.jsonl").exists())
            self.assertTrue((result / "embedding_records.jsonl").exists())
            self.assertTrue((result / "embedding_index.json").exists())
            self.assertTrue((result / "bm25_index.json").exists())
            self.assertTrue((result / "manifest.json").exists())

            manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["count"], 2)
            self.assertEqual(manifest["item_type"], "skill")
            self.assertEqual(manifest["source_stats"]["local_dir"], 2)

            catalog_lines = (result / "catalog.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(catalog_lines), 2)
            embedding_lines = [
                json.loads(line)
                for line in (result / "embedding_records.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(
                [item["text"] for item in embedding_lines],
                [
                    "alpha\nalpha description",
                    "beta\nbeta description",
                ],
            )
            bm25_index = load_bm25_index(result / "bm25_index.json")
            self.assertEqual(len(bm25_index.documents), 2)

    def test_plugin_build_supports_local_zip_and_obs_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plugin_dir = _write_item_dir(root, "demo-plugin", "plugin description")
            remote_plugin_dir = _write_item_dir(root, "demo-plugin-remote", "plugin remote description")
            local_zip = _zip_item_dir(plugin_dir, root / "demo-plugin.zip")
            remote_zip = _zip_item_dir(remote_plugin_dir, root / "demo-plugin-remote.zip")
            output_dir = root / "index"
            fake_embedding_index = EmbeddingIndex(model_name="fake-embedding-model", dimensions=2, records=())

            with patch.object(index_builder_module, "build_tree", side_effect=_fake_build_tree):
                with patch.object(index_builder_module, "create_openai_embedding_client", return_value=_FakeEmbeddingClient()):
                    with patch.object(index_builder_module, "build_embedding_index", return_value=fake_embedding_index):
                        with patch.object(index_builder_module, "_create_obs_s3_client", return_value=_FakeObsClient(remote_zip)):
                            result = IndexBuilder.build(
                                [
                                    str(local_zip),
                                    "obs://openjiuwen-market-test/plugins/demo.zip",
                                ],
                                output_dir,
                                item_type="plugin",
                            )

            self.assertEqual(result, (output_dir / "plugins").resolve())
            manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["item_type"], "plugin")
            self.assertEqual(manifest["source_stats"]["local_zip"], 1)
            self.assertEqual(manifest["source_stats"]["obs_zip"], 1)

    def test_build_uploads_artifacts_when_output_is_obs_uri(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alpha = _write_item_dir(root, "alpha", "alpha description")
            fake_embedding_index = EmbeddingIndex(model_name="fake-embedding-model", dimensions=2, records=())
            fake_obs = _FakeObsClient(root / "unused.zip")
            with patch.object(index_builder_module, "build_tree", side_effect=_fake_build_tree):
                with patch.object(index_builder_module, "create_openai_embedding_client", return_value=_FakeEmbeddingClient()):
                    with patch.object(index_builder_module, "build_embedding_index", return_value=fake_embedding_index):
                        with patch.object(index_builder_module, "_create_obs_s3_client", return_value=fake_obs):
                            output = IndexBuilder.build([str(alpha)], "obs://bucket/plugins/index", item_type="skill")
            self.assertEqual(output, "obs://bucket/plugins/index/skills")
            uploaded_keys = [item[1] for item in fake_obs.uploads]
            self.assertIn("plugins/index/skills/manifest.json", uploaded_keys)

    def test_obs_upload_retries_with_toggled_payload_signing_on_sha256_mismatch(self) -> None:
        class _FakeMismatchError(Exception):
            def __init__(self) -> None:
                super().__init__("XAmzContentSHA256Mismatch")
                self.response = {"Error": {"Code": "XAmzContentSHA256Mismatch"}}

        class _FailingClient:
            def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:  # noqa: N803
                raise _FakeMismatchError()

        class _SuccessClient:
            def __init__(self) -> None:
                self.uploads: list[tuple[str, str]] = []

            def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:  # noqa: N803
                self.uploads.append((Bucket, Key))

        with tempfile.TemporaryDirectory() as tmpdir:
            local_dir = Path(tmpdir) / "skills"
            local_dir.mkdir(parents=True, exist_ok=True)
            (local_dir / "manifest.json").write_text("{}", encoding="utf-8")

            success = _SuccessClient()
            with patch.object(index_builder_module, "_create_obs_s3_client", side_effect=[_FailingClient(), success]) as mocked:
                index_builder_module._upload_local_dir_to_obs(local_dir, "obs://bucket/index/skills")

            self.assertEqual(len(success.uploads), 1)
            self.assertEqual(success.uploads[0][1], "index/skills/manifest.json")
            self.assertEqual(mocked.call_count, 2)

    def test_obs_upload_retries_on_virtual_host_domain_required(self) -> None:
        class _VirtualHostRequiredError(Exception):
            def __init__(self) -> None:
                super().__init__("VirtualHostDomainRequired")
                self.response = {"Error": {"Code": "VirtualHostDomainRequired"}}

        class _FailingClient:
            def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:  # noqa: N803
                raise _VirtualHostRequiredError()

        class _SuccessClient:
            def __init__(self) -> None:
                self.uploads: list[tuple[str, str]] = []

            def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:  # noqa: N803
                self.uploads.append((Bucket, Key))

        with tempfile.TemporaryDirectory() as tmpdir:
            local_dir = Path(tmpdir) / "skills"
            local_dir.mkdir(parents=True, exist_ok=True)
            (local_dir / "manifest.json").write_text("{}", encoding="utf-8")

            success = _SuccessClient()
            with patch.object(index_builder_module, "_create_obs_s3_client", side_effect=[_FailingClient(), success]) as mocked:
                index_builder_module._upload_local_dir_to_obs(local_dir, "obs://bucket/index/skills")

            self.assertEqual(len(success.uploads), 1)
            self.assertEqual(success.uploads[0][1], "index/skills/manifest.json")
            self.assertEqual(mocked.call_count, 2)



    def test_extract_zip_accepts_deeply_nested_skill_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            zip_path = root / "nested.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("pkg/v1/demo-skill/SKILL.md", "# demo")
                archive.writestr("pkg/v1/demo-skill/metadata.json", "{}")

            extracted = index_builder_module._extract_item_zip(zip_path, root / "out")
            self.assertTrue((extracted / "SKILL.md").exists())
            self.assertTrue(str(extracted).endswith("pkg/v1/demo-skill"))

    def test_extract_zip_rejects_multiple_skill_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            zip_path = root / "multi.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("a/SKILL.md", "# a")
                archive.writestr("b/SKILL.md", "# b")

            with self.assertRaisesRegex(ValueError, "multiple SKILL.md roots"):
                index_builder_module._extract_item_zip(zip_path, root / "out")

    def test_obs_client_uses_obs_compatible_s3v4_config(self) -> None:
        boto3_module = types.ModuleType("boto3")
        botocore_module = types.ModuleType("botocore")
        botocore_config_module = types.ModuleType("botocore.config")

        captured_kwargs = {}

        class _FakeConfig:
            def __init__(self, *, signature_version=None, s3=None):
                self.signature_version = signature_version
                self.s3 = dict(s3 or {})

        def _fake_client(*args, **kwargs):
            captured_kwargs.update(kwargs)
            return object()

        boto3_module.client = _fake_client  # type: ignore[attr-defined]
        botocore_config_module.Config = _FakeConfig  # type: ignore[attr-defined]

        with patch.dict(
            "sys.modules",
            {
                "boto3": boto3_module,
                "botocore": botocore_module,
                "botocore.config": botocore_config_module,
            },
            clear=False,
        ):
            with patch.dict(
                "os.environ",
                {
                    "MARKET_S3_ENDPOINT": "https://obs.ap-southeast-1.myhuaweicloud.com",
                    "MARKET_S3_ACCESS_KEY": "ak",
                    "MARKET_S3_SECRET_KEY": "sk",
                    "MARKET_S3_REGION": "ap-southeast-1",
                },
                clear=False,
            ):
                index_builder_module._create_obs_s3_client()

        self.assertEqual(captured_kwargs["endpoint_url"], "https://obs.ap-southeast-1.myhuaweicloud.com")
        self.assertEqual(captured_kwargs["region_name"], "ap-southeast-1")
        self.assertTrue(captured_kwargs["use_ssl"])
        cfg = captured_kwargs["config"]
        self.assertEqual(getattr(cfg, "signature_version", None), "s3v4")
        self.assertEqual(cfg.s3.get("addressing_style"), "virtual")
        self.assertFalse(cfg.s3.get("payload_signing_enabled"))

    def test_obs_client_can_disable_payload_signing_via_env(self) -> None:
        boto3_module = types.ModuleType("boto3")
        botocore_module = types.ModuleType("botocore")
        botocore_config_module = types.ModuleType("botocore.config")
        captured_kwargs = {}

        class _FakeConfig:
            def __init__(self, *, signature_version=None, s3=None):
                self.signature_version = signature_version
                self.s3 = dict(s3 or {})

        def _fake_client(*args, **kwargs):
            captured_kwargs.update(kwargs)
            return object()

        boto3_module.client = _fake_client  # type: ignore[attr-defined]
        botocore_config_module.Config = _FakeConfig  # type: ignore[attr-defined]

        with patch.dict(
            "sys.modules",
            {
                "boto3": boto3_module,
                "botocore": botocore_module,
                "botocore.config": botocore_config_module,
            },
            clear=False,
        ):
            with patch.dict(
                "os.environ",
                {
                    "MARKET_S3_ENDPOINT": "https://obs.ap-southeast-1.myhuaweicloud.com",
                    "MARKET_S3_ACCESS_KEY": "ak",
                    "MARKET_S3_SECRET_KEY": "sk",
                    "MARKET_S3_PAYLOAD_SIGNING_ENABLED": "false",
                },
                clear=False,
            ):
                index_builder_module._create_obs_s3_client()

        cfg = captured_kwargs["config"]
        self.assertFalse(cfg.s3.get("payload_signing_enabled"))

    def test_add_and_delete_rebuild_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alpha = _write_item_dir(root, "alpha", "alpha description")
            beta = _write_item_dir(root, "beta", "beta description")
            gamma = _write_item_dir(root, "gamma", "gamma description")

            base_dir = root / "base-index"
            add_dir = root / "add-index"
            delete_dir = root / "delete-index"
            fake_embedding_index = EmbeddingIndex(model_name="fake-embedding-model", dimensions=2, records=())

            with patch.object(index_builder_module, "build_tree", side_effect=_fake_build_tree):
                with patch.object(index_builder_module, "create_openai_embedding_client", return_value=_FakeEmbeddingClient()):
                    with patch.object(index_builder_module, "build_embedding_index", return_value=fake_embedding_index):
                        IndexBuilder.build([str(alpha), str(beta)], base_dir, item_type="skill")
                        IndexBuilder.add([str(gamma)], base_dir, add_dir, item_type="skill")
                        IndexBuilder.delete([str(beta)], add_dir, delete_dir, item_type="skill")

            add_manifest = json.loads((add_dir / "skills" / "manifest.json").read_text(encoding="utf-8"))
            delete_manifest = json.loads((delete_dir / "skills" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(add_manifest["item_paths"]), 3)
            self.assertEqual(len(delete_manifest["item_paths"]), 2)
            self.assertIn(str(alpha.resolve()), delete_manifest["item_paths"])
            self.assertIn(str(gamma.resolve()), delete_manifest["item_paths"])


if __name__ == "__main__":
    unittest.main()
