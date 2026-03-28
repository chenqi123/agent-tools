from importlib.metadata import PackageNotFoundError, version

try:
    # Wheel / pip 安装后从分发元数据读取
    __version__ = version("openjiuwen-plugin")
except PackageNotFoundError:
    # 仅用源码 + PYTHONPATH、未安装时从 pyproject.toml 读取
    import tomllib
    from pathlib import Path

    __version__ = "unknown"
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if pyproject.exists():
        project_metadata = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
        package_name = project_metadata.get("name")
        version_parsed = project_metadata.get("version")
        if package_name == "openjiuwen-plugin" and version_parsed:
            __version__ = version_parsed

__all__ = ["__version__"]
