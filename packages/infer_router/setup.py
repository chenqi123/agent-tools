#!/usr/bin/env python3
"""Setup script for openjiuwentools-infer-router with Go native extension build support."""

import os
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.editable_wheel import editable_wheel

GO_PROJECTS = {
    "scorers": {
        "source_files": ["scorers.go", "composite_scorer.go"],
        "output_lib": "libscorers.so",
        "src_dir": "src/openjiuwentools/infer_router/plugins/scorers",
    },
    "prefix_cache": {
        "source_files": ["kv_indexer.go"],
        "output_lib": "libprefix_cache.so",
        "src_dir": "src/openjiuwentools/infer_router/plugins/scorers",
    },
}


def needs_rebuild(project_dir, source_files, output_lib):
    """检查是否需要重新编译 Go 库."""
    lib_path = project_dir / output_lib

    if not lib_path.exists():
        return True

    lib_mtime = lib_path.stat().st_mtime

    for src in source_files:
        src_path = project_dir / src
        if src_path.exists() and src_path.stat().st_mtime > lib_mtime:
            return True

    return False


def build_go_library(project_dir, source_files, output_lib):
    """Build a Go shared library."""
    print(f"=== Building {output_lib} ===")

    try:
        result = subprocess.run(
            ["go", "version"], cwd=project_dir, capture_output=True, text=True, check=True
        )
        print(f"Go version: {result.stdout.strip()}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Error: Go is not installed or not accessible: {e}")
        print("Please install Go >= 1.20 to build native extensions.")
        return False

    try:
        print("Running go mod download...")
        subprocess.run(
            ["go", "mod", "download"], cwd=project_dir, capture_output=True, text=True, check=True
        )

        print(f"Building {output_lib}...")
        result = subprocess.run(
            [
                "go",
                "build",
                "-buildmode=c-shared",
                "-o",
                output_lib,
            ]
            + source_files,
            cwd=project_dir,
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "CGO_ENABLED": "1"},
        )
        if result.stdout:
            print(result.stdout)

        lib_path = project_dir / output_lib
        if lib_path.exists():
            print(f"✓ Successfully built {lib_path}")
            return True
        else:
            print(f"Warning: {output_lib} was not created")
            return False

    except subprocess.CalledProcessError as e:
        print(f"Warning building Go library: {e}")
        if e.stderr:
            for line in e.stderr.strip().split("\n")[:10]:
                print(f"  {line}")
            if len(e.stderr.strip().split("\n")) > 10:
                print("  ...")
        return False


def build_all_go_libraries(base_dir):
    """Build all Go shared libraries."""
    go_dir = base_dir / "go"

    for project_name, config in GO_PROJECTS.items():
        project_dir = go_dir / project_name

        if not project_dir.exists():
            print(f"Warning: Go project directory not found at {project_dir}")
            continue

        if not needs_rebuild(project_dir, config["source_files"], config["output_lib"]):
            print(f"{config['output_lib']} is up to date, skipping build")
            continue

        build_go_library(project_dir, config["source_files"], config["output_lib"])


def copy_libs_to_package(base_dir):
    """复制所有 .so 文件到 Python 包目录."""
    go_dir = base_dir / "go"

    for project_name, config in GO_PROJECTS.items():
        src_lib = go_dir / project_name / config["output_lib"]
        dst_dir = base_dir / config["src_dir"]

        if src_lib.exists() and dst_dir.exists():
            import shutil

            shutil.copy(src_lib, dst_dir)
            print(f"✓ Copied {config['output_lib']} to {dst_dir}")


class BuildPyWithGo(build_py):
    """Custom build_py command that builds Go extensions first."""

    def run(self):
        base_dir = Path(__file__).parent.resolve()
        build_all_go_libraries(base_dir)
        copy_libs_to_package(base_dir)
        super().run()


class EditableWheelWithGo(editable_wheel):
    """Custom editable_wheel command that builds Go extensions first."""

    def initialize_options(self):
        base_dir = Path(__file__).parent.resolve()
        build_all_go_libraries(base_dir)
        copy_libs_to_package(base_dir)
        super().initialize_options()

    def run(self):
        super().run()


setup(
    cmdclass={
        "build_py": BuildPyWithGo,
        "editable_wheel": EditableWheelWithGo,
    },
)
