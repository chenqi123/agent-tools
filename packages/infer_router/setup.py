#!/usr/bin/env python3
"""Setup script for openjiuwentools-infer-router."""

import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_ext import build_ext
from setuptools.command.develop import develop
from setuptools.command.install_lib import install_lib


def build_cpp_library():
    """Build the C++ shared library and copy to proper locations."""
    csrc_dir = Path(__file__).parent / "csrc"
    build_dir = csrc_dir / "build"
    lib_dir = csrc_dir / "lib"

    # Create directories
    build_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    # Run CMake to configure and build
    cmake_cmd = ["cmake", "-S", str(csrc_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]

    print(f"Running: {' '.join(cmake_cmd)}")
    subprocess.run(cmake_cmd, check=True)

    make_cmd = ["make", "-C", str(build_dir), "-j4"]
    print(f"Running: {' '.join(make_cmd)}")
    subprocess.run(make_cmd, check=True)

    # Copy .so file from build to lib directory
    lib_ext = ".dll" if sys.platform == "win32" else ".so"
    src_lib = build_dir / f"libinfer_router{lib_ext}"

    if src_lib.exists():
        dst_lib = lib_dir / f"libinfer_router{lib_ext}"
        shutil.copy(src_lib, dst_lib)
        print(f"Copied {src_lib} to {dst_lib}")

        # Also copy to the Python package directory for editable install
        pkg_dir = (
            Path(__file__).parent
            / "src"
            / "openjiuwentools"
            / "infer_router"
            / "plugins"
            / "scorers"
        )
        pkg_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(src_lib, pkg_dir / f"libinfer_router{lib_ext}")
        print(f"Copied {src_lib} to {pkg_dir}")
    else:
        raise RuntimeError(f"Error: {src_lib} not found!")


class BuildCppExtension(build_ext):
    """Custom build command to compile C++ shared library."""

    def run(self):
        build_cpp_library()


class InstallLibWithCpp(install_lib):
    """Custom install command to include C++ library."""

    def run(self):
        super().run()

        csrc_dir = Path(__file__).parent / "csrc"
        lib_dir = csrc_dir / "lib"
        lib_ext = ".dll" if sys.platform == "win32" else ".so"
        lib_file = lib_dir / f"libinfer_router{lib_ext}"

        if lib_file.exists():
            # Copy to the installed package directory
            target_dir = (
                Path(self.install_dir) / "openjiuwentools" / "infer_router" / "plugins" / "scorers"
            )
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(lib_file, target_dir / lib_file.name)
            self.announce(f"Installed {lib_file.name} to {target_dir}", level=1)
        else:
            self.warn(f"Warning: {lib_file} not found!")


class DevelopWithCpp(develop):
    """Custom develop command to build C++ library for editable install."""

    def run(self):
        build_cpp_library()
        super().run()


# Build the library when setup.py is imported (for uv/pip editable install)
# This ensures the library is built before any installation happens
try:
    # Only build if not already built (check if lib exists)
    csrc_dir = Path(__file__).parent / "csrc"
    lib_dir = csrc_dir / "lib"
    lib_ext = ".dll" if sys.platform == "win32" else ".so"
    lib_file = lib_dir / f"libinfer_router{lib_ext}"

    if not lib_file.exists():
        build_cpp_library()
    else:
        print(f"Library already exists: {lib_file}")
except (OSError, subprocess.CalledProcessError) as e:
    print(f"Warning: Failed to build C++ library: {e}")


setup(
    cmdclass={
        "build_ext": BuildCppExtension,
        "install_lib": InstallLibWithCpp,
        "develop": DevelopWithCpp,
    },
)
