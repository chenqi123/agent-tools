"""Build script for openjiuwentools-infer-router."""

import os
import subprocess
import sys
from pathlib import Path


def build_go_extensions():
    """Build Go shared libraries for scorers."""
    print("=== Building Go native extensions ===")

    base_dir = Path(__file__).parent.resolve()
    scorers_dir = base_dir / "go" / "scorers"

    if not scorers_dir.exists():
        print(f"Warning: Go scorers directory not found at {scorers_dir}")
        return True

    print(f"Building Go libraries in {scorers_dir}")

    try:
        result = subprocess.run(
            ["go", "version"], cwd=scorers_dir, capture_output=True, text=True, check=True
        )
        print(f"Go version: {result.stdout.strip()}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Error: Go is not installed or not accessible: {e}")
        print("Please install Go >= 1.20 to build native extensions.")
        print("Python fallback implementations will be used instead.")
        return True

    try:
        print("Downloading Go dependencies...")
        result = subprocess.run(
            ["go", "mod", "download"],
            cwd=scorers_dir,
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "CGO_ENABLED": "1"},
        )
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr, end="")
        print("Dependencies downloaded successfully")

        print("Building libscorers.so...")
        result = subprocess.run(
            [
                "go",
                "build",
                "-buildmode=c-shared",
                "-o",
                "libscorers.so",
                "scorers.go",
                "composite_scorer.go",
            ],
            cwd=scorers_dir,
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "CGO_ENABLED": "1"},
        )
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr, end="")

        lib_path = scorers_dir / "libscorers.so"
        if lib_path.exists():
            print(f"✓ Successfully built {lib_path}")
            return True
        else:
            print("Error: libscorers.so was not created")
            return True

    except subprocess.CalledProcessError as e:
        print(f"Warning building Go library: {e}")
        if e.stdout:
            print(e.stdout, end="")
        if e.stderr:
            stderr_lines = e.stderr.strip().split("\n")
            for line in stderr_lines[:15]:
                print(f"  {line}")
            if len(stderr_lines) > 15:
                print("  ...")

        if "missing go.sum entry" in e.stderr:
            print("\n" + "=" * 60)
            print("NOTE: Missing Go dependencies")
            print("Running 'go mod download' to fetch dependencies...")
            print("=" * 60)
            try:
                download_result = subprocess.run(
                    ["go", "mod", "download"],
                    cwd=scorers_dir,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "GOPROXY": "https://proxy.golang.org,direct"},
                )
                if download_result.returncode == 0:
                    print("Dependencies downloaded. Please run build_go.py again.")
                else:
                    print(f"Failed to download: {download_result.stderr}")
            except Exception as download_error:
                print(f"Error downloading: {download_error}")

        print("\nPython fallback implementations will be used instead.")
        return True


if __name__ == "__main__":
    success = build_go_extensions()
    sys.exit(0 if success else 0)
