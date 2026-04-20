from __future__ import annotations

from pathlib import Path


def load_prompt(*paths: str) -> str:
    base_dir = Path(__file__).resolve().parents[1] / "resources" / "prompts"
    path = base_dir.joinpath(*paths)
    return path.read_text(encoding="utf-8")
