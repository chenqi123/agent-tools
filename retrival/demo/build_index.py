from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from builder import IndexBuilder
from config import DEMO_INDEX_DIR


DEFAULT_SKILLS_DIR = PROJECT_ROOT / "data" / "skills"
DEFAULT_OUTPUT_DIR = DEMO_INDEX_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build offline finder indexes from skill/plugin paths (local dir/zip or obs://...zip).",
    )
    parser.add_argument(
        "--skills-dir",
        default=str(DEFAULT_SKILLS_DIR),
        help="Directory containing skill/plugin subdirectories with SKILL.md files (demo local mode).",
    )
    parser.add_argument(
        "--item-path",
        dest="item_paths",
        action="append",
        default=[],
        help="Item path. Repeatable. Supports local dir, local zip, or obs://bucket/key.zip.",
    )
    parser.add_argument(
        "--item-type",
        choices=("skill", "plugin"),
        default="skill",
        help="Type of indexed items.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write typed index artifacts. Output will be isolated to output_dir/{item_type}s.",
    )
    return parser.parse_args()


def _collect_skill_dirs(skills_dir: Path) -> list[str]:
    if not skills_dir.exists():
        raise FileNotFoundError(f"Skills directory not found: {skills_dir}")
    if not skills_dir.is_dir():
        raise ValueError(f"Skills directory must be a directory: {skills_dir}")
    skill_dirs = [str(path) for path in sorted(skills_dir.iterdir()) if path.is_dir() and not path.name.startswith(".")]
    if not skill_dirs:
        raise ValueError(f"No skill directories found under: {skills_dir}")
    return skill_dirs


def main() -> None:
    args = parse_args()
    skills_dir = Path(args.skills_dir).resolve()
    output_dir_raw = str(args.output_dir).strip()
    if output_dir_raw.startswith("obs://"):
        output_dir: str | Path = output_dir_raw
    else:
        output_dir = Path(output_dir_raw).resolve()

    item_paths = [str(path) for path in args.item_paths if str(path).strip()]
    if not item_paths:
        item_paths = _collect_skill_dirs(skills_dir)
    print(f"Building finder index ({args.item_type}) from {len(item_paths)} item path(s)")
    result_dir = IndexBuilder.build(item_paths=item_paths, output_dir=output_dir, item_type=args.item_type)

    print(f"Built finder index for {len(item_paths)} {args.item_type}(s)")
    print(result_dir)


if __name__ == "__main__":
    main()
