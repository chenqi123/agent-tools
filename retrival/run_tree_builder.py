#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from config import TREE_BUILDER_PRESET_PATH, TREE_BUILDER_SKILLS_DIR
from builder.tree_builder import build_tree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the capability tree and write an orchestrator preset YAML."
    )
    parser.add_argument(
        "--skills-dir",
        type=Path,
        default=TREE_BUILDER_SKILLS_DIR,
        help="Directory containing skill folders with SKILL.md files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=TREE_BUILDER_PRESET_PATH,
        help="Output path for the orchestrator preset YAML.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the tree structure after building.",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Do not generate the HTML visualization.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed build progress.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build_tree(
        skills_dir=args.skills_dir,
        output_path=args.output,
        verbose=args.verbose,
        show_tree=not args.quiet,
        generate_html=not args.no_html,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
