from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from cli.logging_config import get_logger, setup_logging
from cli.plugin import init_plugin, pack_plugin, validate_plugin

logger = get_logger(__name__)


def _build_plugin_parser(prog_name: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog_name)
    plugin_subparsers = parser.add_subparsers(dest="plugin_command")

    init_parser = plugin_subparsers.add_parser("init", help="Initialize a new plugin scaffold")
    init_parser.add_argument("name", help="Plugin name, e.g. weather-plugin")
    init_parser.add_argument("--path", default=".", help="Parent directory to create plugin in")
    init_parser.add_argument("--force", action="store_true", help="Allow non-empty target directory")
    init_parser.add_argument(
        "--type",
        dest="plugin_type",
        default="tools",
        choices=("tools", "mcp-stdio"),
        help="Plugin type, default is tools",
    )

    validate_parser = plugin_subparsers.add_parser("validate", help="Validate plugin structure and metadata")
    validate_parser.add_argument("path", nargs="?", default=".", help="Plugin root path")

    pack_parser = plugin_subparsers.add_parser("pack", help="Pack validated plugin into a zip for upload")
    pack_parser.add_argument("path", nargs="?", default=".", help="Plugin root path")
    pack_parser.add_argument(
        "--output",
        "-o",
        default="dist",
        help="Output directory for the zip file (default: dist)",
    )

    for cmd in ("publish", "install", "info"):
        plugin_subparsers.add_parser(cmd, help=f"{cmd} (not implemented)")

    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging(level=os.getenv("LOG_LEVEL", "INFO"))
    argsv = list(argv) if argv is not None else sys.argv[1:]
    if argsv and argsv[0] == "plugin":
        argsv = argsv[1:]

    parser = _build_plugin_parser("plugin")
    args = parser.parse_args(argsv)

    if args.plugin_command == "init":
        try:
            plugin_root = init_plugin(args.name, Path(args.path), force=args.force, plugin_type=args.plugin_type)
        except Exception as exc:
            logger.error("init failed: %s", exc)
            return 1
        logger.info("plugin initialized at: %s", plugin_root)
        return 0

    if args.plugin_command == "validate":
        result = validate_plugin(Path(args.path))
        if result.warnings:
            for warning in result.warnings:
                logger.warning("%s", warning)
        if result.errors:
            for err in result.errors:
                logger.error("%s", err)
            return 1
        logger.info("plugin validation passed")
        return 0

    if args.plugin_command == "pack":
        try:
            plugin_root = Path(args.path).resolve()
            out_dir = (
                Path(args.output).resolve()
                if Path(args.output).is_absolute()
                else (plugin_root / args.output).resolve()
            )
            zip_path = pack_plugin(plugin_root, out_dir)
        except Exception as exc:
            logger.error("pack failed: %s", exc)
            return 1
        logger.info("packed: %s", zip_path)
        return 0

    if args.plugin_command in {"publish", "install", "info"}:
        logger.info("`plugin %s` is reserved but not implemented yet.", args.plugin_command)
        return 2

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
