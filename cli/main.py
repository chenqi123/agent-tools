from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from cli.logging_config import get_logger, setup_logging
from cli.plugin import PublishError, init_plugin, pack_plugin, publish_plugin, validate_plugin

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

    publish_parser = plugin_subparsers.add_parser("publish", help="Pack and upload plugin to market")
    publish_parser.add_argument("path", nargs="?", default=".", help="Plugin root path")
    publish_parser.add_argument(
        "--token",
        help="Publish token (priority: this option > OPENJIUWEN_PUBLISH_TOKEN > interactive prompt)",
    )
    publish_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")
    publish_parser.add_argument("--space-id", required=True, help="Market space_id for the publisher")
    publish_parser.add_argument("--plugin-id", help="Override plugin id")
    publish_parser.add_argument(
        "--plugin-version",
        help="Override version (SemVer e.g. 1.0.0; v1.0.0 accepted and stripped; optional)",
    )
    publish_parser.add_argument("--version-desc", help="Version description")
    publish_parser.add_argument("--force", action="store_true", help="Overwrite existing version")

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

    if args.plugin_command == "publish":
        token = args.token or os.getenv("OPENJIUWEN_PUBLISH_TOKEN")
        if not token:
            try:
                token = input("Publish token: ").strip()
            except (EOFError, KeyboardInterrupt):
                logger.error("token not provided")
                return 1
            if not token:
                logger.error("token cannot be empty")
                return 1
        market_url = args.market_url or os.getenv("OPENJIUWEN_MARKET_URL")
        if not market_url:
            logger.error("publish requires --market-url or OPENJIUWEN_MARKET_URL")
            return 1
        try:
            result = publish_plugin(
                Path(args.path).resolve(),
                market_url=market_url,
                token=token,
                space_id=args.space_id,
                plugin_id=args.plugin_id or None,
                plugin_version=args.plugin_version or None,
                version_desc=args.version_desc or None,
                force=args.force,
            )
        except PublishError as e:
            logger.error("publish failed: %s", e.detail)
            return 1
        logger.info(
            "published: plugin_id=%s name=%s version=%s status=%s",
            result.get("plugin_id"),
            result.get("name"),
            result.get("version"),
            result.get("status"),
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
