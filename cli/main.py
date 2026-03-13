from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from cli.logging_config import get_logger, setup_logging
from cli.plugin import (
    PublishError,
    init_plugin,
    pack_plugin,
    publish_plugin,
    validate_plugin,
)

logger = get_logger(__name__)


def _build_plugin_parser(prog_name: str = "openjiuwen_plugin") -> argparse.ArgumentParser:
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
        choices=("tools", "mcp-stdio", "restful-api"),
        help="Plugin type, default is tools",
    )

    validate_parser = plugin_subparsers.add_parser("validate", help="Validate plugin structure and metadata")
    validate_parser.add_argument("path", help="Plugin root directory")

    pack_parser = plugin_subparsers.add_parser("pack", help="Pack validated plugin into a zip for upload")
    pack_parser.add_argument("path", help="Plugin root directory")
    pack_parser.add_argument(
        "--output",
        "-o",
        default="out",
        help="Output directory for the zip file (default: out)",
    )

    publish_parser = plugin_subparsers.add_parser("publish", help="Pack and upload plugin to market")
    publish_parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Plugin root directory (required when not using --file)",
    )
    publish_parser.add_argument(
        "--file",
        "-f",
        metavar="PATH",
        help="Use existing zip to publish; if set, skip pack and upload this file",
    )
    publish_parser.add_argument(
        "--token",
        help="Publish token (priority: this option > OPENJIUWEN_PUBLISH_TOKEN > interactive prompt)",
    )
    publish_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")
    publish_parser.add_argument("--user-id", required=True, help="Market user_id for the publisher")
    publish_parser.add_argument(
        "--plugin-id",
        help="Plugin id (optional for first publish; printed after first publish, or get via 'openjiuwen_plugin search')",
    )
    publish_parser.add_argument(
        "--plugin-version",
        help="Override version (SemVer e.g. 1.0.0; v1.0.0 accepted and stripped; optional)",
    )
    publish_parser.add_argument("--version-desc", help="Version description")
    publish_parser.add_argument("--force", action="store_true", help="Overwrite existing version")

    info_parser = plugin_subparsers.add_parser("info", help="Get plugin detail from market by name and version")
    info_parser.add_argument("name", help="Plugin name (market identifier)")
    info_parser.add_argument("--version", "-v", required=True, help="Plugin version (e.g. 1.0.0)")
    info_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")

    search_parser = plugin_subparsers.add_parser("search", help="Search plugins on market (no auth)")
    search_parser.add_argument("query", nargs="?", default="", help="Search keyword")
    search_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")
    search_parser.add_argument(
        "--type",
        dest="filter_type",
        default=None,
        choices=("tools", "mcp-stdio", "restful-api"),
        help="Filter by plugin runtime type (query param type=)",
    )
    search_parser.add_argument(
        "--tag",
        metavar="TAG",
        default=None,
        help="Filter by metadata tag (query param tag=; market-specific)",
    )
    search_parser.add_argument(
        "--author",
        metavar="NAME",
        default=None,
        help="Filter by author / publisher display name (query param author=; market-specific)",
    )
    search_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Max results (query param limit=)",
    )
    search_parser.add_argument(
        "--offset",
        type=int,
        default=None,
        metavar="N",
        help="Skip first N results (query param offset=)",
    )
    search_parser.add_argument(
        "--sort",
        default=None,
        metavar="FIELD",
        help="Sort order, e.g. created_at, -created_at, name (query param sort=; market-specific)",
    )

    delete_parser = plugin_subparsers.add_parser("delete", help="Delete plugin from market")
    delete_parser.add_argument("plugin_id", help="Plugin id to delete")
    delete_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")
    delete_parser.add_argument("--token", help="Auth token (default: OPENJIUWEN_PUBLISH_TOKEN or prompt)")
    delete_parser.add_argument("--version", help="Delete specific version only")

    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging(level=os.getenv("LOG_LEVEL", "INFO"))
    argsv = list(argv) if argv is not None else sys.argv[1:]

    prog = "openjiuwen_plugin"
    if argv is None and sys.argv:
        prog = os.path.basename(sys.argv[0]) or prog
    parser = _build_plugin_parser(prog)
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
        result = validate_plugin(Path(args.path).resolve())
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
        if not args.file and not args.path:
            logger.error("path (plugin directory) is required when not using --file")
            return 1
        try:
            result = publish_plugin(
                market_url=market_url,
                token=token,
                user_id=args.user_id,
                plugin_path=Path(args.path).resolve() if args.path else None,
                zip_path=Path(args.file).resolve() if args.file else None,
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
        logger.info(
            "提示：请保存上方 plugin_id，后续发新版本时需传 --plugin-id；若未保存可执行 openjiuwen_plugin search <关键词> 查询"
        )
        return 0

    if args.plugin_command == "info":
        market_url = args.market_url or os.getenv("OPENJIUWEN_MARKET_URL")
        if not market_url:
            logger.error("info requires --market-url or OPENJIUWEN_MARKET_URL")
            return 1
        try:
            from cli.market import get_plugin_detail

            detail = get_plugin_detail(market_url, args.name, args.version, token=None)
        except FileNotFoundError as e:
            logger.error("%s", e)
            return 1
        except Exception as exc:
            logger.error("info failed: %s", exc)
            return 1
        if not detail:
            logger.info("no detail returned")
            return 0
        logger.info("name: %s  version: %s", detail.get("name", args.name), detail.get("version", args.version))
        for key in ("description", "readme", "changelog", "display_name", "plugin_id", "status"):
            val = detail.get(key)
            if val is not None and str(val).strip():
                if key in ("readme", "changelog") and len(str(val)) > 200:
                    logger.info("--- %s ---\n%s", key.upper(), str(val).rstrip())
                else:
                    logger.info("%s: %s", key, val)
        return 0

    if args.plugin_command == "search":
        market_url = args.market_url or os.getenv("OPENJIUWEN_MARKET_URL")
        if not market_url:
            logger.error("search requires --market-url or OPENJIUWEN_MARKET_URL")
            return 1
        try:
            from cli.market import search_plugins

            search_plugins(
                market_url,
                args.query or "",
                logger,
                plugin_type=args.filter_type,
                tag=args.tag,
                author=args.author,
                limit=args.limit,
                offset=args.offset,
                sort=args.sort,
            )
        except Exception as exc:
            logger.error("search failed: %s", exc)
            return 1
        return 0

    if args.plugin_command == "delete":
        market_url = args.market_url or os.getenv("OPENJIUWEN_MARKET_URL")
        if not market_url:
            logger.error("delete requires --market-url or OPENJIUWEN_MARKET_URL")
            return 1
        token = args.token or os.getenv("OPENJIUWEN_PUBLISH_TOKEN")
        if not token:
            try:
                token = input("Token: ").strip()
            except (EOFError, KeyboardInterrupt):
                logger.error("token not provided")
                return 1
            if not token:
                logger.error("token cannot be empty")
                return 1
        try:
            from cli.market import delete_plugin

            delete_plugin(market_url, args.plugin_id, token, logger, version=args.version)
        except Exception as exc:
            logger.error("delete failed: %s", exc)
            return 1
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
