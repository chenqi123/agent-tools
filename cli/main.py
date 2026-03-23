from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from cli.logging_config import get_logger, setup_logging
from cli.market import delete_plugin, download_plugin_zip, get_plugin_detail, search_plugins
from cli.plugin import (
    PublishError,
    init_plugin,
    install_plugin_from_zip,
    pack_plugin,
    publish_plugin,
    validate_plugin,
    _strip_version_prefix as normalize_market_version,
)

logger = get_logger(__name__)


def _resolve_market_url(args_market_url: str | None, *, err_msg: str) -> str | None:
    market_url = args_market_url or os.getenv("OPENJIUWEN_MARKET_URL")
    if not market_url:
        logger.error(err_msg)
        return None
    return market_url


def _resolve_publish_auth(args) -> tuple[str | None, str | None, int]:
    """
    Resolve publish auth inputs.

    Returns:
      (user_token_to_pass, system_token_to_pass, exit_code)
      - system mode: user_token_to_pass=None, system_token_to_pass=<token>
      - bearer mode: user_token_to_pass=<token>, system_token_to_pass=None
    """
    user_token = args.user_token or os.getenv("OPENJIUWEN_USER_TOKEN")
    system_token = args.system_token or os.getenv("OPENJIUWEN_SYSTEM_TOKEN")
    has_user = bool(user_token and str(user_token).strip())
    has_sys = bool(system_token and str(system_token).strip())
    if has_user and has_sys:
        logger.error("publish supports exactly one auth method: use either --token or --system-token")
        return None, None, 1

    user_token = str(user_token).strip() if user_token else ""
    system_token = str(system_token).strip() if system_token else ""

    if system_token:
        return None, system_token, 0

    token_to_pass = user_token
    if not token_to_pass:
        try:
            token_to_pass = input("User token: ").strip()
        except (EOFError, KeyboardInterrupt):
            logger.error("user token not provided")
            return None, None, 1
        if not token_to_pass:
            logger.error("user token cannot be empty")
            return None, None, 1

    return token_to_pass, None, 0


def _resolve_delete_auth(args) -> tuple[str | None, str | None, str | None, int]:
    """
    Resolve delete auth inputs.

    Returns:
      (user_token, system_token, user_id, exit_code)
      - system mode: user_token=None, user_id=None, system_token=<token>
      - bearer mode: system_token=None, user_token=<token>, user_id=<user_id>
    """
    user_token = args.user_token or os.getenv("OPENJIUWEN_USER_TOKEN")
    system_token = args.system_token or os.getenv("OPENJIUWEN_SYSTEM_TOKEN")

    has_user = bool(user_token and str(user_token).strip())
    has_sys = bool(system_token and str(system_token).strip())
    if has_user and has_sys:
        logger.error("delete supports exactly one auth method: use either --token or --system-token")
        return None, None, None, 1

    if has_sys:
        return None, str(system_token).strip(), None, 0

    if not user_token or not str(user_token).strip():
        try:
            user_token = input("User token: ").strip()
        except (EOFError, KeyboardInterrupt):
            logger.error("user token not provided")
            return None, None, None, 1
        if not user_token:
            logger.error("user token cannot be empty")
            return None, None, None, 1

    user_id = args.user_id or os.getenv("OPENJIUWEN_USER_ID")
    if not user_id or not str(user_id).strip():
        logger.error("delete with Bearer requires --user-id or OPENJIUWEN_USER_ID")
        return None, None, None, 1

    return str(user_token).strip(), None, str(user_id).strip(), 0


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
        dest="user_token",
        help="用户 token（Bearer，普通用户发布/删除时使用）；与 --system-token 二选一。优先级：本参数 > OPENJIUWEN_USER_TOKEN > 交互输入",
    )
    publish_parser.add_argument(
        "--system-token",
        help="系统管理员 token，走 X-System-Token（与 --token 二选一；可用 OPENJIUWEN_SYSTEM_TOKEN）",
    )
    publish_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")
    publish_parser.add_argument(
        "--user-id",
        default=None,
        help="发布者 user_id（必填；命令行优先于 OPENJIUWEN_USER_ID）",
    )
    publish_parser.add_argument(
        "--plugin-id",
        help=(
            "Plugin id (optional for first publish; printed after first publish, "
            "or get via 'openjiuwen_plugin search')"
        ),
    )
    publish_parser.add_argument(
        "--plugin-version",
        help="Override version (SemVer e.g. 1.0.0; v1.0.0 accepted and stripped; optional)",
    )
    publish_parser.add_argument("--version-desc", help="Version description")
    publish_parser.add_argument("--force", action="store_true", help="Overwrite existing version")

    info_parser = plugin_subparsers.add_parser(
        "info",
        help="Get plugin summary from market (GET /api/v1/plugins?asset_id=...; Store 无独立详情路由)",
    )
    info_parser.add_argument(
        "asset_id",
        help="Asset id（与 publish 返回的 plugin_id 相同）",
    )
    info_parser.add_argument("--version", "-v", required=True, help="期望的版本号（须与市场上的 latest_version 一致）")
    info_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")

    search_parser = plugin_subparsers.add_parser(
        "search",
        help="Search plugins on market (no auth); query flags match marketplace PluginListQuery",
    )
    search_parser.add_argument("query", nargs="?", default="", help="search_keyword（关键词）")
    search_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")
    search_parser.add_argument(
        "--run_time",
        "--type",
        dest="run_time",
        default=None,
        metavar="STR",
        help="run_time（与 --type 等价；精确匹配 plugin.yaml runtime.type，如 tools / mcp-stdio / restful-api）",
    )
    search_parser.add_argument(
        "--author",
        metavar="NAME",
        default=None,
        help="publisher_name（发布者展示名模糊）；CLI 使用 --author 以兼容习惯",
    )
    search_parser.add_argument(
        "--asset-id",
        dest="search_asset_id",
        default=None,
        metavar="ID",
        help="asset_id",
    )
    search_parser.add_argument(
        "--asset-type",
        dest="search_asset_type",
        default=None,
        metavar="TYPE",
        help="asset_type",
    )
    search_parser.add_argument(
        "--publisher-id",
        dest="search_publisher_id",
        default=None,
        metavar="ID",
        help="publisher_id",
    )
    search_parser.add_argument(
        "--page",
        type=int,
        default=None,
        metavar="N",
        help="page（默认 1）",
    )
    search_parser.add_argument(
        "--page-size",
        dest="page_size",
        type=int,
        default=None,
        metavar="N",
        help="page_size（默认 20，最大 100）",
    )
    search_parser.add_argument(
        "--order-by",
        default=None,
        choices=("install_count", "like_count", "create_time", "update_time", "review_count"),
        help="order_by（默认 install_count）",
    )
    search_parser.add_argument(
        "--asc",
        action="store_true",
        help="升序；默认降序（对应 API desc=false）",
    )

    delete_parser = plugin_subparsers.add_parser("delete", help="Delete plugin from market (Store delete API)")
    delete_parser.add_argument(
        "plugin_id",
        help="Asset id（与 publish 返回的 plugin_id 相同）",
    )
    delete_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")
    delete_parser.add_argument(
        "--user-id",
        help="发布者 user_id（Bearer 时必填；与 OPENJIUWEN_USER_ID）",
    )
    delete_parser.add_argument(
        "--system-token",
        help="系统管理员 token，走 X-System-Token（与 Bearer 二选一；可用 OPENJIUWEN_SYSTEM_TOKEN）",
    )
    delete_parser.add_argument(
        "--token",
        dest="user_token",
        help="用户 token（Bearer；与 --system-token 二选一）。默认读取 OPENJIUWEN_USER_TOKEN 或交互输入",
    )
    delete_parser.add_argument(
        "--version",
        help="要删的版本号；省略则传 all（删光版本并删资产）",
    )

    install_parser = plugin_subparsers.add_parser(
        "install",
        help="Download plugin zip from market and pip install (GET .../versions/{version}/download)",
    )
    install_parser.add_argument(
        "asset_id",
        help="市场 asset_id（与 publish 返回的 plugin_id 相同）",
    )
    install_parser.add_argument("--market-url", help="Market base URL (default: OPENJIUWEN_MARKET_URL)")
    install_parser.add_argument(
        "--version",
        dest="plugin_version",
        help="SemVer 版本号；省略则从市场拉取该 asset 的 latest_version",
    )
    install_parser.add_argument(
        "--prefix",
        dest="pip_prefix",
        help="传给 pip install --prefix（可选）",
    )
    install_parser.add_argument(
        "--output",
        "-o",
        dest="output_zip",
        help="将下载的 zip 保存到此路径；省略则使用临时文件并在安装后删除",
    )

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
        token_to_pass, system_token, exit_code = _resolve_publish_auth(args)
        if exit_code != 0:
            return exit_code

        market_url = _resolve_market_url(
            args.market_url,
            err_msg="publish requires --market-url or OPENJIUWEN_MARKET_URL",
        )
        if not market_url:
            return 1
        if not args.file and not args.path:
            logger.error("path (plugin directory) is required when not using --file")
            return 1
        user_id = args.user_id or os.getenv("OPENJIUWEN_USER_ID")
        if not user_id or not str(user_id).strip():
            logger.error("publish requires --user-id or OPENJIUWEN_USER_ID")
            return 1
        user_id = str(user_id).strip()
        try:
            result = publish_plugin(
                market_url=market_url,
                user_token=token_to_pass if token_to_pass else None,
                system_token=system_token if system_token else None,
                user_id=user_id,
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
            detail = get_plugin_detail(market_url, args.asset_id, args.version, token=None)
        except FileNotFoundError as e:
            logger.error("%s", e)
            return 1
        except Exception as exc:
            logger.error("info failed: %s", exc)
            return 1
        if not detail:
            logger.info("no detail returned")
            return 0
        logger.info(
            "asset_id: %s  name: %s  latest_version: %s",
            detail.get("asset_id", args.asset_id),
            detail.get("name", ""),
            detail.get("latest_version", args.version),
        )
        for key in (
            "short_desc",
            "detail_desc",
            "publisher_name",
            "publisher_id",
            "asset_type",
            "tags",
            "icon_uri",
            "run_time",
        ):
            val = detail.get(key)
            if val is not None and str(val).strip():
                logger.info("%s: %s", key, val)
        return 0

    if args.plugin_command == "search":
        market_url = args.market_url or os.getenv("OPENJIUWEN_MARKET_URL")
        if not market_url:
            logger.error("search requires --market-url or OPENJIUWEN_MARKET_URL")
            return 1
        try:
            if args.page is not None and args.page < 1:
                logger.error("search --page must be >= 1")
                return 1
            if args.page_size is not None and (args.page_size < 1 or args.page_size > 100):
                logger.error("search --page-size must be between 1 and 100")
                return 1
            search_plugins(
                market_url,
                args.query or "",
                logger,
                run_time=args.run_time,
                publisher_name=args.author,
                asset_id=args.search_asset_id,
                asset_type=args.search_asset_type,
                publisher_id=args.search_publisher_id,
                page=args.page,
                page_size=args.page_size,
                order_by=args.order_by,
                asc=bool(args.asc),
            )
        except Exception as exc:
            logger.error("search failed: %s", exc)
            return 1
        return 0

    if args.plugin_command == "delete":
        market_url = _resolve_market_url(
            args.market_url,
            err_msg="delete requires --market-url or OPENJIUWEN_MARKET_URL",
        )
        if not market_url:
            return 1
        try:
            user_token, system_token, user_id, exit_code = _resolve_delete_auth(args)
            if exit_code != 0:
                return exit_code

            if system_token:
                delete_plugin(
                    market_url,
                    args.plugin_id,
                    logger,
                    version=args.version,
                    system_token=system_token,
                )
            else:
                delete_plugin(
                    market_url,
                    args.plugin_id,
                    logger,
                    version=args.version,
                    user_token=user_token,
                    user_id=user_id,
                )
        except Exception as exc:
            logger.error("delete failed: %s", exc)
            return 1
        return 0

    if args.plugin_command == "install":
        market_url = _resolve_market_url(
            args.market_url,
            err_msg="install requires --market-url or OPENJIUWEN_MARKET_URL",
        )
        if not market_url:
            return 1

        asset_id = str(args.asset_id).strip()
        version_resolved = (args.plugin_version or "").strip()
        if not version_resolved:
            try:
                detail = get_plugin_detail(market_url, asset_id, version="", token=None)
            except FileNotFoundError as e:
                logger.error("%s", e)
                return 1
            except Exception as exc:
                logger.error("could not resolve latest version: %s", exc)
                return 1
            version_resolved = str(detail.get("latest_version") or "").strip()
            if not version_resolved:
                logger.error("market returned no latest_version for asset_id=%s", asset_id)
                return 1
            logger.info("using latest_version=%s", version_resolved)

        version_resolved = normalize_market_version(version_resolved)

        zip_path: Path
        own_tmp: Path | None = None
        if args.output_zip:
            zip_path = Path(args.output_zip).resolve()
        else:
            fd, tmp_name = tempfile.mkstemp(suffix=".zip", prefix="openjiuwen_dl_")
            os.close(fd)
            own_tmp = Path(tmp_name)
            zip_path = own_tmp

        pip_prefix = Path(args.pip_prefix).resolve() if args.pip_prefix else None

        try:
            download_plugin_zip(market_url, asset_id, version_resolved, zip_path)
            installed_root = install_plugin_from_zip(zip_path, pip_prefix=pip_prefix)
            logger.info("plugin installed under: %s", installed_root)
        except Exception as exc:
            logger.error("install failed: %s", exc)
            return 1
        finally:
            if own_tmp is not None:
                try:
                    own_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
