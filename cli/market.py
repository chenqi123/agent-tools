"""Market API client: search, delete, upload. 依赖市场提供对应接口。"""
from __future__ import annotations

import logging
from pathlib import Path


class PublishError(Exception):
    """发布/上传失败：网络或市场返回错误。"""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code  # 0 表示本地/网络错误
        self.detail = detail
        super().__init__(f"{detail} (status={status_code})")


def _upload_error_detail(resp) -> str:
    """从市场错误响应中取可读信息。"""
    try:
        j = resp.json()
        if not isinstance(j, dict):
            return resp.text or f"HTTP {resp.status_code}"
        for key in ("message", "detail"):
            val = j.get(key)
            if val is None:
                continue
            if isinstance(val, str) and val.strip():
                return val
            if isinstance(val, list) and val:
                return "; ".join(str(x) for x in val)
        if j.get("error"):
            return str(j["error"])
    except Exception as exc:
        return resp.text or f"HTTP {resp.status_code} (failed to parse error body: {exc})"
    return resp.text or f"HTTP {resp.status_code}"


def upload_plugin(
    market_url: str,
    user_token: str | None,
    system_token: str | None,
    user_id: str,
    zip_path: Path,
    *,
    checksum_sha256: str,
    plugin_id: str | None = None,
    plugin_version: str | None = None,
    version_desc: str | None = None,
    force: bool = False,
) -> dict:
    """
    将插件 zip 上传到市场。成功返回市场响应的 data 字典；失败抛出 PublishError。
    """
    import requests

    base = market_url.rstrip("/")
    url = f"{base}/api/v1/plugins"
    has_user = bool(user_token and user_token.strip())
    has_sys = bool(system_token and system_token.strip())
    if has_user == has_sys:
        raise PublishError(0, "provide exactly one auth method: user_token or system_token")

    headers: dict[str, str] = {"X-Checksum-SHA256": checksum_sha256}
    if has_sys:
        headers["X-System-Token"] = system_token.strip()
    else:
        headers["Authorization"] = f"Bearer {user_token.strip()}"
    data = {
        "user_id": user_id,
        "force": "true" if force else "false",
    }
    if plugin_id is not None:
        data["plugin_id"] = plugin_id
    if plugin_version is not None:
        data["plugin_version"] = plugin_version
    if version_desc is not None:
        data["version_desc"] = version_desc

    with open(zip_path, "rb") as f:
        files = {"file": (zip_path.name, f, "application/zip")}
        try:
            resp = requests.post(url, data=data, files=files, headers=headers, timeout=60)
        except requests.RequestException as e:
            raise PublishError(0, f"network error: {e}") from e

    if not resp.ok:
        detail = _upload_error_detail(resp)
        raise PublishError(resp.status_code, detail)

    try:
        body = resp.json()
    except Exception as e:
        raise PublishError(resp.status_code, f"response is not valid JSON: {e}") from e
    if isinstance(body, dict) and "data" in body:
        return body["data"]
    return body if isinstance(body, dict) else {}


def get_plugin_detail(
    market_url: str,
    asset_id: str,
    version: str,
    token: str | None = None,
) -> dict:
    """
    从市场获取插件摘要详情：GET /api/v1/plugins?asset_id=...&page=1&page_size=1。

    （当前 Store 无独立 GET /plugins/{id}/version/{v}，与列表接口对齐。）
    若指定 version 与返回项中的 latest_version 不一致，则抛出 FileNotFoundError
    （列表 API 不返回历史版本明细）。
    """
    import requests

    base = market_url.rstrip("/")
    url = f"{base}/api/v1/plugins"
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = {"asset_id": asset_id.strip(), "page": 1, "page_size": 1}
    try:
        resp = requests.get(url, params=params, headers=headers or None, timeout=30)
    except requests.RequestException as e:
        raise RuntimeError(f"request failed: {e}") from e
    if resp.status_code == 404:
        raise FileNotFoundError(f"plugin not found: asset_id={asset_id!r} version {version!r}")
    resp.raise_for_status()
    payload = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    data_obj = payload.get("data") if isinstance(payload, dict) else None
    items: list = []
    if isinstance(data_obj, dict):
        raw = data_obj.get("items")
        if isinstance(raw, list):
            items = raw
    elif isinstance(data_obj, list):
        items = data_obj
    if not items:
        raise FileNotFoundError(f"plugin not found: asset_id={asset_id!r}")
    item = items[0]
    if not isinstance(item, dict):
        return {}
    latest = (item.get("latest_version") or "").strip()
    want = (version or "").strip()
    if want and latest and want != latest:
        raise FileNotFoundError(
            f"version mismatch: requested {want!r} but market latest_version is {latest!r} "
            "(list API only exposes latest_version)"
        )
    return item


def _search_sort_params(sort: str | None) -> tuple[str, bool]:
    """将 CLI --sort 转为 marketplace 的 order_by + desc（降序=True）。"""
    allowed = ("install_count", "like_count", "create_time", "update_time", "review_count")
    if not sort or not sort.strip():
        return "install_count", True
    s = sort.strip()
    descending = True
    if s.startswith("-"):
        descending = True
        s = s[1:]
    elif s.startswith("+"):
        descending = False
        s = s[1:]
    alias = {
        "created_at": "create_time",
        "updated_at": "update_time",
        "installs": "install_count",
        "likes": "like_count",
        "reviews": "review_count",
    }
    key = alias.get(s, s)
    if key not in allowed:
        key = "install_count"
    return key, descending


def search_plugins(
    market_url: str,
    query: str,
    logger: logging.Logger,
    *,
    plugin_type: str | None = None,
    tag: str | None = None,
    author: str | None = None,
    limit: int | None = None,
    offset: int | None = None,
    sort: str | None = None,
) -> None:
    """
    调用市场列表接口 GET /api/v1/plugins（与 Store PluginListQuery 一致）。

    公开接口：不发送 Authorization。

    查询参数映射：
    - 关键词 -> search_keyword
    - --type -> asset_type
    - --author -> publisher_name
    - --limit / --offset -> page、page_size
    - --sort -> order_by、desc
    """
    import requests

    if tag:
        logger.warning("--tag is not supported by marketplace list API; ignored.")

    base = market_url.rstrip("/")
    url = f"{base}/api/v1/plugins"
    params: dict[str, str | int | bool] = {}
    if query:
        params["search_keyword"] = query
    if plugin_type:
        params["asset_type"] = plugin_type
    if author:
        params["publisher_name"] = author

    page_size = 20
    if limit is not None:
        page_size = max(1, min(int(limit), 100))
    off = int(offset) if offset is not None else 0
    if limit is None and offset is None:
        params["page"] = 1
        params["page_size"] = 20
    else:
        params["page"] = off // page_size + 1
        params["page_size"] = page_size

    order_by, descending = _search_sort_params(sort)
    params["order_by"] = order_by
    params["desc"] = descending

    try:
        resp = requests.get(url, params=params, timeout=30)
    except requests.RequestException as e:
        raise RuntimeError(f"request failed: {e}") from e
    if resp.status_code == 404:
        logger.info("search API not implemented (404); market may not expose GET /api/v1/plugins yet.")
        return
    resp.raise_for_status()
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    items: list = []
    if isinstance(data, dict) and "data" in data:
        inner = data["data"]
        if isinstance(inner, dict) and isinstance(inner.get("items"), list):
            items = inner["items"]
        elif isinstance(inner, list):
            items = inner
    elif isinstance(data, list):
        items = data
    if not items:
        logger.info("no results.")
        return
    for item in items:
        if isinstance(item, dict):
            aid = item.get("asset_id", "")
            name = item.get("name", "")
            ver = item.get("latest_version", "")
            logger.info("  %s  %s  %s", aid, name, ver)
        else:
            logger.info("  %s", item)


def delete_plugin(
    market_url: str,
    asset_id: str,
    logger: logging.Logger,
    *,
    version: str | None = None,
    user_id: str | None = None,
    user_token: str | None = None,
    system_token: str | None = None,
) -> None:
    """
    DELETE /api/v1/plugins/{asset_id}/versions/{version}

    与 Store 一致：version 缺省为 ``all``（删光版本并删资产）；Bearer 须带 query user_id；
    系统管理员使用 X-System-Token，勿与 Bearer 同时传。
    """
    import urllib.parse

    import requests

    has_user = bool(user_token and user_token.strip())
    has_sys = bool(system_token and system_token.strip())
    if has_user == has_sys:
        raise RuntimeError("provide exactly one of user_token or system_token")
    if has_user and not (user_id and user_id.strip()):
        raise RuntimeError("user_id is required when using Bearer (see marketplace require_auth_with_user_id)")

    base = market_url.rstrip("/")
    ver_seg = (version or "all").strip()
    path_id = urllib.parse.quote(asset_id.strip(), safe="")
    path_ver = urllib.parse.quote(ver_seg, safe="")
    url = f"{base}/api/v1/plugins/{path_id}/versions/{path_ver}"
    params: dict[str, str] | None = None
    headers: dict[str, str] = {}
    if has_sys:
        headers["X-System-Token"] = system_token.strip()
    else:
        headers["Authorization"] = f"Bearer {user_token.strip()}"
        params = {"user_id": user_id.strip()}

    try:
        resp = requests.delete(url, headers=headers, params=params, timeout=60)
    except requests.RequestException as e:
        raise RuntimeError(f"request failed: {e}") from e
    if not resp.ok:
        raise RuntimeError(_upload_error_detail(resp))
    logger.info("deleted: asset_id=%s version=%s", asset_id, ver_seg)
