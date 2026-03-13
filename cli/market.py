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
    token: str,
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
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Checksum-SHA256": checksum_sha256,
    }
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
    name: str,
    version: str,
    token: str | None = None,
) -> dict:
    """
    从市场获取插件详情：GET /api/v1/plugins/{name}/version/{version}。
    成功返回响应 data 或整体 JSON；失败抛异常或返回空 dict（404 等）。
    """
    import requests

    base = market_url.rstrip("/")
    url = f"{base}/api/v1/plugins/{name}/version/{version}"
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.get(url, headers=headers or None, timeout=30)
    except requests.RequestException as e:
        raise RuntimeError(f"request failed: {e}") from e
    if resp.status_code == 404:
        raise FileNotFoundError(f"plugin not found: {name} version {version}")
    resp.raise_for_status()
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    if isinstance(data, dict) and "data" in data:
        return data["data"] if isinstance(data["data"], dict) else data
    return data if isinstance(data, dict) else {}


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
    调用市场搜索接口 GET /api/v1/plugins，格式化输出结果。

    公开接口：**不**发送 Authorization（仅 publish/delete 需要 token）。

    查询参数（市场未实现时服务端可能忽略未知参数）：
    - q: 关键词
    - type: 插件类型（tools / mcp-stdio / restful-api）
    - tag / author: 筛选
    - limit / offset: 分页
    - sort: 排序（如 created_at、-created_at，以市场为准）
    """
    import requests

    base = market_url.rstrip("/")
    url = f"{base}/api/v1/plugins"
    params: dict[str, str | int] = {}
    if query:
        params["q"] = query
    if plugin_type:
        params["type"] = plugin_type
    if tag:
        params["tag"] = tag
    if author:
        params["author"] = author
    if limit is not None:
        params["limit"] = limit
    if offset is not None:
        params["offset"] = offset
    if sort:
        params["sort"] = sort
    try:
        resp = requests.get(url, params=params or None, timeout=30)
    except requests.RequestException as e:
        raise RuntimeError(f"request failed: {e}") from e
    if resp.status_code == 404:
        logger.info("search API not implemented (404); market may not expose GET /api/v1/plugins yet.")
        return
    resp.raise_for_status()
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    if isinstance(data, dict) and "data" in data:
        items = data["data"] if isinstance(data["data"], list) else []
    elif isinstance(data, list):
        items = data
    else:
        items = []
    if not items:
        logger.info("no results.")
        return
    for item in items:
        if isinstance(item, dict):
            name = item.get("name", item.get("plugin_id", ""))
            version = item.get("version", "")
            pid = item.get("plugin_id", "")
            logger.info("  %s  %s  %s", pid, name, version)
        else:
            logger.info("  %s", item)


def delete_plugin(
    market_url: str,
    plugin_id: str,
    token: str,
    logger: logging.Logger,
    version: str | None = None,
) -> None:
    """调用市场删除接口。"""
    import requests

    base = market_url.rstrip("/")
    url = f"{base}/api/v1/plugins/{plugin_id}"
    if version:
        url += f"?version={version}"
    headers = {"Authorization": f"Bearer {token}"}
    try:
        resp = requests.delete(url, headers=headers, timeout=30)
    except requests.RequestException as e:
        raise RuntimeError(f"request failed: {e}") from e
    if resp.status_code == 404:
        logger.info("delete API not implemented (404); market may not expose DELETE /api/v1/plugins/{id} yet.")
        return
    resp.raise_for_status()
    logger.info("deleted: %s", plugin_id)
