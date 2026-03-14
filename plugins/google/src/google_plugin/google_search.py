"""Google 网页搜索工具，基于 SerpAPI。"""
import json
import os
from typing import Any

import requests

from openjiuwen.core.foundation.tool import tool

SERP_API_URL = "https://serpapi.com/search"


def _get_data_path(filename: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", filename)


def _load_valid_countries() -> set[str]:
    with open(_get_data_path("google-countries.json"), encoding="utf-8") as f:
        countries = json.load(f)
        return {c["country_code"] for c in countries}


def _load_valid_languages() -> set[str]:
    with open(_get_data_path("google-languages.json"), encoding="utf-8") as f:
        languages = json.load(f)
        return {lang["language_code"] for lang in languages}


_VALID_COUNTRIES = _load_valid_countries()
_VALID_LANGUAGES = _load_valid_languages()


def _parse_search_response(response: dict) -> dict:
    result = {}
    if "knowledge_graph" in response:
        result["title"] = response["knowledge_graph"].get("title", "")
        result["description"] = response["knowledge_graph"].get("description", "")
    if "organic_results" in response:
        result["organic_results"] = [
            {
                "title": item.get("title", ""),
                "link": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            }
            for item in response["organic_results"]
        ]
    return result


def _format_search_results_as_text(data: dict) -> str:
    lines = []
    if data.get("title") or data.get("description"):
        lines.append(f"**{data.get('title', '')}**")
        if data.get("description"):
            lines.append(data["description"])
        lines.append("")
    for idx, item in enumerate(data.get("organic_results", []), 1):
        lines.append(f"# {idx}. [{item.get('title', '')}]({item.get('link', '')})")
        lines.append(f"**URL:** {item.get('link', '')}")
        if item.get("snippet"):
            lines.append(f"**摘要:** {item['snippet']}")
        lines.append("---")
    return "\n".join(lines)


@tool(
    name="google_search",
    description="执行 Google 网页搜索并返回片段与链接。适用于实时信息、事实核查。输入应为搜索关键词。A tool for Google SERP search, returning snippets and links.",
    input_params={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词 / Search query.",
            },
            "hl": {
                "type": "string",
                "description": "搜索界面语言代码，如 en、zh-cn。详见 https://serpapi.com/google-languages",
                "default": "en",
            },
            "gl": {
                "type": "string",
                "description": "搜索国家/地区代码，如 us、cn、uk。详见 https://serpapi.com/google-countries",
                "default": "us",
            },
            "location": {
                "type": "string",
                "description": "可选。搜索发起位置（城市等），用于模拟当地用户。",
            },
            "result_type": {
                "type": "string",
                "description": "Result type: 'link' for links only, or omit for full results.",
                "enum": ["link", "full"],
                "default": "full",
            },
        },
        "required": ["query"],
    },
)
def google_search(params: dict[str, Any] | None = None, **kwargs) -> dict:
    """调用 SerpAPI 执行 Google 网页搜索。"""
    params = params or kwargs
    query = (params.get("query") or "").strip()
    if not query:
        return {"error": "请输入搜索关键词。"}

    api_key = os.getenv("serpapi_api_key")
    if not api_key:
        return {
            "error": "未配置 SerpAPI API Key。请在环境变量中设置 serpapi_api_key，或从 https://serpapi.com/manage-api-key 获取。"
        }

    hl = params.get("hl", "en")
    gl = params.get("gl", "us")
    location = (params.get("location") or "").strip()
    imgsz = params.get("imgsz", "m")

    if hl not in _VALID_LANGUAGES:
        return {
            "error": f"无效的语言代码 'hl': {hl}。请参考 https://serpapi.com/google-languages"
        }
    if gl not in _VALID_COUNTRIES:
        return {
            "error": f"无效的国家代码 'gl': {gl}。请参考 https://serpapi.com/google-countries"
        }

    request_params = {
        "api_key": api_key,
        "q": query,
        "engine": "google",
        "google_domain": "google.com",
        "gl": gl,
        "hl": hl,
        "imgsz": imgsz,
    }
    if location:
        request_params["location"] = location

    try:
        response = requests.get(SERP_API_URL, params=request_params, timeout=30)
        response.raise_for_status()
        data = _parse_search_response(response.json())
        report = _format_search_results_as_text(data)
        return {"report": report, "raw": data}
    except requests.exceptions.RequestException as e:
        return {
            "error": f"调用搜索接口时出错: {str(e)}。可参考 https://serpapi.com/locations-api 查看有效位置列表。"
        }
