"""Google 图片搜索工具，基于 SerpAPI。"""
import json
import os
from itertools import islice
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


def _parse_image_response(response: dict, max_results: int) -> dict:
    result = {}
    if "images_results" in response:
        result["images"] = [
            {
                "title": item.get("title", ""),
                "image": item.get("original", ""),
                "thumbnail": item.get("thumbnail", ""),
                "url": item.get("link", ""),
                "height": item.get("original_height", ""),
                "width": item.get("original_width", ""),
                "source": item.get("source", ""),
            }
            for item in islice(response["images_results"], max_results)
        ]
    return result


def _format_image_results_as_text(images: list[dict]) -> str:
    parts = []
    for item in images:
        img_url = item.get("image") or item.get("thumbnail") or ""
        title = item.get("title") or "Image"
        if img_url:
            parts.append(f"![{title}]({img_url})")
    return "\n\n".join(parts) if parts else ""


@tool(
    name="google_image_search",
    description="执行 Google 图片搜索并返回图片链接与缩略图。输入应为图片搜索关键词。A tool for Google image search, returning image URLs and thumbnails.",
    input_params={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "图片搜索关键词 / Image search query.",
            },
            "hl": {
                "type": "string",
                "description": "搜索界面语言代码。详见 https://serpapi.com/google-languages",
                "default": "en",
            },
            "gl": {
                "type": "string",
                "description": "国家/地区代码。详见 https://serpapi.com/google-countries",
                "default": "us",
            },
            "location": {
                "type": "string",
                "description": "可选。搜索发起位置。",
            },
            "max_results": {
                "type": "integer",
                "description": "返回图片数量上限（1-20）",
                "minimum": 1,
                "maximum": 20,
                "default": 3,
            },
        },
        "required": ["query"],
    },
)
def google_image_search(params: dict[str, Any] | None = None, **kwargs) -> dict:
    """调用 SerpAPI 执行 Google 图片搜索。"""
    params = params or kwargs
    query = (params.get("query") or "").strip()
    if not query:
        return {"error": "请输入图片搜索关键词。"}

    api_key = os.getenv("serpapi_api_key")
    if not api_key:
        return {
            "error": "未配置 SerpAPI API Key。请在环境变量中设置 serpapi_api_key。"
        }

    hl = params.get("hl", "en")
    gl = params.get("gl", "us")
    location = (params.get("location") or "").strip()
    max_results = min(20, max(1, int(params.get("max_results", 3))))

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
        "engine": "google_images",
        "gl": gl,
        "hl": hl,
    }
    if location:
        request_params["location"] = location

    try:
        response = requests.get(SERP_API_URL, params=request_params, timeout=30)
        response.raise_for_status()
        data = _parse_image_response(response.json(), max_results)
        images = data.get("images", [])
        report = _format_image_results_as_text(images)
        return {"report": report, "raw": data, "images": images}
    except requests.exceptions.RequestException as e:
        return {
            "error": f"调用图片搜索接口时出错: {str(e)}。可参考 https://serpapi.com/locations-api。"
        }
