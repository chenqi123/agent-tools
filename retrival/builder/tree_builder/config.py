from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

from config import (
    DEFAULT_LLM_MODEL,
    MODEL_API_BASE_URL,
    MODEL_API_KEY,
    PROJECT_ROOT,
    TREE_BUILDER_BRANCHING_FACTOR,
    TREE_BUILDER_CACHING,
    TREE_BUILDER_MAX_DEPTH,
    TREE_BUILDER_CONTEXT_WINDOW,
    TREE_BUILDER_MAX_OUTPUT_TOKENS,
    TREE_BUILDER_MAX_WORKERS,
    TREE_BUILDER_NUM_RETRIES,
    TREE_BUILDER_POSTPROCESS_ENABLED,
    TREE_BUILDER_POSTPROCESS_MAX_PASSES,
    TREE_BUILDER_POSTPROCESS_MIN_SKILLS,
    TREE_BUILDER_EQUIV_GROUPING_ENABLED,
    TREE_BUILDER_EQUIV_MAX_GROUPS_PER_PARENT,
    TREE_BUILDER_EQUIV_ALLOW_SINGLETON_GROUPS,
    TREE_BUILDER_EQUIV_MIN_LEXICAL_SIMILARITY,
    TREE_BUILDER_PRESET_PATH,
    TREE_BUILDER_ROOT_CATEGORIES,
    TREE_BUILDER_SKILLS_DIR,
    TREE_BUILDER_TIMEOUT,
)

# Keep same public names AgentSkillOS expects.
LLM_MODEL = DEFAULT_LLM_MODEL
LLM_API_KEY = MODEL_API_KEY
LLM_BASE_URL = MODEL_API_BASE_URL

SKILLS_DIR = TREE_BUILDER_SKILLS_DIR
PRESET_PATH = TREE_BUILDER_PRESET_PATH

BRANCHING_FACTOR = TREE_BUILDER_BRANCHING_FACTOR
MAX_DEPTH = TREE_BUILDER_MAX_DEPTH

TREE_BUILD_MAX_WORKERS = TREE_BUILDER_MAX_WORKERS
TREE_BUILD_CACHING = TREE_BUILDER_CACHING
TREE_BUILD_NUM_RETRIES = TREE_BUILDER_NUM_RETRIES
TREE_BUILD_TIMEOUT = TREE_BUILDER_TIMEOUT
TREE_BUILD_CONTEXT_WINDOW = TREE_BUILDER_CONTEXT_WINDOW
TREE_BUILD_MAX_OUTPUT_TOKENS = TREE_BUILDER_MAX_OUTPUT_TOKENS
TREE_BUILD_POSTPROCESS_ENABLED = TREE_BUILDER_POSTPROCESS_ENABLED
TREE_BUILD_POSTPROCESS_MAX_PASSES = TREE_BUILDER_POSTPROCESS_MAX_PASSES
TREE_BUILD_POSTPROCESS_MIN_SKILLS = TREE_BUILDER_POSTPROCESS_MIN_SKILLS
TREE_BUILD_EQUIV_GROUPING_ENABLED = TREE_BUILDER_EQUIV_GROUPING_ENABLED
TREE_BUILD_EQUIV_MAX_GROUPS_PER_PARENT = TREE_BUILDER_EQUIV_MAX_GROUPS_PER_PARENT
TREE_BUILD_EQUIV_ALLOW_SINGLETON_GROUPS = TREE_BUILDER_EQUIV_ALLOW_SINGLETON_GROUPS
TREE_BUILD_EQUIV_MIN_LEXICAL_SIMILARITY = TREE_BUILDER_EQUIV_MIN_LEXICAL_SIMILARITY

MIN_CACHE_TTL_SECONDS = 31_536_000


def _slug_term(value: str, fallback: str = "category") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", str(value or ""))
    cleaned = cleaned.replace("_", "-").lower()
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    if not cleaned:
        cleaned = fallback
    if not cleaned[0].isalpha():
        cleaned = f"n-{cleaned}"
    return cleaned


def _normalize_root_categories(raw_categories) -> Optional[dict]:
    """
    Normalize root categories from config.py.

    Supported formats:
    - [] / None: use built-in defaults
    - ["Research", "Development"]
    - [{"id": "research", "name": "Research", "description": "..."}, ...]
    """
    if not raw_categories:
        return None
    if not isinstance(raw_categories, list):
        raise ValueError("TREE_BUILDER_ROOT_CATEGORIES must be a list.")

    normalized: dict[str, dict] = {}
    for item in raw_categories:
        if isinstance(item, str):
            name = item.strip()
            if not name:
                continue
            category_id = _slug_term(name, fallback="category")
            description = f"Skills related to {name.lower()}."
        elif isinstance(item, dict):
            name = str(item.get("name") or item.get("id") or "").strip()
            if not name:
                raise ValueError("Each TREE_BUILDER_ROOT_CATEGORIES dict item must include 'name' or 'id'.")
            category_id = _slug_term(str(item.get("id") or name), fallback="category")
            description = str(item.get("description") or f"Skills related to {name.lower()}.").strip()
        else:
            raise ValueError("TREE_BUILDER_ROOT_CATEGORIES items must be strings or dicts.")

        if category_id in normalized:
            raise ValueError(f"Duplicate TREE_BUILDER_ROOT_CATEGORIES id: {category_id}")
        normalized[category_id] = {
            "name": name,
            "description": description,
        }

    return normalized or None


@dataclass(frozen=True)
class TreeBuildConfig:
    max_workers: int = TREE_BUILD_MAX_WORKERS
    caching: bool = TREE_BUILD_CACHING
    num_retries: int = TREE_BUILD_NUM_RETRIES
    timeout: float = TREE_BUILD_TIMEOUT
    postprocess_enabled: bool = TREE_BUILD_POSTPROCESS_ENABLED
    postprocess_max_passes: int = TREE_BUILD_POSTPROCESS_MAX_PASSES
    postprocess_min_skills: int = TREE_BUILD_POSTPROCESS_MIN_SKILLS
    equiv_grouping_enabled: bool = TREE_BUILD_EQUIV_GROUPING_ENABLED
    equiv_max_groups_per_parent: int = TREE_BUILD_EQUIV_MAX_GROUPS_PER_PARENT
    equiv_allow_singleton_groups: bool = TREE_BUILD_EQUIV_ALLOW_SINGLETON_GROUPS
    equiv_min_lexical_similarity: float = TREE_BUILD_EQUIV_MIN_LEXICAL_SIMILARITY
    deterministic_prompts: bool = True
    discovery_seed: int = 42
    prompt_fingerprint_version: str = "v1"
    cache_observability: bool = True


@dataclass(frozen=True)
class TreeManagerConfig:
    branching_factor: int = BRANCHING_FACTOR
    max_depth: int = MAX_DEPTH
    root_categories: Optional[dict] = None
    build: TreeBuildConfig = field(default_factory=TreeBuildConfig)


@dataclass(frozen=True)
class _Config:
    llm_model: str = LLM_MODEL
    llm_api_key: str = LLM_API_KEY
    llm_base_url: str = LLM_BASE_URL

    def manager_config(self) -> TreeManagerConfig:
        return TreeManagerConfig(root_categories=_normalize_root_categories(TREE_BUILDER_ROOT_CATEGORIES))


def get_config() -> _Config:
    return _Config()
