from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import orjson
except Exception:  # pragma: no cover
    orjson = None  # type: ignore[assignment]

from config import DEFAULT_LLM_MODEL, MODEL_API_BASE_URL, MODEL_API_KEY, TREE_BUILDER_PRESET_PATH
from orchestrator.utils.naming import to_pascal_case
from training.reward_topk import JudgeTopKResult, normalize_judge_payload, parse_topk_completion


@dataclass(frozen=True)
class SkillCard:
    llm_id: str
    cid: str
    worker_id: str
    description: str


def _json_dumps(payload: Any) -> str:
    if orjson is not None:
        return orjson.dumps(payload, option=orjson.OPT_SORT_KEYS).decode("utf-8")
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def load_skill_cards_from_preset(path: str | Path) -> dict[str, SkillCard]:
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to load judge skill cards") from exc

    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    nodes = payload.get("nodes", []) if isinstance(payload, dict) else []
    cards: dict[str, SkillCard] = {}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        if str(node.get("type") or "").strip() != "leaf":
            continue
        cid = str(node.get("cid") or "").strip()
        worker_id = str(node.get("worker_id") or "").strip()
        llm_id = to_pascal_case(worker_id or cid.split(".")[-1])
        if not llm_id:
            continue
        previous = cards.get(llm_id)
        if previous is not None and previous.cid != cid:
            raise ValueError(f"Duplicate judge skill id '{llm_id}' for CIDs '{previous.cid}' and '{cid}'")
        cards[llm_id] = SkillCard(
            llm_id=llm_id,
            cid=cid,
            worker_id=worker_id,
            description=str(node.get("description") or "").strip(),
        )
    return cards


def build_judge_prompt(*, query: str, ranked_ids: Sequence[str], skill_cards: dict[str, SkillCard]) -> str:
    ranking_lines = []
    card_lines = []
    for index, leaf_id in enumerate(ranked_ids, start=1):
        ranking_lines.append(f"{index}. {leaf_id}")
        card = skill_cards.get(str(leaf_id).strip())
        if card is None:
            card_lines.append(f"- {leaf_id}: (unknown skill id)")
        else:
            card_lines.append(f"- {leaf_id}: {card.description or '(no description)'}")
    return (
        "You are evaluating a skill retriever.\n\n"
        f"User query:\n{query}\n\n"
        "Candidate ranking produced by the model:\n"
        f"{chr(10).join(ranking_lines) or '(none)'}\n\n"
        "Skill cards:\n"
        f"{chr(10).join(card_lines) or '(none)'}\n\n"
        "Score each ranked item for relevance to the query using 0-5 where 5 is best.\n"
        "Return JSON only with keys: format_valid, duplicates, item_scores, overall_score, missed_better_skill, reason.\n"
        "item_scores must be a list of objects with keys: rank, id, score."
    )


def build_global_skill_judge_prompt(
    *,
    query: str,
    candidate_ids: Sequence[str],
    skill_cards: dict[str, SkillCard],
) -> str:
    skill_lines: list[str] = []
    for leaf_id in candidate_ids:
        card = skill_cards.get(str(leaf_id).strip())
        desc = "(unknown skill id)" if card is None else (card.description or "(no description)")
        skill_lines.append(f"- {leaf_id}: {desc}")

    return (
        "You are a judge for skill retrieval.\n\n"
        "Evaluation goal: for each candidate skill, determine whether this skill can COMPLETE the user query.\n"
        "Use a 0-5 score where:\n"
        "- 5: can directly complete the query end-to-end\n"
        "- 3: can partially complete but not end-to-end\n"
        "- 0: cannot help complete the query\n\n"
        f"User query:\n{query}\n\n"
        "Candidate skills (name: description):\n"
        f"{chr(10).join(skill_lines) or '(none)'}\n\n"
        "For EACH candidate skill, produce output in this order:\n"
        "1) reasoning: one short sentence on whether it can complete the query\n"
        "2) score: a number from 0 to 5\n\n"
        "You must do reasoning first, then score for every skill.\n\n"
        "Final answer JSON schema:\n"
        "{\n"
        '  "skills": [\n'
        '    {"id": "SkillName", "score": 4.5, "reasoning": "short reason"}\n'
        "  ]\n"
        "}\n"
        "JSON only in the final answer block."
    )


class JudgeCache:
    def __init__(self, cache_dir: str | Path) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for_key(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path_for_key(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, payload: dict[str, Any]) -> None:
        self._path_for_key(key).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class TopKJudge:
    def __init__(
        self,
        *,
        model: str = DEFAULT_LLM_MODEL,
        base_url: str = MODEL_API_BASE_URL,
        api_key: str = MODEL_API_KEY,
        preset_path: str | Path = TREE_BUILDER_PRESET_PATH,
        cache_dir: str | Path = "training/output/judge_cache",
        request_timeout: float = 120.0,
        max_retries: int = 2,
        io_log_fn: Any | None = None,
        client: Any | None = None,
    ) -> None:
        self._model = str(model or "").strip()
        self._base_url = str(base_url or "").strip()
        self._api_key = str(api_key or "").strip()
        self._skill_cards = load_skill_cards_from_preset(preset_path)
        self._skill_cards_version = hashlib.sha256(
            _json_dumps(
                {
                    key: {
                        "cid": value.cid,
                        "worker_id": value.worker_id,
                        "description": value.description,
                    }
                    for key, value in sorted(self._skill_cards.items())
                }
            ).encode("utf-8")
        ).hexdigest()
        self._cache = JudgeCache(cache_dir)
        self._request_timeout = float(request_timeout) if float(request_timeout) > 0 else 120.0
        self._max_retries = max(0, int(max_retries))
        self._io_log_fn = io_log_fn
        if client is None:
            try:
                from openai import OpenAI
            except ModuleNotFoundError as exc:  # pragma: no cover
                raise RuntimeError("openai package is required for judge inference") from exc
            client = OpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=self._request_timeout,
                max_retries=self._max_retries,
            )
        self._client = client
        # Keep a compatibility slot for tests that monkey-patch judge._llm.
        self._llm = None

    def _log_io(self, message: str) -> None:
        if self._io_log_fn is None:
            return
        try:
            self._io_log_fn(str(message))
        except Exception:
            pass

    def _extract_message_content(self, message: Any) -> str:
        if message is None:
            return ""
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
                    continue
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        return ""

    def _complete(self, *, messages: list[dict[str, str]], max_tokens: int) -> list[str]:
        self._log_io(
            "[JUDGE REQUEST] "
            + json.dumps(
                {
                    "model": self._model,
                    "max_tokens": int(max_tokens),
                    "timeout_seconds": float(self._request_timeout),
                    "messages": messages,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        if self._llm is not None and hasattr(self._llm, "complete"):
            outputs = list(
                self._llm.complete(
                    self._model,
                    messages=messages,
                    max_tokens=max_tokens,
                )
                or []
            )
            self._log_io(
                "[JUDGE RESPONSE] "
                + json.dumps({"outputs": outputs}, ensure_ascii=False, indent=2)
            )
            return outputs
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            stream=False,
            max_tokens=int(max_tokens),
            timeout=self._request_timeout,
        )
        try:
            choices = list(getattr(response, "choices", []) or [])
        except Exception:
            choices = []
        outputs: list[str] = []
        for choice in choices:
            message = getattr(choice, "message", None)
            if message is None and isinstance(choice, dict):
                message = choice.get("message")
            outputs.append(self._extract_message_content(message))
        final_outputs = outputs if outputs else [""]
        self._log_io(
            "[JUDGE RESPONSE] "
            + json.dumps({"outputs": final_outputs}, ensure_ascii=False, indent=2)
        )
        return final_outputs

    def cache_key(self, *, query: str, ranked_ids: Sequence[str]) -> str:
        payload = {
            "model": self._model,
            "query": str(query or "").strip(),
            "ranked_ids": [str(item).strip() for item in ranked_ids if str(item).strip()],
            "cards_version": self._skill_cards_version,
        }
        return hashlib.sha256(_json_dumps(payload).encode("utf-8")).hexdigest()

    def _global_cache_key(self, *, query: str, candidate_ids: Sequence[str]) -> str:
        payload = {
            "model": self._model,
            "query": str(query or "").strip(),
            "candidate_ids": sorted(str(item).strip() for item in candidate_ids if str(item).strip()),
            "cards_version": self._skill_cards_version,
            "mode": "global_scoring",
        }
        return hashlib.sha256(_json_dumps(payload).encode("utf-8")).hexdigest()

    def judge(self, *, query: str, ranked_ids: Sequence[str]) -> JudgeTopKResult:
        key = self.cache_key(query=query, ranked_ids=ranked_ids)
        cached = self._cache.get(key)
        if cached is not None:
            self._log_io(
                "[JUDGE CACHE HIT] "
                + json.dumps(
                    {
                        "mode": "single",
                        "cache_key": key,
                        "query": str(query or ""),
                        "ranked_ids": [str(item) for item in ranked_ids],
                        "cached_payload": cached,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return normalize_judge_payload(cached)

        prompt = build_judge_prompt(query=query, ranked_ids=ranked_ids, skill_cards=self._skill_cards)
        outputs = self._complete(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        payload = _parse_json_payload(outputs[0] if outputs else "")
        self._log_io(
            "[JUDGE PARSED] "
            + json.dumps(
                {"mode": "single", "cache_key": key, "parsed_payload": payload},
                ensure_ascii=False,
                indent=2,
            )
        )
        self._cache.put(key, payload)
        return normalize_judge_payload(payload)

    def judge_group(self, *, query: str, ranked_id_groups: Sequence[Sequence[str]]) -> list[JudgeTopKResult]:
        groups = [
            [str(item).strip() for item in (group or []) if str(item).strip()]
            for group in ranked_id_groups
        ]
        if not groups:
            return []
        merged_ids: list[str] = []
        seen_ids: set[str] = set()
        for group in groups:
            for leaf_id in group:
                if leaf_id in seen_ids:
                    continue
                seen_ids.add(leaf_id)
                merged_ids.append(leaf_id)
        if not merged_ids:
            return [
                JudgeTopKResult(
                    format_valid=False,
                    duplicates=[],
                    item_scores=[],
                    overall_score=0.0,
                    missed_better_skill=True,
                    reason="empty ranked_id_groups",
                )
                for _ in groups
            ]

        seed = int(hashlib.sha256(f"{query}|{','.join(sorted(merged_ids))}".encode("utf-8")).hexdigest()[:8], 16)
        shuffled_ids = list(merged_ids)
        random.Random(seed).shuffle(shuffled_ids)

        global_key = self._global_cache_key(query=query, candidate_ids=shuffled_ids)
        cached = self._cache.get(global_key)
        if cached is not None:
            self._log_io(
                "[JUDGE CACHE HIT] "
                + json.dumps(
                    {
                        "mode": "global_scoring",
                        "cache_key": global_key,
                        "query": str(query or ""),
                        "candidate_ids": shuffled_ids,
                        "cached_payload": cached,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            global_payload = cached
        else:
            prompt = build_global_skill_judge_prompt(
                query=query,
                candidate_ids=shuffled_ids,
                skill_cards=self._skill_cards,
            )
            outputs = self._complete(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2048,
            )
            global_payload = _parse_json_payload(outputs[0] if outputs else "")
            self._log_io(
                "[JUDGE PARSED] "
                + json.dumps(
                    {
                        "mode": "global_scoring",
                        "cache_key": global_key,
                        "parsed_payload": global_payload,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            self._cache.put(global_key, global_payload)

        score_map, reason_map = _extract_skill_scores(global_payload)
        universe_max = max((score_map.get(leaf_id, 0.0) for leaf_id in merged_ids), default=0.0)
        results: list[JudgeTopKResult] = []
        for group in groups:
            item_scores = []
            group_seen: set[str] = set()
            duplicates: list[str] = []
            for rank, leaf_id in enumerate(group, start=1):
                if leaf_id in group_seen:
                    duplicates.append(leaf_id)
                    continue
                group_seen.add(leaf_id)
                item_scores.append(
                    {
                        "rank": int(rank),
                        "id": leaf_id,
                        "score": float(score_map.get(leaf_id, 0.0)),
                    }
                )
            payload = {
                "format_valid": bool(item_scores),
                "duplicates": duplicates,
                "item_scores": item_scores,
                "overall_score": (
                    sum(float(item["score"]) for item in item_scores) / len(item_scores)
                    if item_scores
                    else 0.0
                ),
                "missed_better_skill": (
                    bool(item_scores)
                    and max(float(item["score"]) for item in item_scores) + 1e-8 < float(universe_max)
                ) or not bool(item_scores),
                "reason": " | ".join(
                    f"{leaf_id}: {reason_map.get(leaf_id, '')}".strip()
                    for leaf_id in group[:3]
                    if reason_map.get(leaf_id, "")
                ),
            }
            results.append(normalize_judge_payload(payload))
        return results

    def skill_cards(self) -> dict[str, SkillCard]:
        return dict(self._skill_cards)


def _parse_json_payload(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        return {
            "format_valid": False,
            "duplicates": [],
            "item_scores": [],
            "overall_score": 0.0,
            "missed_better_skill": True,
            "reason": "empty judge output",
        }
    try:
        return json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except Exception:
                pass
    return {
        "format_valid": False,
        "duplicates": [],
        "item_scores": [],
        "overall_score": 0.0,
        "missed_better_skill": True,
        "reason": f"failed to parse judge JSON: {raw[:200]}",
    }


def _extract_skill_scores(payload: dict[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    items = payload.get("skills", []) if isinstance(payload, dict) else []
    if not isinstance(items, list):
        items = []
    score_map: dict[str, float] = {}
    reason_map: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        leaf_id = str(item.get("id") or "").strip()
        if not leaf_id:
            continue
        try:
            score = float(item.get("score") or 0.0)
        except Exception:
            score = 0.0
        score_map[leaf_id] = score
        reason = str(item.get("reasoning") or item.get("reason") or "").strip()
        if reason:
            reason_map[leaf_id] = reason
    return score_map, reason_map


def judge_completion_text(
    *,
    judge: TopKJudge,
    query: str,
    completion_text: str,
    allowed_ids: Iterable[str],
    top_k: int,
) -> tuple[JudgeTopKResult, dict[str, Any]]:
    parsed = parse_topk_completion(completion_text, allowed_ids=set(allowed_ids), top_k=top_k)
    judge_result = judge.judge(query=query, ranked_ids=parsed.ids)
    return judge_result, {
        "parsed_completion": asdict(parsed),
        "judge_result": asdict(judge_result),
    }
