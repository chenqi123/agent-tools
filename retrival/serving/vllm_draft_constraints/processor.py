from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from .cid_catalog import LeafIdCatalog

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _parse_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            decoded = json.loads(text)
        except Exception:
            decoded = None
        if isinstance(decoded, list):
            return [str(item).strip() for item in decoded if str(item).strip()]
        return [item.strip() for item in text.split(",") if item.strip()]
    return []


@dataclass(frozen=True)
class _ConstraintState:
    used_ids: tuple[str, ...]
    line_count: int
    mode: str
    partial: tuple[int, ...]


class _TopKLeafIdConstraint:
    def __init__(self, *, tokenizer: Any, allowed_ids: Iterable[str], top_k: int) -> None:
        self._top_k = max(1, int(top_k))
        self._tokenizer = tokenizer
        self._id_tokens: dict[str, tuple[int, ...]] = {}
        for leaf_id in allowed_ids:
            text = str(leaf_id or "").strip()
            if not text:
                continue
            tokens = tuple(tokenizer.encode(text, add_special_tokens=False))
            if not tokens:
                continue
            self._id_tokens[text] = tokens
        if not self._id_tokens:
            raise ValueError("TopK leaf-id constraint requires at least one allowed leaf id")
        if len(self._id_tokens) < self._top_k:
            raise ValueError(
                f"TopK leaf-id constraint requires at least top_k unique ids: "
                f"got {len(self._id_tokens)} < top_k={self._top_k}"
            )
        separator = tuple(tokenizer.encode("\n", add_special_tokens=False))
        if not separator:
            raise ValueError("Tokenizer must encode newline for constrained top-k decoding")
        self._separator = separator
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("Tokenizer must define eos_token_id for constrained top-k decoding")
        self._eos_token_id = int(eos)

    def allowed_next_tokens(self, generated_tokens: Sequence[int]) -> list[int]:
        allowed = self._allowed_next_tokens_cached(tuple(int(token) for token in generated_tokens))
        if allowed:
            return sorted(allowed)
        return [self._eos_token_id]

    @lru_cache(maxsize=8192)
    def _allowed_next_tokens_cached(self, generated_tokens: tuple[int, ...]) -> tuple[int, ...]:
        states = self._advance_states(generated_tokens)
        allowed: set[int] = set()
        for state in states:
            allowed.update(self._allowed_for_state(state))
        return tuple(sorted(allowed))

    def _advance_states(self, generated_tokens: tuple[int, ...]) -> set[_ConstraintState]:
        states: set[_ConstraintState] = {_ConstraintState(used_ids=(), line_count=0, mode="line", partial=())}
        for token in generated_tokens:
            next_states: set[_ConstraintState] = set()
            for state in states:
                next_states.update(self._consume_token(state, int(token)))
            if not next_states:
                return set()
            states = next_states
        return states

    def _consume_token(self, state: _ConstraintState, token: int) -> set[_ConstraintState]:
        if state.mode == "line":
            candidates = self._remaining_id_tokens(state.used_ids)
            updated_partial = state.partial + (token,)
            next_states: set[_ConstraintState] = set()
            for leaf_id, token_seq in candidates.items():
                if token_seq[: len(updated_partial)] != updated_partial:
                    continue
                if len(updated_partial) == len(token_seq):
                    next_states.add(
                        _ConstraintState(
                            used_ids=tuple(sorted((*state.used_ids, leaf_id))),
                            line_count=state.line_count + 1,
                            mode="after_id",
                            partial=(),
                        )
                    )
                else:
                    next_states.add(
                        _ConstraintState(
                            used_ids=state.used_ids,
                            line_count=state.line_count,
                            mode="line",
                            partial=updated_partial,
                        )
                    )
            return next_states
        if state.mode == "after_id":
            if state.line_count >= self._top_k:
                return set()
            if token != self._separator[0]:
                return set()
            if len(self._separator) == 1:
                return {
                    _ConstraintState(
                        used_ids=state.used_ids,
                        line_count=state.line_count,
                        mode="line",
                        partial=(),
                    )
                }
            return {
                _ConstraintState(
                    used_ids=state.used_ids,
                    line_count=state.line_count,
                    mode="sep",
                    partial=(token,),
                )
            }
        if state.mode == "sep":
            updated_partial = state.partial + (token,)
            if self._separator[: len(updated_partial)] != updated_partial:
                return set()
            if len(updated_partial) == len(self._separator):
                return {
                    _ConstraintState(
                        used_ids=state.used_ids,
                        line_count=state.line_count,
                        mode="line",
                        partial=(),
                    )
                }
            return {
                _ConstraintState(
                    used_ids=state.used_ids,
                    line_count=state.line_count,
                    mode="sep",
                    partial=updated_partial,
                )
            }
        return set()

    def _allowed_for_state(self, state: _ConstraintState) -> set[int]:
        if state.mode == "line":
            allowed: set[int] = set()
            for token_seq in self._remaining_id_tokens(state.used_ids).values():
                if token_seq[: len(state.partial)] != state.partial:
                    continue
                if len(token_seq) > len(state.partial):
                    allowed.add(int(token_seq[len(state.partial)]))
            return allowed
        if state.mode == "after_id":
            if state.line_count < self._top_k:
                return {int(self._separator[0])}
            return {self._eos_token_id}
        if state.mode == "sep":
            if len(self._separator) > len(state.partial):
                return {int(self._separator[len(state.partial)])}
        return set()

    def _remaining_id_tokens(self, used_ids: tuple[str, ...]) -> dict[str, tuple[int, ...]]:
        if not used_ids:
            return self._id_tokens
        used = set(used_ids)
        return {leaf_id: tokens for leaf_id, tokens in self._id_tokens.items() if leaf_id not in used}


class WrappedCIDTrieProcessor:
    """
    vLLM custom logits processor aligned with MVP2/3 top-k rollout decoding.

    Supported request-level parameters in `vllm_xargs` / `extra_args`:
      {
        "constraint_type": "leaf_id_multicid_trie",
        "top_k": 10,
        "leaf_ids_json": "[\"DataProcessing\", \"WeatherLookup\"]",
        "excluded_leaf_ids_json": "[\"DataProcessing\"]",
        "allow_user_nodes": false,
        "max_candidates": 512
      }

    Behavior:
    - Constrains outputs to PascalCase leaf worker ids.
    - Enforces exactly `top_k` lines.
    - Forbids duplicates within a single completion.
    - Allows EOS only after the `top_k`-th unique id is completed.
    """

    def __init__(self, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self._tokenizer = tokenizer
        self._catalog = LeafIdCatalog.from_config()
        self._constraint_cache: Dict[Tuple[Tuple[str, ...], int], _TopKLeafIdConstraint] = {}
        self._enabled = False
        self._allow_user_nodes = False
        self._max_candidates = 512
        self._top_k = 1
        self._leaf_ids: tuple[str, ...] = ()
        self._excluded_leaf_ids: set[str] = set()
        self._history: List[int] = []

    @staticmethod
    def _extract_constraint_args(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        for key in ("extra_args", "vllm_xargs"):
            payload = kwargs.get(key)
            if isinstance(payload, dict):
                return payload
        return {}

    @staticmethod
    def _coerce_int(value: Any, default: int) -> int:
        try:
            return int(value)
        except Exception:
            return int(default)

    def update_state(self, token_ids: Iterable[int] | None = None, *args: Any, **kwargs: Any) -> None:
        del args
        params = self._extract_constraint_args(kwargs)
        constraint_type = str(params.get("constraint_type") or "").strip()
        self._enabled = constraint_type in {
            "leaf_id_multicid_trie",
            "leaf_id_token_trie",
            "leaf_id_topk",
        }
        self._allow_user_nodes = bool(params.get("allow_user_nodes", False))
        self._max_candidates = max(0, self._coerce_int(params.get("max_candidates"), 512))
        self._top_k = max(1, self._coerce_int(params.get("top_k"), 1))
        inline_leaf_ids = _parse_string_list(params.get("leaf_ids_json"))
        if not inline_leaf_ids:
            inline_leaf_ids = _parse_string_list(params.get("leaf_ids"))
        self._leaf_ids = tuple(inline_leaf_ids)
        self._excluded_leaf_ids = set(_parse_string_list(params.get("excluded_leaf_ids_json")))
        if not self._excluded_leaf_ids:
            self._excluded_leaf_ids = set(_parse_string_list(params.get("excluded_leaf_ids")))

        if token_ids is None:
            return
        self._history = [int(token_id) for token_id in token_ids]

    def _active_leaf_ids(self) -> tuple[str, ...]:
        if self._leaf_ids:
            candidates = list(self._leaf_ids)
        else:
            candidates = self._catalog.all_leaf_ids(
                allow_user_nodes=self._allow_user_nodes,
                max_candidates=self._max_candidates,
            )
        if self._excluded_leaf_ids:
            excluded = set(self._excluded_leaf_ids)
            candidates = [leaf_id for leaf_id in candidates if leaf_id not in excluded]
        return tuple(sorted({str(item).strip() for item in candidates if str(item).strip()}))

    def _active_constraint(self) -> _TopKLeafIdConstraint:
        active_leaf_ids = self._active_leaf_ids()
        cache_key = (active_leaf_ids, int(self._top_k))
        cached = self._constraint_cache.get(cache_key)
        if cached is not None:
            return cached
        constraint = _TopKLeafIdConstraint(
            tokenizer=self._tokenizer,
            allowed_ids=active_leaf_ids,
            top_k=self._top_k,
        )
        self._constraint_cache[cache_key] = constraint
        return constraint

    def _allowed_tokens(self) -> set[int]:
        constraint = self._active_constraint()
        return set(constraint.allowed_next_tokens(self._history))

    def apply(self, logits: Any, *args: Any, **kwargs: Any) -> Any:
        del args
        self.update_state(kwargs.get("token_ids"), **kwargs)
        if not self._enabled:
            return logits

        allowed = self._allowed_tokens()
        if not allowed:
            return logits

        if torch is not None and isinstance(logits, torch.Tensor):
            masked = torch.full_like(logits, float("-inf"))
            indices = torch.tensor(sorted(allowed), device=logits.device, dtype=torch.long)
            if logits.dim() == 1:
                masked[indices] = logits[indices]
                return masked
            masked[:, indices] = logits[:, indices]
            return masked

        try:
            import numpy as np  # type: ignore

            masked = np.full_like(logits, -math.inf)
            idx = sorted(allowed)
            if getattr(logits, "ndim", 1) == 1:
                masked[idx] = logits[idx]
                return masked
            masked[:, idx] = logits[:, idx]
            return masked
        except Exception:
            return logits

    def __call__(self, logits: Any, *args: Any, **kwargs: Any) -> Any:
        return self.apply(logits, *args, **kwargs)
