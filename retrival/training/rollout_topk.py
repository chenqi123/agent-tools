from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Sequence

from training.reward_topk import ParsedTopKCompletion, parse_topk_completion


@dataclass(frozen=True)
class TopKRolloutSample:
    text: str
    parsed: ParsedTopKCompletion


@dataclass(frozen=True)
class _ConstraintState:
    used_ids: tuple[str, ...]
    line_count: int
    mode: str
    partial: tuple[int, ...]


class TopKPrefixConstraint:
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
            raise ValueError("TopKPrefixConstraint requires at least one allowed leaf id")
        if len(self._id_tokens) < self._top_k:
            raise ValueError(
                f"TopKPrefixConstraint requires at least top_k unique ids: "
                f"got {len(self._id_tokens)} < top_k={self._top_k}"
            )
        separator = tuple(tokenizer.encode("\n", add_special_tokens=False))
        if not separator:
            raise ValueError("Tokenizer must encode newline for constrained top-k rollout")
        self._separator = separator
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("Tokenizer must define eos_token_id for constrained top-k rollout")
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


def _apply_chat_template(tokenizer: Any, messages: list[dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            pass
    lines: list[str] = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = str(item.get("content") or "")
        lines.append(f"<|{role}|>\n{content}")
    lines.append("<|assistant|>")
    return "\n".join(lines)


def _resolve_model_device(model: Any) -> Any:
    device = getattr(model, "device", None)
    if device is not None:
        return device
    module = getattr(model, "module", None)
    if module is not None:
        module_device = getattr(module, "device", None)
        if module_device is not None:
            return module_device
        try:
            return next(module.parameters()).device
        except Exception:
            pass
    try:
        return next(model.parameters()).device
    except Exception:
        return "cpu"


def sample_topk_completions_with_model(
    *,
    model: Any,
    tokenizer: Any,
    messages: list[dict],
    rollout_count: int,
    top_k: int,
    allowed_ids: Sequence[str],
    max_new_tokens: int = 96,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> list[TopKRolloutSample]:
    prompt_text = _apply_chat_template(tokenizer, messages)
    encoded = tokenizer(prompt_text, return_tensors="pt")
    model_device = _resolve_model_device(model)
    encoded = {key: value.to(model_device) for key, value in encoded.items()}
    constraint = TopKPrefixConstraint(tokenizer=tokenizer, allowed_ids=allowed_ids, top_k=top_k)
    prompt_len = encoded["input_ids"].shape[1]

    def prefix_allowed_tokens_fn(batch_id: int, input_ids: Any) -> list[int]:
        row_tokens = input_ids.tolist()
        generated_tokens = row_tokens[prompt_len:]
        return constraint.allowed_next_tokens(generated_tokens)

    outputs = model.generate(
        **encoded,
        do_sample=True,
        temperature=float(temperature),
        top_p=float(top_p),
        max_new_tokens=max(8, int(max_new_tokens)),
        num_return_sequences=max(1, int(rollout_count)),
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
    )
    samples: list[TopKRolloutSample] = []
    allowed = set(str(item).strip() for item in allowed_ids if str(item).strip())
    for row in outputs:
        completion = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
        parsed = parse_topk_completion(completion, allowed_ids=allowed, top_k=top_k)
        samples.append(TopKRolloutSample(text=completion, parsed=parsed))
    return samples


def sample_topk_completions_with_openai(
    *,
    llm_client: Any,
    model_name: str,
    messages: list[dict],
    rollout_count: int,
    top_k: int,
    allowed_ids: Sequence[str],
    max_new_tokens: int = 96,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> list[TopKRolloutSample]:
    outputs = llm_client.complete(
        model_name,
        messages,
        max_tokens=max_new_tokens,
        n=max(1, int(rollout_count)),
        extra_body_override={
            "temperature": float(temperature),
            "top_p": float(top_p),
        },
    )
    allowed = set(str(item).strip() for item in allowed_ids if str(item).strip())
    return [
        TopKRolloutSample(
            text=str(text or ""),
            parsed=parse_topk_completion(str(text or ""), allowed_ids=allowed, top_k=top_k),
        )
        for text in outputs
    ]
