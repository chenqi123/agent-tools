from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class LLMEarlyStopPolicy:
    stop_sequences: tuple[str, ...] = ()
    should_abort: Callable[[str], bool] | None = None

    @classmethod
    def disabled(cls) -> "LLMEarlyStopPolicy":
        return cls()

    @classmethod
    def from_parts(
        cls,
        *,
        stop_sequences: Sequence[str] | None = None,
        should_abort: Callable[[str], bool] | None = None,
    ) -> "LLMEarlyStopPolicy":
        return cls(tuple(stop_sequences or ()), should_abort)


class LLMEarlyStopController:
    def __init__(self, policy: LLMEarlyStopPolicy | None = None) -> None:
        self._policy = policy or LLMEarlyStopPolicy.disabled()

    def stop_sequences(self) -> list[str] | None:
        if not self._policy.stop_sequences:
            return None
        return list(self._policy.stop_sequences)

    def should_abort(self, current_text: str) -> bool:
        if self._policy.should_abort is None:
            return False
        return bool(self._policy.should_abort(current_text))
