from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TokenCreditAlignment:
    line_ranges: list[tuple[int, int]]
    token_rewards: list[float]


def line_ranges_from_text(text: str) -> list[tuple[int, int]]:
    raw = str(text or "")
    if not raw:
        return []
    ranges: list[tuple[int, int]] = []
    start = 0
    for line in raw.splitlines(keepends=True):
        content = line.rstrip("\n")
        end = start + len(content)
        if content.strip():
            ranges.append((start, end))
        start += len(line)
    return ranges


def build_char_reward_mask(text: str, line_rewards: Sequence[float]) -> list[float]:
    raw = str(text or "")
    mask = [0.0 for _ in raw]
    ranges = line_ranges_from_text(raw)
    for reward, line_range in zip(line_rewards, ranges):
        start, end = line_range
        for index in range(start, min(end, len(mask))):
            mask[index] = float(reward)
    return mask


def project_char_mask_to_tokens(
    text: str,
    offsets: Sequence[tuple[int, int]],
    char_mask: Sequence[float],
) -> list[float]:
    raw = str(text or "")
    if not raw:
        return [0.0 for _ in offsets]
    token_rewards: list[float] = []
    for start, end in offsets:
        if end <= start or start >= len(char_mask):
            token_rewards.append(0.0)
            continue
        clipped_end = min(end, len(char_mask))
        span = char_mask[start:clipped_end]
        if not span:
            token_rewards.append(0.0)
            continue
        token_rewards.append(float(sum(span) / len(span)))
    return token_rewards


def build_token_credit_alignment(
    text: str,
    *,
    token_offsets: Sequence[tuple[int, int]],
    line_rewards: Sequence[float],
) -> TokenCreditAlignment:
    ranges = line_ranges_from_text(text)
    char_mask = build_char_reward_mask(text, line_rewards)
    token_rewards = project_char_mask_to_tokens(text, token_offsets, char_mask)
    return TokenCreditAlignment(
        line_ranges=ranges,
        token_rewards=token_rewards,
    )

