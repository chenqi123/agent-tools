from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Set


@dataclass
class TrieNode:
    children: Dict[int, int]
    terminal: bool = False


class TokenTrie:
    def __init__(self) -> None:
        self._nodes: List[TrieNode] = [TrieNode(children={})]

    @classmethod
    def from_token_paths(cls, paths: Iterable[List[int]]) -> "TokenTrie":
        trie = cls()
        for path in paths:
            trie.insert(path)
        return trie

    def insert(self, token_ids: List[int]) -> None:
        state = 0
        for token_id in token_ids:
            nxt = self._nodes[state].children.get(token_id)
            if nxt is None:
                nxt = len(self._nodes)
                self._nodes[state].children[token_id] = nxt
                self._nodes.append(TrieNode(children={}))
            state = nxt
        self._nodes[state].terminal = True

    def next_tokens(self, state: int) -> Set[int]:
        if state < 0 or state >= len(self._nodes):
            return set()
        return set(self._nodes[state].children.keys())

    def transition(self, state: int, token_id: int) -> int | None:
        if state < 0 or state >= len(self._nodes):
            return None
        return self._nodes[state].children.get(token_id)

    def is_terminal(self, state: int) -> bool:
        if state < 0 or state >= len(self._nodes):
            return False
        return self._nodes[state].terminal
