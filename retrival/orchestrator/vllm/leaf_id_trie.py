from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LeafIdTrieNode:
    children: dict[int, "LeafIdTrieNode"] = field(default_factory=dict)
    terminal_leaf_ids: list[str] = field(default_factory=list)


class LeafIdTokenTrie:
    def __init__(self) -> None:
        self._root = LeafIdTrieNode()

    def insert(self, token_ids: list[int], *, leaf_id: str) -> None:
        node = self._root
        for token_id in token_ids:
            node = node.children.setdefault(int(token_id), LeafIdTrieNode())
        if leaf_id not in node.terminal_leaf_ids:
            node.terminal_leaf_ids.append(leaf_id)

    def match_prefix(self, token_ids: list[int]) -> LeafIdTrieNode | None:
        node = self._root
        for token_id in token_ids:
            node = node.children.get(int(token_id))
            if node is None:
                return None
        return node

    def allowed_next_token_ids(self, token_ids: list[int]) -> set[int]:
        node = self.match_prefix(token_ids)
        if node is None:
            return set()
        return set(node.children.keys())

    def is_terminal(self, token_ids: list[int]) -> bool:
        node = self.match_prefix(token_ids)
        return node is not None and bool(node.terminal_leaf_ids)
