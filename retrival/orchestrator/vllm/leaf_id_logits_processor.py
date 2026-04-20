from __future__ import annotations

import json
from typing import Any, Iterable

import torch
from transformers import AutoTokenizer
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor, RequestLogitsProcessor

from .leaf_id_trie import LeafIdTokenTrie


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

class _LeafIdTrieRequestProcessor:
    def __init__(self, trie: LeafIdTokenTrie) -> None:
        self._trie = trie

    def __call__(self, output_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        allowed = self._trie.allowed_next_token_ids(list(output_ids or []))
        if not allowed:
            logits[:] = float("-inf")
            return logits
        keep_values = {token_id: logits[token_id].item() for token_id in allowed}
        logits[:] = float("-inf")
        for token_id, value in keep_values.items():
            logits[token_id] = value
        return logits


class _LeafIdMultiCIDRequestProcessor:
    def __init__(
        self,
        *,
        leaf_ids: list[str],
        tokenizer: Any,
        trie_cache: dict[tuple[str, tuple[str, ...]], LeafIdTokenTrie],
        constraint_version: str,
        global_excluded_leaf_ids: tuple[str, ...],
    ) -> None:
        self._leaf_ids = list(leaf_ids)
        self._tokenizer = tokenizer
        self._trie_cache = trie_cache
        self._constraint_version = str(constraint_version or "")
        self._global_excluded_leaf_ids = tuple(global_excluded_leaf_ids)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self._eos_token_ids = {int(eos_token_id)} if isinstance(eos_token_id, int) and eos_token_id >= 0 else set()

    def __call__(self, output_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        completed_leaf_ids, current_prefix = self._scan_output_ids(list(output_ids or []))
        excluded = tuple(sorted(set(self._global_excluded_leaf_ids) | completed_leaf_ids))
        trie = self._active_leaf_id_trie(excluded)

        allowed = trie.allowed_next_token_ids(current_prefix)
        if not current_prefix and completed_leaf_ids:
            allowed.update(self._eos_token_ids)
        if not allowed:
            logits[:] = float("-inf")
            return logits
        keep_values = {token_id: logits[token_id].item() for token_id in allowed}
        logits[:] = float("-inf")
        for token_id, value in keep_values.items():
            logits[token_id] = value
        return logits

    def _scan_output_ids(self, output_ids: list[int]) -> tuple[set[str], list[int]]:
        completed_leaf_ids: set[str] = set()
        current_prefix: list[int] = []
        trie = self._active_leaf_id_trie(tuple(sorted(completed_leaf_ids | set(self._global_excluded_leaf_ids))))
        for token_id in output_ids:
            current_prefix.append(int(token_id))
            node = trie.match_prefix(current_prefix)
            if node is None:
                return completed_leaf_ids, current_prefix
            if node.terminal_leaf_ids:
                completed_leaf_ids.update(str(item) for item in node.terminal_leaf_ids if str(item).strip())
                current_prefix = []
                trie = self._active_leaf_id_trie(tuple(sorted(completed_leaf_ids | set(self._global_excluded_leaf_ids))))
        return completed_leaf_ids, current_prefix

    def _active_leaf_id_trie(self, excluded_leaf_ids: tuple[str, ...]) -> LeafIdTokenTrie:
        cache_key = (self._constraint_version, tuple(sorted(excluded_leaf_ids)))
        trie = self._trie_cache.get(cache_key)
        if trie is None:
            excluded_set = set(excluded_leaf_ids)
            active_leaf_ids = [item for item in self._leaf_ids if item not in excluded_set]
            trie = LeafIdTokenTrie()
            for leaf_id in active_leaf_ids:
                token_ids = self._tokenizer.encode(str(leaf_id).strip() + "\n", add_special_tokens=False)
                if token_ids:
                    trie.insert([int(token_id) for token_id in token_ids], leaf_id=str(leaf_id))
            self._trie_cache[cache_key] = trie
        return trie

class LeafIdTrieLogitsProcessor(AdapterLogitsProcessor):
    @classmethod
    def validate_params(cls, params) -> None:
        extra_args = getattr(params, "extra_args", None) or {}
        excluded_cids_json = extra_args.get("excluded_cids_json")
        if excluded_cids_json is not None and not isinstance(excluded_cids_json, str):
            raise ValueError("excluded_cids_json must be a string when provided")
        excluded_leaf_ids_json = extra_args.get("excluded_leaf_ids_json")
        if excluded_leaf_ids_json is not None and not isinstance(excluded_leaf_ids_json, str):
            raise ValueError("excluded_leaf_ids_json must be a string when provided")
        excluded_leaf_ids = extra_args.get("excluded_leaf_ids")
        if excluded_leaf_ids is not None and (
            not isinstance(excluded_leaf_ids, list)
            or not all(isinstance(item, str) and item.strip() for item in excluded_leaf_ids)
        ):
            raise ValueError("excluded_leaf_ids must be a string list when provided")
        leaf_ids_json = extra_args.get("leaf_ids_json")
        if leaf_ids_json is not None and not isinstance(leaf_ids_json, str):
            raise ValueError("leaf_ids_json must be a string when provided")
        leaf_ids = extra_args.get("leaf_ids")
        if leaf_ids is not None and (
            not isinstance(leaf_ids, list)
            or not all(isinstance(item, str) and item.strip() for item in leaf_ids)
        ):
            raise ValueError("leaf_ids must be a non-empty string list when provided")

    def __init__(self, vllm_config, device, is_pin_memory) -> None:
        super().__init__(vllm_config, device, is_pin_memory)
        self._tokenizer = self._load_tokenizer(vllm_config)
        self._trie_cache: dict[tuple[str, tuple[str, ...]], LeafIdTokenTrie] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params) -> RequestLogitsProcessor | None:
        extra_args = getattr(params, "extra_args", None) or {}
        constraint_type = extra_args.get("constraint_type")
        if constraint_type == "leaf_id_multicid_trie":
            return self._new_leaf_id_multicid_req_logits_processor(extra_args)
        if constraint_type != "leaf_id_token_trie":
            return None

        leaf_ids = self._resolve_leaf_ids(extra_args)
        if not leaf_ids:
            return None

        excluded_leaf_ids = tuple(sorted(self._resolve_excluded_leaf_ids(extra_args)))
        constraint_version = str(extra_args.get("constraint_version") or "")
        cache_key = (constraint_version, excluded_leaf_ids)
        trie = self._trie_cache.get(cache_key)
        if trie is None:
            excluded_set = set(excluded_leaf_ids)
            active_leaf_ids = [item for item in leaf_ids if item not in excluded_set]
            trie = self._build_trie(active_leaf_ids)
            self._trie_cache[cache_key] = trie
        return _LeafIdTrieRequestProcessor(trie)

    def _new_leaf_id_multicid_req_logits_processor(self, extra_args: dict[str, Any]) -> RequestLogitsProcessor | None:
        leaf_ids = self._resolve_leaf_ids(extra_args)
        if not leaf_ids:
            return None
        excluded_leaf_ids = tuple(sorted(self._resolve_excluded_leaf_ids(extra_args)))
        constraint_version = str(extra_args.get("constraint_version") or "")
        return _LeafIdMultiCIDRequestProcessor(
            leaf_ids=leaf_ids,
            tokenizer=self._tokenizer,
            trie_cache=self._trie_cache,
            constraint_version=constraint_version,
            global_excluded_leaf_ids=excluded_leaf_ids,
        )

    def _resolve_leaf_ids(self, extra_args: dict[str, Any]) -> list[str]:
        inline_leaf_ids = _parse_string_list(extra_args.get("leaf_ids_json"))
        if inline_leaf_ids:
            return inline_leaf_ids
        legacy_leaf_ids = _parse_string_list(extra_args.get("leaf_ids"))
        if legacy_leaf_ids:
            return legacy_leaf_ids
        return []

    def _resolve_excluded_leaf_ids(self, extra_args: dict[str, Any]) -> list[str]:
        excluded = _parse_string_list(extra_args.get("excluded_leaf_ids_json"))
        if excluded:
            return excluded
        return _parse_string_list(extra_args.get("excluded_leaf_ids"))

    def _build_trie(self, leaf_ids: Iterable[str]) -> LeafIdTokenTrie:
        trie = LeafIdTokenTrie()
        for leaf_id in leaf_ids:
            encoded = self._encode_leaf_id(str(leaf_id or "").strip())
            if encoded:
                trie.insert(encoded, leaf_id=str(leaf_id))
        return trie

    def _encode_leaf_id(self, leaf_id: str) -> list[int]:
        text = leaf_id.strip()
        if not text:
            return []
        token_ids = self._tokenizer.encode(text + "\n", add_special_tokens=False)
        return [int(token_id) for token_id in token_ids]

    @staticmethod
    def _load_tokenizer(vllm_config) -> Any:
        model_config = getattr(vllm_config, "model_config", None)
        tokenizer_name = None
        if model_config is not None:
            tokenizer_name = getattr(model_config, "tokenizer", None) or getattr(model_config, "model", None)
        if not tokenizer_name:
            raise ValueError("Unable to resolve tokenizer name for LeafIdTrieLogitsProcessor")
        return AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)


DraftTrieLogitsProcessor = LeafIdTrieLogitsProcessor
