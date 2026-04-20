from __future__ import annotations

import json
import threading
import time
import unittest

from finder import (
    FinderItem,
    FinderNode,
    ProgressiveFinder,
    ProgressiveFinderConfig,
    RetrieverChoice,
    build_finder_system_prompt,
)


class _QueuedLLM:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[dict] = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        index = len(self.calls) - 1
        if index < len(self._outputs):
            return [self._outputs[index]]
        return [""]


class _ConcurrentLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self._lock = threading.Lock()
        self._active = 0
        self.max_concurrency = 0

    def complete(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            self._active += 1
            self.max_concurrency = max(self.max_concurrency, self._active)
        try:
            system_prompt = str(kwargs["messages"][0]["content"])
            if "可选子节点" in system_prompt:
                return ["alpha\nbeta"]
            if "Alpha (alpha)" in system_prompt:
                time.sleep(0.05)
                return ["alpha.item"]
            if "Beta (beta)" in system_prompt:
                time.sleep(0.05)
                return ["beta.item"]
            return [""]
        finally:
            with self._lock:
                self._active -= 1


def _build_choices() -> list[RetrieverChoice]:
    return [
        RetrieverChoice(choice_id="Alpha", payload="worker.alpha", description="Alpha worker"),
        RetrieverChoice(choice_id="Beta", payload="worker.beta", description="Beta worker"),
        RetrieverChoice(choice_id="Gamma", payload="worker.gamma", description="Gamma worker"),
    ]


def _build_topk_retriever(
    llm,
    *,
    config: ProgressiveFinderConfig | None = None,
    debug_events: list[dict[str, object]] | None = None,
    prefix_audits: list[tuple[str, str, list[dict[str, str]]]] | None = None,
    before_calls: list[str] | None = None,
) -> ProgressiveFinder:
    return ProgressiveFinder(
        llm=llm,  # type: ignore[arg-type]
        config=config or ProgressiveFinderConfig(top_k=2, batch_size=1),
        debug_event_hook=(lambda event: debug_events.append(event)) if debug_events is not None else None,
    )


def _build_parallel_tree() -> FinderNode:
    return FinderNode(
        node_id="root",
        label="Root",
        children=(
            FinderNode(
                node_id="alpha",
                label="Alpha",
                items=(
                    FinderItem(item_id="alpha.item", payload="worker.alpha", label="Alpha Item"),
                    FinderItem(item_id="alpha.alt", payload="worker.alpha.alt", label="Alpha Alt"),
                ),
            ),
            FinderNode(
                node_id="beta",
                label="Beta",
                items=(
                    FinderItem(item_id="beta.item", payload="worker.beta", label="Beta Item"),
                    FinderItem(item_id="beta.alt", payload="worker.beta.alt", label="Beta Alt"),
                ),
            ),
        ),
    )


class FinderPromptTests(unittest.TestCase):
    def test_prompt_builder_uses_top1_template(self) -> None:
        prompt = build_finder_system_prompt(tree_cid_hierarchy="- Alpha [worker]: A", top_k=1)
        self.assertIn("选择 1 个最适合的 worker", prompt)
        self.assertIn("Node Name Hierarchy", prompt)
        self.assertNotIn("从 ROOT 可见的树", prompt)

    def test_prompt_builder_uses_topk_template_and_fallback_text(self) -> None:
        prompt = build_finder_system_prompt(tree_cid_hierarchy="", top_k=3)
        self.assertIn("选出最适合当前 query 的 3 个 worker", prompt)
        self.assertIn("(no candidates)", prompt)


class FinderTopKTests(unittest.TestCase):
    def test_topk_retriever_collects_multiple_rounds_and_marks_selected(self) -> None:
        llm = _QueuedLLM(["Alpha", "Beta"])
        retriever = _build_topk_retriever(llm, config=ProgressiveFinderConfig(top_k=2, batch_size=1))

        result = retriever.retrieve_top_k(
            model="draft-model",
            query="pick two",
            top_k=2,
            choices=_build_choices(),
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
            system_prompt="finder-system",
        )

        self.assertEqual([item["resolved_payload"] for item in result.candidate_records], ["worker.alpha", "worker.beta"])
        self.assertEqual(result.selected_payload, "worker.alpha")
        self.assertEqual(result.selected_rank, 1)
        self.assertTrue(result.candidate_records[0]["selected"])
        self.assertEqual(len(llm.calls), 2)

    def test_topk_retriever_stops_after_duplicate_round(self) -> None:
        llm = _QueuedLLM(["Alpha", "Alpha"])
        retriever = _build_topk_retriever(llm, config=ProgressiveFinderConfig(top_k=2, batch_size=1))

        result = retriever.retrieve_top_k(
            model="draft-model",
            query="pick two",
            top_k=2,
            choices=_build_choices(),
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
            system_prompt="finder-system",
        )

        valid = [item["resolved_payload"] for item in result.candidate_records if item["valid"]]
        self.assertEqual(valid, ["worker.alpha"])
        self.assertEqual(len(llm.calls), 2)

    def test_topk_retriever_formats_multi_turn_messages_and_audits_prefix(self) -> None:
        llm = _QueuedLLM(["Alpha"])
        audits: list[tuple[str, str, list[dict[str, str]]]] = []
        retriever = _build_topk_retriever(llm, prefix_audits=audits)

        result = retriever.retrieve_top_k(
            model="draft-model",
            query=[
                {"role": "system", "content": "ignore this"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "tool", "content": "runtime detail"},
            ],
            top_k=1,
            choices=_build_choices(),
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
            system_prompt="finder-system",
            prefix_audit_hook=lambda kind, model, messages: audits.append((kind, model, messages)),
        )

        self.assertEqual(result.request_messages[1]["content"], "From User: hello\nFrom Assistant: hi\nFrom Tool: runtime detail")
        self.assertEqual(audits[0][0], "retriever")
        self.assertEqual(audits[0][1], "draft-model")

    def test_topk_retriever_emits_debug_events_and_before_call_hook(self) -> None:
        llm = _QueuedLLM(["Alpha"])
        debug_events: list[dict[str, object]] = []
        before_calls: list[str] = []
        retriever = _build_topk_retriever(llm, debug_events=debug_events, before_calls=before_calls)

        retriever.retrieve_top_k(
            model="draft-model",
            query="pick one",
            top_k=1,
            choices=_build_choices(),
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
            system_prompt="finder-system",
            before_llm_call_hook=lambda: before_calls.append("called"),
        )

        self.assertEqual(before_calls, ["called"])
        phases = [event.get("phase") for event in debug_events if event.get("type") == "retriever_io"]
        self.assertEqual(phases, ["request", "response"])
        iteration = next(event for event in debug_events if event.get("type") == "retriever_iteration")
        self.assertEqual(iteration["status"], "ok")

    def test_aligned_topk_mode_uses_single_completion_and_constraint_payload(self) -> None:
        llm = _QueuedLLM(["Alpha\nBeta\nGamma"])
        retriever = _build_topk_retriever(
            llm,
            config=ProgressiveFinderConfig(
                top_k=3,
                batch_size=2,
                trie_constrained_decoding_enabled=True,
                trie_constraint_allow_user_nodes=False,
                trie_constraint_max_candidates=99,
                trie_constraint_fallback_payload="worker.fallback",
            ),
        )

        result = retriever.retrieve_top_k(
            model="draft-model",
            query="pick three",
            top_k=3,
            choices=_build_choices(),
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
            system_prompt="finder-system",
        )

        self.assertEqual([item["resolved_payload"] for item in result.candidate_records if item["valid"]], ["worker.alpha", "worker.beta", "worker.gamma"])
        self.assertEqual(len(llm.calls), 1)
        extra = llm.calls[0]["extra_body_override"]["vllm_xargs"]
        self.assertEqual(json.loads(extra["leaf_ids_json"]), ["Alpha", "Beta", "Gamma"])
        self.assertEqual(json.loads(extra["excluded_leaf_ids_json"]), [])
        self.assertEqual(extra["top_k"], 3)
        self.assertFalse(extra["allow_user_nodes"])
        self.assertEqual(extra["fallback_cid"], "worker.fallback")
        self.assertEqual(extra["max_candidates"], 99)

    def test_parse_multi_output_strips_numbering_and_fallback_tokens(self) -> None:
        retriever = _build_topk_retriever(_QueuedLLM([""]))

        parsed = retriever._parse_multi_output(
            "1. Alpha\n- Beta\n/ignored/raw",
            limit=3,
            choice_id_to_payload={"Alpha": "worker.alpha", "Beta": "worker.beta"},
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
        )

        self.assertEqual(parsed, [("Alpha", "worker.alpha", "Alpha"), ("Beta", "worker.beta", "Beta")])

    def test_refresh_system_prompt_updates_request_messages(self) -> None:
        llm = _QueuedLLM(["Alpha"])
        retriever = _build_topk_retriever(llm)

        result = retriever.retrieve_top_k(
            model="draft-model",
            query="pick one",
            top_k=1,
            choices=_build_choices(),
            resolve_candidate=lambda raw, choice_map: choice_map.get(str(raw).strip(), ""),
            system_prompt="updated-system",
        )

        self.assertEqual(result.request_messages[0]["content"], "updated-system")


class FinderProgressiveTests(unittest.TestCase):
    def test_progressive_finder_auto_expands_small_child_set(self) -> None:
        llm = _ConcurrentLLM()
        finder = ProgressiveFinder(
            llm=llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                auto_expand_child_threshold=3,
                enable_parallel_branches=False,
                max_parallel_branches=1,
            ),
        )

        result = finder.search(model="finder-model", query="pick workers", root=_build_parallel_tree(), top_k=2)

        self.assertEqual([item.payload for item in result.candidates], ["worker.alpha", "worker.beta"])
        root_disclosure = [event for event in result.trace.events if event.event_type == "disclosure_decision" and event.node_id == "root"]
        self.assertEqual(root_disclosure[0].detail["mode"], "auto_expand_children")

    def test_progressive_finder_parallelizes_branch_search(self) -> None:
        llm = _ConcurrentLLM()
        finder = ProgressiveFinder(
            llm=llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                auto_expand_child_threshold=3,
                enable_parallel_branches=True,
                max_parallel_branches=2,
            ),
        )

        started = time.perf_counter()
        result = finder.search(model="finder-model", query="pick workers", root=_build_parallel_tree(), top_k=2)
        elapsed = time.perf_counter() - started

        self.assertEqual(len(result.candidates), 2)
        self.assertGreaterEqual(llm.max_concurrency, 2)
        self.assertLess(elapsed, 0.095)

    def test_progressive_finder_collapses_single_chain_and_shortcuts_single_item(self) -> None:
        llm = _QueuedLLM([])
        root = FinderNode(
            node_id="root",
            label="Root",
            children=(
                FinderNode(
                    node_id="mid",
                    label="Mid",
                    children=(
                        FinderNode(
                            node_id="leaf",
                            label="Leaf",
                            items=(FinderItem(item_id="leaf.item", payload="worker.leaf", label="Leaf Item"),),
                        ),
                    ),
                ),
            ),
        )
        finder = ProgressiveFinder(
            llm=llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(top_k=1, auto_expand_child_threshold=1, enable_parallel_branches=False),
        )

        result = finder.search(model="finder-model", query="pick one", root=root, top_k=1)

        self.assertEqual([item.payload for item in result.candidates], ["worker.leaf"])
        self.assertEqual(len(llm.calls), 0)
        disclosure = [event for event in result.trace.events if event.event_type == "disclosure_decision"]
        self.assertEqual(disclosure[0].detail["mode"], "collapse_single_chain")
        terminal = [event for event in result.trace.events if event.event_type == "terminal_selection"]
        self.assertEqual(terminal[0].detail["mode"], "single_item_shortcut")

    def test_progressive_finder_records_structured_trace_for_llm_selection(self) -> None:
        llm = _ConcurrentLLM()
        root = FinderNode(
            node_id="root",
            label="Root",
            children=(
                FinderNode(
                    node_id="alpha",
                    label="Alpha",
                    items=(
                        FinderItem(item_id="alpha.item", payload="worker.alpha"),
                        FinderItem(item_id="alpha.alt", payload="worker.alpha.alt"),
                    ),
                ),
                FinderNode(
                    node_id="beta",
                    label="Beta",
                    items=(
                        FinderItem(item_id="beta.item", payload="worker.beta"),
                        FinderItem(item_id="beta.alt", payload="worker.beta.alt"),
                    ),
                ),
                FinderNode(node_id="gamma", label="Gamma"),
                FinderNode(node_id="delta", label="Delta"),
            ),
        )
        finder = ProgressiveFinder(
            llm=llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                auto_expand_child_threshold=2,
                max_branch_choices=2,
                enable_parallel_branches=True,
                max_parallel_branches=2,
            ),
        )

        result = finder.search(model="finder-model", query="pick two", root=root, top_k=2)

        event_types = [event.event_type for event in result.trace.events]
        self.assertIn("llm_request", event_types)
        self.assertIn("llm_response", event_types)
        self.assertIn("node_selection", event_types)
        self.assertIn("branch_fork", event_types)
        self.assertIn("reduce_complete", event_types)
        selection = next(event for event in result.trace.events if event.event_type == "node_selection")
        self.assertEqual(selection.detail["selected_node_ids"], ["alpha", "beta"])


if __name__ == "__main__":
    unittest.main()
