from __future__ import annotations

import threading
import time
import unittest

from finder import FinderItem, FinderNode, ProgressiveFinder, ProgressiveFinderConfig


class _FakeLLM:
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
            if "Alpha Node (alpha)" in system_prompt:
                time.sleep(0.05)
                return ["alpha.item"]
            if "Beta Node (beta)" in system_prompt:
                time.sleep(0.05)
                return ["beta.item"]
            return ["root.item"]
        finally:
            with self._lock:
                self._active -= 1


class _QueuedLLM:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[dict[str, object]] = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        index = len(self.calls) - 1
        if index < len(self._outputs):
            return [self._outputs[index]]
        return [""]


class _PromptCaptureLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        system_prompt = str(kwargs["messages"][0]["content"])
        if "可选子节点" in system_prompt:
            return ["alpha\nbeta"]
        if "当前节点: Alpha Node (alpha)" in system_prompt:
            return ["alpha.item"]
        if "当前节点: Beta Node (beta)" in system_prompt:
            return ["beta.item"]
        return [""]


class _RoundRobinLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        system_prompt = str(kwargs["messages"][0]["content"])
        if "Alpha Node (alpha)" in system_prompt:
            return ["alpha.1\nalpha.2\nalpha.3"]
        if "Beta Node (beta)" in system_prompt:
            return ["beta.1\nbeta.2\nbeta.3"]
        return [""]


def _build_parallel_tree() -> FinderNode:
    return FinderNode(
        node_id="root",
        label="Root",
        children=(
            FinderNode(
                node_id="alpha",
                label="Alpha Node",
                items=(
                    FinderItem(item_id="alpha.item", payload="worker.alpha", label="Alpha Item"),
                    FinderItem(item_id="alpha.alt", payload="worker.alpha.alt", label="Alpha Alt"),
                ),
            ),
            FinderNode(
                node_id="beta",
                label="Beta Node",
                items=(
                    FinderItem(item_id="beta.item", payload="worker.beta", label="Beta Item"),
                    FinderItem(item_id="beta.alt", payload="worker.beta.alt", label="Beta Alt"),
                ),
            ),
        ),
    )


class ProgressiveFinderTests(unittest.TestCase):
    def test_dynamic_disclosure_auto_expands_small_child_set(self) -> None:
        fake_llm = _FakeLLM()
        finder = ProgressiveFinder(
            llm=fake_llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                auto_expand_child_threshold=3,
                max_parallel_branches=1,
                enable_parallel_branches=False,
            ),
        )

        result = finder.search(
            model="finder-model",
            query="From User: pick workers",
            root=_build_parallel_tree(),
            top_k=2,
        )

        self.assertEqual([item.payload for item in result.candidates], ["worker.alpha", "worker.beta"])
        events = result.trace.events
        root_disclosure = [event for event in events if event.event_type == "disclosure_decision" and event.node_id == "root"]
        self.assertEqual(root_disclosure[0].detail["mode"], "auto_expand_children")
        self.assertFalse(any(event.event_type == "node_selection" and event.node_id == "root" for event in events))

    def test_parallel_branch_search_runs_child_selection_concurrently(self) -> None:
        fake_llm = _FakeLLM()
        finder = ProgressiveFinder(
            llm=fake_llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                auto_expand_child_threshold=3,
                max_parallel_branches=2,
                enable_parallel_branches=True,
            ),
        )

        started = time.perf_counter()
        result = finder.search(
            model="finder-model",
            query="From User: pick workers",
            root=_build_parallel_tree(),
            top_k=2,
        )
        elapsed = time.perf_counter() - started

        self.assertEqual(len(result.candidates), 2)
        self.assertGreaterEqual(fake_llm.max_concurrency, 2)
        self.assertLess(elapsed, 0.095)

    def test_structured_trace_records_disclosure_selection_and_reduce(self) -> None:
        fake_llm = _FakeLLM()
        root = FinderNode(
            node_id="root",
            label="Root",
            children=(
                FinderNode(
                    node_id="alpha",
                    label="Alpha Node",
                    items=(
                        FinderItem(item_id="alpha.item", payload="worker.alpha", label="Alpha Item"),
                        FinderItem(item_id="alpha.alt", payload="worker.alpha.alt", label="Alpha Alt"),
                    ),
                ),
                FinderNode(
                    node_id="beta",
                    label="Beta Node",
                    items=(
                        FinderItem(item_id="beta.item", payload="worker.beta", label="Beta Item"),
                        FinderItem(item_id="beta.alt", payload="worker.beta.alt", label="Beta Alt"),
                    ),
                ),
                FinderNode(node_id="gamma", label="Gamma Node"),
                FinderNode(node_id="delta", label="Delta Node"),
            ),
        )
        finder = ProgressiveFinder(
            llm=fake_llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                auto_expand_child_threshold=2,
                max_branch_choices=2,
                max_parallel_branches=2,
                enable_parallel_branches=True,
            ),
        )

        result = finder.search(
            model="finder-model",
            query="From User: pick workers",
            root=root,
            top_k=2,
        )

        event_types = [event.event_type for event in result.trace.events]
        self.assertIn("disclosure_decision", event_types)
        self.assertIn("llm_request", event_types)
        self.assertIn("llm_response", event_types)
        self.assertIn("node_selection", event_types)
        self.assertIn("branch_fork", event_types)
        self.assertIn("reduce_complete", event_types)
        self.assertIn("search_complete", event_types)
        selection_event = next(event for event in result.trace.events if event.event_type == "node_selection")
        self.assertEqual(selection_event.detail["selected_node_ids"], ["alpha", "beta"])

    def test_wide_child_sets_are_prefiltered_before_llm_selection(self) -> None:
        llm = _PromptCaptureLLM()
        root = FinderNode(
            node_id="root",
            label="Root",
            children=(
                FinderNode(node_id="alpha", label="Alpha Node", description="alpha maps", items=(FinderItem(item_id="alpha.item", payload="worker.alpha"),)),
                FinderNode(node_id="beta", label="Beta Node", description="beta routes", items=(FinderItem(item_id="beta.item", payload="worker.beta"),)),
                FinderNode(node_id="gamma", label="Gamma Node", description="gamma finance"),
                FinderNode(node_id="delta", label="Delta Node", description="delta media"),
                FinderNode(node_id="epsilon", label="Epsilon Node", description="epsilon travel"),
                FinderNode(node_id="zeta", label="Zeta Node", description="zeta games"),
            ),
        )
        finder = ProgressiveFinder(
            llm=llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                auto_expand_child_threshold=2,
                max_branch_choices=2,
                branch_choice_slack=0,
                lexical_prefilter_min_children=5,
                lexical_prefilter_limit=3,
                enable_parallel_branches=False,
            ),
        )

        result = finder.search(
            model="finder-model",
            query="alpha beta retrieval",
            root=root,
            top_k=2,
        )

        self.assertEqual([item.payload for item in result.candidates], ["worker.alpha", "worker.beta"])
        prefilter_event = next(event for event in result.trace.events if event.event_type == "candidate_prefilter")
        self.assertEqual(prefilter_event.detail["original_child_count"], 6)
        self.assertEqual(prefilter_event.detail["candidate_child_count"], 3)
        first_prompt = str(llm.calls[0]["messages"][0]["content"])
        self.assertIn("alpha", first_prompt)
        self.assertIn("beta", first_prompt)
        self.assertNotIn("zeta", first_prompt)

    def test_single_branch_small_subtree_shortcuts_to_terminal_items(self) -> None:
        llm = _QueuedLLM(["leaf.a\nleaf.b"])
        root = FinderNode(
            node_id="root",
            label="Root",
            children=(
                FinderNode(
                    node_id="branch",
                    label="Branch",
                    children=(
                        FinderNode(
                            node_id="leaf",
                            label="Leaf",
                            items=(
                                FinderItem(item_id="leaf.a", payload="worker.leaf.a", label="Leaf A"),
                                FinderItem(item_id="leaf.b", payload="worker.leaf.b", label="Leaf B"),
                            ),
                        ),
                    ),
                ),
            ),
        )
        finder = ProgressiveFinder(
            llm=llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                collapse_single_chain=False,
                auto_terminal_item_threshold=4,
                enable_parallel_branches=False,
            ),
        )

        result = finder.search(model="finder-model", query="leaf", root=root, top_k=2)

        self.assertEqual([item.payload for item in result.candidates], ["worker.leaf.a", "worker.leaf.b"])
        self.assertEqual(len(llm.calls), 1)
        disclosure = next(
            event for event in result.trace.events if event.event_type == "disclosure_decision" and event.detail.get("mode") == "expose_subtree_items"
        )
        self.assertEqual(disclosure.node_id, "root")

    def test_branch_results_are_round_robin_reduced(self) -> None:
        llm = _RoundRobinLLM()
        root = FinderNode(
            node_id="root",
            label="Root",
            children=(
                FinderNode(
                    node_id="alpha",
                    label="Alpha Node",
                    items=(
                        FinderItem(item_id="alpha.1", payload="worker.alpha.1"),
                        FinderItem(item_id="alpha.2", payload="worker.alpha.2"),
                        FinderItem(item_id="alpha.3", payload="worker.alpha.3"),
                    ),
                ),
                FinderNode(
                    node_id="beta",
                    label="Beta Node",
                    items=(
                        FinderItem(item_id="beta.1", payload="worker.beta.1"),
                        FinderItem(item_id="beta.2", payload="worker.beta.2"),
                        FinderItem(item_id="beta.3", payload="worker.beta.3"),
                    ),
                ),
            ),
        )
        finder = ProgressiveFinder(
            llm=llm,  # type: ignore[arg-type]
            config=ProgressiveFinderConfig(
                top_k=2,
                auto_expand_child_threshold=3,
                enable_parallel_branches=False,
                branch_candidate_slack=1,
                round_robin_branch_reduce=True,
            ),
        )

        result = finder.search(model="finder-model", query="pick two", root=root, top_k=2)

        self.assertEqual([item.payload for item in result.candidates], ["worker.alpha.1", "worker.beta.1"])
        branch_fork = next(event for event in result.trace.events if event.event_type == "branch_fork")
        self.assertEqual(branch_fork.detail["branch_top_k"], 2)
        reduce_event = next(event for event in result.trace.events if event.event_type == "reduce_complete")
        self.assertEqual(reduce_event.detail["mode"], "round_robin")


if __name__ == "__main__":
    unittest.main()
