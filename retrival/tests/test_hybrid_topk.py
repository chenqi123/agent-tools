from __future__ import annotations

import unittest

from orchestrator.embedding_ranker import build_leaf_embedding_text
from orchestrator.orchestrator import _render_prompt_template


class PromptUtilityTests(unittest.TestCase):
    def test_prompt_renderer_keeps_literal_json_braces(self) -> None:
        template = 'Output JSON: {"plans": []}\nTop {top_k}\nTree:\n{tree_cid_hierarchy}'
        rendered = _render_prompt_template(template, top_k=4, tree_cid_hierarchy="WorkerA\nWorkerB")
        self.assertIn('{"plans": []}', rendered)
        self.assertIn("Top 4", rendered)
        self.assertIn("WorkerA", rendered)

    def test_leaf_embedding_text_matches_baseline_shape(self) -> None:
        rendered = build_leaf_embedding_text(
            cid="Tools.Writer",
            worker_id="writer",
            description="Write content",
        )
        self.assertEqual(
            rendered,
            "cid: Tools.Writer\nworker_id: writer\ndescription: Write content",
        )


if __name__ == "__main__":
    unittest.main()
