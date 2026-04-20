from __future__ import annotations

import unittest

from config import TREE_BUILDER_SKILLS_DIR
from builder.tree_builder.builder import TreeBuilder
from builder.tree_builder.schema import Skill, TreeNode


def _skill(skill_id: str, *, name: str | None = None, description: str = "") -> Skill:
    return Skill(
        id=skill_id,
        name=name or skill_id,
        description=description or skill_id,
        path="test",
    )


class TreeBuilderPostprocessTests(unittest.TestCase):
    def _builder(self) -> TreeBuilder:
        builder = TreeBuilder(skills_dir=TREE_BUILDER_SKILLS_DIR)
        builder._postprocess_min_skills = 2
        builder._equiv_allow_singleton_groups = False
        return builder

    def test_rebalance_child_assignments_moves_skills_between_leaf_siblings(self) -> None:
        builder = self._builder()

        data_leaf = TreeNode(
            id="data-processing",
            name="Data Processing",
            description="Structured analysis, reporting, and data cleanup.",
            skills=[
                _skill("sql-reporting"),
                _skill("web-crawler"),
            ],
        )
        automation_leaf = TreeNode(
            id="automation",
            name="Automation",
            description="Automations, workflows, and browser control.",
            skills=[
                _skill("browser-automation"),
                _skill("workflow-builder"),
            ],
        )
        parent = TreeNode(
            id="root-branch",
            name="Root Branch",
            description="Top-level test branch.",
            children=[data_leaf, automation_leaf],
        )

        builder._classify_skills = lambda skills, groups, verbose=False: {
            "sql-reporting": "data-processing",
            "web-crawler": "automation",
            "browser-automation": "automation",
            "workflow-builder": "automation",
        }
        builder._validate_and_recover = lambda skills, groups, assignments, verbose=False: assignments

        moved = builder._rebalance_child_assignments(parent)

        self.assertEqual(moved, 1)
        self.assertEqual([skill.id for skill in data_leaf.skills], ["sql-reporting"])
        self.assertEqual(
            sorted(skill.id for skill in automation_leaf.skills),
            ["browser-automation", "web-crawler", "workflow-builder"],
        )

    def test_rebalance_child_assignments_routes_into_existing_subtree(self) -> None:
        builder = self._builder()

        analysis_leaf = TreeNode(
            id="analysis",
            name="Analysis",
            description="Analysis and reporting tools.",
            skills=[
                _skill("sql-reporting"),
                _skill("web-crawler"),
            ],
        )
        browser_leaf = TreeNode(
            id="browser-automation",
            name="Browser Automation",
            description="Browser automation and scraping tasks.",
            skills=[_skill("playwright-local")],
        )
        workflow_leaf = TreeNode(
            id="workflow-automation",
            name="Workflow Automation",
            description="Workflow orchestration and automation tasks.",
            skills=[_skill("cron-runner")],
        )
        automation_branch = TreeNode(
            id="automation",
            name="Automation",
            description="Automations, workflows, and browser control.",
            children=[browser_leaf, workflow_leaf],
        )
        parent = TreeNode(
            id="root-branch",
            name="Root Branch",
            description="Top-level test branch.",
            children=[analysis_leaf, automation_branch],
        )

        builder._classify_skills = lambda skills, groups, verbose=False: {
            "sql-reporting": "analysis",
            "web-crawler": "automation",
            "playwright-local": "automation",
            "cron-runner": "automation",
        }
        builder._validate_and_recover = lambda skills, groups, assignments, verbose=False: assignments

        def _classify_single(skills, groups, verbose=False, is_retry=False):
            skill_id = skills[0]["id"]
            if skill_id == "web-crawler":
                return {"web-crawler": "browser-automation"}
            return {skill_id: next(iter(groups.keys()))}

        builder._classify_skills_single = _classify_single

        moved = builder._rebalance_child_assignments(parent)

        self.assertEqual(moved, 1)
        self.assertEqual([skill.id for skill in analysis_leaf.skills], ["sql-reporting"])
        self.assertEqual(
            sorted(skill.id for skill in browser_leaf.skills),
            ["playwright-local", "web-crawler"],
        )
        self.assertEqual([skill.id for skill in workflow_leaf.skills], ["cron-runner"])

    def test_repair_small_leaf_children_merges_singleton_group(self) -> None:
        builder = self._builder()

        singleton_leaf = TreeNode(
            id="singleton",
            name="Singleton",
            description="Tiny group to be merged away.",
            skills=[_skill("web-crawler")],
        )
        stable_leaf = TreeNode(
            id="automation",
            name="Automation",
            description="Automations, workflows, and browser control.",
            skills=[_skill("browser-automation"), _skill("workflow-builder")],
        )
        data_leaf = TreeNode(
            id="data-processing",
            name="Data Processing",
            description="Structured analysis, reporting, and data cleanup.",
            skills=[_skill("sql-reporting"), _skill("table-cleanup")],
        )
        parent = TreeNode(
            id="root-branch",
            name="Root Branch",
            description="Top-level test branch.",
            children=[singleton_leaf, stable_leaf, data_leaf],
        )

        builder._classify_skills_single = (
            lambda skills, groups, verbose=False, is_retry=False: {"web-crawler": "automation"}
        )

        reassigned = builder._repair_small_leaf_children(parent)

        self.assertEqual(reassigned, 1)
        self.assertEqual(len(parent.children), 2)
        self.assertEqual(sorted(child.id for child in parent.children), ["automation", "data-processing"])
        self.assertEqual(
            sorted(skill.id for skill in stable_leaf.skills),
            ["browser-automation", "web-crawler", "workflow-builder"],
        )


if __name__ == "__main__":
    unittest.main()
