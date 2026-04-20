from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

from ..cid_tree import CIDTree
from ..cid_tree.models import CID, NodeSpec, NodeType
from ..utils.naming import to_pascal_case


NodeHandler = Callable[[str, List[dict]], str | dict]


@dataclass
class WorkerSpec:
    worker_id: str
    handler: Callable[[str, list[dict]], str | dict]
    description: str


@dataclass(frozen=True)
class DraftLeafChoice:
    cid: str
    llm_id: str
    worker_id: str
    description: str


class NodeRuntime:
    def __init__(self, cid_tree: CIDTree) -> None:
        self._cid_tree = cid_tree
        self._workers: Dict[str, WorkerSpec] = {}
        self._node_handlers: Dict[str, NodeHandler] = {}

    def register_worker(self, worker_id: str, handler: NodeHandler, description: str) -> None:
        self._workers[worker_id] = WorkerSpec(worker_id, handler, description)


    def has_worker(self, worker_id: str) -> bool:
        return worker_id in self._workers

    def register_node_handler(self, cid: str | CID, handler: NodeHandler) -> None:
        node_cid = self._coerce_cid(cid)
        self._node_handlers[node_cid.to_str()] = handler

    def resolve_worker_id(self, cid: str | CID) -> str | None:
        spec = self._cid_tree.get(self._coerce_cid(cid))
        if spec is None:
            return None
        return spec.worker_id

    def dispatch_worker(self, worker_id: str, instruction: str, context: List[dict]) -> str | dict:
        spec = self._workers.get(worker_id)
        if spec is None:
            raise KeyError(f"No handler registered for worker_id: {worker_id}")
        return spec.handler(instruction, context)

    def is_leaf(self, cid: str | CID) -> bool:
        return self._cid_tree.is_leaf(self._coerce_cid(cid))

    def is_second_leaf(self, cid: str | CID) -> bool:
        return self._cid_tree.is_second_leaf(self._coerce_cid(cid))

    def validate_child(self, parent_cid: str | CID, term: str) -> bool:
        return self._cid_tree.validate_child(self._coerce_cid(parent_cid), term)

    def child_terms(self, parent_cid: str | CID) -> List[str]:
        return self._cid_tree.child_terms(self._coerce_cid(parent_cid))

    def serialize_subtree(self, parent_cid: str | CID, max_depth: int) -> str:
        return self._cid_tree.serialize_subtree(self._coerce_cid(parent_cid), max_depth)

    def serialize_root_subtree(self, max_depth: int) -> str:
        return self._cid_tree.serialize_root_subtree(max_depth)

    def serialize_name_tree(self) -> str:
        return self._cid_tree.serialize_name_tree()

    def serialize_cid_tree(
        self,
        *,
        include_user_nodes: bool = True,
        include_system_nodes: bool = True,
        draft_selection_level: str = "leaf",
    ) -> str:
        return self._cid_tree.serialize_cid_tree(
            include_user_nodes=include_user_nodes,
            include_system_nodes=include_system_nodes,
            draft_selection_level=draft_selection_level,
        )

    def serialize_draft_cid_tree(
        self,
        *,
        include_user_nodes: bool = True,
        include_system_nodes: bool = True,
        max_candidates: int | None = None,
        selection_level: str = "leaf",
    ) -> str:
        cid_to_llm_id = {
            str(choice.cid): str(choice.llm_id)
            for choice in self.list_draft_leaf_choices(
                include_user_nodes=include_user_nodes,
                include_system_nodes=include_system_nodes,
                max_candidates=max_candidates,
                selection_level=selection_level,
            )
        }
        root = CID(())
        children = [
            child
            for child in self._cid_tree.get_children(root)
            if self._cid_tree._include_in_llm_tree(  # type: ignore[attr-defined]
                child,
                include_user_nodes=include_user_nodes,
                include_system_nodes=include_system_nodes,
                draft_selection_level=selection_level,
            )
        ]
        if not children:
            return "(no children)"
        lines: List[str] = []
        for child in children:
            self._append_draft_cid_tree_lines(
                lines,
                child,
                indent="",
                include_user_nodes=include_user_nodes,
                include_system_nodes=include_system_nodes,
                selection_level=selection_level,
                cid_to_llm_id=cid_to_llm_id,
            )
        return "\n".join(lines)

    def list_draft_leaf_choices(
        self,
        *,
        include_user_nodes: bool = True,
        include_system_nodes: bool = True,
        max_candidates: int | None = None,
        selection_level: str = "leaf",
    ) -> List[DraftLeafChoice]:
        cid_specs: List[NodeSpec] = []
        for cid_str in self.selectable_draft_cids(
            include_user_nodes=include_user_nodes,
            include_system_nodes=include_system_nodes,
            max_candidates=max_candidates,
            selection_level=selection_level,
        ):
            spec = self._cid_tree.get(cid_str)
            if spec is None:
                continue
            cid_specs.append(spec)

        llm_ids = self._unique_leaf_llm_ids(cid_specs)
        choices: List[DraftLeafChoice] = []
        for spec in cid_specs:
            cid_str = spec.cid.to_str()
            llm_id = llm_ids.get(cid_str, "")
            if not llm_id:
                continue
            choices.append(
                DraftLeafChoice(
                    cid=cid_str,
                    llm_id=llm_id,
                    worker_id=str(spec.worker_id or "").strip(),
                    description=str(spec.description or "").strip(),
                )
            )
        choices.sort(key=lambda item: item.llm_id)
        return choices

    def serialize_draft_leaf_catalog(
        self,
        *,
        include_user_nodes: bool = True,
        include_system_nodes: bool = True,
        max_candidates: int | None = None,
        selection_level: str = "leaf",
    ) -> str:
        lines: List[str] = []
        for choice in self.list_draft_leaf_choices(
            include_user_nodes=include_user_nodes,
            include_system_nodes=include_system_nodes,
            max_candidates=max_candidates,
            selection_level=selection_level,
        ):
            description = " ".join(choice.description.split())
            line = f"- {choice.llm_id}"
            if description:
                line += f": {description}"
            lines.append(line)
        return "\n".join(lines) if lines else "(no leaf ids)"

    def selectable_draft_cids(
        self,
        *,
        include_user_nodes: bool = True,
        include_system_nodes: bool = True,
        max_candidates: int | None = None,
        selection_level: str = "leaf",
    ) -> List[str]:
        mode = str(selection_level or "leaf").strip().lower()
        if mode == "second_leaf":
            candidates: List[str] = []
            for spec in self._cid_tree.all():
                cid_str = spec.cid.to_str()
                if not cid_str or cid_str == "Guard":
                    continue
                if not include_user_nodes and cid_str.startswith("User."):
                    continue
                if spec.node_type != NodeType.BRANCH:
                    continue
                if not self._cid_tree.is_second_leaf(spec.cid):
                    continue
                children = self._cid_tree.get_children(spec.cid)
                if not children:
                    continue
                # Optionally exclude second-leaf branches that only fan out to system leaves.
                if not include_system_nodes and not any(child.node_type == NodeType.LEAF for child in children):
                    continue
                candidates.append(cid_str)
            candidates.sort()
            if max_candidates is not None and max_candidates > 0:
                return candidates[:max_candidates]
            return candidates
        return self.selectable_leaf_cids(
            include_user_nodes=include_user_nodes,
            include_system_nodes=include_system_nodes,
            max_candidates=max_candidates,
        )

    def resolve_cid_from_name_path(self, raw_path: str) -> str | None:
        return self._cid_tree.resolve_cid_from_name_path(raw_path)

    def resolve_leaf_cids_from_name(self, raw_name: str) -> List[str]:
        return self._cid_tree.resolve_leaf_cids_from_name(raw_name)

    def clip_to_valid_prefix_with_flag(self, cid: str | CID) -> tuple[CID | None, bool]:
        return self._cid_tree.clip_to_valid_prefix_with_flag(self._coerce_cid(cid))

    def analyze_invalid_path(self, cid: str | CID) -> tuple[str, str]:
        return self._cid_tree.analyze_invalid_path(self._coerce_cid(cid))

    def collapse_unique_chain(self, cid: str | CID) -> CID:
        return self._cid_tree.collapse_unique_chain(self._coerce_cid(cid))

    def selectable_leaf_cids(
        self,
        *,
        include_user_nodes: bool = True,
        include_system_nodes: bool = True,
        max_candidates: int | None = None,
    ) -> List[str]:
        candidates: List[str] = []
        for spec in self._cid_tree.all():
            if spec.node_type == NodeType.LEAF:
                pass
            elif spec.node_type == NodeType.SYSTEM and include_system_nodes:
                pass
            else:
                continue
            cid_str = spec.cid.to_str()
            if cid_str == "Guard":
                continue
            if not include_user_nodes and cid_str.startswith("User."):
                continue
            if not cid_str:
                continue
            candidates.append(cid_str)
        candidates.sort()
        if max_candidates is not None and max_candidates > 0:
            return candidates[:max_candidates]
        return candidates

    def descendant_leaf_cids(
        self,
        cid: str | CID,
        *,
        include_system_nodes: bool = True,
    ) -> List[str]:
        node_cid = self._coerce_cid(cid)
        cids: List[str] = []
        for spec in self._cid_tree.get_descendant_leaves(node_cid):
            if spec is None:
                continue
            if spec.node_type == NodeType.LEAF:
                pass
            elif spec.node_type == NodeType.SYSTEM and include_system_nodes:
                pass
            else:
                continue
            cid_str = spec.cid.to_str()
            if cid_str:
                cids.append(cid_str)
        return sorted(set(cids))

    def dispatch(self, cid: str | CID, instruction: str, context: List[dict]) -> str | dict:
        node_cid = self._coerce_cid(cid)
        spec = self._cid_tree.get(node_cid)
        if spec is None:
            raise KeyError(f"Unknown node CID: {node_cid.to_str()}")

        node_handler = self._node_handlers.get(node_cid.to_str())
        if node_handler is not None:
            return node_handler(instruction, context)

        if spec.node_type == NodeType.BRANCH:
            return self._dispatch_branch(spec)

        if spec.worker_id is None:
            raise KeyError(f"Node {node_cid.to_str()} does not have a worker_id")

        worker_spec = self._workers.get(spec.worker_id)
        if worker_spec is None:
            raise KeyError(f"No handler registered for worker_id: {spec.worker_id}")
        return worker_spec.handler(instruction, context)

    def _dispatch_branch(self, spec: NodeSpec) -> str:
        children = self.serialize_subtree(spec.cid, 1)
        lines = [f"Node Summary: {spec.cid.to_str()}"]
        if spec.description:
            lines.append(spec.description)
        if spec.keywords:
            lines.append("Keywords: " + ", ".join(spec.keywords))
        lines.append("Available Children:")
        lines.append(children)
        return "\n".join(lines)

    def _append_draft_cid_tree_lines(
        self,
        lines: List[str],
        spec: NodeSpec,
        *,
        indent: str,
        include_user_nodes: bool,
        include_system_nodes: bool,
        selection_level: str,
        cid_to_llm_id: Dict[str, str],
    ) -> None:
        selection_mode = str(selection_level or "leaf").strip().lower()
        is_terminal = (
            self._cid_tree.is_second_leaf(spec.cid)
            if selection_mode == "second_leaf"
            else self._cid_tree.is_leaf(spec.cid)
        )
        if is_terminal:
            label = str(cid_to_llm_id.get(spec.cid.to_str()) or self._leaf_llm_id(spec) or spec.cid.to_str())
            node_kind = "worker"
        else:
            label = self._cid_tree._llm_tree_label(spec)  # type: ignore[attr-defined]
            node_kind = "category"
        description = " ".join(str(spec.description or "").split())
        line = f"{indent}- {label} [{node_kind}]"
        if description and is_terminal:
            line += f": {description}"
        lines.append(line)
        if is_terminal:
            return
        for child in self._cid_tree.get_children(spec.cid):
            if not self._cid_tree._include_in_llm_tree(  # type: ignore[attr-defined]
                child,
                include_user_nodes=include_user_nodes,
                include_system_nodes=include_system_nodes,
                draft_selection_level=selection_mode,
            ):
                continue
            self._append_draft_cid_tree_lines(
                lines,
                child,
                indent=indent + "  ",
                include_user_nodes=include_user_nodes,
                include_system_nodes=include_system_nodes,
                selection_level=selection_mode,
                cid_to_llm_id=cid_to_llm_id,
            )

    @staticmethod
    def _coerce_cid(cid: str | CID) -> CID:
        if isinstance(cid, CID):
            return cid
        return CID.from_str(cid)

    @staticmethod
    def _leaf_llm_id(spec: NodeSpec) -> str:
        worker_id = str(spec.worker_id or "").strip()
        if spec.node_type == NodeType.LEAF and worker_id:
            return to_pascal_case(worker_id)
        cid_str = spec.cid.to_str()
        if cid_str:
            return to_pascal_case(cid_str.replace(".", "-"))
        if worker_id:
            return to_pascal_case(worker_id)
        return ""

    @classmethod
    def _leaf_llm_id_from_leaf_term(cls, spec: NodeSpec) -> str:
        cid_str = spec.cid.to_str()
        if cid_str:
            leaf_term = cid_str.split(".")[-1].strip()
            if leaf_term:
                return to_pascal_case(leaf_term)
        return cls._leaf_llm_id(spec)

    @classmethod
    def _leaf_llm_id_from_full_path(cls, spec: NodeSpec) -> str:
        cid_str = spec.cid.to_str()
        if cid_str:
            return to_pascal_case(cid_str.replace(".", "-"))
        return cls._leaf_llm_id_from_leaf_term(spec)

    @classmethod
    def _assign_unique_ids(cls, specs: List[NodeSpec], id_builder) -> Dict[str, str]:
        assigned: Dict[str, str] = {}
        groups: Dict[str, List[NodeSpec]] = {}
        for spec in specs:
            llm_id = str(id_builder(spec) or "").strip()
            if not llm_id:
                continue
            groups.setdefault(llm_id, []).append(spec)
        for llm_id, grouped_specs in groups.items():
            if len(grouped_specs) != 1:
                continue
            assigned[grouped_specs[0].cid.to_str()] = llm_id
        return assigned

    @classmethod
    def _unique_leaf_llm_ids(cls, specs: List[NodeSpec]) -> Dict[str, str]:
        assigned = cls._assign_unique_ids(specs, cls._leaf_llm_id)
        unresolved = [spec for spec in specs if spec.cid.to_str() not in assigned]
        if unresolved:
            assigned.update(cls._assign_unique_ids(unresolved, cls._leaf_llm_id_from_leaf_term))
        unresolved = [spec for spec in specs if spec.cid.to_str() not in assigned]
        if unresolved:
            assigned.update(cls._assign_unique_ids(unresolved, cls._leaf_llm_id_from_full_path))
        unresolved = [spec for spec in specs if spec.cid.to_str() not in assigned]
        if unresolved:
            duplicates = ", ".join(spec.cid.to_str() for spec in unresolved)
            raise ValueError(f"Unable to derive unique draft leaf ids for: {duplicates}")
        return assigned
