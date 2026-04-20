from __future__ import annotations

from pathlib import Path

from config import (
    DEMO_FINDER_ALLOW_USER_NODES,
    DEMO_FINDER_FALLBACK_CID,
    DEMO_FINDER_MAX_CANDIDATES,
    FINDER_LLM_MODEL,
)
from orchestrator.core import NodeRuntime
from orchestrator.cid_tree import CIDTree
from orchestrator.orchestrator import (
    OrchestratorConfig,
    _build_retriever_system,
)

_TRAIN_ENABLE_TASK_ASSISTANT = False
_TRAIN_DISCLOSURE_DEPTH = 5
_TRAIN_GUARD_RETRY_LIMIT = 3
_TRAIN_ROUTING_MAX_TOKENS = 220
def build_default_draft_system_prompt(*, preset_path: str | Path, top_k: int) -> str:
    preset_text = Path(preset_path).read_text(encoding="utf-8")
    cid_tree = CIDTree.from_yaml(preset_text)
    node_runtime = NodeRuntime(cid_tree=cid_tree)
    config = OrchestratorConfig(
        routing_model=FINDER_LLM_MODEL,
        preset=preset_text,
        flow_mode="retriever",
        retriever_model=FINDER_LLM_MODEL,
        enable_task_assistant=bool(_TRAIN_ENABLE_TASK_ASSISTANT),
        disclosure_depth=max(1, int(_TRAIN_DISCLOSURE_DEPTH)),
        guard_retry_limit=max(1, int(_TRAIN_GUARD_RETRY_LIMIT)),
        routing_max_tokens=max(1, int(_TRAIN_ROUTING_MAX_TOKENS)),
        retriever_top_k=max(1, int(top_k)),
        retriever_batch_size=1,
        retriever_max_tokens=48,
        retriever_trie_constrained_decoding_enabled=False,
        retriever_trie_constraint_allow_user_nodes=bool(DEMO_FINDER_ALLOW_USER_NODES),
        retriever_trie_constraint_max_candidates=max(1, int(DEMO_FINDER_MAX_CANDIDATES)),
        retriever_trie_constraint_fallback_cid=str(DEMO_FINDER_FALLBACK_CID or "User.Chat"),
    )
    return _build_retriever_system(
        node_runtime,
        config,
    ).strip()
