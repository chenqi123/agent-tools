from __future__ import annotations

from ..cid_tree import CIDTree
from ..cid_tree.models import CID, NodeSpec, NodeType
from ..core import NodeRuntime

from .guard import guard_handler
from .task_assistant import task_assistant_handler

BUILTIN_SPECS = (
    NodeSpec(
        cid=CID.from_str("Guard"),
        name="Guard",
        description="Built-in correction worker for invalid paths, retries, and routing recovery",
        node_type=NodeType.SYSTEM,
        worker_id="builtin.guard",
        keywords=("invalid path", "correction", "retry", "fallback", "replan"),
    ),
    NodeSpec(
        cid=CID.from_str("TaskAssistant"),
        name="TaskAssistant",
        description="Built-in task assistant for plan state, progress tracking, and completion bookkeeping",
        node_type=NodeType.SYSTEM,
        worker_id="builtin.task_assistant",
        keywords=("task state", "plan", "progress", "assistant", "status"),
    ),
    NodeSpec(
        cid=CID.from_str("User"),
        name="User",
        description="Built-in user interaction branch that contains display, chat, and delivery endpoints",
        node_type=NodeType.BRANCH,
        worker_id=None,
        keywords=("user", "display", "chat", "delivery", "handoff", "reply"),
    ),
    NodeSpec(
        cid=CID.from_str("User.Chat"),
        name="Chat",
        description="Built-in chat response worker for direct answers, clarifications, and conversational replies",
        node_type=NodeType.SYSTEM,
        worker_id="User",
        keywords=("chat", "clarification", "reply", "conversation", "user"),
    ),
    NodeSpec(
        cid=CID.from_str("User.Display"),
        name="Display",
        description="Built-in intermediate display worker for showing a short acknowledgement or progress update to the user without yielding control",
        node_type=NodeType.SYSTEM,
        worker_id="User",
        keywords=("display", "progress", "acknowledgement", "intermediate", "user"),
    ),
    NodeSpec(
        cid=CID.from_str("User.Final"),
        name="Final",
        description="Built-in delivery worker for final task handoff and result delivery to the user",
        node_type=NodeType.SYSTEM,
        worker_id="User",
        keywords=("delivery", "handoff", "completion", "result", "done"),
    ),
)

BUILTIN_WORKERS = (
    ("builtin.guard", guard_handler, "Built-in guard worker"),
    ("builtin.task_assistant", task_assistant_handler, "Built-in task assistant worker"),
)


def install_builtins(
    cid_tree: CIDTree,
    node_runtime: NodeRuntime,
    *,
    enable_task_assistant: bool = True,
) -> None:
    specs = BUILTIN_SPECS
    workers = BUILTIN_WORKERS
    if not enable_task_assistant:
        specs = tuple(spec for spec in specs if spec.cid.to_str() != "TaskAssistant")
        workers = tuple(worker for worker in workers if worker[0] != "builtin.task_assistant")

    for spec in specs:
        if cid_tree.exists(spec.cid):
            continue
        cid_tree.register(spec)
    cid_tree.rebuild()

    for worker_id, handler, description in workers:
        if node_runtime.has_worker(worker_id):
            continue
        node_runtime.register_worker(worker_id, handler, description)
