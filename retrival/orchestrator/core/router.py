from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, Iterator, List, Literal, Optional, Tuple
from uuid import uuid4

from ..orchestrator import OrchestratorConfig, OrchestratorResponse, OrchestratorStatus
from ..embedding_ranker import EmbeddingLeafRanker
from ..builtin_nodes.guard import build_guard_message
from ..cid_tree import CIDTree, InvalidPathError, ParseError
from ..cid_tree.models import CID
from ..llm import LLMEarlyStopPolicy, LLMClient
from ..retrieval import CIDTreeTopKRetriever, RetrieverConfig
from ..utils.plan import Plan, remove_think_blocks
from .runtime import NodeRuntime


_PLAN_PREFIXES = ("TaskAssistant.Plan", "Plan")
USER_CHAT_CID = "User.Chat"
USER_DISPLAY_CID = "User.Display"
USER_FINAL_CID = "User.Final"
GUARD_CID = "Guard"
DEFAULT_MAX_LLM_CALLS_PER_TURN = 24
USER_EXTERNAL_SPEAKER = "User"


class ConversationState:
    def __init__(self) -> None:
        self._items: List[Dict[str, str]] = []

    @staticmethod
    def format_user_message(sender: str, message: str) -> str:
        text = str(message or "").strip()
        if re.match(r"^From\s+[^:]+:\s*", text):
            return text
        sender_text = str(sender or "Runtime").strip() or "Runtime"
        return f"From {sender_text}: {text}"

    def reset(self) -> None:
        self._items = []

    def snapshot(self) -> List[Dict[str, str]]:
        return list(self._items)

    def record_user(self, message: str) -> None:
        self._items.append({"role": "User", "cid": None, "message": message, "kind": "user_input"})

    def record_orchestrator(
        self,
        cid: str | None,
        message: str,
        kind: str = "dispatch",
        next_speaker: str | None = None,
    ) -> None:
        self._items.append(
            {
                "role": "Orchestrator",
                "cid": cid,
                "next_speaker": next_speaker,
                "message": message,
                "kind": kind,
            }
        )

    def record_node(self, cid: str, message: str, kind: str = "node_result") -> None:
        self._items.append({"role": "Node", "cid": cid, "message": message, "kind": kind})

    def record_runtime(self, message: str, kind: str) -> None:
        self._items.append({"role": "Runtime", "cid": None, "message": message, "kind": kind})

    def append_messages(
        self,
        messages: List[Dict[str, str]],
        parse_from_node_message: Callable[[str], Optional[Tuple[str, str]]],
        parse_llm_output: Callable[[str], Tuple[CID, str]],
        resolve_pending_external_cid: Callable[[], Optional[str]],
        sender_cid: str | None = None,
    ) -> None:
        if not isinstance(messages, list):
            messages = [messages]
        for message in messages:
            if isinstance(message, dict) and message.get("role") in {"User", "Orchestrator", "Node"}:
                self._items.append(message)
                continue

            content = str(message.get("content", ""))
            role = str(message.get("role", "user"))

            if sender_cid and role in {"user", "assistant"}:
                self.record_node(sender_cid, content)
                continue

            if role == "user":
                parsed = parse_from_node_message(content)
                if parsed:
                    cid, parsed_message = parsed
                    self.record_node(cid, parsed_message)
                else:
                    self.record_user(content)
                continue

            if role != "assistant":
                continue

            pending_cid = resolve_pending_external_cid()
            if pending_cid:
                self.record_node(pending_cid, content)
                continue

            try:
                cid, parsed_message = parse_llm_output(content)
            except Exception:
                self.record_node("Note", content, kind="system_notice")
                continue

            self.record_orchestrator(cid.to_str(), parsed_message)

    def format_history_messages(self, max_messages: int | None = None) -> List[Dict[str, str]]:
        if not self._items:
            return []

        messages: List[Dict[str, str]] = []
        items = self._items if max_messages is None else self._items[-max_messages:]
        for item in items:
            role = item.get("role", "")
            cid = item.get("cid")
            content = item.get("message", "")
            if role == "User":
                messages.append({"role": "user", "content": self.format_user_message("User", str(content))})
                continue
            if role == "Orchestrator":
                kind = str(item.get("kind") or "")
                if kind == "invalid_attempt":
                    messages.append({"role": "assistant", "content": str(content)})
                    continue
                if cid:
                    messages.append({"role": "assistant", "content": f"To {cid}: {content}"})
                continue
            if role == "Node":
                messages.append({"role": "user", "content": self.format_user_message(str(cid or "Node"), str(content))})
                continue
            if role == "Runtime":
                messages.append({"role": "user", "content": self.format_user_message("Runtime", str(content))})
        return messages

    def current_turn_context(self) -> List[Dict[str, str]]:
        start = 0
        for index in range(len(self._items) - 1, -1, -1):
            if self._items[index].get("role") == "User":
                start = index
                break
        return self._items[start:]

    def latest_observation(self) -> Tuple[str, str] | None:
        for item in reversed(self.current_turn_context()):
            if item.get("role") == "Node" and item.get("kind") == "node_result":
                return str(item.get("cid") or ""), str(item.get("message") or "").strip()
        return None

    def latest_leaf_result_for_cid(self, cid: str) -> str:
        for item in reversed(self.current_turn_context()):
            if item.get("role") == "Node" and item.get("cid") == cid and item.get("kind") == "node_result":
                return str(item.get("message") or "").strip()
        return ""

    def recent_leaf_dispatches(self, is_leaf: Callable[[CID], bool]) -> List[Dict[str, str]]:
        items: List[Dict[str, str]] = []
        for item in self.current_turn_context():
            if item.get("role") != "Orchestrator":
                continue
            cid = str(item.get("cid") or "")
            if not cid:
                continue
            try:
                cid_obj = CID.from_str(cid)
            except Exception:
                continue
            if is_leaf(cid_obj):
                items.append(item)
        return items

    def render_recent_progress(self, is_leaf: Callable[[CID], bool], limit: int = 4) -> str:
        lines: List[str] = []
        for dispatch in self.recent_leaf_dispatches(is_leaf)[-limit:]:
            cid = str(dispatch.get("cid") or "")
            message = str(dispatch.get("message") or "").strip()
            result = self.latest_leaf_result_for_cid(cid)
            if result:
                lines.append(f"- {cid}: instruction={message or '-'} | result={result[:240]}")
            else:
                lines.append(f"- {cid}: instruction={message or '-'} | result=(pending)")
        return "\n".join(lines) if lines else "(none)"

    def latest_user_message(self) -> str:
        for item in reversed(self._items):
            if item.get("role") == "User":
                return str(item.get("message", "")).strip()
        return ""

    def latest_pending_external_dispatch(self) -> tuple[str, str] | None:
        completed_by_cid: Dict[str, int] = {}
        for item in reversed(self._items):
            role = str(item.get("role") or "")
            cid = str(item.get("cid") or "").strip()
            if role == "Node" and str(item.get("kind") or "") == "node_result" and cid:
                completed_by_cid[cid] = completed_by_cid.get(cid, 0) + 1
                continue
            if role != "Orchestrator":
                continue
            if str(item.get("kind") or "dispatch") != "dispatch":
                continue
            speaker = str(item.get("next_speaker") or "").strip()
            if not speaker or not cid:
                continue
            if completed_by_cid.get(cid, 0) > 0:
                completed_by_cid[cid] -= 1
                continue
            return cid, speaker
        return None

    def resolve_cid_for_external_speaker(self, speaker: str) -> str | None:
        target = (speaker or "").strip()
        if not target:
            return None
        pending = self.latest_pending_external_dispatch()
        if pending is None:
            return None
        cid, pending_speaker = pending
        if pending_speaker != target:
            return None
        return cid

    def resolve_pending_external_cid(self) -> str | None:
        pending = self.latest_pending_external_dispatch()
        if pending is None:
            return None
        return pending[0]

    def current_plan(self) -> List[str]:
        explicit_plan = self._explicit_task_plan()
        if explicit_plan is not None:
            return explicit_plan
        return self._external_worker_instructions()

    def _external_worker_instructions(self) -> List[str]:
        instructions: List[str] = []
        for item in self.current_turn_context():
            if item.get("role") != "Orchestrator":
                continue
            if str(item.get("kind") or "dispatch") != "dispatch":
                continue
            speaker = str(item.get("next_speaker") or "").strip()
            if not speaker or speaker.startswith("builtin."):
                continue
            instructions.append(str(item.get("message") or ""))
        return instructions

    def _explicit_task_plan(self) -> List[str] | None:
        for item in reversed(self.current_turn_context()):
            if item.get("role") != "Orchestrator":
                continue
            if str(item.get("cid") or "") != "TaskAssistant":
                continue
            plan = self._parse_task_assistant_plan(str(item.get("message") or ""))
            if plan is not None:
                return plan
        return None

    @staticmethod
    def _parse_task_assistant_plan(message: str) -> List[str] | None:
        text = (message or "").replace("：", ":")
        if "<think>" in text:
            text = remove_think_blocks(text)
        stripped = text.strip()
        for prefix in _PLAN_PREFIXES:
            pattern = re.compile(rf"^\s*{re.escape(prefix)}\s*:\s*", re.IGNORECASE | re.DOTALL)
            if not pattern.match(stripped):
                continue
            payload = pattern.sub("", stripped, count=1).strip()
            steps = Plan._parse_plan_str(payload)
            if not steps:
                return []
            return [f"{index + 1}. {desc} [{name}]" for index, (desc, name) in enumerate(steps)]
        return None

    def external_worker_dispatch_count(self) -> int:
        count = 0
        for item in self.current_turn_context():
            if item.get("role") != "Orchestrator":
                continue
            if str(item.get("kind") or "dispatch") != "dispatch":
                continue
            speaker = str(item.get("next_speaker") or "").strip()
            if not speaker or speaker == USER_EXTERNAL_SPEAKER or speaker.startswith("builtin."):
                continue
            count += 1
        return count


class RoutingEngine:
    def __init__(
        self,
        *,
        config: OrchestratorConfig,
        llm: LLMClient,
        draft_llm: LLMClient | None = None,
        validator_llm: LLMClient | None = None,
        node_runtime: NodeRuntime,
        embedding_ranker: EmbeddingLeafRanker | None = None,
        conversation: ConversationState | None = None,
        logger: logging.Logger | None = None,
        routing_system: str,
        retriever_system: str,
    ) -> None:
        del validator_llm
        self._config = config
        self._llm = llm
        self._draft_llm = draft_llm or llm
        self._node_runtime = node_runtime
        self._embedding_ranker = embedding_ranker
        self._conversation = conversation or ConversationState()
        self._logger = logger or logging.getLogger(__name__)
        self._routing_system = routing_system
        self._retriever_system = retriever_system
        self._turn_llm_calls = 0
        self._turn_debug_events: List[Dict[str, object]] = []
        self._turn_draft_candidates: List[Dict[str, object]] = []
        self._audit_session_id = uuid4().hex
        self._prefix_audit_path = Path(self._config.prefix_audit_path).expanduser() if self._config.prefix_audit_path else None
        self._retriever = CIDTreeTopKRetriever(
            llm=self._draft_llm,
            node_runtime=self._node_runtime,
            system_prompt=self._retriever_system,
            config=RetrieverConfig(
                method=str(getattr(self._config, "retriever_method", "auto") or "auto"),
                top_k=max(1, int(self._config.retriever_top_k or 1)),
                batch_size=max(1, int(self._config.retriever_batch_size or 1)),
                max_tokens=max(1, int(self._config.retriever_max_tokens or 48)),
                trie_constrained_decoding_enabled=bool(self._config.retriever_trie_constrained_decoding_enabled),
                trie_constraint_allow_user_nodes=bool(self._config.retriever_trie_constraint_allow_user_nodes),
                trie_constraint_max_candidates=max(1, int(self._config.retriever_trie_constraint_max_candidates or 512)),
                trie_constraint_fallback_cid=str(self._config.retriever_trie_constraint_fallback_cid or "User.Chat"),
                progressive_max_branch_choices=max(1, int(getattr(self._config, "retriever_progressive_max_branch_choices", 3) or 3)),
                progressive_auto_expand_child_threshold=max(0, int(getattr(self._config, "retriever_progressive_auto_expand_child_threshold", 3) or 0)),
                progressive_collapse_single_chain=bool(getattr(self._config, "retriever_progressive_collapse_single_chain", True)),
                progressive_max_collapse_steps=max(1, int(getattr(self._config, "retriever_progressive_max_collapse_steps", 8) or 1)),
                progressive_max_parallel_branches=max(1, int(getattr(self._config, "retriever_progressive_max_parallel_branches", 3) or 1)),
                progressive_enable_parallel_branches=bool(getattr(self._config, "retriever_progressive_enable_parallel_branches", True)),
                progressive_auto_terminal_item_threshold=max(0, int(getattr(self._config, "retriever_progressive_auto_terminal_item_threshold", 12) or 0)),
                progressive_lexical_prefilter_min_children=max(1, int(getattr(self._config, "retriever_progressive_lexical_prefilter_min_children", 10) or 1)),
                progressive_lexical_prefilter_limit=max(0, int(getattr(self._config, "retriever_progressive_lexical_prefilter_limit", 16) or 0)),
                progressive_branch_choice_slack=max(0, int(getattr(self._config, "retriever_progressive_branch_choice_slack", 1) or 0)),
                progressive_branch_candidate_slack=max(0, int(getattr(self._config, "retriever_progressive_branch_candidate_slack", 1) or 0)),
                progressive_round_robin_branch_reduce=bool(getattr(self._config, "retriever_progressive_round_robin_branch_reduce", True)),
                progressive_branch_max_tokens=max(1, int(getattr(self._config, "retriever_progressive_branch_max_tokens", 96) or 1)),
                progressive_item_max_tokens=max(1, int(getattr(self._config, "retriever_progressive_item_max_tokens", 128) or 1)),
            ),
            embedding_client=getattr(self._embedding_ranker, "_embedding_client", None),
            debug_event_hook=self._record_debug_event,
            prefix_audit_hook=self._write_prefix_audit,
            before_llm_call_hook=self._reserve_llm_call,
        )
        if self._prefix_audit_path is not None:
            try:
                self._prefix_audit_path.parent.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

    @property
    def routing_system(self) -> str:
        return self._routing_system

    @property
    def retriever_system(self) -> str:
        return self._retriever_system

    @property
    def flow_mode(self) -> str:
        mode = str(getattr(self._config, "flow_mode", "router") or "router").strip().lower()
        return "retriever" if mode == "retriever" else "router"

    def reset_turn(self) -> None:
        self._turn_llm_calls = 0
        self._turn_debug_events = []
        self._turn_draft_candidates = []

    def reset_conversation(self) -> None:
        self._conversation.reset()

    def drain_debug_events(self) -> List[Dict[str, object]]:
        events = list(self._turn_debug_events)
        self._turn_debug_events.clear()
        return events

    def _record_debug_event(self, event: Dict[str, object]) -> None:
        self._turn_debug_events.append(dict(event))

    def _reserve_llm_call(self) -> None:
        self._turn_llm_calls += 1
        if self._turn_llm_calls > DEFAULT_MAX_LLM_CALLS_PER_TURN:
            raise RuntimeError("Exceeded max LLM calls for one turn")

    @staticmethod
    def _message_digest(message: Dict[str, str]) -> str:
        payload = json.dumps(
            {"role": str(message.get("role") or ""), "content": str(message.get("content") or "")},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def _messages_digest(cls, messages: List[Dict[str, str]]) -> str:
        payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _write_prefix_audit(self, call_kind: str, model: str, messages: List[Dict[str, str]]) -> None:
        if self._prefix_audit_path is None:
            return
        try:
            self._prefix_audit_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "audit_session_id": self._audit_session_id,
                "turn_llm_call_index": self._turn_llm_calls,
                "call_kind": call_kind,
                "model": model,
                "message_count": len(messages),
                "messages_sha256": self._messages_digest(messages),
                "message_sha256_chain": [self._message_digest(message) for message in messages],
                "messages": [{"role": str(item.get("role") or ""), "content": str(item.get("content") or "")} for item in messages],
            }
            if messages:
                record["last_message_role"] = str(messages[-1].get("role") or "")
                record["last_message_sha256"] = self._message_digest(messages[-1])
            with self._prefix_audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            return

    def parse_external_node_message(self, content: str) -> tuple[str, str] | None:
        if not content:
            return None

        first_line, *rest = content.splitlines()
        if ":" not in first_line:
            return None

        left, right = first_line.split(":", 1)
        left = left.strip()
        if not left.lower().startswith("from "):
            return None

        cid_part = self.strip_root_alias(left[5:].strip().strip("<> "))
        if not cid_part:
            return None

        resolved_cid = self._conversation.resolve_cid_for_external_speaker(cid_part)
        if not resolved_cid:
            return None

        message = right.strip()
        if rest:
            message = (message + "\n" + "\n".join(rest)).strip()
        return resolved_cid, message

    def append_messages(self, messages: List[Dict[str, str]], sender_cid: str | None = None) -> None:
        self._conversation.append_messages(
            messages,
            self.parse_external_node_message,
            self.parse_llm_output,
            self._conversation.resolve_pending_external_cid,
            sender_cid,
        )

    def resolve_sender_cid(self, sender: str | None) -> str | None:
        if not sender:
            return None
        sender_cid = self._conversation.resolve_cid_for_external_speaker(sender)
        if not sender_cid:
            raise RuntimeError(f"Sender '{sender}' does not match any recent pending worker dispatch")
        return sender_cid

    def _retriever_model(self) -> str:
        model = str(getattr(self._config, "retriever_model", "") or "").strip()
        if model:
            return model
        return str(getattr(self._config, "routing_model", "") or "").strip()

    def retrieve_top_k(self, query: str | List[Dict[str, str]], *, top_k: int | None = None) -> List[Dict[str, object]]:
        self.reset_turn()
        self._retriever.refresh_system_prompt(self._retriever_system)
        result = self._retriever.retrieve_top_k(
            model=self._retriever_model(),
            query=query,
            top_k=top_k,
        )
        self._turn_draft_candidates = [dict(item) for item in result.candidate_records]
        self._record_debug_event(
            {
                "type": "retriever",
                "mode": "api",
                "selected_cid": result.selected_cid,
                "top_k": max(1, int(top_k if top_k is not None else self._config.retriever_top_k)),
                "candidate_count": len(result.candidate_records),
                "elapsed_ms": result.elapsed_ms,
            }
        )
        return [dict(item) for item in result.candidate_records]

    def run(self, token_stream: bool = False) -> Iterator[OrchestratorResponse]:
        if self.flow_mode == "retriever":
            del token_stream
            yield self._run_retriever_dispatch()
            return

        prefix = CID(())
        steps = 0
        pending_instruction: str | None = None

        while True:
            if steps >= self._config.max_steps:
                raise RuntimeError("Exceeded max routing steps")
            steps += 1

            if token_stream:
                cid = None
                message = ""
                for event_type, payload in self.route_once_stream(self._config.routing_model, prefix):
                    if event_type == "partial":
                        yield self._build_planning_response(payload)
                        continue
                    cid, message = payload
                if cid is None:
                    raise RuntimeError("No routing result produced")
            else:
                cid, message = self.route_once(self._config.routing_model, prefix)

            if self._node_runtime.is_leaf(cid):
                final_instruction = message if message.strip() else (pending_instruction or "")
                if final_instruction.strip() and not self.valid_instruction(final_instruction):
                    self.guard_retry("Leaf selected but instruction missing", prefix, self._config.guard_retry_limit)
                    continue
                if cid.to_str() == USER_DISPLAY_CID:
                    yield self._build_leaf_response(cid, None, final_instruction)
                    pending_instruction = None
                    prefix = CID(())
                    continue
                next_speaker = self._node_runtime.resolve_worker_id(cid)
                self._raise_if_worker_limit_exceeded(next_speaker)
                yield self._build_leaf_response(cid, next_speaker, final_instruction)
                return

            if self.valid_instruction(message):
                pending_instruction = message

            collapsed = self._node_runtime.collapse_unique_chain(cid)
            if collapsed != cid and self._node_runtime.is_leaf(collapsed):
                final_instruction = pending_instruction or message or ""
                if not self.valid_instruction(final_instruction):
                    prefix = cid
                    self.emit_branch_disclosure(prefix)
                    yield self._build_planning_response(None)
                    continue
                next_speaker = self._node_runtime.resolve_worker_id(collapsed)
                self._conversation.record_orchestrator(collapsed.to_str(), final_instruction, next_speaker=next_speaker)
                self._raise_if_worker_limit_exceeded(next_speaker)
                yield self._build_leaf_response(collapsed, next_speaker, final_instruction)
                return

            prefix = cid
            self.emit_branch_disclosure(prefix)
            yield self._build_planning_response(None)

    def _build_retriever_query_payload(self) -> str | List[Dict[str, str]]:
        history_messages = self._conversation.format_history_messages(max_messages=None)
        if history_messages:
            return history_messages
        return self._conversation.latest_user_message()

    def _run_retriever_only(self) -> OrchestratorResponse:
        query_payload = self._build_retriever_query_payload()
        self._retriever.refresh_system_prompt(self._retriever_system)
        result = self._retriever.retrieve_top_k(
            model=self._retriever_model(),
            query=query_payload,
            top_k=max(1, int(self._config.retriever_top_k or 1)),
        )
        self._turn_draft_candidates = [dict(item) for item in result.candidate_records]
        self._record_debug_event(
            {
                "type": "retriever",
                "mode": "retriever_only",
                "selected_cid": result.selected_cid,
                "top_k": max(1, int(self._config.retriever_top_k or 1)),
                "candidate_count": len(self._turn_draft_candidates),
                "elapsed_ms": result.elapsed_ms,
            }
        )
        return OrchestratorResponse(
            next_speaker=None,
            status=OrchestratorStatus.FINISH,
            context=self.public_context(),
            instruction=None,
            plan=[],
            draft_candidates=self._response_draft_candidates(),
            draft_elapsed_ms=result.elapsed_ms,
        )

    def _run_retriever_dispatch(self) -> OrchestratorResponse:
        result = self._run_retriever_only()
        selected_cid = ""
        for candidate in result.draft_candidates:
            if candidate.get("selected"):
                selected_cid = str(candidate.get("resolved_cid") or "").strip()
                break
        if not selected_cid and result.draft_candidates:
            selected_cid = str(result.draft_candidates[0].get("resolved_cid") or "").strip()
        if not selected_cid:
            return result

        selected_cid_obj = CIDTree.parse_cid(selected_cid)
        instruction = self._conversation.latest_user_message().strip()
        next_speaker = self._node_runtime.resolve_worker_id(selected_cid_obj)
        self._conversation.record_orchestrator(selected_cid_obj.to_str(), instruction, next_speaker=next_speaker)
        self._record_debug_event(
            {
                "type": "retriever",
                "mode": "dispatch",
                "selected_cid": selected_cid_obj.to_str(),
                "next_speaker": next_speaker,
                "instruction": instruction,
            }
        )
        response = self._build_leaf_response(selected_cid_obj, next_speaker, instruction)
        response.draft_elapsed_ms = result.draft_elapsed_ms
        return response

    def _raise_if_worker_limit_exceeded(self, next_speaker: str | None) -> None:
        if next_speaker is None or next_speaker == USER_EXTERNAL_SPEAKER or next_speaker.startswith("builtin."):
            return
        if self._conversation.external_worker_dispatch_count() > self._config.max_steps:
            raise RuntimeError("Exceeded max worker dispatches for one query")

    def public_context(self) -> List[Dict[str, str]]:
        items: List[Dict[str, str]] = []
        for item in self._conversation.snapshot():
            role = str(item.get("role") or "")
            message = str(item.get("message") or "")
            kind = str(item.get("kind") or "")
            if role == "User":
                items.append({"role": role, "speaker": "User", "message": message, "kind": kind})
                continue
            if role == "Orchestrator":
                speaker = str(item.get("next_speaker") or "").strip()
                if speaker:
                    items.append({"role": role, "speaker": speaker, "message": message, "kind": kind})
                continue
            if role != "Node" or kind != "node_result":
                continue
            cid = str(item.get("cid") or "")
            speaker = self._node_runtime.resolve_worker_id(cid)
            if speaker:
                items.append({"role": role, "speaker": speaker, "message": message, "kind": kind})
        return items

    def current_plan(self) -> List[str]:
        return self._conversation.current_plan()

    def call_routing_model_stream(self, model: str, routing_state: str, current_prefix: CID) -> Iterator[str]:
        self._reserve_llm_call()
        messages = [{"role": "system", "content": self._routing_system}]
        history_messages = self._conversation.format_history_messages(max_messages=None)
        if history_messages:
            messages.extend(history_messages)
        elif routing_state.strip():
            messages.append({"role": "user", "content": routing_state})
        self._write_prefix_audit("routing", model, messages)
        self._record_debug_event(
            {
                "type": "routing_io",
                "phase": "request",
                "model": model,
                "messages": [{"role": str(item.get("role") or ""), "content": str(item.get("content") or "")} for item in messages],
                "max_tokens": self._config.routing_max_tokens,
                "extra_body": LLMClient._merged_extra_body(model, None),
            }
        )
        chunks: List[str] = []
        for delta in self._llm.stream_complete(
            model=model,
            messages=messages,
            early_stop=self._routing_early_stop_policy(current_prefix=current_prefix),
            max_tokens=self._config.routing_max_tokens,
        ):
            chunks.append(delta)
            yield delta
        self._record_debug_event(
            {
                "type": "routing_io",
                "phase": "response",
                "model": model,
                "output": "".join(chunks),
            }
        )

    def _draft_leaf_choices(self):
        return self._node_runtime.list_draft_leaf_choices(
            include_user_nodes=self._config.retriever_trie_constraint_allow_user_nodes,
            include_system_nodes=False,
            max_candidates=self._config.retriever_trie_constraint_max_candidates,
            selection_level="leaf",
        )

    def _draft_leaf_choice_maps(self) -> tuple[dict[str, str], dict[str, str]]:
        cid_to_llm_id: dict[str, str] = {}
        llm_id_to_cid: dict[str, str] = {}
        for choice in self._draft_leaf_choices():
            cid_to_llm_id[str(choice.cid)] = str(choice.llm_id)
            llm_id_to_cid[str(choice.llm_id)] = str(choice.cid)
        return cid_to_llm_id, llm_id_to_cid

    def _build_draft_constraint_extra_body(
        self,
        current_prefix: CID,
        *,
        excluded_leaf_ids: List[str] | None = None,
        top_k: int = 1,
    ) -> Dict[str, object] | None:
        del current_prefix
        if not self._config.retriever_trie_constrained_decoding_enabled:
            return None
        choices = self._draft_leaf_choices()
        leaf_ids = [choice.llm_id for choice in choices]
        excluded = [str(item).strip() for item in (excluded_leaf_ids or []) if str(item).strip()]
        digest = hashlib.sha256(json.dumps(leaf_ids, ensure_ascii=False).encode("utf-8")).hexdigest()
        return {
            "vllm_xargs": {
                "constraint_type": "leaf_id_multicid_trie",
                "constraint_version": digest,
                "top_k": max(1, int(top_k)),
                "leaf_ids_json": json.dumps(leaf_ids, ensure_ascii=False),
                "excluded_leaf_ids_json": json.dumps(excluded, ensure_ascii=False),
                "allow_user_nodes": self._config.retriever_trie_constraint_allow_user_nodes,
                "fallback_cid": self._config.retriever_trie_constraint_fallback_cid,
                "max_candidates": self._config.retriever_trie_constraint_max_candidates,
            }
        }

    def call_draft_model_top_k(
        self,
        model: str,
        routing_state: str,
        current_prefix: CID,
        *,
        top_k: int,
        stop_on_newline: bool = True,
        excluded_leaf_ids: List[str] | None = None,
        record_history: bool = True,
    ) -> List[str]:
        del record_history
        self._reserve_llm_call()
        messages = [
            {"role": "system", "content": self._retriever_system},
            {"role": "user", "content": routing_state},
        ]
        self._write_prefix_audit("retriever", model, messages)
        extra_body_override = self._build_draft_constraint_extra_body(
            current_prefix,
            excluded_leaf_ids=excluded_leaf_ids,
            top_k=top_k,
        )
        use_aligned_topk = bool(self._config.retriever_trie_constrained_decoding_enabled)
        stop_sequences = None if use_aligned_topk else (["\n"] if stop_on_newline else None)
        self._record_debug_event(
            {
                "type": "retriever_io",
                "phase": "request",
                "model": model,
                "messages": [{"role": str(item.get("role") or ""), "content": str(item.get("content") or "")} for item in messages],
                "max_tokens": self._config.retriever_max_tokens,
                "n": 1 if use_aligned_topk else max(1, int(top_k)),
                "extra_body": LLMClient._merged_extra_body(model, extra_body_override),
            }
        )
        outputs = self._draft_llm.complete(
            model=model,
            messages=messages,
            max_tokens=self._config.retriever_max_tokens,
            stop_sequences=stop_sequences,
            extra_body_override=extra_body_override,
            n=1 if use_aligned_topk else max(1, int(top_k)),
        )
        if use_aligned_topk and outputs:
            parsed_outputs: list[str] = []
            for line in str(outputs[0] or "").splitlines():
                cleaned = re.sub(r"^\s*(?:\d+[\).\s:-]+|[-*]\s+)", "", line.strip())
                if cleaned:
                    parsed_outputs.append(cleaned)
                if len(parsed_outputs) >= max(1, int(top_k)):
                    break
            outputs = parsed_outputs
        self._record_debug_event(
            {
                "type": "retriever_io",
                "phase": "response",
                "model": model,
                "outputs": list(outputs),
            }
        )
        return outputs

    def parse_llm_output(self, content: str) -> Tuple[CID, str]:
        try:
            cid_str, message = CIDTree.parse_cid_message(content)
        except ParseError:
            stripped = (content or "").strip()
            fallback = CIDTree.extract_cid_from_text(stripped)
            if not fallback or fallback != stripped:
                raise
            cid_str = fallback
            message = ""
        cid_str = self.strip_root_alias(cid_str)
        resolved = self._node_runtime.resolve_cid_from_name_path(cid_str)
        if resolved:
            return CIDTree.parse_cid(resolved), message
        leaf_matches = self._node_runtime.resolve_leaf_cids_from_name(cid_str)
        if len(leaf_matches) == 1:
            return CIDTree.parse_cid(leaf_matches[0]), message
        try:
            cid = CIDTree.parse_cid(cid_str)
        except Exception as exc:
            raise ParseError(str(exc))
        return cid, message

    def parse_cid_only_output(self, content: str, current_prefix: CID) -> CID:
        stripped = (content or "").strip().replace("/", ".")
        candidate = CIDTree.extract_cid_from_text(stripped)
        resolved_candidate = ""

        if candidate:
            candidate = self.strip_root_alias(candidate)
            if not candidate:
                raise ParseError("Draft output resolved to ROOT, which is not selectable")
            prefix_str = current_prefix.to_str()
            if prefix_str and candidate != prefix_str and not candidate.startswith(prefix_str + "."):
                candidate = f"{prefix_str}.{candidate}"
            resolved_candidate = self._resolve_draft_candidate_by_suffix(candidate)
        else:
            raw = stripped.strip().strip("`").strip("<>").strip()
            raw = re.sub(r"^\s*(?:\d+[\).\s:-]+|[-*]\s+)", "", raw).strip()
            if not raw:
                raise ParseError("No node output found in draft output")
            from_to_match = re.match(r"^\s*(?:to\s+)?(.+?)\s*:\s*.*$", raw, flags=re.IGNORECASE)
            if from_to_match:
                raw = from_to_match.group(1).strip()
            name_path_cid = self._node_runtime.resolve_cid_from_name_path(raw)
            if name_path_cid:
                resolved_candidate = name_path_cid
            else:
                _cid_to_llm_id, llm_id_to_cid = self._draft_leaf_choice_maps()
                mapped_cid = llm_id_to_cid.get(raw)
                if mapped_cid:
                    resolved_candidate = mapped_cid
                else:
                    leaf_name_matches = self._node_runtime.resolve_leaf_cids_from_name(raw)
                    if len(leaf_name_matches) == 1:
                        resolved_candidate = leaf_name_matches[0]
                    elif len(leaf_name_matches) > 1:
                        raise ParseError("Draft output matched multiple leaf names; please output full node path")
                    else:
                        raise ParseError("No CID or node name found in draft output")
        try:
            return CIDTree.parse_cid(resolved_candidate)
        except Exception as exc:
            raise ParseError(str(exc))

    def _resolve_draft_candidate_by_suffix(self, candidate: str) -> str:
        normalized = (candidate or "").strip()
        if not normalized:
            return normalized

        resolved_path = self._node_runtime.resolve_cid_from_name_path(normalized)
        if resolved_path and self._is_selectable_draft_target_cid(resolved_path):
            return resolved_path

        leaf_name_matches = self._node_runtime.resolve_leaf_cids_from_name(normalized)
        if len(leaf_name_matches) == 1:
            resolved = leaf_name_matches[0]
            if self._is_selectable_draft_target_cid(resolved):
                return resolved

        try:
            parsed = CIDTree.parse_cid(normalized)
            if self._node_runtime.is_leaf(parsed):
                return normalized
        except Exception:
            pass

        draft_cids = self._global_draft_leaf_candidates()
        if normalized in draft_cids:
            return normalized

        suffix = "." + normalized
        matches = [cid for cid in draft_cids if cid.endswith(suffix) or cid == normalized]
        if len(matches) == 1:
            return matches[0]
        return normalized

    def _global_draft_leaf_candidates(self) -> List[str]:
        return self._node_runtime.selectable_draft_cids(
            include_user_nodes=self._config.retriever_trie_constraint_allow_user_nodes,
            include_system_nodes=False,
            max_candidates=self._config.retriever_trie_constraint_max_candidates,
            selection_level="leaf",
        )

    def _is_selectable_draft_target_cid(self, cid: str | CID) -> bool:
        cid_obj = cid if isinstance(cid, CID) else CID.from_str(str(cid))
        return self._node_runtime.is_leaf(cid_obj)

    def valid_instruction(self, message: str) -> bool:
        return bool(message and message.strip())

    def guard_retry(
        self,
        reason: str,
        current_prefix: CID,
        retries_left: int,
        *,
        previous_output: str = "",
        problem_detail: str = "",
        fix_hint: str = "",
    ) -> None:
        allowed_children = self._node_runtime.child_terms(current_prefix)
        guard_msg = build_guard_message(
            reason=reason,
            current_prefix=current_prefix.to_str(),
            allowed_children=allowed_children,
            retries_left=retries_left,
            previous_output=previous_output,
            problem_detail=problem_detail,
            fix_hint=fix_hint,
        )
        try:
            guard_result = self._node_runtime.dispatch("Guard", guard_msg, self._conversation.snapshot())
            guard_text = self.stringify_node_output(guard_result)
        except Exception:
            guard_text = guard_msg
        self._conversation.record_node("Guard", guard_text, kind="system_notice")

    def emit_branch_disclosure(self, cid: CID) -> None:
        if self._node_runtime.is_leaf(cid):
            return
        try:
            result = self._node_runtime.dispatch(cid.to_str(), "-", self._conversation.snapshot())
        except Exception:
            return
        disclosure = self.stringify_node_output(result)
        if not disclosure:
            return
        for item in reversed(self._conversation.snapshot()):
            if (
                item.get("role") == "Node"
                and item.get("cid") == cid.to_str()
                and item.get("kind") == "branch_disclosure"
                and str(item.get("message") or "").strip() == disclosure
            ):
                return
            if item.get("role") == "Orchestrator":
                break
        self._conversation.record_node(cid.to_str(), disclosure, kind="branch_disclosure")

    def route_once(self, model: str, current_prefix: CID) -> Tuple[CID, str]:
        last: Tuple[CID, str] | None = None
        for event_type, payload in self.route_once_stream(model, current_prefix):
            if event_type == "final":
                last = payload
        if last is None:
            raise RuntimeError("No routing result produced")
        return last

    def route_once_stream(
        self,
        model: str,
        current_prefix: CID,
    ) -> Iterator[Tuple[Literal["partial"], str] | Tuple[Literal["final"], Tuple[CID, str]]]:
        if self.flow_mode != "router":
            raise RuntimeError("route_once_stream is only available when flow_mode='router'")
        retries_left = self._config.guard_retry_limit
        while True:
            routing_state = self.build_routing_prompt(current_prefix)
            started = perf_counter()
            first_cid_elapsed_ms: float | None = None
            first_cid: str | None = None
            content_parts: List[str] = []
            for delta in self.call_routing_model_stream(model, routing_state, current_prefix):
                content_parts.append(delta)
                if first_cid_elapsed_ms is None:
                    candidate = self._parse_partial_candidate("".join(content_parts))
                    if candidate is not None:
                        candidate_cid, _ = candidate
                        valid_cid, clipped = self._node_runtime.clip_to_valid_prefix_with_flag(candidate_cid)
                        if valid_cid is not None and not clipped and not valid_cid.is_root() and valid_cid.to_str() != GUARD_CID:
                            first_cid_elapsed_ms = round((perf_counter() - started) * 1000, 2)
                            first_cid = valid_cid.to_str()
                yield ("partial", "".join(content_parts))
            content = "".join(content_parts)
            total_elapsed_ms = round((perf_counter() - started) * 1000, 2)
            message_elapsed_ms = None
            if first_cid_elapsed_ms is not None:
                message_elapsed_ms = round(max(0.0, total_elapsed_ms - first_cid_elapsed_ms), 2)

            try:
                cid, message = self.parse_llm_output(content)
            except ParseError:
                self._record_debug_event(
                    {
                        "type": "routing",
                        "model": model,
                        "elapsed_ms": total_elapsed_ms,
                        "cid_elapsed_ms": first_cid_elapsed_ms,
                        "message_elapsed_ms": message_elapsed_ms,
                        "cid": first_cid,
                        "output": content,
                        "status": "parse_error",
                    }
                )
                self._conversation.record_orchestrator(None, content, kind="invalid_attempt")
                retries_left -= 1
                if retries_left < 0:
                    raise ParseError("Unable to parse output after retries")
                self.guard_retry(
                    "Unable to parse output",
                    current_prefix,
                    retries_left,
                    previous_output=content,
                    problem_detail="The previous model output could not be parsed as a single 'To <existing node path>: <instruction>' line.",
                    fix_hint="Output exactly one line in the form 'To <existing node path>: <instruction>'.",
                )
                continue

            valid_cid, clipped = self._node_runtime.clip_to_valid_prefix_with_flag(cid)
            if valid_cid is None:
                self._record_debug_event(
                    {
                        "type": "routing",
                        "model": model,
                        "elapsed_ms": total_elapsed_ms,
                        "cid_elapsed_ms": first_cid_elapsed_ms,
                        "message_elapsed_ms": message_elapsed_ms,
                        "cid": first_cid or cid.to_str(),
                        "output": content,
                        "status": "invalid_cid",
                    }
                )
                self._conversation.record_orchestrator(None, content, kind="invalid_attempt")
                problem_detail, fix_hint = self._node_runtime.analyze_invalid_path(cid)
                retries_left -= 1
                if retries_left < 0:
                    raise InvalidPathError("Invalid CID path after retries")
                self.guard_retry(
                    "Invalid CID path",
                    current_prefix,
                    retries_left,
                    previous_output=content,
                    problem_detail=problem_detail,
                    fix_hint=fix_hint,
                )
                continue

            if valid_cid.is_root():
                self._record_debug_event(
                    {
                        "type": "routing",
                        "model": model,
                        "elapsed_ms": total_elapsed_ms,
                        "cid_elapsed_ms": first_cid_elapsed_ms,
                        "message_elapsed_ms": message_elapsed_ms,
                        "cid": valid_cid.to_str(),
                        "output": content,
                        "status": "root_not_selectable",
                    }
                )
                self._conversation.record_orchestrator(None, content, kind="invalid_attempt")
                retries_left -= 1
                if retries_left < 0:
                    raise InvalidPathError("ROOT is not a selectable node")
                self.guard_retry(
                    "ROOT is not a selectable node",
                    current_prefix,
                    retries_left,
                    previous_output=content,
                    problem_detail="The model selected ROOT, but ROOT is only a container and cannot be executed.",
                    fix_hint="Select a concrete node under the current tree, or choose User.Display, User.Chat, or User.Final when appropriate.",
                )
                continue

            if valid_cid.to_str() == GUARD_CID:
                self._record_debug_event(
                    {
                        "type": "routing",
                        "model": model,
                        "elapsed_ms": total_elapsed_ms,
                        "cid_elapsed_ms": first_cid_elapsed_ms,
                        "message_elapsed_ms": message_elapsed_ms,
                        "cid": valid_cid.to_str(),
                        "output": content,
                        "status": "guard_not_selectable",
                    }
                )
                self._conversation.record_orchestrator(None, content, kind="invalid_attempt")
                retries_left -= 1
                if retries_left < 0:
                    raise InvalidPathError("Guard is not a user-selectable node")
                self.guard_retry(
                    "Guard is reserved for internal correction only",
                    current_prefix,
                    retries_left,
                    previous_output=content,
                    problem_detail="The previous output selected Guard directly. Guard is only used by the framework after invalid routing and should not be proactively selected.",
                    fix_hint="Choose User.Display for a visible but non-terminal update. Choose User.Chat for clarification that waits for the user. Choose User.Final only when delivering a completed result. Choose a business node only for real task execution.",
                )
                continue

            if clipped:
                self._record_debug_event(
                    {
                        "type": "routing",
                        "model": model,
                        "elapsed_ms": total_elapsed_ms,
                        "cid_elapsed_ms": first_cid_elapsed_ms,
                        "message_elapsed_ms": message_elapsed_ms,
                        "cid": valid_cid.to_str(),
                        "output": content,
                        "status": "clipped",
                    }
                )
                self._conversation.record_orchestrator(None, content, kind="invalid_attempt")
                problem_detail, fix_hint = self._node_runtime.analyze_invalid_path(cid)
                retries_left -= 1
                if retries_left < 0:
                    raise InvalidPathError("Invalid CID path after retries")
                self.guard_retry(
                    "Invalid CID path",
                    current_prefix,
                    retries_left,
                    previous_output=content,
                    problem_detail=problem_detail,
                    fix_hint=fix_hint,
                )
                continue
            message = self._normalize_routing_message(valid_cid, message)
            self._record_debug_event(
                {
                    "type": "routing",
                    "model": model,
                    "elapsed_ms": total_elapsed_ms,
                    "cid_elapsed_ms": first_cid_elapsed_ms,
                    "message_elapsed_ms": message_elapsed_ms,
                    "cid": valid_cid.to_str(),
                    "message": message,
                    "output": content,
                    "status": "ok",
                }
            )
            next_speaker = self._node_runtime.resolve_worker_id(valid_cid) if self._node_runtime.is_leaf(valid_cid) else None
            self._conversation.record_orchestrator(valid_cid.to_str(), message, next_speaker=next_speaker)
            yield ("final", (valid_cid, message))
            return

    def _routing_early_stop_policy(self, current_prefix: CID | None) -> LLMEarlyStopPolicy:
        abort = None
        if current_prefix is not None:
            abort = lambda content: self._should_abort_stream(current_prefix, content)
        return LLMEarlyStopPolicy.from_parts(should_abort=abort)

    def _should_abort_stream(self, current_prefix: CID, content: str) -> bool:
        candidate = self._parse_partial_candidate(content)
        if candidate is None:
            return False

        cid, _ = candidate
        valid_cid, clipped = self._node_runtime.clip_to_valid_prefix_with_flag(cid)
        if valid_cid is None or clipped:
            return False
        if valid_cid.is_root() or valid_cid.to_str() == GUARD_CID:
            return False
        if valid_cid.to_str() == USER_FINAL_CID:
            return not self._config.emit_finish_message
        return not self._node_runtime.is_leaf(valid_cid)

    def _parse_partial_candidate(self, content: str) -> tuple[CID, str] | None:
        first_line = (content or "").splitlines()[0].strip() if content else ""
        if ":" not in first_line:
            return None
        left, right = first_line.split(":", 1)
        left = left.strip()
        if left.lower().startswith("to "):
            left = left[3:].strip()
        cid_str = self.strip_root_alias(left.strip().strip("<> "))
        if not cid_str:
            return None
        try:
            return CIDTree.parse_cid(cid_str), right.strip()
        except Exception:
            return None

    def strip_root_alias(self, value: str) -> str:
        trimmed = (value or "").strip()
        if trimmed.upper() == "ROOT":
            return ""
        if trimmed.upper().startswith("ROOT."):
            return trimmed[5:]
        return trimmed

    def build_routing_prompt(self, current_prefix: CID) -> str:
        del current_prefix
        latest_user = self._conversation.latest_user_message() or "(none)"
        return ConversationState.format_user_message("User", latest_user)

    def build_retriever_prompt(self, current_prefix: CID) -> str:
        return self.build_routing_prompt(current_prefix)

    def _normalize_routing_message(self, cid: CID, message: str) -> str:
        cid_str = cid.to_str()
        if cid_str == USER_FINAL_CID and not self._config.emit_finish_message:
            return ""
        if not self._node_runtime.is_leaf(cid):
            return ""
        return message

    @staticmethod
    def stringify_node_output(output: str | dict) -> str:
        if isinstance(output, dict):
            return str(output.get("content", "")).strip()
        return str(output).strip()

    def _response_draft_candidates(self) -> List[Dict[str, object]]:
        return [dict(item) for item in self._turn_draft_candidates]

    def _build_planning_response(self, instruction: str | None) -> OrchestratorResponse:
        return OrchestratorResponse(
            next_speaker=None,
            status=OrchestratorStatus.PLANNING,
            context=self.public_context(),
            instruction=instruction,
            plan=self.current_plan(),
            draft_candidates=self._response_draft_candidates(),
        )

    def _build_leaf_response(
        self,
        cid: CID,
        next_speaker: str | None,
        final_instruction: str,
    ) -> OrchestratorResponse:
        cid_str = cid.to_str()
        if cid_str == USER_FINAL_CID:
            if self._config.emit_finish_message:
                return OrchestratorResponse(
                    next_speaker=USER_EXTERNAL_SPEAKER,
                    status=OrchestratorStatus.FINISH,
                    context=self.public_context(),
                    instruction=final_instruction,
                    plan=[],
                    draft_candidates=self._response_draft_candidates(),
                )
            return OrchestratorResponse(
                next_speaker=None,
                status=OrchestratorStatus.FINISH,
                context=self.public_context(),
                instruction=None,
                plan=[],
                draft_candidates=self._response_draft_candidates(),
            )

        if cid_str == USER_DISPLAY_CID:
            return OrchestratorResponse(
                next_speaker=None,
                status=OrchestratorStatus.PLANNING,
                context=self.public_context(),
                instruction=final_instruction,
                plan=self.current_plan(),
                draft_candidates=self._response_draft_candidates(),
            )

        status = OrchestratorStatus.FINISH if cid_str == USER_CHAT_CID else OrchestratorStatus.EXECUTING
        return OrchestratorResponse(
            next_speaker=next_speaker,
            status=status,
            context=self.public_context(),
            instruction=final_instruction,
            plan=self.current_plan(),
            draft_candidates=self._response_draft_candidates(),
        )
