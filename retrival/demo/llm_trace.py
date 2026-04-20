from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import Any, Callable, Iterable


def _indent_block(text: str, prefix: str = "    ", chunk_size: int = 24) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return prefix + "(empty)"
    lines = []
    for line in stripped.splitlines():
        if not line:
            lines.append(prefix)
            continue
        chunks = [line[start : start + chunk_size] for start in range(0, len(line), chunk_size)]
        lines.append(prefix + "".join(chunks))
    return "\n".join(lines)


class DemoLLMTracePrinter:
    def __init__(
        self,
        sink: Callable[[str], None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._request_count = 0
        self._embedding_request_count = 0
        self._sink = sink
        self._logger = logger

    def _emit(self, text: str) -> None:
        if self._sink is not None:
            self._sink(text)
            return
        if self._logger is not None:
            self._logger.info(text)

    def print_static_system_prompts(self, prompts: Iterable[tuple[str, str]]) -> None:
        items = [(name, content.strip()) for name, content in prompts if content and content.strip()]
        if not items:
            return
        lines = ["", "=" * 88, "Static LLM System Prompts", "=" * 88]
        for name, content in items:
            lines.append(f"[{name}]")
            lines.append(_indent_block(content))
            lines.append("-" * 88)
        self._emit("\n".join(lines))

    def print_request(self, payload: dict[str, Any]) -> None:
        self._request_count += 1
        lines = [
            "",
            "=" * 88,
            f"LLM Request #{self._request_count} | model={str(payload.get('model') or '')}",
            "=" * 88,
            json.dumps(payload, ensure_ascii=False, indent=2),
        ]
        self._emit("\n".join(lines))

    def print_response(
        self,
        payload: dict[str, Any],
        *,
        elapsed_s: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        response_payload = dict(payload)
        metrics: list[str] = []
        if elapsed_s is not None:
            metrics.append(f"time={elapsed_s:.3f}s")
        if prompt_tokens is not None:
            metrics.append(f"input_tokens={prompt_tokens}")
        if completion_tokens is not None:
            metrics.append(f"output_tokens={completion_tokens}")
        if metrics:
            response_payload["metrics"] = " | ".join(metrics)
        lines = ["", "LLM Response", json.dumps(response_payload, ensure_ascii=False, indent=2), "=" * 88]
        self._emit("\n".join(lines))

    def print_embedding_request(self, payload: dict[str, Any]) -> None:
        self._embedding_request_count += 1
        lines = [
            "",
            "=" * 88,
            f"Embedding Request #{self._embedding_request_count} | model={str(payload.get('model') or '')}",
            "=" * 88,
            json.dumps(payload, ensure_ascii=False, indent=2),
        ]
        self._emit("\n".join(lines))

    def print_embedding_response(
        self,
        payload: dict[str, Any],
        *,
        elapsed_s: float | None = None,
    ) -> None:
        response_payload = dict(payload)
        if elapsed_s is not None:
            response_payload["metrics"] = f"time={elapsed_s:.3f}s"
        lines = ["", "Embedding Response", json.dumps(response_payload, ensure_ascii=False, indent=2), "=" * 88]
        self._emit("\n".join(lines))


def _usage_field(usage: Any, name: str) -> int | None:
    if usage is None:
        return None
    value = getattr(usage, name, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _extract_delta_content(chunk: Any) -> str:
    try:
        delta = chunk.choices[0].delta
    except Exception:
        return ""
    content = getattr(delta, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append(text)
                continue
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _extract_message_payload(message: Any) -> dict[str, Any]:
    if message is None:
        return {}
    if isinstance(message, dict):
        return dict(message)
    payload: dict[str, Any] = {}
    role = getattr(message, "role", None)
    content = getattr(message, "content", None)
    if role is not None:
        payload["role"] = role
    if content is not None:
        payload["content"] = content
    return payload


def _serialize_choice(choice: Any) -> dict[str, Any]:
    if isinstance(choice, dict):
        return dict(choice)
    payload: dict[str, Any] = {}
    for key in ("index", "finish_reason"):
        value = getattr(choice, key, None)
        if value is not None:
            payload[key] = value
    message = getattr(choice, "message", None)
    if message is not None:
        payload["message"] = _extract_message_payload(message)
    return payload


def _serialize_embedding_item(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    payload: dict[str, Any] = {}
    for key in ("index", "object"):
        value = getattr(item, key, None)
        if value is not None:
            payload[key] = value
    embedding = getattr(item, "embedding", None)
    if embedding is not None:
        payload["embedding"] = list(embedding)
    return payload


class _TracingStream:
    def __init__(self, stream: Any, *, model: str, printer: DemoLLMTracePrinter, started: float) -> None:
        self._stream = stream
        self._model = model
        self._printer = printer
        self._started = started
        self._chunks: list[str] | None = []
        self._usage: Any = None

    def __iter__(self) -> "_TracingStream":
        return self

    def __next__(self) -> Any:
        chunk = next(self._stream)
        if self._chunks is not None:
            delta = _extract_delta_content(chunk)
            if delta:
                self._chunks.append(delta)
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self._usage = usage
        return chunk

    def close(self) -> None:
        close = getattr(self._stream, "close", None)
        if callable(close):
            close()
        self._emit_response()

    def _emit_response(self) -> None:
        if self._chunks is None:
            return
        content = "".join(self._chunks)
        # self._printer.print_response(
        #     payload={
        #         "model": self._model,
        #         "content": content,
        #         "stream": True,
        #         "usage": _usage_to_dict(self._usage),
        #     },
        #     elapsed_s=perf_counter() - self._started,
        #     prompt_tokens=_usage_field(self._usage, "prompt_tokens"),
        #     completion_tokens=_usage_field(self._usage, "completion_tokens"),
        # )
        self._chunks = None

    def __del__(self) -> None:
        try:
            self._emit_response()
        except Exception:
            pass


class _TracingCompletions:
    def __init__(self, completions: Any, printer: DemoLLMTracePrinter) -> None:
        self._completions = completions
        self._printer = printer

    def create(self, *args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        messages = kwargs.get("messages")
        if model is None and args:
            model = args[0]
        if messages is None and len(args) >= 2:
            messages = args[1]
        model = str(model or "")
        messages = list(messages or [])
        request_payload = {
            "model": model,
            "messages": messages,
            "stream": bool(kwargs.get("stream")),
        }
        for key in ("stop", "max_tokens", "n", "timeout", "extra_body"):
            if key in kwargs:
                request_payload[key] = kwargs.get(key)
        # self._printer.print_request(request_payload)
        started = perf_counter()
        response = self._completions.create(*args, **kwargs)
        if kwargs.get("stream"):
            return _TracingStream(response, model=model, printer=self._printer, started=started)
        elapsed_s = perf_counter() - started
        usage = getattr(response, "usage", None)
        choices = [_serialize_choice(choice) for choice in list(getattr(response, "choices", []) or [])]
        # self._printer.print_response(
        #     payload={
        #         "model": model,
        #         "stream": False,
        #         "choices": choices,
        #         "usage": _usage_to_dict(usage),
        #     },
        #     elapsed_s=elapsed_s,
        #     prompt_tokens=_usage_field(usage, "prompt_tokens"),
        #     completion_tokens=_usage_field(usage, "completion_tokens"),
        # )
        return response


class _TracingChat:
    def __init__(self, chat: Any, printer: DemoLLMTracePrinter) -> None:
        self._chat = chat
        self.completions = _TracingCompletions(chat.completions, printer)


class _TracingEmbeddings:
    def __init__(self, embeddings: Any, printer: DemoLLMTracePrinter) -> None:
        self._embeddings = embeddings
        self._printer = printer

    def create(self, *args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        inputs = kwargs.get("input")
        if model is None and args:
            model = args[0]
        if inputs is None and len(args) >= 2:
            inputs = args[1]
        normalized_inputs = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        request_payload = {
            "model": str(model or ""),
            "input_count": len(normalized_inputs),
            "input": normalized_inputs,
        }
        if "dimensions" in kwargs:
            request_payload["dimensions"] = kwargs.get("dimensions")
        if "encoding_format" in kwargs:
            request_payload["encoding_format"] = kwargs.get("encoding_format")
        # self._printer.print_embedding_request(request_payload)
        started = perf_counter()
        response = self._embeddings.create(*args, **kwargs)
        usage = getattr(response, "usage", None)
        vectors = list(getattr(response, "data", []) or [])
        response_payload = {
            "model": str(model or ""),
            "vector_count": len(vectors),
            "vector_dimensions": len(getattr(vectors[0], "embedding", []) or []) if vectors else 0,
            "data": [_serialize_embedding_item(item) for item in vectors],
            "usage": _usage_to_dict(usage),
        }
        # self._printer.print_embedding_response(response_payload, elapsed_s=perf_counter() - started)
        return response


class TracingOpenAIClient:
    def __init__(self, client: Any, printer: DemoLLMTracePrinter) -> None:
        self._client = client
        self.chat = _TracingChat(client.chat, printer)
        embeddings = getattr(client, "embeddings", None)
        if embeddings is not None:
            self.embeddings = _TracingEmbeddings(embeddings, printer)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def _usage_to_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if isinstance(usage, dict):
        return dict(usage)
    result: dict[str, Any] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if value is not None:
            result[key] = value
    return result or None
