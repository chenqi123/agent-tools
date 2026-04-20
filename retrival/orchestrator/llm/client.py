from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - allows local tests without the SDK
    OpenAI = Any  # type: ignore[misc,assignment]

from config import LLM_SEED

from .early_stop import LLMEarlyStopController, LLMEarlyStopPolicy


class LLMClient:
    DEFAULT_TEMPERATURE = 0.0
    DEFAULT_TOP_P = 1.0
    DEFAULT_SEED = LLM_SEED

    def __init__(self, client: OpenAI, log_io: bool = False, logger: logging.Logger | None = None):
        self._client = client
        self._log_io = log_io
        self._logger = logger or logging.getLogger(__name__)

    def stream_complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        early_stop: LLMEarlyStopPolicy | None = None,
        *,
        max_tokens: int | None = None,
        stop_sequences: List[str] | None = None,
        extra_body_override: Dict[str, Any] | None = None,
        request_timeout: float | None = None,
    ) -> Iterator[str]:
        controller = LLMEarlyStopController(early_stop)
        stop = list(controller.stop_sequences() or [])
        for item in stop_sequences or []:
            if item and item not in stop:
                stop.append(item)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "extra_body": self._merged_extra_body(model, extra_body_override),
        }
        if self._log_io:
            self._emit_io(
                "LLM REQUEST",
                {"model": model, "messages": messages, "stream": True, "stop": list(stop or [])},
            )
        if stop:
            kwargs["stop"] = stop
        if max_tokens is not None and max_tokens > 0:
            kwargs["max_tokens"] = int(max_tokens)
        if request_timeout is not None and float(request_timeout) > 0:
            kwargs["timeout"] = float(request_timeout)
        stream = self._client.chat.completions.create(**kwargs)
        chunks: list[str] = []
        try:
            for chunk in stream:
                delta = self._extract_delta_content(chunk)
                if not delta:
                    continue
                chunks.append(delta)
                current = "".join(chunks)
                yield delta
                if controller.should_abort(current):
                    break
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        if self._log_io:
            self._emit_io("LLM RESPONSE", {"model": model, "content": "".join(chunks), "stream": True})

    def complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int | None = None,
        stop_sequences: List[str] | None = None,
        extra_body_override: Dict[str, Any] | None = None,
        n: int = 1,
        request_timeout: float | None = None,
    ) -> List[str]:
        stop = [item for item in (stop_sequences or []) if item]
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "extra_body": self._merged_extra_body(model, extra_body_override),
        }
        if stop:
            kwargs["stop"] = stop
        if max_tokens is not None and max_tokens > 0:
            kwargs["max_tokens"] = int(max_tokens)
        if n > 1:
            kwargs["n"] = int(n)
        if request_timeout is not None and float(request_timeout) > 0:
            kwargs["timeout"] = float(request_timeout)
        if self._log_io:
            self._emit_io("LLM REQUEST", {"model": model, "messages": messages, "stream": False, "n": int(max(1, n))})
        response = self._client.chat.completions.create(**kwargs)
        results = self._extract_completion_contents(response)
        if self._log_io:
            self._emit_io("LLM RESPONSE", {"model": model, "stream": False, "choices": results})
        return results

    @classmethod
    def _merged_extra_body(cls, model: str, extra_body_override: Dict[str, Any] | None) -> Dict[str, Any]:
        merged_extra: Dict[str, Any] = {
            "thinking": {"type": "disabled"},
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": float(cls.DEFAULT_TEMPERATURE),
            "top_p": float(cls.DEFAULT_TOP_P),
        }
        if cls.DEFAULT_SEED is not None:
            try:
                merged_extra["seed"] = int(cls.DEFAULT_SEED)
            except Exception:
                pass
        if not extra_body_override:
            return merged_extra
        for key, value in extra_body_override.items():
            if key == "thinking" and isinstance(value, dict) and isinstance(merged_extra.get("thinking"), dict):
                nested = dict(merged_extra["thinking"])
                nested.update(value)
                merged_extra["thinking"] = nested
                continue
            if (
                key == "chat_template_kwargs"
                and isinstance(value, dict)
                and isinstance(merged_extra.get("chat_template_kwargs"), dict)
            ):
                nested = dict(merged_extra["chat_template_kwargs"])
                nested.update(value)
                merged_extra["chat_template_kwargs"] = nested
                continue
            merged_extra[key] = value
        return merged_extra

    def _emit_io(self, title: str, payload: dict) -> None:
        text = f"\n=== {title} ===\n{payload}\n=== END {title} ===\n"
        try:
            self._logger.info(text)
        except Exception:
            pass

    @staticmethod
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

    @classmethod
    def _extract_completion_contents(cls, response: Any) -> List[str]:
        try:
            choices = list(getattr(response, "choices", []) or [])
        except Exception:
            choices = []
        outputs: List[str] = []
        for choice in choices:
            message = getattr(choice, "message", None)
            if message is None and isinstance(choice, dict):
                message = choice.get("message")
            text = cls._extract_message_content(message)
            outputs.append(text)
        if outputs:
            return outputs
        fallback = cls._extract_message_content(getattr(response, "message", None))
        return [fallback] if fallback else [""]

    @staticmethod
    def _extract_message_content(message: Any) -> str:
        if message is None:
            return ""
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
                    continue
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        return ""
