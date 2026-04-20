from __future__ import annotations

from types import SimpleNamespace
import unittest

from orchestrator.llm.client import LLMClient


class _FakeStreamClient:
    def __init__(self) -> None:
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=self._create,
            )
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)

        class _Stream:
            def __iter__(self_inner):
                chunk = SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))]
                )
                yield chunk

            def close(self_inner):
                return None

        return _Stream()


class LLMClientQwen3Tests(unittest.TestCase):
    def test_default_extra_body_disables_thinking_for_all_models(self) -> None:
        payload = LLMClient._merged_extra_body("doubao-seed-2-0-mini-260215", None)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})

    def test_qwen3_adds_chat_template_disable_thinking_flag(self) -> None:
        payload = LLMClient._merged_extra_body("Qwen3-1.7B", None)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})

    def test_qwen3_override_merges_chat_template_kwargs(self) -> None:
        payload = LLMClient._merged_extra_body(
            "qwen3-32b",
            {
                "chat_template_kwargs": {"foo": "bar"},
                "thinking": {"type": "disabled", "reasoning_budget": 0},
            },
        )
        self.assertEqual(payload["chat_template_kwargs"]["enable_thinking"], False)
        self.assertEqual(payload["chat_template_kwargs"]["foo"], "bar")
        self.assertEqual(payload["thinking"]["reasoning_budget"], 0)

    def test_stream_complete_works_when_log_io_disabled(self) -> None:
        client = _FakeStreamClient()
        llm = LLMClient(client, log_io=False)

        outputs = list(
            llm.stream_complete(
                model="Qwen3-1.7B",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=8,
            )
        )

        self.assertEqual(outputs, ["hello"])
        self.assertEqual(client.calls[0]["max_tokens"], 8)
        self.assertTrue(client.calls[0]["stream"])


if __name__ == "__main__":
    unittest.main()
