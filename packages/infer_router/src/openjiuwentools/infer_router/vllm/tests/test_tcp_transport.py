import asyncio
import json
import struct
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

# 将 vllm/ 目录加入 sys.path，使 transport 等模块可导入
_VLLM_DIR = str(Path(__file__).resolve().parent.parent)
if _VLLM_DIR not in sys.path:
    sys.path.append(_VLLM_DIR)

# Mock 掉 vllm 库子模块（本地未安装，项目自身 vllm/ 包保持不动）
_mock_vllm_sub = MagicMock()
for mod_name in [
    "vllm.config", "vllm.v1", "vllm.v1.metrics",
    "vllm.v1.metrics.loggers", "vllm.v1.metrics.stats",
    "vllm.sampling_params", "vllm.distributed", "vllm.distributed.kv_events",
    "vllm.engine", "vllm.engine.arg_utils", "vllm.v1.engine",
    "vllm.v1.engine.async_llm",
]:
    sys.modules[mod_name] = _mock_vllm_sub

# 现在可以安全导入 transport
from transport import _tcp_client_handler, _tcp_pack_message

_HEADER_SIZE = 4


def pack_message(obj: dict) -> bytes:
    payload = json.dumps(obj).encode("utf-8")
    return struct.pack("!I", len(payload)) + payload


def unpack_message(data: bytes) -> dict:
    length = struct.unpack("!I", data[:_HEADER_SIZE])[0]
    return json.loads(data[_HEADER_SIZE:_HEADER_SIZE + length])


MOCK_RESPONSE = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "model": "test-model",
    "choices": [{
        "index": 0,
        "message": {"role": "assistant", "content": "mock reply"},
        "finish_reason": "stop",
    }],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}


# ---------------------------------------------------------------------------
# Unit tests: message framing
# ---------------------------------------------------------------------------

class TestMessageFraming:
    @staticmethod
    def test_pack_unpack_roundtrip():
        original = {"model": "test", "messages": [{"role": "user", "content": "hi"}]}
        packed = _tcp_pack_message(original)
        assert len(packed) > _HEADER_SIZE
        assert unpack_message(packed) == original

    @staticmethod
    def test_pack_empty_dict():
        packed = _tcp_pack_message({})
        assert unpack_message(packed) == {}

    @staticmethod
    def test_pack_unicode():
        original = {"content": "你好世界"}
        packed = _tcp_pack_message(original)
        assert unpack_message(packed) == original

    @staticmethod
    def test_header_is_4_bytes_big_endian():
        obj = {"a": 1}
        packed = _tcp_pack_message(obj)
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        expected_header = struct.pack("!I", len(body))
        assert packed[:4] == expected_header
        assert packed[4:] == body


# ---------------------------------------------------------------------------
# Fixture: TCP server with mocked inference
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def setup_tcp_server():
    """启动真实 TCP server，mock 掉 do_chat_completion，返回端口号。"""
    engine = AsyncMock()
    model_name = "test-model"

    async def mock_completion(eng, body, name):
        resp = MOCK_RESPONSE.copy()
        resp["model"] = name
        return resp

    with patch("transport.do_chat_completion", side_effect=mock_completion):
        server = await asyncio.start_server(
            lambda r, w: _tcp_client_handler(r, w, engine, model_name),
            host="127.0.0.1",
            port=0,
        )
        port = server.sockets[0].getsockname()[1]
        yield port
        server.close()
        await server.wait_closed()


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tcp_single_request(setup_tcp_server):
    reader, writer = await asyncio.open_connection("127.0.0.1", setup_tcp_server)

    writer.write(pack_message({"messages": [{"role": "user", "content": "hello"}]}))
    await writer.drain()

    header = await reader.readexactly(_HEADER_SIZE)
    length = struct.unpack("!I", header)[0]
    response = json.loads(await reader.readexactly(length))

    assert response["object"] == "chat.completion"
    assert response["model"] == "test-model"
    assert response["choices"][0]["message"]["content"] == "mock reply"
    assert response["choices"][0]["finish_reason"] == "stop"
    assert response["usage"]["total_tokens"] == 7

    writer.close()
    await writer.wait_closed()


@pytest.mark.asyncio
async def test_tcp_multiple_requests_same_connection(setup_tcp_server):
    reader, writer = await asyncio.open_connection("127.0.0.1", setup_tcp_server)

    for i in range(3):
        writer.write(pack_message({"messages": [{"role": "user", "content": f"msg {i}"}]}))
        await writer.drain()

        header = await reader.readexactly(_HEADER_SIZE)
        length = struct.unpack("!I", header)[0]
        response = json.loads(await reader.readexactly(length))
        assert response["object"] == "chat.completion"

    writer.close()
    await writer.wait_closed()


@pytest.mark.asyncio
async def test_tcp_client_disconnect_graceful(setup_tcp_server):
    reader, writer = await asyncio.open_connection("127.0.0.1", setup_tcp_server)

    writer.write(pack_message({"messages": [{"role": "user", "content": "bye"}]}))
    await writer.drain()

    header = await reader.readexactly(_HEADER_SIZE)
    length = struct.unpack("!I", header)[0]
    await reader.readexactly(length)

    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_tcp_concurrent_clients(setup_tcp_server):
    async def single_client(port, cid):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(pack_message({"messages": [{"role": "user", "content": f"c{cid}"}]}))
        await writer.drain()

        header = await reader.readexactly(_HEADER_SIZE)
        length = struct.unpack("!I", header)[0]
        response = json.loads(await reader.readexactly(length))
        assert response["object"] == "chat.completion"

        writer.close()
        await writer.wait_closed()
        return response

    results = await asyncio.gather(*[single_client(setup_tcp_server, i) for i in range(5)])
    assert len(results) == 5
    assert all(r["model"] == "test-model" for r in results)
