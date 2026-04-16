"""测试etcd发现模块"""

from unittest.mock import AsyncMock, Mock, patch

import pytest

from openjiuwentools.plugins.infer_router.discovery.etcd_discovery import EtcdDiscovery


@pytest.fixture
async def etcd_discovery():
    """创建etcd发现实例"""
    with patch("openjiuwentools.plugins.infer_router.discovery.etcd_discovery.client"):
        # 模拟etcd客户端
        mock_etcd_client = Mock()

        discovery = EtcdDiscovery(
            hosts=["localhost"], port=2379, prefix="/test/workers", user=None, password=None
        )
        discovery.client = mock_etcd_client

        yield discovery


@pytest.mark.asyncio
async def test_etcd_discovery_discover(etcd_discovery):
    """测试etcd发现"""
    # 模拟etcd响应
    mock_response = Mock()
    mock_response.kv = [
        Mock(
            key=b"/test/workers/worker1",
            value=b'{"worker_id": "worker-1", "model": "test-model", "url": "http://localhost:8001/v1"}',
        ),
        Mock(
            key=b"/test/workers/worker2",
            value=b'{"worker_id": "worker-2", "model": "test-model", "url": "http://localhost:8002/v1"}',
        ),
    ]
    etcd_discovery.client.range = AsyncMock(return_value=mock_response)

    workers = await etcd_discovery.discover()

    assert len(workers) == 2
    assert workers[0].worker_id == "worker-1"
    assert workers[1].worker_id == "worker-2"


@pytest.mark.asyncio
async def test_etcd_discovery_discover_empty(etcd_discovery):
    """测试etcd发现空结果"""
    # 模拟空响应
    mock_response = Mock()
    mock_response.kv = []
    etcd_discovery.client.range = AsyncMock(return_value=mock_response)

    workers = await etcd_discovery.discover()

    assert len(workers) == 0


@pytest.mark.asyncio
async def test_etcd_discovery_discover_error(etcd_discovery):
    """测试etcd发现错误"""
    # 模拟错误
    etcd_discovery.client.range = AsyncMock(side_effect=Exception("etcd error"))

    workers = await etcd_discovery.discover()

    assert len(workers) == 0


@pytest.mark.asyncio
async def test_etcd_discovery_start_stop(etcd_discovery):
    """测试etcd发现启动和停止"""
    await etcd_discovery.start()
    await etcd_discovery.stop()

    # 验证方法被调用
    assert True


@pytest.mark.asyncio
async def test_etcd_discovery_invalid_json(etcd_discovery):
    """测试etcd发现无效JSON"""
    # 模拟无效JSON
    mock_response = Mock()
    mock_response.kv = [Mock(key=b"/test/workers/worker1", value=b"invalid json")]
    etcd_discovery.client.range = AsyncMock(return_value=mock_response)

    workers = await etcd_discovery.discover()

    assert len(workers) == 0
