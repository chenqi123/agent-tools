"""集成测试 - 测试完整的请求处理流程"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from openjiuwentools.plugins.infer_router.worker_manager import WorkerManager

from openjiuwentools.plugins.infer_router.api.server import app
from openjiuwentools.plugins.infer_router.schemas.agent_hints import WorkerInfo


@pytest.fixture
def client():
    """创建测试客户端"""
    return TestClient(app)


@pytest.fixture
def mock_worker_manager():
    """创建模拟的工作器管理器"""
    manager = WorkerManager()
    manager.workers = {
        "worker-1": WorkerInfo(
            worker_id="worker-1",
            model="test-model",
            url="http://localhost:8001/v1",
            available_memory=1000000,
            current_load=10,
            cached_prefixes=["Hello"],
        )
    }
    return manager


def test_health_endpoint(client):
    """测试健康检查端点"""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert "components" in data
    assert "worker_manager" in data["components"]


def test_chat_completions_without_auth(client):
    """测试聊天完成接口（无认证）"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = False

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert "choices" in data


def test_chat_completions_with_agent_hints(client):
    """测试带有Agent Hints的聊天完成请求"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = False

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "jiuwenext": {
                    "agent_hints": {
                        "priority": 10,
                        "estimated_output_tokens": 100,
                        "next_turn_prefill": True,
                    }
                },
            },
        )

        assert response.status_code == 200


def test_metrics_endpoint(client):
    """测试指标端点"""
    response = client.get("/metrics")
    assert response.status_code == 200


def test_performance_monitor_endpoint(client):
    """测试性能监控端点"""
    response = client.get("/performance/monitor/request_count")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_worker_discovery_integration(sample_worker_config_json: Path):
    """测试工作器发现集成"""
    from openjiuwentools.plugins.infer_router.discovery import ConfigDiscovery

    discovery = ConfigDiscovery(config_path=str(sample_worker_config_json))
    await discovery.start()

    workers = await discovery.discover()
    assert len(workers) == 2

    await discovery.stop()


@pytest.mark.asyncio
async def test_worker_manager_integration(sample_worker_config_json: Path):
    """测试工作器管理器集成"""
    manager = WorkerManager()

    with patch("openjiuwentools.plugins.infer_router.worker_manager.settings") as mock_settings:
        mock_settings.worker_discovery_type = "config"
        mock_settings.worker_config_path = str(sample_worker_config_json)
        mock_settings.worker_discovery_interval = 30
        mock_settings.worker_health_check_interval = 10

        await manager.start()
        await asyncio.sleep(0.1)

        assert len(manager.workers) == 2
        assert "test-worker-1" in manager.workers
        assert "test-worker-2" in manager.workers

        await manager.stop()


@pytest.mark.asyncio
async def test_full_request_flow(sample_worker_config_json: Path):
    """测试完整的请求处理流程"""
    from openjiuwentools.plugins.infer_router.preprocessor import Preprocessor
    from openjiuwentools.plugins.infer_router.router import Router
    from openjiuwentools.plugins.infer_router.scheduler import Scheduler

    manager = WorkerManager()

    with patch("openjiuwentools.plugins.infer_router.worker_manager.settings") as mock_settings:
        mock_settings.worker_discovery_type = "config"
        mock_settings.worker_config_path = str(sample_worker_config_json)
        mock_settings.worker_discovery_interval = 30
        mock_settings.worker_health_check_interval = 10

        await manager.start()
        await asyncio.sleep(0.1)

        preprocessor = Preprocessor()
        router = Router(manager)
        scheduler = Scheduler()

        request_id = "test-request-1"
        chat_request_data = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "jiuwenext": {
                "agent_hints": {
                    "priority": 10,
                    "estimated_output_tokens": 100,
                }
            },
        }

        from openjiuwentools.plugins.infer_router.schemas.agent_hints import ChatCompletionRequest

        chat_request = ChatCompletionRequest(**chat_request_data)
        agent_hints = chat_request.jiuwenext.agent_hints if chat_request.jiuwenext else None

        route_hint = preprocessor.process(chat_request, agent_hints, request_id)
        assert route_hint is not None

        worker_id = router.route(route_hint)
        assert worker_id in ["test-worker-1", "test-worker-2"]

        scheduler.schedule(route_hint, worker_id)

        await manager.stop()


@pytest.mark.asyncio
async def test_health_check_failed_workers():
    """测试健康检查失败的工作器"""
    manager = WorkerManager()
    worker = WorkerInfo(
        worker_id="worker-1",
        model="test-model",
        url="http://localhost:9999/v1",  # 不存在的端口
        available_memory=1000000,
        current_load=10,
        cached_prefixes=[],
    )
    manager.workers = {worker.worker_id: worker}

    # 模拟HTTP客户端
    with patch.object(manager, "http_client") as mock_client:
        mock_response = AsyncMock()
        mock_response.status_code = 500
        mock_client.get = AsyncMock(return_value=mock_response)

        await manager._check_all_workers_health()

    status = manager.worker_statuses.get("worker-1")
    assert status is not None
    assert status.is_healthy is False


@pytest.mark.asyncio
async def test_concurrent_requests(client):
    """测试并发请求"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = False

        # 模拟工作器管理器
        with patch(
            "openjiuwentools.plugins.infer_router.api.server.worker_manager"
        ) as mock_manager:
            mock_manager.get_healthy_workers.return_value = []

            # 发送多个并发请求
            async def send_request():
                response = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                )
                return response.status_code

            # 并发发送5个请求
            tasks = [send_request() for _ in range(5)]
            status_codes = await asyncio.gather(*tasks)

            # 所有请求都应该成功
            assert all(code == 200 for code in status_codes)
