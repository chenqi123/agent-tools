"""测试API模块"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from openjiuwentools.plugins.infer_router.api.server import app


@pytest.fixture
def client():
    """创建测试客户端"""
    return TestClient(app)


def test_health_endpoint(client):
    """测试健康检查端点"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "components" in data


def test_metrics_endpoint(client):
    """测试指标端点"""
    response = client.get("/metrics")
    assert response.status_code == 200


def test_chat_completions_endpoint(client):
    """测试聊天完成端点"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = False

        with patch(
            "openjiuwentools.plugins.infer_router.api.server.worker_manager"
        ) as mock_manager:
            mock_manager.get_healthy_workers.return_value = []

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
    """测试带Agent Hints的聊天完成请求"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = False

        with patch(
            "openjiuwentools.plugins.infer_router.api.server.worker_manager"
        ) as mock_manager:
            mock_manager.get_healthy_workers.return_value = []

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


def test_chat_completions_invalid_request(client):
    """测试无效的聊天完成请求"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = False

        response = client.post(
            "/v1/chat/completions",
            json={
                # 缺少model字段
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        assert response.status_code == 422


def test_performance_monitor_endpoint(client):
    """测试性能监控端点"""
    response = client.get("/performance/monitor/request_count")
    assert response.status_code == 200
    data = response.json()
    assert "metric_name" in data
    assert "stats" in data
