"""测试认证模块"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from openjiuwentools.plugins.infer_router.api.server import app


@pytest.fixture
def client():
    """创建测试客户端"""
    return TestClient(app)


def test_auth_disabled(client):
    """测试认证禁用的情况"""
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


def test_auth_enabled_no_header(client):
    """测试认证启用但无头部的情况"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = True
        mock_settings.api_key = "test-key"

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        assert response.status_code == 401


def test_auth_enabled_invalid_key(client):
    """测试认证启用但无效密钥的情况"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = True
        mock_settings.api_key = "test-key"

        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer invalid-key"},
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        assert response.status_code == 401


def test_auth_enabled_valid_key(client):
    """测试认证启用且有效密钥的情况"""
    with patch("openjiuwentools.plugins.infer_router.api.server.settings") as mock_settings:
        mock_settings.enable_auth = True
        mock_settings.api_key = "test-key"

        with patch(
            "openjiuwentools.plugins.infer_router.api.server.worker_manager"
        ) as mock_manager:
            mock_manager.get_healthy_workers.return_value = []

            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test-key"},
                json={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )

            assert response.status_code == 200
