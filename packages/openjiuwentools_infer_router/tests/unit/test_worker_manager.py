"""测试工作器管理器"""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from openjiuwentools.plugins.infer_router.worker_manager import WorkerManager, WorkerStatus

from openjiuwentools.plugins.infer_router.schemas.agent_hints import WorkerInfo


@pytest.fixture
def worker_manager():
    """创建工作器管理器实例"""
    return WorkerManager()


@pytest.fixture
def sample_workers():
    """创建示例工作器列表"""
    return [
        WorkerInfo(
            worker_id="worker-1",
            model="test-model",
            url="http://localhost:8001/v1",
            available_memory=1000000,
            current_load=10,
            cached_prefixes=["prefix-1"],
        ),
        WorkerInfo(
            worker_id="worker-2",
            model="test-model",
            url="http://localhost:8002/v1",
            available_memory=800000,
            current_load=5,
            cached_prefixes=["prefix-2"],
        ),
    ]


@pytest.mark.asyncio
async def test_worker_manager_start_stop(worker_manager: WorkerManager):
    """测试工作器管理器启动和停止"""
    with patch.object(worker_manager, "_create_discovery") as mock_create:
        mock_discovery = AsyncMock()
        mock_discovery.discover = AsyncMock(return_value=[])
        mock_create.return_value = mock_discovery

        await worker_manager.start()
        assert worker_manager.discovery_task is not None
        assert worker_manager.health_check_task is not None

        await worker_manager.stop()
        # 任务被取消后会进入 cancelling 状态
        assert worker_manager.discovery_task.cancelling() or worker_manager.discovery_task.done()
        assert (
            worker_manager.health_check_task.cancelling() or worker_manager.health_check_task.done()
        )


@pytest.mark.asyncio
async def test_worker_manager_discover_workers(
    worker_manager: WorkerManager, sample_workers: list[WorkerInfo], sample_worker_config_json: Path
):
    """测试工作器发现"""
    with patch.object(worker_manager, "_create_discovery") as mock_create:
        mock_discovery = AsyncMock()
        mock_discovery.discover = AsyncMock(return_value=sample_workers)
        mock_create.return_value = mock_discovery

        worker_manager.discovery = mock_discovery
        await worker_manager._discover_workers()

        assert len(worker_manager.workers) == 2
        assert "worker-1" in worker_manager.workers
        assert "worker-2" in worker_manager.workers
        assert len(worker_manager.worker_statuses) == 2


@pytest.mark.asyncio
async def test_worker_manager_remove_workers(
    worker_manager: WorkerManager, sample_workers: list[WorkerInfo]
):
    """测试移除不再存在的工作器"""
    worker_manager.workers = {w.worker_id: w for w in sample_workers}
    worker_manager.worker_statuses = {
        w.worker_id: WorkerStatus(
            worker_id=w.worker_id, last_health_check=0, is_healthy=True, response_time=0
        )
        for w in sample_workers
    }

    with patch.object(worker_manager, "_create_discovery") as mock_create:
        mock_discovery = AsyncMock()
        mock_discovery.discover = AsyncMock(return_value=[sample_workers[0]])
        mock_create.return_value = mock_discovery

        worker_manager.discovery = mock_discovery
        await worker_manager._discover_workers()

        assert len(worker_manager.workers) == 1
        assert "worker-1" in worker_manager.workers
        assert "worker-2" not in worker_manager.workers


@pytest.mark.asyncio
async def test_worker_manager_health_check(
    worker_manager: WorkerManager, sample_workers: list[WorkerInfo]
):
    """测试健康检查"""
    worker_manager.workers = {w.worker_id: w for w in sample_workers}

    # Mock HTTP 客户端
    with patch.object(worker_manager, "http_client") as mock_client:
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_client.get = AsyncMock(return_value=mock_response)

        await worker_manager._check_all_workers_health()

    for worker_id in worker_manager.workers:
        assert worker_id in worker_manager.worker_statuses
        status = worker_manager.worker_statuses[worker_id]
        assert isinstance(status, WorkerStatus)
        assert status.is_healthy is True


def test_worker_manager_get_healthy_workers(
    worker_manager: WorkerManager, sample_workers: list[WorkerInfo]
):
    """测试获取健康工作器"""
    worker_manager.workers = {w.worker_id: w for w in sample_workers}
    worker_manager.worker_statuses = {
        w.worker_id: WorkerStatus(
            worker_id=w.worker_id, last_health_check=0, is_healthy=True, response_time=0
        )
        for w in sample_workers
    }

    healthy_workers = worker_manager.get_healthy_workers("test-model")
    assert len(healthy_workers) == 2

    healthy_workers = worker_manager.get_healthy_workers("other-model")
    assert len(healthy_workers) == 0


def test_worker_manager_get_worker(worker_manager: WorkerManager, sample_workers: list[WorkerInfo]):
    """测试获取单个工作器"""
    worker_manager.workers = {w.worker_id: w for w in sample_workers}

    worker = worker_manager.get_worker("worker-1")
    assert worker is not None
    assert worker.worker_id == "worker-1"

    worker = worker_manager.get_worker("nonexistent")
    assert worker is None


def test_worker_manager_get_all_workers(
    worker_manager: WorkerManager, sample_workers: list[WorkerInfo]
):
    """测试获取所有工作器"""
    worker_manager.workers = {w.worker_id: w for w in sample_workers}

    all_workers = worker_manager.get_all_workers()
    assert len(all_workers) == 2
    assert "worker-1" in all_workers
    assert "worker-2" in all_workers


def test_worker_manager_create_discovery_config():
    """测试创建配置文件发现器"""
    from openjiuwentools.plugins.infer_router.discovery import ConfigDiscovery

    with patch("openjiuwentools.plugins.infer_router.worker_manager.settings") as mock_settings:
        mock_settings.worker_discovery_type = "config"
        mock_settings.worker_config_path = "workers.json"

        manager = WorkerManager()
        discovery = manager._create_discovery()

        assert isinstance(discovery, ConfigDiscovery)


def test_worker_manager_create_discovery_etcd():
    """测试创建etcd发现器"""
    from openjiuwentools.plugins.infer_router.discovery import EtcdDiscovery

    with patch("openjiuwentools.plugins.infer_router.worker_manager.settings") as mock_settings:
        mock_settings.worker_discovery_type = "etcd"
        mock_settings.etcd_hosts = ["localhost"]
        mock_settings.etcd_port = 2379
        mock_settings.etcd_prefix = "/test/workers"
        mock_settings.etcd_user = None
        mock_settings.etcd_password = None

        manager = WorkerManager()
        discovery = manager._create_discovery()

        assert isinstance(discovery, EtcdDiscovery)
