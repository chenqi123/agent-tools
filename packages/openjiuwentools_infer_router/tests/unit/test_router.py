"""测试路由模块"""

from unittest.mock import Mock

import pytest
from openjiuwentools.plugins.infer_router.router import Router

from openjiuwentools.plugins.infer_router.schemas.agent_hints import RouteHint, WorkerInfo


@pytest.fixture
def router():
    """创建路由实例"""
    worker_manager = Mock()
    return Router(worker_manager)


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
            cached_prefixes=["Hello", "Hi"],
        ),
        WorkerInfo(
            worker_id="worker-2",
            model="test-model",
            url="http://localhost:8002/v1",
            available_memory=800000,
            current_load=5,
            cached_prefixes=["Hello", "Hey"],
        ),
    ]


@pytest.fixture
def route_hint():
    """创建路由提示"""
    return RouteHint(
        request_id="test-1",
        model="test-model",
        prompt="Hello world",
        estimated_tokens=100,
        priority=5,
        prefixes=["Hello"],
    )


@pytest.mark.asyncio
async def test_router_route_with_cache_match(router, sample_workers, route_hint):
    """测试带缓存匹配的路由"""
    router.worker_manager.get_healthy_workers.return_value = sample_workers

    worker_id = router.route(route_hint)

    assert worker_id in ["worker-1", "worker-2"]
    router.worker_manager.get_healthy_workers.assert_called_with("test-model")


@pytest.mark.asyncio
async def test_router_route_no_workers(router, route_hint):
    """测试无可用工作器的情况"""
    router.worker_manager.get_healthy_workers.return_value = []

    worker_id = router.route(route_hint)

    assert worker_id is None


@pytest.mark.asyncio
async def test_router_route_no_cache_match(router, sample_workers):
    """测试无缓存匹配的路由"""
    route_hint = RouteHint(
        request_id="test-1",
        model="test-model",
        prompt="Goodbye world",
        estimated_tokens=100,
        priority=5,
        prefixes=["Goodbye"],
    )
    router.worker_manager.get_healthy_workers.return_value = sample_workers

    worker_id = router.route(route_hint)

    assert worker_id in ["worker-1", "worker-2"]


@pytest.mark.asyncio
async def test_router_route_with_priority(router, sample_workers):
    """测试带优先级的路由"""
    route_hint = RouteHint(
        request_id="test-1",
        model="test-model",
        prompt="Hello world",
        estimated_tokens=100,
        priority=10,  # 高优先级
        prefixes=["Hello"],
    )
    router.worker_manager.get_healthy_workers.return_value = sample_workers

    worker_id = router.route(route_hint)

    assert worker_id in ["worker-1", "worker-2"]


@pytest.mark.asyncio
async def test_router_route_single_worker(router):
    """测试单个工作器的情况"""
    worker = WorkerInfo(
        worker_id="worker-1",
        model="test-model",
        url="http://localhost:8001/v1",
        available_memory=1000000,
        current_load=10,
        cached_prefixes=[],
    )
    route_hint = RouteHint(
        request_id="test-1",
        model="test-model",
        prompt="Hello world",
        estimated_tokens=100,
        priority=5,
        prefixes=[],
    )
    router.worker_manager.get_healthy_workers.return_value = [worker]

    worker_id = router.route(route_hint)

    assert worker_id == "worker-1"
