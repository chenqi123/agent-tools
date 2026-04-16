"""测试调度模块"""

from unittest.mock import Mock

import pytest
from openjiuwentools.plugins.infer_router.scheduler import Scheduler

from openjiuwentools.plugins.infer_router.schemas.agent_hints import RouteHint


@pytest.fixture
def scheduler():
    """创建调度器实例"""
    mock_kv_cache_manager = Mock()
    return Scheduler(mock_kv_cache_manager)


@pytest.fixture
def route_hint():
    """创建路由提示"""
    return RouteHint(
        request_id="test-1",
        model="test-model",
        prompt="Hello world",
        estimated_tokens=100,
        estimated_output_tokens=100,
        priority=5,
        prefixes=["Hello"],
        next_turn_prefill=False,
    )


def test_scheduler_schedule(scheduler, route_hint):
    """测试任务调度"""
    worker_id = "worker-1"

    # 执行调度
    scheduler.schedule(route_hint, worker_id)

    # 验证任务是否被调度（这里主要测试方法不抛出异常）
    assert True


@pytest.mark.parametrize("priority", [1, 5, 10])
def test_scheduler_schedule_with_different_priorities(scheduler, route_hint, priority):
    """测试不同优先级的任务调度"""
    route_hint.priority = priority
    worker_id = "worker-1"

    scheduler.schedule(route_hint, worker_id)

    assert True


def test_scheduler_schedule_with_empty_worker_id(scheduler, route_hint):
    """测试空工作器ID的情况"""
    worker_id = ""

    scheduler.schedule(route_hint, worker_id)

    assert True


def test_scheduler_schedule_with_none_worker_id(scheduler, route_hint):
    """测试None工作器ID的情况"""
    worker_id = None

    scheduler.schedule(route_hint, worker_id)

    assert True
