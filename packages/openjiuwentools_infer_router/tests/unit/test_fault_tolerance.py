"""测试容错模块"""

import asyncio

import pytest

from openjiuwentools.plugins.infer_router.fault_tolerance import (
    Bulkhead,
    CircuitBreaker,
    RetryWithJitter,
)


@pytest.fixture
def retry_with_jitter():
    """创建带抖动的重试实例"""
    return RetryWithJitter(max_retries=3, base_delay=0.1, max_delay=1.0)


@pytest.fixture
def circuit_breaker():
    """创建熔断器实例"""
    return CircuitBreaker(failure_threshold=3, recovery_timeout=5.0, reset_timeout=10.0)


@pytest.fixture
def bulkhead():
    """创建舱壁实例"""
    return Bulkhead(max_concurrency=5)


@pytest.mark.asyncio
async def test_retry_with_jitter_success(retry_with_jitter):
    """测试成功的重试"""
    call_count = 0

    async def mock_func():
        nonlocal call_count
        call_count += 1
        return "success"

    result = await retry_with_jitter.execute(mock_func)

    assert result == "success"
    assert call_count == 1


@pytest.mark.asyncio
async def test_retry_with_jitter_failure(retry_with_jitter):
    """测试失败的重试"""
    call_count = 0

    async def mock_func():
        nonlocal call_count
        call_count += 1
        raise Exception("test error")

    with pytest.raises(Exception, match="test error"):
        await retry_with_jitter.execute(mock_func)

    assert call_count == 3  # 应该重试3次


@pytest.mark.asyncio
async def test_circuit_breaker_closed(circuit_breaker):
    """测试熔断器关闭状态"""

    async def mock_func():
        return "success"

    result = await circuit_breaker.execute(mock_func)

    assert result == "success"
    assert circuit_breaker.state == "CLOSED"


@pytest.mark.asyncio
async def test_circuit_breaker_open(circuit_breaker):
    """测试熔断器打开状态"""

    async def mock_func():
        raise Exception("test error")

    # 触发多次失败，使熔断器打开
    for _ in range(3):
        with pytest.raises(Exception, match="test error"):
            await circuit_breaker.execute(mock_func)

    # 熔断器应该打开
    assert circuit_breaker.state == "OPEN"

    # 再次调用应该直接失败
    with pytest.raises(Exception, match="Circuit breaker is OPEN"):
        await circuit_breaker.execute(mock_func)


@pytest.mark.asyncio
async def test_bulkhead_success(bulkhead):
    """测试舱壁成功执行"""

    async def mock_func():
        await asyncio.sleep(0.1)
        return "success"

    result = await bulkhead.execute(mock_func)

    assert result == "success"


@pytest.mark.asyncio
async def test_bulkhead_concurrency(bulkhead):
    """测试舱壁并发控制"""
    in_progress = 0
    max_in_progress = 0
    lock = asyncio.Lock()

    async def mock_func():
        nonlocal in_progress, max_in_progress
        async with lock:
            in_progress += 1
            if in_progress > max_in_progress:
                max_in_progress = in_progress

        await asyncio.sleep(0.2)

        async with lock:
            in_progress -= 1

        return "success"

    # 并发执行6个任务，应该最多只有5个同时进行
    tasks = [bulkhead.execute(mock_func) for _ in range(6)]
    results = await asyncio.gather(*tasks)

    assert all(result == "success" for result in results)
    assert max_in_progress <= 5


@pytest.mark.asyncio
async def test_bulkhead_timeout(bulkhead):
    """测试舱壁超时"""

    async def mock_func():
        await asyncio.sleep(1.0)  # 超过默认超时时间
        return "success"

    # 修改舱壁超时时间为0.5秒
    bulkhead.timeout = 0.5

    with pytest.raises(Exception, match="Bulkhead timeout"):
        await bulkhead.execute(mock_func)
