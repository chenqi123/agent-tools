"""测试性能模块"""

import time

import pytest

from openjiuwentools.plugins.infer_router.performance import (
    LRUCache,
    PerformanceMonitor,
    SlidingWindowRateLimiter,
    TokenBucketRateLimiter,
)


@pytest.fixture
def token_bucket():
    """创建令牌桶限流器实例"""
    return TokenBucketRateLimiter(rate=10, capacity=20)


@pytest.fixture
def sliding_window():
    """创建滑动窗口限流器实例"""
    return SlidingWindowRateLimiter(window_size=1, max_requests=10)


@pytest.fixture
def lru_cache():
    """创建LRU缓存实例"""
    return LRUCache(max_size=5, ttl=1.0)


@pytest.fixture
def performance_monitor():
    """创建性能监控实例"""
    return PerformanceMonitor()


def test_token_bucket_allow(token_bucket):
    """测试令牌桶允许请求"""
    # 初始状态应该有足够的令牌
    for _ in range(20):
        assert token_bucket.allow() is True

    # 超出容量应该拒绝
    assert token_bucket.allow() is False


def test_token_bucket_refill(token_bucket):
    """测试令牌桶 refill"""
    # 消耗所有令牌
    for _ in range(20):
        token_bucket.allow()

    # 等待 refill
    time.sleep(0.2)  # 等待0.2秒，应该refill 2个令牌

    assert token_bucket.allow() is True
    assert token_bucket.allow() is True
    assert token_bucket.allow() is False


def test_sliding_window_allow(sliding_window):
    """测试滑动窗口允许请求"""
    # 在时间窗口内允许10个请求
    for _ in range(10):
        assert sliding_window.allow() is True

    # 超出限制应该拒绝
    assert sliding_window.allow() is False


def test_sliding_window_reset(sliding_window):
    """测试滑动窗口重置"""
    # 消耗所有请求
    for _ in range(10):
        sliding_window.allow()

    # 等待窗口重置
    time.sleep(1.1)  # 等待1.1秒，窗口应该重置

    assert sliding_window.allow() is True


def test_lru_cache_set_get(lru_cache):
    """测试LRU缓存设置和获取"""
    # 设置缓存
    lru_cache.set("key1", "value1")
    lru_cache.set("key2", "value2")

    # 获取缓存
    assert lru_cache.get("key1") == "value1"
    assert lru_cache.get("key2") == "value2"
    assert lru_cache.get("key3") is None


def test_lru_cache_eviction(lru_cache):
    """测试LRU缓存淘汰"""
    # 设置超出容量的缓存
    for i in range(6):
        lru_cache.set(f"key{i}", f"value{i}")

    # 第一个键应该被淘汰
    assert lru_cache.get("key0") is None
    assert lru_cache.get("key1") == "value1"


def test_lru_cache_ttl(lru_cache):
    """测试LRU缓存TTL"""
    lru_cache.set("key1", "value1")
    assert lru_cache.get("key1") == "value1"

    # 等待TTL过期
    time.sleep(1.1)
    assert lru_cache.get("key1") is None


def test_performance_monitor_record(performance_monitor):
    """测试性能监控记录"""
    # 记录请求
    performance_monitor.record_request("/test", "GET", 200)

    # 记录请求时长
    start_time = time.time()
    time.sleep(0.1)
    duration = time.time() - start_time
    performance_monitor.record_request_duration("/test", "GET", duration)

    # 获取统计信息
    stats = performance_monitor.get_stats("request_count", 60)
    assert stats is not None


def test_performance_monitor_reset(performance_monitor):
    """测试性能监控重置"""
    # 记录请求
    performance_monitor.record_request("/test", "GET", 200)

    # 重置
    performance_monitor.reset()

    # 统计信息应该为空
    stats = performance_monitor.get_stats("request_count", 60)
    assert stats == {}
