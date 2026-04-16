import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger


@dataclass
class RateLimiterStats:
    """限流器统计信息"""

    total_requests: int = 0
    allowed_requests: int = 0
    rejected_requests: int = 0
    current_rate: float = 0.0


class TokenBucket:
    """令牌桶限流器"""

    def __init__(self, rate: int, burst: int):
        """初始化令牌桶

        Args:
            rate: 令牌生成速率（每秒）
            burst: 桶容量（突发限制）

        """
        self.rate = rate
        self.burst = burst
        self.tokens = float(burst)
        self.last_update = time.time()
        self.lock = asyncio.Lock()
        self.stats = RateLimiterStats()

    async def acquire(self, tokens: int = 1) -> bool:
        """获取令牌

        Args:
            tokens: 需要的令牌数量

        Returns:
            是否获取成功

        """
        async with self.lock:
            now = time.time()
            elapsed = now - self.last_update
            self.last_update = now

            # 添加新令牌
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate)

            self.stats.total_requests += 1

            if self.tokens >= tokens:
                self.tokens -= tokens
                self.stats.allowed_requests += 1
                self.stats.current_rate = self.rate * (
                    self.stats.allowed_requests / max(1, self.stats.total_requests)
                )
                return True
            else:
                self.stats.rejected_requests += 1
                logger.warning(f"Rate limit exceeded. Tokens: {self.tokens:.2f}/{self.burst}")
                return False

    def get_stats(self) -> RateLimiterStats:
        """获取统计信息

        Returns:
            限流器统计信息

        """
        return self.stats


class SlidingWindowRateLimiter:
    """滑动窗口限流器"""

    def __init__(self, rate: int, window_size: int = 1):
        """初始化滑动窗口限流器

        Args:
            rate: 窗口内允许的最大请求数
            window_size: 窗口大小（秒）

        """
        self.rate = rate
        self.window_size = window_size
        self.requests: OrderedDict[float, int] = OrderedDict()
        self.lock = asyncio.Lock()
        self.stats = RateLimiterStats()

    async def acquire(self) -> bool:
        """获取请求许可

        Returns:
            是否获取成功

        """
        async with self.lock:
            now = time.time()
            window_start = now - self.window_size

            # 清理过期请求
            while self.requests and next(iter(self.requests)) < window_start:
                self.requests.popitem(last=False)

            current_count = sum(self.requests.values())
            self.stats.total_requests += 1

            if current_count < self.rate:
                self.requests[now] = self.requests.get(now, 0) + 1
                self.stats.allowed_requests += 1
                self.stats.current_rate = len(self.requests) / self.window_size
                return True
            else:
                self.stats.rejected_requests += 1
                logger.warning(f"Rate limit exceeded. Current: {current_count}/{self.rate}")
                return False

    def get_stats(self) -> RateLimiterStats:
        """获取统计信息

        Returns:
            限流器统计信息

        """
        return self.stats


@dataclass
class CacheEntry:
    """缓存条目"""

    data: Any
    created_at: float
    ttl: int
    hits: int = 0
    size: int = 0


class LRUCache:
    """LRU缓存实现"""

    def __init__(self, max_size: int, ttl: int):
        """初始化LRU缓存

        Args:
            max_size: 最大缓存条目数
            ttl: 缓存TTL（秒）

        """
        self.max_size = max_size
        self.ttl = ttl
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _generate_key(self, *args, **kwargs) -> str:
        """生成缓存键

        Args:
            args: 位置参数
            kwargs: 关键字参数

        Returns:
            缓存键

        """
        key_data = {"args": args, "kwargs": kwargs}
        key_str = json.dumps(key_data, sort_keys=True, default=str)
        return hashlib.sha256(key_str.encode()).hexdigest()

    async def get(self, key: str) -> Any | None:
        """获取缓存值

        Args:
            key: 缓存键

        Returns:
            缓存值，如果不存在或已过期则返回None

        """
        async with self.lock:
            if key not in self.cache:
                self.misses += 1
                return None

            entry = self.cache[key]

            # 检查是否过期
            if time.time() - entry.created_at > entry.ttl:
                del self.cache[key]
                self.evictions += 1
                self.misses += 1
                return None

            # 更新LRU顺序
            self.cache.move_to_end(key)
            entry.hits += 1
            self.hits += 1

            return entry.data

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """设置缓存值

        Args:
            key: 缓存键
            value: 缓存值
            ttl: 缓存TTL，如果为None则使用默认TTL

        """
        async with self.lock:
            # 如果缓存已满，删除最旧的条目
            while len(self.cache) >= self.max_size:
                oldest_key = next(iter(self.cache))
                del self.cache[oldest_key]
                self.evictions += 1

            # 创建缓存条目
            entry = CacheEntry(
                data=value,
                created_at=time.time(),
                ttl=ttl or self.ttl,
                size=len(json.dumps(value, default=str)),
            )

            # 如果键已存在，先删除
            if key in self.cache:
                del self.cache[key]

            self.cache[key] = entry

    async def delete(self, key: str) -> bool:
        """删除缓存值

        Args:
            key: 缓存键

        Returns:
            是否删除成功

        """
        async with self.lock:
            if key in self.cache:
                del self.cache[key]
                return True
            return False

    async def clear(self) -> None:
        """清空缓存"""
        async with self.lock:
            self.cache.clear()
            self.hits = 0
            self.misses = 0
            self.evictions = 0

    def get_stats(self) -> dict[str, Any]:
        """获取缓存统计信息

        Returns:
            缓存统计信息

        """
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0

        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": hit_rate,
            "total_size_bytes": sum(entry.size for entry in self.cache.values()),
        }


class PerformanceMonitor:
    """性能监控器"""

    def __init__(self):
        """初始化性能监控器"""
        self.metrics: dict[str, list] = {}
        self.lock = asyncio.Lock()

    async def record(self, metric_name: str, value: float, timestamp: float | None = None) -> None:
        """记录性能指标

        Args:
            metric_name: 指标名称
            value: 指标值
            timestamp: 时间戳，如果为None则使用当前时间

        """
        async with self.lock:
            if metric_name not in self.metrics:
                self.metrics[metric_name] = []

            self.metrics[metric_name].append(
                {
                    "value": value,
                    "timestamp": timestamp or time.time(),
                }
            )

            # 只保留最近1000个数据点
            if len(self.metrics[metric_name]) > 1000:
                self.metrics[metric_name] = self.metrics[metric_name][-1000:]

    async def get_stats(self, metric_name: str, window_seconds: int = 60) -> dict[str, float]:
        """获取指标统计信息

        Args:
            metric_name: 指标名称
            window_seconds: 时间窗口（秒）

        Returns:
            统计信息字典

        """
        async with self.lock:
            if metric_name not in self.metrics:
                return {"count": 0, "mean": 0, "min": 0, "max": 0, "p50": 0, "p95": 0, "p99": 0}

            now = time.time()
            window_start = now - window_seconds

            # 过滤时间窗口内的数据
            values = [
                point["value"]
                for point in self.metrics[metric_name]
                if point["timestamp"] >= window_start
            ]

            if not values:
                return {"count": 0, "mean": 0, "min": 0, "max": 0, "p50": 0, "p95": 0, "p99": 0}

            values.sort()

            return {
                "count": len(values),
                "mean": sum(values) / len(values),
                "min": values[0],
                "max": values[-1],
                "p50": values[int(len(values) * 0.5)],
                "p95": values[int(len(values) * 0.95)],
                "p99": values[int(len(values) * 0.99)],
            }

    async def clear(self, metric_name: str | None = None) -> None:
        """清空指标数据

        Args:
            metric_name: 指标名称，如果为None则清空所有指标

        """
        async with self.lock:
            if metric_name:
                if metric_name in self.metrics:
                    del self.metrics[metric_name]
            else:
                self.metrics.clear()


class PerformanceOptimizer:
    """性能优化器，整合所有性能优化组件"""

    def __init__(
        self,
        rate_limit: int = 1000,
        burst_limit: int = 100,
        cache_max_size: int = 1000,
        cache_ttl: int = 300,
    ):
        """初始化性能优化器

        Args:
            rate_limit: 请求速率限制
            burst_limit: 突发限制
            cache_max_size: 缓存最大条目数
            cache_ttl: 缓存TTL

        """
        self.rate_limiter = TokenBucket(rate=rate_limit, burst=burst_limit)
        self.cache = LRUCache(max_size=cache_max_size, ttl=cache_ttl)
        self.monitor = PerformanceMonitor()

    async def with_rate_limit(self, func: Callable[..., Any], *args, **kwargs) -> Any:
        """带限流的函数执行

        Args:
            func: 要执行的函数
            args: 函数参数
            kwargs: 函数关键字参数

        Returns:
            函数执行结果

        Raises:
            Exception: 限流拒绝或函数执行失败

        """
        if not await self.rate_limiter.acquire():
            raise Exception("Rate limit exceeded")

        start_time = time.time()
        try:
            result = await func(*args, **kwargs)
            duration = time.time() - start_time
            await self.monitor.record(f"{func.__name__}_duration", duration)
            return result
        except Exception:
            duration = time.time() - start_time
            await self.monitor.record(f"{func.__name__}_error_duration", duration)
            raise

    async def with_cache(
        self, func: Callable[..., Any], *args, use_cache: bool = True, **kwargs
    ) -> Any:
        """带缓存的函数执行

        Args:
            func: 要执行的函数
            args: 函数参数
            use_cache: 是否使用缓存
            kwargs: 函数关键字参数

        Returns:
            函数执行结果

        """
        if not use_cache:
            return await func(*args, **kwargs)

        cache_key = self.cache._generate_key(func.__name__, *args, **kwargs)

        # 尝试从缓存获取
        cached_result = await self.cache.get(cache_key)
        if cached_result is not None:
            logger.debug(f"Cache hit for {func.__name__}")
            return cached_result

        # 执行函数并缓存结果
        result = await func(*args, **kwargs)
        await self.cache.set(cache_key, result)

        return result

    async def with_optimization(
        self, func: Callable[..., Any], *args, use_cache: bool = True, **kwargs
    ) -> Any:
        """带所有优化的函数执行

        Args:
            func: 要执行的函数
            args: 函数参数
            use_cache: 是否使用缓存
            kwargs: 函数关键字参数

        Returns:
            函数执行结果

        """
        # 先检查限流
        if not await self.rate_limiter.acquire():
            raise Exception("Rate limit exceeded")

        # 检查缓存
        if use_cache:
            cache_key = self.cache._generate_key(func.__name__, *args, **kwargs)
            cached_result = await self.cache.get(cache_key)
            if cached_result is not None:
                logger.debug(f"Cache hit for {func.__name__}")
                return cached_result

        # 执行函数
        start_time = time.time()
        try:
            result = await func(*args, **kwargs)
            duration = time.time() - start_time

            # 记录性能指标
            await self.monitor.record(f"{func.__name__}_duration", duration)

            # 缓存结果
            if use_cache:
                cache_key = self.cache._generate_key(func.__name__, *args, **kwargs)
                await self.cache.set(cache_key, result)

            return result
        except Exception:
            duration = time.time() - start_time
            await self.monitor.record(f"{func.__name__}_error_duration", duration)
            raise

    def get_stats(self) -> dict[str, Any]:
        """获取所有统计信息

        Returns:
            统计信息字典

        """
        return {
            "rate_limiter": self.rate_limiter.get_stats().__dict__,
            "cache": self.cache.get_stats(),
        }
