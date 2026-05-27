"""
Speculative Indexer Python Binding

基于 C++ 实现的高性能 KV Cache 索引器的推测性索引功能
在路由决策后、实际 KV 事件到达前，提前将 block ID 写入缓存

主要功能:
- PreRequest 机制：在请求发送到 worker 之前，将 block ID 写入缓存
- TTL 自动过期：推测性条目在 TTL 到期后自动从索引中移除
- 支持 P/D 分离：同时为 prefill 和 decode worker 添加推测性条目
"""

import ctypes
import json
import os
import threading
from typing import Any, Optional

from loguru import logger


class SpeculativeIndexer:
    """推测性索引器 - 调用 C++ KVCacheIndexer 的 PreRequest 机制

    在路由决策后、实际 KV 事件到达前，提前将 block ID 写入缓存。
    这消除了路由决策和引擎实际 KV 事件到达之间的盲点。
    """

    def __init__(
        self,
        speculative_ttl_ms: int = 2000,
        config_json: str = "",
    ):
        """初始化推测性索引器

        Args:
            speculative_ttl_ms: 推测性条目的 TTL（毫秒）
            config_json: 索引器配置（JSON 格式）
        """
        self._lib: ctypes.CDLL | None = None
        self._speculative_ttl_ms = speculative_ttl_ms
        self._config_json = config_json
        self._initialized = False
        self._load_library()

    def _load_library(self):
        """加载 C++ 共享库"""
        lib_ext = ".dll" if os.name == "nt" else ".so"
        lib_name = f"libinfer_router{lib_ext}"

        lib_paths = [
            os.path.join(os.path.dirname(__file__), lib_name),
            os.path.join(
                os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
                ),
                "csrc",
                "build",
                lib_name,
            ),
            os.path.join(
                os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
                ),
                "csrc",
                "lib",
                lib_name,
            ),
            os.path.join(
                os.environ.get("INFER_ROUTER_LIB_PATH", ""),
                lib_name,
            ),
        ]

        lib_path = None
        for p in lib_paths:
            if p and os.path.exists(p):
                lib_path = p
                break

        if not lib_path:
            logger.warning(
                f"Speculative indexer library not found. Tried: {lib_paths}. "
                "Speculative indexing will be disabled."
            )
            return

        try:
            self._lib = ctypes.CDLL(lib_path)
            self._setup_functions()
            self._initialized = True
            logger.info(f"Loaded speculative indexer library from {lib_path}")
        except (OSError, TypeError) as e:
            logger.warning(f"Failed to load speculative indexer library: {e}")
            return

    def _setup_functions(self):
        """设置 C 函数签名"""
        lib = self._lib

        lib.CreateKVCacheIndexer.argtypes = [ctypes.c_char_p]
        lib.CreateKVCacheIndexer.restype = ctypes.c_int

        lib.DestroyKVCacheIndexer.argtypes = []
        lib.DestroyKVCacheIndexer.restype = None

        lib.AddWorkerWithTokens.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.AddWorkerWithTokens.restype = ctypes.c_int

        lib.AddWorkerWithHashes.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.c_char_p,
        ]
        lib.AddWorkerWithHashes.restype = ctypes.c_int

        lib.RemoveWorker.argtypes = [ctypes.c_char_p]
        lib.RemoveWorker.restype = ctypes.c_int

        lib.ScoreTokens.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.ScoreTokens.restype = ctypes.c_int

        lib.MatchLongestPrefix.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.MatchLongestPrefix.restype = ctypes.c_int

        lib.GetAllWorkers.argtypes = [ctypes.POINTER(ctypes.c_char_p)]
        lib.GetAllWorkers.restype = ctypes.c_int

        lib.GetWorkerCount.argtypes = []
        lib.GetWorkerCount.restype = ctypes.c_int

        lib.ComputeBlockKeys.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.ComputeBlockKeys.restype = ctypes.c_int

        lib.FreeString.argtypes = [ctypes.c_char_p]
        lib.FreeString.restype = None

        lib.AddSpeculativeEntries.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.AddSpeculativeEntries.restype = ctypes.c_int

        lib.RemoveSpeculativeEntriesByRequestID.argtypes = [ctypes.c_char_p]
        lib.RemoveSpeculativeEntriesByRequestID.restype = ctypes.c_int

        lib.InitSpeculativeCache.argtypes = [ctypes.c_int]
        lib.InitSpeculativeCache.restype = ctypes.c_int

    def create(self) -> bool:
        """创建索引器实例"""
        if not self._initialized:
            return False

        config = self._config_json
        if not config:
            config = json.dumps(
                {
                    "lru_capacity_per_server": 10000,
                    "block_size_tokens": 128,
                    "speculative_ttl": self._speculative_ttl_ms,
                }
            )

        result = self._lib.CreateKVCacheIndexer(config.encode("utf-8"))
        if result == 1:
            self._lib.InitSpeculativeCache(self._speculative_ttl_ms)
            logger.info(f"Speculative indexer created with TTL={self._speculative_ttl_ms}ms")
        return result == 1

    def destroy(self):
        """销毁索引器实例"""
        if self._initialized:
            self._lib.DestroyKVCacheIndexer()
            logger.info("Speculative indexer destroyed")

    def add_worker_with_tokens(
        self,
        worker_id: str,
        tokens: list[int],
        model_name: str = "default",
        device_tier: str = "tier-0",
    ) -> int:
        """为 Worker 添加缓存（自动计算 block keys）

        Args:
            worker_id: Worker ID
            tokens: token 列表
            model_name: 模型名称
            device_tier: 设备层级

        Returns:
            添加的 block 数量，0 表示失败
        """
        if not self._initialized or not tokens:
            return 0

        tokens_arr = (ctypes.c_uint32 * len(tokens))(*tokens)
        result = self._lib.AddWorkerWithTokens(
            worker_id.encode("utf-8"),
            tokens_arr,
            len(tokens),
            model_name.encode("utf-8"),
            device_tier.encode("utf-8"),
        )
        return result

    def add_worker_with_hashes(
        self,
        worker_id: str,
        hashes: list[int],
        device_tier: str = "tier-0",
    ) -> bool:
        """为 Worker 添加缓存（直接使用 block keys）

        Args:
            worker_id: Worker ID
            hashes: block 哈希列表
            device_tier: 设备层级

        Returns:
            是否成功
        """
        if not self._initialized or not hashes:
            return False

        hashes_arr = (ctypes.c_uint64 * len(hashes))(*hashes)
        result = self._lib.AddWorkerWithHashes(
            worker_id.encode("utf-8"),
            hashes_arr,
            len(hashes),
            device_tier.encode("utf-8"),
        )
        return result == 1

    def remove_worker(self, worker_id: str) -> bool:
        """移除 Worker 及其所有缓存数据

        Args:
            worker_id: Worker ID

        Returns:
            是否成功
        """
        if not self._initialized:
            return False

        result = self._lib.RemoveWorker(worker_id.encode("utf-8"))
        return result == 1

    def pre_request(
        self,
        request_id: str,
        hashes: list[int],
        worker_id: str,
        device_tier: str = "tier-0",
    ) -> bool:
        """PreRequest 钩子 - 在请求发送到 worker 之前调用

        将推测性条目添加到索引器，设置 TTL 自动过期。

        Args:
            request_id: 请求 ID（用于追踪和 TTL 过期后清理）
            hashes: block 哈希列表
            worker_id: 目标 worker ID
            device_tier: 设备层级

        Returns:
            是否成功
        """
        if not self._initialized or not hashes:
            return False

        hashes_arr = (ctypes.c_uint64 * len(hashes))(*hashes)
        result = self._lib.AddSpeculativeEntries(
            request_id.encode("utf-8"),
            hashes_arr,
            len(hashes),
            worker_id.encode("utf-8"),
            device_tier.encode("utf-8"),
            self._speculative_ttl_ms,
        )

        if result == 1:
            logger.debug(
                f"PreRequest: added speculative entries for request {request_id}, "
                f"worker={worker_id}, blocks={len(hashes)}, ttl={self._speculative_ttl_ms}ms"
            )
        return result == 1

    def pre_request_with_tokens(
        self,
        request_id: str,
        tokens: list[int],
        worker_id: str,
        model_name: str = "default",
        device_tier: str = "tier-0",
    ) -> bool:
        """PreRequest 钩子（自动计算 hashes）

        Args:
            request_id: 请求 ID
            tokens: token 列表
            worker_id: 目标 worker ID
            model_name: 模型名称
            device_tier: 设备层级

        Returns:
            是否成功
        """
        if not self._initialized or not tokens:
            return False

        hashes = self.compute_block_keys(tokens, model_name)
        if not hashes:
            return False

        self.add_worker_with_hashes(worker_id, hashes, device_tier)

        return self.pre_request(request_id, hashes, worker_id, device_tier)

    def remove_speculative_entries(self, request_id: str) -> bool:
        """手动移除推测性条目

        通常不需要手动调用，TTL 到期会自动移除。
        但如果请求提前完成，可以手动清理。

        Args:
            request_id: 请求 ID

        Returns:
            是否成功
        """
        if not self._initialized:
            return False

        result = self._lib.RemoveSpeculativeEntriesByRequestID(request_id.encode("utf-8"))
        if result == 1:
            logger.debug(f"Removed speculative entries for request {request_id}")
        return result == 1

    def score_tokens(
        self,
        tokens: list[int],
        model_name: str = "default",
    ) -> list[dict[str, Any]]:
        """对 token 序列进行评分

        Args:
            tokens: token 列表
            model_name: 模型名称

        Returns:
            评分结果列表
        """
        if not self._initialized or not tokens:
            return []

        tokens_arr = (ctypes.c_uint32 * len(tokens))(*tokens)
        result_ptr = ctypes.c_char_p()

        count = self._lib.ScoreTokens(
            tokens_arr,
            len(tokens),
            model_name.encode("utf-8"),
            ctypes.byref(result_ptr),
        )

        if count <= 0:
            return []

        try:
            result_json = result_ptr.value.decode("utf-8")
            return json.loads(result_json)
        finally:
            self._lib.FreeString(result_ptr)

    def match_longest_prefix(
        self,
        hashes: list[int],
    ) -> list[dict[str, Any]]:
        """查找最长前缀匹配

        Args:
            hashes: 哈希列表

        Returns:
            匹配结果列表
        """
        if not self._initialized or not hashes:
            return []

        hashes_arr = (ctypes.c_uint64 * len(hashes))(*hashes)
        result_ptr = ctypes.c_char_p()

        count = self._lib.MatchLongestPrefix(
            hashes_arr,
            len(hashes),
            ctypes.byref(result_ptr),
        )

        if count <= 0:
            return []

        try:
            result_json = result_ptr.value.decode("utf-8")
            return json.loads(result_json)
        finally:
            self._lib.FreeString(result_ptr)

    def get_all_workers(self) -> list[str]:
        """获取所有 Worker ID"""
        if not self._initialized:
            return []

        result_ptr = ctypes.c_char_p()
        count = self._lib.GetAllWorkers(ctypes.byref(result_ptr))

        if count <= 0:
            return []

        try:
            result_json = result_ptr.value.decode("utf-8")
            return json.loads(result_json)
        finally:
            self._lib.FreeString(result_ptr)

    def get_worker_count(self) -> int:
        """获取 Worker 数量"""
        if not self._initialized:
            return 0
        return self._lib.GetWorkerCount()

    def compute_block_keys(
        self,
        tokens: list[int],
        model_name: str = "default",
    ) -> list[int]:
        """将 token 序列转换为 block keys

        Args:
            tokens: token 列表
            model_name: 模型名称

        Returns:
            block 哈希列表
        """
        if not self._initialized or not tokens:
            return []

        tokens_arr = (ctypes.c_uint32 * len(tokens))(*tokens)
        result_ptr = ctypes.c_char_p()

        count = self._lib.ComputeBlockKeys(
            tokens_arr,
            len(tokens),
            model_name.encode("utf-8"),
            ctypes.byref(result_ptr),
        )

        if count <= 0:
            return []

        try:
            result_json = result_ptr.value.decode("utf-8")
            return json.loads(result_json)
        finally:
            self._lib.FreeString(result_ptr)

    def __enter__(self):
        """上下文管理器入口"""
        self.create()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.destroy()
        return False


class SpeculativeIndexerManager:
    """推测性索引器管理器 - 全局单例

    管理全局的 SpeculativeIndexer 实例，
    提供便捷的 PreRequest 钩子调用。
    """

    _instance: Optional["SpeculativeIndexerManager"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._indexer: SpeculativeIndexer | None = None
        self._enabled = True
        self._speculative_ttl_ms = 2000

    @classmethod
    def get_instance(cls) -> "SpeculativeIndexerManager":
        """获取全局单例"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def initialize(
        self,
        speculative_ttl_ms: int = 2000,
        config_json: str = "",
    ):
        """初始化推测性索引器

        Args:
            speculative_ttl_ms: TTL（毫秒）
            config_json: 配置 JSON
        """
        with self._lock:
            self._speculative_ttl_ms = speculative_ttl_ms
            self._indexer = SpeculativeIndexer(
                speculative_ttl_ms=speculative_ttl_ms,
                config_json=config_json,
            )
            if not self._indexer.create():
                logger.warning(
                    "Failed to create speculative indexer, disabling speculative indexing"
                )
                self._enabled = False
            else:
                self._enabled = True
                logger.info(f"Speculative indexer initialized with TTL={speculative_ttl_ms}ms")

    def pre_request(
        self,
        request_id: str,
        hashes: list[int],
        worker_id: str,
        device_tier: str = "tier-0",
    ) -> bool:
        """PreRequest 钩子

        在请求发送到 worker 之前调用。
        """
        if not self._enabled or not self._indexer:
            return False

        return self._indexer.pre_request(request_id, hashes, worker_id, device_tier)

    def pre_request_with_tokens(
        self,
        request_id: str,
        tokens: list[int],
        worker_id: str,
        model_name: str = "default",
        device_tier: str = "tier-0",
    ) -> bool:
        """PreRequest 钩子（自动计算 hashes）

        Args:
            request_id: 请求 ID
            tokens: token 列表
            worker_id: 目标 worker
            model_name: 模型名称
            device_tier: 设备层级
        """
        if not self._enabled or not self._indexer:
            return False

        return self._indexer.pre_request_with_tokens(
            request_id, tokens, worker_id, model_name, device_tier
        )

    def remove_speculative_entries(self, request_id: str) -> bool:
        """移除推测性条目"""
        if not self._enabled or not self._indexer:
            return False

        return self._indexer.remove_speculative_entries(request_id)

    def add_worker_with_tokens(
        self,
        worker_id: str,
        tokens: list[int],
        model_name: str = "default",
        device_tier: str = "tier-0",
    ) -> int:
        """为 Worker 添加缓存"""
        if not self._enabled or not self._indexer:
            return 0

        return self._indexer.add_worker_with_tokens(worker_id, tokens, model_name, device_tier)

    def add_worker_with_hashes(
        self,
        worker_id: str,
        hashes: list[int],
        device_tier: str = "tier-0",
    ) -> bool:
        """为 Worker 添加缓存"""
        if not self._enabled or not self._indexer:
            return False

        return self._indexer.add_worker_with_hashes(worker_id, hashes, device_tier)

    def remove_worker(self, worker_id: str) -> bool:
        """移除 Worker"""
        if not self._enabled or not self._indexer:
            return False

        return self._indexer.remove_worker(worker_id)

    def score_tokens(
        self,
        tokens: list[int],
        model_name: str = "default",
    ) -> list[dict[str, Any]]:
        """对 token 序列评分"""
        if not self._enabled or not self._indexer:
            return []

        return self._indexer.score_tokens(tokens, model_name)

    def match_longest_prefix(self, hashes: list[int]) -> list[dict[str, Any]]:
        """查找最长前缀匹配"""
        if not self._enabled or not self._indexer:
            return []

        return self._indexer.match_longest_prefix(hashes)

    def get_all_workers(self) -> list[str]:
        """获取所有 Worker"""
        if not self._enabled or not self._indexer:
            return []

        return self._indexer.get_all_workers()

    def get_worker_count(self) -> int:
        """获取 Worker 数量"""
        if not self._enabled or not self._indexer:
            return 0

        return self._indexer.get_worker_count()

    def is_enabled(self) -> bool:
        """是否启用"""
        return self._enabled


def get_speculative_manager() -> SpeculativeIndexerManager:
    """获取推测性索引器管理器全局单例"""
    return SpeculativeIndexerManager.get_instance()


def pre_request(
    request_id: str,
    hashes: list[int],
    worker_id: str,
    device_tier: str = "tier-0",
) -> bool:
    """全局 PreRequest 钩子

    在请求发送到 worker 之前调用。
    """
    return get_speculative_manager().pre_request(request_id, hashes, worker_id, device_tier)


def pre_request_with_tokens(
    request_id: str,
    tokens: list[int],
    worker_id: str,
    model_name: str = "default",
    device_tier: str = "tier-0",
) -> bool:
    """全局 PreRequest 钩子（自动计算 hashes）"""
    return get_speculative_manager().pre_request_with_tokens(
        request_id, tokens, worker_id, model_name, device_tier
    )


def remove_speculative_entries(request_id: str) -> bool:
    """全局移除推测性条目"""
    return get_speculative_manager().remove_speculative_entries(request_id)
