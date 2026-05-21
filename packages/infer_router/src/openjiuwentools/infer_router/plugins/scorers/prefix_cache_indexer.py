"""
Prefix Cache Indexer Python Binding

基于 C++ 实现的高性能前缀缓存索引器 Python 绑定
提供快速的 KV 缓存前缀匹配功能
"""

import ctypes
import json
from typing import Any


class PrefixCacheIndexer:
    """高性能前缀缓存索引器"""

    def __init__(self, lru_capacity: int = 10000):
        """初始化索引器

        Args:
            lru_capacity: 每个 Worker 的 LRU 缓存容量
        """
        self._lib: ctypes.CDLL | None = None
        self._lru_capacity = lru_capacity
        self._initialized = False
        self._load_library()

    def _load_library(self):
        """加载 C++ 共享库"""
        import os
        import sys

        lib_ext = ".dll" if sys.platform == "win32" else ".so"
        lib_name = f"libprefix_cache{lib_ext}"

        lib_path = os.path.join(os.path.dirname(__file__), lib_name)

        if not os.path.exists(lib_path):
            lib_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "go",
                "prefix_cache",
                lib_name,
            )

        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"Library not found: {lib_path}")

        try:
            self._lib = ctypes.CDLL(lib_path)
            self._setup_functions()
            self._initialized = True
        except Exception as e:
            raise RuntimeError(f"Failed to load library: {e}") from e

    def _setup_functions(self):
        """设置 C 函数签名"""
        lib = self._lib

        lib.PrefixCacheCreate.argtypes = [ctypes.c_size_t]
        lib.PrefixCacheCreate.restype = ctypes.c_int

        lib.PrefixCacheDestroy.argtypes = []
        lib.PrefixCacheDestroy.restype = None

        lib.PrefixCacheAddHashes.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
        ]
        lib.PrefixCacheAddHashes.restype = ctypes.c_int

        lib.PrefixCacheRemoveWorker.argtypes = [ctypes.c_char_p]
        lib.PrefixCacheRemoveWorker.restype = ctypes.c_int

        lib.PrefixCacheMatchLongestPrefix.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.PrefixCacheMatchLongestPrefix.restype = ctypes.c_int

        lib.PrefixCacheGetScores.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.PrefixCacheGetScores.restype = ctypes.c_int

        lib.PrefixCacheGetAllWorkers.argtypes = [ctypes.POINTER(ctypes.c_char_p)]
        lib.PrefixCacheGetAllWorkers.restype = ctypes.c_int

        lib.PrefixCacheGetWorkerCount.argtypes = []
        lib.PrefixCacheGetWorkerCount.restype = ctypes.c_size_t

        lib.PrefixCacheClear.argtypes = []
        lib.PrefixCacheClear.restype = None

        lib.PrefixCacheFreeString.argtypes = [ctypes.c_char_p]
        lib.PrefixCacheFreeString.restype = None

    def create(self) -> bool:
        """创建索引器实例"""
        if not self._initialized:
            return False
        result = self._lib.PrefixCacheCreate(self._lru_capacity)
        return result == 1

    def destroy(self):
        """销毁索引器实例"""
        if self._initialized:
            self._lib.PrefixCacheDestroy()

    def add_hashes(self, worker_id: str, hashes: list[int]) -> bool:
        """为 Worker 添加缓存块哈希

        Args:
            worker_id: Worker ID
            hashes: 缓存块哈希列表

        Returns:
            是否成功
        """
        if not self._initialized or not hashes:
            return False

        hashes_arr = (ctypes.c_uint64 * len(hashes))(*hashes)
        result = self._lib.PrefixCacheAddHashes(worker_id.encode("utf-8"), hashes_arr, len(hashes))
        return result == 0

    def remove_worker(self, worker_id: str) -> bool:
        """移除 Worker 及其所有缓存数据

        Args:
            worker_id: Worker ID

        Returns:
            是否成功
        """
        if not self._initialized:
            return False

        result = self._lib.PrefixCacheRemoveWorker(worker_id.encode("utf-8"))
        return result == 0

    def match_longest_prefix(self, hashes: list[int]) -> list[dict[str, Any]]:
        """查找最长前缀匹配

        Args:
            hashes: 查询的哈希列表

        Returns:
            匹配结果列表，每个元素包含 worker_id, match_blocks, total_blocks, score
        """
        if not self._initialized or not hashes:
            return []

        hashes_arr = (ctypes.c_uint64 * len(hashes))(*hashes)
        result_ptr = ctypes.c_char_p()

        count = self._lib.PrefixCacheMatchLongestPrefix(
            hashes_arr, len(hashes), ctypes.byref(result_ptr)
        )

        if count <= 0:
            return []

        try:
            result_json = result_ptr.value.decode("utf-8")
            return json.loads(result_json)
        finally:
            self._lib.PrefixCacheFreeString(result_ptr)

    def get_scores(self, hashes: list[int]) -> list[dict[str, Any]]:
        """获取 Worker 评分

        Args:
            hashes: 查询的哈希列表

        Returns:
            评分结果列表，每个元素包含 worker_id, score
        """
        if not self._initialized or not hashes:
            return []

        hashes_arr = (ctypes.c_uint64 * len(hashes))(*hashes)
        result_ptr = ctypes.c_char_p()

        count = self._lib.PrefixCacheGetScores(hashes_arr, len(hashes), ctypes.byref(result_ptr))

        if count <= 0:
            return []

        try:
            result_json = result_ptr.value.decode("utf-8")
            return json.loads(result_json)
        finally:
            self._lib.PrefixCacheFreeString(result_ptr)

    def get_all_workers(self) -> list[str]:
        """获取所有 Worker ID

        Returns:
            Worker ID 列表
        """
        if not self._initialized:
            return []

        workers_ptr = (ctypes.c_char_p * 128)()
        count = self._lib.PrefixCacheGetAllWorkers(workers_ptr)

        if count <= 0:
            return []

        workers = []
        for i in range(count):
            if workers_ptr[i]:
                workers.append(workers_ptr[i].decode("utf-8"))

        return workers

    def get_worker_count(self) -> int:
        """获取 Worker 数量"""
        if not self._initialized:
            return 0
        return self._lib.PrefixCacheGetWorkerCount()

    def clear(self):
        """清空所有数据"""
        if self._initialized:
            self._lib.PrefixCacheClear()

    def __enter__(self):
        """上下文管理器入口"""
        self.create()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.destroy()
        return False


def hash_tokens(tokens: list[int], model: str = "") -> list[int]:
    """将 token 序列哈希为缓存块哈希

    基于 xxHash 算法

    Args:
        tokens: token ID 列表
        model: 模型名称（用于区分不同模型）

    Returns:
        块哈希列表
    """
    import struct

    if not tokens:
        return []

    hashes = []
    prev_hash = 0

    for i in range(0, len(tokens), 128):
        block = tokens[i : i + 128]

        data = struct.pack(f"{len(block)}I", *block)
        if prev_hash != 0:
            data += struct.pack("Q", prev_hash)

        h1 = xxhash64(model.encode("utf-8") + data)
        h2 = xxhash64(data)

        block_hash = h1 ^ h2
        hashes.append(block_hash)
        prev_hash = block_hash

    return hashes


def xxhash64(data: bytes, seed: int = 0) -> int:
    """xxHash64 实现

    Args:
        data: 输入数据
        seed: 种子值

    Returns:
        64位哈希值
    """
    p1 = 11400714785074694791
    p2 = 14029467366897019727
    p3 = 1609587929392839161
    p4 = 9650018721787521007
    p5 = 2870177450012600261

    def rotl64(x, r):
        return ((x << (64 - r)) | (x >> r)) & 0xFFFFFFFFFFFFFFFF

    if len(data) >= 32:
        v1 = seed + p1 + p2
        v2 = seed + p2
        v3 = seed
        v4 = seed - p1

        for i in range(0, len(data) - 31, 32):
            v1 = rotl64(v1 + (int.from_bytes(data[i : i + 8], "little") * p2), 31) * p1
            v2 = rotl64(v2 + (int.from_bytes(data[i + 8 : i + 16], "little") * p2), 31) * p1
            v3 = rotl64(v3 + (int.from_bytes(data[i + 16 : i + 24], "little") * p2), 31) * p1
            v4 = rotl64(v4 + (int.from_bytes(data[i + 24 : i + 32], "little") * p2), 31) * p1

        h64 = (rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18)) & 0xFFFFFFFFFFFFFFFF
        h64 = (h64 ^ ((rotl64(v1 * p2, 31) * p1) & 0xFFFFFFFFFFFFFFFF)) + p4
        h64 = (h64 ^ ((rotl64(v2 * p2, 31) * p1) & 0xFFFFFFFFFFFFFFFF)) + p4
        h64 = (h64 ^ ((rotl64(v3 * p2, 31) * p1) & 0xFFFFFFFFFFFFFFFF)) + p4
        h64 = (h64 ^ ((rotl64(v4 * p2, 31) * p1) & 0xFFFFFFFFFFFFFFFF)) + p4
    else:
        h64 = seed + p5

    h64 = (h64 + len(data)) & 0xFFFFFFFFFFFFFFFF

    for i in range(0, len(data) - 7, 8):
        h64 = h64 ^ ((int.from_bytes(data[i : i + 8], "little") * p2) & 0xFFFFFFFFFFFFFFFF)
        h64 = (rotl64(h64, 27) * p1) & 0xFFFFFFFFFFFFFFFF
        h64 = (h64 + p4) & 0xFFFFFFFFFFFFFFFF

    if len(data) % 8 > 0:
        for b in data[len(data) - (len(data) % 8) :]:
            h64 = (h64 ^ (b * p5)) & 0xFFFFFFFFFFFFFFFF
            h64 = (rotl64(h64, 11) * p1) & 0xFFFFFFFFFFFFFFFF

    h64 = (h64 ^ (h64 >> 33)) & 0xFFFFFFFFFFFFFFFF
    h64 = (h64 * p2) & 0xFFFFFFFFFFFFFFFF
    h64 = (h64 ^ (h64 >> 29)) & 0xFFFFFFFFFFFFFFFF
    h64 = (h64 * p3) & 0xFFFFFFFFFFFFFFFF
    h64 = (h64 ^ (h64 >> 32)) & 0xFFFFFFFFFFFFFFFF

    return h64


if __name__ == "__main__":
    indexer = PrefixCacheIndexer()

    if indexer.create():
        print("Prefix cache indexer created successfully")

        tokens = [1, 2, 3, 4, 5, 6, 7, 8] * 20
        hashes = hash_tokens(tokens, "test-model")
        print(f"Generated {len(hashes)} block hashes")

        indexer.add_hashes("worker-1", hashes[:5])
        indexer.add_hashes("worker-2", hashes[:10])

        matches = indexer.match_longest_prefix(hashes)
        print(f"Match results: {matches}")

        scores = indexer.get_scores(hashes)
        print(f"Scores: {scores}")

        print(f"All workers: {indexer.get_all_workers()}")
        print(f"Worker count: {indexer.get_worker_count()}")

        indexer.destroy()
        print("Prefix cache indexer destroyed")
    else:
        print("Failed to create prefix cache indexer")
