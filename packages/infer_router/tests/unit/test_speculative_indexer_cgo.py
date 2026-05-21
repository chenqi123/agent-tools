"""
测试用例：验证 SpeculativeIndexer 与 kv_indexer CGO 接口的完整联动

测试流程：
1. 编译 Go 代码生成 DLL
2. 加载 SpeculativeIndexer
3. 测试所有核心功能
"""

import os
import subprocess
import sys
import time
import unittest

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from openjiuwentools.infer_router.plugins.scorers.speculative_indexer import (
    SpeculativeIndexer,
    get_speculative_manager,
)


class TestSpeculativeIndexerCGO(unittest.TestCase):
    """测试 SpeculativeIndexer 的 CGO 接口调用"""

    @classmethod
    def setUpClass(cls):
        """编译 Go 代码生成 DLL"""
        cls._build_dll()
        cls.indexer = SpeculativeIndexer(speculative_ttl_ms=1000)
        cls.indexer.create()

    @classmethod
    def tearDownClass(cls):
        """清理资源"""
        if cls.indexer:
            cls.indexer.destroy()

    @classmethod
    def _build_dll(cls):
        """编译 Go 代码生成共享库"""
        go_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "go", "prefix_cache")
        build_script = os.path.join(go_dir, "build.ps1")

        if not os.path.exists(build_script):
            print(f"Build script not found: {build_script}")
            return

        print(f"Building DLL from {go_dir}...")
        result = subprocess.run(
            ["powershell", "-File", build_script], cwd=go_dir, capture_output=True, text=True
        )

        if result.returncode != 0:
            print(f"Build failed: {result.stderr}")
        else:
            print(f"Build succeeded: {result.stdout}")

    def test_01_create_indexer(self):
        """测试创建索引器"""
        self.assertTrue(self.indexer._initialized)
        print("[OK] Indexer created successfully")

    def test_02_add_worker_with_tokens(self):
        """测试添加 worker（使用 tokens）"""
        tokens = list(range(512))  # 512 tokens = 4 blocks (128 tokens/block)
        result = self.indexer.add_worker_with_tokens("worker-1", tokens, "test-model", "tier-0")
        self.assertEqual(result, 4)  # 期望 4 个 block
        print(f"[OK] Added worker-1 with {result} blocks")

    def test_03_add_worker_with_hashes(self):
        """测试添加 worker（使用 hashes）"""
        hashes = [1234567890123456789, 9876543210987654321, 112233445566778899]
        result = self.indexer.add_worker_with_hashes("worker-2", hashes, "tier-1")
        self.assertTrue(result)
        print(f"[OK] Added worker-2 with {len(hashes)} hashes")

    def test_04_get_worker_count(self):
        """测试获取 worker 数量"""
        count = self.indexer.get_worker_count()
        self.assertEqual(count, 2)
        print(f"[OK] Worker count: {count}")

    def test_05_get_all_workers(self):
        """测试获取所有 workers"""
        workers = self.indexer.get_all_workers()
        self.assertIn("worker-1", workers)
        self.assertIn("worker-2", workers)
        print(f"[OK] All workers: {workers}")

    def test_06_compute_block_keys(self):
        """测试计算 block keys"""
        tokens = list(range(200))  # 200 tokens = 2 blocks (128 + 72)
        hashes = self.indexer.compute_block_keys(tokens, "test-model")
        self.assertEqual(len(hashes), 2)
        print(f"[OK] Computed {len(hashes)} block keys")

    def test_07_pre_request_with_tokens(self):
        """测试 PreRequest（使用 tokens）- 并验证能匹配上"""
        request_id = "test-request-001"
        tokens = list(range(256))  # 256 tokens = 2 blocks
        result = self.indexer.pre_request_with_tokens(
            request_id, tokens, "worker-1", "test-model", "tier-0"
        )
        self.assertTrue(result)
        print("[OK] PreRequest with tokens succeeded")

        hashes = self.indexer.compute_block_keys(tokens, "test-model")
        self.assertEqual(len(hashes), 2)
        matches = self.indexer.match_longest_prefix(hashes)
        match_workers = [m["worker_id"] for m in matches]
        self.assertIn("worker-1", match_workers)
        print(f"[OK] PreRequest tokens can be matched: {matches}")

    def test_08_pre_request_with_hashes(self):
        """测试 PreRequest（使用 hashes）- 并验证能匹配上"""
        request_id = "test-request-002"
        hashes = [1111111111111111111, 2222222222222222222]
        result = self.indexer.pre_request(request_id, hashes, "worker-2", "tier-1")
        self.assertTrue(result)
        print("[OK] PreRequest with hashes succeeded")

        matches = self.indexer.match_longest_prefix(hashes)
        self.assertGreater(len(matches), 0)
        match_workers = [m["worker_id"] for m in matches]
        self.assertIn("worker-2", match_workers)
        print(f"[OK] PreRequest hashes can be matched: {matches}")

    def test_09_score_tokens(self):
        """测试 token 评分"""
        tokens = list(range(100))
        scores = self.indexer.score_tokens(tokens, "test-model")
        print(f"[OK] Score tokens: {len(scores)} results")

    def test_10_match_longest_prefix(self):
        """测试最长前缀匹配"""
        hashes = [1234567890123456789, 9876543210987654321]
        matches = self.indexer.match_longest_prefix(hashes)
        print(f"[OK] Match longest prefix: {len(matches)} results")

    def test_11_remove_speculative_entries(self):
        """测试移除推测性条目 - pre_request → match → remove → match"""
        request_id = "test-request-002"
        hashes = [1111111111111111111, 2222222222222222222]

        result = self.indexer.pre_request(request_id, hashes, "worker-2", "tier-1")
        self.assertTrue(result)

        matches_before = self.indexer.match_longest_prefix(hashes)
        match_workers_before = [m["worker_id"] for m in matches_before]
        self.assertIn("worker-2", match_workers_before)
        print(f"[OK] Before remove, matched workers: {[m['worker_id'] for m in matches_before]}")

        result = self.indexer.remove_speculative_entries(request_id)
        self.assertTrue(result)
        print(f"[OK] Removed speculative entries for {request_id}")

        matches_after = self.indexer.match_longest_prefix(hashes)
        match_workers_after = [m["worker_id"] for m in matches_after]
        self.assertNotIn("worker-2", match_workers_after)
        print(f"[OK] After remove, matched workers: {[m['worker_id'] for m in matches_after]}")

    def test_12_remove_worker(self):
        """测试移除 worker"""
        result = self.indexer.remove_worker("worker-2")
        self.assertTrue(result)
        count = self.indexer.get_worker_count()
        self.assertEqual(count, 1)
        print(f"[OK] Removed worker-2, remaining workers: {count}")

    def test_13_ttl_expiration(self):
        """测试 TTL 自动过期 - pre_request → match → ttl → match"""
        request_id = "test-request-ttl"
        hashes = [5555555555555555555]

        result = self.indexer.pre_request(request_id, hashes, "worker-1", "tier-0")
        self.assertTrue(result)

        matches_before = self.indexer.match_longest_prefix(hashes)
        match_workers_before = [m["worker_id"] for m in matches_before]
        self.assertIn("worker-1", match_workers_before)
        print(
            f"[OK] Before TTL expire, matched workers: {[m['worker_id'] for m in matches_before]}"
        )

        time.sleep(1.5)

        matches_after = self.indexer.match_longest_prefix(hashes)
        match_workers_after = [m["worker_id"] for m in matches_after]
        self.assertNotIn("worker-1", match_workers_after)
        print(f"[OK] After TTL expire, matched workers: {[m['worker_id'] for m in matches_after]}")


class TestSpeculativeIndexerManager(unittest.TestCase):
    """测试 SpeculativeIndexerManager 单例"""

    def test_manager_singleton(self):
        """测试单例模式"""
        mgr1 = get_speculative_manager()
        mgr2 = get_speculative_manager()
        self.assertIs(mgr1, mgr2)
        print("[OK] Manager is singleton")

    def test_manager_initialize(self):
        """测试管理器初始化"""
        mgr = get_speculative_manager()
        mgr.initialize(speculative_ttl_ms=1000)
        self.assertTrue(mgr.is_enabled())
        print("[OK] Manager initialized")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing SpeculativeIndexer CGO Integration")
    print("=" * 60)

    # 先编译 DLL
    go_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "go", "prefix_cache")
    build_script = os.path.join(go_dir, "build.ps1")

    print(f"\n1. Building Go DLL from {go_dir}...")
    result = subprocess.run(
        ["powershell", "-File", build_script], cwd=go_dir, capture_output=True, text=True
    )

    if result.returncode != 0:
        print(f"Build failed with error:\n{result.stderr}")
        sys.exit(1)
    else:
        print(f"Build succeeded:\n{result.stdout}")

    # 运行测试
    print("\n2. Running tests...")
    print("-" * 60)

    suite = unittest.TestSuite()
    suite.addTest(unittest.makeSuite(TestSpeculativeIndexerCGO))
    suite.addTest(unittest.makeSuite(TestSpeculativeIndexerManager))

    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)

    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)
