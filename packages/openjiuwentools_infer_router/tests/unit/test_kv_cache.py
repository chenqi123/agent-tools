"""测试KV缓存管理"""

from openjiuwentools.plugins.infer_router.kv_cache.kv_cache import (
    EngineType,
    KVCacheIndex,
    KVCacheManager,
    PrefixCacheScorer,
)


class TestKVCacheManager:
    """测试KV缓存管理器"""

    def setup_method(self):
        """设置测试环境"""
        self.kv_cache_manager = KVCacheManager(block_size=16)
        self.worker_id = "test-worker-1"
        self.model = "test-model"

    def test_register_worker(self):
        """测试注册工作器"""
        self.kv_cache_manager.register_worker(self.worker_id, "vllm", self.model)
        # 验证工作器已注册
        assert self.worker_id in self.kv_cache_manager.index.pod_states

    def test_update_cache_state(self):
        """测试更新缓存状态"""
        # 注册工作器
        self.kv_cache_manager.register_worker(self.worker_id, "vllm", self.model)

        # 测试store事件
        block_hash = "test-block-1"
        self.kv_cache_manager.update_cache_state(
            worker_id=self.worker_id,
            event_type="store",
            block_hashes=[block_hash],
            token_count=16,
            location="npu",
        )

        # 验证缓存块已存储
        pod_state = self.kv_cache_manager.index.pod_states[self.worker_id]
        assert block_hash in pod_state.cached_blocks

        # 测试hit事件
        self.kv_cache_manager.update_cache_state(
            worker_id=self.worker_id,
            event_type="hit",
            block_hashes=[block_hash],
            token_count=16,
            location="npu",
        )

        # 验证引用计数已增加
        block_info = pod_state.cached_blocks[block_hash]
        assert block_info.ref_count > 1

        # 测试evict事件
        self.kv_cache_manager.update_cache_state(
            worker_id=self.worker_id,
            event_type="evict",
            block_hashes=[block_hash],
            token_count=16,
            location="npu",
        )

        # 验证缓存块已移除
        assert block_hash not in pod_state.cached_blocks

    def test_compute_decay_factor(self):
        """测试计算衰减因子"""
        # 测试不同的输出token情况
        assert self.kv_cache_manager.compute_decay_factor(0, 100) == 1.0
        assert self.kv_cache_manager.compute_decay_factor(50, 100) == 0.5
        assert self.kv_cache_manager.compute_decay_factor(100, 100) == 0.0
        assert self.kv_cache_manager.compute_decay_factor(150, 100) == 0.0

    def test_update_block_decay_factor(self):
        """测试更新缓存块的衰减因子"""
        # 注册工作器
        self.kv_cache_manager.register_worker(self.worker_id, "vllm", self.model)

        # 存储缓存块
        block_hash = "test-block-1"
        self.kv_cache_manager.update_cache_state(
            worker_id=self.worker_id,
            event_type="store",
            block_hashes=[block_hash],
            token_count=16,
            location="npu",
        )

        # 更新衰减因子
        decay_factor = 0.5
        self.kv_cache_manager.update_block_decay_factor(self.worker_id, block_hash, decay_factor)

        # 验证衰减因子已更新
        pod_state = self.kv_cache_manager.index.pod_states[self.worker_id]
        block_info = pod_state.cached_blocks[block_hash]
        assert block_info.decay_factor == decay_factor

    def test_get_block_effective_weight(self):
        """测试获取缓存块的有效权重"""
        # 注册工作器
        self.kv_cache_manager.register_worker(self.worker_id, "vllm", self.model)

        # 存储缓存块
        block_hash = "test-block-1"
        self.kv_cache_manager.update_cache_state(
            worker_id=self.worker_id,
            event_type="store",
            block_hashes=[block_hash],
            token_count=16,
            location="npu",
        )

        # 更新衰减因子
        decay_factor = 0.5
        self.kv_cache_manager.update_block_decay_factor(self.worker_id, block_hash, decay_factor)

        # 测试有效权重
        effective_weight = self.kv_cache_manager.get_block_effective_weight(
            self.worker_id, block_hash
        )
        assert 0.0 <= effective_weight <= 1.0

    def test_get_cache_stats(self):
        """测试获取缓存统计信息"""
        # 注册工作器
        self.kv_cache_manager.register_worker(self.worker_id, "vllm", self.model)

        # 存储缓存块
        block_hash = "test-block-1"
        self.kv_cache_manager.update_cache_state(
            worker_id=self.worker_id,
            event_type="store",
            block_hashes=[block_hash],
            token_count=16,
            location="npu",
        )

        # 获取统计信息
        stats = self.kv_cache_manager.get_cache_stats()
        assert stats["total_blocks"] >= 1
        assert stats["total_pods"] >= 1


class TestPrefixCacheScorer:
    """测试前缀缓存评分器"""

    def setup_method(self):
        """设置测试环境"""
        self.scorer = PrefixCacheScorer(block_size=16)

    def test_compute_block_hash(self):
        """测试计算块哈希"""
        token_ids = [1, 2, 3, 4, 5]
        block_hash = self.scorer.compute_block_hash(token_ids)
        assert isinstance(block_hash, str)
        assert len(block_hash) > 0

    def test_score_vllm(self):
        """测试VLLM评分"""

        # 创建模拟的PodCacheState
        class MockPodCacheState:
            def __init__(self):
                self.engine_type = EngineType.VLLM
                self.cached_blocks = {}

        pod_state = MockPodCacheState()

        # 测试没有缓存的情况
        score = self.scorer.score_vllm(pod_state, [1, 2, 3, 4, 5])
        assert score == 0.0


class TestKVCacheIndex:
    """测试KV缓存索引"""

    def setup_method(self):
        """设置测试环境"""
        self.index = KVCacheIndex(block_size=16)
        self.worker_id = "test-worker-1"
        self.model = "test-model"

    def test_register_pod(self):
        """测试注册Pod"""
        self.index.register_pod(self.worker_id, EngineType.VLLM, self.model)
        assert self.worker_id in self.index.pod_states

    def test_unregister_pod(self):
        """测试注销Pod"""
        self.index.register_pod(self.worker_id, EngineType.VLLM, self.model)
        self.index.unregister_pod(self.worker_id)
        assert self.worker_id not in self.index.pod_states

    def test_get_pods_for_model(self):
        """测试获取指定模型的Pod列表"""
        self.index.register_pod(self.worker_id, EngineType.VLLM, self.model)
        pods = self.index.get_pods_for_model(self.model)
        assert self.worker_id in pods

    def test_set_session_affinity(self):
        """测试设置会话亲和性"""
        self.index.register_pod(self.worker_id, EngineType.VLLM, self.model)
        session_id = "test-session-1"
        self.index.set_session_affinity(session_id, self.worker_id)
        assert self.index.get_session_affinity(session_id) == self.worker_id
