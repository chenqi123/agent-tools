"""测试 CompositeScorer 组合评分器"""

import json
import sys
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest

from openjiuwentools.infer_router.plugins.base import ScorerCategory
from openjiuwentools.infer_router.plugins.scorers.composite_scorer import (
    CompositeScorer,
    WeightedCompositeScorer,
    create_composite_scorer,
    create_weighted_composite_scorer,
)

# Mock problematic imports before importing composite_scorer
sys.modules["fastapi"] = MagicMock()
sys.modules["uvicorn"] = MagicMock()
sys.modules["etcd3"] = MagicMock()


@dataclass
class MockWorkerInfo:
    """模拟工作器信息"""

    worker_id: str
    queue_depth: int = 10
    kv_cache_usage_percent: float = 0.5
    context_length_range: str = "0-4096"
    active_models: dict = None
    waiting_models: dict = None
    max_active_models: int = 10
    match_blocks: int = 5
    total_blocks: int = 10
    running_requests: int = 3
    token_load: int = 1000
    lru_position: int = -1
    is_cold_request: bool = False
    latency: int = 50
    precise_match_blocks: int = 3

    def __post_init__(self):
        if self.active_models is None:
            self.active_models = {}
        if self.waiting_models is None:
            self.waiting_models = {}


@pytest.fixture
def sample_workers():
    """创建示例工作器列表"""
    return [
        MockWorkerInfo(
            worker_id="worker-1",
            queue_depth=5,
            kv_cache_usage_percent=0.3,
            running_requests=2,
            token_load=800,
        ),
        MockWorkerInfo(
            worker_id="worker-2",
            queue_depth=15,
            kv_cache_usage_percent=0.7,
            running_requests=5,
            token_load=1500,
        ),
        MockWorkerInfo(
            worker_id="worker-3",
            queue_depth=10,
            kv_cache_usage_percent=0.5,
            running_requests=3,
            token_load=1000,
        ),
    ]


@pytest.fixture
def sample_context(sample_workers):
    """创建评分上下文"""
    return {
        "worker_info": {w.worker_id: w for w in sample_workers},
        "request": {
            "model": "test-model",
            "context_length": 1024,
        },
    }


@pytest.fixture
def basic_config():
    """基本配置"""
    return {
        "scorers": [
            {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 0.3, "config": {}},
            {"type": "LoadAwareScorer", "name": "load_aware", "weight": 0.3, "config": {}},
            {"type": "KVCacheUtilizationScorer", "name": "kv_cache", "weight": 0.4, "config": {}},
        ],
        "debug": False,
    }


@pytest.fixture
def weighted_config():
    """加权配置（权重总和不为1）"""
    return {
        "scorers": [
            {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 2.0, "config": {}},
            {"type": "LoadAwareScorer", "name": "load_aware", "weight": 3.0, "config": {}},
            {"type": "KVCacheUtilizationScorer", "name": "kv_cache", "weight": 5.0, "config": {}},
        ],
        "debug": False,
    }


class TestCompositeScorerInitialization:
    """测试 CompositeScorer 初始化"""

    def test_initialization_with_config(self, basic_config):
        """测试使用配置初始化"""
        scorer = CompositeScorer("test_composite", basic_config)

        assert scorer.name == "test_composite"
        assert scorer.config == basic_config
        assert len(scorer._scorer_configs) == 3
        assert scorer._debug_enabled is False
        assert scorer._initialized is False
        assert scorer._lib is None

    def test_initialization_without_config(self):
        """测试不使用配置初始化"""
        scorer = CompositeScorer("test_composite")

        assert scorer.name == "test_composite"
        assert scorer.config == {}
        assert len(scorer._scorer_configs) == 0
        assert scorer._debug_enabled is False

    def test_initialization_with_empty_config(self):
        """测试使用空配置初始化"""
        scorer = CompositeScorer("test_composite", {})

        assert scorer.name == "test_composite"
        assert scorer.config == {}
        assert len(scorer._scorer_configs) == 0

    def test_initialization_with_debug(self):
        """测试启用调试模式初始化"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 1.0, "config": {}},
            ],
            "debug": True,
        }
        scorer = CompositeScorer("test_composite", config)

        assert scorer._debug_enabled is True

    def test_initialization_with_lib_path(self):
        """测试指定库路径初始化"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 1.0, "config": {}},
            ],
            "lib_path": "/custom/path/libscorers.so",
        }
        scorer = CompositeScorer("test_composite", config)

        assert scorer._lib_path == "/custom/path/libscorers.so"

    def test_build_go_config(self, basic_config):
        """测试构建 Go 端配置"""
        scorer = CompositeScorer("test_composite", basic_config)
        go_config_str = scorer._go_config

        go_config = json.loads(go_config_str)

        assert "scorers" in go_config
        assert len(go_config["scorers"]) == 3
        assert go_config["debug"] is False

        # 检查第一个 scorer 配置
        scorer_0 = go_config["scorers"][0]
        assert scorer_0["type"] == "QueueDepthScorer"
        assert scorer_0["name"] == "queue_depth"
        assert scorer_0["weight"] == 0.3
        assert "config" in scorer_0

    def test_find_library_default(self):
        """测试默认库路径查找"""
        scorer = CompositeScorer("test_composite")

        # 默认应该返回 libscorers.so
        assert scorer._lib_path == "libscorers.so"

    def test_category(self, basic_config):
        """测试评分器类别"""
        scorer = CompositeScorer("test_composite", basic_config)

        assert scorer.category() == ScorerCategory.BALANCE


class TestCompositeScorerLifecycle:
    """测试 CompositeScorer 生命周期"""

    def test_initialize(self, basic_config):
        """测试初始化"""
        scorer = CompositeScorer("test_composite", basic_config)

        assert scorer.initialized is False

        scorer.initialize()

        assert scorer.initialized is True

    def test_initialize_multiple_times(self, basic_config):
        """测试多次初始化"""
        scorer = CompositeScorer("test_composite", basic_config)

        scorer.initialize()
        first_lib = scorer._lib

        scorer.initialize()
        second_lib = scorer._lib

        # 应该只初始化一次
        assert first_lib is second_lib

    def test_shutdown(self, basic_config):
        """测试关闭"""
        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        assert scorer.initialized is True

        scorer.shutdown()

        assert scorer.initialized is False
        assert scorer._lib is None

    def test_initialized_property(self, basic_config):
        """测试 initialized 属性"""
        scorer = CompositeScorer("test_composite", basic_config)

        assert scorer.initialized is False

        scorer.initialize()

        assert scorer.initialized is True


class TestCompositeScorerScoring:
    """测试 CompositeScorer 评分"""

    def test_score_empty_worker_ids(self, basic_config, sample_context):
        """测试空工作器 ID 列表"""
        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        scores = scorer.batch_score([], sample_context)

        assert scores == {}

    def test_score_no_scorers_configured(self, sample_context):
        """测试未配置 scorer"""
        scorer = CompositeScorer("test_composite", {})
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        # 应该返回默认分数 0.5
        assert scores == {"worker-1": 0.5}

    def test_score_single_worker(self, basic_config, sample_context):
        """测试单个工作器评分"""
        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        assert "worker-1" in scores
        assert isinstance(scores["worker-1"], float)
        assert 0 <= scores["worker-1"] <= 1

    def test_score_multiple_workers(self, basic_config, sample_context):
        """测试多个工作器评分"""
        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        assert len(scores) == 3
        for worker_id in worker_ids:
            assert worker_id in scores
            assert isinstance(scores[worker_id], float)
            assert 0 <= scores[worker_id] <= 1

    def test_score_method(self, basic_config, sample_context):
        """测试 score 方法（单个工作器）"""
        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        score = scorer.score("worker-1", sample_context)

        assert isinstance(score, float)
        assert 0 <= score <= 1

    def test_get_scorers(self, basic_config):
        """测试获取 scorer 列表"""
        scorer = CompositeScorer("test_composite", basic_config)

        scorer_names = scorer.get_scorers()

        assert len(scorer_names) == 3
        assert "queue_depth" in scorer_names
        assert "load_aware" in scorer_names
        assert "kv_cache" in scorer_names


class TestCompositeScorerCGO:
    """测试 CompositeScorer CGO 功能"""

    @patch("ctypes.CDLL")
    def test_cgo_library_loading(self, mock_cdll, basic_config):
        """测试 CGO 库加载"""
        mock_lib = MagicMock()
        mock_cdll.return_value = mock_lib

        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        # 验证 CDLL 被调用
        mock_cdll.assert_called_once()

        # 验证函数签名设置
        assert mock_lib.CompositeScorerScoreJSON.argtypes is not None
        assert mock_lib.CompositeScorerScoreJSON.restype is not None

    @patch("ctypes.CDLL")
    def test_cgo_library_loading_failure(self, mock_cdll, basic_config):
        """测试 CGO 库加载失败"""
        mock_cdll.side_effect = Exception("Library not found")

        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        # 应该降级到 Python 实现
        assert scorer._lib is None

    @patch("ctypes.CDLL")
    def test_cgo_scoring(self, mock_cdll, basic_config, sample_context):
        """测试 CGO 评分"""
        mock_lib = MagicMock()
        mock_cdll.return_value = mock_lib

        # 模拟 CGO 返回结果
        mock_result = json.dumps(
            [
                {"worker_id": "worker-1", "score": 0.8},
                {"worker_id": "worker-2", "score": 0.6},
                {"worker_id": "worker-3", "score": 0.7},
            ]
        ).encode("utf-8")
        mock_lib.CompositeScorerScoreJSON.return_value = mock_result

        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        assert scores["worker-1"] == 0.8
        assert scores["worker-2"] == 0.6
        assert scores["worker-3"] == 0.7

    @patch("ctypes.CDLL")
    def test_cgo_scoring_json_error(self, mock_cdll, basic_config, sample_context):
        """测试 CGO 评分 JSON 解析错误"""
        mock_lib = MagicMock()
        mock_cdll.return_value = mock_lib

        # 返回无效 JSON
        mock_lib.CompositeScorerScoreJSON.return_value = b"invalid json"

        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        worker_ids = ["worker-1", "worker-2"]
        scores = scorer.batch_score(worker_ids, sample_context)

        # 应该降级到 Python 实现
        assert len(scores) == 2

    @patch("ctypes.CDLL")
    def test_cgo_scoring_exception(self, mock_cdll, basic_config, sample_context):
        """测试 CGO 评分异常"""
        mock_lib = MagicMock()
        mock_cdll.return_value = mock_lib

        # 抛出异常
        mock_lib.CompositeScorerScoreJSON.side_effect = Exception("CGO error")

        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        worker_ids = ["worker-1"]
        scores = scorer.batch_score(worker_ids, sample_context)

        # 应该降级到 Python 实现
        assert len(scores) == 1


class TestCompositeScorerFallback:
    """测试 CompositeScorer 降级功能"""

    @patch("openjiuwentools.infer_router.plugins.scorers.QueueDepthScorer")
    @patch("openjiuwentools.infer_router.plugins.scorers.LoadAwareScorer")
    @patch("openjiuwentools.infer_router.plugins.scorers.KVCacheUtilizationScorer")
    def test_fallback_to_python(self, mock_kv, mock_load, mock_queue, basic_config, sample_context):
        """测试降级到 Python 实现"""
        # Mock scorer 插件
        mock_queue_instance = MagicMock()
        mock_queue_instance.name = "queue_depth"
        mock_queue_instance.batch_score.return_value = {
            "worker-1": 0.9,
            "worker-2": 0.5,
            "worker-3": 0.7,
        }
        mock_queue.return_value = mock_queue_instance

        mock_load_instance = MagicMock()
        mock_load_instance.name = "load_aware"
        mock_load_instance.batch_score.return_value = {
            "worker-1": 0.8,
            "worker-2": 0.4,
            "worker-3": 0.6,
        }
        mock_load.return_value = mock_load_instance

        mock_kv_instance = MagicMock()
        mock_kv_instance.name = "kv_cache"
        mock_kv_instance.batch_score.return_value = {
            "worker-1": 0.7,
            "worker-2": 0.6,
            "worker-3": 0.8,
        }
        mock_kv.return_value = mock_kv_instance

        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        # 验证所有 scorer 被调用
        mock_queue.assert_called_once()
        mock_load.assert_called_once()
        mock_kv.assert_called_once()

        # 验证加权计算
        # worker-1: 0.9 * 0.3 + 0.8 * 0.3 + 0.7 * 0.4 = 0.27 + 0.24 + 0.28 = 0.79
        # worker-2: 0.5 * 0.3 + 0.4 * 0.3 + 0.6 * 0.4 = 0.15 + 0.12 + 0.24 = 0.51
        # worker-3: 0.7 * 0.3 + 0.6 * 0.3 + 0.8 * 0.4 = 0.21 + 0.18 + 0.32 = 0.71
        assert abs(scores["worker-1"] - 0.79) < 0.01
        assert abs(scores["worker-2"] - 0.51) < 0.01
        assert abs(scores["worker-3"] - 0.71) < 0.01

    @patch("openjiuwentools.infer_router.plugins.scorers.QueueDepthScorer")
    def test_fallback_unknown_scorer_type(self, mock_queue, sample_context):
        """测试降级时遇到未知 scorer 类型"""
        config = {
            "scorers": [
                {"type": "unknown-scorer", "name": "unknown", "weight": 1.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        # 应该返回默认分数
        assert scores == {"worker-1": 0.5}

    @patch("openjiuwentools.infer_router.plugins.scorers.QueueDepthScorer")
    def test_fallback_scorer_initialization_error(self, mock_queue, sample_context):
        """测试降级时 scorer 初始化错误"""
        mock_queue.side_effect = Exception("Initialization error")

        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 1.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        # 应该返回默认分数（因为所有 scorer 都失败了）
        assert scores == {"worker-1": 0.5}

    @patch("openjiuwentools.infer_router.plugins.scorers.QueueDepthScorer")
    @patch("openjiuwentools.infer_router.plugins.scorers.LoadAwareScorer")
    @patch("openjiuwentools.infer_router.plugins.scorers.KVCacheUtilizationScorer")
    def test_fallback_scorer_scoring_error(
        self, mock_kv, mock_load, mock_queue, basic_config, sample_context
    ):
        """测试降级时 scorer 评分错误"""
        mock_queue_instance = MagicMock()
        mock_queue_instance.batch_score.side_effect = Exception("Scoring error")
        mock_queue.return_value = mock_queue_instance

        mock_load_instance = MagicMock()
        mock_load_instance.batch_score.side_effect = Exception("Scoring error")
        mock_load.return_value = mock_load_instance

        mock_kv_instance = MagicMock()
        mock_kv_instance.batch_score.side_effect = Exception("Scoring error")
        mock_kv.return_value = mock_kv_instance

        scorer = CompositeScorer("test_composite", basic_config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        assert scores == {"worker-1": 0.0}


class TestCompositeScorerBoundaryConditions:
    """测试 CompositeScorer 边界条件"""

    def test_score_range_enforcement_negative(self):
        """测试负分数范围强制"""
        scorer = CompositeScorer("test_composite")

        assert scorer._enforce_score_range(-0.5) == 0.0
        assert scorer._enforce_score_range(-1.0) == 0.0
        assert scorer._enforce_score_range(-100.0) == 0.0

    def test_score_range_enforcement_positive(self):
        """测试正分数范围强制"""
        scorer = CompositeScorer("test_composite")

        assert scorer._enforce_score_range(1.5) == 1.0
        assert scorer._enforce_score_range(2.0) == 1.0
        assert scorer._enforce_score_range(100.0) == 1.0

    def test_score_range_enforcement_normal(self):
        """测试正常分数范围"""
        scorer = CompositeScorer("test_composite")

        assert scorer._enforce_score_range(0.0) == 0.0
        assert scorer._enforce_score_range(0.5) == 0.5
        assert scorer._enforce_score_range(1.0) == 1.0

    def test_empty_config(self, sample_context):
        """测试空配置"""
        scorer = CompositeScorer("test_composite", {})
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        assert scores == {"worker-1": 0.5}

    def test_zero_weight(self, sample_context):
        """测试零权重"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 0.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        assert scores["worker-1"] == 0.0

    def test_negative_weight(self, sample_context):
        """测试负权重"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": -1.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        assert scores["worker-1"] == -1.0

    def test_large_weight(self, sample_context):
        """测试大权重"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 1000.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        assert scores["worker-1"] == 1000.0

    def test_missing_worker_in_context(self, sample_context):
        """测试上下文中缺少工作器"""
        scorer = CompositeScorer(
            "test_composite",
            {
                "scorers": [
                    {
                        "type": "QueueDepthScorer",
                        "name": "queue_depth",
                        "weight": 1.0,
                        "config": {},
                    },
                ],
            },
        )
        scorer.initialize()

        # 请求不存在的工作器
        scores = scorer.batch_score(["worker-999"], sample_context)

        # 应该返回默认分数
        assert "worker-999" in scores
        assert isinstance(scores["worker-999"], float)

    def test_build_worker_info_missing_fields(self, sample_context):
        """测试构建工作器信息时缺少字段"""
        scorer = CompositeScorer(
            "test_composite",
            {
                "scorers": [
                    {
                        "type": "QueueDepthScorer",
                        "name": "queue_depth",
                        "weight": 1.0,
                        "config": {},
                    },
                ],
            },
        )

        # 创建缺少字段的工作器（不设置 queue_depth 属性）
        worker = MockWorkerInfo(worker_id="worker-minimal")
        delattr(worker, "queue_depth")

        context = {
            "worker_info": {"worker-minimal": worker},
            "request": {},
        }

        workers_json = scorer._build_worker_info(["worker-minimal"], context)
        workers_data = json.loads(workers_json)

        # 应该使用默认值
        assert workers_data[0]["worker_id"] == "worker-minimal"
        assert workers_data[0]["queue_size"] == 10


class TestWeightedCompositeScorer:
    """测试 WeightedCompositeScorer"""

    def test_initialization(self, weighted_config):
        """测试初始化"""
        scorer = WeightedCompositeScorer("test_weighted", weighted_config)

        assert scorer.name == "test_weighted"
        assert scorer.config == weighted_config

    def test_get_total_weight(self, weighted_config):
        """测试获取总权重"""
        scorer = WeightedCompositeScorer("test_weighted", weighted_config)

        total_weight = scorer.get_total_weight()

        # 2.0 + 3.0 + 5.0 = 10.0
        assert total_weight == 10.0

    @patch("ctypes.CDLL")
    def test_cgo_normalized_scoring(self, mock_cdll, weighted_config, sample_context):
        """测试 CGO 归一化评分"""
        mock_lib = MagicMock()
        mock_cdll.return_value = mock_lib

        # 模拟归一化结果
        mock_result = json.dumps(
            [
                {"worker_id": "worker-1", "score": 0.79},  # 归一化后
                {"worker_id": "worker-2", "score": 0.51},
                {"worker_id": "worker-3", "score": 0.71},
            ]
        ).encode("utf-8")
        mock_lib.CompositeScorerScoreNormalizedJSON.return_value = mock_result

        scorer = WeightedCompositeScorer("test_weighted", weighted_config)
        scorer.initialize()

        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        # 验证归一化分数
        assert scores["worker-1"] == 0.79
        assert scores["worker-2"] == 0.51
        assert scores["worker-3"] == 0.71

    @patch("openjiuwentools.infer_router.plugins.scorers.QueueDepthScorer")
    @patch("openjiuwentools.infer_router.plugins.scorers.LoadAwareScorer")
    @patch("openjiuwentools.infer_router.plugins.scorers.KVCacheUtilizationScorer")
    def test_fallback_normalized_scoring(
        self, mock_kv, mock_load, mock_queue, weighted_config, sample_context
    ):
        """测试降级归一化评分"""
        # Mock scorer 插件
        mock_queue_instance = MagicMock()
        mock_queue_instance.batch_score.return_value = {
            "worker-1": 0.9,
            "worker-2": 0.5,
            "worker-3": 0.7,
        }
        mock_queue.return_value = mock_queue_instance

        mock_load_instance = MagicMock()
        mock_load_instance.batch_score.return_value = {
            "worker-1": 0.8,
            "worker-2": 0.4,
            "worker-3": 0.6,
        }
        mock_load.return_value = mock_load_instance

        mock_kv_instance = MagicMock()
        mock_kv_instance.batch_score.return_value = {
            "worker-1": 0.7,
            "worker-2": 0.6,
            "worker-3": 0.8,
        }
        mock_kv.return_value = mock_kv_instance

        scorer = WeightedCompositeScorer("test_weighted", weighted_config)
        scorer.initialize()

        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        # 验证归一化计算
        # worker-1: (0.9 * 2.0 + 0.8 * 3.0 + 0.7 * 5.0) / 10.0 = (1.8 + 2.4 + 3.5) / 10.0 = 7.7 / 10.0 = 0.77
        # worker-2: (0.5 * 2.0 + 0.4 * 3.0 + 0.6 * 5.0) / 10.0 = (1.0 + 1.2 + 3.0) / 10.0 = 5.2 / 10.0 = 0.52
        # worker-3: (0.7 * 2.0 + 0.6 * 3.0 + 0.8 * 5.0) / 10.0 = (1.4 + 1.8 + 4.0) / 10.0 = 7.2 / 10.0 = 0.72
        assert abs(scores["worker-1"] - 0.77) < 0.01
        assert abs(scores["worker-2"] - 0.52) < 0.01
        assert abs(scores["worker-3"] - 0.72) < 0.01

    def test_normalized_scoring_zero_total_weight(self, sample_context):
        """测试零总权重的归一化评分"""
        config = {
            "scorers": [
                {"type": "queue-depth-scorer", "name": "queue_depth", "weight": 0.0, "config": {}},
            ],
        }

        scorer = WeightedCompositeScorer("test_weighted", config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        # 应该返回默认分数
        assert scores == {"worker-1": 0.5}


class TestFactoryFunctions:
    """测试工厂函数"""

    def test_create_composite_scorer(self, basic_config):
        """测试创建组合评分器"""
        scorer = create_composite_scorer("test", basic_config)

        assert isinstance(scorer, CompositeScorer)
        assert scorer.name == "test"
        assert scorer.config == basic_config

    def test_create_composite_scorer_no_config(self):
        """测试创建组合评分器（无配置）"""
        scorer = create_composite_scorer("test")

        assert isinstance(scorer, CompositeScorer)
        assert scorer.name == "test"
        assert scorer.config == {}

    def test_create_weighted_composite_scorer(self, weighted_config):
        """测试创建加权组合评分器"""
        scorer = create_weighted_composite_scorer("test", weighted_config)

        assert isinstance(scorer, WeightedCompositeScorer)
        assert scorer.name == "test"
        assert scorer.config == weighted_config

    def test_create_weighted_composite_scorer_no_config(self):
        """测试创建加权组合评分器（无配置）"""
        scorer = create_weighted_composite_scorer("test")

        assert isinstance(scorer, WeightedCompositeScorer)
        assert scorer.name == "test"
        assert scorer.config == {}


class TestCompositeScorerEdgeCases:
    """测试 CompositeScorer 边界情况"""

    def test_large_number_of_scorers(self, sample_context):
        """测试大量 scorer"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": f"scorer_{i}", "weight": 0.1, "config": {}}
                for i in range(50)
            ],
        }

        scorer = CompositeScorer("test_composite", config)
        scorer.initialize()

        assert len(scorer._scorer_configs) == 50

    def test_large_number_of_workers(self, sample_context):
        """测试大量工作器"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 1.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)
        scorer.initialize()

        worker_ids = [f"worker-{i}" for i in range(100)]
        scores = scorer.batch_score(worker_ids, sample_context)

        assert len(scores) == 100

    def test_config_with_extra_fields(self):
        """测试包含额外字段的配置"""
        config = {
            "scorers": [
                {
                    "type": "QueueDepthScorer",
                    "name": "queue_depth",
                    "weight": 1.0,
                    "config": {},
                    "extra_field": "value",
                },
            ],
            "debug": False,
            "extra_config": "value",
        }

        scorer = CompositeScorer("test_composite", config)

        # 应该忽略额外字段
        assert len(scorer._scorer_configs) == 1

    def test_scorer_config_missing_type(self):
        """测试 scorer 配置缺少 type"""
        config = {
            "scorers": [
                {"name": "queue_depth", "weight": 1.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)

        # 应该使用空字符串作为 type（通过 get 方法获取）
        go_config = json.loads(scorer._go_config)
        assert go_config["scorers"][0]["type"] == ""

    def test_scorer_config_missing_weight(self):
        """测试 scorer 配置缺少 weight"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)

        # 应该使用默认权重 1.0（通过 get 方法获取）
        go_config = json.loads(scorer._go_config)
        assert go_config["scorers"][0]["weight"] == 1.0

    def test_context_without_worker_info(self, sample_context):
        """测试上下文中没有 worker_info"""
        scorer = CompositeScorer(
            "test_composite",
            {
                "scorers": [
                    {
                        "type": "QueueDepthScorer",
                        "name": "queue_depth",
                        "weight": 1.0,
                        "config": {},
                    },
                ],
            },
        )
        scorer.initialize()

        context = {"request": {}}

        workers_json = scorer._build_worker_info(["worker-1"], context)
        workers_data = json.loads(workers_json)

        assert workers_data[0]["worker_id"] == "worker-1"
        assert workers_data[0]["queue_size"] == 0


class TestCompositeScorerPrecisePrefixCache:
    """测试 CompositeScorer 加载 PrecisePrefixCacheScorer"""

    def test_precise_prefix_cache_scorer_config(self):
        """测试配置中包含 PrecisePrefixCacheScorer"""
        config = {
            "scorers": [
                {
                    "type": "PrecisePrefixCacheScorer",
                    "name": "precise_prefix_cache",
                    "weight": 0.5,
                    "config": {
                        "match_threshold": 0.8,
                        "cache_size": 1000,
                    },
                },
                {
                    "type": "QueueDepthScorer",
                    "name": "queue_depth",
                    "weight": 0.5,
                    "config": {},
                },
            ],
            "debug": True,
        }

        scorer = CompositeScorer("test_composite", config)

        # 验证配置正确解析
        assert len(scorer._scorer_configs) == 2
        assert scorer._scorer_configs[0]["type"] == "PrecisePrefixCacheScorer"
        assert scorer._scorer_configs[0]["name"] == "precise_prefix_cache"
        assert scorer._scorer_configs[0]["weight"] == 0.5
        assert scorer._scorer_configs[0]["config"] == {"match_threshold": 0.8, "cache_size": 1000}

    def test_precise_prefix_cache_scorer_go_config(self):
        """测试构建包含 PrecisePrefixCacheScorer 的 Go 配置"""
        config = {
            "scorers": [
                {
                    "type": "PrecisePrefixCacheScorer",
                    "name": "precise_prefix_cache",
                    "weight": 0.7,
                    "config": {
                        "match_threshold": 0.9,
                        "enable_logging": True,
                    },
                },
            ],
            "debug": False,
        }

        scorer = CompositeScorer("test_composite", config)
        go_config = json.loads(scorer._go_config)

        # 验证 Go 配置正确构建
        assert go_config["debug"] is False
        assert len(go_config["scorers"]) == 1
        assert go_config["scorers"][0]["type"] == "PrecisePrefixCacheScorer"
        assert go_config["scorers"][0]["name"] == "precise_prefix_cache"
        assert go_config["scorers"][0]["weight"] == 0.7
        assert json.loads(go_config["scorers"][0]["config"]) == {
            "match_threshold": 0.9,
            "enable_logging": True,
        }

    def test_precise_prefix_cache_scorer_python_fallback(self, sample_context):
        """测试 PrecisePrefixCacheScorer 在 Python fallback 模式下的处理"""
        config = {
            "scorers": [
                {
                    "type": "precise-prefix-cache-scorer",
                    "name": "precise_prefix_cache",
                    "weight": 1.0,
                    "config": {},
                },
            ],
            "debug": False,
        }

        scorer = CompositeScorer("test_composite", config)
        scorer.initialize()

        # 在 Python fallback 模式下，PrecisePrefixCacheScorer 不在支持的 scorer 列表中
        # 应该被跳过，返回默认分数
        scores = scorer.batch_score(["worker-1"], sample_context)

        # 由于没有有效的 scorer，应该返回 0.5
        assert scores["worker-1"] == 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
