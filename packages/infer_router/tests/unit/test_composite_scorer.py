"""测试 CompositeScorer 组合评分器"""

import json
import os
import sys
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest

from openjiuwentools.infer_router.plugins.scorers.composite_scorer import (
    CompositeScorer,
    WeightedCompositeScorer,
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


@pytest.fixture(autouse=True)
def cleanup_composite_scorer_state():
    """清理 CompositeScorer 的类级状态"""
    original_lib = CompositeScorer._lib
    original_lib_path = CompositeScorer._lib_path
    yield
    CompositeScorer._lib = original_lib
    CompositeScorer._lib_path = original_lib_path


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
        assert scorer._initialized is True
        assert scorer._lib is not None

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

    @patch.dict(os.environ, {"SCORERS_LIB_PATH": "/custom/path/libscorers.so"})
    def test_initialization_with_lib_path(self):
        """测试通过环境变量指定库路径初始化"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 1.0, "config": {}},
            ],
        }
        CompositeScorer._lib = None
        CompositeScorer._lib_path = None
        scorer = CompositeScorer("test_composite", config)

        assert scorer._lib_path == "/custom/path/libscorers.so"

    def test_build_cpp_config(self, basic_config):
        """测试构建 C++ 端配置"""
        scorer = CompositeScorer("test_composite", basic_config)
        go_config_str = scorer._cpp_config

        go_config = json.loads(go_config_str)

        assert "scorers" in go_config
        assert len(go_config["scorers"]) == 3
        assert go_config["debug"] is False

        # 检查第一个 scorer 配置（C++ 端使用的是转换后的类型名称）
        scorer_0 = go_config["scorers"][0]
        assert scorer_0["type"] == "QueueDepthScorer"
        assert scorer_0["name"] == "queue_depth"
        assert scorer_0["weight"] == 0.3
        assert "config" in scorer_0

    def test_find_library_default(self):
        """测试默认库路径查找"""
        CompositeScorer._lib = None
        CompositeScorer._lib_path = None
        scorer = CompositeScorer("test_composite")

        # 库路径应该包含 infer_router_python（pybind11 模块）
        assert "infer_router_python" in scorer._lib_path


class TestCompositeScorerLifecycle:
    """测试 CompositeScorer 生命周期"""

    def test_initialize(self, basic_config):
        """测试初始化（现在构造时自动初始化）"""
        scorer = CompositeScorer("test_composite", basic_config)

        # 构造时已自动初始化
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

        assert scorer.initialized is True

        scorer.shutdown()

        assert scorer.initialized is False

    def test_initialized_property(self, basic_config):
        """测试 initialized 属性"""
        scorer = CompositeScorer("test_composite", basic_config)

        # 构造时已自动初始化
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

    def test_get_scorers(self, basic_config):
        """测试获取 scorer 列表"""
        scorer = CompositeScorer("test_composite", basic_config)

        scorer_names = scorer.get_scorers()

        assert len(scorer_names) == 3
        assert "queue_depth" in scorer_names
        assert "load_aware" in scorer_names
        assert "kv_cache" in scorer_names


class TestCompositeScorerCGO:
    """测试 CompositeScorer pybind11 功能"""

    @patch("importlib.util.spec_from_file_location")
    def test_pybind11_library_loading(self, mock_spec, basic_config):
        """测试 pybind11 库加载"""
        mock_module = MagicMock()
        mock_spec.return_value.loader.exec_module = MagicMock(
            side_effect=lambda m: m.__dict__.update(mock_module.__dict__)
        )

        CompositeScorer._lib = None
        CompositeScorer._lib_path = None
        scorer = CompositeScorer("test_composite", basic_config)

        # 验证库已加载
        assert scorer._lib is not None

    @patch("importlib.util.spec_from_file_location")
    def test_pybind11_library_loading_failure(self, mock_spec, basic_config):
        """测试 pybind11 库加载失败"""
        mock_spec.side_effect = Exception("Library not found")

        CompositeScorer._lib = None
        CompositeScorer._lib_path = None
        scorer = CompositeScorer("test_composite", basic_config)

        # 库加载失败
        assert scorer._lib is None

    @patch("importlib.util.spec_from_file_location")
    def test_pybind11_scoring(self, mock_spec, basic_config, sample_context):
        """测试 pybind11 评分"""
        mock_module = MagicMock()
        mock_spec.return_value.loader.exec_module = MagicMock(
            side_effect=lambda m: m.__dict__.update(mock_module.__dict__)
        )

        # 模拟 pybind11 返回结果（字符串格式）
        mock_result = json.dumps(
            [
                {"worker_id": "worker-1", "score": 0.8},
                {"worker_id": "worker-2", "score": 0.6},
                {"worker_id": "worker-3", "score": 0.7},
            ]
        )
        mock_module.composite_scorer_score = MagicMock(return_value=mock_result)

        CompositeScorer._lib = None
        CompositeScorer._lib_path = None
        scorer = CompositeScorer("test_composite", basic_config)

        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        assert scores["worker-1"] == 0.8
        assert scores["worker-2"] == 0.6
        assert scores["worker-3"] == 0.7

    @patch("importlib.util.spec_from_file_location")
    def test_pybind11_scoring_json_error(self, mock_spec, basic_config, sample_context):
        """测试 pybind11 评分 JSON 解析错误"""
        mock_module = MagicMock()
        mock_spec.return_value.loader.exec_module = MagicMock(
            side_effect=lambda m: m.__dict__.update(mock_module.__dict__)
        )

        # 返回无效 JSON
        mock_module.composite_scorer_score = MagicMock(return_value="invalid json")

        CompositeScorer._lib = None
        CompositeScorer._lib_path = None
        scorer = CompositeScorer("test_composite", basic_config)

        worker_ids = ["worker-1", "worker-2"]
        scores = scorer.batch_score(worker_ids, sample_context)

        # 应该返回默认分数
        assert len(scores) == 2

    @patch("importlib.util.spec_from_file_location")
    def test_pybind11_scoring_exception(self, mock_spec, basic_config, sample_context):
        """测试 pybind11 评分异常"""
        mock_module = MagicMock()
        mock_spec.return_value.loader.exec_module = MagicMock(
            side_effect=lambda m: m.__dict__.update(mock_module.__dict__)
        )

        # 抛出异常
        mock_module.composite_scorer_score = MagicMock(side_effect=Exception("pybind11 error"))

        CompositeScorer._lib = None
        CompositeScorer._lib_path = None
        scorer = CompositeScorer("test_composite", basic_config)

        worker_ids = ["worker-1"]
        scores = scorer.batch_score(worker_ids, sample_context)

        # 应该降级到 Python 实现
        assert len(scores) == 1


class TestCompositeScorerBoundaryConditions:
    """测试 CompositeScorer 边界条件"""

    def test_empty_config(self, sample_context):
        """测试空配置"""
        scorer = CompositeScorer("test_composite", {})
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        assert scores == {"worker-1": 0.5}

    def test_zero_weight(self, sample_context):
        """测试零权重（C++实现可能返回默认值）"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 0.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)

        scores = scorer.batch_score(["worker-1"], sample_context)

        # C++实现可能返回默认值，验证返回有效分数
        assert 0.0 <= scores["worker-1"] <= 1.0

    def test_negative_weight(self, sample_context):
        """测试负权重（C++实现允许负分数）"""
        config = {
            "scorers": [
                {"type": "queue-depth-scorer", "name": "queue_depth", "weight": -1.0, "config": {}},
            ],
        }

        scorer = CompositeScorer("test_composite", config)

        scores = scorer.batch_score(["worker-1"], sample_context)

        # C++实现允许负权重产生负分数
        assert scores["worker-1"] < 0

    def test_large_weight(self, sample_context):
        """测试大权重（C++实现可能产生大于1的分数）"""
        config = {
            "scorers": [
                {
                    "type": "queue-depth-scorer",
                    "name": "queue_depth",
                    "weight": 1000.0,
                    "config": {},
                },
            ],
        }

        scorer = CompositeScorer("test_composite", config)

        scores = scorer.batch_score(["worker-1"], sample_context)

        # C++实现允许大权重产生大于1的分数
        assert scores["worker-1"] > 1.0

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

    @patch("importlib.util.spec_from_file_location")
    def test_pybind11_normalized_scoring(self, mock_spec, weighted_config, sample_context):
        """测试 pybind11 归一化评分"""
        mock_module = MagicMock()
        mock_spec.return_value.loader.exec_module = MagicMock(
            side_effect=lambda m: m.__dict__.update(mock_module.__dict__)
        )

        # 模拟归一化结果（字符串格式）
        mock_result = json.dumps(
            [
                {"worker_id": "worker-1", "score": 0.79},  # 归一化后
                {"worker_id": "worker-2", "score": 0.51},
                {"worker_id": "worker-3", "score": 0.71},
            ]
        )
        mock_module.composite_scorer_score_normalized = MagicMock(return_value=mock_result)

        CompositeScorer._lib = None
        CompositeScorer._lib_path = None
        scorer = WeightedCompositeScorer("test_weighted", weighted_config)

        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        # 验证归一化分数
        assert scores["worker-1"] == 0.79
        assert scores["worker-2"] == 0.51
        assert scores["worker-3"] == 0.71

    def test_normalized_scoring_zero_total_weight(self, sample_context):
        """测试零总权重的归一化评分"""
        config = {
            "scorers": [
                {"type": "QueueDepthScorer", "name": "queue_depth", "weight": 0.0, "config": {}},
            ],
        }

        scorer = WeightedCompositeScorer("test_weighted", config)
        scorer.initialize()

        scores = scorer.batch_score(["worker-1"], sample_context)

        # 应该返回默认分数
        assert scores == {"worker-1": 0.5}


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
        go_config = json.loads(scorer._cpp_config)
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
        go_config = json.loads(scorer._cpp_config)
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

    def test_precise_prefix_cache_scorer_cpp_config(self):
        """测试构建包含 PrecisePrefixCacheScorer 的 C++ 配置"""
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
        go_config = json.loads(scorer._cpp_config)

        # 验证 C++ 配置正确构建（类型名称已转换）
        assert go_config["debug"] is False
        assert len(go_config["scorers"]) == 1
        assert go_config["scorers"][0]["type"] == "PrecisePrefixCacheScorer"
        assert go_config["scorers"][0]["name"] == "precise_prefix_cache"
        assert go_config["scorers"][0]["weight"] == 0.7
        assert json.loads(go_config["scorers"][0]["config"]) == {
            "match_threshold": 0.9,
            "enable_logging": True,
        }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
