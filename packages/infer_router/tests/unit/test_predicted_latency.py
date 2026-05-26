"""延迟预测模块测试"""

from unittest.mock import MagicMock, patch

import pytest

from openjiuwentools.infer_router.plugins.predicted_latency import (
    DefaultConfig,
    LatencyConfig,
    LatencyPredictor,
    LatencyScorer,
    PredictedLatencyPlugin,
    PredictionRequest,
    PredictionResponse,
    TrainingSample,
)


class TestLatencyPredictor:
    """延迟预测器测试"""

    def test_predict_single(self):
        """测试单次预测"""
        predictor = LatencyPredictor(host="localhost", port=8080)

        # Mock httpx 响应 - 服务返回的字段名是 ttft_ms 和 tpot_ms
        with patch.object(predictor, "_started", True):
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"predictions": [{"ttft_ms": 100.0, "tpot_ms": 5.0}]}

            predictor.client = MagicMock()
            predictor.client.post.return_value = mock_response

            result = predictor.predict_single(
                model_name="test-model",
                input_tokens=100,
                output_tokens=10,
            )

            assert result.ttft == 100.0
            assert result.tpot == 5.0

    def test_predict_batch(self):
        """测试批量预测"""
        predictor = LatencyPredictor(host="localhost", port=8080)

        with patch.object(predictor, "_started", True):
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "predictions": [
                    {"ttft_ms": 100.0, "tpot_ms": 5.0},
                    {"ttft_ms": 150.0, "tpot_ms": 6.0},
                ]
            }

            predictor.client = MagicMock()
            predictor.client.post.return_value = mock_response

            requests = [
                PredictionRequest(model_name="test", input_tokens=100, output_tokens=10),
                PredictionRequest(model_name="test", input_tokens=200, output_tokens=20),
            ]

            results = predictor.predict(requests)

            assert len(results) == 2
            assert results[0].ttft == 100.0
            assert results[1].ttft == 150.0

    def test_train(self):
        """测试训练样本提交"""
        predictor = LatencyPredictor(host="localhost", port=8080)

        with patch.object(predictor, "_started", True):
            mock_response = MagicMock()
            mock_response.status_code = 200

            predictor.client = MagicMock()
            predictor.client.post.return_value = mock_response

            samples = [
                TrainingSample(
                    model_name="test",
                    input_tokens=100,
                    output_tokens=10,
                    ttft=100.0,
                    tpot=5.0,
                )
            ]

            result = predictor.train(samples)

            assert result is True


class TestPredictedLatencyPlugin:
    """延迟预测插件测试"""

    @pytest.fixture
    def plugin(self):
        """创建插件实例"""
        config = {
            "sampling_mean": 1000,
            "slo_buffer_factor": 1.0,
            "context_ttl": 300,
            "predict_in_produce": True,
        }
        return PredictedLatencyPlugin("test_plugin", config)

    def test_produce(self, plugin):
        """测试 Produce 阶段"""
        # Mock 预测器
        plugin.predictor.predict = MagicMock(
            return_value=[
                PredictionResponse(ttft=100.0, tpot=5.0),
                PredictionResponse(ttft=150.0, tpot=6.0),
            ]
        )

        request = {
            "request_id": "test-request-1",
            "model": "test-model",
            "input_tokens": 100,
            "output_tokens": 10,
            "prompt": "Hello world",
            "headers": {},
        }

        endpoints = [
            {"name": "endpoint-1", "address": "127.0.0.1", "port": 8080},
            {"name": "endpoint-2", "address": "127.0.0.1", "port": 8081},
        ]

        result = plugin.produce(request, endpoints)

        assert "predictions" in result
        assert "endpoint-1" in result["predictions"]
        assert result["predictions"]["endpoint-1"]["ttft"] == 100.0

    def test_pre_request(self, plugin):
        """测试 PreRequest 阶段"""
        # 先创建上下文
        request = {
            "request_id": "test-request-1",
            "model": "test-model",
            "input_tokens": 100,
            "headers": {"x-slo-tpot-ms": "10.0"},
        }

        # 先调用 produce 创建上下文
        plugin.predictor.predict = MagicMock(return_value=[])
        plugin.produce(request, [])

        # 然后调用 pre_request
        scheduling_result = {
            "endpoint": {"name": "endpoint-1", "address": "127.0.0.1", "port": 8080},
        }

        plugin.pre_request(request, scheduling_result)

        # 验证队列中有请求
        count = plugin.get_endpoint_running_request_count("endpoint-1")
        assert count == 1

    def test_record_response(self, plugin):
        """测试记录响应"""
        # 创建上下文
        request = {
            "request_id": "test-request-1",
            "model": "test-model",
            "input_tokens": 100,
        }

        plugin.predictor.predict = MagicMock(return_value=[])
        plugin.produce(request, [])

        # 设置目标端点
        scheduling_result = {
            "endpoint": {"name": "endpoint-1", "address": "127.0.0.1", "port": 8080},
        }
        plugin.pre_request(request, scheduling_result)

        # Mock 训练方法
        plugin.predictor.train = MagicMock(return_value=True)

        # 记录响应
        response = {
            "ttft": 100.0,
            "tpot_observations": [5.0, 5.1, 4.9],
        }

        plugin.record_response(request, response)

        # 验证上下文已删除
        ctx = plugin._get_context("test-request-1")
        assert ctx is None


class TestLatencyScorer:
    """延迟评分器测试"""

    @pytest.fixture
    def scorer(self):
        """创建评分器实例"""
        config = {
            "normalize": True,
            "min_score": 0.0,
            "max_score": 1.0,
            "strategy": "linear",
            "scale": 1000.0,
        }
        return LatencyScorer("test_scorer", config)

    def test_score_single(self, scorer):
        """测试单个评分"""
        context = {
            "latency_predictions": {
                "worker-1": {"ttft": 100.0, "tpot": 5.0},
            }
        }

        score = scorer.score("worker-1", context)

        # 线性策略: 1 - 100/1000 = 0.9
        assert abs(score - 0.9) < 0.001

    def test_batch_score(self, scorer):
        """测试批量评分"""
        context = {
            "latency_predictions": {
                "worker-1": {"ttft": 100.0, "tpot": 5.0},
                "worker-2": {"ttft": 200.0, "tpot": 6.0},
                "worker-3": {"ttft": 50.0, "tpot": 4.0},
            }
        }

        scores = scorer.batch_score(["worker-1", "worker-2", "worker-3"], context)

        assert len(scores) == 3
        # 归一化后，最低延迟的 worker 应该有最高分数
        assert scores["worker-3"] >= scores["worker-1"]
        assert scores["worker-1"] >= scores["worker-2"]

    def test_score_no_prediction(self, scorer):
        """测试没有预测结果的情况"""
        context = {"latency_predictions": {}}

        score = scorer.score("worker-1", context)

        # 没有预测结果应该返回最低分
        assert score == 0.0

    def test_exponential_strategy(self):
        """测试指数策略"""
        config = {
            "normalize": False,
            "strategy": "exponential",
            "scale": 1000.0,
        }
        scorer = LatencyScorer("test_scorer", config)

        context = {
            "latency_predictions": {
                "worker-1": {"ttft": 100.0, "tpot": 5.0},
            }
        }

        score = scorer.score("worker-1", context)

        # exp(-100/1000) = exp(-0.1) ≈ 0.9048
        assert abs(score - 0.9048) < 0.001


class TestLatencyConfig:
    """配置类测试"""

    def test_default_config(self):
        """测试默认配置"""
        config = DefaultConfig

        assert config.sampling_mean == 1000
        assert config.slo_buffer_factor == 1.0
        assert config.context_ttl == 300
        assert config.predict_in_produce is True

    def test_from_dict(self):
        """测试从字典创建配置"""
        data = {
            "sampling_mean": 2000,
            "slo_buffer_factor": 1.5,
            "context_ttl": 600,
            "predict_in_produce": False,
            "sidecar_config": {"host": "127.0.0.1", "port": 9090},
        }

        config = LatencyConfig.from_dict(data)

        assert config.sampling_mean == 2000
        assert config.slo_buffer_factor == 1.5
        assert config.context_ttl == 600
        assert config.predict_in_produce is False
        assert config.sidecar_config.host == "127.0.0.1"
        assert config.sidecar_config.port == 9090

    def test_validate(self):
        """测试配置验证"""
        config = LatencyConfig(
            sampling_mean=-1,  # 无效值
        )

        with pytest.raises(ValueError):
            config.validate()


class TestLatencyManager:
    """延迟预测管理器测试"""

    def test_init_and_start_stop(self):
        """测试管理器的初始化和启动/停止"""
        from openjiuwentools.infer_router.plugins.predicted_latency.manager import (
            LatencyManager,
        )

        manager = LatencyManager()
        assert manager.plugin is None
        assert manager._started is False

        manager.start()
        assert manager._started is True
        assert manager.plugin is not None

        manager.stop()
        assert manager._started is False

    def test_produce_no_plugin(self):
        """测试没有插件时的produce调用"""
        from openjiuwentools.infer_router.plugins.predicted_latency.manager import LatencyManager

        manager = LatencyManager()
        result = manager.produce({"request_id": "test"}, [])
        assert result == {}

    def test_record_response_no_plugin(self):
        """测试没有插件时的record_response调用"""
        from openjiuwentools.infer_router.plugins.predicted_latency.manager import LatencyManager

        manager = LatencyManager()
        manager.record_response({"request_id": "test"}, {"ttft": 100.0})

    def test_global_manager(self):
        """测试全局管理器"""
        from openjiuwentools.infer_router.plugins.predicted_latency.manager import (
            get_latency_manager,
            init_latency_manager,
        )

        manager = init_latency_manager()
        assert get_latency_manager() is manager


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
