"""Integration tests for CompositeScorer loading llm-d precise-prefix-cache-scorer"""

import os
import sys
from unittest.mock import MagicMock

import pytest

from openjiuwentools.infer_router.plugins.scorers.composite_scorer import (
    CompositeScorer,
)

sys.modules["fastapi"] = MagicMock()
sys.modules["uvicorn"] = MagicMock()
sys.modules["etcd3"] = MagicMock()


def is_cgo_library_available():
    """Check if CGO library file exists"""
    import platform

    # 根据操作系统选择正确的库文件扩展名
    if platform.system() == "Windows":
        lib_ext = ".dll"
    else:
        lib_ext = ".so"
    lib_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "go", "scorers", "libscorers" + lib_ext
    )
    return os.path.exists(lib_path)


@pytest.fixture
def sample_workers_info():
    return {
        "worker-1": {
            "worker_id": "worker-1",
            "queue_size": 5,
            "precise_match_blocks": 8,
            "total_blocks": 10,
            "context_length_range": "0-8192",
            "context_length": 1024,
            "target_model": "test-model",
        },
        "worker-2": {
            "worker_id": "worker-2",
            "queue_size": 15,
            "precise_match_blocks": 2,
            "total_blocks": 10,
            "context_length_range": "0-8192",
            "context_length": 1024,
            "target_model": "test-model",
        },
        "worker-3": {
            "worker_id": "worker-3",
            "queue_size": 10,
            "precise_match_blocks": 5,
            "total_blocks": 10,
            "context_length_range": "0-8192",
            "context_length": 1024,
            "target_model": "test-model",
        },
    }


@pytest.fixture
def sample_context(sample_workers_info):
    return {
        "worker_info": sample_workers_info,
        "request": {
            "model": "test-model",
            "context_length": 1024,
        },
    }


@pytest.mark.skipif(not is_cgo_library_available(), reason="CGO library not available")
class TestCompositeScorerPrecisePrefixCacheIntegration:
    """Integration tests for loading llm-d precise-prefix-cache-scorer via CGO"""

    def test_cgo_library_exists(self):
        """Test that CGO library file exists"""
        import platform

        if platform.system() == "Windows":
            lib_ext = ".dll"
        else:
            lib_ext = ".so"
        lib_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "go", "scorers", "libscorers" + lib_ext
        )
        assert os.path.exists(lib_path), f"CGO library not found at {lib_path}"
        print("✅ CGO library file exists")

    def test_composite_scorer_with_precise_prefix_cache(self, sample_context):
        """Test CompositeScorer with precise-prefix-cache-scorer via real CGO"""
        config = {
            "scorers": [
                {
                    "type": "precise-prefix-cache-scorer",
                    "name": "precise_prefix_cache",
                    "weight": 1.0,
                    "config": {},
                },
            ],
            "debug": True,
        }

        scorer = CompositeScorer("test_precise_prefix_cache", config)

        scorer.initialize()
        assert scorer._lib is not None, "CGO library failed to load"
        print("✅ CGO library loaded successfully")

        # 进行打分
        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        assert isinstance(scores, dict), "Expected dict result"
        assert len(scores) == 3, "Expected 3 worker scores"

        # 验证分数
        assert abs(scores["worker-1"] - 0.8) < 0.01, (
            f"Expected 0.8 for worker-1, got {scores['worker-1']}"
        )
        assert abs(scores["worker-2"] - 0.2) < 0.01, (
            f"Expected 0.2 for worker-2, got {scores['worker-2']}"
        )
        assert abs(scores["worker-3"] - 0.5) < 0.01, (
            f"Expected 0.5 for worker-3, got {scores['worker-3']}"
        )

        print("✅ PrecisePrefixCacheScorer scoring test passed!")

    def test_composite_scorer_multiple_scorers(self, sample_context):
        """Test CompositeScorer with multiple scorers including precise-prefix-cache-scorer"""
        config = {
            "scorers": [
                {
                    "type": "precise-prefix-cache-scorer",
                    "name": "precise_prefix_cache",
                    "weight": 0.7,
                    "config": {},
                },
                {
                    "type": "queue-depth-scorer",
                    "name": "queue_depth",
                    "weight": 0.3,
                    "config": {},
                },
            ],
            "debug": True,
        }

        scorer = CompositeScorer("test_multiple_scorers", config)

        scorer.initialize()
        assert scorer._lib is not None, "CGO library failed to load"

        worker_ids = ["worker-1", "worker-2", "worker-3"]
        scores = scorer.batch_score(worker_ids, sample_context)

        assert isinstance(scores, dict)
        assert len(scores) == 3

        print(f"✅ Multiple scorers test passed! Scores: {scores}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
