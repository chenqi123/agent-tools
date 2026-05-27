"""专门测试 CGO 库加载的测试用例"""

import ctypes
import logging
import os
import sys
from unittest.mock import MagicMock

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.modules["fastapi"] = MagicMock()
sys.modules["uvicorn"] = MagicMock()
sys.modules["etcd3"] = MagicMock()

LIB_PATH = "./go/scorers/libscorers.dll"


def test_cgo_library_load():
    """测试 CGO 库能否成功加载"""
    if not os.path.exists(LIB_PATH):
        logger.error(f"CGO library not found at {LIB_PATH}")
        return False

    try:
        logger.info(f"Loading CGO library: {LIB_PATH}")
        lib = ctypes.CDLL(LIB_PATH)

        # 测试基本函数调用
        logger.info("Testing ScorerListTypes...")
        lib.ScorerListTypes.argtypes = []
        lib.ScorerListTypes.restype = ctypes.c_char_p

        result = lib.ScorerListTypes()
        if result:
            result_str = ctypes.string_at(result).decode("utf-8")
            logger.info(f"Available scorers: {result_str}")

            # 释放内存
            lib.ScorerFreeString.argtypes = [ctypes.c_char_p]
            lib.ScorerFreeString.restype = None
            lib.ScorerFreeString(result)

            logger.info("CGO library loaded successfully!")
            return True
        else:
            logger.error("ScorerListTypes returned nil")
            return False

    except Exception as e:
        logger.error(f"Failed to load CGO library: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_cgo_simple_scorer():
    """测试单个 scorer 的 CGO 调用"""
    if not os.path.exists(LIB_PATH):
        logger.error(f"CGO library not found at {LIB_PATH}")
        return False

    try:
        lib = ctypes.CDLL(LIB_PATH)

        lib.ScorerScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.ScorerScoreJSON.restype = ctypes.c_char_p

        lib.ScorerFreeString.argtypes = [ctypes.c_char_p]
        lib.ScorerFreeString.restype = None

        # 测试队列深度评分器（最简单的评分器之一）
        scorer_type = ctypes.c_char_p(b"queue-depth-scorer")
        config = ctypes.c_char_p(b"{}")
        workers = ctypes.c_char_p(b'[{"worker_id": "worker-1", "queue_size": 5}]')

        logger.info("Testing QueueDepthScorer via CGO...")
        result = lib.ScorerScoreJSON(scorer_type, config, workers)

        if result:
            result_str = ctypes.string_at(result).decode("utf-8")
            logger.info(f"Result: {result_str}")
            lib.ScorerFreeString(result)
            logger.info("CGO scorer call successful!")
            return True
        else:
            logger.error("ScorerScoreJSON returned nil")
            return False

    except Exception as e:
        logger.error(f"CGO scorer call failed: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Testing CGO Library Loading")
    logger.info("=" * 60)

    success = test_cgo_library_load()

    if success:
        logger.info("\n" + "=" * 60)
        logger.info("Testing CGO Scorer Call")
        logger.info("=" * 60)
        test_cgo_simple_scorer()
