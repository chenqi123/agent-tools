"""专门测试 CGO 库加载的测试用例"""

import ctypes
import os
import sys
from unittest.mock import MagicMock

sys.modules["fastapi"] = MagicMock()
sys.modules["uvicorn"] = MagicMock()
sys.modules["etcd3"] = MagicMock()


def test_cgo_library_load():
    """测试 CGO 库能否成功加载"""
    lib_path = "./go/scorers/libscorers.dll"

    if not os.path.exists(lib_path):
        print(f"CGO library not found at {lib_path}")
        return False

    try:
        print(f"Loading CGO library: {lib_path}")
        lib = ctypes.CDLL(lib_path)

        # 测试基本函数调用
        print("Testing ScorerListTypes...")
        lib.ScorerListTypes.argtypes = []
        lib.ScorerListTypes.restype = ctypes.c_char_p

        result = lib.ScorerListTypes()
        if result:
            result_str = ctypes.string_at(result).decode("utf-8")
            print(f"Available scorers: {result_str}")

            # 释放内存
            lib.ScorerFreeString.argtypes = [ctypes.c_char_p]
            lib.ScorerFreeString.restype = None
            lib.ScorerFreeString(result)

            print("✅ CGO library loaded successfully!")
            return True
        else:
            print("❌ ScorerListTypes returned nil")
            return False

    except Exception as e:
        print(f"❌ Failed to load CGO library: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_cgo_simple_scorer():
    """测试单个 scorer 的 CGO 调用"""
    lib_path = "./go/scorers/libscorers.dll"

    if not os.path.exists(lib_path):
        print(f"CGO library not found at {lib_path}")
        return False

    try:
        lib = ctypes.CDLL(lib_path)

        lib.ScorerScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.ScorerScoreJSON.restype = ctypes.c_char_p

        lib.ScorerFreeString.argtypes = [ctypes.c_char_p]
        lib.ScorerFreeString.restype = None

        # 测试队列深度评分器（最简单的评分器之一）
        scorer_type = ctypes.c_char_p(b"queue-depth-scorer")
        config = ctypes.c_char_p(b"{}")
        workers = ctypes.c_char_p(b'[{"worker_id": "worker-1", "queue_size": 5}]')

        print("Testing QueueDepthScorer via CGO...")
        result = lib.ScorerScoreJSON(scorer_type, config, workers)

        if result:
            result_str = ctypes.string_at(result).decode("utf-8")
            print(f"Result: {result_str}")
            lib.ScorerFreeString(result)
            print("✅ CGO scorer call successful!")
            return True
        else:
            print("❌ ScorerScoreJSON returned nil")
            return False

    except Exception as e:
        print(f"❌ CGO scorer call failed: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("Testing CGO Library Loading")
    print("=" * 60)

    success = test_cgo_library_load()

    if success:
        print("\n" + "=" * 60)
        print("Testing CGO Scorer Call")
        print("=" * 60)
        test_cgo_simple_scorer()
