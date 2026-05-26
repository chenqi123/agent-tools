"""测试 CompositeScorerScoreJSON 函数"""

import ctypes
import json

dll_path = "./go/scorers/libscorers.dll"
print(f"Testing DLL: {dll_path}")

try:
    lib = ctypes.CDLL(dll_path)
    print("✅ DLL loaded successfully")

    # 设置函数签名
    lib.CompositeScorerScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.CompositeScorerScoreJSON.restype = ctypes.c_char_p

    lib.ScorerFreeString.argtypes = [ctypes.c_char_p]
    lib.ScorerFreeString.restype = None

    # 测试配置
    config = {
        "scorers": [
            {
                "name": "precise_prefix_cache",
                "type": "precise-prefix-cache-scorer",
                "weight": 1.0,
                "config": "{}",
            }
        ]
    }
    config_json = json.dumps(config, separators=(",", ":"))
    print(f"\nConfig: {config_json}")

    # 测试工作器数据
    workers = [
        {"worker_id": "worker-1", "precise_match_blocks": 8, "total_blocks": 10},
    ]
    workers_json = json.dumps(workers, separators=(",", ":"))
    print(f"Workers: {workers_json}")

    # 调用函数
    print("\nCalling CompositeScorerScoreJSON...")
    result = lib.CompositeScorerScoreJSON(
        ctypes.c_char_p(config_json.encode("utf-8")), ctypes.c_char_p(workers_json.encode("utf-8"))
    )

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        print(f"Result: {result_str}")
        lib.ScorerFreeString(result)
        print("✅ Success!")
    else:
        print("❌ Result is nil")

except Exception as e:
    print(f"❌ Error: {type(e).__name__}: {e}")
    import traceback

    traceback.print_exc()
