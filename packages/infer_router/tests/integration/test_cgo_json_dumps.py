"""测试简化的 CGO DLL - json.dumps 输出"""

import ctypes
import json

dll_path = "./go/scorers/test_cgo_export.dll"
print(f"Testing DLL: {dll_path}")

try:
    lib = ctypes.CDLL(dll_path)
    print("✅ DLL loaded successfully")

    lib.TestScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.TestScoreJSON.restype = ctypes.c_char_p

    # 使用 json.dumps 生成输出
    workers = [
        {"worker_id": "worker-1", "precise_match_blocks": 8, "total_blocks": 10},
    ]
    json_output = json.dumps(workers)
    print(f"\njson.dumps output: {repr(json_output)}")

    # 使用 ensure_ascii=False
    json_output_no_ascii = json.dumps(workers, ensure_ascii=False)
    print(f"json.dumps(ensure_ascii=False) output: {repr(json_output_no_ascii)}")

    # 使用 separators 移除空格
    json_compact = json.dumps(workers, separators=(",", ":"))
    print(f"json.dumps(separators) output: {repr(json_compact)}")

    # 测试 compact 版本
    result = lib.TestScoreJSON(
        ctypes.c_char_p(b"{}"), ctypes.c_char_p(json_compact.encode("utf-8"))
    )

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        print(f"\nResult with compact JSON: {result_str}")
        print("✅ Success!")
    else:
        print("❌ Result is nil")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
