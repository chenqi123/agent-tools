"""测试简化的 CGO DLL - 尝试不同编码"""

import ctypes

dll_path = "./go/scorers/test_cgo_export.dll"
print(f"Testing DLL: {dll_path}")

try:
    lib = ctypes.CDLL(dll_path)
    print("✅ DLL loaded successfully")

    lib.TestScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.TestScoreJSON.restype = ctypes.c_char_p

    # 测试简单 ASCII 输入
    simple_input = b'[{"worker_id": "a", "precise_match_blocks": 8, "total_blocks": 10}]'
    print(f"\nSimple input: {simple_input}")

    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), ctypes.c_char_p(simple_input))

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        print(f"Result: {result_str}")
        print("✅ Success!")
    else:
        print("❌ Result is nil")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
