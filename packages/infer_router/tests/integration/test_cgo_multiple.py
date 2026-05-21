"""测试简化的 CGO DLL - 多个 worker"""

import ctypes

dll_path = "./go/scorers/test_cgo_export.dll"
print(f"Testing DLL: {dll_path}")

try:
    lib = ctypes.CDLL(dll_path)
    print("✅ DLL loaded successfully")

    lib.TestScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.TestScoreJSON.restype = ctypes.c_char_p

    # 测试多个 worker
    input_data = b'[{"worker_id": "worker-1", "precise_match_blocks": 8, "total_blocks": 10},{"worker_id": "worker-2", "precise_match_blocks": 2, "total_blocks": 10}]'
    print(f"\nMultiple workers input: {input_data}")

    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), ctypes.c_char_p(input_data))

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
