"""测试简化的 CGO DLL - 空输入"""

import ctypes

dll_path = "./go/scorers/test_cgo_export.dll"
print(f"Testing DLL: {dll_path}")

try:
    lib = ctypes.CDLL(dll_path)
    print("✅ DLL loaded successfully")

    lib.TestScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.TestScoreJSON.restype = ctypes.c_char_p

    # 测试空输入
    print("\nTest 1: None workers")
    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), None)
    if result:
        print(f"Result: {ctypes.string_at(result)}")
    else:
        print("Result is nil")

    print("\nTest 2: Empty workers array")
    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), ctypes.c_char_p(b"[]"))
    if result:
        print(f"Result: {ctypes.string_at(result)}")
    else:
        print("Result is nil")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
