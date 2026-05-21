"""测试原始 libscorers.dll 的 ScorerListTypes"""

import ctypes

dll_path = "./go/scorers/libscorers.dll"
print(f"Testing DLL: {dll_path}")

try:
    lib = ctypes.CDLL(dll_path)
    print("✅ DLL loaded successfully")

    # 测试 ScorerListTypes
    lib.ScorerListTypes.argtypes = []
    lib.ScorerListTypes.restype = ctypes.c_char_p

    lib.ScorerFreeString.argtypes = [ctypes.c_char_p]
    lib.ScorerFreeString.restype = None

    print("\nCalling ScorerListTypes...")
    result = lib.ScorerListTypes()

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        print(f"Available scorers: {result_str}")
        lib.ScorerFreeString(result)
        print("✅ ScorerListTypes success!")
    else:
        print("❌ ScorerListTypes returned nil")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
