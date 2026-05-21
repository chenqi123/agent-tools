"""检查 DLL 导出的函数"""

import ctypes

dll_path = "./go/scorers/test_cgo_export.dll"
print(f"Checking DLL: {dll_path}")

try:
    lib = ctypes.CDLL(dll_path)
    print("✅ DLL loaded successfully")

    # 尝试获取所有属性
    attrs = [attr for attr in dir(lib) if not attr.startswith("_")]
    print(f"\nAvailable functions/attributes ({len(attrs)}):")
    for attr in sorted(attrs)[:20]:
        print(f"  {attr}")

    # 尝试调用可能的函数
    print("\nTrying to call functions...")

    func_names = ["TestScoreJSON", "TestFreeString", "testscorejson", "testfreestring"]

    for name in func_names:
        if hasattr(lib, name):
            print(f"Found: {name}")
            try:
                func = getattr(lib, name)
                print(f"  Type: {type(func)}")
            except Exception as e:
                print(f"  Error: {e}")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
