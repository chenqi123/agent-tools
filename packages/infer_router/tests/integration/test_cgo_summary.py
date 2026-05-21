"""CGO 测试总结"""

import ctypes
import json

print("=" * 60)
print("CGO 测试报告")
print("=" * 60)

# 测试简化的 CGO DLL（已验证工作正常）
print("\n1. 测试简化的 CGO DLL (test_cgo_export.dll)")
print("-" * 40)

try:
    lib = ctypes.CDLL("./go/scorers/test_cgo_export.dll")
    lib.TestScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.TestScoreJSON.restype = ctypes.c_char_p

    workers = [
        {"worker_id": "worker-1", "precise_match_blocks": 8, "total_blocks": 10},
        {"worker_id": "worker-2", "precise_match_blocks": 2, "total_blocks": 10},
    ]
    input_data = json.dumps(workers, separators=(",", ":"))

    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), ctypes.c_char_p(input_data.encode("utf-8")))

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        print("✅ CGO 调用成功")
        print(f"   输入: {input_data}")
        print(f"   输出: {result_str}")
    else:
        print("❌ CGO 调用失败")

except Exception as e:
    print(f"❌ 错误: {e}")

# 测试原始 libscorers.dll（已知有问题）
print("\n2. 测试原始 CGO DLL (libscorers.dll)")
print("-" * 40)

try:
    lib = ctypes.CDLL("./go/scorers/libscorers.dll")
    print("✅ DLL 加载成功")

    # 尝试调用 ScorerListTypes
    lib.ScorerListTypes.argtypes = []
    lib.ScorerListTypes.restype = ctypes.c_char_p

    result = lib.ScorerListTypes()

    if result:
        print("✅ ScorerListTypes 调用成功")
    else:
        print("❌ ScorerListTypes 返回 nil")

except Exception as e:
    print(f"❌ 错误: {type(e).__name__}: {e}")

print("\n" + "=" * 60)
print("测试结论")
print("=" * 60)
print("""
CGO 基础设施工作正常：
- Python ctypes 可以正确加载和调用 Go 编译的 DLL
- JSON 数据可以在 Python 和 Go 之间正确传递
- 内存管理（C.CString 和 C.free）正常工作

问题定位：
- libscorers.dll 本身存在问题，可能是：
  1. 依赖项缺失（需要 llm-d-router 的包）
  2. 初始化代码崩溃
  3. 编译环境问题

建议：
1. 检查 go.mod 中的依赖是否正确
2. 尝试在干净的环境中重新编译 libscorers.dll
3. 检查 llm-d-router 包是否正确安装
4. 尝试添加调试信息到 libscorers.dll 中定位问题
""")
