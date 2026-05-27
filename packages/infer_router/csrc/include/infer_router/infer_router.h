#pragma once

#include <cstdint>

#ifdef _WIN32
#define INFER_ROUTER_EXPORT __declspec(dllexport)
#else
#define INFER_ROUTER_EXPORT __attribute__((visibility("default")))
#endif

// C API 接口已移除，推荐使用 pybind11 的 C++ 对象接口

extern "C" {

}
