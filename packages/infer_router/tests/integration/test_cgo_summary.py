"""C++ 库测试总结"""

import ctypes
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

logger.info("=" * 60)
logger.info("C++ 库测试报告")
logger.info("=" * 60)

# 测试 C++ 库
logger.info("\n1. 测试 C++ 库 (libinfer_router.so)")
logger.info("-" * 40)

try:
    lib = ctypes.CDLL("./csrc/build/libinfer_router.so")
    logger.info("库加载成功")

    # 测试 ScorerListTypes
    lib.ScorerListTypes.argtypes = []
    lib.ScorerListTypes.restype = ctypes.c_char_p

    result = lib.ScorerListTypes()
    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        logger.info(f"可用评分器: {result_str}")
    else:
        logger.error("ScorerListTypes 返回空")

except Exception as e:
    logger.error(f"错误: {e}")
