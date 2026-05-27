"""测试简化的 CGO DLL - 尝试不同编码"""

import ctypes
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DLL_PATH = "./go/scorers/test_cgo_export.dll"
logger.info(f"Testing DLL: {DLL_PATH}")

try:
    lib = ctypes.CDLL(DLL_PATH)
    logger.info("DLL loaded successfully")

    lib.TestScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.TestScoreJSON.restype = ctypes.c_char_p

    # 测试简单 ASCII 输入
    simple_input = b'[{"worker_id": "a", "precise_match_blocks": 8, "total_blocks": 10}]'
    logger.info(f"Simple input: {simple_input}")

    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), ctypes.c_char_p(simple_input))

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        logger.info(f"Result: {result_str}")
        logger.info("Success!")
    else:
        logger.error("Result is nil")

except Exception as e:
    logger.error(f"Error: {e}")
    import traceback

    traceback.print_exc()
