"""测试简化的 CGO DLL - 空输入"""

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

    # 测试空输入
    logger.info("Test 1: None workers")
    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), None)
    if result:
        logger.info(f"Result: {ctypes.string_at(result)}")
    else:
        logger.info("Result is nil")

    logger.info("Test 2: Empty workers array")
    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), ctypes.c_char_p(b"[]"))
    if result:
        logger.info(f"Result: {ctypes.string_at(result)}")
    else:
        logger.info("Result is nil")

except Exception as e:
    logger.error(f"Error: {e}")
    import traceback

    traceback.print_exc()
