"""测试简化的 CGO DLL - 实际数据"""

import ctypes
import json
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

    lib.TestFreeString.argtypes = [ctypes.c_char_p]
    lib.TestFreeString.restype = None

    # 测试实际数据
    workers = [
        {"worker_id": "worker-1", "precise_match_blocks": 8, "total_blocks": 10},
    ]
    workers_json = json.dumps(workers)
    logger.info(f"Input: {workers_json}")

    result = lib.TestScoreJSON(
        ctypes.c_char_p(b"{}"), ctypes.c_char_p(workers_json.encode("utf-8"))
    )

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        logger.info(f"Result: {result_str}")
        lib.TestFreeString(result)
        logger.info("Success!")
    else:
        logger.error("Result is nil")

except Exception as e:
    logger.error(f"Error: {e}")
    import traceback

    traceback.print_exc()
