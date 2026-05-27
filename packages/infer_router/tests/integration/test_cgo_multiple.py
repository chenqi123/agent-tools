"""测试简化的 CGO DLL - 多个 worker"""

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

    # 测试多个 worker
    input_data = (
        b'[{"worker_id": "worker-1", "precise_match_blocks": 8, "total_blocks": 10},'
        b'{"worker_id": "worker-2", "precise_match_blocks": 2, "total_blocks": 10}]'
    )
    logger.info(f"Multiple workers input: {input_data}")

    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), ctypes.c_char_p(input_data))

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
