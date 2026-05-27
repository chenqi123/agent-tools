"""测试简化的 CGO DLL"""

import ctypes
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DLL_PATH = "./csrc/build/libinfer_router.so"
logger.info(f"Testing DLL: {DLL_PATH}")

try:
    lib = ctypes.CDLL(DLL_PATH)
    logger.info("DLL loaded successfully")

    lib.TestScoreJSON.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.TestScoreJSON.restype = ctypes.c_char_p

    lib.TestFreeString.argtypes = [ctypes.c_char_p]
    lib.TestFreeString.restype = None

    workers = [
        {"worker_id": "worker-1", "precise_match_blocks": 8, "total_blocks": 10},
        {"worker_id": "worker-2", "precise_match_blocks": 2, "total_blocks": 10},
    ]
    workers_json = json.dumps(workers)
    workers_bytes = workers_json.encode("utf-8")

    logger.info(f"Input: {workers_json}")

    result = lib.TestScoreJSON(ctypes.c_char_p(b"{}"), ctypes.c_char_p(workers_bytes))

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        logger.info(f"Result: {result_str}")
        lib.TestFreeString(result)
        logger.info("CGO call successful!")
    else:
        logger.error("Result is nil")

except Exception as e:
    logger.error(f"Error: {e}")
    import traceback

    traceback.print_exc()
