"""测试简化的 CGO DLL - json.dumps 输出"""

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

    # 使用 json.dumps 生成输出
    workers = [
        {"worker_id": "worker-1", "precise_match_blocks": 8, "total_blocks": 10},
    ]
    json_output = json.dumps(workers)
    logger.info(f"json.dumps output: {repr(json_output)}")

    # 使用 ensure_ascii=False
    json_output_no_ascii = json.dumps(workers, ensure_ascii=False)
    logger.info(f"json.dumps(ensure_ascii=False) output: {repr(json_output_no_ascii)}")

    # 使用 separators 移除空格
    json_compact = json.dumps(workers, separators=(",", ":"))
    logger.info(f"json.dumps(separators) output: {repr(json_compact)}")

    # 测试 compact 版本
    result = lib.TestScoreJSON(
        ctypes.c_char_p(b"{}"), ctypes.c_char_p(json_compact.encode("utf-8"))
    )

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        logger.info(f"Result with compact JSON: {result_str}")
        logger.info("Success!")
    else:
        logger.error("Result is nil")

except Exception as e:
    logger.error(f"Error: {e}")
    import traceback

    traceback.print_exc()
