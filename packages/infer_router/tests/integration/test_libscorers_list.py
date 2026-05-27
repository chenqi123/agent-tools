"""测试原始 libscorers.dll 的 ScorerListTypes"""

import ctypes
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DLL_PATH = "./csrc/build/libinfer_router.so"
logger.info(f"Testing DLL: {DLL_PATH}")

try:
    lib = ctypes.CDLL(DLL_PATH)
    logger.info("DLL loaded successfully")

    # 测试 ScorerListTypes
    lib.ScorerListTypes.argtypes = []
    lib.ScorerListTypes.restype = ctypes.c_char_p

    lib.ScorerFreeString.argtypes = [ctypes.c_char_p]
    lib.ScorerFreeString.restype = None

    logger.info("Calling ScorerListTypes...")
    result = lib.ScorerListTypes()

    if result:
        result_str = ctypes.string_at(result).decode("utf-8")
        logger.info(f"Available scorers: {result_str}")
        lib.ScorerFreeString(result)
        logger.info("ScorerListTypes success!")
    else:
        logger.error("ScorerListTypes returned nil")

except Exception as e:
    logger.error(f"Error: {e}")
    import traceback

    traceback.print_exc()
