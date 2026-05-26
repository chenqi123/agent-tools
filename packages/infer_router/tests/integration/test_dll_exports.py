"""检查 DLL 导出的函数"""

import ctypes
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DLL_PATH = "./csrc/build/libinfer_router.so"
logger.info(f"Checking DLL: {DLL_PATH}")

try:
    lib = ctypes.CDLL(DLL_PATH)
    logger.info("DLL loaded successfully")

    # 尝试获取所有属性
    attrs = [attr for attr in dir(lib) if not attr.startswith("_")]
    logger.info(f"\nAvailable functions/attributes ({len(attrs)}):")
    for attr in sorted(attrs)[:20]:
        logger.info(f"  {attr}")

    # 尝试调用可能的函数
    logger.info("\nTrying to call functions...")

    func_names = ["TestScoreJSON", "TestFreeString", "testscorejson", "testfreestring"]

    for name in func_names:
        if hasattr(lib, name):
            logger.info(f"Found: {name}")
            try:
                func = getattr(lib, name)
                logger.info(f"  Type: {type(func)}")
            except Exception as e:
                logger.error(f"  Error: {e}")

except Exception as e:
    logger.error(f"Error: {e}")
    import traceback

    traceback.print_exc()
