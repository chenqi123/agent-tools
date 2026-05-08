"""
openjiuwentools-infer-router

KV Cache aware inference routing system for vLLM and SGLang.
"""

__version__ = "0.1.0"

# 命名空间包设置
try:
    import pkgutil

    __path__ = pkgutil.extend_path(__path__, __name__)
except ImportError:
    pass

from openjiuwentools.infer_router.config.config import settings
from openjiuwentools.infer_router.kv_cache.kv_cache import KVCacheManager
from openjiuwentools.infer_router.routing.router import Router
from openjiuwentools.infer_router.worker.worker_manager import WorkerManager

__all__ = [
    "__version__",
    "settings",
    "KVCacheManager",
    "Router",
    "WorkerManager",
]
