import logging

from config import AD_NODES_YAML
from .console import interactive_demo
from .runtime import build_demo_runtime


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ad_demo")

def _build_runtime(trace_printer):
    return build_demo_runtime(
        logger=logger,
        trace_printer=trace_printer,
        preset=AD_NODES_YAML,
    )


if __name__ == "__main__":
    interactive_demo("Ad Routing Demo", _build_runtime, logger)
