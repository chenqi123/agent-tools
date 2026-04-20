import logging

from config import DEFAULT_NODES_YAML
from .console import interactive_demo
from .runtime import build_demo_runtime


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("demo")

def _build_runtime(trace_printer):
    return build_demo_runtime(
        logger=logger,
        trace_printer=trace_printer,
        preset=DEFAULT_NODES_YAML,
    )


if __name__ == "__main__":
    interactive_demo("Demo Console", _build_runtime, logger)
