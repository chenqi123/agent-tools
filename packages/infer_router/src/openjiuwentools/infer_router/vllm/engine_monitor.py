import asyncio
import logging
import os
import signal

logger = logging.getLogger("jiuwen.engine_monitor")

_HEALTH_CHECK_INTERVAL = 2
_ENGINE_SHUTDOWN_TIMEOUT = 30
_DEFAULT_STATS_INTERVAL = 10.0


class EngineMonitor:
    """监控 vLLM 引擎健康状态，引擎异常时触发进程退出；同时周期性刷新引擎统计日志。"""

    def __init__(self, engine, shutdown_event: asyncio.Event) -> None:
        self.engine = engine
        self.shutdown_event = shutdown_event
        self._health_task = asyncio.create_task(self._check_health())
        self._stats_task = asyncio.create_task(self._periodic_log_stats())
        logger.info("EngineMonitor started")

    def stop(self) -> None:
        self._health_task.cancel()
        self._stats_task.cancel()

    def _shutdown_engine(self) -> None:
        def _timeout_handler(signum, frame):
            raise TimeoutError("Engine shutdown timed out")

        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(_ENGINE_SHUTDOWN_TIMEOUT)
        try:
            if hasattr(self.engine, "shutdown"):
                self.engine.shutdown()
        except Exception as e:
            logger.warning("Engine shutdown failed: %s", e)
        finally:
            signal.alarm(0)

    async def _wait_or_shutdown(self, timeout: float) -> bool:
        """等待 shutdown_event 或超时，返回 True 表示收到 shutdown 信号。"""
        try:
            await asyncio.wait_for(self.shutdown_event.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def _check_health(self) -> None:
        while True:
            try:
                if self.shutdown_event.is_set():
                    logger.info("Shutdown event detected, stopping health monitoring")
                    break

                await self.engine.check_health()

                if await self._wait_or_shutdown(_HEALTH_CHECK_INTERVAL):
                    logger.info("Shutdown event detected, stopping health monitoring")
                    break
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Engine health check failed: %s", e, exc_info=True)
                logger.warning("Engine is dead, shutting down process")
                self._shutdown_engine()
                os._exit(1)

    async def _periodic_log_stats(self) -> None:
        try:
            interval = float(os.environ.get("VLLM_LOG_STATS_INTERVAL", str(_DEFAULT_STATS_INTERVAL)))
        except ValueError:
            interval = _DEFAULT_STATS_INTERVAL

        if interval <= 0:
            return
        if not getattr(self.engine, "log_stats", True):
            return

        while True:
            try:
                if self.shutdown_event.is_set():
                    break
                if await self._wait_or_shutdown(interval):
                    break
                await self.engine.do_log_stats()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.debug("Error in periodic stats logging", exc_info=True)
