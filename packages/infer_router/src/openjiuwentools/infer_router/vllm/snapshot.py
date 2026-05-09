"""快照（Checkpoint / Restore）支持。

通过文件信号 + Unix 信号实现 worker 的快照生命周期：
1. 加载引擎 → quiesce（暂停推理、释放 GPU 显存）
2. 写 ready 文件通知外部编排器「可以做快照了」
3. 等待信号：SIGUSR1 = 快照完成（退出）/ SIGCONT = 恢复（继续服务）

环境变量:
  JIUWEN_SNAPSHOT_SIGNAL_FILE  — 设置后启用快照模式，值为 ready 文件路径
"""

import asyncio
import gc
import logging
import os
import signal

logger = logging.getLogger("jiuwen.snapshot")


class EngineQuiesceController:
    """控制 vLLM 引擎的 quiesce / resume 状态。"""

    def __init__(self, engine) -> None:
        self._engine = engine
        self._is_quiesced = False

    @property
    def is_quiesced(self) -> bool:
        return self._is_quiesced

    async def quiesce(self) -> bool:
        if self._is_quiesced:
            return False
        await self._engine.pause_generation()
        await self._engine.sleep()
        self._is_quiesced = True
        logger.info("Engine quiesced (generation paused, GPU asleep)")
        return True

    async def resume(self) -> bool:
        if not self._is_quiesced:
            return False
        await self._engine.wake_up()
        await self._engine.resume_generation()
        self._is_quiesced = False
        logger.info("Engine resumed (GPU awake, generation active)")
        return True


class SnapshotConfig:
    """基于文件 + Unix 信号的快照生命周期管理。"""

    _ENV_VAR = "JIUWEN_SNAPSHOT_SIGNAL_FILE"

    def __init__(self, ready_file: str) -> None:
        self.ready_file = ready_file
        self._checkpoint_done = asyncio.Event()
        self._restore_done = asyncio.Event()

    @classmethod
    def from_env(cls) -> "SnapshotConfig | None":
        ready_file = os.environ.get(cls._ENV_VAR)
        if not ready_file:
            return None
        return cls(ready_file=ready_file)

    async def run_lifecycle(self, quiesce_ctl: EngineQuiesceController) -> bool:
        """执行快照生命周期，返回 True 表示恢复成功、可继续服务。"""
        logger.info("Quiescing engine for snapshot")
        await quiesce_ctl.quiesce()

        self._install_signal_handlers()
        try:
            with open(self.ready_file, "w") as f:
                f.write("ready")
        except Exception:
            self._remove_signal_handlers()
            raise

        logger.info(
            "Ready for snapshot (file=%s). Waiting for signal: "
            "SIGUSR1=checkpoint complete, SIGCONT=restore complete",
            self.ready_file,
        )

        try:
            event = await self._wait_for_signal()
            if event == "restore":
                logger.info("Restore signal (SIGCONT) received, resuming engine")
                await quiesce_ctl.resume()
                return True

            logger.info("Checkpoint complete signal (SIGUSR1) received, exiting")
            return False
        finally:
            self._remove_signal_handlers()
            try:
                os.unlink(self.ready_file)
            except OSError:
                pass

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGUSR1, self._checkpoint_done.set)
        loop.add_signal_handler(signal.SIGCONT, self._restore_done.set)

    def _remove_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        loop.remove_signal_handler(signal.SIGUSR1)
        loop.remove_signal_handler(signal.SIGCONT)

    async def _wait_for_signal(self) -> str:
        waiters = {
            asyncio.create_task(self._checkpoint_done.wait()): "checkpoint",
            asyncio.create_task(self._restore_done.wait()): "restore",
        }
        try:
            done, pending = await asyncio.wait(
                waiters.keys(), return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            winner = done.pop()
            await winner
            return waiters[winner]
        finally:
            for task in waiters:
                if not task.done():
                    task.cancel()


def try_release_memory(label: str) -> None:
    """强制 GC + malloc_trim，尽量把已释放内存归还给 OS。"""
    pid = os.getpid()

    def _get_rss_kb() -> int:
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1])
        except Exception:
            pass
        return 0

    rss_before = _get_rss_kb()
    collected = gc.collect()
    rss_after_gc = _get_rss_kb()

    try:
        import ctypes
        import ctypes.util
        libc_name = ctypes.util.find_library("c")
        if libc_name:
            ctypes.CDLL(libc_name).malloc_trim(0)
    except Exception:
        pass

    rss_after = _get_rss_kb()
    if rss_before > 0:
        logger.info(
            "[MemRelease:%s] gc freed %d objects, RSS: %.1f MiB → %.1f MiB (gc) → %.1f MiB (trim), "
            "reclaimed %.1f MiB",
            label, collected,
            rss_before / 1024, rss_after_gc / 1024, rss_after / 1024,
            (rss_before - rss_after) / 1024,
        )


async def prepare_snapshot_engine(args, build_engine_fn) -> tuple | None:
    """若快照模式启用，加载引擎 → quiesce → 等待恢复信号，返回 (engine, kv_cfg)。

    返回 None 表示快照模式未启用，调用方应按正常流程构建引擎。
    """
    snapshot_cfg = SnapshotConfig.from_env()
    if snapshot_cfg is None:
        return None

    logger.info("Snapshot mode enabled (signal file: %s)", snapshot_cfg.ready_file)
    args.enable_sleep_mode = True

    engine, kv_cfg, stat_logger_factory = build_engine_fn(args)
    try_release_memory("after_engine_load")

    quiesce_ctl = EngineQuiesceController(engine)
    restored = await snapshot_cfg.run_lifecycle(quiesce_ctl)
    if not restored:
        raise SystemExit(0)

    return engine, kv_cfg, stat_logger_factory
