"""从etcd发现工作器"""

import asyncio
import json
import threading
from collections.abc import Callable

from loguru import logger

from openjiuwentools.plugins.infer_router.discovery.base import WorkerDiscovery
from openjiuwentools.plugins.infer_router.schemas.agent_hints import WorkerInfo


class EtcdDiscovery(WorkerDiscovery):
    """从etcd发现工作器"""

    def __init__(
        self,
        etcd_hosts: list[str] = None,
        etcd_port: int = 2379,
        etcd_prefix: str = "/jiuwen/workers",
        etcd_user: str | None = None,
        etcd_password: str | None = None,
        enable_watch: bool = False,
    ):
        """初始化etcd发现器

        Args:
            etcd_hosts: etcd主机列表
            etcd_port: etcd端口
            etcd_prefix: 工作器信息存储的前缀
            etcd_user: etcd用户名（可选）
            etcd_password: etcd密码（可选）
            enable_watch: 是否启用watch机制实时监听变化

        """
        self.etcd_hosts = etcd_hosts or ["localhost"]
        self.etcd_port = etcd_port
        self.etcd_prefix = etcd_prefix
        self.etcd_user = etcd_user
        self.etcd_password = etcd_password
        self.enable_watch = enable_watch
        self._client = None
        self._watch_task: asyncio.Task | None = None
        self._watch_thread: threading.Thread | None = None
        self._watch_stop_event: threading.Event | None = None
        self._on_change_callback: Callable | None = None

    async def _get_client(self):
        """获取或创建etcd客户端"""
        if self._client is None:
            try:
                import etcd3

                # 构建etcd客户端
                endpoints = [f"{host}:{self.etcd_port}" for host in self.etcd_hosts]

                self._client = etcd3.Etcd3Client(
                    host=self.etcd_hosts[0],
                    port=self.etcd_port,
                    user=self.etcd_user,
                    password=self.etcd_password,
                )

                logger.info(f"Connected to etcd at {endpoints}")
            except ImportError:
                logger.error("etcd3 package not installed. Install it with: pip install etcd3")
                raise
            except Exception as e:
                logger.error(f"Failed to connect to etcd: {e}")
                raise

        return self._client

    async def discover(self) -> list[WorkerInfo]:
        """从etcd读取工作器信息

        Returns:
            List[WorkerInfo]: 工作器列表

        """
        try:
            client = await self._get_client()

            # 获取所有以prefix开头的键
            workers = []
            for value, _metadata in client.get_prefix(self.etcd_prefix):
                try:
                    worker_data = json.loads(value.decode("utf-8"))
                    worker = WorkerInfo(
                        worker_id=worker_data["worker_id"],
                        model=worker_data["model"],
                        url=worker_data["url"],
                        available_memory=worker_data.get("available_memory", 0),
                        current_load=worker_data.get("current_load", 0),
                        cached_prefixes=worker_data.get("cached_prefixes", []),
                    )
                    workers.append(worker)
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse worker data from etcd: {e}")
                except KeyError as e:
                    logger.error(f"Invalid worker data in etcd, missing field {e}")
                except Exception as e:
                    logger.error(f"Failed to process worker data from etcd: {e}")

            logger.info(f"Discovered {len(workers)} workers from etcd")
            return workers

        except Exception as e:
            logger.error(f"Failed to discover workers from etcd: {e}")
            return []

    def set_on_change_callback(self, callback: Callable):
        """设置变化回调函数

        Args:
            callback: 回调函数，当工作器信息发生变化时调用

        """
        self._on_change_callback = callback

    def _watch_worker_changes(self):
        """监听工作器变化的线程函数"""
        try:
            import etcd3

            events_iterator, cancel = self._client.watch_prefix(self.etcd_prefix)

            for event in events_iterator:
                if self._watch_stop_event.is_set():
                    break

                try:
                    if isinstance(event, etcd3.events.PutEvent):
                        # 新增或更新工作器
                        worker_data = json.loads(event.value.decode("utf-8"))
                        worker = WorkerInfo(
                            worker_id=worker_data["worker_id"],
                            model=worker_data["model"],
                            url=worker_data["url"],
                            available_memory=worker_data.get("available_memory", 0),
                            current_load=worker_data.get("current_load", 0),
                            cached_prefixes=worker_data.get("cached_prefixes", []),
                        )
                        logger.info(f"Worker {worker.worker_id} added/updated in etcd")

                        if self._on_change_callback:
                            # 在异步环境中调用回调函数
                            asyncio.run_coroutine_threadsafe(
                                self._on_change_callback("put", worker), asyncio.get_event_loop()
                            )

                    elif isinstance(event, etcd3.events.DeleteEvent):
                        # 删除工作器
                        key = event.key.decode("utf-8")
                        worker_id = key.split("/")[-1]
                        logger.info(f"Worker {worker_id} deleted from etcd")

                        if self._on_change_callback:
                            # 在异步环境中调用回调函数
                            asyncio.run_coroutine_threadsafe(
                                self._on_change_callback("delete", worker_id),
                                asyncio.get_event_loop(),
                            )

                except Exception as e:
                    logger.error(f"Error processing etcd watch event: {e}")

        except Exception as e:
            logger.error(f"Etcd watch thread error: {e}")

    async def start(self):
        """启动发现服务"""
        try:
            await self._get_client()
            logger.info(f"Etcd discovery started with prefix: {self.etcd_prefix}")

            # 如果启用了watch机制，启动watch线程
            if self.enable_watch:
                self._watch_stop_event = threading.Event()
                self._watch_thread = threading.Thread(
                    target=self._watch_worker_changes, daemon=True
                )
                self._watch_thread.start()
                logger.info("Etcd watch mechanism started")

        except Exception as e:
            logger.error(f"Failed to start etcd discovery: {e}")
            raise

    async def stop(self):
        """停止发现服务"""
        # 停止watch线程
        if self._watch_stop_event:
            self._watch_stop_event.set()

        if self._watch_thread:
            self._watch_thread.join(timeout=5)
            self._watch_thread = None

        if self._watch_task:
            self._watch_task.cancel()

        if self._client:
            self._client.close()
            self._client = None

        logger.info("Etcd discovery stopped")
