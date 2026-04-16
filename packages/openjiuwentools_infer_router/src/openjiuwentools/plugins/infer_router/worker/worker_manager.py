import asyncio
import time
from dataclasses import dataclass

import httpx
from loguru import logger

from openjiuwentools.plugins.infer_router.config.config import settings
from openjiuwentools.plugins.infer_router.discovery import (
    ConfigDiscovery,
    EtcdDiscovery,
    WorkerDiscovery,
)
from openjiuwentools.plugins.infer_router.kv_cache.kv_cache import KVCacheManager
from openjiuwentools.plugins.infer_router.schemas.agent_hints import WorkerInfo


@dataclass
class WorkerStatus:
    """工作器状态"""

    worker_id: str
    last_health_check: float
    is_healthy: bool
    response_time: float


class WorkerManager:
    """工作器管理器，负责动态发现和健康检查"""

    def __init__(self, kv_cache_manager: KVCacheManager | None = None):
        self.workers: dict[str, WorkerInfo] = {}
        self.worker_statuses: dict[str, WorkerStatus] = {}
        self.discovery_task: asyncio.Task | None = None
        self.health_check_task: asyncio.Task | None = None
        self.discovery: WorkerDiscovery | None = None
        self.http_client: httpx.AsyncClient | None = None
        self.kv_cache_manager = kv_cache_manager

    def _create_discovery(self) -> WorkerDiscovery:
        """根据配置创建工作器发现器

        Returns:
            WorkerDiscovery: 工作器发现器实例

        """
        discovery_type = settings.worker_discovery_type.lower()

        if discovery_type == "config":
            logger.info(
                f"Using config-based worker discovery with file: {settings.worker_config_path}"
            )
            return ConfigDiscovery(config_path=settings.worker_config_path)
        elif discovery_type == "etcd":
            logger.info(
                f"Using etcd-based worker discovery with hosts: {settings.etcd_hosts}, prefix: {settings.etcd_prefix}"
            )
            discovery = EtcdDiscovery(
                etcd_hosts=settings.etcd_hosts,
                etcd_port=settings.etcd_port,
                etcd_prefix=settings.etcd_prefix,
                etcd_user=settings.etcd_user,
                etcd_password=settings.etcd_password,
                enable_watch=settings.etcd_enable_watch,
            )

            # 如果启用了watch机制，设置回调函数
            if settings.etcd_enable_watch:
                discovery.set_on_change_callback(self._on_worker_change)

            return discovery
        else:
            logger.warning(
                f"Unknown discovery type: {discovery_type}, falling back to config-based discovery"
            )
            return ConfigDiscovery(config_path=settings.worker_config_path)

    async def _on_worker_change(self, event_type: str, data):
        """处理工作器变化事件

        Args:
            event_type: 事件类型（put或delete）
            data: 工作器信息或worker_id

        """
        try:
            if event_type == "put":
                # 新增或更新工作器
                worker = data
                if worker.worker_id not in self.workers:
                    logger.info(f"Worker {worker.worker_id} added via watch")
                    self.workers[worker.worker_id] = worker
                    self.worker_statuses[worker.worker_id] = WorkerStatus(
                        worker_id=worker.worker_id,
                        last_health_check=0,
                        is_healthy=True,
                        response_time=0,
                    )

                    # 注册到 KV Cache 管理器
                    if self.kv_cache_manager:
                        self.kv_cache_manager.register_worker(
                            worker_id=worker.worker_id,
                            engine_type=worker.engine_type,
                            model=worker.model,
                        )
                else:
                    logger.info(f"Worker {worker.worker_id} updated via watch")
                    self.workers[worker.worker_id] = worker

            elif event_type == "delete":
                # 删除工作器
                worker_id = data
                if worker_id in self.workers:
                    logger.info(f"Worker {worker_id} removed via watch")
                    del self.workers[worker_id]
                    if worker_id in self.worker_statuses:
                        del self.worker_statuses[worker_id]

                    # 从 KV Cache 管理器注销
                    if self.kv_cache_manager:
                        self.kv_cache_manager.unregister_worker(worker_id)

        except Exception as e:
            logger.error(f"Error handling worker change event: {e}")

    async def start(self):
        """启动工作器管理服务"""
        logger.info("Starting worker manager...")

        # 创建HTTP客户端，使用优化的连接池配置
        limits = httpx.Limits(
            max_connections=settings.http_pool_connections,
            max_keepalive_connections=settings.http_pool_max_keepalive,
            keepalive_expiry=settings.http_keepalive_expiry,
        )

        self.http_client = httpx.AsyncClient(
            timeout=settings.worker_health_check_timeout,
            limits=limits,
            http2=True,  # 启用HTTP/2支持
        )

        # 创建工作器发现器
        self.discovery = self._create_discovery()
        await self.discovery.start()

        # 如果没有启用watch机制，启动定期发现任务
        if not (settings.worker_discovery_type == "etcd" and settings.etcd_enable_watch):
            self.discovery_task = asyncio.create_task(self._discovery_loop())

        # 启动健康检查任务
        self.health_check_task = asyncio.create_task(self._health_check_loop())

        logger.info("Worker manager started")

    async def stop(self):
        """停止工作器管理服务"""
        logger.info("Stopping worker manager...")

        if self.discovery_task:
            self.discovery_task.cancel()

        if self.health_check_task:
            self.health_check_task.cancel()

        if self.discovery:
            await self.discovery.stop()

        if self.http_client:
            await self.http_client.aclose()

        logger.info("Worker manager stopped")

    async def _discovery_loop(self):
        """工作器发现循环"""
        while True:
            try:
                await self._discover_workers()
            except Exception as e:
                logger.error(f"Worker discovery failed: {e}")

            await asyncio.sleep(settings.worker_discovery_interval)

    async def _health_check_loop(self):
        """健康检查循环"""
        while True:
            try:
                await self._check_all_workers_health()
            except Exception as e:
                logger.error(f"Worker health check failed: {e}")

            await asyncio.sleep(settings.worker_health_check_interval)

    async def _discover_workers(self):
        """发现工作器"""
        if not self.discovery:
            logger.warning("Discovery mechanism not initialized")
            return

        logger.info("Discovering workers...")

        # 使用发现器获取工作器列表
        discovered_workers = await self.discovery.discover()

        # 更新工作器列表
        for worker in discovered_workers:
            if worker.worker_id not in self.workers:
                logger.info(f"Discovered new worker: {worker.worker_id}")
                self.workers[worker.worker_id] = worker
                self.worker_statuses[worker.worker_id] = WorkerStatus(
                    worker_id=worker.worker_id,
                    last_health_check=0,
                    is_healthy=True,
                    response_time=0,
                )

                # 注册到 KV Cache 管理器
                if self.kv_cache_manager:
                    self.kv_cache_manager.register_worker(
                        worker_id=worker.worker_id,
                        engine_type=worker.engine_type,
                        model=worker.model,
                    )
            else:
                # 更新现有工作器信息
                self.workers[worker.worker_id] = worker

        # 移除不再存在的工作器
        discovered_ids = {worker.worker_id for worker in discovered_workers}
        removed_ids = set(self.workers.keys()) - discovered_ids
        for worker_id in removed_ids:
            logger.info(f"Worker {worker_id} no longer exists, removing")
            del self.workers[worker_id]
            if worker_id in self.worker_statuses:
                del self.worker_statuses[worker_id]

            # 从 KV Cache 管理器注销
            if self.kv_cache_manager:
                self.kv_cache_manager.unregister_worker(worker_id)

        logger.info(f"Worker discovery completed. Total workers: {len(self.workers)}")

    async def _check_all_workers_health(self):
        """检查所有工作器的健康状态"""
        logger.debug("Checking health of all workers...")

        tasks = []
        for worker_id in list(self.workers.keys()):
            tasks.append(self._check_worker_health(worker_id))

        await asyncio.gather(*tasks)

    async def _check_worker_health(self, worker_id: str):
        """检查单个工作器的健康状态"""
        start_time = time.time()

        try:
            worker = self.workers.get(worker_id)
            if not worker:
                logger.warning(f"Worker {worker_id} not found")
                return

            # 发送HTTP健康检查请求
            health_url = f"{worker.url}/health"

            try:
                response = await self.http_client.get(health_url)
                is_healthy = response.status_code == 200

                if is_healthy:
                    logger.debug(f"Worker {worker_id} health check passed")
                else:
                    logger.warning(
                        f"Worker {worker_id} health check failed with status {response.status_code}"
                    )

            except httpx.HTTPStatusError as e:
                logger.error(
                    f"Worker {worker_id} health check failed: HTTP {e.response.status_code}"
                )
                is_healthy = False
            except httpx.RequestError as e:
                logger.error(f"Worker {worker_id} health check failed: {e}")
                is_healthy = False

            response_time = time.time() - start_time

            # 更新工作器状态
            self.worker_statuses[worker_id] = WorkerStatus(
                worker_id=worker_id,
                last_health_check=time.time(),
                is_healthy=is_healthy,
                response_time=response_time,
            )

        except Exception as e:
            logger.error(f"Health check failed for worker {worker_id}: {e}")

            # 更新工作器状态为不健康
            self.worker_statuses[worker_id] = WorkerStatus(
                worker_id=worker_id,
                last_health_check=time.time(),
                is_healthy=False,
                response_time=time.time() - start_time,
            )

    def get_healthy_workers(self, model: str) -> list[WorkerInfo]:
        """获取指定模型的健康工作器列表"""
        healthy_workers = []

        for worker_id, worker in self.workers.items():
            status = self.worker_statuses.get(worker_id)

            if status and status.is_healthy and worker.model == model:
                healthy_workers.append(worker)

        return healthy_workers

    def get_worker(self, worker_id: str) -> WorkerInfo | None:
        """获取指定ID的工作器"""
        return self.workers.get(worker_id)

    def get_worker_status(self, worker_id: str) -> WorkerStatus | None:
        """获取指定ID的工作器状态"""
        return self.worker_statuses.get(worker_id)

    def get_all_workers(self) -> dict[str, WorkerInfo]:
        """获取所有工作器"""
        return self.workers.copy()

    def get_all_worker_statuses(self) -> dict[str, WorkerStatus]:
        """获取所有工作器状态"""
        return self.worker_statuses.copy()
