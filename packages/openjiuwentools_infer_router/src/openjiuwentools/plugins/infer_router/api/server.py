import time
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from openjiuwentools.plugins.infer_router.config.config import settings
from openjiuwentools.plugins.infer_router.fault_tolerance.fault_tolerance import (
    CircuitBreaker,
    FallbackHandler,
)
from openjiuwentools.plugins.infer_router.kv_cache.kv_cache import KVCacheManager
from openjiuwentools.plugins.infer_router.monitoring.monitoring import metrics
from openjiuwentools.plugins.infer_router.performance.performance import PerformanceOptimizer
from openjiuwentools.plugins.infer_router.preprocess.preprocessor import Preprocessor
from openjiuwentools.plugins.infer_router.routing.router import Router
from openjiuwentools.plugins.infer_router.schedule.scheduler import Scheduler
from openjiuwentools.plugins.infer_router.schemas.agent_hints import ChatCompletionRequest
from openjiuwentools.plugins.infer_router.worker.worker_manager import WorkerManager

# 初始化组件
preprocessor = Preprocessor()
kvcache_manager = KVCacheManager()
worker_manager = WorkerManager(kv_cache_manager=kvcache_manager)
scheduler = Scheduler(kvcache_manager)
router = Router(scheduler, kvcache_manager, worker_manager)

# 初始化容错组件
circuit_breaker = CircuitBreaker()
fallback_handler = FallbackHandler()

# 初始化性能优化器
performance_optimizer = PerformanceOptimizer(
    rate_limit=settings.request_rate_limit,
    burst_limit=settings.request_burst_limit,
    cache_max_size=settings.response_cache_max_size,
    cache_ttl=settings.response_cache_ttl,
)

# 创建FastAPI应用
app = FastAPI(title="Jiuwen Agent Router", version="1.0.0")

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 暂时注释掉认证中间件，用于调试
# @app.middleware("http")
# async def middleware(request: Request, call_next):
#     return await api_key_auth_middleware(request, call_next)


async def startup_event():
    """应用启动事件"""
    logger.info("Starting Jiuwen Agent Router...")

    # 启动工作器管理器
    await worker_manager.start()

    # 启动指标服务器
    metrics.start_metrics_server()

    logger.info("Jiuwen Agent Router started successfully")


async def shutdown_event():
    """应用关闭事件"""
    logger.info("Shutting down Jiuwen Agent Router...")

    # 停止工作器管理器
    await worker_manager.stop()

    logger.info("Jiuwen Agent Router shutdown completed")


# 注册事件处理器
app.add_event_handler("startup", startup_event)
app.add_event_handler("shutdown", shutdown_event)


@app.post("/v1/chat/completions")
async def chat_completions(chat_request: ChatCompletionRequest):
    """聊天完成API"""
    start_time = time.time()
    endpoint = "/v1/chat/completions"
    method = "POST"

    try:
        # 生成请求ID
        request_id = f"chatcmpl-{uuid.uuid4()}"
        logger.info(
            f"Received request {request_id}: model={chat_request.model}, messages={len(chat_request.messages)}"
        )

        # 解析Agent Hints
        agent_hints = None
        cache_control = None
        if chat_request.jiuwenext:
            if chat_request.jiuwenext.agent_hints:
                agent_hints = chat_request.jiuwenext.agent_hints
                logger.debug(
                    f"Agent Hints found: priority={agent_hints.priority}, "
                    f"estimated_output_tokens={agent_hints.estimated_output_tokens}, "
                    f"next_turn_prefill={agent_hints.next_turn_prefill}, "
                    f"prefix_id={agent_hints.prefix_id}, "
                    f"total_requests={agent_hints.total_requests}, "
                    f"iat={agent_hints.iat}"
                )

                # 记录Agent Hints指标
                metrics.record_agent_hints_request()
                metrics.record_priority(agent_hints.priority or 0)
                metrics.record_estimated_output_tokens(agent_hints.estimated_output_tokens or 128)

            if chat_request.jiuwenext.cache_control:
                cache_control = chat_request.jiuwenext.cache_control
                logger.debug(
                    f"Cache Control found: type={cache_control.type}, ttl={cache_control.ttl}"
                )
        else:
            logger.debug("No Agent Hints provided, using defaults")

        # 预处理转换
        route_hint = preprocessor.process(chat_request, agent_hints, request_id)

        # 路由决策（带重试和熔断）
        from openjiuwentools.plugins.infer_router.fault_tolerance import retry

        @retry(max_attempts=3, delay=0.1, circuit_breaker=circuit_breaker)
        def route_request():
            return router.route(route_hint)

        worker_id = route_request()
        logger.info(f"Request {request_id} routed to worker {worker_id}")

        # 调度处理（带超时设置）
        timeout = 60.0  # 60秒超时
        scheduler.schedule(route_hint, worker_id, timeout=timeout)

        # 记录请求指标
        duration = time.time() - start_time
        metrics.record_request(endpoint, method, 200)
        metrics.record_request_duration(endpoint, method, duration)

        # 模拟响应
        return JSONResponse(
            {
                "id": request_id,
                "object": "chat.completion",
                "created": int(uuid.uuid4().time_low),
                "model": chat_request.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "This is a test response from the router",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            }
        )

    except Exception as e:
        logger.error(f"Error processing request: {e}")

        # 记录错误指标
        duration = time.time() - start_time
        metrics.record_request(endpoint, method, 500)
        metrics.record_request_duration(endpoint, method, duration)

        return JSONResponse(
            status_code=500, content={"error": {"message": str(e), "type": "internal_server_error"}}
        )


@app.get("/health")
async def health_check():
    """健康检查API"""
    # 获取工作器状态
    workers = worker_manager.get_all_workers()
    worker_statuses = worker_manager.get_all_worker_statuses()

    # 获取缓存统计
    cache_stats = kvcache_manager.get_cache_stats()

    # 获取队列状态
    queue_sizes = scheduler.get_all_queue_sizes()

    # 获取性能优化器统计
    perf_stats = performance_optimizer.get_stats()

    return {
        "status": "healthy",
        "components": {
            "preprocessor": "ok",
            "kvcache_manager": "ok",
            "scheduler": "ok",
            "router": "ok",
            "worker_manager": "ok",
            "performance_optimizer": "ok",
        },
        "workers": {
            "total": len(workers),
            "healthy": len([s for s in worker_statuses.values() if s.is_healthy]),
            "details": {
                worker_id: {
                    "is_healthy": status.is_healthy,
                    "last_health_check": status.last_health_check,
                    "response_time": status.response_time,
                }
                for worker_id, status in worker_statuses.items()
            },
        },
        "cache": cache_stats,
        "queues": queue_sizes,
        "performance": perf_stats,
    }


@app.get("/metrics")
async def get_metrics():
    """Prometheus指标接口"""
    from prometheus_client import generate_latest

    return generate_latest()


@app.get("/performance/stats")
async def get_performance_stats():
    """获取性能统计信息"""
    return performance_optimizer.get_stats()


@app.get("/performance/monitor/{metric_name}")
async def get_performance_monitor(metric_name: str, window_seconds: int = 60):
    """获取性能监控数据"""
    stats = await performance_optimizer.monitor.get_stats(metric_name, window_seconds)
    return {"metric_name": metric_name, "window_seconds": window_seconds, "stats": stats}


def main():
    """主入口点"""
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level)


if __name__ == "__main__":
    main()
