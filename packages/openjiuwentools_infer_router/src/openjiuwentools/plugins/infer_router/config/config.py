from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """系统配置类"""

    # 服务器配置
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    # 工作器配置
    worker_discovery_interval: int = 30  # 工作器发现间隔（秒）
    worker_health_check_interval: int = 10  # 工作器健康检查间隔（秒）
    worker_health_check_timeout: int = 5  # 工作器健康检查超时（秒）

    # 工作器发现配置
    worker_discovery_type: str = "config"  # 工作器发现类型：config, etcd
    worker_config_path: str = "workers.json"  # 工作器配置文件路径

    # etcd配置
    etcd_hosts: list[str] = ["localhost"]  # etcd主机列表
    etcd_port: int = 2379  # etcd端口
    etcd_prefix: str = "/jiuwen/workers"  # 工作器信息存储的前缀
    etcd_user: str | None = None  # etcd用户名
    etcd_password: str | None = None  # etcd密码
    etcd_enable_watch: bool = False  # 是否启用etcd watch机制

    # 调度配置
    default_scheduling_strategy: str = "FCFS"  # 默认调度策略

    # KV缓存配置
    kv_cache_max_blocks: int = 1000  # 最大缓存块数
    kv_cache_aging_block_factor: float = 0.3  # 老化区占比
    kv_cache_decay_factor: float = 0.9  # 输出块衰减因子
    kv_cache_block_size: int = 16  # KV Cache 块大小（token 数量）
    kv_cache_enable_session_affinity: bool = True  # 是否启用会话亲和性

    # 认证配置
    api_key: str | None = None  # API密钥
    enable_auth: bool = False  # 是否启用认证

    # 监控配置
    enable_metrics: bool = True  # 是否启用指标收集
    metrics_port: int = 8001  # 指标端口

    # 负载均衡配置
    load_balancing_algorithm: str = "weighted"  # 负载均衡算法

    # 容错配置
    retry_attempts: int = 3  # 重试次数
    retry_delay: float = 0.5  # 重试延迟（秒）

    # 性能优化配置
    http_pool_connections: int = 100  # HTTP连接池大小
    http_pool_max_keepalive: int = 20  # HTTP连接池最大保持连接数
    http_keepalive_expiry: float = 5.0  # HTTP连接保持时间（秒）
    request_rate_limit: int = 1000  # 请求速率限制（每秒请求数）
    request_burst_limit: int = 100  # 请求突发限制
    enable_response_cache: bool = True  # 是否启用响应缓存
    response_cache_ttl: int = 300  # 响应缓存TTL（秒）
    response_cache_max_size: int = 1000  # 响应缓存最大条目数
    max_concurrent_requests: int = 100  # 最大并发请求数

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# 创建全局配置实例
settings = Settings()
