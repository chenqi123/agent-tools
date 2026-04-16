# Jiuwen Agent Router 部署指南

## 系统要求

- Python 3.8+
- pip 20.0+
- 至少 2GB RAM
- 网络连接（用于安装依赖和与推理引擎通信）

## 安装步骤

### 1. 克隆代码仓库

```bash
git clone https://gitcode.com/openJiuwen/agent-tools.git
cd agent-tools
```

### 2. 创建虚拟环境（可选但推荐）

```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate  # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置服务

创建配置文件 `config.yaml`：

```yaml
# 服务器配置
server:
  host: 0.0.0.0
  port: 8000
  debug: false

# 认证配置
auth:
  enable: false
  api_key: your-api-key

# 调度配置
scheduling:
  strategy: WSPT  # FCFS, LCFS, WSPT

# 负载均衡配置
load_balancing:
  algorithm: weighted_round_robin  # weighted_round_robin, least_connection

# KV缓存配置
kv_cache:
  max_size: 1000000
  eviction_policy: LRU  # LRU, LFU

# 工作器配置
workers:
  - id: worker-1
    url: http://localhost:8001/v1
    max_concurrent_requests: 10
  - id: worker-2
    url: http://localhost:8002/v1
    max_concurrent_requests: 10

# 监控配置
monitoring:
  enable: true
  metrics_port: 8003

# 容错配置
fault_tolerance:
  retry_count: 3
  retry_delay: 0.5
```

### 5. 运行服务

```bash
# 使用默认配置
python main.py

# 使用指定配置文件
python main.py --config config.yaml

# 使用环境变量
CONFIG_PATH=config.yaml python main.py
```

服务将在 `http://localhost:8000` 启动。

## 环境变量

服务支持以下环境变量：

| 环境变量 | 描述 | 默认值 |
|---------|------|-------|
| `CONFIG_PATH` | 配置文件路径 | `config.yaml` |
| `SERVER_HOST` | 服务器主机 | `0.0.0.0` |
| `SERVER_PORT` | 服务器端口 | `8000` |
| `SERVER_DEBUG` | 是否启用调试模式 | `false` |
| `AUTH_ENABLE` | 是否启用认证 | `false` |
| `AUTH_API_KEY` | API 密钥 | `None` |
| `SCHEDULING_STRATEGY` | 调度策略 | `WSPT` |
| `LOAD_BALANCING_ALGORITHM` | 负载均衡算法 | `weighted_round_robin` |

## Docker 部署

### 1. 构建 Docker 镜像

```bash
docker build -t jiuwen-agent-router .
```

### 2. 运行 Docker 容器

```bash
docker run -d \
  --name jiuwen-agent-router \
  -p 8000:8000 \
  -v $(pwd)/config.yaml:/app/config.yaml \
  -e CONFIG_PATH=/app/config.yaml \
  jiuwen-agent-router
```

## Kubernetes 部署

### 1. 创建 Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: jiuwen-agent-router
spec:
  replicas: 3
  selector:
    matchLabels:
      app: jiuwen-agent-router
  template:
    metadata:
      labels:
        app: jiuwen-agent-router
    spec:
      containers:
      - name: jiuwen-agent-router
        image: jiuwen-agent-router:latest
        ports:
        - containerPort: 8000
        env:
        - name: SERVER_HOST
          value: "0.0.0.0"
        - name: SERVER_PORT
          value: "8000"
        - name: AUTH_ENABLE
          value: "true"
        - name: AUTH_API_KEY
          valueFrom:
            secretKeyRef:
              name: jiuwen-agent-router-secrets
              key: api-key
```

### 2. 创建 Service

```yaml
apiVersion: v1
kind: Service
metadata:
  name: jiuwen-agent-router
spec:
  selector:
    app: jiuwen-agent-router
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

### 3. 创建 Secret

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: jiuwen-agent-router-secrets
type: Opaque
data:
  api-key: <base64-encoded-api-key>
```

## 健康检查

服务提供健康检查接口：

```bash
curl http://localhost:8000/health
```

正常响应：

```json
{
  "status": "healthy",
  "timestamp": "2026-04-07T12:00:00Z"
}
```

## 监控

如果启用了监控，可以通过以下地址访问指标：

```text
http://localhost:8003/metrics
```

支持的指标包括：

- `requests_total`：总请求数
- `requests_success`：成功请求数
- `requests_failed`：失败请求数
- `queue_time_seconds`：请求排队时间
- `processing_time_seconds`：请求处理时间

## 日志

服务使用 loguru 库记录日志，日志级别可以通过配置文件设置。默认日志格式：

```text
2026-04-07 12:00:00.123 | INFO | module:function:45 - Server started
```

## 常见问题

### 1. 服务无法启动

检查端口是否被占用：

```bash
lsof -i :8000
```

### 2. 认证失败

确保 API 密钥正确，并且认证已启用或禁用（根据配置）。

### 3. 推理引擎连接失败

检查工作器配置中的 URL 是否正确，以及推理引擎是否正在运行。

### 4. 性能问题

- 调整调度策略和负载均衡算法
- 增加工作器数量
- 调整 KV 缓存大小

## 升级指南

### 1. 备份配置文件

```bash
cp config.yaml config.yaml.backup
```

### 2. 拉取最新代码

```bash
git pull origin main
```

### 3. 安装新依赖

```bash
pip install -r requirements.txt
```

### 4. 重启服务

```bash
# 停止当前服务
# 运行新服务
python main.py --config config.yaml
```
