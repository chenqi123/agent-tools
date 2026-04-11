# Docker 镜像（插件市场前端）

与 `agent-studio` 一致：Node 多阶段构建静态资源，**Nginx 官方镜像**通过 `/etc/nginx/templates/*.template` 在启动时做 **envsubst**，用环境变量配置 **`proxy_pass` 上游**（`BACKEND_URL` + `BACKEND_PORT`）。

## 构建

在**仓库根目录**执行（上下文为当前目录）：

```bash
docker build -f docker/Dockerfile.web-tools -t agent-tools-frontend:latest .
```

可选：构建时指定前端访问后端的 API 基础路径（写入 Vite 产物；**推荐保持默认** `/api/v1`，由同源 Nginx 反代，避免浏览器跨域）：

```bash
docker build -f docker/Dockerfile.web-tools \
  --build-arg VITE_API_BASE_URL=/api/v1 \
  -t agent-tools-frontend:latest .
```

若对外只通过 **子路径**（例如 `https://域名/hub`），构建时须传入 **`VITE_BASE`**（**必须以 `/` 结尾**，例如 `/hub/`），使 HTML/JS 引用 **`/hub/assets/...`** 与 **`/hub/api/v1`**：

```bash
docker build -f docker/Dockerfile.web-tools \
  --build-arg VITE_BASE=/hub/ \
  -t agent-tools-frontend:latest .
```

**说明（接口）**：构建带 **`VITE_BASE=/hub/`** 且未设置 **`VITE_API_BASE_URL`** 时，默认 API 基地址为 **`/hub/api/v1`**。若显式传了 **`VITE_API_BASE_URL`**，则以该值为准。

**说明（路径前缀）**：**不要在 ELB 上把 URI 统一重写成 `/`**（会导致所有请求都命中 `index.html`、静态资源 MIME 报错）。ELB 对 **`/hub` 前缀匹配并原样转发**即可。`frontend/nginx/default.conf.template` 中的占位符 **`__SUBPATH__`** 在 **docker build 的 Nginx 阶段** 用与 Vite **相同的 `ARG VITE_BASE`** 替换（例如 `/hub/` → `hub`），与 HTML 里的前缀一致；根路径构建时替换为 **`__disabled__`**，子路径相关 `location` 不会命中。

## 运行

模板：`frontend/nginx/default.conf.template` → **构建镜像时** `sed` 替换 `__SUBPATH__` → 写入 `templates/default.conf.template` → **容器启动时** `envsubst` 替换 `${BACKEND_*}` → `conf.d/default.conf`。

| 环境变量 | 说明 | 镜像内默认值 |
|----------|------|----------------|
| `BACKEND_URL` | 上游主机名或 IP（**不要**带 `http://`） | `localhost` |
| `BACKEND_PORT` | 上游端口 | `8100` |
| `NGINX_ENVSUBST_FILTER` | 官方 `20-envsubst` 用；建议保留 **`BACKEND_`**。若 ConfigMap 误清空，**`99-rendervars.sh` 仍会在启动末段**用仅 `BACKEND_*` 的 `envsubst` **覆盖** `conf.d/default.conf` | `BACKEND_` |

示例：

```bash
docker run --rm -p 9002:9002 \
  -e BACKEND_URL=host.docker.internal \
  -e BACKEND_PORT=8100 \
  agent-tools-frontend:latest
```

与后端在同一 Docker 网络、后端 Service/容器名为 `marketplace-store` 时：

```bash
docker run --rm -p 9002:9002 \
  -e BACKEND_URL=marketplace-store \
  -e BACKEND_PORT=8100 \
  agent-tools-frontend:latest
```

浏览器访问：`http://localhost:9002`

**说明**：对外只需配置 **`BACKEND_URL`**（主机名或 IP，无 `http://`）与 **`BACKEND_PORT`**。仓库根目录 `.env.example` 中的同名变量与本地 Vite 开发代理一致。

## 健康检查

容器内 Nginx 提供 **`GET /health`**（不经过后端）。镜像 `HEALTHCHECK` 使用此路径。

后端 Store 自身的健康检查仍为 **`GET /api/health`**（经反代访问时为 `http://<前端>/api/health`）。
