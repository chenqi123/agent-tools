# Plugins Market

OpenJiuwen 平台插件市场服务。

## 项目结构

```
plugins_market/
├── core/                    # 核心配置
│   ├── clients/             # 外部服务客户端
│   ├── config.py            # 应用配置
│   └── database.py          # 数据库连接
├── models/                  # SQLAlchemy ORM 模型
│   ├── base.py              # 基础模型类
│   └── market_assets.py     # 资产与版本模型
├── repositories/            # 数据访问层
│   ├── base_repository.py   # 通用 CRUD 基类
│   └── market_assets_repository.py
├── routers/                 # API 接口层
│   ├── plugins.py           # 插件发布接口
│   └── register.py          # 路由注册
├── schemas/                 # Pydantic 模型
│   ├── common.py            # 通用响应模型
│   └── publish.py           # 发布请求/响应模型
├── services/                # 业务逻辑层
│   └── plugin_publish.py    # 插件发布服务
└── main.py                  # 应用入口
```

## 架构设计

```
┌─────────────┐
│   routers   │  HTTP 请求处理
└──────┬──────┘
       │
┌──────▼──────┐
│  services   │  业务逻辑
└──────┬──────┘
       │
┌──────▼──────┐
│repositories │  数据库操作
└──────┬──────┘
       │
┌──────▼──────┐
│   models    │  ORM 模型
└─────────────┘
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

或使用 pyproject.toml：

```bash
pip install -e .
```

### 2. 配置环境变量

在项目根目录创建 `.env` 文件：

```env
# 数据库配置（可选，默认使用 SQLite）
DB_TYPE=mysql
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=password
STORE_DB_NAME=openjiuwen_market

# 或直接指定数据库 URL
STORE_DB_URL=sqlite:///./plugins_market.db

# 服务配置
STORE_HOST=0.0.0.0
STORE_PORT=8100
```

### 3. 启动服务

```bash
python main.py
```

或使用 uvicorn：

```bash
uvicorn main:app --host 0.0.0.0 --port 8100
```

### 4. 访问 API 文档

- Swagger UI: http://localhost:8100/api/docs
- ReDoc: http://localhost:8100/api/redoc

## API 接口

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/plugin` | 发布插件 |
| GET | `/api/health` | 健康检查 |
