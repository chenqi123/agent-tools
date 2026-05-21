#!/bin/bash
# 编译 Scorers CGO 共享库 (Linux/Mac)

set -e

echo "=== Building Scorers CGO Shared Library ==="

# 检查 Go 是否安装
if ! command -v go &> /dev/null; then
    echo "Error: Go is not installed. Please install Go first."
    exit 1
fi

# 获取当前目录
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
echo "Working directory: $DIR"

# 编译共享库
echo "Compiling libscorers.so..."
cd "$DIR"

# 启用 CGO
export CGO_ENABLED=1

# 设置 GOPATH 以包含 llm-d-inference-scheduler
export GOPATH="${DIR}/../../.."

# 编译（只编译 scorers.go 和 composite_scorer.go）
go build -buildmode=c-shared -o libscorers.so scorers.go composite_scorer.go

if [ -f "libscorers.so" ]; then
    echo "Successfully built: $DIR/libscorers.so"

    # 可选：复制到 Python 模块目录
    if [ "$1" = "--install" ]; then
        echo "Installing to Python module directory..."
        cp libscorers.so "${DIR}/../../src/openjiuwentools/infer_router/plugins/scorers/"
        echo "Installation complete."
    fi
else
    echo "Error: Failed to build libscorers.so"
    exit 1
fi

echo "=== Build completed successfully ==="
