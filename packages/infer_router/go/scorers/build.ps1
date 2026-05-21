#<#
编译 Scorers CGO 共享库 (Windows 版本)
#>

Write-Host "=== Building Scorers CGO Shared Library ==="

# 检查 Go 是否安装
if (-not (Get-Command "go" -ErrorAction SilentlyContinue)) {
    Write-Error "Go is not installed. Please install Go first."
    exit 1
}

# 获取当前目录
$DIR = Get-Location
Write-Host "Working directory: $DIR"

# 设置 GOPATH
$env:GOPATH = (Get-Item $DIR).Parent.Parent.FullName
Write-Host "GOPATH: $env:GOPATH"

# 启用 CGO
$env:CGO_ENABLED = 1
Write-Host "CGO_ENABLED: $env:CGO_ENABLED"

# 编译共享库
Write-Host "Compiling libscorers.dll..."
go build -buildmode=c-shared -o libscorers.dll scorers.go

if (Test-Path "libscorers.dll") {
    Write-Host "Successfully built: $DIR/libscorers.dll"

    # 可选：复制到 Python 模块目录
    if ($args[0] -eq "--install") {
        Write-Host "Installing to Python module directory..."
        Copy-Item libscorers.dll -Destination "$DIR/../../src/openjiuwentools/infer_router/plugins/scorers/"
        Write-Host "Installation complete."
    }
} else {
    Write-Error "Failed to build libscorers.dll"
    exit 1
}

Write-Host "=== Build completed successfully ==="
