#<#
编译 Prefix Cache Indexer CGO 共享库 (Windows 版本)
#>

$ErrorActionPreference = "Stop"

Write-Host "=== Building Prefix Cache Indexer CGO Shared Library ==="

if (-not (Get-Command "go" -ErrorAction SilentlyContinue)) {
    Write-Error "Go is not installed. Please install Go first."
    exit 1
}

$DIR = Get-Location
Write-Host "Working directory: $DIR"

$env:GOPATH = (Get-Item $DIR).Parent.Parent.FullName
Write-Host "GOPATH: $env:GOPATH"

$env:CGO_ENABLED = 1
Write-Host "CGO_ENABLED: $env:CGO_ENABLED"

Write-Host "Downloading dependencies..."
go mod tidy

Write-Host "Compiling libprefix_cache.dll..."
go build -buildmode=c-shared -o libprefix_cache.dll kv_indexer.go

if (Test-Path "libprefix_cache.dll") {
    Write-Host "Successfully built: $DIR\libprefix_cache.dll"

    if ($args[0] -eq "--install") {
        Write-Host "Installing to Python module directory..."
        Copy-Item libprefix_cache.dll -Destination "$DIR\..\..\src\openjiuwentools\infer_router\plugins\scorers\"
        Write-Host "Installation complete."
    }
} else {
    Write-Error "Failed to build libprefix_cache.dll"
    exit 1
}

Write-Host "=== Build completed successfully ==="
