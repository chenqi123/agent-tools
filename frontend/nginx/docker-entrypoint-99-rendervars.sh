#!/bin/sh
set -e
# 不用 envsubst 处理整份配置：busybox envsubst 仍可能破坏 $uri/$host。仅 awk 替换占位符 __BACKEND_UPSTREAM__。
ME=$(basename "$0")
TPL=/etc/nginx/templates/default.conf.template
OUT=/etc/nginx/conf.d/default.conf
if [ ! -f "$TPL" ]; then
  echo "$ME: skip (no $TPL)"
  exit 0
fi
H="${BACKEND_URL:-localhost}"
P="${BACKEND_PORT:-8100}"
UP="${H}:${P}"
awk -v up="$UP" '{ gsub(/__BACKEND_UPSTREAM__/, up); print }' <"$TPL" >"$OUT"
echo "$ME: wrote $OUT (awk __BACKEND_UPSTREAM__ -> ${H}:${P})"
