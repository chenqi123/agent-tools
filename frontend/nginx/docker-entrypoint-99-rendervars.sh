#!/bin/sh
set -e
# 在官方 20-envsubst-on-templates.sh 之后执行（文件名 99- 保证顺序）。
# 仅用 BACKEND_* 做 envsubst，覆盖 conf.d 结果，避免 K8s ConfigMap 注入的大量变量破坏 $uri/$host 等。
ME=$(basename "$0")
TPL=/etc/nginx/templates/default.conf.template
OUT=/etc/nginx/conf.d/default.conf
if [ ! -f "$TPL" ]; then
  echo "$ME: skip (no $TPL)"
  exit 0
fi
envsubst '${BACKEND_URL} ${BACKEND_PORT}' <"$TPL" >"$OUT"
echo "$ME: wrote $OUT (envsubst only BACKEND_URL BACKEND_PORT)"
