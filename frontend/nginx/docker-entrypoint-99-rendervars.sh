#!/bin/sh
set -e
# 配置在 /etc/nginx/tmpl/app.conf（构建时写入），不在 *.template 下，官方 20-envsubst 不会处理。
# 仅替换 __BACKEND_UPSTREAM__，整份文件不经 envsubst。
ME=$(basename "$0")
TPL=/etc/nginx/tmpl/app.conf
OUT=/etc/nginx/conf.d/default.conf
if [ ! -f "$TPL" ]; then
  echo "$ME: skip (no $TPL)"
  exit 0
fi
H="${BACKEND_URL:-localhost}"
P="${BACKEND_PORT:-8100}"
UP="${H}:${P}"
tr -d '\r' <"$TPL" | sed "s#__BACKEND_UPSTREAM__#${UP}#g" >"$OUT"
echo "$ME: wrote $OUT (__BACKEND_UPSTREAM__ -> ${H}:${P})"
