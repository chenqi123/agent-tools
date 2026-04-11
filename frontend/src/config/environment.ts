/// <reference types="vite/client" />

/** 与 `vite.config` 的 `base` 对齐：挂在 `/hub/` 时接口默认走 `/hub/api/v1`，经 ELB 去掉 `/hub` 前缀后落到 Nginx 的 `/api/` */
function defaultApiBaseUrl(): string {
  const baseUrl = import.meta.env.BASE_URL || '/'
  if (baseUrl === '/') return '/api/v1'
  const root = baseUrl.replace(/\/$/, '')
  return `${root}/api/v1`
}

export const ENV_CONFIG = {
  API_BASE_URL: import.meta.env.VITE_API_BASE_URL || defaultApiBaseUrl(),
}
