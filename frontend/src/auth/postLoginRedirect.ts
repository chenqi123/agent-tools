/** OAuth 回调会回到 /login，Router state 丢失，用 sessionStorage 保存登录后目标路径。 */

export const POST_LOGIN_REDIRECT_KEY = 'marketplace_post_login_redirect'

export function setPostLoginRedirect(path: string): void {
  try {
    sessionStorage.setItem(POST_LOGIN_REDIRECT_KEY, path)
  } catch {
    /* ignore */
  }
}
