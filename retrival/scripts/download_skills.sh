#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL_FILE="${1:-$ROOT_DIR/skills_url.txt}"
OUT_DIR="${2:-$ROOT_DIR/data/skills}"

mkdir -p "$OUT_DIR"

sanitize_name() {
  printf '%s' "$1" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//' | sed 's#[^A-Za-z0-9._-]#-#g'
}

download_with_curl() {
  local url="$1"
  local dest="$2"

  mkdir -p "$(dirname "$dest")"
  curl --connect-timeout 15 --max-time 120 -fsSL "$url" -o "$dest"
}

download_github_blob() {
  local owner="$1"
  local repo="$2"
  local ref="$3"
  local path="$4"
  local item_dir="$5"
  local raw_url="https://raw.githubusercontent.com/$owner/$repo/$ref/$path"
  local dest="$item_dir/$path"

  mkdir -p "$(dirname "$dest")"
  download_with_curl "$raw_url" "$dest"
}

download_github_tree() {
  local owner="$1"
  local repo="$2"
  local ref="$3"
  local subpath="$4"
  local item_dir="$5"
  local repo_dir="$item_dir/repo"

  rm -rf "$repo_dir"
  GIT_TERMINAL_PROMPT=0 git clone --depth 1 --filter=blob:none --sparse --branch "$ref" "https://github.com/$owner/$repo.git" "$repo_dir" >/dev/null 2>&1 || return 1
  (
    cd "$repo_dir"
    git sparse-checkout set "$subpath" >/dev/null 2>&1 || return 1
  )
}

download_github_repo() {
  local owner="$1"
  local repo="$2"
  local item_dir="$3"
  local repo_dir="$item_dir/repo"

  rm -rf "$repo_dir"
  GIT_TERMINAL_PROMPT=0 git clone --depth 1 "https://github.com/$owner/$repo.git" "$repo_dir" >/dev/null 2>&1 || return 1
}

handle_github_url() {
  local url="$1"
  local trimmed="${url%%\?*}"
  local path="${trimmed#https://github.com/}"
  local owner repo kind ref rest

  IFS='/' read -r owner repo kind ref rest <<<"$path"
  local slug
  slug="$(sanitize_name "${owner}-${repo}")"
  local item_dir="$OUT_DIR/$slug"

  mkdir -p "$item_dir"
  printf '%s\n' "$url" >"$item_dir/source_url.txt"

  if [[ -z "${kind:-}" ]]; then
    download_github_repo "$owner" "$repo" "$item_dir"
    return
  fi

  if [[ "$kind" == "blob" ]]; then
    local file_path="${path#"$owner/$repo/blob/$ref/"}"
    download_github_blob "$owner" "$repo" "$ref" "$file_path" "$item_dir" || handle_generic_url "$url"
    return
  fi

  if [[ "$kind" == "tree" ]]; then
    local tree_path="${path#"$owner/$repo/tree/$ref/"}"
    download_github_tree "$owner" "$repo" "$ref" "$tree_path" "$item_dir" || handle_generic_url "$url"
    return
  fi

  download_github_repo "$owner" "$repo" "$item_dir" || handle_generic_url "$url"
}

handle_generic_url() {
  local url="$1"
  local no_scheme="${url#https://}"
  no_scheme="${no_scheme#http://}"
  local slug
  slug="$(sanitize_name "$no_scheme")"
  local item_dir="$OUT_DIR/$slug"
  local dest="$item_dir/page.html"

  mkdir -p "$item_dir"
  printf '%s\n' "$url" >"$item_dir/source_url.txt"
  download_with_curl "$url" "$dest"
}

tmp_file="$(mktemp)"
trap 'rm -f "$tmp_file"' EXIT

sed 's/[[:space:]]*$//' "$URL_FILE" | sed '/^[[:space:]]*$/d' | sort -u >"$tmp_file"

success_count=0
failure_count=0

while IFS= read -r url; do
  if [[ "$url" == https://github.com/* || "$url" == http://github.com/* ]]; then
    if handle_github_url "$url"; then
      printf 'OK   %s\n' "$url"
      success_count=$((success_count + 1))
    else
      printf 'FAIL %s\n' "$url" >&2
      failure_count=$((failure_count + 1))
    fi
  else
    if handle_generic_url "$url"; then
      printf 'OK   %s\n' "$url"
      success_count=$((success_count + 1))
    else
      printf 'FAIL %s\n' "$url" >&2
      failure_count=$((failure_count + 1))
    fi
  fi
done <"$tmp_file"

printf '\nDone. success=%d failure=%d\n' "$success_count" "$failure_count"
