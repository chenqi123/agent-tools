#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILLS_DIR="$ROOT_DIR/data/skills"
RAW_DIR="$ROOT_DIR/data/skills_raw"

sanitize_name() {
  printf '%s' "$1" | sed 's#^\./##' | sed 's#[^A-Za-z0-9._-]#--#g' | sed 's#--\\+#--#g' | sed 's#^--##; s#--$##'
}

ensure_unique_dir() {
  local candidate="$1"
  local base="$candidate"
  local counter=2

  while [[ -e "$candidate" ]]; do
    candidate="${base}--$counter"
    counter=$((counter + 1))
  done

  printf '%s' "$candidate"
}

build_placeholder_skill() {
  local src_dir="$1"
  local dest_dir="$2"
  local source_url_file="$src_dir/source_url.txt"
  local page_file="$src_dir/page.html"
  local skill_name

  skill_name="$(basename "$dest_dir")"
  mkdir -p "$dest_dir"

  [[ -f "$source_url_file" ]] && cp "$source_url_file" "$dest_dir/source_url.txt"
  [[ -f "$page_file" ]] && cp "$page_file" "$dest_dir/page.html"

  cat >"$dest_dir/SKILL.md" <<EOF
# $skill_name

This directory was standardized into Claude skill layout, but the original download only contained a page snapshot instead of a complete skill package.

Available local files:
- \`source_url.txt\` records the original source URL when available.
- \`page.html\` stores the downloaded page snapshot when available.

Use these files to manually reconstruct the full skill if needed.
EOF
}

mkdir -p "$RAW_DIR"

if ! find "$RAW_DIR" -mindepth 1 -maxdepth 1 -type d -print -quit | grep -q .; then
  while IFS= read -r dir; do
    mv "$dir" "$RAW_DIR/"
  done < <(find "$SKILLS_DIR" -mindepth 1 -maxdepth 1 -type d | sort)
fi

find "$SKILLS_DIR" -mindepth 1 -maxdepth 1 -exec rm -rf {} +

while IFS= read -r skill_md; do
  skill_dir="$(dirname "$skill_md")"
  rel_path="${skill_dir#"$RAW_DIR"/}"
  source_root="${rel_path%%/*}"
  source_root_dir="$RAW_DIR/$source_root"
  source_url_file="$source_root_dir/source_url.txt"
  origin_rel="${skill_dir#"$source_root_dir"/}"
  origin_rel="${origin_rel#/}"
  skill_slug="$(sanitize_name "${source_root}--${origin_rel}")"
  dest_dir="$(ensure_unique_dir "$SKILLS_DIR/$skill_slug")"

  mkdir -p "$dest_dir"
  cp -a "$skill_dir"/. "$dest_dir/"
  find "$dest_dir" -type d -name .git -prune -exec rm -rf {} +

  if [[ -f "$source_url_file" ]]; then
    cp "$source_url_file" "$dest_dir/source_url.txt"
  fi

  {
    printf 'source_root=%s\n' "$source_root"
    printf 'origin_dir=%s\n' "$skill_dir"
  } >"$dest_dir/_origin.txt"
done < <(find "$RAW_DIR" -name SKILL.md | sort)

while IFS= read -r source_dir; do
  if ! find "$source_dir" -name SKILL.md -print -quit | grep -q .; then
    rel_path="${source_dir#"$RAW_DIR"/}"
    skill_slug="$(sanitize_name "$rel_path")"
    dest_dir="$(ensure_unique_dir "$SKILLS_DIR/$skill_slug")"
    build_placeholder_skill "$source_dir" "$dest_dir"
    {
      printf 'source_root=%s\n' "$(basename "$source_dir")"
      printf 'origin_dir=%s\n' "$source_dir"
    } >"$dest_dir/_origin.txt"
  fi
done < <(find "$RAW_DIR" -mindepth 1 -maxdepth 1 -type d | sort)

printf 'Normalized skills written to %s\n' "$SKILLS_DIR"
