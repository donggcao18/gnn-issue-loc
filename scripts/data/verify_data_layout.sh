#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT_DIR/configs/paths.env"

required_paths=(
  "$FILTERED_ISSUE_IDS_DIR"
  "$ANCHOR_ROOT"
  "$PYGGRAPH_ROOT"
  "$QUERY_CACHE_DIR"
  "$DYGLIB_RUN_DIR"
)

for p in "${required_paths[@]}"; do
  if [[ -z "$p" ]]; then
    echo "MISSING env var in configs/paths.env (empty value detected)"
    exit 1
  fi
  if [[ ! -e "$p" ]]; then
    echo "MISSING: $p"
    exit 1
  fi
  echo "OK: $p"
done

if [[ -n "${CONTENT_EMBEDDING_ROOT:-}" ]]; then
  if [[ ! -e "$CONTENT_EMBEDDING_ROOT" ]]; then
    echo "MISSING (optional): $CONTENT_EMBEDDING_ROOT" >&2
    exit 1
  fi
  echo "OK (optional): $CONTENT_EMBEDDING_ROOT"
else
  echo "SKIP (optional): CONTENT_EMBEDDING_ROOT is empty (will fall back to QUERY_CACHE_DIR in training scripts)"
fi

echo "Data layout check passed."
