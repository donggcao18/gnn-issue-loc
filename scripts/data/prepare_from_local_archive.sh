#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<USAGE
Usage:
  bash scripts/data/prepare_from_local_archive.sh --archive <PATH> --output_dir <DIR>
USAGE
}

ARCHIVE=""
OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --archive) ARCHIVE="$2"; shift 2 ;;
    --output_dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "$ARCHIVE" || -z "$OUT_DIR" ]]; then
  usage
  exit 1
fi

if [[ ! -f "$ARCHIVE" ]]; then
  echo "Archive not found: $ARCHIVE" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

if [[ "$ARCHIVE" == *.zip ]]; then
  unzip -q "$ARCHIVE" -d "$OUT_DIR"
elif [[ "$ARCHIVE" == *.tar.gz || "$ARCHIVE" == *.tgz ]]; then
  tar -xzf "$ARCHIVE" -C "$OUT_DIR"
else
  echo "Unsupported archive format: $ARCHIVE" >&2
  exit 1
fi

echo "Prepared dataset under: $OUT_DIR"
