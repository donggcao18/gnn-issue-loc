#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<USAGE
Usage:
  bash scripts/data/download_grepo_data.sh --url <URL> --output_dir <DIR> [--extract]
USAGE
}

URL=""
OUT_DIR=""
EXTRACT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --output_dir) OUT_DIR="$2"; shift 2 ;;
    --extract) EXTRACT=1; shift 1 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "$URL" || -z "$OUT_DIR" ]]; then
  usage
  exit 1
fi

mkdir -p "$OUT_DIR"
archive="$OUT_DIR/$(basename "$URL")"

if command -v curl >/dev/null 2>&1; then
  curl -L "$URL" -o "$archive"
elif command -v wget >/dev/null 2>&1; then
  wget -O "$archive" "$URL"
else
  echo "Need curl or wget" >&2
  exit 1
fi

echo "Downloaded: $archive"

if [[ "$EXTRACT" -eq 1 ]]; then
  if [[ "$archive" == *.zip ]]; then
    unzip -q "$archive" -d "$OUT_DIR"
  elif [[ "$archive" == *.tar.gz || "$archive" == *.tgz ]]; then
    tar -xzf "$archive" -C "$OUT_DIR"
  else
    echo "Unsupported archive extension for --extract: $archive" >&2
    exit 1
  fi
  echo "Extracted into: $OUT_DIR"
fi
