#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT_DIR/configs/paths.env"
python_bin="${PYTHON:-python3}"

train_repos_file="${GREPO_TRAIN_REPOS_FILE:-$ROOT_DIR/configs/repos/repos_86.txt}"
eval_repos_file="${GREPO_EVAL_REPOS_FILE:-$ROOT_DIR/configs/repos/eval_repos_9.txt}"
RUN_DIR="$RUN_ROOT/ic_get_v2_release_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"

extra_args=()
if [[ "${GET_EXCLUDE_EVAL_REPOS_FROM_TRAIN:-0}" == "1" ]]; then
  extra_args+=(--exclude_eval_repos_from_train)
  echo "Enabled strict GETv2 0-shot: --exclude_eval_repos_from_train"
fi

"$python_bin" "$ROOT_DIR/GNN_Joint_Train/train_get_issue_conditioned_temporal_retriever.py" \
  --run_dir "$RUN_DIR" \
  --repos_file "$train_repos_file" \
  --eval_repos_file "$eval_repos_file" \
  --filtered_issue_ids_dir "$FILTERED_ISSUE_IDS_DIR" \
  --anchor_root "$ANCHOR_ROOT" \
  --dyglib_run_dir "$DYGLIB_RUN_DIR" \
  --epochs 10 \
  --dump_candidates --dump_candidates_split all --dump_candidates_topn 2000 \
  "${extra_args[@]}"

echo "GETv2 run completed: $RUN_DIR"
