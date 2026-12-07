#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT_DIR/configs/paths.env"

python_bin="${PYTHON:-python}"
mapfile -t repos < "$ROOT_DIR/configs/repos/pilot_repos.txt"
RUN_DIR="$RUN_ROOT/gat_pilot_$(date +%Y%m%d_%H%M%S)"

"$python_bin" "$ROOT_DIR/tools/prepare_query_cache.py" \
  --dataset-root "$GREPO_DATA_ROOT" \
  --output-dir "$QUERY_CACHE_DIR" \
  --repos "${repos[@]}"

"$python_bin" "$ROOT_DIR/GNN_Joint_Train/joint_train_arrange.py" \
  --joint_training --stream_joint_repos \
  --repos "${repos[@]}" --joint_test_repos "${repos[@]}" \
  --anchor_root "$ANCHOR_ROOT" --pyggraph_root "$PYGGRAPH_ROOT" \
  --content_embedding_root "$CONTENT_EMBEDDING_ROOT" \
  --query_cache_dir "$QUERY_CACHE_DIR" --query_cache_only \
  --filtered_issue_ids_dir "$FILTERED_ISSUE_IDS_DIR" --write_filtered_issue_ids \
  --gnn_type gat --input_dim 6 --hidden_dim 128 --num_heads 4 --num_layers 4 \
  --num_hops 1 --inferer_num_hops 1 \
  --loss_type rank --learning_rate 1e-4 --weight_decay 0 \
  --epochs 1 --eval_freq -1 --eval_at_end \
  --checkpoint_dir "$RUN_DIR/checkpoints" --evaluation_cache_dir "$RUN_DIR/evaluation"

echo "GAT pilot completed: $RUN_DIR"
