#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT_DIR/configs/paths.env"
python_bin="${PYTHON:-python3}"

: "${TEMP_CAND_DIR:?Please set TEMP_CAND_DIR in your shell before running.}"

for scale in 10 20 40 77; do
  split_file="$ROOT_DIR/configs/repos/repo_splits_scaling/repos_scale${scale}_plus_eval9.txt"
  run_dir="$RUN_ROOT/scale${scale}_corechange5_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$run_dir"
  cd "$run_dir"

  "$python_bin" "$ROOT_DIR/GNN_Joint_Train/joint_train_arrange.py" \
    --epochs 10 --joint_training \
    --repos $(cat "$split_file") \
    --joint_test_repos_file "$ROOT_DIR/configs/repos/eval_repos_9.txt" \
    --joint_exclude_test_repos_from_train \
    --anchor_root "$ANCHOR_ROOT" \
    --filtered_issue_ids_dir "$FILTERED_ISSUE_IDS_DIR" \
    --pyggraph_root "$PYGGRAPH_ROOT" \
    --content_embedding_root "${CONTENT_EMBEDDING_ROOT:-$QUERY_CACHE_DIR}" \
    --query_cache_only --query_cache_dir "$QUERY_CACHE_DIR" --query_cache_target_level func --query_cache_file query_embeddings_cache.pkl \
    --eval_freq -1 --eval_at_end \
    --gnn_type gat --hidden_dim 128 --num_layers 4 --norm_type none \
    --dropout 0.2 --input_dropout 0.05 --edge_dropout 0.15 \
    --use_residual --residual_type concat \
    --num_heads 4 --attention_dropout 0.2 \
    --mlp_layers 3 --mlp_dropout 0.1 \
    --learning_rate 1e-4 --weight_decay 0.0 \
    --loss_type rank --num_hops 1 --inferer_num_hops 1 --max_subgraph_size 80000 \
    --save_checkpoint_freq 0 --checkpoint_dir ./checkpoints \
    --evaluation_cache_dir ./evaluation_cache \
    --lazy_embeddings --embedding_cache_max_items 1 \
    --lazy_graphs --graph_cache_max_items 1 \
    --stream_joint_repos --joint_train_shuffle_mode by_repo \
    --disable_inferer_anchors --input_dim 7 \
    --temporal_candidates_dir "$TEMP_CAND_DIR" \
    --temporal_candidates_add_topn 2000 \
    --temporal_candidates_no_inject \
    --temporal_candidates_score_transform auto \
    --temporal_candidates_score_feature \
    --temporal_candidates_edge_gate --temporal_candidates_edge_gate_style residual_sigmoid \
    --temporal_candidates_edge_gate_residual_alpha 1.0 \
    --temporal_candidates_edge_gate_mode max \
    --temporal_candidates_edge_gate_gamma 2.0 \
    --temporal_candidates_edge_gate_bias 0.0 \
    --temporal_candidates_edge_gate_combine multiply \
    --temporal_candidates_expand_hops 1 --temporal_candidates_expand_topk 150 --temporal_candidates_expand_max_size 80000

  echo "Completed scale${scale}: $run_dir"
done
