from __future__ import annotations

import argparse
import json
import logging
import os
import random
from time import perf_counter
from typing import Any

import numpy as np
import torch

from QAGNN import QueryAwareGNN
from grepo_progress import progress
from bugloc_data import (
    EmbeddingCache,
    GraphCache,
    _get_repo_embeddings,
    _get_repo_graph_data,
    load_data,
    load_filtered_issue_ids,
    prepare_multi_repo_training_data,
    prepare_multi_repo_training_data_stream,
    prepare_training_data,
    save_filtered_issue_ids,
)
from bugloc_query import DEFAULT_QWEN_EMB_MODEL_PATH
from bugloc_subgraph import create_inferer_filtered_subgraph, create_nhop_subgraph_fast
from bugloc_trainer import QueryAwareTrainer, load_checkpoint, save_checkpoint


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_FILTERED_ISSUE_IDS_DIR = os.environ.get("FILTERED_ISSUE_IDS_DIR")
DEFAULT_ANCHOR_ROOT = os.environ.get("ANCHOR_ROOT")
DEFAULT_CONTENT_EMBEDDING_ROOT = os.environ.get("CONTENT_EMBEDDING_ROOT") or os.environ.get("QUERY_CACHE_DIR")
DEFAULT_PYGGRAPH_ROOT = os.environ.get("PYGGRAPH_ROOT")


def parse_args():
    parser = argparse.ArgumentParser(description="GREPO bug localization: GNN reranker (joint training supported)")

    # Core mode
    parser.add_argument("--repo", type=str, default="astropy", help="Repo name (single-repo mode)")
    parser.add_argument("--joint_training", action="store_true", help="Enable joint training across multiple repos")
    parser.add_argument(
        "--repos",
        type=str,
        nargs="+",
        default=[],
        help="Repo list for joint training: e.g., --repos astropy scipy pandas",
    )

    # Training
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument(
        "--max_train_issues_per_epoch",
        type=int,
        default=0,
        help="Max issues per epoch (0=all). Useful for fast ablations.",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")

    # Subgraph
    parser.add_argument("--num_hops", type=int, default=1, help="K-hop for extractor anchors")
    parser.add_argument("--inferer_num_hops", type=int, default=1, help="K-hop for inferer anchors")
    parser.add_argument("--controlled_radius", action="store_true",
                        help="E9 incoming neighborhoods with one shared node limit")
    parser.add_argument("--max_subgraph_size", type=int, default=50000, help="Max nodes in selected subgraph")

    # Sampling / eval
    parser.add_argument("--num_samples", type=int, default=200, help="Number of sampled issues (debug)")
    parser.add_argument("--eval_freq", type=int, default=50, help="Evaluate every N issues")
    parser.add_argument("--eval_at_end", action="store_true", help="Evaluate at the end of each epoch")
    parser.add_argument(
        "--eval_only",
        action="store_true",
        default=False,
        help="Eval-only mode (requires --resume_from to point to a checkpoint)",
    )

    # Model
    parser.add_argument("--input_dim", type=int, default=6, help="Input feature dim")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--output_dim", type=int, default=1, help="Output dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of GNN layers")
    parser.add_argument(
        "--gnn_type",
        type=str,
        default="gcn",
        choices=[
            "gcn",
            "gat",
            "gatv2",
            "sage",
            "gin",
            "transformer",
            "graph",
            "gated",
            "arma",
            "sg",
            "gps",
        ],
        help="GNN backbone type",
    )

    parser.add_argument(
        "--activation",
        type=str,
        default="relu",
        choices=["relu", "gelu", "elu", "leaky_relu", "selu", "swish", "tanh", "sigmoid", "none"],
        help="Activation",
    )
    parser.add_argument(
        "--final_activation",
        type=str,
        default=None,
        choices=["relu", "gelu", "elu", "leaky_relu", "selu", "swish", "tanh", "sigmoid", "none"],
        help="Final activation",
    )
    parser.add_argument(
        "--norm_type",
        type=str,
        default="none",
        choices=["none", "batch", "layer", "graph"],
        help="Normalization layer type",
    )
    parser.add_argument("--norm_affine", action="store_true", help="Use affine parameters for normalization")

    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout")
    parser.add_argument("--input_dropout", type=float, default=0.0, help="Input dropout")
    parser.add_argument("--edge_dropout", type=float, default=0.0, help="Edge dropout")
    parser.add_argument("--mlp_dropout", type=float, default=0.0, help="MLP dropout")

    parser.add_argument("--use_residual", action="store_true", help="Use residual connections")
    parser.add_argument("--residual_type", type=str, default="add", choices=["add", "concat"], help="Residual type")

    parser.add_argument("--num_heads", type=int, default=1, help="Attention heads")
    parser.add_argument("--attention_dropout", type=float, default=0.0, help="Attention dropout")

    parser.add_argument("--aggr", type=str, default="add", choices=["add", "mean", "max"], help="Aggregation")
    parser.add_argument(
        "--layer_connection",
        type=str,
        default="sequential",
        choices=["sequential", "jumping_knowledge", "dense"],
        help="Inter-layer connection",
    )
    parser.add_argument("--jk_mode", type=str, default="cat", choices=["cat", "max", "lstm"], help="Jumping knowledge mode")

    parser.add_argument("--mlp_layers", type=int, default=1, help="Number of MLP layers")
    parser.add_argument("--mlp_hidden_dim", type=int, default=None, help="Hidden dim of the output MLP")

    parser.add_argument("--edge_dim", type=int, default=32, help="Edge feature dim")
    parser.add_argument("--global_pool", type=str, default="none", choices=["none", "mean", "max", "add"], help="Global pooling")
    parser.add_argument("--bias", action="store_true", default=True, help="Use bias")

    # Checkpoints / optimizer
    parser.add_argument("--resume_from", type=str, default="", help="Resume from checkpoint path")
    parser.add_argument("--save_checkpoint_freq", type=int, default=2000, help="Save checkpoint every N issues")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Checkpoint directory")

    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adam", "adamw", "sgd"], help="Optimizer")
    parser.add_argument(
        "--scheduler",
        type=str,
        default="plateau",
        choices=["plateau", "step", "cosine", "none"],
        help="LR scheduler",
    )
    parser.add_argument("--scheduler_patience", type=int, default=5, help="Scheduler patience")
    parser.add_argument("--scheduler_factor", type=float, default=0.5, help="Scheduler factor")

    parser.add_argument(
        "--loss_type",
        type=str,
        default="bce_with_logits",
        choices=["bce_with_logits", "focal", "weighted_bce", "rank"],
        help="Loss type",
    )
    parser.add_argument("--pos_weight", type=float, default=50.0, help="Positive class weight")
    parser.add_argument("--focal_alpha", type=float, default=0.25, help="Focal loss alpha")
    parser.add_argument("--focal_gamma", type=float, default=2.0, help="Focal loss gamma")

    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping")
    parser.add_argument("--grad_accumulation_steps", type=int, default=1, help="Gradient accumulation steps")

    # Query cache
    parser.add_argument("--query_cache_file", type=str, default="query_embeddings_cache.pkl", help="Query cache filename")
    parser.add_argument("--query_cache_strict", action="store_true", help="Fail when a cached query embedding is missing")
    parser.add_argument(
        "--query_cache_dir",
        type=str,
        default=os.environ.get("QUERY_CACHE_DIR") or DEFAULT_CONTENT_EMBEDDING_ROOT,
        help="Query cache root (env: QUERY_CACHE_DIR)",
    )
    parser.add_argument(
        "--query_cache_target_level",
        type=str,
        default="func",
        help="Query cache target level (e.g., func). Set to none to disable filtering.",
    )
    parser.add_argument(
        "--query_cache_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cache-only mode: do not generate query embeddings on-the-fly",
    )
    parser.add_argument("--evaluation_cache_dir", type=str, default="./evaluation_cache", help="Evaluation cache dir")

    # Data roots
    parser.add_argument("--anchor_root", type=str, default=DEFAULT_ANCHOR_ROOT, help="Anchor root (env: ANCHOR_ROOT)")
    parser.add_argument(
        "--content_embedding_root",
        type=str,
        default=DEFAULT_CONTENT_EMBEDDING_ROOT,
        help="Content embedding root (env: CONTENT_EMBEDDING_ROOT)",
    )
    parser.add_argument(
        "--pyggraph_root",
        type=str,
        default=DEFAULT_PYGGRAPH_ROOT,
        help="PyG graph root containing *.timed.pt (env: PYGGRAPH_ROOT)",
    )

    # Split alignment
    parser.add_argument(
        "--filtered_issue_ids_dir",
        type=str,
        default=DEFAULT_FILTERED_ISSUE_IDS_DIR,
        help="Filtered issue ids dir (env: FILTERED_ISSUE_IDS_DIR)",
    )
    parser.add_argument("--use_existing_filtered_issue_ids", action="store_true", default=True, help="Prefer existing *_filtered.pkl")
    parser.add_argument("--write_filtered_issue_ids", action="store_true", default=False, help="Write *_filtered.pkl when missing")
    parser.add_argument(
        "--joint_test_repos_file",
        type=str,
        default="",
        help="For 86-train/9-eval: keep test split only for these repos; others go to train",
    )
    parser.add_argument(
        "--joint_test_repos",
        type=str,
        nargs="*",
        default=None,
        help="Override joint_test_repos_file with explicit repo list",
    )
    parser.add_argument(
        "--joint_exclude_test_repos_from_train",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="0-shot: exclude eval repos from reranker training (requires joint_test_repos_*)",
    )

    parser.add_argument(
        "--gt_nodes_mode",
        type=str,
        default="func",
        choices=["func", "file", "both"],
        help="Training/eval GT mode: func=file=both",
    )
    parser.add_argument(
        "--eval_gt_nodes_mode",
        type=str,
        default="train",
        choices=["train", "func", "file", "both"],
        help="Eval-only GT mode override",
    )

    # Ablations
    parser.add_argument("--ablate_wo_sim", action="store_true", default=False, help="Ablation: remove query-node similarity feature")
    parser.add_argument("--ablate_wo_anchor", action="store_true", default=False, help="Ablation: remove anchor label feature")
    parser.add_argument("--ablate_wo_node_features", action="store_true", default=False, help="Ablation: remove all node features")
    parser.add_argument("--ablate_wo_edge_type", action="store_true", default=False, help="Ablation: keep edges but zero out edge type")
    parser.add_argument("--ablate_wo_contain_edges", action="store_true", default=False, help="Ablation: drop contain edges")
    parser.add_argument("--ablate_wo_call_edges", action="store_true", default=False, help="Ablation: drop call edges")
    parser.add_argument("--ablate_wo_inherit_edges", action="store_true", default=False, help="Ablation: drop inherit edges")
    parser.add_argument(
        "--ablate_drop_edge_attr_ids",
        type=int,
        nargs="*",
        default=None,
        help="Ablation: drop specific edge_attr ids",
    )

    # Lazy IO
    parser.add_argument(
        "--lazy_embeddings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Lazy-load embeddings (cache paths only, load slices per issue)",
    )
    parser.add_argument("--embedding_cache_max_items", type=int, default=1, help="Embedding LRU cache size")
    parser.add_argument(
        "--embedding_cache_cuda_evict",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Call torch.cuda.empty_cache() on embedding cache eviction",
    )
    parser.add_argument(
        "--lazy_graphs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Lazy-load graphs (cache paths only, load per repo)",
    )
    parser.add_argument("--graph_cache_max_items", type=int, default=1, help="Graph LRU cache size")
    parser.add_argument(
        "--stream_joint_repos",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stream joint repos to reduce memory",
    )

    # Inferer anchors
    parser.add_argument(
        "--inferer_anchor_fix_positions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fix inferer anchors stored as alive-subset positions",
    )
    parser.add_argument(
        "--inferer_anchor_fix_alive_frac_threshold",
        type=float,
        default=0.5,
        help="Threshold for inferer-anchor position fix",
    )
    parser.add_argument(
        "--disable_inferer_anchors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable inferer anchors",
    )
    parser.add_argument(
        "--inferer_allowed_node_types",
        type=int,
        nargs="*",
        default=None,
        help="Inferer subgraph filter: allowed node types (e.g., 1 2 3 4)",
    )

    # Qwen query embeddings
    parser.add_argument(
        "--qwen_model_path",
        type=str,
        default=DEFAULT_QWEN_EMB_MODEL_PATH,
        help="Local path for query embedding model (env: QWEN_EMB_MODEL_PATH)",
    )
    parser.add_argument("--qwen_tensor_parallel_size", type=int, default=1, help="vLLM tensor_parallel_size")

    # Temporal variants
    parser.add_argument("--temporal_filter_nodes", action="store_true", default=False, help="Strict: filter nodes by issue_time (no-future)")
    parser.add_argument(
        "--temporal_node_features",
        type=str,
        default="none",
        choices=["none", "temporal_features"],
        help="Leaky baseline: append temporal_features to input",
    )
    parser.add_argument("--temporal_edge_bins", type=int, default=0, help="Add binned edge-time features (0=off)")
    parser.add_argument("--temporal_edge_max_delta", type=int, default=0, help="Max delta days for binning (<=0 auto)")
    parser.add_argument(
        "--temporal_edge_window",
        type=int,
        default=0,
        help="Strict: keep edges within window_days of issue_time (0=off)",
    )
    parser.add_argument(
        "--temporal_edge_topk_per_src",
        type=int,
        default=0,
        help="Strict: after filtering, keep per-src most recent TopK edges (0=off)",
    )
    parser.add_argument("--temporal_edge_strict", action="store_true", default=False, help="Strict: drop edges with edge_time > issue_time")
    parser.add_argument(
        "--temporal_edge_time_source",
        type=str,
        default="start",
        choices=["start", "end"],
        help="Edge time source: start/end timestamp",
    )
    parser.add_argument("--temporal_edge_decay_tau", type=float, default=0.0, help="Edge decay tau (0=off)")

    # Temporal candidates fusion
    parser.add_argument(
        "--temporal_candidates_edge_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use temporal scores to gate message passing (edge weights)",
    )
    parser.add_argument(
        "--temporal_candidates_edge_gate_mode",
        type=str,
        default="max",
        choices=["max", "mean", "prod"],
        help="Edge gate aggregation for node scores",
    )
    parser.add_argument("--temporal_candidates_edge_gate_gamma", type=float, default=2.0, help="Edge gate gamma")
    parser.add_argument("--temporal_candidates_edge_gate_bias", type=float, default=0.0, help="Edge gate bias")
    parser.add_argument("--temporal_candidates_edge_gate_residual_alpha", type=float, default=1.0, help="Residual alpha")
    parser.add_argument(
        "--temporal_candidates_edge_gate_style",
        type=str,
        default="residual_sigmoid",
        choices=["sigmoid", "residual_sigmoid"],
        help="Edge gate style",
    )
    parser.add_argument(
        "--temporal_candidates_edge_gate_combine",
        type=str,
        default="multiply",
        choices=["multiply", "add"],
        help="How to combine gate with base edge weights",
    )

    parser.add_argument("--temporal_candidates_dir", type=str, default="", help="Temporal candidates JSONL dir (per repo)")
    parser.add_argument("--temporal_candidates_add_topn", type=int, default=0, help="Append Top-N candidates into pool")
    parser.add_argument("--temporal_candidates_expand_hops", type=int, default=0, help="Expansion hops around temporal candidate seeds")
    parser.add_argument("--temporal_candidates_expand_topk", type=int, default=0, help="Number of temporal candidates used as expansion seeds")
    parser.add_argument("--temporal_candidates_expand_max_size", type=int, default=20000, help="Node budget for temporal candidate expansion")
    parser.add_argument(
        "--temporal_candidates_no_inject",
        action="store_true",
        default=False,
        help="Do not inject candidates; only use score feature/gate",
    )
    parser.add_argument(
        "--temporal_candidates_virtual_edges",
        action="store_true",
        default=False,
        help="Add virtual edges between anchors and temporal candidates",
    )
    parser.add_argument(
        "--temporal_candidates_virtual_edges_candidate_topk",
        type=int,
        default=200,
        help="Virtual edges: use Top-K candidates (0=all)",
    )
    parser.add_argument(
        "--temporal_candidates_virtual_edges_anchor_topk",
        type=int,
        default=50,
        help="Virtual edges: use Top-K anchors (to control edge count)",
    )
    parser.add_argument(
        "--temporal_candidates_virtual_edges_type_id",
        type=int,
        default=99,
        help="Virtual edges: edge_attr type id (default=99; must be <100)",
    )
    parser.add_argument(
        "--temporal_candidates_virtual_edges_weight_mode",
        type=str,
        default="one",
        choices=["one", "score"],
        help="Virtual edges weight mode",
    )
    parser.add_argument(
        "--temporal_candidates_score_transform",
        type=str,
        default="auto",
        choices=["auto", "none", "sigmoid", "tanh"],
        help="Temporal score transform",
    )
    parser.add_argument(
        "--temporal_candidates_score_into_anchor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fuse temporal score into anchor features",
    )
    parser.add_argument(
        "--temporal_candidates_score_feature",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Concatenate temporal score as an extra node feature",
    )
    parser.add_argument(
        "--temporal_candidates_cache_max_items",
        type=int,
        default=16,
        help="Temporal candidate LRU cache size",
    )

    # DTFormer-lite node features
    parser.add_argument(
        "--temporal_neighbor_counts_mode",
        type=str,
        default="both",
        choices=["both", "out", "in", "undirected"],
        help="Neighbor count feature directions",
    )
    parser.add_argument(
        "--temporal_neighbor_counts_log1p",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply log1p to neighbor counts",
    )
    parser.add_argument(
        "--temporal_node_recency",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Append node recency feature exp(-delta_norm)",
    )
    parser.add_argument(
        "--temporal_node_timeencode_dim",
        type=int,
        default=0,
        help="Append node time encoding features",
    )

    parser.add_argument(
        "--joint_train_shuffle_mode",
        type=str,
        default="global",
        choices=["global", "by_repo", "none"],
        help="Joint-training shuffle mode",
    )

    # Inference mode
    parser.add_argument("--inference", action="store_true", help="Enable inference mode")
    parser.add_argument("--model_checkpoint", type=str, default="", help="Checkpoint for inference mode")
    parser.add_argument("--inference_rewriter_path", type=str, default="", help="Rewriter JSON path for inference")
    parser.add_argument("--inference_anchor_path", type=str, default="", help="Anchor JSON path for inference")

    return parser.parse_args()


def run_inference(args):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Inference mode: device=%s", device)

    if not args.model_checkpoint:
        raise ValueError("--model_checkpoint is required in inference mode")
    if not os.path.exists(args.model_checkpoint):
        raise FileNotFoundError(f"checkpoint not found: {args.model_checkpoint}")

    logger.info("Loading model checkpoint: %s", args.model_checkpoint)

    rewriter_data, anchor_data, code_embeddings, graph_data, node_contents = load_data(args=args)
    if getattr(args, "lazy_graphs", False) and isinstance(graph_data, (str, os.PathLike)):
        graph_cache = GraphCache(max_items=getattr(args, "graph_cache_max_items", 1))
        graph_data = _get_repo_graph_data(args.repo, {args.repo: graph_data}, graph_cache)

    model = QueryAwareGNN(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        num_layers=args.num_layers,
        gnn_type=args.gnn_type,
        activation=args.activation,
        final_activation=args.final_activation,
        dropout=args.dropout,
        num_heads=args.num_heads,
        edge_dim=args.edge_dim,
        global_pool=args.global_pool,
        use_residual=args.use_residual,
        residual_type=args.residual_type,
        norm_type=args.norm_type,
        norm_affine=args.norm_affine,
        attention_dropout=args.attention_dropout,
        aggr=args.aggr,
        layer_connection=args.layer_connection,
        jk_mode=args.jk_mode,
        mlp_layers=args.mlp_layers,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_dropout=args.mlp_dropout,
        bias=args.bias,
        input_dropout=args.input_dropout,
        edge_dropout=args.edge_dropout,
    ).to(device)

    trainer = QueryAwareTrainer(model=model, device=device, args=args, graph_data=graph_data)

    resume_info = load_checkpoint(args.model_checkpoint, model)
    logger.info("Loaded checkpoint: epoch=%s issue_idx=%s best_f1=%.4f", resume_info.get("epoch"), resume_info.get("issue_idx"), float(resume_info.get("best_f1", 0.0)))

    datasets = prepare_training_data(rewriter_data, anchor_data, node_contents, graph_data, num_samples=args.num_samples)

    inference_metrics = trainer.evaluate(
        datasets,
        code_embeddings,
        graph_data.edge_index,
        graph_data,
        max_subgraph_size=args.max_subgraph_size,
        data_type="inference",
        epoch=0,
        issue_idx=0,
    )

    logger.info("Inference completed")
    logger.info("Hit@K (inference set):")
    for k in [1, 5, 10, 20]:
        logger.info("  Hit@%d: %.4f", k, inference_metrics[f"gt_top_{k}_hit_rate"])

    if "avg_overall_coverage" in inference_metrics:
        logger.info("Coverage stats:")
        logger.info("  num_samples: %d", inference_metrics.get("test_samples", 0))
        logger.info("  avg_gt_nodes: %.2f", inference_metrics.get("avg_gt_nodes", 0))
        logger.info("  avg_extractor_coverage: %.4f", inference_metrics.get("avg_extractor_coverage", 0))
        logger.info("  avg_inferer_coverage: %.4f", inference_metrics.get("avg_inferer_coverage", 0))
        logger.info("  avg_overall_coverage: %.4f", inference_metrics.get("avg_overall_coverage", 0))

    logger.info("Inference outputs saved to: %s", trainer.result_manager.current_cache_file_test)
    trainer.query_generator.save_cache_final()
    return inference_metrics


def main():
    args = parse_args()

    # Release-friendly validation: do not rely on machine-specific default paths.
    required = [
        ("anchor_root", "ANCHOR_ROOT"),
        ("filtered_issue_ids_dir", "FILTERED_ISSUE_IDS_DIR"),
        ("pyggraph_root", "PYGGRAPH_ROOT"),
        ("content_embedding_root", "CONTENT_EMBEDDING_ROOT"),
        ("query_cache_dir", "QUERY_CACHE_DIR"),
    ]
    missing: list[str] = []
    for arg_name, env_name in required:
        v = getattr(args, arg_name, None)
        if v is None or str(v).strip() == "":
            missing.append(f"--{arg_name} (env: {env_name})")
    if not getattr(args, "query_cache_only", True):
        v = getattr(args, "qwen_model_path", None)
        if v is None or str(v).strip() == "":
            missing.append("--qwen_model_path (env: QWEN_EMB_MODEL_PATH)")
    if missing:
        raise ValueError(
            "Missing required paths:\n  - "
            + "\n  - ".join(missing)
            + "\nSee configs/paths.example.env in this release branch."
        )

    if args.joint_training and (not args.repos or len(args.repos) < 2):
        raise ValueError("--joint_training requires at least 2 repos via --repos")

    if args.inference:
        return run_inference(args)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    if args.joint_training:
        logger.info("Joint training: repos=%s", args.repos)
        if getattr(args, "stream_joint_repos", False):
            joint_data = prepare_multi_repo_training_data_stream(args, num_samples=args.num_samples)
        else:
            multi_repo_data = load_data(args=args)
            joint_data = prepare_multi_repo_training_data(multi_repo_data, num_samples=args.num_samples, args=args)
        train_data = joint_data["combined_train_data"]
        test_data = joint_data["combined_test_data"]
        repo_embeddings = joint_data["repo_embeddings"]
        repo_graphs = joint_data["repo_graphs"]

        embedding_cache = (
            EmbeddingCache(
                max_items=args.embedding_cache_max_items,
                cuda_empty_cache_on_evict=args.embedding_cache_cuda_evict,
            )
            if getattr(args, "lazy_embeddings", False)
            else None
        )
        graph_cache = GraphCache(max_items=args.graph_cache_max_items) if getattr(args, "lazy_graphs", False) else None

        logger.info("Joint datasets prepared")
        logger.info("  num_train=%d", len(train_data))
        logger.info("  num_test=%d", len(test_data))

        first_repo = list(repo_graphs.keys())[0]
        default_graph_data = _get_repo_graph_data(first_repo, repo_graphs, graph_cache)
        code_embeddings = None

    else:
        logger.info("Single-repo training: repo=%s", args.repo)
        rewriter_data, anchor_data, code_embeddings, graph_data, node_contents = load_data(args=args)
        datasets = prepare_training_data(rewriter_data, anchor_data, node_contents, graph_data, num_samples=args.num_samples)
        logger.info("Preparing split...")
        available_issue_ids = [int(issue_data[0]) for issue_data in datasets]
        train_id_set, test_id_set, _ = (None, None, None)
        if getattr(args, "use_existing_filtered_issue_ids", False):
            train_id_set, test_id_set, _ = load_filtered_issue_ids(args.repo, args.filtered_issue_ids_dir)
            if train_id_set is not None:
                logger.info("Using existing filtered split: %s", args.filtered_issue_ids_dir)

        if train_id_set is None or test_id_set is None:
            if getattr(args, "write_filtered_issue_ids", False):
                test_boundary = int(sorted(available_issue_ids)[int(0.8 * len(available_issue_ids))]) if available_issue_ids else 0
                save_filtered_issue_ids(args.repo, available_issue_ids, test_boundary, output_dir=args.filtered_issue_ids_dir)
                train_id_set, test_id_set, _ = load_filtered_issue_ids(args.repo, args.filtered_issue_ids_dir)
                logger.info("Wrote filtered split into: %s", args.filtered_issue_ids_dir)
            else:
                logger.warning("Filtered split missing; using default 80/20 split")
                sorted_ids = sorted(available_issue_ids)
                boundary_idx = int(0.8 * len(sorted_ids))
                boundary_idx = min(max(boundary_idx, 0), max(len(sorted_ids) - 1, 0))
                test_boundary = int(sorted_ids[boundary_idx]) if sorted_ids else 0
                train_id_set = set([i for i in available_issue_ids if i < test_boundary])
                test_id_set = set([i for i in available_issue_ids if i >= test_boundary])

        train_data = [issue_data for issue_data in datasets if issue_data[0] in train_id_set]
        test_data = [issue_data for issue_data in datasets if issue_data[0] in test_id_set]
        if len(train_data) == 0:
            raise ValueError("Empty train split. Check data and split settings.")
        if len(test_data) == 0:
            logger.warning("Empty test split; all issues are in train.")

        default_graph_data = graph_data
        repo_embeddings = {args.repo: code_embeddings}
        repo_graphs = {args.repo: graph_data}
        embedding_cache = (
            EmbeddingCache(
                max_items=args.embedding_cache_max_items,
                cuda_empty_cache_on_evict=args.embedding_cache_cuda_evict,
            )
            if getattr(args, "lazy_embeddings", False)
            else None
        )
        graph_cache = GraphCache(max_items=args.graph_cache_max_items) if getattr(args, "lazy_graphs", False) else None

    model = QueryAwareGNN(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        num_layers=args.num_layers,
        gnn_type=args.gnn_type,
        activation=args.activation,
        final_activation=args.final_activation,
        dropout=args.dropout,
        num_heads=args.num_heads,
        edge_dim=args.edge_dim,
        global_pool=args.global_pool,
        use_residual=args.use_residual,
        residual_type=args.residual_type,
        norm_type=args.norm_type,
        norm_affine=args.norm_affine,
        attention_dropout=args.attention_dropout,
        aggr=args.aggr,
        layer_connection=args.layer_connection,
        jk_mode=args.jk_mode,
        mlp_layers=args.mlp_layers,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_dropout=args.mlp_dropout,
        bias=args.bias,
        input_dropout=args.input_dropout,
        edge_dropout=args.edge_dropout,
    ).to(device)

    trainer = QueryAwareTrainer(model=model, device=device, args=args, graph_data=default_graph_data)

    best_f1 = 0.0
    start_epoch = 0

    # Resume training
    if args.resume_from:
        resume_info = load_checkpoint(args.resume_from, model, trainer.optimizer, trainer.scheduler)
        ckpt_epoch = int(resume_info.get("epoch", 0))
        ckpt_issue = int(resume_info.get("issue_idx", 0))
        best_f1 = float(resume_info.get("best_f1", 0.0))
        if resume_info.get("epoch_complete", False):
            start_epoch = ckpt_epoch + 1
        elif not args.eval_only:
            logger.warning("Checkpoint was saved during an epoch; restarting that epoch from the loaded weights")
            start_epoch = ckpt_epoch
        logger.info(
            "Resumed from checkpoint: epoch=%d issue_idx=%d best_f1=%.4f",
            ckpt_epoch,
            ckpt_issue,
            best_f1,
        )

    if args.eval_only:
        if not args.resume_from:
            raise ValueError("--eval_only requires --resume_from pointing to a checkpoint")
        logger.info("Eval-only mode: evaluating checkpoint")
        model.eval()

        # Eval-only for joint training: aggregate per repo
        if args.joint_training:
            accumulated_gt_top_k_hits: dict[int, list[float]] = {k: [] for k in [1, 5, 10, 20]}
            accumulated_predictions: dict[str, Any] = {}
            accumulated_coverage_stats: dict[str, list[float]] = {
                "extractor_coverage": [],
                "inferer_coverage": [],
                "overall_coverage": [],
                "extractor_nodes_count": [],
                "inferer_nodes_count": [],
                "combined_nodes_count": [],
                "gt_nodes_count": [],
            }

            per_repo: dict[str, Any] = {}
            for repo_name in repo_graphs.keys():
                per_repo[repo_name] = {
                    "gt_top_k_hits": {k: [] for k in [1, 5, 10, 20]},
                    "predictions": {},
                    "coverage_stats": {k: [] for k in accumulated_coverage_stats.keys()},
                }

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            with torch.no_grad():
                for issue_data in progress(test_data, "Evaluation", repo_of=lambda row: row[-1], device=device):
                    issue_idx, queries, anchor_labels, gt_labels, extra_info, repo_name = issue_data
                    code_embeddings = _get_repo_embeddings(repo_name, repo_embeddings, embedding_cache)
                    current_graph_data = _get_repo_graph_data(repo_name, repo_graphs, graph_cache)

                    gt_top_k_hits, predictions, coverage_stats = trainer.evaluate(
                        issue_data,
                        code_embeddings,
                        current_graph_data.edge_index,
                        current_graph_data,
                        max_subgraph_size=args.max_subgraph_size,
                        data_type="test",
                        epoch=0,
                        issue_idx=len(train_data) - 1,
                    )
                    for k in [1, 5, 10, 20]:
                        accumulated_gt_top_k_hits[k].extend(gt_top_k_hits[k])
                    accumulated_predictions.update(predictions)
                    for key in accumulated_coverage_stats:
                        accumulated_coverage_stats[key].extend(coverage_stats[key])

                    acc = per_repo[repo_name]
                    for k in [1, 5, 10, 20]:
                        acc["gt_top_k_hits"][k].extend(gt_top_k_hits[k])
                    acc["predictions"].update(predictions)
                    for key in acc["coverage_stats"]:
                        acc["coverage_stats"][key].extend(coverage_stats[key])

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - started
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None

            test_metrics = trainer.compute_results_and_manage_cache(
                accumulated_gt_top_k_hits,
                test_data,
                accumulated_predictions,
                data_type="test",
                epoch=0,
                issue_idx=0,
                coverage_stats=accumulated_coverage_stats,
            )

            logger.info("Per-repo results (eval-only):")
            summary = {"checkpoint": args.resume_from, "repositories": {}}

            def scores(metrics, count, stats):
                at_cap = sum(n >= args.max_subgraph_size for n in stats["combined_nodes_count"])
                return {
                    "issues": count,
                    "coverage": float(metrics["avg_overall_coverage"]),
                    "mean_nodes": float(metrics["avg_combined_nodes"]),
                    "issues_at_cap": at_cap,
                    "cap_rate": at_cap / count,
                    **{f"Hit@{k}": float(metrics[f"gt_top_{k}_hit_rate"]) for k in (1, 5, 10, 20)},
                }

            for repo_name, repo_results in per_repo.items():
                repo_test_data = [data for data in test_data if data[-1] == repo_name]
                if not repo_test_data:
                    continue
                repo_metrics = trainer.compute_results_and_manage_cache(
                    repo_results["gt_top_k_hits"],
                    repo_test_data,
                    repo_results["predictions"],
                    data_type="test",
                    epoch=0,
                    issue_idx=0,
                    coverage_stats=repo_results["coverage_stats"],
                )
                logger.info("Repo '%s':", repo_name)
                summary["repositories"][repo_name] = scores(repo_metrics, len(repo_test_data), repo_results["coverage_stats"])
                for k in [1, 5, 10, 20]:
                    logger.info("  Hit@%d: %.4f", k, repo_metrics[f"gt_top_{k}_hit_rate"])
                logger.info("  num_test_issues: %d", len(repo_test_data))
                logger.info("  overall_coverage: %.4f", repo_metrics["avg_overall_coverage"])

            if args.joint_exclude_test_repos_from_train and args.joint_test_repos:
                missing = set(args.joint_test_repos) - summary["repositories"].keys()
                if missing:
                    raise ValueError(f"Missing test results for {sorted(missing)}")
            summary["overall"] = scores(test_metrics, len(test_data), accumulated_coverage_stats)
            summary["overall"].update(seconds_per_issue=elapsed / len(test_data), peak_vram_gib=peak)
            if args.controlled_radius:
                summary.update(hops=args.num_hops, max_subgraph_size=args.max_subgraph_size)
                print(f"E9 {args.num_hops} hops | {json.dumps(summary['overall'])}", flush=True)
            os.makedirs(args.evaluation_cache_dir, exist_ok=True)
            output = os.path.join(args.evaluation_cache_dir, "summary.json")
            with open(output, "w", encoding="utf-8") as stream:
                json.dump(summary, stream, indent=2)
            print(f"Evaluation results saved to {output}", flush=True)
            for name, row in [*summary["repositories"].items(), ("Overall", summary["overall"])]:
                rates = "  ".join(f"Hit@{k} {row[f'Hit@{k}']:.2%}" for k in (1, 5, 10, 20))
                print(f"{name:20} {row['issues']:6} issues  Coverage {row['coverage']:.2%}  {rates}", flush=True)

        else:
            test_metrics = trainer.evaluate(
                test_data,
                code_embeddings,
                default_graph_data.edge_index,
                default_graph_data,
                max_subgraph_size=args.max_subgraph_size,
                data_type="test",
                epoch=0,
                issue_idx=len(train_data) - 1,
            )

        logger.info("Hit@K (test set):")
        for k in [1, 5, 10, 20]:
            logger.info("  Hit@%d: %.4f", k, test_metrics[f"gt_top_{k}_hit_rate"])
        return

    if args.grad_accumulation_steps < 1:
        raise ValueError("--grad_accumulation_steps must be positive")
    logger.info("Effective batch size: %d issues per optimizer step; optimizer LR: %g",
                args.grad_accumulation_steps, trainer.optimizer.param_groups[0]["lr"])

    # Train
    logger.info("Start training: epochs=%d", int(args.epochs))
    logger.info("Eval frequency: %d issues", int(args.eval_freq))
    logger.info("Checkpoint frequency: %d issues", int(args.save_checkpoint_freq))

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0
        actual_train_count = 0

        if args.joint_training:
            train_data.sort(key=lambda item: (item[-1], int(item[0])))
            shuffle_mode = getattr(args, "joint_train_shuffle_mode", "global")
            if shuffle_mode != "none":
                random.Random(42 + epoch).shuffle(train_data)

        max_train = int(getattr(args, "max_train_issues_per_epoch", 0) or 0)
        train_iter = train_data
        if max_train > 0:
            train_iter = train_data[:max_train]
        if args.joint_training and shuffle_mode == "by_repo":
            grouped = {}
            for item in train_iter:
                grouped.setdefault(item[-1], []).append(item)
            train_iter = [item for group in grouped.values() for item in group]

        epoch_label = f"Epoch {epoch + 1}/{args.epochs}"

        def training_metrics(done):
            loss_text = f"{total_loss / actual_train_count:.6f}" if actual_train_count else "n/a"
            return f" | avg loss {loss_text} | skipped {done - actual_train_count}"

        training = progress(
            train_iter, f"{epoch_label} Training", device=device,
            repo_of=lambda row: row[-1] if args.joint_training else args.repo,
            metrics=training_metrics,
        )
        for i, issue_data in enumerate(training):
            if args.joint_training:
                issue_idx, queries, anchor_labels, gt_labels, extra_info, repo_name = issue_data
                code_embeddings = _get_repo_embeddings(repo_name, repo_embeddings, embedding_cache)
                current_graph_data = _get_repo_graph_data(repo_name, repo_graphs, graph_cache)
                edge_index = current_graph_data.edge_index
                loss = trainer.train_on_issue(
                    issue_data,
                    code_embeddings,
                    edge_index,
                    current_graph_data,
                    max_subgraph_size=args.max_subgraph_size,
                )
            else:
                issue_idx, queries, anchor_labels, gt_labels, extra_info = issue_data
                loss = trainer.train_on_issue(
                    issue_data,
                    code_embeddings,
                    default_graph_data.edge_index,
                    default_graph_data,
                    max_subgraph_size=args.max_subgraph_size,
                )

            if loss is not None:
                total_loss += float(loss)
                actual_train_count += 1

            if args.eval_freq > 0 and (i + 1) % args.eval_freq == 0:
                logger.info("Intermediate eval (epoch %d, issue %d/%d)", epoch + 1, i + 1, len(train_iter))
                avg_loss = total_loss / max(1, actual_train_count)
                logger.info("Average training loss: %.6f", avg_loss)

                model.eval()
                with torch.no_grad():
                    if args.joint_training:
                        accumulated_gt_top_k_hits: dict[int, list[float]] = {k: [] for k in [1, 5, 10, 20]}
                        accumulated_predictions: dict[str, Any] = {}
                        accumulated_coverage_stats: dict[str, list[float]] = {
                            "extractor_coverage": [],
                            "inferer_coverage": [],
                            "overall_coverage": [],
                            "extractor_nodes_count": [],
                            "inferer_nodes_count": [],
                            "combined_nodes_count": [],
                            "gt_nodes_count": [],
                        }

                        for issue_data_test in progress(
                            test_data, f"{epoch_label} Intermediate validation",
                            repo_of=lambda row: row[-1], device=device,
                        ):
                            issue_idx, queries, anchor_labels, gt_labels, extra_info, repo_name = issue_data_test
                            code_embeddings = _get_repo_embeddings(repo_name, repo_embeddings, embedding_cache)
                            current_graph_data = _get_repo_graph_data(repo_name, repo_graphs, graph_cache)
                            gt_top_k_hits, predictions, coverage_stats = trainer.evaluate(
                                issue_data_test,
                                code_embeddings,
                                current_graph_data.edge_index,
                                current_graph_data,
                                max_subgraph_size=args.max_subgraph_size,
                                data_type="test",
                                epoch=epoch,
                                issue_idx=i,
                            )
                            for k in [1, 5, 10, 20]:
                                accumulated_gt_top_k_hits[k].extend(gt_top_k_hits[k])
                            accumulated_predictions.update(predictions)
                            for key in accumulated_coverage_stats:
                                accumulated_coverage_stats[key].extend(coverage_stats[key])

                        test_metrics = trainer.compute_results_and_manage_cache(
                            accumulated_gt_top_k_hits,
                            test_data,
                            accumulated_predictions,
                            data_type="test",
                            epoch=epoch,
                            issue_idx=i,
                            coverage_stats=accumulated_coverage_stats,
                        )
                    else:
                        test_metrics = trainer.evaluate(
                            test_data,
                            code_embeddings,
                            default_graph_data.edge_index,
                            default_graph_data,
                            max_subgraph_size=args.max_subgraph_size,
                            data_type="test",
                            epoch=epoch,
                            issue_idx=i,
                        )

                logger.info("Hit@K (test set):")
                for k in [1, 5, 10, 20]:
                    logger.info("  Hit@%d: %.4f", k, test_metrics[f"gt_top_{k}_hit_rate"])

                if test_metrics["gt_top_10_hit_rate"] > best_f1:
                    best_f1 = test_metrics["gt_top_10_hit_rate"]
                    save_checkpoint(
                        model,
                        trainer.optimizer,
                        trainer.scheduler,
                        epoch,
                        i,
                        best_f1,
                        test_metrics,
                        args.checkpoint_dir,
                        "best_model",
                        args,
                    )
                    logger.info("New best Hit@10: %.4f (saved)", best_f1)

                model.train()

        avg_loss = total_loss / max(1, actual_train_count)
        if actual_train_count == 0:
            raise RuntimeError("No training updates in this epoch. Check subgraph coverage and the issue labels.")
        trainer.flush_accumulated_gradients()
        logger.info("Epoch %d completed: avg_train_loss=%.6f", epoch + 1, avg_loss)

        # End-of-epoch eval
        if args.eval_at_end:
            model.eval()
            with torch.no_grad():
                if args.joint_training:
                    accumulated_gt_top_k_hits: dict[int, list[float]] = {k: [] for k in [1, 5, 10, 20]}
                    accumulated_predictions: dict[str, Any] = {}
                    accumulated_coverage_stats: dict[str, list[float]] = {
                        "extractor_coverage": [],
                        "inferer_coverage": [],
                        "overall_coverage": [],
                        "extractor_nodes_count": [],
                        "inferer_nodes_count": [],
                        "combined_nodes_count": [],
                        "gt_nodes_count": [],
                    }
                    for issue_data_test in progress(
                        test_data, f"{epoch_label} Validation", repo_of=lambda row: row[-1], device=device,
                    ):
                        issue_idx, queries, anchor_labels, gt_labels, extra_info, repo_name = issue_data_test
                        code_embeddings = _get_repo_embeddings(repo_name, repo_embeddings, embedding_cache)
                        current_graph_data = _get_repo_graph_data(repo_name, repo_graphs, graph_cache)
                        gt_top_k_hits, predictions, coverage_stats = trainer.evaluate(
                            issue_data_test,
                            code_embeddings,
                            current_graph_data.edge_index,
                            current_graph_data,
                            max_subgraph_size=args.max_subgraph_size,
                            data_type="test",
                            epoch=epoch,
                            issue_idx=len(train_data) - 1,
                        )
                        for k in [1, 5, 10, 20]:
                            accumulated_gt_top_k_hits[k].extend(gt_top_k_hits[k])
                        accumulated_predictions.update(predictions)
                        for key in accumulated_coverage_stats:
                            accumulated_coverage_stats[key].extend(coverage_stats[key])

                    test_metrics = trainer.compute_results_and_manage_cache(
                        accumulated_gt_top_k_hits,
                        test_data,
                        accumulated_predictions,
                        data_type="test",
                        epoch=epoch,
                        issue_idx=0,
                        coverage_stats=accumulated_coverage_stats,
                    )
                else:
                    test_metrics = trainer.evaluate(
                        test_data,
                        code_embeddings,
                        default_graph_data.edge_index,
                        default_graph_data,
                        max_subgraph_size=args.max_subgraph_size,
                        data_type="test",
                        epoch=epoch,
                        issue_idx=len(train_data) - 1,
                    )

            logger.info("Hit@K (test set):")
            for k in [1, 5, 10, 20]:
                logger.info("  Hit@%d: %.4f", k, test_metrics[f"gt_top_{k}_hit_rate"])

            if test_metrics["gt_top_10_hit_rate"] > best_f1:
                best_f1 = test_metrics["gt_top_10_hit_rate"]
                save_checkpoint(
                    model,
                    trainer.optimizer,
                    trainer.scheduler,
                    epoch,
                    len(train_data) - 1,
                    best_f1,
                    test_metrics,
                    args.checkpoint_dir,
                    "best_model",
                    args,
                )
                logger.info("New best Hit@10: %.4f (saved)", best_f1)

        # Always checkpoint at epoch end
        save_checkpoint(
            model,
            trainer.optimizer,
            trainer.scheduler,
            epoch,
            len(train_iter) - 1,
            best_f1,
            {},
            args.checkpoint_dir,
            "epoch_end",
            args,
        )
        trainer.query_generator.save_cache_final()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    trainer.query_generator.save_cache_final()
    trainer.result_manager.cleanup_cache()
    best_results = trainer.result_manager.get_best_results()
    if best_results:
        logger.info("Final best:")
        logger.info("  Hit@10: %.4f", float(best_results.get("best_top10_score", 0)))
        logger.info("  saved_at: %s", trainer.result_manager.best_results_file)
        logger.info("  num_issues: %d", len(best_results.get("results", {})))

    logger.info("Training completed: best Hit@10=%.4f", best_f1)
    print(f"Final Hit@10: {best_f1:.4f}", flush=True)
    logger.info("Query cache saved to: %s", args.query_cache_file)


if __name__ == "__main__":
    main()
