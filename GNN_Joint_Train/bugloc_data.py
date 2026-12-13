from __future__ import annotations

import gc
import json
import logging
import os
import pickle
import random
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open
from torch_geometric.data import Data

from grepo_progress import progress


logger = logging.getLogger(__name__)

FILTERED_CACHE_DIR = os.environ.get("FILTERED_ISSUE_IDS_DIR") or "./filtered_issue_ids"

def _resolve_content_embedding_file(content_root: str, repo_name: str) -> str:
    candidate = os.path.join(content_root, repo_name, f"{repo_name}_embeddings.safetensors")
    if os.path.exists(candidate):
        return candidate
    repo_dir = os.path.join(content_root, repo_name)
    if os.path.isdir(repo_dir):
        for fn in os.listdir(repo_dir):
            if fn.endswith("_embeddings.safetensors"):
                return os.path.join(repo_dir, fn)
    raise FileNotFoundError(f"content embedding not found under {repo_dir}")


def _load_embeddings_from_path(path: str | os.PathLike):
    path = str(path)
    if path.endswith(".safetensors"):
        with safe_open(path, framework="pt") as f:
            # Prefer a slice view to avoid loading multi-GB tensors into RAM.
            # The returned object supports tensor-style indexing (e.g., emb[idxs]).
            for key in ("embeddings", "tensor"):
                try:
                    return f.get_slice(key)
                except Exception:
                    pass
            # Fall back to the first available key.
            keys = list(f.keys())
            if not keys:
                raise FileNotFoundError(f"No tensors found in {path}")
            return f.get_slice(keys[0])
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        for key in ["embeddings", "tensor", "data"]:
            if key in obj and isinstance(obj[key], torch.Tensor):
                return obj[key]
    raise FileNotFoundError(f"Failed to load embeddings from {path}")


def _load_graph_from_path(path: str | os.PathLike) -> Data:
    data = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    if hasattr(data, "edge_attr"):
        try:
            data.edge_type_count = int(data.edge_attr.max().item()) + 1
        except Exception:
            pass
    return data


class EmbeddingCache:
    def __init__(self, max_items: int = 1, cuda_empty_cache_on_evict: bool = False):
        self.max_items = max(1, int(max_items))
        self.cuda_empty_cache_on_evict = bool(cuda_empty_cache_on_evict)
        self._cache: OrderedDict[str, Any] = OrderedDict()

    def get(self, repo_name: str, embedding_path: str | os.PathLike) -> Any:
        if repo_name in self._cache:
            self._cache.move_to_end(repo_name)
            return self._cache[repo_name]
        emb = _load_embeddings_from_path(embedding_path)
        # Avoid full-tensor finite scans here: some repos have 10s-of-GB embeddings and
        # `torch.isfinite(emb).all()` would dominate runtime and defeat lazy loading.
        # We validate/fix non-finite values on the per-issue sliced tensors instead.
        self._cache[repo_name] = emb
        self._cache.move_to_end(repo_name)
        if len(self._cache) > self.max_items:
            evicted, _ = self._cache.popitem(last=False)
            logger.info("Evicted embeddings for repo %s from cache", evicted)
            if self.cuda_empty_cache_on_evict and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return emb


class GraphCache:
    def __init__(self, max_items: int = 1):
        self.max_items = max(1, int(max_items))
        self._cache: OrderedDict[str, Data] = OrderedDict()

    def get(self, repo_name: str, graph_path: str | os.PathLike) -> Data:
        if repo_name in self._cache:
            self._cache.move_to_end(repo_name)
            return self._cache[repo_name]
        graph = _load_graph_from_path(graph_path)
        self._cache[repo_name] = graph
        self._cache.move_to_end(repo_name)
        if len(self._cache) > self.max_items:
            evicted, _ = self._cache.popitem(last=False)
            logger.info("Evicted graph for repo %s from cache", evicted)
        return graph


def _get_repo_embeddings(repo_name: str, repo_embeddings: Dict[str, Any], embedding_cache: EmbeddingCache | None) -> torch.Tensor:
    emb = repo_embeddings[repo_name]
    if isinstance(emb, (str, os.PathLike)):
        if embedding_cache is None:
            embedding_cache = EmbeddingCache(max_items=1)
        return embedding_cache.get(repo_name, emb)
    return emb


def _get_repo_graph_data(repo_name: str, repo_graphs: Dict[str, Any], graph_cache: GraphCache | None) -> Data:
    graph_data = repo_graphs[repo_name]
    if isinstance(graph_data, (str, os.PathLike)):
        if graph_cache is None:
            graph_cache = GraphCache(max_items=1)
        return graph_cache.get(repo_name, graph_data)
    return graph_data


def load_single_repo_data(args, repo_name, inference_mode=False, inference_rewriter_path=None, inference_anchor_path=None, lazy_embeddings: bool = False, lazy_graphs: bool = False):

    logger.info("Loading repo %s data...", repo_name)
    
    if inference_mode:
        logger.info("[Inference] Loading rewriter data: %s", inference_rewriter_path)
        with open(inference_rewriter_path, 'r') as f:
            rewriter_data = json.load(f)
        
        logger.info("[Inference] Loading anchor data: %s", inference_anchor_path)
        with open(inference_anchor_path, 'r') as f:
            anchor_data = json.load(f)
    else:
        with open(os.path.join(args.anchor_root, repo_name, "rewriter_output_post.json"), 'r') as f:
            rewriter_data = json.load(f)
        
        with open(os.path.join(args.anchor_root, repo_name, "anchor_node.json"), 'r') as f:
            anchor_data = json.load(f)
    
    # embeddings
    embedding_file = _resolve_content_embedding_file(args.content_embedding_root, repo_name)
    if lazy_embeddings:
        embedding_matrix = embedding_file
    else:
        with safe_open(embedding_file, framework="pt") as f:
            embedding_matrix = f.get_slice('embeddings')
    # graph
    graph_file = os.path.join(args.pyggraph_root, f"{repo_name}.timed.pt")
    if lazy_graphs:
        graph_data = graph_file
    else:
        graph_data = _load_graph_from_path(graph_file)

    node_contents = {}
    
    logger.info("Repo %s - Rewriter records: %d", repo_name, len(rewriter_data))
    logger.info("Repo %s - Anchor records: %d", repo_name, len(anchor_data))
    if lazy_embeddings:
        logger.info("Repo %s - Code embeddings: lazy (%s)", repo_name, embedding_file)
    else:
        logger.info("Repo %s - Code embeddings: %s", repo_name, embedding_matrix.get_shape())
    if lazy_graphs:
        logger.info("Repo %s - Graph: lazy (%s)", repo_name, graph_file)
    else:
        logger.info("Repo %s - Graph: %d nodes, %d edges", repo_name, graph_data.num_nodes, graph_data.num_edges)
    
    return rewriter_data, anchor_data, embedding_matrix, graph_data, node_contents


def load_data(args=None):

    logger.info("Loading data...")

    if args.inference:
        if not args.inference_rewriter_path or not args.inference_anchor_path:
            raise ValueError("Inference mode requires --inference_rewriter_path and --inference_anchor_path")

        return load_single_repo_data(
            args=args,
            repo_name=args.repo,
            inference_mode=True,
            inference_rewriter_path=args.inference_rewriter_path,
            inference_anchor_path=args.inference_anchor_path,
            lazy_embeddings=getattr(args, "lazy_embeddings", False),
            lazy_graphs=getattr(args, "lazy_graphs", False),
        )
    
    if args.joint_training:
        if not args.repos or len(args.repos) < 2:
            raise ValueError("Joint training requires at least 2 repos (use --repos repo1 repo2 ...)")
        
        logger.info("[Joint] Loading %d repos: %s", len(args.repos), args.repos)
        
        multi_repo_data = {}
        for repo_name in args.repos:
            try:
                repo_data = load_single_repo_data(
                    args,
                    repo_name,
                    inference_mode=False,
                    lazy_embeddings=getattr(args, "lazy_embeddings", False),
                    lazy_graphs=getattr(args, "lazy_graphs", False),
                )
                multi_repo_data[repo_name] = repo_data
                logger.info("Loaded repo: %s", repo_name)
            except Exception as e:
                logger.error("Failed to load repo %s: %s", repo_name, e)
                raise ValueError(f"Failed to load repo {repo_name}: {e}")
        
        logger.info("[Joint] Data loading complete: %d repos", len(multi_repo_data))
        return multi_repo_data
    
    else:
        logger.info("[Single] Loading repo: %s", args.repo)
        return load_single_repo_data(
            args,
            args.repo,
            inference_mode=False,
            lazy_embeddings=getattr(args, "lazy_embeddings", False),
            lazy_graphs=getattr(args, "lazy_graphs", False),
        )


def _maybe_fix_inferer_anchor_positions(
    inferer_anchor_nodes: Any,
    graph_data: Any,
    issue_time: Any,
    *,
    alive_frac_threshold: float = 0.5,
) -> tuple[Any, bool]:
    """Fix CFRAG-style inferer anchors stored as positions within the alive-node subset.

    Some anchor_node.json artifacts store inferer anchors as indices in the per-issue alive subset
    (graphindice) instead of global node ids. This maps those positions back to global node ids.
    """
    if not inferer_anchor_nodes:
        return inferer_anchor_nodes, False
    if issue_time is None:
        return inferer_anchor_nodes, False
    if not hasattr(graph_data, "starttimestamp") or not hasattr(graph_data, "endtimestamp"):
        return inferer_anchor_nodes, False
    try:
        issue_time_i = int(issue_time)
    except Exception:
        return inferer_anchor_nodes, False

    start = graph_data.starttimestamp
    end = graph_data.endtimestamp
    # Match CFRAG generation: start <= t < end
    alive_mask = (issue_time_i >= start) & (issue_time_i < end)
    alive_idx = torch.nonzero(alive_mask).flatten()
    if alive_idx.numel() == 0:
        return inferer_anchor_nodes, False
    alive_set = set(int(x) for x in alive_idx.tolist())

    def _flatten_ints(obj: Any) -> list[int]:
        out: list[int] = []
        if obj is None:
            return out
        if isinstance(obj, (list, tuple)):
            for it in obj:
                out.extend(_flatten_ints(it))
            return out
        try:
            out.append(int(obj))
        except Exception:
            pass
        return out

    flat = _flatten_ints(inferer_anchor_nodes)
    if not flat:
        return inferer_anchor_nodes, False

    alive_frac = sum(1 for x in flat if x in alive_set) / float(len(flat))
    if alive_frac >= float(alive_frac_threshold):
        return inferer_anchor_nodes, False

    alive_list = alive_idx.tolist()

    def _map_positions(obj: Any) -> Any:
        if obj is None:
            return obj
        if isinstance(obj, (list, tuple)):
            mapped = []
            for it in obj:
                mi = _map_positions(it)
                if mi is None:
                    continue
                mapped.append(mi)
            return mapped
        try:
            p = int(obj)
        except Exception:
            return None
        if 0 <= p < len(alive_list):
            return int(alive_list[p])
        return None

    fixed = _map_positions(inferer_anchor_nodes)
    if not _flatten_ints(fixed):
        return inferer_anchor_nodes, False
    return fixed, True


def prepare_training_data_fast(rewriter_data, anchor_data, node_contents, graph_data, num_samples=100, args=None):
    # TODO: file-level targets may map to multiple nodes; verify GT mapping if you use `--gt_nodes_mode file/both`.
    num_nodes = graph_data.num_nodes
    max_node_id = num_nodes - 1
    
    
    valid_samples = []
    logger.info("Preprocessing...")
    
    
    for idx_str, anchor_item in anchor_data.items():
        rewriter_item = rewriter_data.get(idx_str)
        if not rewriter_item:
            continue
            
        
        queries = rewriter_item.get('query')
        extractor_anchor_nodes = anchor_item.get('extractor_anchor_nodes')
        inferer_anchor_nodes = anchor_item.get('inferer_anchor_nodes')
        gt_nodes_mode = str(getattr(args, "gt_nodes_mode", "func") or "func").lower() if args else "func"
        gt_nodes_func = anchor_item.get('patch_related_node_ids') or []
        gt_nodes_file = anchor_item.get('tarfiles_ids') or []
        if gt_nodes_mode == "file":
            gt_nodes = gt_nodes_file
        elif gt_nodes_mode == "both":
            gt_nodes = list(dict.fromkeys(list(gt_nodes_func) + list(gt_nodes_file)))
        else:
            # default: function-level GT
            gt_nodes = gt_nodes_func
        issue_time = anchor_item.get('issue_time')

        if args and getattr(args, "disable_inferer_anchors", False):
            inferer_anchor_nodes = []
            anchor_item["inferer_anchor_nodes"] = inferer_anchor_nodes

        if (
            inferer_anchor_nodes
            and args
            and getattr(args, "inferer_anchor_fix_positions", False)
        ):
            inferer_anchor_nodes, fixed = _maybe_fix_inferer_anchor_positions(
                inferer_anchor_nodes,
                graph_data,
                issue_time,
                alive_frac_threshold=float(getattr(args, "inferer_anchor_fix_alive_frac_threshold", 0.5)),
            )
            if fixed:
                # Overwrite the anchor item so downstream uses the fixed inferer anchors.
                anchor_item["inferer_anchor_nodes"] = inferer_anchor_nodes

        combined_anchor_nodes = []
        if extractor_anchor_nodes:
            combined_anchor_nodes.extend(extractor_anchor_nodes)
        if inferer_anchor_nodes:
            
            for node_list in inferer_anchor_nodes:
                combined_anchor_nodes.extend(node_list)
        
        combined_anchor_nodes = list(set(combined_anchor_nodes))
        
        if queries and combined_anchor_nodes and (gt_nodes_func or gt_nodes_file):
            valid_samples.append(
                (
                    int(idx_str),
                    queries,
                    combined_anchor_nodes,
                    gt_nodes,
                    gt_nodes_func,
                    gt_nodes_file,
                    gt_nodes_mode,
                    extractor_anchor_nodes or [],
                    inferer_anchor_nodes or [],
                    issue_time,
                )
            )
    
    logger.info("Preprocessing complete: %d valid samples", len(valid_samples))
    datasets = []
    total_gt_matches = 0
    for i, (idx, queries, combined_anchor_nodes, gt_nodes, gt_nodes_func, gt_nodes_file, gt_nodes_mode, extractor_anchors, inferer_anchors, issue_time) in enumerate(valid_samples):
        combined_anchor_array = np.array(combined_anchor_nodes, dtype=np.int32)
        gt_array = np.array(gt_nodes, dtype=np.int32)
        gt_func_array = np.array(gt_nodes_func or [], dtype=np.int32)
        gt_file_array = np.array(gt_nodes_file or [], dtype=np.int32)
        combined_anchor_mask = (combined_anchor_array >= 0) & (combined_anchor_array <= max_node_id)
        gt_mask = (gt_array >= 0) & (gt_array <= max_node_id)
        gt_func_mask = (gt_func_array >= 0) & (gt_func_array <= max_node_id)
        gt_file_mask = (gt_file_array >= 0) & (gt_file_array <= max_node_id)
        valid_combined_anchors = combined_anchor_array[combined_anchor_mask]
        valid_gts = gt_array[gt_mask]
        valid_gt_func = gt_func_array[gt_func_mask]
        valid_gt_file = gt_file_array[gt_file_mask]
        valid_gt_both = list(dict.fromkeys(list(valid_gt_func.tolist()) + list(valid_gt_file.tolist())))
        intersection = np.intersect1d(valid_gts, valid_combined_anchors)
        overlap_ratio = len(intersection) / len(valid_gts) if len(valid_gts) > 0 else 0.0
        extractor_array = np.array(extractor_anchors, dtype=np.int32) if extractor_anchors else np.array([], dtype=np.int32)
        inferer_flat = []
        if inferer_anchors:
            for node_list in inferer_anchors:
                inferer_flat.extend(node_list)
        inferer_array = np.array(list(set(inferer_flat)), dtype=np.int32) if inferer_flat else np.array([], dtype=np.int32) 
        valid_extractors = extractor_array[(extractor_array >= 0) & (extractor_array <= max_node_id)] if len(extractor_array) > 0 else np.array([], dtype=np.int32)
        valid_inferers = inferer_array[(inferer_array >= 0) & (inferer_array <= max_node_id)] if len(inferer_array) > 0 else np.array([], dtype=np.int32)
        
        if len(valid_combined_anchors) > 0 and len(valid_gts) > 0:
            extra_info = {
                'extractor_nodes': valid_extractors.tolist(),
                'inferer_nodes': valid_inferers.tolist(),
                'combined_nodes': valid_combined_anchors.tolist(),
                'issue_time': issue_time,
                'gt_nodes': valid_gts.tolist(),
                # Additional GT views for analysis / multi-target evaluation.
                'gt_nodes_mode': gt_nodes_mode,
                'gt_nodes_func': valid_gt_func.tolist(),
                'gt_nodes_file': valid_gt_file.tolist(),
                'gt_nodes_both': valid_gt_both,
            }
            datasets.append((idx, queries, None, None, extra_info))
            total_gt_matches += len(valid_gts)
            
            if i < 2 or (i + 1) % 500 == 0:
                logger.info("Processed %d/%d", i + 1, len(valid_samples))
    
    logger.info("Done: %d samples, %d GT nodes", len(datasets), total_gt_matches)
    return datasets


def _select_eval_gt_nodes(extra_info: dict, args: Any) -> List[int]:
    """Select GT nodes for evaluation.

    Rationale: when training with `--gt_nodes_mode both`, we may still want to evaluate on the
    original func-level (or file-level) protocol without changing training targets.
    """

    if not isinstance(extra_info, dict):
        return []
    mode = str(getattr(args, "eval_gt_nodes_mode", "train") or "train").lower()
    if mode in ("", "train", "same"):
        return extra_info.get("gt_nodes", []) or []
    if mode == "func":
        return extra_info.get("gt_nodes_func", []) or extra_info.get("gt_nodes", []) or []
    if mode == "file":
        return extra_info.get("gt_nodes_file", []) or extra_info.get("gt_nodes", []) or []
    if mode == "both":
        return extra_info.get("gt_nodes_both", []) or extra_info.get("gt_nodes", []) or []
    return extra_info.get("gt_nodes", []) or []


def get_test_split_boundary(repo_name: str, available_issue_ids: List[int]) -> int:
    # Release-safe split boundary: simple 80/20 split by sorted issue_id.
    # This avoids reliance on any external parquet metadata or machine-specific paths.
    if not available_issue_ids:
        return 0
    sorted_ids = sorted(int(x) for x in available_issue_ids)
    idx = int(0.8 * len(sorted_ids))
    idx = min(max(idx, 0), len(sorted_ids) - 1)
    return int(sorted_ids[idx])


def save_filtered_issue_ids(repo_name: str, available_issue_ids: List[int], test_boundary: int,
                            output_dir: str = FILTERED_CACHE_DIR):
    
    os.makedirs(output_dir, exist_ok=True)
    test_ids = [i for i in available_issue_ids if i >= test_boundary]
    train_ids = [i for i in available_issue_ids if i < test_boundary]
    payload = {
        "repo": repo_name,
        "available_issue_ids": available_issue_ids,
        "test_boundary": test_boundary,
        "test_issue_ids": test_ids,
        "train_issue_ids": train_ids,
    }
    out_path = os.path.join(output_dir, f"{repo_name}_filtered.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    logger.info(
        "[FilteredDump] %s: wrote issue split metadata to %s (train=%d test=%d total=%d)",
        repo_name,
        out_path,
        len(train_ids),
        len(test_ids),
        len(available_issue_ids),
    )


def load_filtered_issue_ids(repo_name: str, filtered_issue_ids_dir: str) -> Tuple[set, set, Dict[str, Any]] | Tuple[None, None, None]:
    pkl_path = os.path.join(filtered_issue_ids_dir, f"{repo_name}_filtered.pkl")
    if not os.path.exists(pkl_path):
        return None, None, None
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    train_ids = set(int(x) for x in payload.get("train_issue_ids", []))
    test_ids = set(int(x) for x in payload.get("test_issue_ids", []))
    return train_ids, test_ids, payload


def _resolve_joint_test_repos(args) -> set[str] | None:
    """Resolve 86-train/9-test style eval repos.

    If provided, only repos in this set keep a test split; other repos contribute all issues to train.
    """
    if not args:
        return None
    repos = getattr(args, "joint_test_repos", None)
    if repos:
        return set(str(r) for r in repos)
    path = getattr(args, "joint_test_repos_file", "") or ""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    items = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        items.append(line)
    return set(items) if items else None


def prepare_multi_repo_training_data(multi_repo_data, num_samples=100, args=None):
    logger.info("[Joint] Preparing multi-repo training data: %d repos", len(multi_repo_data))
    
    repo_datasets = {}
    repo_embeddings = {}
    repo_graphs = {}
    combined_train_data = []
    combined_test_data = []
    
    joint_test_repos = _resolve_joint_test_repos(args)
    exclude_test_repos_from_train = bool(getattr(args, "joint_exclude_test_repos_from_train", False)) if args else False
    if exclude_test_repos_from_train and not joint_test_repos:
        raise ValueError("--joint_exclude_test_repos_from_train requires --joint_test_repos_file/--joint_test_repos")

    for repo_name, (rewriter_data, anchor_data, embedding_matrix, graph_data, node_contents) in multi_repo_data.items():
        logger.info("[Joint] Processing repo: %s", repo_name)

        graph_obj = graph_data
        if isinstance(graph_data, (str, os.PathLike)):
            graph_obj = _load_graph_from_path(graph_data)
        datasets = prepare_training_data_fast(rewriter_data, anchor_data, node_contents, graph_obj, num_samples, args=args)
        
        if not datasets:
            logger.warning("Repo %s has no valid samples; skipping", repo_name)
            continue
        available_issue_ids = [int(issue_data[0]) for issue_data in datasets]
        train_id_set = None
        test_id_set = None
        if args and getattr(args, "use_existing_filtered_issue_ids", False):
            train_id_set, test_id_set, _ = load_filtered_issue_ids(repo_name, args.filtered_issue_ids_dir)
            if train_id_set is not None:
                logger.info(
                    f"[FilteredLoad] {repo_name}: train={len(train_id_set)} test={len(test_id_set)} "
                    f"from {os.path.join(args.filtered_issue_ids_dir, f'{repo_name}_filtered.pkl')}"
                )
        if train_id_set is None:
            test_boundary = get_test_split_boundary(repo_name, available_issue_ids)
            train_id_set = set(i for i in available_issue_ids if i < test_boundary)
            test_id_set = set(i for i in available_issue_ids if i >= test_boundary)
            if args and getattr(args, "write_filtered_issue_ids", False):
                save_filtered_issue_ids(repo_name, available_issue_ids, test_boundary, output_dir=args.filtered_issue_ids_dir)

        # 0-shot: exclude all training issues from eval repos (but keep their test split for evaluation).
        if exclude_test_repos_from_train and joint_test_repos is not None and repo_name in joint_test_repos:
            train_id_set = set()
            # keep test_id_set as-is

        # 86-train/9-test: only keep test split for selected repos; others become train-only.
        if joint_test_repos is not None and repo_name not in joint_test_repos:
            train_id_set = set(available_issue_ids)
            test_id_set = set()
        
        datasets.sort(key=lambda x: int(x[0]))
        
        repo_train_data = []
        repo_test_data = []
        
        for issue_data in datasets:
            issue_id = int(issue_data[0])
       
            enhanced_issue_data = list(issue_data) + [repo_name]  
            
            if issue_id in train_id_set:
                repo_train_data.append(enhanced_issue_data)
            elif issue_id in test_id_set:
                repo_test_data.append(enhanced_issue_data)
            else:
                continue
        
        logger.info("Repo %s - Train issues: %d, Test issues: %d", repo_name, len(repo_train_data), len(repo_test_data))
        
     
        repo_datasets[repo_name] = {
            'train': repo_train_data,
            'test': repo_test_data
        }
        repo_embeddings[repo_name] = embedding_matrix
        if args and getattr(args, "lazy_graphs", False):
            repo_graphs[repo_name] = graph_data
        else:
            repo_graphs[repo_name] = graph_obj
        
        combined_train_data.extend(repo_train_data)
        combined_test_data.extend(repo_test_data)
        if graph_obj is not graph_data and isinstance(graph_data, (str, os.PathLike)):
            del graph_obj
    
    logger.info("[Joint] Data prepared.")
    logger.info("  Total train issues: %d", len(combined_train_data))
    logger.info("  Total test issues: %d", len(combined_test_data))
    
    random.shuffle(combined_train_data)
    
    return {
        'combined_train_data': combined_train_data,
        'combined_test_data': combined_test_data,
        'repo_datasets': repo_datasets,
        'repo_embeddings': repo_embeddings,
        'repo_graphs': repo_graphs
    }


def prepare_multi_repo_training_data_stream(args, num_samples=100):
    logger.info("[Joint][Stream] Preparing training data by streaming repos (count=%d)", len(args.repos))

    repo_datasets = {}
    repo_embeddings = {}
    repo_graphs = {}
    combined_train_data = []
    combined_test_data = []

    joint_test_repos = _resolve_joint_test_repos(args)
    exclude_test_repos_from_train = bool(getattr(args, "joint_exclude_test_repos_from_train", False))
    if exclude_test_repos_from_train and not joint_test_repos:
        raise ValueError("--joint_exclude_test_repos_from_train requires --joint_test_repos_file/--joint_test_repos")

    repos_to_process = list(args.repos)
    # Eval-only: only load eval repos to speed up re-evaluation of old checkpoints.
    if bool(getattr(args, "eval_only", False)) and joint_test_repos:
        repos_to_process = sorted(list(joint_test_repos))
        logger.info("[EvalOnly] Only loading joint_test_repos for evaluation: %s", repos_to_process)

    for repo_name in progress(repos_to_process, "Loading datasets", unit="repos", repo_of=str):
        logger.info("[Joint][Stream] Processing repo: %s", repo_name)
        rewriter_data, anchor_data, embedding_matrix, graph_data, node_contents = load_single_repo_data(
            args,
            repo_name,
            inference_mode=False,
            lazy_embeddings=getattr(args, "lazy_embeddings", False),
            lazy_graphs=getattr(args, "lazy_graphs", False),
        )
        graph_obj = graph_data
        if isinstance(graph_data, (str, os.PathLike)):
            graph_obj = _load_graph_from_path(graph_data)

        datasets = prepare_training_data_fast(rewriter_data, anchor_data, node_contents, graph_obj, num_samples, args=args)
        if not datasets:
            logger.warning("Repo %s has no valid samples; skipping", repo_name)
            del rewriter_data, anchor_data, node_contents
            if graph_obj is not graph_data:
                del graph_obj
            gc.collect()
            continue

        available_issue_ids = [int(issue_data[0]) for issue_data in datasets]
        train_id_set = None
        test_id_set = None
        if getattr(args, "use_existing_filtered_issue_ids", False):
            train_id_set, test_id_set, _ = load_filtered_issue_ids(repo_name, args.filtered_issue_ids_dir)
            if train_id_set is not None:
                logger.info(
                    f"[FilteredLoad] {repo_name}: train={len(train_id_set)} test={len(test_id_set)} "
                    f"from {os.path.join(args.filtered_issue_ids_dir, f'{repo_name}_filtered.pkl')}"
                )
        if train_id_set is None:
            test_boundary = get_test_split_boundary(repo_name, available_issue_ids)
            train_id_set = set(i for i in available_issue_ids if i < test_boundary)
            test_id_set = set(i for i in available_issue_ids if i >= test_boundary)
            if getattr(args, "write_filtered_issue_ids", False):
                save_filtered_issue_ids(repo_name, available_issue_ids, test_boundary, output_dir=args.filtered_issue_ids_dir)

        # 0-shot: exclude all training issues from eval repos (but keep their test split for evaluation).
        if exclude_test_repos_from_train and joint_test_repos is not None and repo_name in joint_test_repos:
            train_id_set = set()
            # keep test_id_set as-is

        # 86-train/9-test: only keep test split for selected repos; others become train-only.
        if joint_test_repos is not None and repo_name not in joint_test_repos:
            train_id_set = set(available_issue_ids)
            test_id_set = set()

        datasets.sort(key=lambda x: int(x[0]))

        repo_train_data = []
        repo_test_data = []

        for issue_data in datasets:
            issue_id = int(issue_data[0])
            enhanced_issue_data = list(issue_data) + [repo_name]
            if issue_id in train_id_set:
                repo_train_data.append(enhanced_issue_data)
            elif issue_id in test_id_set:
                repo_test_data.append(enhanced_issue_data)
            else:
                continue

        logger.info("Repo %s - Train issues: %d, Test issues: %d", repo_name, len(repo_train_data), len(repo_test_data))

        repo_datasets[repo_name] = {
            'train': repo_train_data,
            'test': repo_test_data
        }
        repo_embeddings[repo_name] = embedding_matrix
        if getattr(args, "lazy_graphs", False):
            repo_graphs[repo_name] = graph_data
        else:
            repo_graphs[repo_name] = graph_obj

        combined_train_data.extend(repo_train_data)
        combined_test_data.extend(repo_test_data)

        del rewriter_data, anchor_data, node_contents
        if graph_obj is not graph_data:
            del graph_obj
        gc.collect()

    logger.info("[Joint][Stream] Data prepared.")
    logger.info("  Total train issues: %d", len(combined_train_data))
    logger.info("  Total test issues: %d", len(combined_test_data))
    random.shuffle(combined_train_data)

    return {
        'combined_train_data': combined_train_data,
        'combined_test_data': combined_test_data,
        'repo_datasets': repo_datasets,
        'repo_embeddings': repo_embeddings,
        'repo_graphs': repo_graphs
    }


def prepare_training_data(rewriter_data, anchor_data, node_contents, graph_data, num_samples=100, args=None):
    return prepare_training_data_fast(rewriter_data, anchor_data, node_contents, graph_data, num_samples, args=args)
