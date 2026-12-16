from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import random
import re
import traceback
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.utils import subgraph
from tqdm import tqdm

from QAGNN import QueryAwareGNN
from bugloc_data import _select_eval_gt_nodes
from bugloc_radius import radius_neighborhoods
from bugloc_query import (
    DEFAULT_QWEN_EMB_MODEL_PATH,
    QueryEmbeddingGenerator,
    TemporalCandidateCache,
    format_tensor_stats,
    ranking_loss,
)
from bugloc_subgraph import (
    _ablate_drop_edge_types,
    _ablate_wo_edge_type,
    _append_temporal_virtual_edges,
    _apply_temporal_edge_bins,
    _build_sub_gt_labels,
    _compute_temporal_candidates_edge_gate,
    _compute_temporal_edge_decay_weights,
    _compute_temporal_edge_time_features,
    _compute_temporal_neighbor_count_features,
    _compute_temporal_node_time_features,
    _maybe_pin_graph_tensors_to_device,
    create_inferer_filtered_subgraph,
    create_nhop_subgraph_fast,
    create_query_enhanced_features,
)


logger = logging.getLogger(__name__)

class EvaluationResultManager:    
    def __init__(self, repo_name: str, cache_dir: str = "./evaluation_cache", graph_data=None, inference_mode: bool = False, 
                 joint_training: bool = False, all_repo_names: List[str] = None):
        self.repo_name = repo_name
        self.cache_dir = cache_dir
        self.graph_data = graph_data
        self.inference_mode = inference_mode
        self.joint_training = joint_training
        self.all_repo_names = all_repo_names or [repo_name]
        os.makedirs(cache_dir, exist_ok=True)
 
        suffix = "_inference" if inference_mode else ""
        if joint_training:
            combined_repo_key = "_".join(sorted(self.all_repo_names))
            combined_repo_hash = hashlib.sha1(combined_repo_key.encode("utf-8")).hexdigest()[:10]
            suffix += f"_joint{len(self.all_repo_names)}_{combined_repo_hash}"
        
        if len(repo_name) > 10:
            repo_name = repo_name[:10]  
        self.current_cache_file_train = os.path.join(cache_dir, f"{repo_name}_current_eval_cache_train{suffix}.json")
        self.current_cache_file_test = os.path.join(cache_dir, f"{repo_name}_current_eval_cache_test{suffix}.json")  
        self.best_results_file = os.path.join(cache_dir, f"{repo_name}_best_results{suffix}.json")
        self.best_top10_score = 0.0
        self.node_id_to_info = {}
        self._build_node_mapping()
        self._load_best_results()
        mode_desc = "joint" if joint_training else "single-repo"
        logger.info(
            "Result manager initialized (mode=%s repo=%s best_top10=%.4f)",
            mode_desc,
            repo_name,
            self.best_top10_score,
        )
    
    def _build_node_mapping(self):
        logger.info("Skipping node-id-to-info mapping (disabled)")
        self.node_id_to_info = {}
        return
 
    
    def _convert_node_ids_to_info(self, node_ids: List[int]) -> List[Dict]:
        result = []
        missing_nodes = []
        
        for node_id in node_ids:
            node_info = self.node_id_to_info.get(node_id)
            if node_info:
                result.append({
                    "id": node_id,
                    "path": node_info["path"],
                    "name": node_info["name"],
                    "type": node_info["type"],
                    "repo_name": node_info.get("repo_name", "unknown")  
                })
            else:
                missing_nodes.append(node_id)
                result.append({
                    "id": node_id,
                    "path": f"unknown_path_for_id_{node_id}",
                    "name": f"unknown_name_for_id_{node_id}",
                    "type": -1,
                    "repo_name": "unknown"
                })
        
        return result
    
    def _load_best_results(self):
        return 
    
    def cache_evaluation_results(self, 
                               test_data: List,
                               predictions: Dict[str, List[int]], 
                               data_type: str = "test",
                               epoch: int = 0,
                               issue_idx: int = 0):
        current_results = {
            'timestamp': datetime.now().isoformat(),
            'epoch': epoch,
            'issue_idx': issue_idx,
            'data_type': data_type,
            'repo_name': self.repo_name,
            'results': {}
        }

        for i, issue_data in enumerate(test_data):
            if len(issue_data) == 6:
                
                issue_idx_str, queries, anchor_labels, gt_labels, extra_info, repo_name = issue_data
            elif len(issue_data) >= 5:
                
                issue_idx_str, queries, anchor_labels, gt_labels, extra_info = issue_data
                repo_name = self.repo_name  
            else:
                
                issue_idx_str, queries, anchor_labels, gt_labels = issue_data
                extra_info = None
                repo_name = self.repo_name

            issue_result = {
                'issue_idx': issue_idx_str,
                'queries': queries,
                'data_type': data_type,
                'repo_name': repo_name  
            }
            
            if extra_info:
                gt_nodes_from_labels = extra_info.get('gt_nodes', []) if isinstance(extra_info, dict) else []
                
                issue_result.update({
                    'issue_time': extra_info.get('issue_time', -1),
                    'extractor_anchor_nodes': self._convert_node_ids_to_info(extra_info.get('extractor_nodes', [])),
                    'inferer_anchor_nodes': self._convert_node_ids_to_info(extra_info.get('inferer_nodes', [])),
                    'tarfiles_ids': self._convert_node_ids_to_info(gt_nodes_from_labels)  
                })
            else:
                gt_nodes_from_labels = []
                issue_result.update({
                    'issue_time': -1,
                    'extractor_anchor_nodes': [],
                    'inferer_anchor_nodes': [],
                    'tarfiles_ids': self._convert_node_ids_to_info(gt_nodes_from_labels)
                })
            
            pred_key = str(issue_idx_str)
            if pred_key in predictions:
                issue_result.update({
                    'predicted_top10': self._convert_node_ids_to_info(predictions[pred_key].get('top10', [])),
                    'predicted_top20': self._convert_node_ids_to_info(predictions[pred_key].get('top20', []))
                })
            else:
                issue_result.update({
                    'predicted_top10': [],
                    'predicted_top20': []
                })
            
            current_results['results'][str(issue_idx_str)] = issue_result
        

        cache_file = self.current_cache_file_train if data_type == "train" else self.current_cache_file_test
        # with open(cache_file, 'w', encoding='utf-8') as f:
        #     json.dump(current_results, f, indent=2, ensure_ascii=False)
        
        logger.debug("Cached %s evaluation results: %d issues", data_type, len(current_results["results"]))
    
    def update_best_results_if_better(self, current_top10_score: float, test_metrics: Dict[str, float]):

        if current_top10_score > self.best_top10_score:
            logger.info("New best found: Top10 %.4f -> %.4f", self.best_top10_score, current_top10_score)

            self.best_top10_score = current_top10_score
            all_cached_results = self._get_all_cached_results()
            
            if all_cached_results:
                best_results = {
                    'best_top10_score': current_top10_score,
                    'timestamp': datetime.now().isoformat(),
                    'epoch': all_cached_results.get('epoch', 0),
                    'issue_idx': all_cached_results.get('issue_idx', 0),
                    'repo_name': self.repo_name,
                    'test_metrics': test_metrics,
                    'results': all_cached_results.get('results', {})
                }
                
                with open(self.best_results_file, 'w', encoding='utf-8') as f:
                    json.dump(best_results, f, indent=2, ensure_ascii=False)
                
                logger.info("Saved best results to: %s", self.best_results_file)
                return True
            else:
                logger.warning("No cached results found; cannot save best results")
                return False
        else:
            logger.debug("Current score did not beat best: %.4f <= %.4f", current_top10_score, self.best_top10_score)
            return False
    
    def _get_all_cached_results(self) -> Dict:
        all_results = {}
        train_cache_file = self.current_cache_file_train
        test_cache_file = self.current_cache_file_test
        if os.path.exists(test_cache_file):
            with open(test_cache_file, 'r', encoding='utf-8') as f:
                test_cache = json.load(f)
                all_results = {
                    'epoch': test_cache.get('epoch', 0),
                    'issue_idx': test_cache.get('issue_idx', 0),
                    'results': {}
                }

        if os.path.exists(test_cache_file):
            with open(test_cache_file, 'r', encoding='utf-8') as f:
                test_cache = json.load(f)
                for issue_id, result in test_cache.get('results', {}).items():
                    all_results['results'][issue_id] = result
        
        if os.path.exists(train_cache_file):
            with open(train_cache_file, 'r', encoding='utf-8') as f:
                train_cache = json.load(f)
                for issue_id, result in train_cache.get('results', {}).items():
                    all_results['results'][issue_id] = result
        
        return all_results
    
    def get_best_results(self) -> Dict:
        if os.path.exists(self.best_results_file):
            with open(self.best_results_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return {}
    
    def cleanup_cache(self):
        cache_files = [self.current_cache_file_train, self.current_cache_file_test]
        for cache_file in cache_files:
            if os.path.exists(cache_file):
                os.remove(cache_file)
                logger.info("Removed temporary cache file: %s", cache_file)



class QueryAwareTrainer:
    def __init__(self, model, device, args, query_cache_file="query_embeddings_cache.pkl", graph_data=None):
        self.model = model.to(device)
        self.device = device
        self.args = args
        self.num_hops = args.num_hops  
        self.inferer_num_hops = args.inferer_num_hops

        if not args.inference:
            self.optimizer = self._init_optimizer(model, args)
            self.criterion = self._init_criterion(args)
            self.scheduler = self._init_scheduler(self.optimizer, args)
            self.grad_accumulation_steps = args.grad_accumulation_steps
            self.grad_accumulation_counter = 0
        else:
            self.optimizer = None
            self.criterion = None
            self.scheduler = None
            self.grad_accumulation_steps = 1
            self.grad_accumulation_counter = 0

        cache_dir = getattr(args, "query_cache_dir", None)
        if isinstance(cache_dir, str) and cache_dir.strip().lower() in {"", "none"}:
            cache_dir = None
        target_level = getattr(args, "query_cache_target_level", None)
        if isinstance(target_level, str) and target_level.strip().lower() in {"", "none"}:
            target_level = None

        self.query_generator = QueryEmbeddingGenerator(
            cache_file=query_cache_file,
            model_path=getattr(args, "qwen_model_path", DEFAULT_QWEN_EMB_MODEL_PATH),
            tensor_parallel_size=int(getattr(args, "qwen_tensor_parallel_size", 1)),
            use_cache_only=bool(getattr(args, "query_cache_only", True)),
            cache_dir=cache_dir,
            target_level=target_level,
            strict_cache=bool(getattr(args, "query_cache_strict", False)),
        )
        repo_name = args.repo if not args.joint_training else "joint_training"
        all_repos = args.repos if args.joint_training else [args.repo]
        
        self.result_manager = EvaluationResultManager(
            repo_name=repo_name,
            cache_dir=getattr(args, 'evaluation_cache_dir', './evaluation_cache'),
            graph_data=graph_data,
            inference_mode=args.inference,
            joint_training=args.joint_training,
            all_repo_names=all_repos
        )

        self._pos0_skips_total = 0
        self._pos0_skips_logged = 0
        self._pos0_log_first_n = int(getattr(args, "pos0_log_first_n", 50) or 0)
        self._pos0_log_every = int(getattr(args, "pos0_log_every", 500) or 0)

        self.temporal_candidate_cache: TemporalCandidateCache | None = None
        temporal_dir = str(getattr(args, "temporal_candidates_dir", "") or "").strip()
        if temporal_dir:
            self.temporal_candidate_cache = TemporalCandidateCache(
                temporal_dir,
                max_items=int(getattr(args, "temporal_candidates_cache_max_items", 16) or 16),
            )

    def _get_temporal_candidates_for_issue(
        self, repo_name: str, issue_id: int
    ) -> Optional[Tuple[List[int], List[float]]]:
        if self.temporal_candidate_cache is None:
            return None
        topn = int(getattr(self.args, "temporal_candidates_add_topn", 0) or 0)
        if topn <= 0:
            return None
        rec = self.temporal_candidate_cache.get(repo_name, int(issue_id))
        if not rec:
            return None
        cand_ids, cand_scores = rec
        if not cand_ids:
            return None
        k = min(int(topn), len(cand_ids), len(cand_scores))
        return cand_ids[:k], cand_scores[:k]

    def _transform_temporal_candidate_scores(self, repo_name: str, scores: torch.Tensor) -> torch.Tensor:
        mode = str(getattr(self.args, "temporal_candidates_score_transform", "auto") or "auto").lower()
        if mode == "auto":
            tm = None
            if self.temporal_candidate_cache is not None:
                tm = self.temporal_candidate_cache.get_temporal_model(repo_name)
            tm_l = str(tm or "").lower()
            # Treat "IC-CRAFT" (and any other variants containing "craft") as CRAFT, so
            # auto-transform remains consistent with past runs.
            mode = "sigmoid" if ("craft" in tm_l) else "none"
        if mode == "sigmoid":
            return scores.sigmoid()
        if mode == "tanh":
            return scores.tanh()
        if mode == "none":
            return scores
        raise ValueError(f"Unsupported temporal_candidates_score_transform={mode}")

    def _build_temporal_candidate_score_feature(
        self,
        *,
        repo_name: str,
        selected_nodes: torch.Tensor,
        cand_ids: List[int],
        cand_scores: List[float],
    ) -> Optional[torch.Tensor]:
        # Important: when training on many repos, some repos/issues may not have dumped temporal
        # candidates available in `--temporal_candidates_dir`. If `--temporal_candidates_score_feature`
        # is enabled, we must still return a zero feature column so the input feature dimension
        # remains consistent with `--input_dim` (and matches the best-run configuration).
        if (not cand_ids) or (not cand_scores):
            if bool(getattr(self.args, "temporal_candidates_score_feature", False)):
                return torch.zeros(
                    (int(selected_nodes.numel()), 1),
                    device=selected_nodes.device,
                    dtype=torch.float32,
                )
            return None
        k = min(len(cand_ids), len(cand_scores))
        ids = torch.tensor(cand_ids[:k], device=selected_nodes.device, dtype=torch.long)
        scores = torch.tensor(cand_scores[:k], device=selected_nodes.device, dtype=torch.float32)
        scores = self._transform_temporal_candidate_scores(repo_name, scores)
        feat = torch.zeros((int(selected_nodes.numel()), 1), device=selected_nodes.device, dtype=torch.float32)
        pos = torch.searchsorted(selected_nodes, ids)
        in_range = pos < selected_nodes.numel()
        if in_range.any():
            pos2 = pos[in_range]
            ids2 = ids[in_range]
            scores2 = scores[in_range]
            eq = selected_nodes[pos2] == ids2
            if eq.any():
                feat[pos2[eq], 0] = scores2[eq]
        return feat

    def reset_epoch_counters(self) -> None:
        self._pos0_skips_total = 0
        self._pos0_skips_logged = 0

    def _maybe_log_pos0_skip(self, issue_idx: Any, repo_name: str) -> None:
        self._pos0_skips_total += 1
        if self._pos0_log_first_n > 0 and self._pos0_skips_logged < self._pos0_log_first_n:
            self._pos0_skips_logged += 1
            logger.info("Issue %s repo %s: positive labels = 0; skipping training instance", issue_idx, repo_name)
            return
        if self._pos0_log_every > 0 and (self._pos0_skips_total % self._pos0_log_every) == 0:
            logger.info(
                "Issue %s repo %s: positive labels = 0; skipping training instance (pos0_skips=%d)",
                issue_idx,
                repo_name,
                self._pos0_skips_total,
            )
            return
    
    def _init_optimizer(self, model, args):
        if args.optimizer.lower() == 'adam':
            return torch.optim.Adam(model.parameters(), lr=args.learning_rate, 
                                  weight_decay=args.weight_decay)
        elif args.optimizer.lower() == 'adamw':
            return torch.optim.AdamW(model.parameters(), lr=args.learning_rate, 
                                   weight_decay=args.weight_decay)
        elif args.optimizer.lower() == 'sgd':
            return torch.optim.SGD(model.parameters(), lr=args.learning_rate, 
                                 weight_decay=args.weight_decay, momentum=0.9)
        else:
            raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    
    def _init_criterion(self, args):
        if args.loss_type == 'bce_with_logits':
            pos_weight = torch.tensor([args.pos_weight], device=self.device)
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        elif args.loss_type == 'weighted_bce':
            return nn.BCEWithLogitsLoss()
        elif args.loss_type == 'focal':
            return self._focal_loss
        elif args.loss_type == 'rank':
            return ranking_loss
        else:
            raise ValueError(f"Unsupported loss type: {args.loss_type}")
    
    def _focal_loss(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        # pt = torch.exp(-bce_loss)
        # self.args.focal_alpha * (1-pt)**self.args.focal_gamma * 
        focal_loss = bce_loss
        return focal_loss.mean()
    
    def _init_scheduler(self, optimizer, args):
        if args.scheduler == 'plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=args.scheduler_factor, 
                patience=args.scheduler_patience)
        elif args.scheduler == 'step':
            return torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=args.scheduler_patience, 
                gamma=args.scheduler_factor)
        elif args.scheduler == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs)
        elif args.scheduler == 'none':
            return None
        else:
            raise ValueError(f"Unsupported scheduler: {args.scheduler}")
    
    def _anchor_neighborhoods(self, extractor, inferer, graph, num_nodes, max_size):
        allowed = getattr(self.args, "inferer_allowed_node_types", None)
        if getattr(self.args, "controlled_radius", False):
            if self.num_hops != self.inferer_num_hops:
                raise ValueError("E9 requires the same radius for both anchor groups.")
            return radius_neighborhoods(extractor, inferer, graph.edge_index, graph.type,
                                        num_nodes, self.num_hops, max_size, allowed)
        ext = create_nhop_subgraph_fast(
            extractor, graph.edge_index, num_nodes, num_hops=self.num_hops,
            max_size=max_size, graph_data=graph)
        inf = create_inferer_filtered_subgraph(
            inferer, graph.edge_index, graph.type, num_nodes, num_hops=self.inferer_num_hops,
            max_size=max_size, allowed_node_types=allowed, graph_data=graph)
        return ext, inf, torch.unique(torch.concat((inf, ext)))

    def train_on_issue(self, issue_data, code_embeddings=None, edge_index=None, graph_data=None, max_subgraph_size=60000):
        self.model.train()
        if len(issue_data) == 6:  # multi-repo format
            issue_idx, queries, anchor_labels, gt_labels, extra_info, repo_name = issue_data
            
            if True: #repo_name in self.repo_embeddings and repo_name in self.repo_graphs:
                #code_embeddings = self.repo_embeddings[repo_name]
                current_graph_data = graph_data
                edge_index = edge_index
            else:
                logger.warning("Repo data not found for %s; falling back to provided tensors", repo_name)
                if code_embeddings is None or edge_index is None:
                    raise ValueError(f"Repo data not found for {repo_name} and no default tensors were provided")
        elif len(issue_data) == 5:  # single-repo format
            issue_idx, queries, anchor_labels, gt_labels, extra_info = issue_data
            repo_name = self.args.repo

            if code_embeddings is None or edge_index is None:
                raise ValueError("Single-repo mode requires code_embeddings and edge_index")
            current_graph_data = graph_data  
        else:
            raise ValueError(f"Unsupported issue_data format (len={len(issue_data)})")

        logger.debug("Training issue %s (repo=%s)", issue_idx, repo_name)
        
        #try:
        if True:
            # logger.info(f"memory {torch.cuda.max_memory_allocated()/1024**3}")
            gt_nodes = extra_info.get('gt_nodes', []) if isinstance(extra_info, dict) else []
            if not gt_nodes:
                self._maybe_log_pos0_skip(issue_idx, repo_name)
                return None

            current_graph_data = _maybe_pin_graph_tensors_to_device(current_graph_data, self.device, repo_name)
            edge_index = current_graph_data.edge_index
            graph_dev = edge_index.device

            extractor_nodes = torch.tensor(extra_info['extractor_nodes'], device=graph_dev, dtype=torch.long)
            num_nodes = (
                code_embeddings.get_shape()[0]
                if hasattr(code_embeddings, "get_shape")
                else int(code_embeddings.shape[0])
            )
            inferer_nodes = torch.tensor(extra_info['inferer_nodes'], device=graph_dev, dtype=torch.long)
            _, _, all_selected_nodes = self._anchor_neighborhoods(
                extractor_nodes, inferer_nodes, current_graph_data, num_nodes, max_subgraph_size)

            temporal_cand_ids: List[int] = []
            temporal_cand_scores: List[float] = []
            cand_t = torch.empty((0,), device=all_selected_nodes.device, dtype=torch.long)
            temporal_rec = self._get_temporal_candidates_for_issue(repo_name, int(issue_idx))
            if temporal_rec is not None:
                temporal_cand_ids, temporal_cand_scores = temporal_rec
                cand_t = torch.tensor(temporal_cand_ids, device=all_selected_nodes.device, dtype=torch.long)
                cand_t = cand_t[(cand_t >= 0) & (cand_t < num_nodes)]
                # Score-guided expansion: expand around top candidate seeds to pull in their neighborhoods
                # (can improve GT coverage without globally increasing num_hops).
                expand_hops = int(getattr(self.args, "temporal_candidates_expand_hops", 0) or 0)
                expand_topk = int(getattr(self.args, "temporal_candidates_expand_topk", 0) or 0)
                if cand_t.numel() > 0 and expand_hops > 0 and expand_topk > 0:
                    seed = cand_t[: min(int(expand_topk), int(cand_t.numel()))]
                    exp_max = int(getattr(self.args, "temporal_candidates_expand_max_size", 20000) or 20000)
                    expanded = create_nhop_subgraph_fast(
                        seed,
                        edge_index,
                        num_nodes,
                        num_hops=int(expand_hops),
                        max_size=int(exp_max),
                        graph_data=current_graph_data,
                    )
                    if expanded.numel() > 0:
                        all_selected_nodes = torch.unique(torch.concat((all_selected_nodes, expanded)))

                # Classic injection: directly union candidate nodes into the subgraph selection.
                # For "virtual edges" mode, we will append candidate nodes later as isolated nodes (without
                # bringing in their original neighborhoods), so we skip direct injection here.
                if (
                    cand_t.numel() > 0
                    and (not bool(getattr(self.args, "temporal_candidates_virtual_edges", False)))
                    and (not bool(getattr(self.args, "temporal_candidates_no_inject", False)))
                ):
                    all_selected_nodes = torch.unique(torch.concat((all_selected_nodes, cand_t)))

            selected_nodes = all_selected_nodes
            issue_time = extra_info.get("issue_time") if isinstance(extra_info, dict) else None
            if getattr(self.args, "temporal_filter_nodes", False):
                if issue_time is not None and hasattr(current_graph_data, "starttimestamp") and hasattr(current_graph_data, "endtimestamp"):
                    issue_time_t = torch.tensor(int(issue_time), device=current_graph_data.starttimestamp.device)
                    alive = (current_graph_data.starttimestamp <= issue_time_t) & (issue_time_t <= current_graph_data.endtimestamp)
                    selected_nodes = selected_nodes[alive[selected_nodes]]

            # Base subgraph nodes (from extractor/inferer neighborhoods + optional expansion).
            base_selected_nodes_graph = selected_nodes

            # Virtual edges mode: append candidate nodes as *isolated nodes* (no original edges),
            # then connect them to anchors via query-conditioned virtual edges later.
            selected_nodes_graph = base_selected_nodes_graph
            if bool(getattr(self.args, "temporal_candidates_virtual_edges", False)) and cand_t.numel() > 0:
                # Limit by temporal_candidates_add_topn (same knob as injection).
                add_topn = int(getattr(self.args, "temporal_candidates_add_topn", 200) or 200)
                cand_add = cand_t[: min(int(add_topn), int(cand_t.numel()))] if add_topn > 0 else cand_t
                # Only append candidates not already in base.
                extra = cand_add[~torch.isin(cand_add, base_selected_nodes_graph)]
                if extra.numel() > 0:
                    selected_nodes_graph = torch.cat((base_selected_nodes_graph, extra), dim=0)

            selected_nodes = selected_nodes_graph.to(self.device)
            temporal_candidate_feat = self._build_temporal_candidate_score_feature(
                repo_name=repo_name,
                selected_nodes=selected_nodes,
                cand_ids=temporal_cand_ids,
                cand_scores=temporal_cand_scores,
            )
            sub_gt_labels = _build_sub_gt_labels(selected_nodes, gt_nodes, self.device)
            if torch.isnan(sub_gt_labels).any() or torch.isinf(sub_gt_labels).any():
                logger.warning(
                    f"Issue {issue_idx} repo {repo_name}: sub_gt_labels has non-finite values -> "
                    f"{format_tensor_stats('sub_gt_labels', sub_gt_labels, include_samples=True)}"
                )
            pos_count = int((sub_gt_labels > 0.5).sum().item())
            if pos_count == 0:
                self._maybe_log_pos0_skip(issue_idx, repo_name)
                return None
            if pos_count == sub_gt_labels.numel() and self.args.loss_type == "rank":
                # A small neighborhood can contain positives but no pair to rank.
                return None

            query_embeddings = self.query_generator.get_embeddings(queries, repo_name=repo_name)
            # logger.info(f"after vllm memory {torch.cuda.max_memory_allocated()/1024**3}")
            if torch.isnan(query_embeddings).any() or torch.isinf(query_embeddings).any():
                logger.warning(
                    f"Issue {issue_idx} repo {repo_name}: query_embeddings has non-finite values -> "
                    f"{format_tensor_stats('query_embeddings', query_embeddings, include_samples=True)}"
                )

            subset_cpu = selected_nodes.detach().cpu()
            sub_node_embeddings = code_embeddings[subset_cpu].to(self.device, dtype=torch.float32, non_blocking=True)
            if torch.isnan(sub_node_embeddings).any() or torch.isinf(sub_node_embeddings).any():
                logger.warning(
                    f"Issue {issue_idx} repo {repo_name}: sub_node_embeddings has non-finite values -> "
                    f"{format_tensor_stats('sub_node_embeddings', sub_node_embeddings, include_samples=True)}"
                )
                sub_node_embeddings = torch.nan_to_num(sub_node_embeddings, nan=0.0, posinf=0.0, neginf=0.0)
            
            enhanced_features = create_query_enhanced_features(
                sub_node_embeddings, query_embeddings
            )
            if bool(getattr(self.args, "ablate_wo_sim", False)):
                enhanced_features = torch.zeros_like(enhanced_features)
            if torch.isnan(enhanced_features).any() or torch.isinf(enhanced_features).any():
                logger.warning(
                    f"Issue {issue_idx} repo {repo_name}: enhanced_features has non-finite values -> "
                    f"{format_tensor_stats('enhanced_features', enhanced_features, include_samples=True)}"
                )
            
            #print(f"selected_nodes.device: {selected_nodes.device}, extractor_nodes.device: {extractor_nodes.device}, inferer_nodes.device: {inferer_nodes.device}")
            extractor_nodes = extractor_nodes.to(self.device)
            inferer_nodes = inferer_nodes.to(self.device)
            sub_anchor_labels = torch.logical_or(torch.isin(selected_nodes, extractor_nodes), torch.isin(selected_nodes, inferer_nodes))
            
            # Concatenate the (extractor/inferer/candidate) anchor indicator as an extra feature column.
            # enhanced_features: [num_nodes, num_queries]
            # sub_anchor_labels: [num_nodes, 1] 
            anchor_features = sub_anchor_labels.unsqueeze(-1).float()  # [num_nodes, 1]
            if bool(getattr(self.args, "ablate_wo_anchor", False)):
                anchor_features = torch.zeros_like(anchor_features)
            elif temporal_candidate_feat is not None and bool(getattr(self.args, "temporal_candidates_score_into_anchor", True)):
                anchor_features = torch.maximum(anchor_features, temporal_candidate_feat.to(anchor_features.device))
            if enhanced_features.shape[1] != 5:
                target_num_queries = 5
                current_num_queries = enhanced_features.shape[1]
                
                if current_num_queries < target_num_queries:
                    padding_size = target_num_queries - current_num_queries
                    padding = torch.zeros(enhanced_features.shape[0], padding_size, 
                                        dtype=enhanced_features.dtype, 
                                        device=enhanced_features.device)
                    enhanced_features = torch.cat([enhanced_features, padding], dim=1)
                    logger.debug(f"Enhanced features padded from [{enhanced_features.shape[0]}, {current_num_queries}] to [{enhanced_features.shape[0]}, {target_num_queries}]")
                elif current_num_queries > target_num_queries:
                    
                    enhanced_features = enhanced_features[:, :target_num_queries]
                    logger.debug(f"Enhanced features truncated from [{enhanced_features.shape[0]}, {current_num_queries}] to [{enhanced_features.shape[0]}, {target_num_queries}]")
            enhanced_features_with_anchor = torch.cat([enhanced_features, anchor_features], dim=1)  # [num_nodes, num_queries+1]
            if temporal_candidate_feat is not None and bool(getattr(self.args, "temporal_candidates_score_feature", False)):
                enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, temporal_candidate_feat.to(self.device)], dim=1)
            if getattr(self.args, "temporal_node_features", "none") != "none":
                if getattr(self.args, "temporal_node_features", "none") == "temporal_features":
                    if not hasattr(current_graph_data, "temporal_features"):
                        raise ValueError("temporal_node_features=temporal_features but graph_data.temporal_features is missing")
                    tf = current_graph_data.temporal_features[
                        selected_nodes.to(current_graph_data.temporal_features.device)
                    ].to(self.device).float()
                    enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, tf], dim=1)
                else:
                    raise ValueError(f"Unsupported temporal_node_features={getattr(self.args,'temporal_node_features',None)}")
            # Build subgraph on the graph's native device (CPU or pinned CUDA), then move only the
            # extracted subgraph tensors to the model device.
            selected_nodes_graph_for_edges = (
                base_selected_nodes_graph if bool(getattr(self.args, "temporal_candidates_virtual_edges", False)) else selected_nodes_graph
            )
            sub_edge_index, sub_edge_attr = subgraph(
                selected_nodes_graph_for_edges,
                edge_index,
                current_graph_data.edge_attr,
                relabel_nodes=True,
                num_nodes=num_nodes,
            )
            sub_edge_index, sub_edge_attr, _ = _ablate_drop_edge_types(
                sub_edge_index, sub_edge_attr, None, args=self.args
            )
            sub_edge_index, sub_edge_attr = _apply_temporal_edge_bins(
                selected_nodes_graph_for_edges, sub_edge_index, sub_edge_attr, current_graph_data, issue_time, self.args
            )
            
            sub_edge_weight = _compute_temporal_edge_decay_weights(
                selected_nodes_graph_for_edges, sub_edge_index, current_graph_data, issue_time, self.args
            )
            sub_edge_index = sub_edge_index.to(self.device)
            sub_edge_attr = sub_edge_attr.to(self.device)
            if sub_edge_weight is not None:
                sub_edge_weight = sub_edge_weight.to(self.device)

            # Optional: append query-conditioned virtual edges (anchors <-> temporal candidates).
            if bool(getattr(self.args, "temporal_candidates_virtual_edges", False)):
                sub_edge_index, sub_edge_attr, sub_edge_weight = _append_temporal_virtual_edges(
                    base_selected_nodes_graph=base_selected_nodes_graph.to(sub_edge_index.device),
                    selected_nodes_graph=selected_nodes_graph.to(sub_edge_index.device),
                    sub_edge_index=sub_edge_index,
                    sub_edge_attr=sub_edge_attr,
                    sub_edge_weight=sub_edge_weight,
                    temporal_candidate_feat=temporal_candidate_feat,
                    extractor_anchor_nodes_graph=extractor_nodes.to(sub_edge_index.device),
                    args=self.args,
                )
            # Optional: structure-level temporal fusion via edge gating from temporal candidate scores.
            edge_gate = _compute_temporal_candidates_edge_gate(sub_edge_index, temporal_candidate_feat, self.args)
            if edge_gate is not None:
                if not bool(getattr(self, "_logged_edge_gate_stats_train", False)):
                    try:
                        logger.info(
                            "[edge_gate/train] mean=%.4f std=%.4f max=%.4f",
                            float(edge_gate.mean().item()),
                            float(edge_gate.std().item()),
                            float(edge_gate.max().item()),
                        )
                    except Exception:
                        pass
                    setattr(self, "_logged_edge_gate_stats_train", True)
                combine = str(getattr(self.args, "temporal_candidates_edge_gate_combine", "multiply") or "multiply").lower()
                if sub_edge_weight is None or combine == "override":
                    sub_edge_weight = edge_gate
                elif combine == "add":
                    sub_edge_weight = sub_edge_weight + edge_gate
                else:
                    sub_edge_weight = sub_edge_weight * edge_gate

            # DTFormer-style continuous edge time encoding (replaces discrete edge_attr).
            if int(getattr(self.args, "temporal_edge_timeencode_dim", 0) or 0) > 0:
                sub_edge_attr = _compute_temporal_edge_time_features(
                    selected_nodes,
                    sub_edge_index,
                    sub_edge_attr,
                    current_graph_data,
                    issue_time,
                    self.args,
                )
            sub_edge_attr = _ablate_wo_edge_type(sub_edge_attr, args=self.args)

            tcnt = _compute_temporal_neighbor_count_features(
                selected_nodes,
                sub_edge_index,
                current_graph_data,
                issue_time,
                self.args,
            )
            if tcnt is not None and tcnt.numel() > 0:
                enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, tcnt.to(self.device)], dim=1)

            tnode = _compute_temporal_node_time_features(
                selected_nodes,
                sub_edge_index,
                current_graph_data,
                issue_time,
                self.args,
            )
            if tnode is not None and tnode.numel() > 0:
                enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, tnode.to(self.device)], dim=1)

            if bool(getattr(self.args, "ablate_wo_node_features", False)):
                enhanced_features_with_anchor = torch.zeros_like(enhanced_features_with_anchor)

            expected_dim = enhanced_features_with_anchor.shape[1]
            if expected_dim != self.args.input_dim:
                raise ValueError(
                    f"input_dim({self.args.input_dim}) does not match actual feature dim({expected_dim}); "
                    f"please adjust --input_dim or toggle temporal feature flags to match"
                )
            logits = self.model(
                enhanced_features_with_anchor,
                sub_edge_index,
                sub_edge_attr,
                edge_weight=sub_edge_weight,
            )
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                logger.error(
                    f"Issue {issue_idx} repo {repo_name}: logits has non-finite values -> "
                    f"{format_tensor_stats('logits', logits, include_samples=True)}; "
                    f"features={format_tensor_stats('enhanced_features_with_anchor', enhanced_features_with_anchor, include_samples=True)}; "
                    f"edge_attr={format_tensor_stats('sub_edge_attr', sub_edge_attr)}"
                )
            loss = self.criterion(logits, sub_gt_labels)  
            if not torch.isfinite(loss):
                pos_count = (sub_gt_labels > 0.5).sum().item()
                neg_count = sub_gt_labels.numel() - pos_count
                logger.error(
                    f"Issue {issue_idx} repo {repo_name}: loss is non-finite, "
                    f"raw_loss={loss}, labels pos={pos_count}, neg={neg_count}, "
                    f"logits_stats={format_tensor_stats('logits', logits)}, "
                    f"target_stats={format_tensor_stats('sub_gt_labels', sub_gt_labels)}"
                )

            loss = loss / self.grad_accumulation_steps
            loss.backward()
            
            self.grad_accumulation_counter += 1
            
            if self.grad_accumulation_counter == self.grad_accumulation_steps:
                self.flush_accumulated_gradients()
            
            return loss.item() * self.grad_accumulation_steps  
            
        # except Exception as e:
        #     logger.warning("Training issue %s failed: %s", issue_idx, e)
        #     import traceback
        #     traceback.print_exc()
        #     return 0.0
    
    def _create_subgraph_edges_fast(self, edge_index, selected_nodes, node_mapping):
        subset_tensor = torch.tensor(selected_nodes, dtype=torch.long, device=edge_index.device)
        sub_edge_index, _ = subgraph(subset_tensor, edge_index, relabel_nodes=True, num_nodes=None)
        return sub_edge_index.to(self.device)
    
    def flush_accumulated_gradients(self):
        """Step once using the mean gradient of the issues accumulated so far."""
        count = self.grad_accumulation_counter
        if not count:
            return
        if count < self.grad_accumulation_steps:
            correction = self.grad_accumulation_steps / count
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
        if self.args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.args.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.grad_accumulation_counter = 0

    def evaluate(self, test_data, code_embeddings, edge_index, graph_data, max_subgraph_size=60000, 
                 data_type="test", epoch=0, issue_idx=0):
        self.model.eval()
        gt_top_k_hits = {k: [] for k in [1, 5, 10, 20]}
 
        predictions = {}
        coverage_stats = {
            'extractor_coverage': [],
            'inferer_coverage': [],
            'overall_coverage': [],
            'extractor_nodes_count': [],
            'inferer_nodes_count': [],
            'combined_nodes_count': [],
            'gt_nodes_count': []
        }
        
        #with torch.no_grad():
        if True:
            #for issue_data in tqdm(test_data, desc="Evaluating"):
            if True:
                
                if len(test_data) == 6:  # multi-repo format
                    current_issue_idx, queries, anchor_labels, gt_labels, extra_info, repo_name = test_data
                    
                    if True: #repo_name in self.repo_embeddings and repo_name in self.repo_graphs:
                        # current_code_embeddings = self.repo_embeddings[repo_name]
                        # current_graph_data = self.repo_graphs[repo_name]
                        # current_edge_index = current_graph_data.edge_index
                        current_graph_data = graph_data
                        current_edge_index = edge_index
                        current_code_embeddings = code_embeddings
                    else:
                        logger.warning("Repo data not found for %s; skipping issue %s", repo_name, current_issue_idx)
                        return None, None, None
                elif len(test_data) == 5:  # single-repo format
                    current_issue_idx, queries, anchor_labels, gt_labels, extra_info = test_data
                    repo_name = self.args.repo
                    current_code_embeddings = code_embeddings
                    current_edge_index = edge_index
                    current_graph_data = graph_data
                    if current_code_embeddings is None or current_edge_index is None:
                        raise ValueError("Single-repo mode requires code_embeddings and edge_index")
                else:
                    logger.warning("Unsupported issue_data format (len=%d); skipping", len(test_data))
                    return None, None, None
                if True:
                    gt_nodes = _select_eval_gt_nodes(extra_info, self.args) if isinstance(extra_info, dict) else []
                    if not gt_nodes:
                        return None, None, None
                    
                    current_graph_data = _maybe_pin_graph_tensors_to_device(current_graph_data, self.device, repo_name)
                    current_edge_index = current_graph_data.edge_index
                    graph_dev = current_edge_index.device

                    query_embeddings = self.query_generator.get_embeddings(queries, repo_name=repo_name)
                    if extra_info:
                        extractor_nodes = torch.tensor(extra_info['extractor_nodes'], device=graph_dev, dtype=torch.long)
                        num_nodes = (
                            current_code_embeddings.get_shape()[0]
                            if hasattr(current_code_embeddings, "get_shape")
                            else int(current_code_embeddings.shape[0])
                        )
                        inferer_nodes = torch.tensor(extra_info['inferer_nodes'], device=graph_dev, dtype=torch.long)
                        extractor_selected_nodes, inferer_selected_nodes, all_selected_nodes = self._anchor_neighborhoods(
                            extractor_nodes, inferer_nodes, current_graph_data, num_nodes, max_subgraph_size)

                        temporal_cand_ids: List[int] = []
                        temporal_cand_scores: List[float] = []
                        cand_t = torch.empty((0,), device=all_selected_nodes.device, dtype=torch.long)
                        temporal_rec = self._get_temporal_candidates_for_issue(repo_name, int(current_issue_idx))
                        if temporal_rec is not None:
                            temporal_cand_ids, temporal_cand_scores = temporal_rec
                            cand_t = torch.tensor(temporal_cand_ids, device=all_selected_nodes.device, dtype=torch.long)
                            cand_t = cand_t[(cand_t >= 0) & (cand_t < num_nodes)]

                            # Score-guided expansion (eval path): expand around top candidate seeds
                            # to pull in their neighborhoods before ranking.
                            expand_hops = int(getattr(self.args, "temporal_candidates_expand_hops", 0) or 0)
                            expand_topk = int(getattr(self.args, "temporal_candidates_expand_topk", 0) or 0)
                            if cand_t.numel() > 0 and expand_hops > 0 and expand_topk > 0:
                                seed = cand_t[: min(int(expand_topk), int(cand_t.numel()))]
                                exp_max = int(getattr(self.args, "temporal_candidates_expand_max_size", 20000) or 20000)
                                expanded = create_nhop_subgraph_fast(
                                    seed,
                                    current_edge_index,
                                    num_nodes,
                                    num_hops=int(expand_hops),
                                    max_size=int(exp_max),
                                    graph_data=current_graph_data,
                                )
                                if expanded.numel() > 0:
                                    all_selected_nodes = torch.unique(torch.concat((all_selected_nodes, expanded)))

                            # Classic injection: union candidate nodes into selected subgraph.
                            # For "virtual edges" mode, we append candidate nodes later as isolated nodes, so skip here.
                            if (
                                cand_t.numel() > 0
                                and (not bool(getattr(self.args, "temporal_candidates_virtual_edges", False)))
                                and (not bool(getattr(self.args, "temporal_candidates_no_inject", False)))
                            ):
                                all_selected_nodes = torch.unique(torch.concat((all_selected_nodes, cand_t)))

                        selected_nodes_graph = all_selected_nodes
                        issue_time = extra_info.get("issue_time") if isinstance(extra_info, dict) else None
                        if getattr(self.args, "temporal_filter_nodes", False):
                            if issue_time is not None and hasattr(current_graph_data, "starttimestamp") and hasattr(current_graph_data, "endtimestamp"):
                                issue_time_t = torch.tensor(int(issue_time), device=current_graph_data.starttimestamp.device)
                                alive = (current_graph_data.starttimestamp <= issue_time_t) & (issue_time_t <= current_graph_data.endtimestamp)
                                selected_nodes_graph = selected_nodes_graph[alive[selected_nodes_graph]]

                        # Base subgraph nodes (extractor/inferer neighborhoods + optional expansion).
                        base_selected_nodes_graph = selected_nodes_graph

                        # Virtual edges mode: append candidate nodes as isolated nodes (no original edges),
                        # then connect them via virtual edges later.
                        if bool(getattr(self.args, "temporal_candidates_virtual_edges", False)) and cand_t.numel() > 0:
                            add_topn = int(getattr(self.args, "temporal_candidates_add_topn", 200) or 200)
                            cand_add = cand_t[: min(int(add_topn), int(cand_t.numel()))] if add_topn > 0 else cand_t
                            extra = cand_add[~torch.isin(cand_add, base_selected_nodes_graph)]
                            if extra.numel() > 0:
                                selected_nodes_graph = torch.cat((base_selected_nodes_graph, extra), dim=0)

                        
                        selected_nodes = selected_nodes_graph.to(self.device)
                        if selected_nodes.numel() == 0:
                            # Filtering at radius zero can leave no eligible anchors.
                            for hits in gt_top_k_hits.values():
                                hits.append(0.0)
                            for key, values in coverage_stats.items():
                                values.append(len(set(gt_nodes)) if key == "gt_nodes_count" else 0)
                            predictions[str(current_issue_idx)] = {"top10": [], "top20": [], "repo": repo_name}
                            return gt_top_k_hits, predictions, coverage_stats
                        temporal_candidate_feat = self._build_temporal_candidate_score_feature(
                            repo_name=repo_name,
                            selected_nodes=selected_nodes,
                            cand_ids=temporal_cand_ids,
                            cand_scores=temporal_cand_scores,
                        )
                        sub_gt_labels = _build_sub_gt_labels(selected_nodes, gt_nodes, self.device)
                        # NOTE (metric fix):
                        # If GT nodes are not present in the selected subgraph, the model cannot hit them.
                        # We must still count this issue in evaluation as 0-hit (instead of skipping),
                        # and the denominator should be the global |GT| (not |GT & Selected|).

                    
                    subset_cpu = selected_nodes.detach().cpu()
                    sub_node_embeddings = current_code_embeddings[subset_cpu].to(self.device, dtype=torch.float32, non_blocking=True)
                    if torch.isnan(sub_node_embeddings).any() or torch.isinf(sub_node_embeddings).any():
                        logger.warning(
                            f"Issue {current_issue_idx} repo {repo_name}: sub_node_embeddings has non-finite values -> "
                            f"{format_tensor_stats('sub_node_embeddings', sub_node_embeddings, include_samples=True)}"
                        )
                        sub_node_embeddings = torch.nan_to_num(sub_node_embeddings, nan=0.0, posinf=0.0, neginf=0.0)

                    enhanced_features = create_query_enhanced_features(sub_node_embeddings, query_embeddings)
                    if bool(getattr(self.args, "ablate_wo_sim", False)):
                        enhanced_features = torch.zeros_like(enhanced_features)
                    

                    #TODO: carefully check
                    # sub_gt_labels = torch.zeros(len(selected_nodes), dtype=torch.float32)
                    # for i, original_node_id in enumerate(selected_nodes):
                    #     if original_node_id < len(gt_labels):
                    #         sub_gt_labels[i] = gt_labels[original_node_id]
                    extractor_nodes = extractor_nodes.to(self.device)
                    inferer_nodes = inferer_nodes.to(self.device)
                    sub_anchor_labels = torch.logical_or(
                        torch.isin(selected_nodes, extractor_nodes),
                        torch.isin(selected_nodes, inferer_nodes),
                    )
                                

                    anchor_features = sub_anchor_labels.unsqueeze(-1).float()  # [num_nodes, 1]
                    if bool(getattr(self.args, "ablate_wo_anchor", False)):
                        anchor_features = torch.zeros_like(anchor_features)
                    elif temporal_candidate_feat is not None and bool(getattr(self.args, "temporal_candidates_score_into_anchor", True)):
                        anchor_features = torch.maximum(anchor_features, temporal_candidate_feat.to(anchor_features.device))
                    if enhanced_features.shape[1] != 5:
                        target_num_queries = 5
                        current_num_queries = enhanced_features.shape[1]
                        
                        if current_num_queries < target_num_queries:
                            
                            padding_size = target_num_queries - current_num_queries
                            padding = torch.zeros(enhanced_features.shape[0], padding_size, 
                                                dtype=enhanced_features.dtype, 
                                                device=enhanced_features.device)
                            enhanced_features = torch.cat([enhanced_features, padding], dim=1)
                            logger.debug(f"Enhanced features padded from [{enhanced_features.shape[0]}, {current_num_queries}] to [{enhanced_features.shape[0]}, {target_num_queries}]")
                        elif current_num_queries > target_num_queries:
                            enhanced_features = enhanced_features[:, :target_num_queries]
                            logger.debug(f"Enhanced features truncated from [{enhanced_features.shape[0]}, {current_num_queries}] to [{enhanced_features.shape[0]}, {target_num_queries}]")
                    enhanced_features_with_anchor = torch.cat([enhanced_features, anchor_features], dim=1)
                    if temporal_candidate_feat is not None and bool(getattr(self.args, "temporal_candidates_score_feature", False)):
                        enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, temporal_candidate_feat.to(self.device)], dim=1)
                    if getattr(self.args, "temporal_node_features", "none") != "none":
                        if getattr(self.args, "temporal_node_features", "none") == "temporal_features":
                            if not hasattr(current_graph_data, "temporal_features"):
                                raise ValueError("temporal_node_features=temporal_features but graph_data.temporal_features is missing")
                            tf = current_graph_data.temporal_features[
                                selected_nodes.to(current_graph_data.temporal_features.device)
                            ].to(self.device).float()
                            enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, tf], dim=1)
                        else:
                            raise ValueError(f"Unsupported temporal_node_features={getattr(self.args,'temporal_node_features',None)}")


                    #sub_edge_index = self._create_subgraph_edges_fast(current_edge_index, selected_nodes, node_mapping)
                    selected_nodes_graph_for_edges = (
                        base_selected_nodes_graph if bool(getattr(self.args, "temporal_candidates_virtual_edges", False)) else selected_nodes_graph
                    ).to(graph_dev)
                    sub_edge_index, sub_edge_attr = subgraph(
                        selected_nodes_graph_for_edges,
                        current_edge_index,
                        current_graph_data.edge_attr,
                        relabel_nodes=True,
                        num_nodes=num_nodes,
                    )
                    sub_edge_index, sub_edge_attr, _ = _ablate_drop_edge_types(
                        sub_edge_index, sub_edge_attr, None, args=self.args
                    )
                    sub_edge_index, sub_edge_attr = _apply_temporal_edge_bins(
                        selected_nodes_graph_for_edges, sub_edge_index, sub_edge_attr, current_graph_data, issue_time, self.args
                    )
                    sub_edge_weight = _compute_temporal_edge_decay_weights(
                        selected_nodes_graph_for_edges, sub_edge_index, current_graph_data, issue_time, self.args
                    )
                    sub_edge_index = sub_edge_index.to(self.device)
                    sub_edge_attr = sub_edge_attr.to(self.device)
                    if sub_edge_weight is not None:
                        sub_edge_weight = sub_edge_weight.to(self.device)

                    if bool(getattr(self.args, "temporal_candidates_virtual_edges", False)):
                        sub_edge_index, sub_edge_attr, sub_edge_weight = _append_temporal_virtual_edges(
                            base_selected_nodes_graph=base_selected_nodes_graph.to(sub_edge_index.device),
                            selected_nodes_graph=selected_nodes_graph.to(sub_edge_index.device),
                            sub_edge_index=sub_edge_index,
                            sub_edge_attr=sub_edge_attr,
                            sub_edge_weight=sub_edge_weight,
                            temporal_candidate_feat=temporal_candidate_feat,
                            extractor_anchor_nodes_graph=extractor_nodes.to(sub_edge_index.device),
                            args=self.args,
                        )
                    edge_gate = _compute_temporal_candidates_edge_gate(sub_edge_index, temporal_candidate_feat, self.args)
                    if edge_gate is not None:
                        if not bool(getattr(self, "_logged_edge_gate_stats_eval", False)):
                            try:
                                logger.info(
                                    "[edge_gate/eval] mean=%.4f std=%.4f max=%.4f",
                                    float(edge_gate.mean().item()),
                                    float(edge_gate.std().item()),
                                    float(edge_gate.max().item()),
                                )
                            except Exception:
                                pass
                            setattr(self, "_logged_edge_gate_stats_eval", True)
                        combine = str(getattr(self.args, "temporal_candidates_edge_gate_combine", "multiply") or "multiply").lower()
                        if sub_edge_weight is None or combine == "override":
                            sub_edge_weight = edge_gate
                        elif combine == "add":
                            sub_edge_weight = sub_edge_weight + edge_gate
                        else:
                            sub_edge_weight = sub_edge_weight * edge_gate

                    # DTFormer-style continuous edge time encoding (replaces discrete edge_attr).
                    if int(getattr(self.args, "temporal_edge_timeencode_dim", 0) or 0) > 0:
                        sub_edge_attr = _compute_temporal_edge_time_features(
                            selected_nodes,
                            sub_edge_index,
                            sub_edge_attr,
                            current_graph_data,
                            issue_time,
                            self.args,
                        )
                    sub_edge_attr = _ablate_wo_edge_type(sub_edge_attr, args=self.args)

                    tcnt = _compute_temporal_neighbor_count_features(
                        selected_nodes,
                        sub_edge_index,
                        current_graph_data,
                        issue_time,
                        self.args,
                    )
                    if tcnt is not None and tcnt.numel() > 0:
                        enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, tcnt.to(self.device)], dim=1)

                    tnode = _compute_temporal_node_time_features(
                        selected_nodes,
                        sub_edge_index,
                        current_graph_data,
                        issue_time,
                        self.args,
                    )
                    if tnode is not None and tnode.numel() > 0:
                        enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, tnode.to(self.device)], dim=1)

                    if bool(getattr(self.args, "ablate_wo_node_features", False)):
                        enhanced_features_with_anchor = torch.zeros_like(enhanced_features_with_anchor)

                    expected_dim = int(enhanced_features_with_anchor.shape[1])
                    target_dim = int(self.args.input_dim)
                    if expected_dim != target_dim:
                        if expected_dim < target_dim:
                            pad = torch.zeros(
                                (enhanced_features_with_anchor.shape[0], target_dim - expected_dim),
                                device=enhanced_features_with_anchor.device,
                                dtype=enhanced_features_with_anchor.dtype,
                            )
                            enhanced_features_with_anchor = torch.cat([enhanced_features_with_anchor, pad], dim=1)
                            if not getattr(self, "_warned_input_dim_mismatch_eval", False):
                                logger.warning(
                                    "input_dim=%d but actual feature dim=%d; padded zeros at eval-time to align (some issues may miss temporal features)",
                                    target_dim,
                                    expected_dim,
                                )
                                self._warned_input_dim_mismatch_eval = True
                        else:
                            enhanced_features_with_anchor = enhanced_features_with_anchor[:, :target_dim]
                            if not getattr(self, "_warned_input_dim_mismatch_eval", False):
                                logger.warning(
                                    "input_dim=%d but actual feature dim=%d; truncated at eval-time to align (check temporal feature flags)",
                                    target_dim,
                                    expected_dim,
                                )
                                self._warned_input_dim_mismatch_eval = True
                    logits = self.model(
                        enhanced_features_with_anchor,
                        sub_edge_index,
                        sub_edge_attr,
                        edge_weight=sub_edge_weight,
                    )
                    preds = torch.sigmoid(logits)
                    top_indices: Optional[torch.Tensor] = None
                    if len(preds) > 0:
                        _, top_indices = torch.topk(preds, min(20, len(preds)))

                        top10_original_ids = [selected_nodes[idx].item() for idx in top_indices[:10].cpu().numpy()]
                        top20_original_ids = [selected_nodes[idx].item() for idx in top_indices[:20].cpu().numpy()]

                        predictions[str(current_issue_idx)] = {
                            'top10': top10_original_ids,
                            'top20': top20_original_ids,
                            'repo': repo_name
                        }
                    else:
                        predictions[str(current_issue_idx)] = {
                            'top10': [],
                            'top20': [],
                            'repo': repo_name
                        }

                    # Hit@K = mean_query_recall@K: |GT & TopK| / |GT|
                    # IMPORTANT: denominator is global |GT| (not just the GT nodes appearing in the subgraph).
                    gt_total = int(len(set(gt_nodes))) if gt_nodes else 0
                    true_gt_indices = torch.where(sub_gt_labels > 0.5)[0]
                    # Coverage uses the complete candidate set before top-k ranking.
                    covered = selected_nodes[true_gt_indices].to(graph_dev)
                    coverage_stats['overall_coverage'].append(covered.numel() / gt_total)
                    coverage_stats['combined_nodes_count'].append(selected_nodes.numel())
                    coverage_stats['gt_nodes_count'].append(gt_total)
                    for source, nodes in (("extractor", extractor_selected_nodes),
                                          ("inferer", inferer_selected_nodes)):
                        hits = torch.isin(covered, nodes).sum().item()
                        coverage_stats[f'{source}_coverage'].append(hits / gt_total)
                        coverage_stats[f'{source}_nodes_count'].append(nodes.numel())

                    for k in [1, 5, 10, 20]:
                        if gt_total <= 0 or top_indices is None:
                            gt_top_k_hits[k].append(0.0)
                            continue
                        k_eff = min(int(k), int(len(preds)))
                        if k_eff <= 0:
                            gt_top_k_hits[k].append(0.0)
                            continue
                        hits = len(
                            set(top_indices[:k_eff].cpu().numpy())
                            & set(true_gt_indices.cpu().numpy())
                        )
                        hit_rate = hits / gt_total
                        gt_top_k_hits[k].append(hit_rate)
                                
         
                
                # except Exception as e:
                #     logger.warning("Evaluation issue failed: %s", e)
                #     continue   
        return gt_top_k_hits, predictions, coverage_stats

    def compute_results_and_manage_cache(self, gt_top_k_hits, test_data, predictions, data_type="test", epoch=0, issue_idx=0, coverage_stats=None):       
        results = {}
        for k in [1, 5, 10, 20]:
            results[f'gt_top_{k}_hit_rate'] = np.mean(gt_top_k_hits[k]) if gt_top_k_hits[k] else 0.0
        
        self.result_manager.cache_evaluation_results(
            test_data=test_data,
            predictions=predictions,
            data_type=data_type,
            epoch=epoch,
            issue_idx=issue_idx
        )
        
        if not self.args.inference:
            current_top10_score = results['gt_top_10_hit_rate']
            updated_best = self.result_manager.update_best_results_if_better(
                current_top10_score=current_top10_score,
                test_metrics=results
            )
            
            if updated_best:
                logger.info("Best updated: new Top10 score = %.4f", current_top10_score)
        else:
            
            current_top10_score = results['gt_top_10_hit_rate']
            all_cached_results = self.result_manager._get_all_cached_results()
            
            if all_cached_results:
                inference_results = {
                    'inference_top10_score': current_top10_score,
                    'timestamp': datetime.now().isoformat(),
                    'epoch': 0,
                    'issue_idx': 0,
                    'repo_name': self.args.repo,
                    'inference_metrics': results,
                    'results': all_cached_results.get('results', {})
                }
                
                with open(self.result_manager.best_results_file, 'w', encoding='utf-8') as f:
                    json.dump(inference_results, f, indent=2, ensure_ascii=False)
                
                logger.info("Saved inference results to: %s", self.result_manager.best_results_file)
        
        if coverage_stats['overall_coverage']:
            avg_extractor_coverage = np.mean(coverage_stats['extractor_coverage'])
            avg_inferer_coverage = np.mean(coverage_stats['inferer_coverage'])
            avg_overall_coverage = np.mean(coverage_stats['overall_coverage'])
            avg_extractor_nodes = np.mean(coverage_stats['extractor_nodes_count'])
            avg_inferer_nodes = np.mean(coverage_stats['inferer_nodes_count'])
            avg_combined_nodes = np.mean(coverage_stats['combined_nodes_count'])
            avg_gt_nodes = np.mean(coverage_stats['gt_nodes_count'])
            
            logger.info("========== Coverage Stats (test set) ==========")
            logger.info("Test samples: %d", len(coverage_stats["overall_coverage"]))
            logger.info("Avg GT nodes: %.2f", avg_gt_nodes)
            logger.info("Avg extractor subgraph nodes: %.2f", avg_extractor_nodes)
            logger.info("Avg inferer subgraph nodes: %.2f", avg_inferer_nodes)
            logger.info("Avg combined subgraph nodes: %.2f", avg_combined_nodes)
            logger.info("Avg extractor (%d-hop) coverage: %.4f", self.num_hops, avg_extractor_coverage)
            logger.info(
                "Avg inferer (%d-hop, filtered) coverage: %.4f",
                self.inferer_num_hops,
                avg_inferer_coverage,
            )
            logger.info("Avg combined coverage: %.4f", avg_overall_coverage)
            logger.info("===============================================")
            
            results['avg_extractor_coverage'] = avg_extractor_coverage
            results['avg_inferer_coverage'] = avg_inferer_coverage
            results['avg_overall_coverage'] = avg_overall_coverage
            results['avg_extractor_nodes'] = avg_extractor_nodes
            results['avg_inferer_nodes'] = avg_inferer_nodes
            results['avg_combined_nodes'] = avg_combined_nodes
            results['avg_gt_nodes'] = avg_gt_nodes
            results['test_samples'] = len(coverage_stats['overall_coverage'])
        
        return results
    
    def step_scheduler(self, metric_value):
        
        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(metric_value)
            else:
                self.scheduler.step()

def save_checkpoint(model, optimizer, scheduler, epoch, issue_idx, best_f1, test_metrics, checkpoint_dir, filename_prefix="checkpoint", args=None):
    
    model_config = model.get_config() if hasattr(model, 'get_config') else {}
    repo_name = args.repo if args else "unknown_repo"
    
    subfolder_parts = [
        f"repo_{repo_name}",
        f"gnn_{model_config.get('gnn_type', 'unknown')}",
        f"layers_{model_config.get('num_layers', 'unknown')}",
        f"hidden_{model_config.get('hidden_dim', 'unknown')}",
        f"act_{model_config.get('activation', 'unknown')}",
        f"norm_{model_config.get('norm_type', 'none')}",
        f"drop_{model_config.get('dropout', 0.0)}"
    ]
    
    if model_config.get('use_residual', False):
        subfolder_parts.append(f"res_{model_config.get('residual_type', 'add')}")
    if model_config.get('num_heads', 1) > 1:
        subfolder_parts.append(f"heads_{model_config.get('num_heads')}")
    if model_config.get('mlp_layers', 1) > 1:
        subfolder_parts.append(f"mlp_{model_config.get('mlp_layers')}")
        
    subfolder_name = "_".join(subfolder_parts)
    
    full_checkpoint_dir = os.path.join(checkpoint_dir, subfolder_name)
    os.makedirs(full_checkpoint_dir, exist_ok=True)
    
    if args:
        hyperparams = vars(args).copy()  
        hyperparams['model_config'] = model_config
        hyperparams['timestamp'] = datetime.now().isoformat()
        
        hyperparams_path = os.path.join(full_checkpoint_dir, "hyperparameters.json")
        with open(hyperparams_path, 'w', encoding='utf-8') as f:
            json.dump(hyperparams, f, indent=2, ensure_ascii=False, default=str)
        logger.info("Saved hyperparameters to: %s", hyperparams_path)
    
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'epoch': epoch,
        'issue_idx': issue_idx,
        'epoch_complete': filename_prefix == "epoch_end",
        'rng_state': {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        'best_f1': best_f1,
        'test_metrics': test_metrics,
        'model_config': model_config,
        'hyperparameters': vars(args) if args else {}
    }
    
    
    checkpoint_path = os.path.join(full_checkpoint_dir, f"{filename_prefix}_epoch{epoch}_issue{issue_idx}.pth")
    with tempfile.NamedTemporaryFile(dir=full_checkpoint_dir, delete=False) as temp_file:
        temp_path = temp_file.name
    try:
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, checkpoint_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    
    latest_path = os.path.join(full_checkpoint_dir, "latest_checkpoint.txt")
    with open(latest_path, 'w') as f:
        f.write(checkpoint_path)
    
    logger.info("Saved checkpoint to: %s", checkpoint_path)
    logger.info("Model config subfolder: %s", subfolder_name)
    return checkpoint_path


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    
    logger.info("Loading checkpoint: %s", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    if optimizer is not None and 'rng_state' in checkpoint:
        rng = checkpoint['rng_state']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if rng['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])
    
    resume_info = {
        'epoch': checkpoint.get('epoch', 0),
        'epoch_complete': checkpoint.get('epoch_complete', os.path.basename(checkpoint_path).startswith('epoch_end_')),
        'issue_idx': checkpoint.get('issue_idx', 0),
        'best_f1': checkpoint.get('best_f1', 0.0),
        'test_metrics': checkpoint.get('test_metrics', {}),
        'model_config': checkpoint.get('model_config', {})
    }
    
    logger.info(
        "Loaded checkpoint (epoch=%s issue=%s best_f1=%.4f)",
        resume_info["epoch"],
        resume_info["issue_idx"],
        resume_info["best_f1"],
    )
    return resume_info
