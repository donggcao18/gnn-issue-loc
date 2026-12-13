#!/usr/bin/env python3
"""
GET-style issue-conditioned temporal retriever (IC-GET Retriever).

Goal: make the *temporal core* clearly different from link-prediction baselines by changing the task:
  - Input/query: (issue_time, anchor set, history<=issue_time)
  - Supervision: positives are `patch_related_node_ids` (bug localization GT nodes)
  - Output: ranked candidate nodes for bug localization (Top-N nodes)

This implementation uses a lightweight Transformer encoder over each anchor's historical neighbor
sequence (no-future via DyGLib neighbor sampler), then aggregates anchors into an issue query vector,
and ranks candidate nodes by similarity.

Outputs (under $RUN_ROOT if set, otherwise ./runs):
  - checkpoints: <run_dir>/checkpoints/epoch_XXX.pt, best.pt
  - epoch eval:  <run_dir>/eval/epoch_XXX.json
  - (optional) dumped candidates: <run_dir>/dumped_candidates/<repo>.jsonl

Metric for selecting best epoch (default): weighted score
  score = 0.4*Hit@1 + 0.3*Hit@5 + 0.2*Hit@10 + 0.1*Hit@20
where Hit@K is mean_query_recall@K on the 9 eval repos.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from grepo_progress import progress


def _now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.gmtime())


def _ensure_not_data(path: Path) -> None:
    if str(path.resolve()).startswith("/data/"):
        raise ValueError(f"Refusing to write outputs under /data: {path}")


def _read_lines(path: Path) -> List[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]


def _flatten_inferer(inferer_raw: object) -> List[int]:
    out: List[int] = []
    if not inferer_raw:
        return out
    if not isinstance(inferer_raw, list):
        return out
    for xs in inferer_raw:
        if isinstance(xs, list):
            for x in xs:
                try:
                    out.append(int(x))
                except Exception:
                    continue
        else:
            try:
                out.append(int(xs))
            except Exception:
                continue
    return out


def _load_filtered_issue_splits(filtered_dir: Path, repo: str) -> Tuple[List[int], List[int]]:
    pkl_path = filtered_dir / f"{repo}_filtered.pkl"
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"unexpected pkl format: {pkl_path} (expected dict)")
    train_ids = [int(x) for x in (obj.get("train_issue_ids") or [])]
    test_ids = [int(x) for x in (obj.get("test_issue_ids") or [])]
    return train_ids, test_ids


def _load_anchor_json(anchor_root: Path, repo: str) -> dict:
    p = anchor_root / repo / "anchor_node.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _load_id_mapping_for_repo(mapping_id2node_jsonl: Path, repo: str) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Returns:
      - orig_to_dyglib: orig_node_id(0-based) -> dyglib_node_id(1-based)
      - dyglib_to_orig: dyglib_node_id(1-based) -> orig_node_id(0-based)
    """
    orig_to_id: Dict[int, int] = {}
    id_to_orig: Dict[int, int] = {}
    with open(mapping_id2node_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("repo") != repo:
                continue
            try:
                dyglib_id = int(rec.get("node_id"))
                orig_id = int(rec.get("orig_node_id"))
            except Exception:
                continue
            if dyglib_id <= 0 or orig_id < 0:
                continue
            orig_to_id[orig_id] = dyglib_id
            id_to_orig[dyglib_id] = orig_id
    return orig_to_id, id_to_orig


def _build_candidate_pool_no_future(
    *,
    neighbor_sampler,
    anchor_ids: List[int],
    ts_query: float,
    max_node_id: int,
    num_neighbors: int,
    per_anchor_topn: int,
) -> List[int]:
    # IMPORTANT: do not return `sorted(set(...))` because truncating that list would
    # effectively become "keep smallest node_id", which is close to random and hurts
    # pool recall. Instead, rank candidates by:
    #   1) support = how many anchors connect to the candidate (desc)
    #   2) last_ts  = most recent interaction time with any anchor (desc)
    last_ts: Dict[int, float] = {}
    support: Dict[int, int] = {}
    for aid in anchor_ids:
        try:
            if hasattr(neighbor_sampler, "get_historical_neighbors_left"):
                neigh_seq, _, neigh_ts = neighbor_sampler.get_historical_neighbors_left(  # type: ignore[attr-defined]
                    node_ids=np.array([int(aid)]),
                    node_interact_times=np.array([float(ts_query)]),
                    num_neighbors=int(num_neighbors),
                )
            else:
                neigh_seq, _, neigh_ts = neighbor_sampler.get_historical_neighbors(  # type: ignore[attr-defined]
                    node_ids=np.array([int(aid)]),
                    node_interact_times=np.array([float(ts_query)]),
                    num_neighbors=int(num_neighbors),
                )
        except Exception:
            continue

        neigh_ids = list(map(int, np.asarray(neigh_seq).reshape(-1).tolist()))
        neigh_ts_flat = list(map(float, np.asarray(neigh_ts).reshape(-1).tolist()))
        pairs = [(nid, t) for nid, t in zip(neigh_ids, neigh_ts_flat) if nid > 0 and float(t) <= float(ts_query)]
        pairs.sort(key=lambda x: x[1], reverse=True)
        kept = 0
        seen_local: set[int] = set()
        for nid, t in pairs:
            if nid <= 0 or nid > int(max_node_id):
                continue
            if nid in seen_local:
                continue
            seen_local.add(int(nid))
            prev = last_ts.get(int(nid))
            if prev is None or float(t) > float(prev):
                last_ts[int(nid)] = float(t)
            support[int(nid)] = int(support.get(int(nid), 0)) + 1
            kept += 1
            if kept >= int(per_anchor_topn):
                break
    # include anchors as candidates (helps when GT overlaps anchors)
    for aid in anchor_ids:
        if 0 < int(aid) <= int(max_node_id):
            last_ts.setdefault(int(aid), float(ts_query))
            support[int(aid)] = int(support.get(int(aid), 0)) + 1

    items = list(last_ts.items())  # (nid, ts)
    items.sort(key=lambda x: (support.get(int(x[0]), 0), float(x[1]), -int(x[0])), reverse=True)
    return [int(nid) for nid, _ in items]


def _build_candidate_pool_no_future_multihop(
    *,
    neighbor_sampler,
    anchor_ids: List[int],
    ts_query: float,
    max_node_id: int,
    num_neighbors: int,
    per_anchor_topn: int,
    hops: int,
    expand_topk: int,
    expand_num_neighbors: int,
    expand_per_anchor_topn: int,
) -> List[int]:
    hops = max(1, int(hops))
    out = _build_candidate_pool_no_future(
        neighbor_sampler=neighbor_sampler,
        anchor_ids=anchor_ids,
        ts_query=float(ts_query),
        max_node_id=int(max_node_id),
        num_neighbors=int(num_neighbors),
        per_anchor_topn=int(per_anchor_topn),
    )
    if hops <= 1 or not out:
        return out

    seen = set(int(x) for x in out)
    frontier = out[: int(expand_topk)] if int(expand_topk) > 0 else list(out)
    for _hop in range(2, hops + 1):
        if not frontier:
            break
        nn = int(expand_num_neighbors) if int(expand_num_neighbors) > 0 else int(num_neighbors)
        pat = int(expand_per_anchor_topn) if int(expand_per_anchor_topn) > 0 else int(per_anchor_topn)
        more = _build_candidate_pool_no_future(
            neighbor_sampler=neighbor_sampler,
            anchor_ids=frontier,
            ts_query=float(ts_query),
            max_node_id=int(max_node_id),
            num_neighbors=int(nn),
            per_anchor_topn=int(pat),
        )
        if not more:
            break
        for nid in more:
            if int(nid) in seen:
                continue
            seen.add(int(nid))
            out.append(int(nid))
        frontier = more[: int(expand_topk)] if int(expand_topk) > 0 else list(more)
    return out


def _build_candidate_pool_no_future_multihop_with_hops(
    *,
    neighbor_sampler,
    anchor_ids: List[int],
    ts_query: float,
    max_node_id: int,
    num_neighbors: int,
    per_anchor_topn: int,
    hops: int,
    expand_topk: int,
    expand_num_neighbors: int,
    expand_per_anchor_topn: int,
) -> Tuple[List[int], List[int]]:
    """
    Returns:
      - cand_ids: list of dyglib node_ids (1-based)
      - cand_hops: aligned hop distance in {1..hops}

    Note:
      anchors themselves can appear in the pool (because `_build_candidate_pool_no_future`
      includes anchors as candidates). We keep hop ids >= 1 so we can reserve hop_id=0
      for Embedding padding_idx=0 if needed.
    """
    hops = max(1, int(hops))
    out_ids: List[int] = []
    out_hops: List[int] = []
    seen: set[int] = set()

    hop1 = _build_candidate_pool_no_future(
        neighbor_sampler=neighbor_sampler,
        anchor_ids=anchor_ids,
        ts_query=float(ts_query),
        max_node_id=int(max_node_id),
        num_neighbors=int(num_neighbors),
        per_anchor_topn=int(per_anchor_topn),
    )
    for nid in hop1:
        nid = int(nid)
        if nid in seen:
            continue
        seen.add(nid)
        out_ids.append(nid)
        out_hops.append(1)

    if hops <= 1 or not hop1:
        return out_ids, out_hops

    frontier = hop1[: int(expand_topk)] if int(expand_topk) > 0 else list(hop1)
    for hop in range(2, hops + 1):
        if not frontier:
            break
        nn = int(expand_num_neighbors) if int(expand_num_neighbors) > 0 else int(num_neighbors)
        pat = int(expand_per_anchor_topn) if int(expand_per_anchor_topn) > 0 else int(per_anchor_topn)
        more = _build_candidate_pool_no_future(
            neighbor_sampler=neighbor_sampler,
            anchor_ids=frontier,
            ts_query=float(ts_query),
            max_node_id=int(max_node_id),
            num_neighbors=int(nn),
            per_anchor_topn=int(pat),
        )
        if not more:
            break
        for nid in more:
            nid = int(nid)
            if nid in seen:
                continue
            seen.add(nid)
            out_ids.append(nid)
            out_hops.append(int(hop))
        frontier = more[: int(expand_topk)] if int(expand_topk) > 0 else list(more)
    return out_ids, out_hops


def _pairwise_margin_ranking_loss(
    *,
    pos_logits: torch.Tensor,  # [P]
    neg_logits: torch.Tensor,  # [N]
    margin: float,
) -> torch.Tensor:
    if pos_logits.numel() == 0 or neg_logits.numel() == 0:
        return torch.tensor(0.0, device=pos_logits.device if pos_logits.numel() else neg_logits.device)
    diff = neg_logits.unsqueeze(0) - pos_logits.unsqueeze(1) + float(margin)
    return F.softplus(diff).mean()


def _eval_hit_at_k(ranked_ids: Sequence[int], gt_ids: set[int], ks: Sequence[int]) -> Dict[int, float]:
    if not gt_ids:
        return {int(k): 0.0 for k in ks}
    out: Dict[int, float] = {}
    for k in ks:
        topk = set(ranked_ids[: int(k)])
        out[int(k)] = float(len(topk & gt_ids)) / float(len(gt_ids))
    return out


class TimeEncode(nn.Module):
    def __init__(self, time_dim: int):
        super().__init__()
        time_dim = int(time_dim)
        weights = (1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32)).reshape(-1)
        self.register_buffer("w", torch.from_numpy(weights).to(torch.float32))

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        # delta: [...], float
        return torch.cos(delta.unsqueeze(-1) * self.w.view((1,) * delta.dim() + (-1,)))


class GETIssueRetriever(nn.Module):
    def __init__(
        self,
        *,
        node_raw_features: np.ndarray,
        hidden_dim: int,
        time_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        trainable_node_raw_features: bool,
        use_node_id_embedding: bool,
        node_id_embedding_scale: float,
        use_hop_embedding: bool,
        hop_embedding_max_hops: int,
        hop_embedding_scale: float,
    ):
        super().__init__()
        if not isinstance(node_raw_features, np.ndarray):
            raise ValueError("node_raw_features must be a numpy array from DyGLib DataLoader")
        feats = torch.from_numpy(node_raw_features).to(torch.float32)
        self.node_dim = int(feats.shape[1])
        self.num_nodes = int(feats.shape[0])

        self.node_emb = nn.Embedding(self.num_nodes, self.node_dim)
        with torch.no_grad():
            self.node_emb.weight.copy_(feats)
        self.node_emb.weight.requires_grad_(bool(trainable_node_raw_features))

        self.use_node_id_embedding = bool(use_node_id_embedding)
        self.node_id_embedding_scale = float(node_id_embedding_scale)
        # DyGLib node ids are 1-based, with 0 as padding.
        self.id_emb: nn.Embedding | None = None
        if self.use_node_id_embedding:
            self.id_emb = nn.Embedding(self.num_nodes, int(hidden_dim), padding_idx=0, sparse=True)
            nn.init.normal_(self.id_emb.weight, mean=0.0, std=0.02)

        self.use_hop_embedding = bool(use_hop_embedding)
        self.hop_embedding_scale = float(hop_embedding_scale)
        self.hop_embedding_max_hops = max(1, int(hop_embedding_max_hops))
        self.hop_emb: nn.Embedding | None = None
        if self.use_hop_embedding:
            # 0 is reserved for "unknown / no-hop" (padding_idx=0)
            self.hop_emb = nn.Embedding(int(self.hop_embedding_max_hops) + 1, int(hidden_dim), padding_idx=0)
            nn.init.normal_(self.hop_emb.weight, mean=0.0, std=0.02)

        self.time_enc = TimeEncode(time_dim=int(time_dim))
        self.node_proj = nn.Linear(self.node_dim, int(hidden_dim))
        self.time_proj = nn.Linear(int(time_dim), int(hidden_dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=int(hidden_dim),
            nhead=int(num_heads),
            dim_feedforward=int(4 * int(hidden_dim)),
            dropout=float(dropout),
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(num_layers))

        self.query_proj = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.cand_proj = nn.Linear(int(hidden_dim), int(hidden_dim))

    def encode_sequence(
        self,
        *,
        node_ids: torch.Tensor,  # [B, L] long (includes self token at pos0)
        node_ts: torch.Tensor,  # [B, L] float
        query_ts: torch.Tensor,  # [B] float
    ) -> torch.Tensor:
        # padding mask: id==0 and not self token
        pad = (node_ids == 0)
        if node_ids.size(1) > 0:
            pad[:, 0] = False

        node_feat = self.node_emb(node_ids.clamp(min=0, max=self.num_nodes - 1))
        delta = (query_ts.unsqueeze(-1) - node_ts).clamp(min=0.0)
        te = self.time_enc(delta)

        x = self.node_proj(node_feat) + self.time_proj(te)
        if self.id_emb is not None:
            x = x + self.id_emb(node_ids.clamp(min=0, max=self.num_nodes - 1)) * float(self.node_id_embedding_scale)
        x = self.encoder(x, src_key_padding_mask=pad)
        # take [CLS] token
        return x[:, 0, :]

    def hop_embedding_orth_loss(self) -> torch.Tensor:
        if self.hop_emb is None:
            return torch.tensor(0.0, device=self.node_proj.weight.device)
        # Encourage hop embeddings to be (approximately) orthogonal, so hop information
        # is not collapsed into a single direction.
        W = self.hop_emb.weight[1:, :]  # exclude padding idx 0
        if W.numel() == 0:
            return torch.tensor(0.0, device=W.device)
        Wn = F.normalize(W, dim=-1)
        G = Wn @ Wn.T  # [H,H]
        eye = torch.eye(G.size(0), device=G.device, dtype=G.dtype)
        off = G - eye
        return (off * off).mean()

    def encode_candidates_static(self, cand_ids: torch.Tensor) -> torch.Tensor:
        cand_feat = self.node_emb(cand_ids.clamp(min=0, max=self.num_nodes - 1))
        x = self.node_proj(cand_feat)
        if self.id_emb is not None:
            x = x + self.id_emb(cand_ids.clamp(min=0, max=self.num_nodes - 1)) * float(self.node_id_embedding_scale)
        return x

    def encode_candidates_static_with_hops(self, cand_ids: torch.Tensor, cand_hops: torch.Tensor) -> torch.Tensor:
        x = self.encode_candidates_static(cand_ids)
        if self.hop_emb is None:
            return x
        hop_ids = cand_hops.clamp(min=0, max=int(self.hop_embedding_max_hops))
        x = x + self.hop_emb(hop_ids) * float(self.hop_embedding_scale)
        return x

    def score(self, query_vec: torch.Tensor, cand_vecs: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.query_proj(query_vec), dim=-1)
        c = F.normalize(self.cand_proj(cand_vecs), dim=-1)
        return (q.unsqueeze(1) * c).sum(dim=-1)  # [B, C]


@dataclass(frozen=True)
class IssueExample:
    repo: str
    issue_id: int


def _load_dyglib_dataset(
    *,
    dyglib_run_dir: Path,
    dataset_name: str,
    neighbor_strategy: str,
    seed: int,
):
    repo_root = Path(__file__).resolve().parents[1]
    dyglib_root = repo_root / "third_party" / "DyGLib"
    sys.path.insert(0, str(dyglib_root))
    from utils.DataLoader import get_link_prediction_data  # type: ignore
    from utils.utils import get_neighbor_sampler  # type: ignore

    prev = Path.cwd()
    try:
        os.chdir(str(dyglib_run_dir))
        node_raw_features, edge_raw_features, full_data, *_rest = get_link_prediction_data(
            dataset_name=str(dataset_name), val_ratio=0.15, test_ratio=0.15
        )
    finally:
        os.chdir(str(prev))

    neighbor_sampler = get_neighbor_sampler(
        data=full_data,
        sample_neighbor_strategy=str(neighbor_strategy),
        time_scaling_factor=0.0,
        seed=int(seed),
    )
    max_node_id = int(max(int(full_data.src_node_ids.max()), int(full_data.dst_node_ids.max())))
    return node_raw_features, edge_raw_features, full_data, neighbor_sampler, max_node_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda")

    ap.add_argument("--repos_file", type=str, required=True)
    ap.add_argument("--eval_repos_file", type=str, required=True)
    ap.add_argument("--exclude_eval_repos_from_train", action=argparse.BooleanOptionalAction, default=False)

    ap.add_argument("--filtered_issue_ids_dir", type=str, required=True)
    ap.add_argument("--anchor_root", type=str, required=True)

    ap.add_argument("--dyglib_run_dir", type=str, required=True)
    ap.add_argument("--dataset_name", type=str, default="myket")
    ap.add_argument(
        "--load_checkpoint",
        type=str,
        default="",
        help="Optional IC-GET checkpoint to load (e.g., best.pt) to resume or dump-only.",
    )

    ap.add_argument("--neighbor_strategy", type=str, default="uniform")
    ap.add_argument("--num_neighbors", type=int, default=50)
    ap.add_argument("--anchor_topn", type=int, default=20)
    ap.add_argument("--per_anchor_topn", type=int, default=80)
    ap.add_argument("--cand_topn", type=int, default=400)
    ap.add_argument(
        "--cand_pool_hops",
        type=int,
        default=1,
        help="Train/eval-time candidate pool expansion hops on the temporal graph (>=1).",
    )
    ap.add_argument(
        "--cand_expand_topk",
        type=int,
        default=50,
        help="For cand_pool_hops>=2: expand from the top-K frontier nodes of the previous hop (0 = all).",
    )
    ap.add_argument(
        "--cand_expand_num_neighbors",
        type=int,
        default=0,
        help="For cand_pool_hops>=2: neighbor sampler K (0 uses --num_neighbors).",
    )
    ap.add_argument(
        "--cand_expand_per_anchor_topn",
        type=int,
        default=0,
        help="For cand_pool_hops>=2: max unique neighbors per frontier node (0 uses --per_anchor_topn).",
    )

    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--time_dim", type=int, default=32)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--num_heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--trainable_node_raw_features", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--use_node_id_embedding", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--node_id_embedding_scale", type=float, default=1.0)
    ap.add_argument("--use_hop_embedding", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--hop_embedding_max_hops", type=int, default=4)
    ap.add_argument("--hop_embedding_scale", type=float, default=1.0)
    ap.add_argument("--hop_orth_lambda", type=float, default=0.0)

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size_issues", type=int, default=4)
    ap.add_argument("--max_train_issues_per_epoch", type=int, default=0)
    ap.add_argument("--neg_per_pos", type=int, default=8)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument(
        "--save_checkpoint_freq",
        type=int,
        default=0,
        help="Save epoch checkpoints every N epochs (0 disables; best.pt still saved).",
    )

    # Optional staged training: head-only warmup then end-to-end finetune.
    # "Head" = query_proj/cand_proj (+ id_emb if enabled); backbone = encoder + projections.
    ap.add_argument("--freeze_backbone_epochs", type=int, default=0)

    ap.add_argument("--dump_candidates", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--dump_candidates_split",
        type=str,
        default="test",
        choices=["test", "train", "all"],
        help="When dumping candidates for eval repos, dump which issue split: test/train/all.",
    )
    ap.add_argument("--dump_candidates_topn", type=int, default=400)
    ap.add_argument(
        "--only_dump_candidates",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip training and only dump candidates (requires --load_checkpoint for meaningful results).",
    )
    ap.add_argument(
        "--dump_num_neighbors",
        type=int,
        default=0,
        help="Dump-time neighbor sampler K for candidate pool (0 uses --num_neighbors).",
    )
    ap.add_argument(
        "--dump_seq_num_neighbors",
        type=int,
        default=0,
        help="Dump-time neighbor sampler K for encoding anchors (0 uses --num_neighbors).",
    )
    ap.add_argument(
        "--dump_anchor_topn",
        type=int,
        default=0,
        help="Dump-time max anchors per issue (0 uses --anchor_topn).",
    )
    ap.add_argument(
        "--dump_per_anchor_topn",
        type=int,
        default=0,
        help="Dump-time max unique neighbors per anchor (0 uses --per_anchor_topn).",
    )
    ap.add_argument(
        "--dump_prescore_topn",
        type=int,
        default=0,
        help="Dump-time candidate pool size BEFORE scoring (0 uses --cand_topn for backward compatibility).",
    )
    ap.add_argument(
        "--dump_pool_hops",
        type=int,
        default=1,
        help="Dump-time candidate pool expansion hops on the temporal graph (>=1).",
    )
    ap.add_argument(
        "--dump_expand_topk",
        type=int,
        default=50,
        help="For hops>=2: expand from the top-K frontier nodes of the previous hop (0 = all).",
    )
    ap.add_argument(
        "--dump_expand_num_neighbors",
        type=int,
        default=0,
        help="For hops>=2: neighbor sampler K (0 uses --dump_num_neighbors / --num_neighbors).",
    )
    ap.add_argument(
        "--dump_expand_per_anchor_topn",
        type=int,
        default=0,
        help="For hops>=2: max unique neighbors per frontier node (0 uses --dump_per_anchor_topn / --per_anchor_topn).",
    )

    ap.add_argument("--metric_w1", type=float, default=0.4)
    ap.add_argument("--metric_w5", type=float, default=0.3)
    ap.add_argument("--metric_w10", type=float, default=0.2)
    ap.add_argument("--metric_w20", type=float, default=0.1)

    args = ap.parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    if str(args.run_dir).strip():
        run_dir = Path(args.run_dir).expanduser().resolve()
    else:
        run_root = Path(os.environ.get("RUN_ROOT", "./runs")).expanduser().resolve()
        run_dir = (run_root / "gnn_temporal" / f"get_retriever_{_now_tag()}").resolve()
    _ensure_not_data(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "eval").mkdir(exist_ok=True)
    if bool(args.dump_candidates):
        (run_dir / "dumped_candidates").mkdir(exist_ok=True)

    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    repos = _read_lines(Path(args.repos_file).expanduser().resolve())
    eval_repos = set(_read_lines(Path(args.eval_repos_file).expanduser().resolve()))
    filtered_dir = Path(args.filtered_issue_ids_dir).expanduser().resolve()
    anchor_root = Path(args.anchor_root).expanduser().resolve()

    dyglib_run_dir = Path(args.dyglib_run_dir).expanduser().resolve()
    mapping_id2node = dyglib_run_dir / "mapping" / "id2node.jsonl"
    if not mapping_id2node.exists():
        raise FileNotFoundError(f"missing mapping file: {mapping_id2node}")

    node_raw_features, _edge_raw_features, _full_data, neighbor_sampler, max_node_id = _load_dyglib_dataset(
        dyglib_run_dir=dyglib_run_dir,
        dataset_name=str(args.dataset_name),
        neighbor_strategy=str(args.neighbor_strategy),
        seed=int(args.seed),
    )

    device = torch.device(str(args.device))
    model = GETIssueRetriever(
        node_raw_features=node_raw_features,
        hidden_dim=int(args.hidden_dim),
        time_dim=int(args.time_dim),
        num_heads=int(args.num_heads),
        num_layers=int(args.num_layers),
        dropout=float(args.dropout),
        trainable_node_raw_features=bool(args.trainable_node_raw_features),
        use_node_id_embedding=bool(args.use_node_id_embedding),
        node_id_embedding_scale=float(args.node_id_embedding_scale),
        use_hop_embedding=bool(args.use_hop_embedding),
        hop_embedding_max_hops=int(max(int(args.hop_embedding_max_hops), int(args.cand_pool_hops), int(args.dump_pool_hops))),
        hop_embedding_scale=float(args.hop_embedding_scale),
    ).to(device)

    if str(args.load_checkpoint).strip():
        ic_ckpt_path = Path(args.load_checkpoint).expanduser().resolve()
        ic_state = torch.load(ic_ckpt_path, map_location="cpu")
        if isinstance(ic_state, dict) and "model" in ic_state:
            ic_state = ic_state["model"]
        if not isinstance(ic_state, dict):
            raise ValueError(f"Unexpected IC checkpoint format: {ic_ckpt_path}")
        missing, unexpected = model.load_state_dict(ic_state, strict=False)
        print(f"[IC-GET] loaded checkpoint: {ic_ckpt_path}")
        if missing:
            print(f"[WARN] missing keys in ic_ckpt: {len(missing)}")
        if unexpected:
            print(f"[WARN] unexpected keys in ic_ckpt: {len(unexpected)}")

    orig_requires_grad = {n: p.requires_grad for n, p in model.named_parameters()}

    def _set_requires_grad_for_epoch(epoch: int) -> None:
        freeze_epochs = int(args.freeze_backbone_epochs)
        freeze = freeze_epochs > 0 and epoch <= freeze_epochs
        if not freeze:
            for n, p in model.named_parameters():
                p.requires_grad = bool(orig_requires_grad.get(n, True))
            return

        trainable_prefixes = ("query_proj", "cand_proj", "id_emb", "hop_emb")
        for n, p in model.named_parameters():
            base_ok = bool(orig_requires_grad.get(n, True))
            p.requires_grad = base_ok and n.startswith(trainable_prefixes)

    # Optimizers: SparseAdam for the (optional) id embedding; AdamW for the rest.
    dense_params: List[torch.nn.Parameter] = []
    sparse_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("id_emb.") and getattr(model, "id_emb", None) is not None:
            sparse_params.append(p)
        else:
            dense_params.append(p)

    optim_dense = torch.optim.AdamW(dense_params, lr=float(args.lr), weight_decay=float(args.weight_decay))
    optim_sparse = torch.optim.SparseAdam(sparse_params, lr=float(args.lr)) if sparse_params else None

    # Per-repo caches
    anchor_cache: Dict[str, dict] = {}
    mapping_cache: Dict[str, Dict[str, Dict[int, int]]] = {}

    def load_anchor(repo: str) -> dict:
        if repo not in anchor_cache:
            anchor_cache[repo] = _load_anchor_json(anchor_root, repo)
        return anchor_cache[repo]

    def get_mappings(repo: str) -> Tuple[Dict[int, int], Dict[int, int]]:
        if repo not in mapping_cache:
            o2d, d2o = _load_id_mapping_for_repo(mapping_id2node, repo)
            mapping_cache[repo] = {"o2d": o2d, "d2o": d2o}
        return mapping_cache[repo]["o2d"], mapping_cache[repo]["d2o"]

    # Build train/eval issues
    train_issues: List[IssueExample] = []
    eval_issues: List[IssueExample] = []
    for repo in repos:
        tr_ids, te_ids = _load_filtered_issue_splits(filtered_dir, repo)
        if bool(args.exclude_eval_repos_from_train) and repo in eval_repos:
            eval_issues.extend(IssueExample(repo=repo, issue_id=int(i)) for i in te_ids)
            continue
        train_issues.extend(IssueExample(repo=repo, issue_id=int(i)) for i in tr_ids)
        if repo in eval_repos:
            eval_issues.extend(IssueExample(repo=repo, issue_id=int(i)) for i in te_ids)

    if not train_issues:
        raise ValueError("empty train_issues (check repos_file / filtered ids / exclude flags)")
    if not eval_issues:
        raise ValueError("empty eval_issues (check eval_repos_file / filtered ids)")

    print(f"[GET] run_dir={run_dir}")
    print(f"[GET] train_issues={len(train_issues)} eval_issues={len(eval_issues)} (eval repos={len(eval_repos)})")

    ks = [1, 5, 10, 20]
    ks_pool = sorted(set(ks + [50, 100, 200, 400]))
    weights = {1: float(args.metric_w1), 5: float(args.metric_w5), 10: float(args.metric_w10), 20: float(args.metric_w20)}

    def build_issue_inputs(ex: IssueExample) -> Optional[Tuple[float, List[int], set[int]]]:
        anchor = load_anchor(ex.repo).get(str(ex.issue_id))
        if not isinstance(anchor, dict):
            return None
        ts = anchor.get("issue_time")
        if ts is None:
            return None
        try:
            ts_query = float(ts)
        except Exception:
            return None
        extractor = [int(x) for x in (anchor.get("extractor_anchor_nodes") or []) if x is not None]
        inferer = _flatten_inferer(anchor.get("inferer_anchor_nodes") or [])
        anchor_orig = extractor + inferer
        if not anchor_orig:
            return None
        gt_orig = [int(x) for x in (anchor.get("patch_related_node_ids") or []) if x is not None]
        if not gt_orig:
            return None

        o2d, _d2o = get_mappings(ex.repo)
        anchor_ids: List[int] = []
        seen = set()
        for oid in anchor_orig:
            if oid in seen:
                continue
            seen.add(int(oid))
            did = o2d.get(int(oid))
            if did is None:
                continue
            if 0 < did <= int(max_node_id):
                anchor_ids.append(int(did))
            if len(anchor_ids) >= int(args.anchor_topn):
                break
        if not anchor_ids:
            return None

        gt_ids: set[int] = set()
        for oid in gt_orig:
            did = o2d.get(int(oid))
            if did is None:
                continue
            if 0 < did <= int(max_node_id):
                gt_ids.add(int(did))
        if not gt_ids:
            return None
        return ts_query, anchor_ids, gt_ids

    def _anchor_sequences(
        anchor_ids: List[int],
        ts_query: float,
        num_neighbors: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # returns: node_ids [A, 1+K], node_ts [A, 1+K]
        K = int(num_neighbors)
        a = np.asarray(anchor_ids, dtype=np.int64)
        t = np.full((len(anchor_ids),), float(ts_query), dtype=np.float64)
        if hasattr(neighbor_sampler, "get_historical_neighbors_left"):
            neigh_nodes, _, neigh_ts = neighbor_sampler.get_historical_neighbors_left(  # type: ignore[attr-defined]
                node_ids=a,
                node_interact_times=t,
                num_neighbors=int(K),
            )
        else:
            neigh_nodes, _, neigh_ts = neighbor_sampler.get_historical_neighbors(  # type: ignore[attr-defined]
                node_ids=a,
                node_interact_times=t,
                num_neighbors=int(K),
            )
        neigh_nodes = np.asarray(neigh_nodes, dtype=np.int64)[:, :K]
        neigh_ts = np.asarray(neigh_ts, dtype=np.float64)[:, :K]

        # prepend self token
        node_ids = np.concatenate([a.reshape(-1, 1), neigh_nodes], axis=1)
        node_ts = np.concatenate([t.reshape(-1, 1), neigh_ts], axis=1)
        return torch.from_numpy(node_ids), torch.from_numpy(node_ts)

    @torch.no_grad()
    def dump_candidates_for_repo(repo: str, out_path: Path) -> None:
        _ensure_not_data(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        o2d, d2o = get_mappings(repo)
        anchor_json = load_anchor(repo)
        tr_ids, te_ids = _load_filtered_issue_splits(filtered_dir, repo)
        split = str(args.dump_candidates_split).lower()
        if split == "train":
            issue_ids = tr_ids
        elif split == "all":
            issue_ids = list(tr_ids) + list(te_ids)
        else:
            issue_ids = te_ids

        with open(out_path, "w", encoding="utf-8") as f:
            for issue_id in issue_ids:
                a = anchor_json.get(str(issue_id))
                if not isinstance(a, dict):
                    continue
                ts = a.get("issue_time")
                if ts is None:
                    continue
                ts_query = float(ts)
                extractor = [int(x) for x in (a.get("extractor_anchor_nodes") or []) if x is not None]
                inferer = _flatten_inferer(a.get("inferer_anchor_nodes") or [])
                anchor_orig = extractor + inferer
                if not anchor_orig:
                    continue
                anchor_ids: List[int] = []
                seen = set()
                anchor_topn = int(args.dump_anchor_topn) if int(args.dump_anchor_topn) > 0 else int(args.anchor_topn)
                for oid in anchor_orig:
                    if oid in seen:
                        continue
                    seen.add(int(oid))
                    did = o2d.get(int(oid))
                    if did is None:
                        continue
                    if 0 < did <= int(max_node_id):
                        anchor_ids.append(int(did))
                    if len(anchor_ids) >= int(anchor_topn):
                        break
                if not anchor_ids:
                    continue
                dump_num_neighbors = int(args.dump_num_neighbors) if int(args.dump_num_neighbors) > 0 else int(args.num_neighbors)
                dump_per_anchor_topn = (
                    int(args.dump_per_anchor_topn) if int(args.dump_per_anchor_topn) > 0 else int(args.per_anchor_topn)
                )
                cand_ids, cand_hops = _build_candidate_pool_no_future_multihop_with_hops(
                    neighbor_sampler=neighbor_sampler,
                    anchor_ids=anchor_ids,
                    ts_query=float(ts_query),
                    max_node_id=int(max_node_id),
                    num_neighbors=int(dump_num_neighbors),
                    per_anchor_topn=int(dump_per_anchor_topn),
                    hops=int(args.dump_pool_hops),
                    expand_topk=int(args.dump_expand_topk),
                    expand_num_neighbors=int(args.dump_expand_num_neighbors),
                    expand_per_anchor_topn=int(args.dump_expand_per_anchor_topn),
                )
                if not cand_ids:
                    continue
                cand_pool_len_raw = int(len(cand_ids))
                # Filter out candidates that can't be mapped back to orig_node_id (prevents tiny outputs).
                cand_ids_f: List[int] = []
                cand_hops_f: List[int] = []
                for cid, hop in zip(cand_ids, cand_hops):
                    cid_i = int(cid)
                    if cid_i in d2o:
                        cand_ids_f.append(cid_i)
                        cand_hops_f.append(int(hop))
                cand_ids = cand_ids_f
                cand_hops = cand_hops_f
                if not cand_ids:
                    continue
                cand_pool_len_mapped = int(len(cand_ids))
                prescore_topn = int(args.dump_prescore_topn) if int(args.dump_prescore_topn) > 0 else int(args.cand_topn)
                if int(prescore_topn) > 0 and len(cand_ids) > int(prescore_topn):
                    cand_ids = cand_ids[: int(prescore_topn)]
                    cand_hops = cand_hops[: int(prescore_topn)]

                # build anchor sequences and query vec
                dump_seq_k = int(args.dump_seq_num_neighbors) if int(args.dump_seq_num_neighbors) > 0 else int(args.num_neighbors)
                seq_ids, seq_ts = _anchor_sequences(anchor_ids, float(ts_query), int(dump_seq_k))
                seq_ids = seq_ids.to(device=device)
                seq_ts = seq_ts.to(device=device, dtype=torch.float32)
                qts = torch.full((seq_ids.size(0),), float(ts_query), device=device, dtype=torch.float32)
                anchor_vecs = model.encode_sequence(node_ids=seq_ids, node_ts=seq_ts, query_ts=qts)
                qvec = anchor_vecs.max(dim=0).values.unsqueeze(0)  # [1,H]

                cand_t = torch.tensor(cand_ids, device=device, dtype=torch.long)
                if bool(args.use_hop_embedding):
                    hop_t = torch.tensor(cand_hops, device=device, dtype=torch.long)
                    cand_vecs = model.encode_candidates_static_with_hops(cand_t, hop_t)  # [C,H]
                else:
                    cand_vecs = model.encode_candidates_static(cand_t)  # [C,H]
                scores = model.score(qvec, cand_vecs).squeeze(0).detach().cpu().tolist()
                pairs = list(zip(cand_ids, scores))
                pairs.sort(key=lambda x: x[1], reverse=True)
                top_pairs = pairs[: int(args.dump_candidates_topn)]
                out_orig_ids: List[int] = []
                out_scores: List[float] = []
                seen_orig: set[int] = set()
                for did, sc in top_pairs:
                    oid = d2o.get(int(did))
                    if oid is None:
                        continue
                    if int(oid) in seen_orig:
                        continue
                    seen_orig.add(int(oid))
                    out_orig_ids.append(int(oid))
                    out_scores.append(float(sc))
                if not out_orig_ids:
                    continue
                rec = {
                    "repo": repo,
                    "issue_id": int(issue_id),
                    "ts_query": float(ts_query),
                    "cand_ids": out_orig_ids,
                    "cand_scores": out_scores,
                    "temporal_model": "GET",
                    "dataset": str(args.dataset_name),
                    "cand_pool_hops": int(args.dump_pool_hops),
                    "cand_pool_len_raw": int(cand_pool_len_raw),
                    "cand_pool_len_mapped": int(cand_pool_len_mapped),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if bool(args.only_dump_candidates):
        if not bool(args.dump_candidates):
            raise ValueError("--only_dump_candidates requires --dump_candidates")
        model.eval()
        out_dir = run_dir / "dumped_candidates"
        out_dir.mkdir(exist_ok=True)
        for repo in sorted(eval_repos):
            dump_candidates_for_repo(repo, out_dir / f"{repo}.jsonl")
        print(f"[DONE] dump_only=true run_dir={run_dir}")
        return

    best_score = -1e9
    best_epoch = -1

    for epoch in range(1, int(args.epochs) + 1):
        _set_requires_grad_for_epoch(int(epoch))
        if int(args.freeze_backbone_epochs) > 0 and int(epoch) == 1:
            print(
                f"[IC-GET] staged training: freeze_backbone_epochs={int(args.freeze_backbone_epochs)} "
                f"(epoch<=N trains head-only)"
            )
        model.train()
        random.shuffle(train_issues)
        train_subset = train_issues
        if int(args.max_train_issues_per_epoch) > 0:
            train_subset = train_subset[: int(args.max_train_issues_per_epoch)]

        losses: List[float] = []
        skipped_empty = 0
        skipped_pos0 = 0

        epoch_label = f"GET Epoch {epoch}/{args.epochs}"
        loss_sum = 0.0

        def batch_metrics(done):
            avg = f"{loss_sum / len(losses):.6f}" if losses else "n/a"
            return f" | avg loss {avg} | skipped issues {skipped_empty + skipped_pos0}"

        starts = range(0, len(train_subset), int(args.batch_size_issues))
        for start in progress(starts, f"{epoch_label} Training", unit="batches",
                              device=device, metrics=batch_metrics):
            batch = train_subset[start : start + int(args.batch_size_issues)]
            optim_dense.zero_grad(set_to_none=True)
            if optim_sparse is not None:
                optim_sparse.zero_grad(set_to_none=True)
            batch_loss = torch.tensor(0.0, device=device)
            used = 0

            for ex in batch:
                built = build_issue_inputs(ex)
                if built is None:
                    skipped_empty += 1
                    continue
                ts_query, anchor_ids, gt_ids = built
                if int(args.cand_pool_hops) > 1:
                    cand_ids, cand_hops = _build_candidate_pool_no_future_multihop_with_hops(
                        neighbor_sampler=neighbor_sampler,
                        anchor_ids=anchor_ids,
                        ts_query=float(ts_query),
                        max_node_id=int(max_node_id),
                        num_neighbors=int(args.num_neighbors),
                        per_anchor_topn=int(args.per_anchor_topn),
                        hops=int(args.cand_pool_hops),
                        expand_topk=int(args.cand_expand_topk),
                        expand_num_neighbors=int(args.cand_expand_num_neighbors),
                        expand_per_anchor_topn=int(args.cand_expand_per_anchor_topn),
                    )
                else:
                    cand_ids = _build_candidate_pool_no_future(
                        neighbor_sampler=neighbor_sampler,
                        anchor_ids=anchor_ids,
                        ts_query=float(ts_query),
                        max_node_id=int(max_node_id),
                        num_neighbors=int(args.num_neighbors),
                        per_anchor_topn=int(args.per_anchor_topn),
                    )
                    cand_hops = [1 for _ in cand_ids]
                if not cand_ids:
                    skipped_empty += 1
                    continue
                # Keep pool bounded, but ensure all GT nodes are kept (so training won't
                # degenerate into "no positives in pool" due to truncation).
                cand_topn = int(args.cand_topn)
                if cand_topn > 0 and len(cand_ids) > cand_topn:
                    cand_ids = cand_ids[:cand_topn]
                    cand_hops = cand_hops[:cand_topn]
                hop_map = {int(cid): int(hop) for cid, hop in zip(cand_ids, cand_hops)}
                gt_list = [int(x) for x in sorted(gt_ids) if 0 < int(x) <= int(max_node_id)]
                gt_hops = [int(hop_map.get(int(x), 0)) for x in gt_list]
                neg_list = [int(x) for x in cand_ids if int(x) not in gt_ids]
                neg_hops = [int(hop_map.get(int(x), 0)) for x in neg_list]
                cand_ids = gt_list + neg_list
                cand_hops = gt_hops + neg_hops
                if cand_topn > 0 and len(cand_ids) > cand_topn:
                    if len(gt_list) >= cand_topn:
                        cand_ids = gt_list[:cand_topn]
                        cand_hops = gt_hops[:cand_topn]
                    else:
                        cand_ids = gt_list + neg_list[: max(0, cand_topn - len(gt_list))]
                        cand_hops = gt_hops + neg_hops[: max(0, cand_topn - len(gt_list))]

                # positives/negatives inside candidate pool
                pos_ids: List[int] = []
                pos_hops: List[int] = []
                neg_ids: List[int] = []
                neg_hops2: List[int] = []
                for cid, hop in zip(cand_ids, cand_hops):
                    if cid in gt_ids:
                        pos_ids.append(int(cid))
                        pos_hops.append(int(hop))
                    else:
                        neg_ids.append(int(cid))
                        neg_hops2.append(int(hop))
                if not pos_ids:
                    skipped_pos0 += 1
                    continue
                if not neg_ids:
                    # fallback: sample random negatives to avoid stalling training when
                    # pool recall is low early on.
                    fallback_n = 256
                    tries = 0
                    while len(neg_ids) < fallback_n and tries < fallback_n * 20:
                        tries += 1
                        nid = random.randint(1, int(max_node_id))
                        if nid in gt_ids:
                            continue
                        if nid in neg_ids:
                            continue
                        neg_ids.append(int(nid))
                        neg_hops2.append(0)
                    if not neg_ids:
                        skipped_pos0 += 1
                        continue

                # query vector from anchors
                seq_ids, seq_ts = _anchor_sequences(anchor_ids, float(ts_query), int(args.num_neighbors))
                seq_ids = seq_ids.to(device=device)
                seq_ts = seq_ts.to(device=device, dtype=torch.float32)
                qts = torch.full((seq_ids.size(0),), float(ts_query), device=device, dtype=torch.float32)
                anchor_vecs = model.encode_sequence(node_ids=seq_ids, node_ts=seq_ts, query_ts=qts)
                qvec = anchor_vecs.max(dim=0).values.unsqueeze(0)  # [1,H]

                # sample negatives
                n_neg = min(len(neg_ids), int(args.neg_per_pos) * len(pos_ids))
                if n_neg <= 0:
                    skipped_pos0 += 1
                    continue
                if len(neg_ids) > n_neg:
                    idxs = random.sample(range(len(neg_ids)), k=n_neg)
                    sampled_neg = [neg_ids[i] for i in idxs]
                    sampled_neg_hops = [neg_hops2[i] for i in idxs]
                else:
                    sampled_neg = list(neg_ids)
                    sampled_neg_hops = list(neg_hops2)

                pos_t = torch.tensor(pos_ids, device=device, dtype=torch.long)
                neg_t = torch.tensor(sampled_neg, device=device, dtype=torch.long)
                if bool(args.use_hop_embedding):
                    pos_hop_t = torch.tensor(pos_hops, device=device, dtype=torch.long)
                    neg_hop_t = torch.tensor(sampled_neg_hops, device=device, dtype=torch.long)
                    pos_vec = model.encode_candidates_static_with_hops(pos_t, pos_hop_t)
                    neg_vec = model.encode_candidates_static_with_hops(neg_t, neg_hop_t)
                else:
                    pos_vec = model.encode_candidates_static(pos_t)
                    neg_vec = model.encode_candidates_static(neg_t)
                pos_logits = model.score(qvec, pos_vec.unsqueeze(0)).squeeze(0)
                neg_logits = model.score(qvec, neg_vec.unsqueeze(0)).squeeze(0)

                loss = _pairwise_margin_ranking_loss(pos_logits=pos_logits, neg_logits=neg_logits, margin=float(args.margin))
                if torch.isfinite(loss).item():
                    batch_loss = batch_loss + loss
                    used += 1

            if used == 0:
                continue
            batch_loss = batch_loss / float(used)
            if bool(args.use_hop_embedding) and float(args.hop_orth_lambda) > 0:
                batch_loss = batch_loss + float(args.hop_orth_lambda) * model.hop_embedding_orth_loss()
            batch_loss.backward()
            if dense_params:
                torch.nn.utils.clip_grad_norm_(dense_params, max_norm=1.0)
            optim_dense.step()
            if optim_sparse is not None:
                optim_sparse.step()
            losses.append(float(batch_loss.detach().cpu().item()))
            loss_sum += losses[-1]

        # Eval
        model.eval()
        by_repo_hits: Dict[str, Dict[int, List[float]]] = {}
        by_repo_pool_hits: Dict[str, Dict[int, List[float]]] = {}
        for ex in progress(eval_issues, f"{epoch_label} Validation", repo_of=lambda ex: ex.repo, device=device):
            built = build_issue_inputs(ex)
            if built is None:
                continue
            ts_query, anchor_ids, gt_ids = built
            if int(args.cand_pool_hops) > 1:
                cand_ids, cand_hops = _build_candidate_pool_no_future_multihop_with_hops(
                    neighbor_sampler=neighbor_sampler,
                    anchor_ids=anchor_ids,
                    ts_query=float(ts_query),
                    max_node_id=int(max_node_id),
                    num_neighbors=int(args.num_neighbors),
                    per_anchor_topn=int(args.per_anchor_topn),
                    hops=int(args.cand_pool_hops),
                    expand_topk=int(args.cand_expand_topk),
                    expand_num_neighbors=int(args.cand_expand_num_neighbors),
                    expand_per_anchor_topn=int(args.cand_expand_per_anchor_topn),
                )
            else:
                cand_ids = _build_candidate_pool_no_future(
                    neighbor_sampler=neighbor_sampler,
                    anchor_ids=anchor_ids,
                    ts_query=float(ts_query),
                    max_node_id=int(max_node_id),
                    num_neighbors=int(args.num_neighbors),
                    per_anchor_topn=int(args.per_anchor_topn),
                )
                cand_hops = [1 for _ in cand_ids]
            if not cand_ids:
                continue
            if int(args.cand_topn) > 0 and len(cand_ids) > int(args.cand_topn):
                cand_ids = cand_ids[: int(args.cand_topn)]
                cand_hops = cand_hops[: int(args.cand_topn)]

            pool_hit = _eval_hit_at_k(ranked_ids=cand_ids, gt_ids=set(gt_ids), ks=ks_pool)
            repo_pool_hits = by_repo_pool_hits.setdefault(ex.repo, {k: [] for k in ks_pool})
            for k in ks_pool:
                repo_pool_hits[int(k)].append(float(pool_hit[int(k)]))

            seq_ids, seq_ts = _anchor_sequences(anchor_ids, float(ts_query), int(args.num_neighbors))
            seq_ids = seq_ids.to(device=device)
            seq_ts = seq_ts.to(device=device, dtype=torch.float32)
            qts = torch.full((seq_ids.size(0),), float(ts_query), device=device, dtype=torch.float32)
            anchor_vecs = model.encode_sequence(node_ids=seq_ids, node_ts=seq_ts, query_ts=qts)
            qvec = anchor_vecs.max(dim=0).values.unsqueeze(0)  # [1,H]

            cand_t = torch.tensor(cand_ids, device=device, dtype=torch.long)
            if bool(args.use_hop_embedding):
                hop_t = torch.tensor(cand_hops, device=device, dtype=torch.long)
                cand_vecs = model.encode_candidates_static_with_hops(cand_t, hop_t)
            else:
                cand_vecs = model.encode_candidates_static(cand_t)
            scores = model.score(qvec, cand_vecs.unsqueeze(0)).squeeze(0)
            order = torch.argsort(scores, descending=True).detach().cpu().tolist()
            ranked = [int(cand_ids[i]) for i in order]

            hit = _eval_hit_at_k(ranked_ids=ranked, gt_ids=set(gt_ids), ks=ks)
            repo_hits = by_repo_hits.setdefault(ex.repo, {k: [] for k in ks})
            for k in ks:
                repo_hits[int(k)].append(float(hit[int(k)]))

        repo_rows: Dict[str, Dict[int, float]] = {}
        all_hits: Dict[int, List[float]] = {k: [] for k in ks}
        for repo, hits in by_repo_hits.items():
            row: Dict[int, float] = {}
            for k in ks:
                vals = hits[int(k)]
                row[int(k)] = float(np.mean(vals)) if vals else 0.0
                all_hits[int(k)].extend(vals)
            repo_rows[repo] = row
        avg_row = {int(k): (float(np.mean(all_hits[int(k)])) if all_hits[int(k)] else 0.0) for k in ks}
        score = sum(weights[k] * avg_row[k] for k in ks)

        pool_repo_rows: Dict[str, Dict[int, float]] = {}
        all_pool_hits: Dict[int, List[float]] = {k: [] for k in ks_pool}
        for repo, hits in by_repo_pool_hits.items():
            row: Dict[int, float] = {}
            for k in ks_pool:
                vals = hits[int(k)]
                row[int(k)] = float(np.mean(vals)) if vals else 0.0
                all_pool_hits[int(k)].extend(vals)
            pool_repo_rows[repo] = row
        pool_avg_row = {int(k): (float(np.mean(all_pool_hits[int(k)])) if all_pool_hits[int(k)] else 0.0) for k in ks_pool}

        rec = {
            "epoch": int(epoch),
            "avg_hit": avg_row,
            "score_weighted": float(score),
            "weights": weights,
            "cand_pool_hops": int(args.cand_pool_hops),
            "pool_avg_hit": pool_avg_row,
            "train_loss_mean": float(np.mean(losses)) if losses else None,
            "train_batches": int(len(losses)),
            "skipped_empty": int(skipped_empty),
            "skipped_pos0": int(skipped_pos0),
            "by_repo_hit": {r: {str(k): float(v[k]) for k in ks} for r, v in repo_rows.items()},
            "pool_by_repo_hit": {r: {str(k): float(v[k]) for k in ks_pool} for r, v in pool_repo_rows.items()},
        }
        (run_dir / "eval" / f"epoch_{epoch:03d}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EVAL] epoch={epoch:03d} score={score:.6f} avg@10={avg_row[10]:.4f} loss_mean={(np.mean(losses) if losses else None)}")

        save_freq = int(args.save_checkpoint_freq)
        if save_freq > 0 and int(epoch) % save_freq == 0:
            ckpt_path = run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt"
            ckpt_obj = {
                "epoch": int(epoch),
                "model": model.state_dict(),
                "args": vars(args),
                "optim_dense": optim_dense.state_dict(),
            }
            if optim_sparse is not None:
                ckpt_obj["optim_sparse"] = optim_sparse.state_dict()
            torch.save(ckpt_obj, ckpt_path)

        if float(score) > float(best_score):
            best_score = float(score)
            best_epoch = int(epoch)
            torch.save({"epoch": int(epoch), "model": model.state_dict(), "args": vars(args)}, run_dir / "checkpoints" / "best.pt")
            if bool(args.dump_candidates):
                for repo in sorted(eval_repos):
                    dump_candidates_for_repo(repo, run_dir / "dumped_candidates" / f"{repo}.jsonl")

    (run_dir / "BEST.json").write_text(
        json.dumps({"best_score": float(best_score), "best_epoch": int(best_epoch)}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] best_epoch={best_epoch} best_score={best_score:.6f} run_dir={run_dir}")


if __name__ == "__main__":
    main()
