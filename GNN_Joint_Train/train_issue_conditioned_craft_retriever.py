#!/usr/bin/env python3
"""
Issue-conditioned CRAFT retriever (IC-CRAFT Retriever).

Core change vs. standard temporal *link prediction* training:
  - Query is an *issue* with (issue_time, anchor set) and history restricted to <= issue_time (no-future).
  - Supervision is *bug localization*: positives are `patch_related_node_ids` (GT nodes).
  - Output is a ranked list of candidate nodes for bug localization (Top-N nodes), not predicted edges.

Backbone:
  - Reuse CRAFT (Transformer-style cross-attention) architecture from `third_party/CRAFT`,
    but train it on the retrieval objective above (changed task + changed loss target).

Outputs:
  - checkpoints: <run_dir>/checkpoints/*.pt (plus best.pt)
  - epoch eval:  <run_dir>/eval/epoch_XXX.json
  - (optional) dumped candidates (jsonl per repo): <run_dir>/dumped_candidates/*.jsonl

Safety:
  - Refuses writing under /data
  - Default run_dir is under $RUN_ROOT if set, otherwise ./runs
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
import torch.nn.functional as F


def _now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.gmtime())


def _ensure_not_data(path: Path) -> None:
    if str(path.resolve()).startswith("/data/"):
        raise ValueError(f"Refusing to write outputs under /data: {path}")


def _read_lines(path: Path) -> List[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]


def _flatten_inferer(inferer_raw: object) -> List[int]:
    out: List[int] = []
    if not inferer_raw or not isinstance(inferer_raw, list):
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


def _build_anchor_neighbor_sequence(
    *,
    neighbor_sampler,
    anchor_ids: List[int],
    ts_query: float,
    max_node_id: int,
    num_neighbors: int,
    per_anchor_topn: int,
    max_seq_length: int,
) -> Tuple[np.ndarray, np.ndarray]:
    pairs: List[Tuple[int, float]] = []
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
        local_pairs = [
            (nid, t)
            for nid, t in zip(neigh_ids, neigh_ts_flat)
            if 0 < int(nid) <= int(max_node_id) and float(t) <= float(ts_query)
        ]
        local_pairs.sort(key=lambda x: x[1], reverse=True)
        pairs.extend(local_pairs[: int(per_anchor_topn)])

    pairs.sort(key=lambda x: x[1], reverse=True)
    ids = np.zeros((int(max_seq_length),), dtype=np.int64)
    ts = np.zeros((int(max_seq_length),), dtype=np.float64)
    kept = 0
    seen: set[int] = set()
    for nid, t in pairs:
        if nid <= 0 or nid > int(max_node_id):
            continue
        if nid in seen:
            continue
        seen.add(int(nid))
        ids[kept] = int(nid)
        ts[kept] = float(t)
        kept += 1
        if kept >= int(max_seq_length):
            break
    return ids, ts


def _pairwise_margin_ranking_loss(
    *,
    logits: torch.Tensor,  # [C]
    labels: torch.Tensor,  # [C] in {0,1}
    margin: float,
) -> torch.Tensor:
    pos = logits[labels > 0.5]
    neg = logits[labels < 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0.0
    diff = neg.unsqueeze(0) - pos.unsqueeze(1) + float(margin)
    return F.softplus(diff).mean()


def _eval_hit_at_k(ranked_ids: Sequence[int], gt_ids: set[int], ks: Sequence[int]) -> Dict[int, float]:
    if not gt_ids:
        return {int(k): 0.0 for k in ks}
    out: Dict[int, float] = {}
    for k in ks:
        topk = set(ranked_ids[: int(k)])
        out[int(k)] = float(len(topk & gt_ids)) / float(len(gt_ids))
    return out


@dataclass(frozen=True)
class IssueExample:
    repo: str
    issue_id: int


def _load_dyglib_data(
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
        node_raw_features, edge_raw_features, full_data, *_ = get_link_prediction_data(dataset_name=str(dataset_name), val_ratio=0.15, test_ratio=0.15)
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
    ap.add_argument("--checkpoint_path", type=str, required=True)
    ap.add_argument(
        "--load_checkpoint",
        type=str,
        default="",
        help="Optional IC-CRAFT checkpoint to load (e.g., best.pt) to resume or dump-only.",
    )

    ap.add_argument("--neighbor_strategy", type=str, default="recent")
    ap.add_argument("--num_neighbors", type=int, default=20)
    ap.add_argument("--anchor_topn", type=int, default=20)
    ap.add_argument("--per_anchor_topn", type=int, default=50)
    ap.add_argument("--cand_topn", type=int, default=200)

    # CRAFT architecture (match the provided checkpoint by default)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=2)
    ap.add_argument("--use_pos", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--input_cat_time_intervals", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--output_cat_time_intervals", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--output_cat_repeat_times", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--num_output_layer", type=int, default=2)
    ap.add_argument("--hidden_dropout_prob", type=float, default=0.1)
    ap.add_argument("--attn_dropout_prob", type=float, default=0.1)
    ap.add_argument("--emb_dropout_prob", type=float, default=0.1)

    ap.add_argument("--max_seq_length", type=int, default=64)

    # training
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size_issues", type=int, default=1)
    ap.add_argument("--max_train_issues_per_epoch", type=int, default=5000)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument(
        "--save_checkpoint_freq",
        type=int,
        default=0,
        help="Save epoch checkpoints every N epochs (0 disables; best.pt still saved).",
    )

    # Optional staged training: head-only warmup then end-to-end finetune.
    # "Head" = output_layer (+ time/repeat projections) while freezing cross-attention and embeddings.
    ap.add_argument("--freeze_backbone_epochs", type=int, default=0)

    ap.add_argument("--dump_candidates", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dump_candidates_split", type=str, default="test", choices=["test", "train", "all"])
    ap.add_argument("--dump_candidates_topn", type=int, default=200)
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
        help="Dump-time neighbor sampler K (0 uses --num_neighbors).",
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

    if str(args.run_dir).strip():
        run_dir = Path(args.run_dir).expanduser().resolve()
    else:
        run_root = Path(os.environ.get("RUN_ROOT", "./runs")).expanduser().resolve()
        run_dir = (run_root / "gnn_temporal" / f"ic_craft_{_now_tag()}").resolve()
    _ensure_not_data(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "eval").mkdir(exist_ok=True)

    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    repos = _read_lines(Path(args.repos_file).expanduser().resolve())
    eval_repos = set(_read_lines(Path(args.eval_repos_file).expanduser().resolve()))
    filtered_dir = Path(args.filtered_issue_ids_dir).expanduser().resolve()
    anchor_root = Path(args.anchor_root).expanduser().resolve()

    dyglib_run_dir = Path(args.dyglib_run_dir).expanduser().resolve()
    mapping_id2node = dyglib_run_dir / "mapping" / "id2node.jsonl"
    if not mapping_id2node.exists():
        raise FileNotFoundError(f"missing mapping file: {mapping_id2node}")

    node_raw_features, _edge_raw_features, _full_data, neighbor_sampler, max_node_id = _load_dyglib_data(
        dyglib_run_dir=dyglib_run_dir,
        dataset_name=str(args.dataset_name),
        neighbor_strategy=str(args.neighbor_strategy),
        seed=int(args.seed),
    )

    device = torch.device(str(args.device))

    repo_root = Path(__file__).resolve().parents[1]
    craft_root = repo_root / "third_party" / "CRAFT"
    sys.path.insert(0, str(craft_root))
    from models.CRAFT import CRAFT  # type: ignore

    n_nodes = int(node_raw_features.shape[0] - 1)
    model = CRAFT(
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        hidden_size=int(args.hidden_size),
        hidden_dropout_prob=float(args.hidden_dropout_prob),
        attn_dropout_prob=float(args.attn_dropout_prob),
        hidden_act="gelu",
        layer_norm_eps=1e-12,
        initializer_range=0.02,
        n_nodes=int(n_nodes),
        max_seq_length=int(args.max_seq_length),
        device=str(device),
        loss_type="BCE",
        use_pos=bool(args.use_pos),
        input_cat_time_intervals=bool(args.input_cat_time_intervals),
        output_cat_time_intervals=bool(args.output_cat_time_intervals),
        output_cat_repeat_times=bool(args.output_cat_repeat_times),
        num_output_layer=int(args.num_output_layer),
        emb_dropout_prob=float(args.emb_dropout_prob),
        skip_connection=False,
        text_embedding_tensor=None,
        graph_embedding_dim=None,
        freeze_text_embedding=True,
    ).to(device)
    # DyGLib node ids are 1-based with 0 padding (match CRAFT expectation)
    model.set_min_idx(1, 1)

    ckpt_path = Path(args.checkpoint_path).expanduser().resolve()
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unexpected checkpoint format: {ckpt_path} (expected state_dict)")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] missing keys in ckpt: {len(missing)}")
    if unexpected:
        print(f"[WARN] unexpected keys in ckpt: {len(unexpected)}")

    if str(args.load_checkpoint).strip():
        ic_ckpt_path = Path(args.load_checkpoint).expanduser().resolve()
        ic_state = torch.load(ic_ckpt_path, map_location="cpu")
        if isinstance(ic_state, dict):
            if "model" in ic_state:
                ic_state = ic_state["model"]
            elif "model_state_dict" in ic_state:
                ic_state = ic_state["model_state_dict"]
        if not isinstance(ic_state, dict):
            raise ValueError(f"Unexpected IC checkpoint format: {ic_ckpt_path}")
        missing2, unexpected2 = model.load_state_dict(ic_state, strict=False)
        print(f"[IC-CRAFT] loaded checkpoint: {ic_ckpt_path}")
        if missing2:
            print(f"[WARN] missing keys in ic_ckpt: {len(missing2)}")
        if unexpected2:
            print(f"[WARN] unexpected keys in ic_ckpt: {len(unexpected2)}")

    orig_requires_grad = {n: p.requires_grad for n, p in model.named_parameters()}

    def _set_requires_grad_for_epoch(epoch: int) -> None:
        freeze_epochs = int(args.freeze_backbone_epochs)
        freeze = freeze_epochs > 0 and epoch <= freeze_epochs
        if not freeze:
            for n, p in model.named_parameters():
                p.requires_grad = bool(orig_requires_grad.get(n, True))
            return

        # Head-only warmup: keep only output_layer (+ projections) trainable.
        trainable_prefixes = (
            "output_layer",
            "time_projection",
            "repeat_times_projection",
            "LayerNorm",
            "LayerNorm_time_intervals",
            "LayerNorm_repeat_times",
        )
        for n, p in model.named_parameters():
            base_ok = bool(orig_requires_grad.get(n, True))
            p.requires_grad = base_ok and n.startswith(trainable_prefixes)

    optim = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    # caches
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
                cand_ids = _build_candidate_pool_no_future_multihop(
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
                cand_ids = [int(cid) for cid in cand_ids if int(cid) in d2o]
                if not cand_ids:
                    continue
                cand_pool_len_mapped = int(len(cand_ids))
                prescore_topn = int(args.dump_prescore_topn) if int(args.dump_prescore_topn) > 0 else int(args.cand_topn)
                if int(prescore_topn) > 0 and len(cand_ids) > int(prescore_topn):
                    cand_ids = cand_ids[: int(prescore_topn)]

                seq_ids, seq_ts = _build_anchor_neighbor_sequence(
                    neighbor_sampler=neighbor_sampler,
                    anchor_ids=anchor_ids,
                    ts_query=float(ts_query),
                    max_node_id=int(max_node_id),
                    num_neighbors=int(dump_num_neighbors),
                    per_anchor_topn=int(dump_per_anchor_topn),
                    max_seq_length=int(args.max_seq_length),
                )
                src_seq = torch.from_numpy(seq_ids).view(1, -1).to(device=device, dtype=torch.long)
                src_seq_len = torch.tensor([int((seq_ids > 0).sum())], device=device, dtype=torch.long)
                src_ts = torch.from_numpy(seq_ts).view(1, -1).to(device=device, dtype=torch.float32)
                cur_t = torch.tensor([float(ts_query)], device=device, dtype=torch.float32)
                dst = torch.tensor(cand_ids, device=device, dtype=torch.long).view(1, -1)
                # Safe (no-future): use constant last-update time = query time (interval=0)
                dst_last_update = cur_t.view(1, 1).repeat(1, dst.size(1))
                logits = model(src_seq, src_seq_len, src_ts, cur_t, test_dst=dst, dst_last_update_times=dst_last_update).view(-1)
                scores = logits.detach().cpu().tolist()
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
                    "temporal_model": "IC-CRAFT",
                    "dataset": str(args.dataset_name),
                    "cand_pool_hops": int(args.dump_pool_hops),
                    "cand_pool_len_raw": int(cand_pool_len_raw),
                    "cand_pool_len_mapped": int(cand_pool_len_mapped),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[IC-CRAFT] run_dir={run_dir}")
    print(f"[IC-CRAFT] train_issues={len(train_issues)} eval_issues={len(eval_issues)} (eval repos={len(eval_repos)})")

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
                f"[IC-CRAFT] staged training: freeze_backbone_epochs={int(args.freeze_backbone_epochs)} "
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

        for start in range(0, len(train_subset), int(args.batch_size_issues)):
            batch = train_subset[start : start + int(args.batch_size_issues)]
            optim.zero_grad(set_to_none=True)
            batch_loss = torch.tensor(0.0, device=device)
            used = 0
            for ex in batch:
                built = build_issue_inputs(ex)
                if built is None:
                    skipped_empty += 1
                    continue
                ts_query, anchor_ids, gt_ids = built

                cand_ids = _build_candidate_pool_no_future(
                    neighbor_sampler=neighbor_sampler,
                    anchor_ids=anchor_ids,
                    ts_query=float(ts_query),
                    max_node_id=int(max_node_id),
                    num_neighbors=int(args.num_neighbors),
                    per_anchor_topn=int(args.per_anchor_topn),
                )
                if not cand_ids:
                    skipped_empty += 1
                    continue
                # Train-time: ensure positives exist by injecting GT nodes into the pool.
                gt_list = [int(x) for x in sorted(gt_ids)]
                neg_list = [int(x) for x in cand_ids if int(x) not in gt_ids]
                # Keep all GT first, then fill with negatives (so truncation never drops all positives).
                cand_set = gt_list + neg_list
                if int(args.cand_topn) > 0 and len(cand_set) > int(args.cand_topn):
                    topn = int(args.cand_topn)
                    if len(gt_list) >= topn:
                        cand_set = gt_list[:topn]
                    else:
                        cand_set = gt_list + neg_list[: max(0, topn - len(gt_list))]
                labels = torch.tensor([1.0 if int(cid) in gt_ids else 0.0 for cid in cand_set], device=device, dtype=torch.float32)
                if labels.sum().item() <= 0.5:
                    skipped_pos0 += 1
                    continue

                seq_ids, seq_ts = _build_anchor_neighbor_sequence(
                    neighbor_sampler=neighbor_sampler,
                    anchor_ids=anchor_ids,
                    ts_query=float(ts_query),
                    max_node_id=int(max_node_id),
                    num_neighbors=int(args.num_neighbors),
                    per_anchor_topn=int(args.per_anchor_topn),
                    max_seq_length=int(args.max_seq_length),
                )
                src_seq = torch.from_numpy(seq_ids).view(1, -1).to(device=device, dtype=torch.long)
                src_seq_len = torch.tensor([int((seq_ids > 0).sum())], device=device, dtype=torch.long)
                src_ts = torch.from_numpy(seq_ts).view(1, -1).to(device=device, dtype=torch.float32)
                cur_t = torch.tensor([float(ts_query)], device=device, dtype=torch.float32)
                dst = torch.tensor(cand_set, device=device, dtype=torch.long).view(1, -1)
                dst_last_update = cur_t.view(1, 1).repeat(1, dst.size(1))
                logits = model(src_seq, src_seq_len, src_ts, cur_t, test_dst=dst, dst_last_update_times=dst_last_update).view(-1)
                loss = _pairwise_margin_ranking_loss(logits=logits, labels=labels, margin=float(args.margin))
                if torch.isfinite(loss).item():
                    batch_loss = batch_loss + loss
                    used += 1

            if used == 0:
                continue
            batch_loss = batch_loss / float(used)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()
            losses.append(float(batch_loss.detach().cpu().item()))

        # Eval
        model.eval()
        by_repo_hits: Dict[str, Dict[int, List[float]]] = {}
        by_repo_pool_hits: Dict[str, Dict[int, List[float]]] = {}
        for ex in eval_issues:
            built = build_issue_inputs(ex)
            if built is None:
                continue
            ts_query, anchor_ids, gt_ids = built
            cand_ids = _build_candidate_pool_no_future(
                neighbor_sampler=neighbor_sampler,
                anchor_ids=anchor_ids,
                ts_query=float(ts_query),
                max_node_id=int(max_node_id),
                num_neighbors=int(args.num_neighbors),
                per_anchor_topn=int(args.per_anchor_topn),
            )
            if not cand_ids:
                continue
            if int(args.cand_topn) > 0 and len(cand_ids) > int(args.cand_topn):
                cand_ids = cand_ids[: int(args.cand_topn)]

            pool_hit = _eval_hit_at_k(ranked_ids=cand_ids, gt_ids=set(gt_ids), ks=ks_pool)
            repo_pool_hits = by_repo_pool_hits.setdefault(ex.repo, {k: [] for k in ks_pool})
            for k in ks_pool:
                repo_pool_hits[int(k)].append(float(pool_hit[int(k)]))

            seq_ids, seq_ts = _build_anchor_neighbor_sequence(
                neighbor_sampler=neighbor_sampler,
                anchor_ids=anchor_ids,
                ts_query=float(ts_query),
                max_node_id=int(max_node_id),
                num_neighbors=int(args.num_neighbors),
                per_anchor_topn=int(args.per_anchor_topn),
                max_seq_length=int(args.max_seq_length),
            )
            src_seq = torch.from_numpy(seq_ids).view(1, -1).to(device=device, dtype=torch.long)
            src_seq_len = torch.tensor([int((seq_ids > 0).sum())], device=device, dtype=torch.long)
            src_ts = torch.from_numpy(seq_ts).view(1, -1).to(device=device, dtype=torch.float32)
            cur_t = torch.tensor([float(ts_query)], device=device, dtype=torch.float32)
            dst = torch.tensor(cand_ids, device=device, dtype=torch.long).view(1, -1)
            dst_last_update = cur_t.view(1, 1).repeat(1, dst.size(1))
            logits = model(src_seq, src_seq_len, src_ts, cur_t, test_dst=dst, dst_last_update_times=dst_last_update).view(-1)
            order = torch.argsort(logits, descending=True).detach().cpu().tolist()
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
            ckpt_out = run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt"
            torch.save({"epoch": int(epoch), "model": model.state_dict(), "optim": optim.state_dict(), "args": vars(args)}, ckpt_out)

        if float(score) > float(best_score):
            best_score = float(score)
            best_epoch = int(epoch)
            torch.save({"epoch": int(epoch), "model": model.state_dict(), "args": vars(args)}, run_dir / "checkpoints" / "best.pt")
            if bool(args.dump_candidates):
                for repo in sorted(eval_repos):
                    dump_candidates_for_repo(repo, run_dir / "dumped_candidates" / f"{repo}.jsonl")

    (run_dir / "BEST.json").write_text(json.dumps({"best_score": float(best_score), "best_epoch": int(best_epoch)}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] best_epoch={best_epoch} best_score={best_score:.6f} run_dir={run_dir}")


if __name__ == "__main__":
    main()
