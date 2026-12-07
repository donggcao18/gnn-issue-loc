#!/usr/bin/env python3
"""
Issue-conditioned temporal retriever (IC-Temporal Retriever).

Core change vs. standard temporal link prediction:
  - Supervision is *bug localization*: positives are `patch_related_node_ids` (GT nodes)
  - Query is an *issue*: (issue_time, anchor set) and history is restricted to <= issue_time (no-future)
  - Output is a ranked list of candidate nodes for bug localization (Top-N nodes), not predicted edges.

This implementation reuses a DyGLib temporal encoder (DyGFormer/TGAT) + a pairwise scorer,
but trains it on the retrieval objective above.

Outputs:
  - checkpoints: <run_dir>/checkpoints/*.pt
  - epoch eval:  <run_dir>/eval/epoch_XXX.json
  - (optional) dumped candidates (jsonl per repo): <run_dir>/dumped_candidates/*.jsonl

Safety: writes under $RUN_ROOT if set, otherwise ./runs.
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
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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


def _pairwise_margin_ranking_loss(
    *,
    logits: torch.Tensor,  # [C]
    labels: torch.Tensor,  # [C] in {0,1}
    margin: float,
) -> torch.Tensor:
    pos = logits[labels > 0.5]
    neg = logits[labels < 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        # Important: returning a plain constant breaks `backward()` when the whole batch
        # contains only such degenerate samples (no pos or no neg). Use a zero value
        # that is connected to the graph so backward is always safe.
        return logits.sum() * 0.0
    # softplus(neg - pos + margin)
    diff = neg.unsqueeze(0) - pos.unsqueeze(1) + float(margin)
    return F.softplus(diff).mean()


@dataclass(frozen=True)
class IssueExample:
    repo: str
    issue_id: int


def _load_dyglib_lp_model(
    *,
    run_dir: Path,
    dataset_name: str,
    checkpoint_path: Path,
    model_name: str,
    device: str,
    time_feat_dim: int,
    channel_embedding_dim: int,
    patch_size: int,
    num_layers: int,
    num_heads: int,
    max_input_sequence_length: int,
    neighbor_strategy: str,
    trainable_node_raw_features: bool,
):
    repo_root = Path(__file__).resolve().parents[1]
    dyglib_root = repo_root / "third_party" / "DyGLib"
    sys.path.insert(0, str(dyglib_root))
    from utils.DataLoader import get_link_prediction_data  # type: ignore
    from utils.utils import get_neighbor_sampler  # type: ignore
    from models.DyGFormer import DyGFormer  # type: ignore
    from models.TGAT import TGAT  # type: ignore
    from models.modules import MergeLayer  # type: ignore

    prev = Path.cwd()
    try:
        os.chdir(str(run_dir))
        node_raw_features, edge_raw_features, full_data, _, _, _, _, _ = get_link_prediction_data(
            dataset_name=str(dataset_name), val_ratio=0.15, test_ratio=0.15
        )
    finally:
        os.chdir(str(prev))

    neighbor_sampler = get_neighbor_sampler(
        data=full_data,
        sample_neighbor_strategy=neighbor_strategy,
        time_scaling_factor=0.0,
        seed=1,
    )

    model_name = str(model_name)
    if model_name == "DyGFormer":
        encoder = DyGFormer(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=neighbor_sampler,
            time_feat_dim=int(time_feat_dim),
            channel_embedding_dim=int(channel_embedding_dim),
            patch_size=int(patch_size),
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            dropout=0.1,
            max_input_sequence_length=int(max_input_sequence_length),
            device=device,
        ).to(device)
    elif model_name == "TGAT":
        encoder = TGAT(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=neighbor_sampler,
            time_feat_dim=int(time_feat_dim),
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            dropout=0.1,
            device=device,
        ).to(device)
    else:
        raise ValueError(f"Unsupported model_name={model_name} (supported: DyGFormer, TGAT)")

    feat_dim = int(getattr(encoder, "node_feat_dim", node_raw_features.shape[1]))
    link_predictor = MergeLayer(input_dim1=feat_dim, input_dim2=feat_dim, hidden_dim=feat_dim, output_dim=1).to(device)

    model = torch.nn.ModuleList([encoder, link_predictor]).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    needs_trainable = bool(trainable_node_raw_features) or any(str(k).endswith("node_raw_features") for k in state.keys())
    if needs_trainable and model_name in {"DyGFormer", "TGAT"} and not isinstance(getattr(encoder, "node_raw_features", None), torch.nn.Parameter):
        encoder.node_raw_features = torch.nn.Parameter(encoder.node_raw_features)
    model.load_state_dict(state)
    model.train()

    try:
        max_node_id = int(max(int(full_data.src_node_ids.max()), int(full_data.dst_node_ids.max())))
    except Exception:
        max_node_id = int(getattr(full_data, "max_node_id", 0) or 0)
    return encoder, link_predictor, neighbor_sampler, max_node_id


def _score_candidates_max_anchor_logits(
    *,
    encoder,
    link_predictor,
    anchor_ids: List[int],
    cand_ids: List[int],
    ts_query: float,
    batch_size_pairs: int,
) -> torch.Tensor:
    if not anchor_ids or not cand_ids:
        return torch.zeros((len(cand_ids),), device=next(link_predictor.parameters()).device, dtype=torch.float32)
    a = np.asarray(anchor_ids, dtype=np.int64)
    c = np.asarray(cand_ids, dtype=np.int64)
    A = int(len(a))
    C = int(len(c))
    src = np.repeat(a, C)
    dst = np.tile(c, A)
    ts = np.full((len(src),), float(ts_query), dtype=np.float64)

    out_logits: List[torch.Tensor] = []
    for start in range(0, len(src), int(batch_size_pairs)):
        end = min(len(src), start + int(batch_size_pairs))
        s = src[start:end]
        d = dst[start:end]
        t = ts[start:end]
        se, de = encoder.compute_src_dst_node_temporal_embeddings(src_node_ids=s, dst_node_ids=d, node_interact_times=t)
        lg = link_predictor(input_1=se, input_2=de).squeeze(dim=-1)
        out_logits.append(lg)
    logits = torch.cat(out_logits, dim=0).view(A, C)
    return logits.max(dim=0).values  # [C]


def _eval_hit_at_k(
    *,
    ranked_ids: Sequence[int],
    gt_ids: set[int],
    ks: Sequence[int],
) -> Dict[int, float]:
    out: Dict[int, float] = {}
    if not gt_ids:
        return {int(k): 0.0 for k in ks}
    for k in ks:
        topk = set(ranked_ids[: int(k)])
        out[int(k)] = float(len(topk & gt_ids)) / float(len(gt_ids))
    return out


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
    ap.add_argument("--model_name", type=str, default="DyGFormer")

    ap.add_argument("--neighbor_strategy", type=str, default="uniform")
    ap.add_argument("--num_neighbors", type=int, default=20)
    ap.add_argument("--anchor_topn", type=int, default=20)
    ap.add_argument("--per_anchor_topn", type=int, default=50)
    ap.add_argument("--cand_topn", type=int, default=200)

    ap.add_argument("--batch_size_pairs", type=int, default=8192)
    ap.add_argument("--batch_size_issues", type=int, default=4)
    ap.add_argument("--max_train_issues_per_epoch", type=int, default=0)

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--margin", type=float, default=1.0)

    ap.add_argument("--time_feat_dim", type=int, default=64)
    ap.add_argument("--channel_embedding_dim", type=int, default=64)
    ap.add_argument("--patch_size", type=int, default=1)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--num_heads", type=int, default=2)
    ap.add_argument("--max_input_sequence_length", type=int, default=64)
    ap.add_argument("--trainable_node_raw_features", action=argparse.BooleanOptionalAction, default=False)

    ap.add_argument("--dump_candidates", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--dump_candidates_split",
        type=str,
        default="test",
        choices=["test", "train", "all"],
        help="When dumping candidates for eval repos, dump which issue split: test/train/all.",
    )
    ap.add_argument("--dump_candidates_topn", type=int, default=400)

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
        run_dir = (run_root / "gnn_temporal" / f"ic_retriever_{str(args.model_name).lower()}_{_now_tag()}").resolve()
    _ensure_not_data(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "eval").mkdir(exist_ok=True)
    if bool(args.dump_candidates):
        (run_dir / "dumped_candidates").mkdir(exist_ok=True)

    # Persist args for reproducibility.
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    repos = _read_lines(Path(args.repos_file).expanduser().resolve())
    eval_repos = set(_read_lines(Path(args.eval_repos_file).expanduser().resolve()))

    filtered_dir = Path(args.filtered_issue_ids_dir).expanduser().resolve()
    anchor_root = Path(args.anchor_root).expanduser().resolve()

    dyglib_run_dir = Path(args.dyglib_run_dir).expanduser().resolve()
    mapping_id2node = dyglib_run_dir / "mapping" / "id2node.jsonl"
    if not mapping_id2node.exists():
        raise FileNotFoundError(f"missing mapping file: {mapping_id2node}")

    device = str(args.device)

    encoder, link_predictor, neighbor_sampler, max_node_id = _load_dyglib_lp_model(
        run_dir=dyglib_run_dir,
        dataset_name=str(args.dataset_name),
        checkpoint_path=Path(args.checkpoint_path).expanduser().resolve(),
        model_name=str(args.model_name),
        device=device,
        time_feat_dim=int(args.time_feat_dim),
        channel_embedding_dim=int(args.channel_embedding_dim),
        patch_size=int(args.patch_size),
        num_layers=int(args.num_layers),
        num_heads=int(args.num_heads),
        max_input_sequence_length=int(args.max_input_sequence_length),
        neighbor_strategy=str(args.neighbor_strategy),
        trainable_node_raw_features=bool(args.trainable_node_raw_features),
    )

    optim = torch.optim.AdamW(list(encoder.parameters()) + list(link_predictor.parameters()), lr=float(args.lr), weight_decay=float(args.weight_decay))

    # Build training set.
    train_issues: List[IssueExample] = []
    eval_issues: List[IssueExample] = []
    anchor_cache: Dict[str, dict] = {}

    for repo in repos:
        tr_ids, te_ids = _load_filtered_issue_splits(filtered_dir, repo)
        if bool(args.exclude_eval_repos_from_train) and repo in eval_repos:
            # keep eval issues, but do not train on this repo
            eval_issues.extend(IssueExample(repo=repo, issue_id=int(i)) for i in te_ids)
            continue
        train_issues.extend(IssueExample(repo=repo, issue_id=int(i)) for i in tr_ids)
        if repo in eval_repos:
            eval_issues.extend(IssueExample(repo=repo, issue_id=int(i)) for i in te_ids)

    if not train_issues:
        raise ValueError("empty train_issues (check repos_file / filtered ids / exclude flags)")
    if not eval_issues:
        raise ValueError("empty eval_issues (check eval_repos_file / filtered ids)")

    print(f"[IC] run_dir={run_dir}")
    print(f"[IC] train_issues={len(train_issues)} eval_issues={len(eval_issues)} (eval repos={len(eval_repos)})")

    best_score = -1e9
    best_epoch = -1

    ks = [1, 5, 10, 20]
    ks_pool = sorted(set(ks + [50, 100, 200, 400]))
    weights = {1: float(args.metric_w1), 5: float(args.metric_w5), 10: float(args.metric_w10), 20: float(args.metric_w20)}

    def load_anchor(repo: str) -> dict:
        if repo not in anchor_cache:
            anchor_cache[repo] = _load_anchor_json(anchor_root, repo)
        return anchor_cache[repo]

    def get_mappings(repo: str) -> Tuple[Dict[int, int], Dict[int, int]]:
        # small per-repo cache
        key = f"{repo}__mapping"
        if key not in anchor_cache:
            o2d, d2o = _load_id_mapping_for_repo(mapping_id2node, repo)
            anchor_cache[key] = {"o2d": o2d, "d2o": d2o}
        obj = anchor_cache[key]
        return obj["o2d"], obj["d2o"]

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
        # anchors (dyglib, 1-based)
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

        # gt set (dyglib ids)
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
                    continue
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
                    # keep deterministic order
                    cand_ids = cand_ids[: int(args.cand_topn)]
                logits = _score_candidates_max_anchor_logits(
                    encoder=encoder,
                    link_predictor=link_predictor,
                    anchor_ids=anchor_ids,
                    cand_ids=cand_ids,
                    ts_query=float(ts_query),
                    batch_size_pairs=int(args.batch_size_pairs),
                )
                pairs = list(zip(cand_ids, logits.detach().cpu().tolist()))
                pairs.sort(key=lambda x: x[1], reverse=True)
                top_pairs = pairs[: int(args.dump_candidates_topn)]
                out_orig_ids: List[int] = []
                out_scores: List[float] = []
                for did, sc in top_pairs:
                    oid = d2o.get(int(did))
                    if oid is None:
                        continue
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
                    "temporal_model": f"IC-{str(args.model_name)}",
                    "dataset": str(args.dataset_name),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    for epoch in range(1, int(args.epochs) + 1):
        encoder.train()
        link_predictor.train()
        random.shuffle(train_issues)

        train_subset = train_issues
        if int(args.max_train_issues_per_epoch) > 0:
            train_subset = train_subset[: int(args.max_train_issues_per_epoch)]

        losses: List[float] = []
        skipped_pos0 = 0
        skipped_empty = 0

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
                # Keep pool bounded, but ensure GT nodes are kept so training won't degenerate
                # into "no positives in pool" purely due to truncation.
                cand_topn = int(args.cand_topn)
                if cand_topn > 0 and len(cand_ids) > cand_topn:
                    cand_ids = cand_ids[:cand_topn]
                gt_list = [int(x) for x in sorted(gt_ids) if 0 < int(x) <= int(max_node_id)]
                neg_list = [int(x) for x in cand_ids if int(x) not in gt_ids]
                cand_ids = gt_list + neg_list
                if cand_topn > 0 and len(cand_ids) > cand_topn:
                    if len(gt_list) >= cand_topn:
                        cand_ids = gt_list[:cand_topn]
                    else:
                        cand_ids = gt_list + neg_list[: max(0, cand_topn - len(gt_list))]

                labels = torch.tensor([1.0 if int(cid) in gt_ids else 0.0 for cid in cand_ids], device=device, dtype=torch.float32)
                if labels.sum().item() < 0.5:
                    skipped_pos0 += 1
                    continue
                logits = _score_candidates_max_anchor_logits(
                    encoder=encoder,
                    link_predictor=link_predictor,
                    anchor_ids=anchor_ids,
                    cand_ids=cand_ids,
                    ts_query=float(ts_query),
                    batch_size_pairs=int(args.batch_size_pairs),
                )
                loss = _pairwise_margin_ranking_loss(logits=logits, labels=labels, margin=float(args.margin))
                if torch.isfinite(loss).item():
                    batch_loss = batch_loss + loss
                    used += 1
            if used == 0:
                continue
            batch_loss = batch_loss / float(used)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(link_predictor.parameters()), max_norm=1.0)
            optim.step()
            losses.append(float(batch_loss.detach().cpu().item()))

        # Eval
        encoder.eval()
        link_predictor.eval()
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

            logits = _score_candidates_max_anchor_logits(
                encoder=encoder,
                link_predictor=link_predictor,
                anchor_ids=anchor_ids,
                cand_ids=cand_ids,
                ts_query=float(ts_query),
                batch_size_pairs=int(args.batch_size_pairs),
            )
            order = torch.argsort(logits, descending=True).detach().cpu().tolist()
            ranked = [int(cand_ids[i]) for i in order]
            hit = _eval_hit_at_k(ranked_ids=ranked, gt_ids=set(gt_ids), ks=ks)
            repo_hits = by_repo_hits.setdefault(ex.repo, {k: [] for k in ks})
            for k in ks:
                repo_hits[int(k)].append(float(hit[int(k)]))

        # Aggregate (weighted by issues count for "Average")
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
            "train_loss_p50": float(np.median(losses)) if losses else None,
            "train_batches": int(len(losses)),
            "skipped_pos0": int(skipped_pos0),
            "skipped_empty": int(skipped_empty),
            "by_repo_hit": {r: {str(k): float(v[k]) for k in ks} for r, v in repo_rows.items()},
            "pool_by_repo_hit": {r: {str(k): float(v[k]) for k in ks_pool} for r, v in pool_repo_rows.items()},
        }
        (run_dir / "eval" / f"epoch_{epoch:03d}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EVAL] epoch={epoch:03d} score={score:.6f} avg@10={avg_row[10]:.4f} loss_mean={(np.mean(losses) if losses else None)}")

        ckpt_path = run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt"
        torch.save(
            {
                "epoch": int(epoch),
                "encoder": encoder.state_dict(),
                "link_predictor": link_predictor.state_dict(),
                "optim": optim.state_dict(),
                "args": vars(args),
                "best_score_so_far": float(best_score),
                "best_epoch_so_far": int(best_epoch),
            },
            ckpt_path,
        )

        if float(score) > float(best_score):
            best_score = float(score)
            best_epoch = int(epoch)
            torch.save(
                {"epoch": int(epoch), "encoder": encoder.state_dict(), "link_predictor": link_predictor.state_dict(), "args": vars(args)},
                run_dir / "checkpoints" / "best.pt",
            )

            if bool(args.dump_candidates):
                for repo in sorted(eval_repos):
                    out_path = run_dir / "dumped_candidates" / f"{repo}.jsonl"
                    dump_candidates_for_repo(repo, out_path)

    (run_dir / "BEST.json").write_text(
        json.dumps({"best_score": float(best_score), "best_epoch": int(best_epoch)}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] best_epoch={best_epoch} best_score={best_score:.6f} run_dir={run_dir}")


if __name__ == "__main__":
    main()
