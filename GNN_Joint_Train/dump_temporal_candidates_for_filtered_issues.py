#!/usr/bin/env python3
"""
Dump temporal candidates for GREPO filtered issues using a DyGLib temporal model (CRAFT or DyGFormer).

This is for the RepoGNN / `joint_train_arrange.py` track:
  - anchor_node.json uses 0-based pyggraph node ids
  - The DyGLib dataset is built from patch co-change events via
      `build_grepo_joint_cochange_dyglib_dataset.py`
    and assigns a separate 1-based DyGLib id-space.

Outputs JSONL per issue with 0-based `cand_ids` that can be consumed by
`joint_train_arrange.py` via `--temporal_candidates_dir`.

Safety: refuses to write under /data.
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch


def _ensure_not_data(path: Path) -> None:
    if str(path.resolve()).startswith("/data/"):
        raise ValueError(f"Refusing to write outputs under /data: {path}")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_jsonl(path: Path) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def _write_jsonl(path: Path, recs: Iterable[dict]) -> None:
    _ensure_not_data(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_filtered_issue_ids(filtered_dir: Path, repo: str) -> List[int]:
    pkl_path = filtered_dir / f"{repo}_filtered.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"filtered issue ids not found: {pkl_path}")
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"unexpected pkl format: {pkl_path} (expected dict)")
    train_ids = [int(x) for x in (obj.get("train_issue_ids") or [])]
    test_ids = [int(x) for x in (obj.get("test_issue_ids") or [])]
    return sorted(set(train_ids + test_ids))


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


def _load_id_mapping_for_repo(mapping_id2node_jsonl: Path, repo: str) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Returns:
      - orig_to_dyglib: orig_node_id(0-based) -> dyglib_node_id(1-based)
      - dyglib_to_orig: dyglib_node_id(1-based) -> orig_node_id(0-based)
    """
    orig_to_id: Dict[int, int] = {}
    id_to_orig: Dict[int, int] = {}
    for rec in _iter_jsonl(mapping_id2node_jsonl):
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


def _load_craft_model(
    *,
    dataset_path: Path,
    dataset_name: str,
    checkpoint_path: Path,
    device: str,
    num_neighbors: int,
    embedding_size: int,
    num_layers: int,
    num_heads: int,
    output_cat_time_intervals: bool,
    output_cat_repeat_times: bool,
    use_pos: bool,
    num_output_layer: int,
    sample_neighbor_strategy: str,
):
    import logging

    repo_root = Path(__file__).resolve().parents[1]
    craft_root = repo_root / "third_party" / "CRAFT"
    sys.path.insert(0, str(craft_root))
    from utils.DataLoader import get_link_prediction_data  # type: ignore
    from utils.utils import get_neighbor_sampler  # type: ignore
    from models.CRAFT import CRAFT  # type: ignore

    logger = logging.getLogger("craft_lp_dump")
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO)

    _, _, full_data, _, _, _, _, _, _ = get_link_prediction_data(
        dataset_name=str(dataset_name),
        dataset_path=str(dataset_path),
        use_edge_feat=False,
        use_node_feat=False,
        logger=logger,
    )
    neighbor_sampler = get_neighbor_sampler(
        data=full_data,
        sample_neighbor_strategy=str(sample_neighbor_strategy),
        time_scaling_factor=0.0,
        seed=1,
    )

    n_nodes = int(getattr(full_data, "max_node_id", 0))
    if n_nodes <= 0:
        raise ValueError("CRAFT: invalid full_data.max_node_id")

    craft = CRAFT(
        n_layers=int(num_layers),
        n_heads=int(num_heads),
        hidden_size=int(embedding_size),
        hidden_dropout_prob=0.1,
        attn_dropout_prob=0.1,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
        initializer_range=0.02,
        n_nodes=n_nodes,
        max_seq_length=int(num_neighbors),
        device=device,
        loss_type="BPR",
        use_pos=bool(use_pos),
        input_cat_time_intervals=False,
        output_cat_time_intervals=bool(output_cat_time_intervals),
        output_cat_repeat_times=bool(output_cat_repeat_times),
        num_output_layer=int(num_output_layer),
        emb_dropout_prob=0.1,
        skip_connection=False,
        text_embedding_tensor=None,
        graph_embedding_dim=int(embedding_size),
        freeze_text_embedding=True,
    ).to(device)

    state = torch.load(checkpoint_path, map_location=device)
    craft.load_state_dict(state)
    craft.eval()
    try:
        craft.set_min_idx(src_min_idx=1, dst_min_idx=1)
    except Exception:
        pass
    return craft, neighbor_sampler, int(n_nodes)


def _load_dyglib_model(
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

    # DyGLib assumes CWD under run_dir for relative processed_data paths.
    prev = Path.cwd()
    try:
        import os

        os.chdir(str(run_dir))
        node_raw_features, edge_raw_features, full_data, _, _, _, _, _ = get_link_prediction_data(
            dataset_name=dataset_name, val_ratio=0.15, test_ratio=0.15
        )
    finally:
        import os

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
    model.eval()
    try:
        max_node_id = int(max(int(full_data.src_node_ids.max()), int(full_data.dst_node_ids.max())))
    except Exception:
        max_node_id = int(getattr(full_data, "max_node_id", 0) or 0)
    return encoder, link_predictor, neighbor_sampler, max_node_id


@torch.no_grad()
def _dyglib_scores_max_anchor(
    *,
    encoder,
    link_predictor,
    anchor_ids: List[int],
    cand_ids: List[int],
    ts_query: float,
    batch_size: int,
) -> List[float]:
    if not anchor_ids or not cand_ids:
        return [0.0 for _ in cand_ids]
    a = np.asarray(anchor_ids, dtype=np.int64)
    c = np.asarray(cand_ids, dtype=np.int64)
    A = int(len(a))
    C = int(len(c))
    src = np.repeat(a, C)
    dst = np.tile(c, A)
    ts = np.full((len(src),), float(ts_query), dtype=np.float64)

    probs: List[float] = []
    for start in range(0, len(src), int(batch_size)):
        end = min(len(src), start + int(batch_size))
        s = src[start:end]
        d = dst[start:end]
        t = ts[start:end]
        se, de = encoder.compute_src_dst_node_temporal_embeddings(src_node_ids=s, dst_node_ids=d, node_interact_times=t)
        p = link_predictor(input_1=se, input_2=de).squeeze(dim=-1).sigmoid().detach().cpu().numpy().astype(np.float32)
        probs.extend(p.tolist())
    mat = np.asarray(probs, dtype=np.float32).reshape(A, C)
    out = np.max(mat, axis=0)
    return [float(x) for x in out.tolist()]


@torch.no_grad()
def _craft_scores_max_anchor(
    *,
    model,
    neighbor_sampler,
    anchor_ids: List[int],
    cand_ids: List[int],
    ts_query: float,
    num_neighbors: int,
    device: str,
    batch_size_dst: int,
) -> List[float]:
    if not anchor_ids or not cand_ids:
        return [0.0 for _ in cand_ids]
    cand = np.asarray(cand_ids, dtype=np.int64)

    # dst_last_update_time for candidates (match CRAFT eval utils).
    dst_last_neighbor, _, dst_last_update_time = neighbor_sampler.get_historical_neighbors_left(
        node_ids=cand,
        node_interact_times=np.full((len(cand),), float(ts_query), dtype=np.float64),
        num_neighbors=1,
    )
    dst_last_neighbor = np.asarray(dst_last_neighbor, dtype=np.int64).reshape(1, -1)
    dst_last_update_time = np.asarray(dst_last_update_time, dtype=np.float32).reshape(1, -1)
    dst_last_update_time[dst_last_neighbor == 0] = -100000.0
    dst_last_update_time_t = torch.from_numpy(dst_last_update_time).to(device)
    cand_t = torch.from_numpy(cand.reshape(1, -1)).to(device)

    all_scores = np.full((len(anchor_ids), len(cand_ids)), -1e9, dtype=np.float32)
    for a_i, aid in enumerate(anchor_ids):
        src_neighb_seq, _, src_neighb_times = neighbor_sampler.get_historical_neighbors_left(
            node_ids=np.array([int(aid)]),
            node_interact_times=np.array([float(ts_query)]),
            num_neighbors=int(num_neighbors),
        )
        src_neighb_seq = torch.from_numpy(np.asarray(src_neighb_seq, dtype=np.int64)).to(device)
        src_neighb_times = torch.from_numpy(np.asarray(src_neighb_times, dtype=np.float32)).to(device)
        src_len = (src_neighb_seq != 0).sum(dim=1).to(torch.long)
        src_len[src_len == 0] = 1
        cur_times = torch.tensor([float(ts_query)], dtype=torch.float32, device=device)

        for start in range(0, cand_t.shape[1], int(batch_size_dst)):
            end = min(cand_t.shape[1], start + int(batch_size_dst))
            logits = model.forward(
                src_neighb_seq=src_neighb_seq,
                src_neighb_seq_len=src_len,
                neighbors_interact_times=src_neighb_times,
                cur_times=cur_times,
                test_dst=cand_t[:, start:end],
                dst_last_update_times=dst_last_update_time_t[:, start:end],
            )
            scores = logits.squeeze(0).squeeze(-1).detach().cpu().numpy().astype(np.float32)
            all_scores[a_i, start:end] = scores

    out = np.max(all_scores, axis=0)
    return [float(x) for x in out.tolist()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Dump temporal candidates (CRAFT/DyGFormer) for filtered issues (per repo).")
    ap.add_argument("--repo", type=str, default="", help="Single repo name (ignored when --repos_file is set).")
    ap.add_argument("--repos_file", type=str, default="", help="Optional file with one repo per line.")
    ap.add_argument("--filtered_issue_ids_dir", type=str, required=True)
    ap.add_argument("--anchor_root", type=str, default=os.environ.get("ANCHOR_ROOT"))
    ap.add_argument("--anchor_json_name", type=str, default="anchor_node.json")
    ap.add_argument("--anchors_fallback_json_name", type=str, default="anchor_node.json")
    ap.add_argument("--disable_inferer_anchors", action=argparse.BooleanOptionalAction, default=False)

    ap.add_argument("--dyglib_run_dir", type=str, required=True, help="Run dir with processed_data/ + mapping/ built by our dataset builder.")
    ap.add_argument("--dataset_name", type=str, default="myket")
    ap.add_argument("--temporal_model_name", type=str, default="CRAFT", choices=["CRAFT", "DyGFormer", "TGAT"])
    ap.add_argument("--checkpoint_path", type=str, required=True)

    ap.add_argument("--output_jsonl", type=str, default="", help="Output JSONL path (single-repo mode).")
    ap.add_argument("--output_dir", type=str, default="", help="Output directory for per-repo JSONLs (multi-repo mode).")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--time_key", type=str, default="issue_time", choices=["issue_time"])

    ap.add_argument("--anchor_topn", type=int, default=10)
    ap.add_argument("--per_anchor_topn", type=int, default=50)
    ap.add_argument("--temporal_topn", type=int, default=200)

    # Candidate generation: neighbor sampler history window
    ap.add_argument("--num_neighbors", type=int, default=30)
    ap.add_argument("--neighbor_strategy", type=str, default="recent", choices=["uniform", "recent", "time_interval_aware"])

    # CRAFT scoring
    ap.add_argument("--batch_size_dst", type=int, default=2048)
    ap.add_argument("--embedding_size", type=int, default=64)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--num_heads", type=int, default=2)
    ap.add_argument("--output_cat_time_intervals", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--output_cat_repeat_times", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use_pos", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--num_output_layer", type=int, default=2)

    # DyGFormer/TGAT scoring
    ap.add_argument("--dyg_batch_size", type=int, default=8192)
    ap.add_argument("--time_feat_dim", type=int, default=64)
    ap.add_argument("--channel_embedding_dim", type=int, default=64)
    ap.add_argument("--patch_size", type=int, default=1)
    ap.add_argument("--dyg_num_layers", type=int, default=2)
    ap.add_argument("--dyg_num_heads", type=int, default=2)
    ap.add_argument("--max_input_sequence_length", type=int, default=64)
    ap.add_argument("--trainable_node_raw_features", action=argparse.BooleanOptionalAction, default=False)

    args = ap.parse_args()

    if not args.anchor_root:
        raise ValueError("Missing --anchor_root (or set env var ANCHOR_ROOT)")

    repos: List[str] = []
    if str(args.repos_file).strip():
        p = Path(args.repos_file).expanduser().resolve()
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                repos.append(line)
    else:
        if not str(args.repo).strip():
            raise ValueError("must set --repo or --repos_file")
        repos = [str(args.repo).strip()]

    filtered_dir = Path(args.filtered_issue_ids_dir).expanduser().resolve()
    anchor_root = Path(args.anchor_root).expanduser().resolve()
    run_dir = Path(args.dyglib_run_dir).expanduser().resolve()
    mapping_id2node = run_dir / "mapping" / "id2node.jsonl"
    if not mapping_id2node.exists():
        raise FileNotFoundError(f"missing mapping file: {mapping_id2node}")

    device = str(args.device)

    # Load temporal model once.
    temporal_name = str(args.temporal_model_name)
    if temporal_name == "CRAFT":
        model, neighbor_sampler, max_node_id = _load_craft_model(
            dataset_path=run_dir / "processed_data",
            dataset_name=str(args.dataset_name),
            checkpoint_path=Path(args.checkpoint_path).expanduser().resolve(),
            device=device,
            num_neighbors=int(args.num_neighbors),
            embedding_size=int(args.embedding_size),
            num_layers=int(args.num_layers),
            num_heads=int(args.num_heads),
            output_cat_time_intervals=bool(args.output_cat_time_intervals),
            output_cat_repeat_times=bool(args.output_cat_repeat_times),
            use_pos=bool(args.use_pos),
            num_output_layer=int(args.num_output_layer),
            sample_neighbor_strategy=str(args.neighbor_strategy),
        )
        dyg_encoder = dyg_link = None
        dyg_neighbor = None
        dyg_max_node_id = max_node_id
    else:
        dyg_encoder, dyg_link, dyg_neighbor, dyg_max_node_id = _load_dyglib_model(
            run_dir=run_dir,
            dataset_name=str(args.dataset_name),
            checkpoint_path=Path(args.checkpoint_path).expanduser().resolve(),
            model_name=temporal_name,
            device=device,
            time_feat_dim=int(args.time_feat_dim),
            channel_embedding_dim=int(args.channel_embedding_dim),
            patch_size=int(args.patch_size),
            num_layers=int(args.dyg_num_layers),
            num_heads=int(args.dyg_num_heads),
            max_input_sequence_length=int(args.max_input_sequence_length),
            neighbor_strategy=str(args.neighbor_strategy),
            trainable_node_raw_features=bool(args.trainable_node_raw_features),
        )
        model = None
        neighbor_sampler = dyg_neighbor
        max_node_id = dyg_max_node_id

    def iter_recs(repo: str) -> Iterable[dict]:
        orig_to_id, id_to_orig = _load_id_mapping_for_repo(mapping_id2node, repo)
        anchor_path = anchor_root / repo / str(args.anchor_json_name)
        if not anchor_path.exists():
            raise FileNotFoundError(f"anchor json not found: {anchor_path}")
        anchor = _load_json(anchor_path)
        fallback_path = anchor_root / repo / str(args.anchors_fallback_json_name)
        anchor_fallback = _load_json(fallback_path) if fallback_path.exists() else {}

        issue_ids = _load_filtered_issue_ids(filtered_dir, repo)
        for issue_id in issue_ids:
            a = anchor.get(str(issue_id))
            if not isinstance(a, dict):
                a = anchor_fallback.get(str(issue_id))
            if not isinstance(a, dict):
                continue

            ts = a.get(str(args.time_key))
            if ts is None:
                continue
            try:
                ts_query = float(ts)
            except Exception:
                continue

            extractor = [int(x) for x in (a.get("extractor_anchor_nodes") or []) if x is not None]
            inferer = [] if bool(args.disable_inferer_anchors) else _flatten_inferer(a.get("inferer_anchor_nodes") or [])
            anchor_orig = extractor + inferer
            if not anchor_orig:
                continue

            # Map to dyglib ids (1-based) using our mapping; cap anchors for speed.
            anchor_ids: List[int] = []
            seen = set()
            for oid in anchor_orig:
                if oid in seen:
                    continue
                seen.add(int(oid))
                did = orig_to_id.get(int(oid))
                if did is None:
                    continue
                if 0 < did <= int(max_node_id):
                    anchor_ids.append(int(did))
                if len(anchor_ids) >= int(args.anchor_topn):
                    break
            if not anchor_ids:
                continue

            # Candidate pool via neighbor sampler (historical neighbors <= ts_query)
            cand_set: set[int] = set()
            for aid in anchor_ids:
                try:
                    # CRAFT NeighborSampler uses get_historical_neighbors_left(); DyGLib NeighborSampler uses
                    # get_historical_neighbors(). They are equivalent for our "no-future neighbors" pool.
                    if hasattr(neighbor_sampler, "get_historical_neighbors_left"):
                        neigh_seq, _, neigh_ts = neighbor_sampler.get_historical_neighbors_left(  # type: ignore[attr-defined]
                            node_ids=np.array([int(aid)]),
                            node_interact_times=np.array([float(ts_query)]),
                            num_neighbors=int(getattr(neighbor_sampler, "num_neighbors", int(args.num_neighbors))),
                        )
                    else:
                        neigh_seq, _, neigh_ts = neighbor_sampler.get_historical_neighbors(  # type: ignore[attr-defined]
                            node_ids=np.array([int(aid)]),
                            node_interact_times=np.array([float(ts_query)]),
                            num_neighbors=int(getattr(neighbor_sampler, "num_neighbors", int(args.num_neighbors))),
                        )
                except Exception:
                    continue
                neigh_ids = list(map(int, np.asarray(neigh_seq).reshape(-1).tolist()))
                neigh_ts_flat = list(map(float, np.asarray(neigh_ts).reshape(-1).tolist()))
                pairs = [(nid, t) for nid, t in zip(neigh_ids, neigh_ts_flat) if nid > 0]
                pairs.sort(key=lambda x: x[1], reverse=True)
                kept = 0
                for nid, _t in pairs:
                    if nid <= 0 or nid > int(max_node_id):
                        continue
                    if nid in cand_set:
                        continue
                    cand_set.add(int(nid))
                    kept += 1
                    if kept >= int(args.per_anchor_topn):
                        break

            cand_ids = sorted(cand_set)
            if not cand_ids:
                continue

            if temporal_name == "CRAFT":
                scores = _craft_scores_max_anchor(
                    model=model,
                    neighbor_sampler=neighbor_sampler,
                    anchor_ids=anchor_ids,
                    cand_ids=cand_ids,
                    ts_query=float(ts_query),
                    num_neighbors=int(args.num_neighbors),
                    device=device,
                    batch_size_dst=int(args.batch_size_dst),
                )
            else:
                scores = _dyglib_scores_max_anchor(
                    encoder=dyg_encoder,
                    link_predictor=dyg_link,
                    anchor_ids=anchor_ids,
                    cand_ids=cand_ids,
                    ts_query=float(ts_query),
                    batch_size=int(args.dyg_batch_size),
                )

            pairs2 = list(zip(cand_ids, scores))
            pairs2.sort(key=lambda x: x[1], reverse=True)
            top_pairs = pairs2[: int(args.temporal_topn)]

            # Convert dyglib candidate ids back to 0-based orig ids.
            cand_orig_ids: List[int] = []
            cand_scores: List[float] = []
            for did, sc in top_pairs:
                oid = id_to_orig.get(int(did))
                if oid is None:
                    continue
                cand_orig_ids.append(int(oid))
                cand_scores.append(float(sc))

            yield {
                "repo": repo,
                "issue_id": int(issue_id),
                "ts_query": float(ts_query),
                "anchor_orig_ids": [int(x) for x in anchor_orig[: int(args.anchor_topn)]],
                "anchor_ids": [int(x) for x in anchor_ids],
                "cand_ids": cand_orig_ids,
                "cand_scores": cand_scores,
                "temporal_model": temporal_name,
                "dataset": str(args.dataset_name),
            }

    if len(repos) > 1:
        if not str(args.output_dir).strip():
            raise ValueError("--repos_file requires --output_dir")
        out_dir = Path(args.output_dir).expanduser().resolve()
        _ensure_not_data(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for repo in repos:
            out_path = out_dir / f"{repo}.jsonl"
            _write_jsonl(out_path, iter_recs(repo))
            print(f"[DONE] wrote: {out_path}")
        return

    # single repo mode
    repo = repos[0]
    if not str(args.output_jsonl).strip():
        raise ValueError("single-repo mode requires --output_jsonl")
    out_path = Path(args.output_jsonl).expanduser().resolve()
    _write_jsonl(out_path, iter_recs(repo))
    print(f"[DONE] wrote: {out_path}")


if __name__ == "__main__":
    main()
