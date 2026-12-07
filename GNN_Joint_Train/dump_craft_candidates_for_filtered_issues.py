#!/usr/bin/env python3
import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from datasets import load_from_disk


def _ensure_not_data(path: Path) -> None:
    if str(path.resolve()).startswith("/data/"):
        raise ValueError("Refusing to write outputs under /data. Use $RUN_ROOT or a local ./runs directory.")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_jsonl(path: Path, recs: Iterable[dict]) -> None:
    _ensure_not_data(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_filtered_issue_ids(filtered_dir: Path, repo: str) -> Tuple[List[int], List[int]]:
    pkl_path = filtered_dir / f"{repo}_filtered.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"filtered issue ids not found: {pkl_path}")
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"unexpected pkl format: {pkl_path} (expected dict)")
    train_ids = [int(x) for x in (obj.get("train_issue_ids") or [])]
    test_ids = [int(x) for x in (obj.get("test_issue_ids") or [])]
    return train_ids, test_ids


def _ts_to_epoch_seconds(ts: object) -> float:
    if ts is None:
        return 0.0
    # datasets stores datetime-like objects with `.timestamp()`
    try:
        return float(getattr(ts, "timestamp")())
    except Exception:
        pass
    try:
        return float(ts)  # type: ignore[arg-type]
    except Exception:
        return 0.0


def _load_pr_timestamps(pulldata_root: Path, repo: str, pr_numbers: Sequence[int]) -> Dict[int, float]:
    ds_path = pulldata_root / repo
    if not ds_path.exists():
        ds_path = pulldata_root / f"{repo}_postpro"
    if not ds_path.exists():
        raise FileNotFoundError(f"pulldata dataset not found for repo={repo} under {pulldata_root}")
    need = {int(x) for x in pr_numbers}
    ds = load_from_disk(str(ds_path))
    out: Dict[int, float] = {}
    for i in range(len(ds)):
        row = ds[i]
        try:
            pr = int(row.get("number") or 0)
        except Exception:
            continue
        if pr not in need:
            continue
        out[int(pr)] = _ts_to_epoch_seconds(row.get("timestamp"))
        if len(out) >= len(need):
            break
    return out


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
    ap = argparse.ArgumentParser(description="Dump CRAFT top-N candidates for filtered issues (per repo).")
    ap.add_argument("--repo", type=str, default="", help="Single repo name (ignored when --repos_file is set).")
    ap.add_argument("--repos_file", type=str, default="", help="Optional file with one repo per line.")
    ap.add_argument("--filtered_issue_ids_dir", type=str, required=True)
    ap.add_argument("--anchor_root", type=str, default=os.environ.get("ANCHOR_ROOT"))
    ap.add_argument("--anchor_json_name", type=str, default="agentless_anchor_node.json")
    ap.add_argument(
        "--anchors_fallback_json_name",
        type=str,
        default="anchor_node.json",
        help="Fallback anchor JSON when --anchor_json_name is missing an issue_id (default: anchor_node.json).",
    )
    ap.add_argument("--pulldata_root", type=str, default=os.environ.get("PULLDATA_ROOT"))

    ap.add_argument("--dyglib_run_dir", type=str, required=True)
    ap.add_argument("--dataset_name", type=str, default="myket")
    ap.add_argument("--checkpoint_path", type=str, required=True)

    ap.add_argument("--output_jsonl", type=str, default="", help="Output JSONL path (single-repo mode).")
    ap.add_argument("--output_dir", type=str, default="", help="Output directory for per-repo JSONLs (multi-repo mode).")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--anchor_topn", type=int, default=10)
    ap.add_argument("--per_anchor_topn", type=int, default=50)
    ap.add_argument("--craft_topn", type=int, default=200)
    ap.add_argument("--num_neighbors", type=int, default=30)
    ap.add_argument("--batch_size_dst", type=int, default=2048)
    ap.add_argument("--embedding_size", type=int, default=64)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--num_heads", type=int, default=2)
    ap.add_argument("--output_cat_time_intervals", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--output_cat_repeat_times", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use_pos", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--num_output_layer", type=int, default=2)
    ap.add_argument("--neighbor_strategy", type=str, default="recent", choices=["uniform", "recent", "time_interval_aware"])

    args = ap.parse_args()

    if not args.anchor_root:
        raise ValueError("Missing --anchor_root (or set env var ANCHOR_ROOT)")
    if not args.pulldata_root:
        raise ValueError("Missing --pulldata_root (or set env var PULLDATA_ROOT)")

    filtered_dir = Path(args.filtered_issue_ids_dir).expanduser().resolve()

    craft, neighbor_sampler, max_node_id = _load_craft_model(
        dataset_path=Path(args.dyglib_run_dir).expanduser().resolve() / "processed_data",
        dataset_name=str(args.dataset_name),
        checkpoint_path=Path(args.checkpoint_path).expanduser().resolve(),
        device=str(args.device),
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

    def iter_recs(
        repo: str,
        anchor: dict,
        anchor_fallback: dict,
        all_ids: Sequence[int],
        ts_by_pr: Dict[int, float],
    ) -> Iterable[dict]:
        for pr in all_ids:
            a = anchor.get(str(pr))
            if not isinstance(a, dict):
                a = anchor_fallback.get(str(pr))
            if not isinstance(a, dict):
                continue
            ts_query = ts_by_pr.get(int(pr))
            if ts_query is None:
                continue

            extractor = [int(x) for x in (a.get("extractor_anchor_nodes") or [])]
            inferer_raw = a.get("inferer_anchor_nodes") or []
            inferer: List[int] = []
            if isinstance(inferer_raw, list):
                for xs in inferer_raw:
                    if isinstance(xs, list):
                        inferer.extend([int(x) for x in xs])
            anchor_ids = [x for x in (extractor + inferer) if 0 < int(x) <= int(max_node_id)]
            # cap anchors for speed
            seen = set()
            uniq: List[int] = []
            for x in anchor_ids:
                if x in seen:
                    continue
                seen.add(x)
                uniq.append(int(x))
                if len(uniq) >= int(args.anchor_topn):
                    break
            anchor_ids = uniq

            cand_set: set[int] = set()
            for aid in anchor_ids:
                try:
                    neigh_seq, _, neigh_ts = neighbor_sampler.get_historical_neighbors_left(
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
            scores: List[float] = []
            if cand_ids and anchor_ids:
                scores = _craft_scores_max_anchor(
                    model=craft,
                    neighbor_sampler=neighbor_sampler,
                    anchor_ids=anchor_ids,
                    cand_ids=cand_ids,
                    ts_query=float(ts_query),
                    num_neighbors=int(args.num_neighbors),
                    device=str(args.device),
                    batch_size_dst=int(args.batch_size_dst),
                )
            pairs = list(zip(cand_ids, scores)) if scores else [(nid, 0.0) for nid in cand_ids]
            pairs.sort(key=lambda x: x[1], reverse=True)
            top_pairs = pairs[: int(args.craft_topn)]
            yield {
                "repo": repo,
                "issue_id": int(pr),
                "ts_query": float(ts_query),
                "anchor_ids": anchor_ids,
                "cand_ids": [int(nid) for nid, _s in top_pairs],
                "cand_scores": [float(s) for _nid, s in top_pairs],
            }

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

    pulldata_root = Path(args.pulldata_root).expanduser().resolve()
    anchor_root = Path(args.anchor_root).expanduser().resolve()

    if len(repos) > 1:
        if not str(args.output_dir).strip():
            raise ValueError("--repos_file requires --output_dir")
        out_dir = Path(args.output_dir).expanduser().resolve()
        _ensure_not_data(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for repo in repos:
            anchor_path = anchor_root / repo / str(args.anchor_json_name)
            if not anchor_path.exists():
                print(f"[skip] anchor json not found: {anchor_path}")
                continue
            anchor = _load_json(anchor_path)
            fallback_path = anchor_root / repo / str(args.anchors_fallback_json_name)
            anchor_fallback = _load_json(fallback_path) if fallback_path.exists() else {}
            train_ids, test_ids = _load_filtered_issue_ids(filtered_dir, repo)
            all_ids = sorted(set(train_ids + test_ids))
            ts_by_pr = _load_pr_timestamps(pulldata_root, repo, all_ids)
            out_path = out_dir / f"{repo}.jsonl"
            _write_jsonl(out_path, iter_recs(repo, anchor, anchor_fallback, all_ids, ts_by_pr))
            print(f"[DONE] wrote: {out_path}")
        return

    # single repo mode
    repo = repos[0]
    if not str(args.output_jsonl).strip():
        raise ValueError("single-repo mode requires --output_jsonl")
    anchor_path = anchor_root / repo / str(args.anchor_json_name)
    if not anchor_path.exists():
        raise FileNotFoundError(f"anchor json not found: {anchor_path}")
    anchor = _load_json(anchor_path)
    fallback_path = anchor_root / repo / str(args.anchors_fallback_json_name)
    anchor_fallback = _load_json(fallback_path) if fallback_path.exists() else {}
    train_ids, test_ids = _load_filtered_issue_ids(filtered_dir, repo)
    all_ids = sorted(set(train_ids + test_ids))
    ts_by_pr = _load_pr_timestamps(pulldata_root, repo, all_ids)
    out_path = Path(args.output_jsonl).expanduser().resolve()
    _write_jsonl(out_path, iter_recs(repo, anchor, anchor_fallback, all_ids, ts_by_pr))
    print(f"[DONE] wrote: {out_path}")


if __name__ == "__main__":
    main()
