#!/usr/bin/env python3
"""
Build a DyGLib-style temporal interaction dataset from GREPO's per-repo `anchor_node.json`.

Motivation:
  - RepoGNN graphs in <PYGGRAPH_ROOT>/*.timed.pt can be huge (millions of nodes/edges).
  - For continuous-time temporal models (CRAFT/DyGFormer in DyGLib), we instead build a co-change event stream
    from ground-truth patch nodes: `patch_related_node_ids` at `issue_time`.

Output format (DyGLib expects):
  <out_dir>/processed_data/<dataset_name>/ml_<dataset_name>.csv  (u,i,ts,label,idx)
  <out_dir>/processed_data/<dataset_name>/ml_<dataset_name>.npy      (edge feats; padding row 0)
  <out_dir>/processed_data/<dataset_name>/ml_<dataset_name>_node.npy (node feats; padding row 0)
  <out_dir>/mapping/id2node.jsonl  (node_id -> repo + orig_node_id)
  <out_dir>/mapping/repo_ranges.json
  <out_dir>/build_stats.json

Safety:
  - Refuses to write anything under /data (read-only is fine).
"""

import argparse
import json
import os
import pickle
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


def _ensure_not_data(path: Path) -> None:
    if str(path.resolve()).startswith("/data/"):
        raise ValueError(f"Refusing to write outputs under /data: {path}")


def _safe_mkdir(path: Path) -> None:
    _ensure_not_data(path)
    path.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: object) -> None:
    _ensure_not_data(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    _ensure_not_data(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_lines(path: Path) -> List[str]:
    out: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line)
    return out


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


def _pairs_sampled(nodes: List[int], max_pairs: int, rng: random.Random) -> List[Tuple[int, int]]:
    if len(nodes) < 2:
        return []
    pairs: List[Tuple[int, int]] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            pairs.append((nodes[i], nodes[j]))
    if max_pairs > 0 and len(pairs) > max_pairs:
        rng.shuffle(pairs)
        pairs = pairs[:max_pairs]
    return pairs


@dataclass(frozen=True)
class NodeKey:
    repo: str
    orig_node_id: int  # 0-based GREPO pyggraph node id

    def as_str(self) -> str:
        return f"{self.repo}:{self.orig_node_id}"


def _iter_issue_ids_for_repo(
    *,
    repo: str,
    filtered_dir: Path,
    eval_repos: Set[str],
    split_strategy: str,
    max_prs_per_repo: int,
) -> Tuple[List[int], List[int]]:
    """
    Returns:
      - id_pool_ids: issue ids whose GT nodes are allowed into the node-id pool (mapping space)
      - interact_ids: issue ids whose GT nodes generate interactions (co-change events)
    """
    train_ids, test_ids = _load_filtered_issue_ids(filtered_dir, repo)
    all_filtered = sorted(set(train_ids + test_ids))
    train_ids_sorted = sorted(set(train_ids))

    # For mapping, we want to include test nodes even in strict mode so anchors/GT can be mapped.
    id_pool_ids = all_filtered

    if split_strategy == "all":
        interact_ids = all_filtered
    elif split_strategy == "train_only":
        interact_ids = train_ids_sorted
    elif split_strategy == "train_evalrepos_all_others":
        if repo in eval_repos:
            interact_ids = train_ids_sorted
        else:
            interact_ids = all_filtered
    else:
        raise ValueError(f"unknown split_strategy={split_strategy}")

    if max_prs_per_repo > 0:
        # Keep the most recent ones by issue id (heuristic but stable).
        if len(id_pool_ids) > max_prs_per_repo:
            id_pool_ids = id_pool_ids[-max_prs_per_repo:]
        if len(interact_ids) > max_prs_per_repo:
            interact_ids = interact_ids[-max_prs_per_repo:]

    return id_pool_ids, interact_ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Build DyGLib dataset from GREPO anchor_node.json patch nodes (co-change).")
    ap.add_argument("--repos_file", type=str, required=True, help="File with one repo per line.")
    ap.add_argument("--eval_repos_file", type=str, default="", help="Optional eval repo list (for split_strategy).")
    ap.add_argument("--filtered_issue_ids_dir", type=str, required=True)
    ap.add_argument("--anchor_root", type=str, default=os.environ.get("ANCHOR_ROOT"))
    ap.add_argument("--anchor_json_name", type=str, default="anchor_node.json")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--dataset_name", type=str, default="myket")

    ap.add_argument(
        "--split_strategy",
        type=str,
        default="train_evalrepos_all_others",
        choices=["train_only", "all", "train_evalrepos_all_others"],
        help="Which issues generate interactions (node-id pool always includes train+test filtered issues).",
    )
    ap.add_argument("--max_prs_per_repo", type=int, default=0, help="0=all; otherwise cap per-repo issue count (heuristic).")
    ap.add_argument("--max_pairs_per_pr", type=int, default=200)
    ap.add_argument("--min_changed_nodes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--time_key",
        type=str,
        default="issue_time",
        choices=["issue_time"],
        help="Timestamp source in anchor json. (Keep it aligned with joint_train_arrange's issue_time.)",
    )
    ap.add_argument(
        "--node_id_base",
        type=int,
        default=0,
        choices=[0],
        help="Anchor/GT node ids in GREPO are 0-based (pyggraph node_id). DyGLib ids will be 1-based internally.",
    )

    args = ap.parse_args()

    if not args.anchor_root:
        raise ValueError("Missing --anchor_root (or set env var ANCHOR_ROOT)")

    repos_file = Path(args.repos_file).expanduser().resolve()
    repos = _read_lines(repos_file)
    if not repos:
        raise ValueError(f"empty repos_file: {repos_file}")

    eval_repos: Set[str] = set()
    if str(args.eval_repos_file).strip():
        eval_repos = set(_read_lines(Path(args.eval_repos_file).expanduser().resolve()))

    filtered_dir = Path(args.filtered_issue_ids_dir).expanduser().resolve()
    anchor_root = Path(args.anchor_root).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    _ensure_not_data(out_dir)

    rng = random.Random(int(args.seed))

    # Global node id pool across repos, 1-based for DyGLib (0 reserved).
    node2id: Dict[NodeKey, int] = {}
    id2node: List[NodeKey] = []

    def get_node_id(k: NodeKey) -> int:
        nid = node2id.get(k)
        if nid is not None:
            return nid
        nid = len(id2node) + 1
        node2id[k] = nid
        id2node.append(k)
        return nid

    # Build event stream
    interactions: List[Tuple[int, int, float]] = []
    stats = {
        "repos": repos,
        "dataset_name": str(args.dataset_name),
        "split_strategy": str(args.split_strategy),
        "max_prs_per_repo": int(args.max_prs_per_repo),
        "max_pairs_per_pr": int(args.max_pairs_per_pr),
        "min_changed_nodes": int(args.min_changed_nodes),
        "time_key": str(args.time_key),
        "seed": int(args.seed),
        "num_repos": len(repos),
        "kept_issues_total": 0,
        "skipped_missing_issue": 0,
        "skipped_missing_time": 0,
        "skipped_small_changed_set": 0,
        "num_interactions_directed": 0,
        "num_nodes": 0,
        "per_repo": {},
    }

    t_all0 = time.time()
    for repo_idx, repo in enumerate(repos, start=1):
        t0 = time.time()
        print(f"[BUILD] repo {repo_idx}/{len(repos)}: {repo}", flush=True)
        repo_stats = {
            "repo": repo,
            "id_pool_issues": 0,
            "interact_issues": 0,
            "kept_issues": 0,
            "skipped_missing_issue": 0,
            "skipped_missing_time": 0,
            "skipped_small_changed_set": 0,
            "num_interactions_directed": 0,
            "num_nodes_in_pool": 0,
        }

        id_pool_ids, interact_ids = _iter_issue_ids_for_repo(
            repo=repo,
            filtered_dir=filtered_dir,
            eval_repos=eval_repos,
            split_strategy=str(args.split_strategy),
            max_prs_per_repo=int(args.max_prs_per_repo),
        )
        repo_stats["id_pool_issues"] = len(id_pool_ids)
        repo_stats["interact_issues"] = len(interact_ids)

        anchor_path = anchor_root / repo / str(args.anchor_json_name)
        if not anchor_path.exists():
            raise FileNotFoundError(f"anchor json not found: {anchor_path}")
        anchor = _read_json(anchor_path)

        # 1) Populate node-id pool (mapping space) from all id_pool_ids (train+test) so eval can map anchors/GT.
        seen_nodes: Set[int] = set()
        for issue_id in id_pool_ids:
            item = anchor.get(str(issue_id))
            if not isinstance(item, dict):
                continue
            gt_nodes = item.get("patch_related_node_ids") or []
            if not isinstance(gt_nodes, list):
                continue
            for n in gt_nodes:
                try:
                    nid0 = int(n)
                except Exception:
                    continue
                if nid0 < 0:
                    continue
                if nid0 in seen_nodes:
                    continue
                seen_nodes.add(nid0)
                get_node_id(NodeKey(repo=repo, orig_node_id=nid0))
        repo_stats["num_nodes_in_pool"] = len(seen_nodes)

        # 2) Generate interactions from interact_ids
        for issue_id in interact_ids:
            item = anchor.get(str(issue_id))
            if not isinstance(item, dict):
                stats["skipped_missing_issue"] += 1
                repo_stats["skipped_missing_issue"] += 1
                continue
            ts = item.get(str(args.time_key))
            if ts is None:
                stats["skipped_missing_time"] += 1
                repo_stats["skipped_missing_time"] += 1
                continue
            try:
                ts_f = float(ts)
            except Exception:
                stats["skipped_missing_time"] += 1
                repo_stats["skipped_missing_time"] += 1
                continue

            gt_nodes = item.get("patch_related_node_ids") or []
            if not isinstance(gt_nodes, list):
                continue
            changed: List[int] = []
            for n in gt_nodes:
                try:
                    nid0 = int(n)
                except Exception:
                    continue
                if nid0 < 0:
                    continue
                changed.append(nid0)
            if not changed:
                continue
            changed = sorted(set(changed))
            if len(changed) < int(args.min_changed_nodes):
                stats["skipped_small_changed_set"] += 1
                repo_stats["skipped_small_changed_set"] += 1
                continue

            # Map to DyGLib ids
            node_ids = [get_node_id(NodeKey(repo=repo, orig_node_id=n)) for n in changed]
            node_ids.sort()

            pairs = _pairs_sampled(node_ids, int(args.max_pairs_per_pr), rng)
            for u, v in pairs:
                interactions.append((u, v, ts_f))
                interactions.append((v, u, ts_f))

            stats["kept_issues_total"] += 1
            repo_stats["kept_issues"] += 1
            repo_stats["num_interactions_directed"] += 2 * len(pairs)

        stats["per_repo"][repo] = repo_stats
        print(
            "[BUILD] done repo "
            f"{repo} kept_issues={repo_stats['kept_issues']} "
            f"skipped_missing_issue={repo_stats['skipped_missing_issue']} "
            f"skipped_missing_time={repo_stats['skipped_missing_time']} "
            f"skipped_small_changed_set={repo_stats['skipped_small_changed_set']} "
            f"nodes_in_pool={repo_stats['num_nodes_in_pool']} "
            f"interactions_directed={repo_stats['num_interactions_directed']} "
            f"took_s={time.time() - t0:.1f}",
            flush=True,
        )

    if not interactions:
        raise RuntimeError("No interactions produced. Check anchor_root/filtered_issue_ids_dir and split settings.")

    # Sort by time for temporal training
    interactions.sort(key=lambda x: (x[2], x[0], x[1]))

    dataset_name = str(args.dataset_name)
    processed_dir = out_dir / "processed_data" / dataset_name
    _safe_mkdir(processed_dir)

    csv_path = processed_dir / f"ml_{dataset_name}.csv"
    n_edges = len(interactions)
    u = np.fromiter((x[0] for x in interactions), dtype=np.int64, count=n_edges)
    v = np.fromiter((x[1] for x in interactions), dtype=np.int64, count=n_edges)
    ts_arr = np.fromiter((x[2] for x in interactions), dtype=np.float64, count=n_edges)
    label = np.ones((n_edges,), dtype=np.int64)
    idx = np.arange(1, n_edges + 1, dtype=np.int64)

    import pandas as pd  # local import

    df = pd.DataFrame({"u": u, "i": v, "ts": ts_arr, "label": label, "idx": idx})
    df.to_csv(csv_path, index=False)

    # Placeholder features (padding row 0)
    max_node_id = int(max(u.max(), v.max()))
    node_feat = np.zeros((max_node_id + 1, 1), dtype=np.float32)
    edge_feat = np.zeros((n_edges + 1, 1), dtype=np.float32)
    np.save(processed_dir / f"ml_{dataset_name}_node.npy", node_feat)
    np.save(processed_dir / f"ml_{dataset_name}.npy", edge_feat)

    # Mapping files
    mapping_dir = out_dir / "mapping"
    _safe_mkdir(mapping_dir)
    id2node_rows = [{"node_id": i + 1, "repo": k.repo, "orig_node_id": int(k.orig_node_id)} for i, k in enumerate(id2node)]
    _write_jsonl(mapping_dir / "id2node.jsonl", id2node_rows)

    # Provide quick sanity stats for debugging.
    repo_ranges: Dict[str, Dict[str, int]] = defaultdict(lambda: {"min_node_id": 10**18, "max_node_id": 0, "count": 0})
    for nid, k in enumerate(id2node, start=1):
        r = repo_ranges[k.repo]
        r["min_node_id"] = min(int(r["min_node_id"]), int(nid))
        r["max_node_id"] = max(int(r["max_node_id"]), int(nid))
        r["count"] += 1
    for r in list(repo_ranges):
        if repo_ranges[r]["count"] <= 0:
            repo_ranges.pop(r, None)
        else:
            if repo_ranges[r]["min_node_id"] == 10**18:
                repo_ranges[r]["min_node_id"] = 0
    _write_json(mapping_dir / "repo_ranges.json", repo_ranges)

    stats.update(
        {
            "num_nodes": len(id2node),
            "num_interactions_directed": n_edges,
            "processed_dir": str(processed_dir),
            "csv_path": str(csv_path),
            "wall_time_s": round(time.time() - t_all0, 1),
        }
    )
    _write_json(out_dir / "build_stats.json", stats)

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
