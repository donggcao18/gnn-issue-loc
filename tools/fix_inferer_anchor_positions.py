#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


@dataclass
class RepoStats:
    repo: str
    num_issues: int = 0
    num_with_inferer: int = 0
    num_fixed: int = 0
    num_skipped_no_time: int = 0
    mean_alive_frac_as_id: float = 0.0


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


def _map_positions(obj: Any, alive_list: list[int]) -> Any:
    if obj is None:
        return obj
    if isinstance(obj, (list, tuple)):
        mapped = []
        for it in obj:
            mi = _map_positions(it, alive_list)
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


def _load_graph(repo: str, pyggraph_root: Path) -> Any:
    graph_path = pyggraph_root / f"{repo}.timed.pt"
    if not graph_path.exists():
        raise FileNotFoundError(graph_path)
    return torch.load(str(graph_path), map_location="cpu", weights_only=False)


def _ensure_repo_dir(out_root: Path, repo: str) -> Path:
    d = out_root / repo
    d.mkdir(parents=True, exist_ok=True)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_anchor_root", type=str, default=os.environ.get("ANCHOR_ROOT"))
    ap.add_argument("--out_anchor_root", type=str, required=True)
    ap.add_argument("--pyggraph_root", type=str, default=os.environ.get("PYGGRAPH_ROOT"))
    ap.add_argument("--repos_file", type=str, default=None, help="newline-separated repo list")
    ap.add_argument("--repos", nargs="*", default=None, help="repo list (overrides --repos_file)")
    ap.add_argument("--alive_frac_threshold", type=float, default=0.5)
    ap.add_argument("--symlink_rewriter", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if not args.in_anchor_root:
        raise ValueError("Missing --in_anchor_root (or set env var ANCHOR_ROOT)")
    if not args.pyggraph_root:
        raise ValueError("Missing --pyggraph_root (or set env var PYGGRAPH_ROOT)")

    in_root = Path(args.in_anchor_root)
    out_root = Path(args.out_anchor_root)
    pyggraph_root = Path(args.pyggraph_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.repos is not None and len(args.repos) > 0:
        repos = list(args.repos)
    elif args.repos_file:
        repos = [ln.strip() for ln in Path(args.repos_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        # default: infer repos from in_root
        repos = sorted([p.name for p in in_root.iterdir() if p.is_dir()])

    stats: dict[str, Any] = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "in_anchor_root": str(in_root),
        "out_anchor_root": str(out_root),
        "pyggraph_root": str(pyggraph_root),
        "alive_frac_threshold": float(args.alive_frac_threshold),
        "repos": repos,
        "repo_stats": [],
    }

    for repo in repos:
        anchor_path = in_root / repo / "anchor_node.json"
        rewriter_path = in_root / repo / "rewriter_output_post.json"
        if not anchor_path.exists():
            raise FileNotFoundError(anchor_path)
        if not rewriter_path.exists():
            raise FileNotFoundError(rewriter_path)

        graph = _load_graph(repo, pyggraph_root)
        if not hasattr(graph, "starttimestamp") or not hasattr(graph, "endtimestamp"):
            raise RuntimeError(f"{repo}: graph missing starttimestamp/endtimestamp")
        start = graph.starttimestamp
        end = graph.endtimestamp

        with open(anchor_path) as f:
            anchor_data = json.load(f)
        if not isinstance(anchor_data, dict):
            raise TypeError(f"{anchor_path} is not a dict")

        cache_alive: dict[int, tuple[list[int], set[int]]] = {}
        per_repo = RepoStats(repo=repo, num_issues=len(anchor_data))
        alive_fracs: list[float] = []

        for _, item in anchor_data.items():
            if not isinstance(item, dict):
                continue
            inferer = item.get("inferer_anchor_nodes")
            if not inferer:
                continue
            per_repo.num_with_inferer += 1
            issue_time = item.get("issue_time")
            if issue_time is None:
                per_repo.num_skipped_no_time += 1
                continue
            try:
                t = int(issue_time)
            except Exception:
                per_repo.num_skipped_no_time += 1
                continue

            if t not in cache_alive:
                alive_mask = (t >= start) & (t < end)
                alive_idx = torch.nonzero(alive_mask).flatten()
                alive_list = [int(x) for x in alive_idx.tolist()]
                cache_alive[t] = (alive_list, set(alive_list))
            alive_list, alive_set = cache_alive[t]
            if not alive_list:
                continue

            flat = _flatten_ints(inferer)
            if not flat:
                continue
            alive_frac = sum(1 for x in flat if x in alive_set) / float(len(flat))
            alive_fracs.append(alive_frac)
            if alive_frac >= float(args.alive_frac_threshold):
                continue

            fixed = _map_positions(inferer, alive_list)
            if not _flatten_ints(fixed):
                continue
            item["inferer_anchor_nodes"] = fixed
            per_repo.num_fixed += 1

        per_repo.mean_alive_frac_as_id = (sum(alive_fracs) / len(alive_fracs)) if alive_fracs else 0.0

        out_repo_dir = _ensure_repo_dir(out_root, repo)
        out_anchor_path = out_repo_dir / "anchor_node.json"
        with open(out_anchor_path, "w") as f:
            json.dump(anchor_data, f, ensure_ascii=False)

        if args.symlink_rewriter:
            out_rewriter = out_repo_dir / "rewriter_output_post.json"
            if out_rewriter.exists():
                out_rewriter.unlink()
            os.symlink(str(rewriter_path), str(out_rewriter))
        else:
            out_rewriter = out_repo_dir / "rewriter_output_post.json"
            if not out_rewriter.exists():
                out_rewriter.write_text(rewriter_path.read_text(encoding="utf-8"), encoding="utf-8")

        stats["repo_stats"].append(per_repo.__dict__)

    out_json = out_root / "FIX_INFERER_ANCHORS_STATS.json"
    out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
