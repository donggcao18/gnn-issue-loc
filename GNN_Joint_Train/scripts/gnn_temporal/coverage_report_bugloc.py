#!/usr/bin/env python3
"""
GT coverage report for GREPO bug-localization training (joint_train_arrange.py).

Motivation:
  `pos0_skips` in training happens when GT nodes are NOT present in the selected subgraph
  (extractor k-hop union inferer k-hop-filtered union optional injected temporal candidates),
  optionally after `--temporal_filter_nodes` time-window filtering.

This script measures, per repo (typically the 9 eval repos):
  - GT_in_base_subgraph          : GT hits in (extractor_khop union inferer_khop_filtered)
  - GT_in_candidates@K           : GT hits in dumped temporal candidates (top-K)
  - GT_in_final_selected_nodes   : GT hits after optional injection + optional temporal_filter_nodes
  - predicted_pos0_skips         : issues where GT_in_final is false (upper-bounds training skips)

It intentionally reuses the same subgraph selection utilities as joint_train_arrange.py:
  - create_nhop_subgraph_fast
  - create_inferer_filtered_subgraph

Usage example (scheme3 reranker setting):
  python coverage_report_bugloc.py \
    --anchor_root <ANCHOR_ROOT> \
    --filtered_issue_ids_dir <FILTERED_ISSUE_IDS_DIR> \
    --graph_root <PYGGRAPH_ROOT> \
    --candidate_dir <TEMPORAL_CANDIDATES_DIR> \
    --num_hops 1 --inferer_num_hops 1 --disable_inferer_anchors \
    --cand_topk 200 \
    --out_md <OUT_MD_PATH>

Routing/expansion example (scheme4-like, no-inject):
  python coverage_report_bugloc.py \
    ... \
    --temporal_candidates_no_inject \
    --cand_topk 2000 \
    --temporal_candidates_expand_hops 1 \
    --temporal_candidates_expand_topk 100 \
    --temporal_candidates_expand_max_size 60000 \
    --out_md ...
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

# Make `joint_train_arrange.py` importable when running as a standalone script.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Keep selection logic consistent with the main training script.
from joint_train_arrange import (  # type: ignore
    create_inferer_filtered_subgraph,
    create_nhop_subgraph_fast,
)


EVAL_REPOS_9 = [
    "astropy",
    "dvc",
    "ipython",
    "pylint",
    "scipy",
    "sphinx",
    "streamlink",
    "xarray",
    "geopandas",
]


def _load_graph(graph_path: Path):
    # PyTorch>=2.6 defaults `weights_only=True` which fails for torch_geometric Data objects.
    # We trust local graph artifacts here, so explicitly set `weights_only=False`.
    obj = torch.load(graph_path, map_location="cpu", weights_only=False)
    return obj


def _load_anchor_json(anchor_path: Path) -> dict:
    with anchor_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_filtered_issue_ids(pkl_path: Path) -> tuple[list[int], list[int], int]:
    with pkl_path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise TypeError(f"Unexpected filtered pkl type: {type(obj)} ({pkl_path})")
    test_ids = obj.get("test_issue_ids") or []
    train_ids = obj.get("train_issue_ids") or []
    boundary = int(obj.get("test_boundary") or 0)
    return list(map(int, train_ids)), list(map(int, test_ids)), boundary


def _flatten_inferer(inferer_anchor_nodes: Any) -> list[int]:
    if not inferer_anchor_nodes:
        return []
    out: list[int] = []
    if isinstance(inferer_anchor_nodes, list):
        for x in inferer_anchor_nodes:
            if isinstance(x, list):
                out.extend(int(v) for v in x if v is not None)
            else:
                # already flat
                try:
                    out.append(int(x))
                except Exception:
                    pass
    else:
        # unknown format
        try:
            out.append(int(inferer_anchor_nodes))
        except Exception:
            pass
    # uniq while preserving order
    seen: set[int] = set()
    uniq: list[int] = []
    for v in out:
        if v in seen:
            continue
        seen.add(v)
        uniq.append(v)
    return uniq


def _maybe_temporal_filter_nodes(
    *,
    selected_nodes: torch.Tensor,
    graph_data,
    issue_time: Any,
) -> torch.Tensor:
    if issue_time is None:
        return selected_nodes
    if not (hasattr(graph_data, "starttimestamp") and hasattr(graph_data, "endtimestamp")):
        return selected_nodes
    it = torch.tensor(int(issue_time), device=graph_data.starttimestamp.device)
    alive = (graph_data.starttimestamp <= it) & (it <= graph_data.endtimestamp)
    alive = alive.to(device=selected_nodes.device)
    return selected_nodes[alive[selected_nodes]]


def _read_candidates_for_repo(candidate_jsonl: Path) -> dict[int, list[int]]:
    """Return issue_id -> cand_ids list."""
    out: dict[int, list[int]] = {}
    if not candidate_jsonl.exists():
        return out
    with candidate_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            try:
                issue_id = int(obj.get("issue_id"))
            except Exception:
                continue
            cand_ids = obj.get("cand_ids") or []
            if not isinstance(cand_ids, list):
                continue
            out[issue_id] = [int(x) for x in cand_ids if x is not None]
    return out


@dataclass
class RepoCoverage:
    repo: str
    num_issues: int
    gt_in_base: int
    gt_in_base_filtered: int
    gt_in_cand: int
    gt_in_final: int
    cand_len: list[int]


def _ratio(n: int, d: int) -> float:
    return float(n) / float(d) if d > 0 else 0.0


def _format_pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor_root", type=str, required=True)
    ap.add_argument("--filtered_issue_ids_dir", type=str, required=True)
    ap.add_argument("--graph_root", type=str, required=True)
    ap.add_argument("--candidate_dir", type=str, default="")
    ap.add_argument("--repos", type=str, nargs="*", default=EVAL_REPOS_9)

    ap.add_argument("--gt_nodes_mode", type=str, default="func", choices=["func", "file", "both"])
    ap.add_argument("--num_hops", type=int, default=1)
    ap.add_argument("--inferer_num_hops", type=int, default=1)
    ap.add_argument("--inferer_allowed_node_types", type=int, nargs="*", default=None)
    ap.add_argument("--disable_inferer_anchors", action="store_true", default=False)
    ap.add_argument("--temporal_filter_nodes", action="store_true", default=False)
    ap.add_argument("--temporal_candidates_no_inject", action="store_true", default=False)
    ap.add_argument("--cand_topk", type=int, default=200)
    ap.add_argument("--temporal_candidates_expand_hops", type=int, default=0)
    ap.add_argument("--temporal_candidates_expand_topk", type=int, default=0)
    ap.add_argument("--temporal_candidates_expand_max_size", type=int, default=20000)
    ap.add_argument("--out_md", type=str, required=True)

    args = ap.parse_args()

    anchor_root = Path(args.anchor_root)
    filtered_dir = Path(args.filtered_issue_ids_dir)
    graph_root = Path(args.graph_root)
    cand_dir = Path(args.candidate_dir) if args.candidate_dir else None
    exp_hops = int(args.temporal_candidates_expand_hops or 0)
    exp_topk = int(args.temporal_candidates_expand_topk or 0)
    exp_max = int(args.temporal_candidates_expand_max_size or 0)
    if exp_hops < 0 or exp_topk < 0 or exp_max < 0:
        raise ValueError("temporal_candidates_expand_* must be >=0")

    coverages: list[RepoCoverage] = []

    for repo in args.repos:
        anchor_path = anchor_root / repo / "anchor_node.json"
        graph_path = graph_root / f"{repo}.timed.pt"
        filtered_pkl = filtered_dir / f"{repo}_filtered.pkl"

        if not anchor_path.exists():
            raise FileNotFoundError(anchor_path)
        if not graph_path.exists():
            raise FileNotFoundError(graph_path)
        if not filtered_pkl.exists():
            raise FileNotFoundError(filtered_pkl)

        anchor_data = _load_anchor_json(anchor_path)
        graph_data = _load_graph(graph_path)
        edge_index = graph_data.edge_index
        node_types = getattr(graph_data, "type", None)
        if node_types is None:
            raise ValueError(f"graph_data.type missing for {repo} ({graph_path})")

        num_nodes = int(getattr(graph_data, "num_nodes", 0) or int(node_types.numel()))
        max_node_id = num_nodes - 1

        _, test_ids, _ = _load_filtered_issue_ids(filtered_pkl)
        cand_map: dict[int, list[int]] = {}
        if cand_dir is not None:
            cand_map = _read_candidates_for_repo(cand_dir / f"{repo}.jsonl")

        gt_in_base = 0
        gt_in_base_f = 0
        gt_in_cand = 0
        gt_in_final = 0
        cand_lens: list[int] = []

        for issue_id in test_ids:
            anchor_item = anchor_data.get(str(issue_id))
            if not anchor_item:
                continue

            issue_time = anchor_item.get("issue_time")
            gt_nodes_func = anchor_item.get("patch_related_node_ids") or []
            gt_nodes_file = anchor_item.get("tarfiles_ids") or []
            if args.gt_nodes_mode == "file":
                gt_nodes = list(gt_nodes_file)
            elif args.gt_nodes_mode == "both":
                gt_nodes = list(set(gt_nodes_func) | set(gt_nodes_file))
            else:
                gt_nodes = list(gt_nodes_func)
            gt_nodes = [int(x) for x in gt_nodes if x is not None and 0 <= int(x) <= max_node_id]
            if not gt_nodes:
                continue
            gt_set = set(gt_nodes)

            extractor_nodes = anchor_item.get("extractor_anchor_nodes") or []
            extractor_nodes = [int(x) for x in extractor_nodes if x is not None and 0 <= int(x) <= max_node_id]

            if args.disable_inferer_anchors:
                inferer_nodes = []
            else:
                inferer_nodes = _flatten_inferer(anchor_item.get("inferer_anchor_nodes"))
                inferer_nodes = [int(x) for x in inferer_nodes if 0 <= int(x) <= max_node_id]

            # Base selected nodes (same as training pre-injection).
            extractor_t = torch.tensor(extractor_nodes, dtype=torch.long, device=edge_index.device)
            inferer_t = torch.tensor(inferer_nodes, dtype=torch.long, device=edge_index.device)
            base_ext = create_nhop_subgraph_fast(extractor_t, edge_index, num_nodes, num_hops=int(args.num_hops))
            base_inf = create_inferer_filtered_subgraph(
                inferer_t,
                edge_index,
                node_types,
                num_nodes,
                num_hops=int(args.inferer_num_hops),
                allowed_node_types=args.inferer_allowed_node_types,
            )
            base = torch.unique(torch.cat([base_ext, base_inf])) if base_inf.numel() else torch.unique(base_ext)

            if (gt_set & set(map(int, base.tolist()))):
                gt_in_base += 1

            base_f = base
            if args.temporal_filter_nodes:
                base_f = _maybe_temporal_filter_nodes(selected_nodes=base, graph_data=graph_data, issue_time=issue_time)
            if (gt_set & set(map(int, base_f.tolist()))):
                gt_in_base_f += 1

            # Candidates
            cand_ids = cand_map.get(int(issue_id), [])
            cand_lens.append(int(len(cand_ids)))
            topk = cand_ids[: int(args.cand_topk)] if args.cand_topk > 0 else cand_ids
            topk = [int(x) for x in topk if x is not None and 0 <= int(x) <= max_node_id]
            if gt_set & set(map(int, topk)):
                gt_in_cand += 1

            # Final selected nodes:
            #   base
            #   + (optional) score-guided expansion around top candidates
            #   + (optional) injected candidates@K
            #   then optional temporal_filter_nodes
            final = base
            if topk and exp_hops > 0 and exp_topk > 0:
                seed = topk[: min(exp_topk, len(topk))]
                seed_t = torch.tensor(seed, dtype=torch.long, device=final.device)
                if seed_t.numel() > 0:
                    expanded = create_nhop_subgraph_fast(
                        seed_t,
                        edge_index,
                        num_nodes,
                        num_hops=int(exp_hops),
                        max_size=int(exp_max) if int(exp_max) > 0 else 20000,
                        graph_data=graph_data,
                    )
                    if expanded is not None and expanded.numel() > 0:
                        final = torch.unique(torch.cat([final, expanded.to(torch.long)]))
            if cand_ids and (not args.temporal_candidates_no_inject):
                # IMPORTANT: match training behavior (`--temporal_candidates_add_topn`),
                # i.e. only top-K dumped candidates are injected.
                cand_t = torch.tensor(topk, dtype=torch.long, device=final.device)
                if cand_t.numel() > 0:
                    final = torch.unique(torch.cat([final, cand_t]))
            if args.temporal_filter_nodes:
                final = _maybe_temporal_filter_nodes(selected_nodes=final, graph_data=graph_data, issue_time=issue_time)

            if gt_set & set(map(int, final.tolist())):
                gt_in_final += 1

        coverages.append(
            RepoCoverage(
                repo=repo,
                num_issues=len(test_ids),
                gt_in_base=gt_in_base,
                gt_in_base_filtered=gt_in_base_f,
                gt_in_cand=gt_in_cand,
                gt_in_final=gt_in_final,
                cand_len=cand_lens,
            )
        )

    # Write markdown
    out_path = Path(args.out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_issues = sum(c.num_issues for c in coverages)
    total_base = sum(c.gt_in_base for c in coverages)
    total_base_f = sum(c.gt_in_base_filtered for c in coverages)
    total_cand = sum(c.gt_in_cand for c in coverages)
    total_final = sum(c.gt_in_final for c in coverages)
    all_cand_lens = [x for c in coverages for x in c.cand_len]

    def _cand_stats(vals: list[int]) -> str:
        if not vals:
            return "n/a"
        vals2 = sorted(vals)
        return (
            f"mean={statistics.mean(vals2):.1f}, "
            f"p50={vals2[len(vals2)//2]}, "
            f"p90={vals2[int(0.9*(len(vals2)-1))]}, "
            f"max={max(vals2)}"
        )

    lines: list[str] = []
    lines.append(f"# BugLoc GT Coverage Report\n")
    lines.append(f"- anchor_root: `{anchor_root}`\n")
    lines.append(f"- filtered_issue_ids_dir: `{filtered_dir}`\n")
    lines.append(f"- graph_root: `{graph_root}`\n")
    lines.append(f"- candidate_dir: `{cand_dir}`\n" if cand_dir else "- candidate_dir: (none)\n")
    lines.append(f"- gt_nodes_mode: `{args.gt_nodes_mode}`\n")
    lines.append(f"- num_hops / inferer_num_hops: `{args.num_hops}` / `{args.inferer_num_hops}`\n")
    lines.append(f"- disable_inferer_anchors: `{args.disable_inferer_anchors}`\n")
    lines.append(f"- temporal_filter_nodes: `{args.temporal_filter_nodes}`\n")
    lines.append(f"- temporal_candidates_no_inject: `{args.temporal_candidates_no_inject}`\n")
    lines.append(f"- cand_topk: `{args.cand_topk}`\n")
    lines.append(
        f"- temporal_candidates_expand: hops={args.temporal_candidates_expand_hops}, "
        f"topk={args.temporal_candidates_expand_topk}, max_size={args.temporal_candidates_expand_max_size}\n"
    )

    lines.append("## Overall\n")
    lines.append(f"- num_issues: {total_issues}\n")
    lines.append(f"- GT_in_base_subgraph: {_format_pct(_ratio(total_base, total_issues))} ({total_base}/{total_issues})\n")
    lines.append(f"- GT_in_base_subgraph_filtered: {_format_pct(_ratio(total_base_f, total_issues))} ({total_base_f}/{total_issues})\n")
    lines.append(f"- GT_in_candidates@{args.cand_topk}: {_format_pct(_ratio(total_cand, total_issues))} ({total_cand}/{total_issues})\n")
    lines.append(f"- GT_in_final_selected_nodes: {_format_pct(_ratio(total_final, total_issues))} ({total_final}/{total_issues})\n")
    lines.append(f"- predicted_pos0_skips: {_format_pct(1.0 - _ratio(total_final, total_issues))} ({total_issues-total_final}/{total_issues})\n")
    lines.append(f"- cand_len stats: {_cand_stats(all_cand_lens)}\n")

    lines.append("\n## Per-repo\n")
    lines.append("| repo | num_issues | base | base(filtered) | cand@K | final | pred_pos0 | cand_len(mean) |\n")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for c in coverages:
        mean_len = statistics.mean(c.cand_len) if c.cand_len else 0.0
        lines.append(
            f"| {c.repo} | {c.num_issues} | "
            f"{_format_pct(_ratio(c.gt_in_base, c.num_issues))} | "
            f"{_format_pct(_ratio(c.gt_in_base_filtered, c.num_issues))} | "
            f"{_format_pct(_ratio(c.gt_in_cand, c.num_issues))} | "
            f"{_format_pct(_ratio(c.gt_in_final, c.num_issues))} | "
            f"{_format_pct(1.0 - _ratio(c.gt_in_final, c.num_issues))} | "
            f"{mean_len:.1f} |\n"
        )

    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
