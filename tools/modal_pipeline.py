"""Execute GREPO stages with the interpreter installed on grepo-lib."""

import argparse
import gc
import json
import math
import os
import pickle
import re
import shlex
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
E7_FLAGS = {
    "full": (),
    "woSim": ("--ablate_wo_sim",),
    "woAnchor": ("--ablate_wo_anchor",),
    "woET": ("--ablate_wo_edge_type",),
}


def read_repos(path):
    return [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def repository_lists(scope, repos_file=""):
    config = ROOT / "configs/repos"
    if scope == "manual":
        train = read_repos(config / "manual_train_59.txt")
        test = read_repos(config / "manual_eval_9.txt")
        repos = train + test
        allowed = set(read_repos(config / "repos_train_swe_bench_holdout.txt"))
        if (len(train), len(test), len(set(repos))) != (59, 9, 68) or not set(repos) <= allowed:
            raise ValueError("Manual split requires 59 training and 9 distinct held-out repositories.")
        if repos_file and read_repos(ROOT / repos_file) != repos:
            raise ValueError("Manual selection changed. Prepare the full training and evaluation lists.")
        return repos, test
    if scope == "swebench-repos":
        train = set(read_repos(config / "repos_train_swe_bench_holdout.txt"))
        swebench = {name.rsplit("/", 1)[-1] for name in read_repos(config / "eval_repo_swe_bench.txt")}
        allowed = (swebench & set(read_repos(config / "repos_86.txt"))) - train
        repos = read_repos(ROOT / repos_file if repos_file else config / "grepo_swebench_repos.txt")
        if not repos or len(set(repos)) != len(repos) or not set(repos) <= allowed:
            raise ValueError("Select one or more distinct GREPO repositories held out for SWE-bench.")
        return repos, repos
    filename = "pilot_repos.txt" if scope == "pilot" else "repos_train_swe_bench_holdout.txt"
    source = ROOT / repos_file if repos_file else config / filename
    repos = read_repos(source)
    allowed = set(read_repos(config / "repos_train_swe_bench_holdout.txt"))
    if len(repos) < 2 or len(set(repos)) != len(repos) or not set(repos) <= allowed:
        raise ValueError("Choose at least two unique repositories from the SWE-bench holdout training list.")
    eval_repos = repos if scope == "pilot" else [
        repo for repo in read_repos(config / "grepo_dev_swe_bench_holdout.txt") if repo in repos
    ]
    if not eval_repos:
        raise ValueError("Include a GREPO validation repository in the selected training list.")
    return repos, eval_repos


def find_dataset_root(dataset_root, mount_root=Path("/data")):
    graph_dir = Path("01_graph_construction/pyggraph")
    if dataset_root:
        dataset = Path(dataset_root).resolve()
        if not (dataset / graph_dir).is_dir():
            raise ValueError(f"Dataset directory {dataset} is missing {graph_dir}. "
                             "Pass the directory above 01_graph_construction as --dataset-root.")
        return dataset

    matches = set()
    excluded = {"runs", "01_graph_construction", "02_pr_issue_data",
                "03_graph_feature_construction", "04_node_content_embeddings", "05_query_embeddings"}
    for directory, subdirs, _ in os.walk(mount_root):
        path = Path(directory)
        if (path / graph_dir).is_dir():
            matches.add(path.resolve())
        if len(path.relative_to(mount_root).parts) >= 4:
            subdirs.clear()
        else:
            subdirs[:] = [name for name in subdirs if name not in excluded and not name.startswith(".")]

    if len(matches) == 1:
        return matches.pop()
    if matches:
        options = ", ".join(str(path) for path in sorted(matches))
        raise ValueError(f"Multiple GREPO datasets found: {options}. Select one with --dataset-root.")

    entries = sorted(path.name for path in mount_root.iterdir()) if mount_root.is_dir() else []
    preview = ", ".join(entries[:20]) or "(empty or missing)"
    raise ValueError(f"No {graph_dir} found within four directory levels of {mount_root}. "
                     f"Top-level entries: {preview}. Check that the downloaded dataset was saved "
                     "to grepo-data, or pass the dataset directory explicitly with --dataset-root.")


def dataset_paths(dataset_root, output_root, scope):
    dataset = find_dataset_root(dataset_root)
    output = Path(output_root).resolve()
    return {
        "dataset": dataset,
        "output": output,
        "anchor": dataset / "03_graph_feature_construction/rewriter",
        "graph": dataset / "01_graph_construction/pyggraph",
        "content": dataset / "04_node_content_embeddings/get_content_embedding",
        "cache": output / "query_cache",
        "splits": output / "filtered_issue_ids",
        "temporal": output / f"dyglib_{scope}",
    }


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing input {path}")
    with path.open("rb") as source:
        if source.read(48).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Git LFS pointer requires downloading the actual data: {path}")


def validate_artifacts(paths, repos):
    for repo in repos:
        for path in (
            paths["graph"] / f"{repo}.timed.pt",
            paths["anchor"] / repo / "anchor_node.json",
            paths["anchor"] / repo / "rewriter_output_post.json",
            paths["content"] / repo / f"{repo}_embeddings.safetensors",
            paths["dataset"] / "05_query_embeddings" / f"query_embeddings_output_{repo}"
            / "issue_query_embeddings.safetensors",
        ):
            require_file(path)


def resolve_eval_checkpoint(path):
    checkpoint = Path(path)
    if checkpoint.is_dir():
        completed = []
        for file in checkpoint.rglob("epoch_end_*.pth"):
            match = re.fullmatch(r"epoch_end_epoch(\d+)_issue(-?\d+)\.pth", file.name)
            if match:
                completed.append((int(match[1]), int(match[2]), file))
        if not completed:
            raise FileNotFoundError(f"No completed epoch checkpoints in {checkpoint}. Pass a .pth file.")
        checkpoint = max(completed)[2]
    require_file(checkpoint)
    return checkpoint


def execute(command):
    print(shlex.join(str(arg) for arg in command), flush=True)
    logfile = os.environ.get("GREPO_LOG_FILE")
    if not logfile:
        subprocess.run([str(arg) for arg in command], cwd=ROOT, check=True)
        return
    with open(logfile, "a", encoding="utf-8") as log:
        log.write(shlex.join(str(arg) for arg in command) + "\n")
        with subprocess.Popen([str(arg) for arg in command], cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def prepare_data(paths, repos, eval_repos, scope):
    sys.path.insert(0, str(ROOT / "GNN_Joint_Train"))
    from bugloc_data import (
        _load_graph_from_path, get_test_split_boundary, load_filtered_issue_ids,
        prepare_training_data_fast, save_filtered_issue_ids,
    )
    from grepo_progress import progress
    from prepare_query_cache import prepare_repo_cache
    from safetensors import safe_open

    validate_artifacts(paths, repos)
    paths["splits"].mkdir(parents=True, exist_ok=True)
    report = []
    for repo in progress(repos, "Preparing dataset", unit="repos", repo_of=str):
        graph = _load_graph_from_path(paths["graph"] / f"{repo}.timed.pt")
        with safe_open(paths["content"] / repo / f"{repo}_embeddings.safetensors", framework="pt") as embeddings:
            shape = embeddings.get_slice("embeddings").get_shape()
        if len(shape) != 2 or shape[0] < graph.num_nodes:
            raise ValueError(f"{repo} embedding shape {shape} does not cover {graph.num_nodes} graph nodes")
        anchor = json.loads((paths["anchor"] / repo / "anchor_node.json").read_text())
        rewriter = json.loads((paths["anchor"] / repo / "rewriter_output_post.json").read_text())
        data = prepare_training_data_fast(rewriter, anchor, {}, graph)
        ids = [int(sample[0]) for sample in data]
        train_ids, test_ids, _ = load_filtered_issue_ids(repo, str(paths["splits"]))
        held_out = scope == "manual" and repo in eval_repos
        if not ids:
            raise ValueError(f"{repo} has no eligible issues")
        if scope == "manual" or train_ids is None:
            # No held-out issue may generate GET training events. GAT uses all
            # training issues, while GET retains internal validation on those repos.
            boundary = min(ids) if held_out else get_test_split_boundary(repo, ids)
            save_filtered_issue_ids(repo, ids, boundary, str(paths["splits"]))
            train_ids, test_ids, _ = load_filtered_issue_ids(repo, str(paths["splits"]))
        if held_out and (train_ids or test_ids != set(ids)):
            raise ValueError(f"Invalid manual test split for {repo}")
        if train_ids & test_ids or (not held_out and not train_ids & set(ids)):
            raise ValueError(f"{repo} has overlapping splits or no eligible training issues")
        if repo in eval_repos and not test_ids & set(ids):
            raise ValueError(f"{repo} has no eligible validation issues")
        prepare_repo_cache(paths["dataset"], paths["cache"], repo)
        with (paths["cache"] / repo / "query_embeddings_cache.pkl").open("rb") as cache_file:
            cache = pickle.load(cache_file)
        if any(len(vector) != shape[1] for vector in cache.values()):
            raise ValueError(f"{repo} query and code embedding dimensions differ")
        report.append({"repo": repo, "valid_issues": len(ids), "train": len(train_ids & set(ids)),
                       "gat_train": len(train_ids & set(ids)) if repo in eval_repos else len(ids),
                       "validation": len(test_ids & set(ids)) if repo in eval_repos else 0,
                       "nodes": graph.num_nodes})
        del graph, anchor, rewriter, data, cache
        gc.collect()
    manifest = paths["output"] / f"prepared_{scope}.json"
    manifest.write_text(json.dumps({"dataset": str(paths["dataset"]), "repos": repos,
                                    "eval_repos": eval_repos, "counts": report}, indent=2))
    print(f"Prepared dataset report: {manifest}", flush=True)


def gat_command(args, paths, repos, eval_repos, run_dir):
    radius = args.hops if args.hops is not None else 1
    if args.scope == "manual":
        repos = eval_repos if args.stage == "eval" else [r for r in repos if r not in eval_repos]
    command = [
        sys.executable, "-u", ROOT / "GNN_Joint_Train/joint_train_arrange.py",
        "--joint_training", "--stream_joint_repos", "--repos", *repos,
        "--joint_test_repos", *eval_repos,
        "--anchor_root", paths["anchor"], "--pyggraph_root", paths["graph"],
        "--content_embedding_root", paths["content"], "--query_cache_dir", paths["cache"],
        "--query_cache_only", "--query_cache_strict", "--filtered_issue_ids_dir", paths["splits"],
        "--lazy_graphs", "--lazy_embeddings", "--joint_train_shuffle_mode", "by_repo",
        "--gnn_type", "gat", "--hidden_dim", "128", "--num_layers", "4", "--num_heads", "4",
        "--norm_type", "none", "--dropout", "0.2", "--input_dropout", "0.05", "--edge_dropout", "0.15",
        "--use_residual", "--residual_type", "concat", "--attention_dropout", "0.2",
        "--mlp_layers", "3", "--mlp_dropout", "0.1", "--optimizer", "adamw", "--weight_decay", "0",
        "--learning_rate", str(args.learning_rate),
        "--grad_accumulation_steps", str(args.effective_batch_size),
        "--loss_type", "rank", "--num_hops", str(radius), "--inferer_num_hops", str(radius),
        "--inferer_anchor_fix_positions", "--max_subgraph_size", "80000",
        "--eval_freq", "-1",
        "--save_checkpoint_freq", "0",
        "--epochs", str(args.epochs), "--max_train_issues_per_epoch", str(args.max_issues),
        "--checkpoint_dir", run_dir / "checkpoints", "--evaluation_cache_dir", run_dir / "evaluation",
        "--input_dim", "7" if args.candidates else "6",
        *E7_FLAGS[args.ablation],
    ]
    if args.hops is not None:
        command.append("--controlled_radius")
    if args.scope == "manual":
        command.append("--joint_exclude_test_repos_from_train")
    else:
        command.append("--eval_at_end")
    if args.candidates:
        directory = Path(args.candidates)
        for repo in repos:
            require_file(directory / f"{repo}.jsonl")
        command.extend([
            "--temporal_candidates_dir", directory, "--temporal_candidates_add_topn", "2000",
            "--temporal_candidates_no_inject", "--temporal_candidates_score_transform", "auto",
            "--temporal_candidates_score_feature", "--temporal_candidates_edge_gate",
            "--temporal_candidates_edge_gate_style", "residual_sigmoid",
            "--temporal_candidates_edge_gate_residual_alpha", "1.0",
            "--temporal_candidates_edge_gate_mode", "max", "--temporal_candidates_edge_gate_gamma", "2.0",
            "--temporal_candidates_edge_gate_combine", "multiply",
            "--temporal_candidates_expand_hops", "1", "--temporal_candidates_expand_topk", "150",
            "--temporal_candidates_expand_max_size", "80000",
        ])
    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        require_file(checkpoint)
        if args.stage != "eval" and not checkpoint.name.startswith("epoch_end_"):
            raise ValueError("Resume training from an epoch_end checkpoint.")
        command.extend(["--resume_from", checkpoint])
    if args.stage == "eval":
        if not args.checkpoint:
            raise ValueError("Evaluation requires --checkpoint.")
        command.append("--eval_only")
    return command


def train_get(args, paths, repos, eval_repos, run_dir):
    if args.checkpoint:
        raise ValueError("GETv2 stage starts a new run. Use epoch-end checkpoints with the GAT stages.")
    repos_path = run_dir / "repos.txt"
    eval_path = run_dir / "eval_repos.txt"
    repos_path.write_text("\n".join(repos) + "\n")
    # Select GET checkpoints using only internal splits of training repositories.
    dev = [r for r in repos if r not in eval_repos] if args.scope == "manual" else eval_repos
    eval_path.write_text("\n".join(dev) + "\n")
    execute([
        sys.executable, ROOT / "GNN_Joint_Train/build_grepo_joint_cochange_dyglib_dataset.py",
        "--repos_file", repos_path, "--eval_repos_file", eval_path,
        "--filtered_issue_ids_dir", paths["splits"], "--anchor_root", paths["anchor"],
        "--output_dir", paths["temporal"], "--split_strategy", "train_only",
    ])
    base = [sys.executable, "-u", ROOT / "GNN_Joint_Train/train_get_issue_conditioned_temporal_retriever.py",
            "--repos_file", repos_path, "--filtered_issue_ids_dir", paths["splits"],
            "--anchor_root", paths["anchor"], "--dyglib_run_dir", paths["temporal"]]
    execute(base + ["--run_dir", run_dir / "retriever", "--eval_repos_file", eval_path,
                    "--epochs", str(args.epochs), "--max_train_issues_per_epoch", str(args.max_issues),
                    "--no-dump_candidates"])
    execute(base + ["--run_dir", run_dir / "export", "--eval_repos_file", repos_path,
                    "--load_checkpoint", run_dir / "retriever/checkpoints/best.pt", "--only_dump_candidates",
                    "--dump_candidates_split", "all", "--dump_candidates_topn", "2000", "--dump_prescore_topn", "2000"])
    print(f"Temporal candidates: {run_dir / 'export/dumped_candidates'}", flush=True)


def run_gat(args, paths, repos, eval_repos, run_dir):
    execute(gat_command(args, paths, repos, eval_repos, run_dir))
    if args.scope == "manual" and args.stage in {"gat", "rerank"}:
        checkpoint = resolve_eval_checkpoint(run_dir / "checkpoints")
        print(f"Training complete. Evaluating {checkpoint} on {len(eval_repos)} held-out repositories.", flush=True)
        evaluation = argparse.Namespace(**{**vars(args), "stage": "eval", "checkpoint": str(checkpoint)})
        execute(gat_command(evaluation, paths, repos, eval_repos, run_dir))


def validate_preparation(paths, repos, eval_repos, scope, stage):
    manifest_path = paths["output"] / f"prepared_{scope}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}. Run modal_grepo.py::prepare --scope {scope} first.")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or (
        manifest.get("repos"), manifest.get("eval_repos"), manifest.get("dataset")
    ) != (repos, eval_repos, str(paths["dataset"])):
        raise ValueError("The dataset or repository selection changed. Rerun the prepare stage.")
    active_repos = eval_repos if stage == "eval" else repos
    validate_artifacts(paths, active_repos)
    for repo in active_repos:
        require_file(paths["splits"] / f"{repo}_filtered.pkl")
        if stage != "get":
            require_file(paths["cache"] / repo / "query_embeddings_cache.pkl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["check", "prepare", "pilot", "gat", "get", "rerank", "eval"], required=True)
    parser.add_argument("--scope", choices=["pilot", "holdout", "manual", "swebench-repos"], default="holdout")
    parser.add_argument("--dataset-root", default="")
    parser.add_argument("--output-root", default="/data/runs")
    parser.add_argument("--reuse", action="store_true", help="Reuse matching prepared files if complete")
    parser.add_argument("--repos-file", default="")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--max-issues", type=int, default=0)
    parser.add_argument("--effective-batch-size", type=int, default=1,
                        help="Successful issues per optimizer update for GAT and reranker training")
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                        help="Initial GAT or reranker learning rate for a fresh run")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--ablation", choices=E7_FLAGS, default="full")
    parser.add_argument("--hops", type=int, choices=range(4), help="E9 radius for both anchor groups")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--candidates", default="")
    args = parser.parse_args()
    if args.hops is not None and (args.stage not in {"gat", "pilot", "eval"} or args.candidates):
        parser.error("E9 requires the standard GAT without extra candidates.")
    if args.ablation != "full" and (args.stage not in {"gat", "pilot", "eval"} or args.candidates):
        parser.error("E7 feature ablations require the standard GAT without extra candidates.")
    if args.stage == "check":
        execute([sys.executable, ROOT / "GNN_Joint_Train/joint_train_arrange.py", "--help"])
        execute([sys.executable, ROOT / "GNN_Joint_Train/train_get_issue_conditioned_temporal_retriever.py", "--help"])
        print("GREPO dependencies ready.")
        return
    if args.epochs < 0 or args.max_issues < 0:
        parser.error("epochs and max-issues must be nonnegative")
    if args.effective_batch_size < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("effective batch size and learning rate must be positive and finite")
    if args.stage == "get" and (args.effective_batch_size != 1 or args.learning_rate != 1e-4):
        parser.error("The effective batch size and learning rate options apply to GAT and reranker training.")
    if args.scope == "swebench-repos" and args.stage not in {"prepare", "eval"}:
        parser.error("The swebench-repos scope supports only prepare and eval.")
    if args.stage == "eval":
        if not args.checkpoint:
            parser.error("Evaluation requires --checkpoint.")
        args.checkpoint = str(resolve_eval_checkpoint(args.checkpoint))
        print(f"Evaluating checkpoint: {args.checkpoint}", flush=True)
    if args.stage == "pilot":
        args.scope = "pilot"
    args.epochs = args.epochs or (1 if args.stage == "pilot" else 10)
    output_root = args.output_root
    if args.scope in {"manual", "swebench-repos"}:
        output_root = Path(output_root) / args.scope
    paths = dataset_paths(args.dataset_root, output_root, args.scope)
    repos, eval_repos = repository_lists(args.scope, args.repos_file)
    if args.stage == "prepare":
        if args.reuse:
            try:
                validate_preparation(paths, repos, eval_repos, args.scope, args.stage)
            except (FileNotFoundError, ValueError) as exc:
                print(f"Preparing {args.scope} on CPU. Existing preparation unavailable. {exc}", flush=True)
            else:
                print(f"Reusing verified {args.scope} preparation at {paths['output']}", flush=True)
                return
        prepare_data(paths, repos, eval_repos, args.scope)
        validate_preparation(paths, repos, eval_repos, args.scope, args.stage)
        return
    validate_preparation(paths, repos, eval_repos, args.scope, args.stage)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Run training through modal_grepo.py::train to allocate a GPU.")
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name} ({gpu.total_memory / 2**30:.1f} GiB VRAM)", flush=True)
    if args.stage == "rerank" and not args.candidates:
        parser.error("rerank requires --candidates pointing to the GETv2 export directory")
    token = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    variant = "" if args.ablation == "full" else f"_E7_{args.ablation}"
    if args.hops is not None:
        variant += f"_E9_{args.hops}hop"
    name = args.run_name or f"{args.stage}_{args.scope}{variant}_{token}"
    if Path(name).name != name or name in {".", ".."}:
        parser.error("run-name must be a directory name")
    run_dir = paths["output"] / "jobs" / name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "run.json").write_text(json.dumps(
        {**vars(args), "gpu_name": gpu.name, "gpu_memory_bytes": gpu.total_memory}, indent=2,
    ))
    os.environ["GREPO_LOG_FILE"] = str(run_dir / "training.log")
    print(f"Run output: {run_dir}", flush=True)
    if args.stage == "get":
        train_get(args, paths, repos, eval_repos, run_dir)
    else:
        run_gat(args, paths, repos, eval_repos, run_dir)
    print(f"Completed {args.stage}: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
