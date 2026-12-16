"""Select the files needed by dense retrieval and check them on CPU."""
import re
import sys
from pathlib import Path


def qwen_paths(repo):
    return (f"04_node_content_embeddings/get_content_embedding/{repo}/{repo}_embeddings.safetensors",
            f"05_query_embeddings/query_embeddings_output_{repo}/issue_query_embeddings.safetensors")


def dense_files(repo, index, models=()):
    """Use the release listing because the number of Arrow shards varies by repo."""
    paths = []
    if set(models) != {"qwen3"}:
        table = f"01_graph_construction/savedata/repos/{repo}"
        shards = sorted(key for key in index if key.startswith(table + "/") and key.endswith(".arrow"))
        if not shards:
            raise ValueError(f"No Arrow shards found in ModelScope for {table}")
        paths.extend([f"{table}/dataset_info.json", f"{table}/state.json", *shards])
    labels = f"03_graph_feature_construction/rewriter/{repo}"
    paths.extend([f"01_graph_construction/pyggraph/{repo}.timed.pt",
                  f"{labels}/anchor_node.json", f"{labels}/rewriter_output_post.json"])
    if "qwen3" in models:
        paths.extend(qwen_paths(repo))
    rows = []
    for key in paths:
        entry = index.get(key, {})
        if not entry.get("Size") or not re.fullmatch("[0-9a-f]{64}", entry.get("Sha256") or ""):
            raise ValueError(f"Missing file or checksum in ModelScope for {key}")
        rows.append((key, entry["Size"], entry["Sha256"]))
    return rows


def check_dependencies(need_text):
    try:
        from typing_extensions import ParamSpec
        import safetensors
        import torch
        import torch_geometric
        if need_text:
            import datasets
            from transformers import AutoModel, AutoTokenizer, RobertaModel, RobertaTokenizerFast
    except ImportError as error:
        raise RuntimeError("Repair grepo-lib with modal run modal_prepare_lib.py::prepare") from error
    print("PyTorch", torch.__version__, flush=True)


def check_inputs(root, repos, models):
    need_text = set(models) != {"qwen3"}
    check_dependencies(need_text)
    from tools.dense_retrieval import QwenVectors, load_inputs

    for repo in repos:
        print(f"Checking {repo} under {root}", flush=True)
        graph, _, rewrites, _ = load_inputs(root, repo, need_text)
        if "qwen3" in models:
            QwenVectors(root, repo, graph.num_nodes, rewrites)


if __name__ == "__main__":
    import argparse

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("repos", nargs="+")
    parser.add_argument("--models", default="")
    args = parser.parse_args()
    check_inputs(args.root, args.repos, args.models.split(","))
