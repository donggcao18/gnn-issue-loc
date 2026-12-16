"""Select the files needed by dense retrieval and check them on CPU."""
import re
import sys
from pathlib import Path


def dense_files(repo, index):
    """Use the release listing because the number of Arrow shards varies by repo."""
    table = f"01_graph_construction/savedata/repos/{repo}"
    shards = sorted(key for key in index if key.startswith(table + "/") and key.endswith(".arrow"))
    if not shards:
        raise ValueError(f"No Arrow shards found in ModelScope for {table}")
    labels = f"03_graph_feature_construction/rewriter/{repo}"
    paths = [f"{table}/dataset_info.json", f"{table}/state.json", *shards,
             f"01_graph_construction/pyggraph/{repo}.timed.pt",
             f"{labels}/anchor_node.json", f"{labels}/rewriter_output_post.json"]
    rows = []
    for key in paths:
        entry = index.get(key, {})
        if not entry.get("Size") or not re.fullmatch("[0-9a-f]{64}", entry.get("Sha256") or ""):
            raise ValueError(f"Missing file or checksum in ModelScope for {key}")
        rows.append((key, entry["Size"], entry["Sha256"]))
    return rows


def check_dependencies():
    try:
        from typing_extensions import ParamSpec
        import datasets
        import torch
        import torch_geometric
        from transformers import AutoModel, AutoTokenizer, RobertaModel, RobertaTokenizerFast
    except ImportError as error:
        raise RuntimeError("Repair grepo-lib with modal run modal_prepare_lib.py::prepare") from error
    print("PyTorch", torch.__version__, flush=True)


def check_inputs(root, repos):
    from dense_retrieval import load_inputs

    for repo in repos:
        print(f"Checking {repo} under {root}", flush=True)
        load_inputs(root, repo)


if __name__ == "__main__":
    check_dependencies()
    check_inputs(Path(sys.argv[1]), sys.argv[2:])
