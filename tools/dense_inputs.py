"""Check that the prepared GREPO data can be opened before starting a GPU."""
import sys
from pathlib import Path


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
