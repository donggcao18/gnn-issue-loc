"""Populate grepo-lib from a notebook with modal run modal_prepare_lib.py::prepare."""

import subprocess
import sys
from pathlib import Path

import modal


app = modal.App("grepo-prepare-lib")
base_image = modal.Image.debian_slim(python_version="3.11")
lib_volume = modal.Volume.from_name("grepo-lib")
lib_mount = "/opt/grepo-lib"


@app.function(
    image=base_image,
    volumes={lib_mount: lib_volume},
    timeout=3600,
    memory=8192,
)
def prepare():
    """Install the GAT and GETv2 dependencies and persist the environment."""
    python = Path(lib_mount) / "venv-py311/bin/python"
    try:
        if not python.exists():
            subprocess.run([sys.executable, "-m", "venv", str(python.parents[1])], check=True)

        # Modal's PYTHONPATH can otherwise make pip count container-only
        # dependencies as installed in the persistent training environment.
        isolated = [str(python), "-I"]
        pip = isolated + ["-m", "pip", "install", "--no-cache-dir"]
        torch_version = subprocess.check_output(isolated + ["-c", """
from importlib.metadata import distributions
print(next((d.version for d in distributions() if d.name == "torch"), ""))
"""], text=True).strip()
        if torch_version != "2.7.0+cu126":
            subprocess.run(
                pip + ["torch==2.7.0", "--index-url", "https://download.pytorch.org/whl/cu126"],
                check=True,
            )
        subprocess.run(
            pip + [
                "torch==2.7.0",
                "typing-extensions==4.15.0",
                "torch-geometric==2.6.1",
                "numpy==1.26.4",
                "pyarrow==19.0.1",
                "pandas==2.2.3",
                "safetensors==0.5.3",
                "transformers==4.52.4",
                "scikit-learn==1.6.1",
                "datasets==3.3.2",
                "tqdm==4.67.1",
            ],
            check=True,
        )
        subprocess.run(isolated + ["-m", "pip", "check"], check=True)
        subprocess.run(isolated + ["-c", """
from typing_extensions import ParamSpec
import datasets, numpy, pandas, safetensors, sklearn, transformers
import torch
from transformers import RobertaModel, RobertaTokenizer
from torch_geometric.nn import GATConv

model = GATConv(6, 8, heads=4, edge_dim=32)
nodes = torch.randn(3, 6)
edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
model(nodes, edges, torch.randn(3, 32)).sum().backward()
print(f'GAT forward/backward passed. PyTorch {torch.__version__}, CUDA build {torch.version.cuda}')
"""], check=True)
        packages = subprocess.check_output(isolated + ["-m", "pip", "freeze"], text=True)
        (python.parents[1] / "requirements-installed.txt").write_text(packages)
    finally:
        lib_volume.commit()
    print(f"grepo-lib is ready. Training Python: {python}")


@app.function(
    image=base_image.run_commands(
        "python -m pip install --no-deps --target=/opt/dense "
        "sentence-transformers==4.1.0 einops==0.8.1 pillow==11.3.0"
    ),
    volumes={lib_mount: lib_volume.with_mount_options(read_only=True)},
    timeout=900,
    memory=8192,
)
def check_dense():
    """Test both inference import paths on CPU without downloading model weights."""
    import os

    python = str(Path(lib_mount) / "venv-py311/bin/python")
    for name, path, extra in (
        ("UniXcoder, CodeBERT and CodeSage", "",
         "from transformers import AutoModel, AutoTokenizer, RobertaModel, RobertaTokenizerFast"),
        ("CodeRankEmbed", "/opt/dense", "from sentence_transformers import SentenceTransformer; import einops"),
    ):
        print(f"Checking {name}", flush=True)
        subprocess.run([python, "-B", "-c", f"""
from typing_extensions import ParamSpec
import torch, datasets, torch_geometric, typing_extensions
{extra}
print('Imports passed', torch.__version__, typing_extensions.__file__)
"""], env=dict(os.environ, PYTHONPATH=path), check=True)
