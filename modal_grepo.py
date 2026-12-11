"""GREPO image and Volume mounts for the Modal training shell."""

import shlex
import subprocess
import sys
from pathlib import Path

import modal


local_root = Path(__file__).resolve().parent
remote_root = "/root/grepo"

training_paths = """\
export GREPO_DATA_ROOT="${GREPO_DATA_ROOT:-/data/dataset}"
export ANCHOR_ROOT="${ANCHOR_ROOT:-$GREPO_DATA_ROOT/03_graph_feature_construction/rewriter}"
export PYGGRAPH_ROOT="${PYGGRAPH_ROOT:-$GREPO_DATA_ROOT/01_graph_construction/pyggraph}"
export CONTENT_EMBEDDING_ROOT="${CONTENT_EMBEDDING_ROOT:-$GREPO_DATA_ROOT/04_node_content_embeddings/get_content_embedding}"
export QUERY_CACHE_DIR="${QUERY_CACHE_DIR:-/runs/query_cache}"
export FILTERED_ISSUE_IDS_DIR="${FILTERED_ISSUE_IDS_DIR:-/runs/filtered_issue_ids}"
export DYGLIB_RUN_DIR="${DYGLIB_RUN_DIR:-/runs/dyglib}"
export RUN_ROOT="${RUN_ROOT:-/runs/release_runs}"
"""

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("torch==2.7.0", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install(
        "torch-geometric==2.6.1",
        "numpy==1.26.4",
        "pandas==2.2.3",
        "safetensors==0.5.3",
        "transformers==4.52.4",
        "scikit-learn==1.6.1",
        "datasets==3.3.2",
        "tqdm==4.67.1",
    )
    .run_commands(
        f"mkdir -p {remote_root}/configs",
        f"printf '%s\\n' {shlex.join(training_paths.splitlines())} > {remote_root}/configs/paths.env",
    )
    .workdir(remote_root)
)

for folder, pattern in (
    ("GNN_Joint_Train", "**/*.py"),
    ("tools", "**/*.py"),
    ("examples/commands", "**/*.sh"),
    ("configs/repos", "**/*.txt"),
    ("third_party/DyGLib", "**/*.py"),
):
    image = image.add_local_dir(
        local_root / folder,
        f"{remote_root}/{folder}",
        ignore=~modal.FilePatternMatcher(pattern),
    )

app = modal.App("grepo-training")
data_volume = modal.Volume.from_name("grepo-data")
runs_volume = modal.Volume.from_name("grepo-runs")


@app.function(image=image)
def check_dependencies():
    """Build and check the training image on a CPU container."""
    import torch

    for script in (
        "tools/prepare_query_cache.py",
        "GNN_Joint_Train/joint_train_arrange.py",
        "GNN_Joint_Train/train_get_issue_conditioned_temporal_retriever.py",
    ):
        subprocess.run(
            [sys.executable, script, "--help"],
            cwd=remote_root,
            stdout=subprocess.DEVNULL,
            check=True,
        )
    print(f"GREPO dependency check passed (PyTorch {torch.__version__}, CUDA build {torch.version.cuda}).")


@app.function(
    image=image,
    gpu="L4",
    volumes={"/data": data_volume.with_mount_options(read_only=True), "/runs": runs_volume},
)
def training_shell():
    """Provide the image and mount configuration for the interactive shell."""
