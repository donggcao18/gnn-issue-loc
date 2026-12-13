"""Run GREPO on Modal. Set GREPO_DATA_VOLUME for /data and GREPO_GPU for training."""

import os
import subprocess
from pathlib import Path

import modal


local_root = Path(__file__).resolve().parent
remote_root = "/root/grepo"
library_python = "/opt/grepo-lib/venv-py311/bin/python"
app = modal.App("grepo-training")
data_volume_name = os.environ.get("GREPO_DATA_VOLUME", "grepo-data-selective")
training_gpu = os.environ.get("GREPO_GPU", "L4")
data_volume = modal.Volume.from_name(data_volume_name)
lib_volume = modal.Volume.from_name("grepo-lib")
volumes = {
    "/data": data_volume,
    "/opt/grepo-lib": lib_volume.with_mount_options(read_only=True),
}

# Match the Python base image used by modal_prepare_lib.py.
image = modal.Image.debian_slim(python_version="3.11").env({
    "PYTHONUNBUFFERED": "1",
    "GREPO_DATA_VOLUME": data_volume_name,
    "GREPO_GPU": training_gpu,
})
for folder, pattern in (
    ("GNN_Joint_Train", "**/*.py"),
    ("tools", "**/*.py"),
    ("examples/commands", "**/*.sh"),
    ("configs/repos", "**/*.txt"),
    ("third_party/DyGLib", "**/*.py"),
):
    image = image.add_local_dir(
        local_root / folder, f"{remote_root}/{folder}",
        ignore=~modal.FilePatternMatcher(pattern),
    )
image = image.add_local_file(local_root / "configs/paths.modal.env", f"{remote_root}/configs/paths.env")


def run_pipeline(arguments):
    if not Path(library_python).is_file():
        raise FileNotFoundError(
            f"Missing {library_python}. Run modal run modal_prepare_lib.py::prepare first."
        )
    try:
        subprocess.run(
            [library_python, "-u", f"{remote_root}/tools/modal_pipeline.py", *arguments],
            cwd=remote_root, check=True,
        )
    finally:
        data_volume.commit()


@app.function(image=image, volumes=volumes, timeout=86400, cpu=4, memory=32768)
def prepare(scope: str = "pilot", dataset_root: str = "", repos_file: str = "", reuse: bool = False):
    """Validate artifacts and prepare query caches and issue splits on CPU."""
    run_pipeline([
        "--stage", "prepare", "--scope", scope,
        "--dataset-root", dataset_root, "--repos-file", repos_file,
        *(["--reuse"] if reuse else []),
    ])


@app.function(image=image, volumes=volumes, timeout=86400, cpu=4, memory=32768)
def check_dependencies():
    run_pipeline(["--stage", "check"])


@app.function(image=image, gpu=training_gpu, volumes=volumes,
              timeout=86400, cpu=4, memory=32768)
def train(
    stage: str = "pilot", epochs: int = 0, max_issues: int = 0,
    dataset_root: str = "", repos_file: str = "", scope: str = "holdout",
    run_name: str = "", checkpoint: str = "", candidates: str = "",
    effective_batch_size: int = 1, learning_rate: float = 1e-4,
):
    """Run pilot, gat, get, rerank, or eval, saving outputs under /data/runs."""
    if stage not in {"pilot", "gat", "get", "rerank", "eval"}:
        raise ValueError("stage must be pilot, gat, get, rerank, or eval")
    run_pipeline([
        "--stage", stage, "--epochs", str(epochs), "--max-issues", str(max_issues),
        "--scope", "pilot" if stage == "pilot" else scope,
        "--dataset-root", dataset_root, "--repos-file", repos_file,
        "--run-name", run_name, "--checkpoint", checkpoint, "--candidates", candidates,
        "--effective-batch-size", str(effective_batch_size), "--learning-rate", str(learning_rate),
    ])


@app.function(image=image, gpu="L4", volumes=volumes, timeout=86400, cpu=4, memory=32768)
def training_shell():
    """Optional interactive shell using the same Volumes and environment."""
