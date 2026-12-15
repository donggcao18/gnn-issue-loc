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
# Only CodeRankEmbed needs these additional packages. Keep them separate from
# the read-only training venv and avoid installing another copy of PyTorch.
coderank_image = image.run_commands(
    "python -m pip install --no-deps --target=/opt/grepo-dense "
    "sentence-transformers==4.1.0 einops==0.8.1 pillow==11.3.0"
)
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
    if folder in ("GNN_Joint_Train", "tools", "configs/repos"):
        coderank_image = coderank_image.add_local_dir(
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


def run_dense(model, dataset_root, repos, batch_size, max_issues):
    from uuid import uuid4

    if not Path(library_python).is_file():
        raise FileNotFoundError("Prepare grepo-lib with modal_prepare_lib.py::prepare first.")
    data_volume.reload()
    output = f"/data/runs/dense/{model}/{uuid4().hex[:12]}"
    command = [library_python, "-u", f"{remote_root}/tools/dense_retrieval.py",
               "--model", model, "--dataset-root", dataset_root, "--output", output,
               "--batch-size", str(batch_size), "--max-issues", str(max_issues)]
    if repos:
        command.extend(["--repos", *repos.split(",")])
    env = {**os.environ, "HF_HOME": "/data/runs/dense/huggingface"}
    if model == "coderankembed":
        env["PYTHONPATH"] = "/opt/grepo-dense"
    try:
        subprocess.run(command, cwd=remote_root, check=True, env=env)
    finally:
        data_volume.commit()
    print(f"Saved results to {output}/summary.json")


@app.function(image=image, gpu=training_gpu, volumes=volumes, timeout=86400, cpu=4, memory=32768)
def unixcoder(dataset_root: str = "/data/datasets/Grepo-LFS", repos: str = "",
              batch_size: int = 128, max_issues: int = 0):
    run_dense("unixcoder", dataset_root, repos, batch_size, max_issues)


@app.function(image=coderank_image, gpu=training_gpu, volumes=volumes, timeout=86400, cpu=4, memory=32768)
def coderankembed(dataset_root: str = "/data/datasets/Grepo-LFS", repos: str = "",
                  batch_size: int = 128, max_issues: int = 0):
    run_dense("coderankembed", dataset_root, repos, batch_size, max_issues)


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
