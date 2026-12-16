"""Run GREPO on Modal. Set GREPO_DATA_VOLUME for /data and GREPO_GPU for training."""

import json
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


def mount_code(base, folders):
    """Ship only the scripts and repo lists used by the selected job."""
    for folder, pattern in folders:
        base = base.add_local_dir(
            local_root / folder, f"{remote_root}/{folder}",
            ignore=~modal.FilePatternMatcher(pattern),
        )
    return base


shared = [("GNN_Joint_Train", "**/*.py"), ("tools", "**/*.py"), ("configs/repos", "**/*.txt")]
training = [("examples/commands", "**/*.sh"), ("third_party/DyGLib", "**/*.py")]
coderank_image = mount_code(coderank_image, shared)
image = mount_code(image, shared + training)
image = image.add_local_file(local_root / "configs/paths.modal.env", f"{remote_root}/configs/paths.env")

resources = dict(volumes=volumes, timeout=86400, cpu=4, memory=32768)


def run_script(script, arguments, *, env=None, read_only=False):
    """Run in the shared Python environment and persist job outputs on exit."""
    if not Path(library_python).is_file():
        raise FileNotFoundError("Prepare grepo-lib with modal run modal_prepare_lib.py::prepare first.")
    data_volume.reload()
    flags = ["-B", "-u"] if read_only else ["-u"]
    command = [library_python, *flags, f"{remote_root}/tools/{script}", *arguments]
    try:
        subprocess.run(command, cwd=remote_root, env=env, check=True)
    finally:
        if not read_only:
            data_volume.commit()


def run_pipeline(arguments):
    run_script("modal_pipeline.py", arguments)


@app.function(image=image, **resources)
def prepare(scope: str = "pilot", dataset_root: str = "", repos_file: str = "", reuse: bool = False):
    """Validate artifacts and prepare query caches and issue splits on CPU."""
    run_pipeline([
        "--stage", "prepare", "--scope", scope,
        "--dataset-root", dataset_root, "--repos-file", repos_file,
        *(["--reuse"] if reuse else []),
    ])


@app.function(image=image, **resources)
def check_dependencies():
    run_pipeline(["--stage", "check"])


@app.function(image=image, volumes=volumes, timeout=7200, cpu=1, memory=4096)
def check_dense_inputs(dataset_root: str, repos: str, models: str = ""):
    """Check the shared environment and existing inputs without modifying the dataset."""
    run_script("dense_inputs.py", [dataset_root, *repos.split(","), "--models", models],
               env={**os.environ, "PYTHONPATH": ""}, read_only=True)


def run_dense(model, dataset_root, repos, batch_size, max_issues, chunk_size):
    from uuid import uuid4

    output = f"/data/runs/dense/{model}/{uuid4().hex[:12]}"
    args = ["--model", model, "--dataset-root", dataset_root, "--output", output,
            "--batch-size", str(batch_size), "--chunk-size", str(chunk_size),
            "--max-issues", str(max_issues)]
    if repos:
        args.extend(["--repos", *repos.split(",")])
    env = {**os.environ, "HF_HOME": "/data/runs/dense/huggingface",
           "PYTHONPATH": "/opt/grepo-dense" if model == "coderankembed" else ""}
    run_script("dense_retrieval.py", args, env=env)
    print(f"Saved results to {output}/summary.json")
    result = json.loads((Path(output) / "summary.json").read_text())
    result["output"] = output
    first_repo = next(iter(result["repositories"]))
    with (Path(output) / f"{first_repo}.jsonl").open(encoding="utf8") as stream:
        result["example"] = json.loads(next(stream))
    return result


@app.function(image=image, **resources)
def qwen3(dataset_root: str = "/data/datasets/Grepo-LFS", repos: str = "",
          batch_size: int = 1024, max_issues: int = 0, chunk_size: int = 8192):
    """Rank stored Qwen3 vectors on CPU. No encoder batches are needed."""
    return run_dense("qwen3", dataset_root, repos, batch_size, max_issues, chunk_size)


@app.function(image=image, gpu=training_gpu, **resources)
def unixcoder(dataset_root: str = "/data/datasets/Grepo-LFS", repos: str = "",
              batch_size: int = 1024, max_issues: int = 0, chunk_size: int = 8192):
    return run_dense("unixcoder", dataset_root, repos, batch_size, max_issues, chunk_size)


@app.function(image=image, gpu=training_gpu, **resources)
def codesage(dataset_root: str = "/data/datasets/Grepo-LFS", repos: str = "",
             batch_size: int = 1024, max_issues: int = 0, chunk_size: int = 8192):
    return run_dense("codesage", dataset_root, repos, batch_size, max_issues, chunk_size)


@app.function(image=image, gpu=training_gpu, **resources)
def codebert(dataset_root: str = "/data/datasets/Grepo-LFS", repos: str = "",
             batch_size: int = 1024, max_issues: int = 0, chunk_size: int = 8192):
    return run_dense("codebert", dataset_root, repos, batch_size, max_issues, chunk_size)


@app.function(image=coderank_image, gpu=training_gpu, **resources)
def coderankembed(dataset_root: str = "/data/datasets/Grepo-LFS", repos: str = "",
                  batch_size: int = 1024, max_issues: int = 0, chunk_size: int = 8192):
    return run_dense("coderankembed", dataset_root, repos, batch_size, max_issues, chunk_size)


@app.local_entrypoint()
def dense(model: str, dataset_root: str, repos: str, result_file: str,
          batch_size: int = 1024, max_issues: int = 0, chunk_size: int = 8192):
    """Return only summary metrics and one example to the notebook."""
    jobs = {"unixcoder": unixcoder, "coderankembed": coderankembed,
            "codesage": codesage, "codebert": codebert, "qwen3": qwen3}
    if model not in jobs:
        raise ValueError(f"Choose a dense model from {list(jobs)}")
    result = jobs[model].remote(dataset_root, repos, batch_size, max_issues, chunk_size)
    Path(result_file).write_text(json.dumps(result, indent=2), encoding="utf8")


@app.function(image=image, gpu=training_gpu, **resources)
def train(
    stage: str = "pilot", epochs: int = 0, max_issues: int = 0,
    dataset_root: str = "", repos_file: str = "", scope: str = "holdout",
    run_name: str = "", checkpoint: str = "", candidates: str = "",
    effective_batch_size: int = 1, learning_rate: float = 1e-4,
    ablation: str = "full", hops: int = -1,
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
        "--ablation", ablation,
        *(["--hops", str(hops)] if hops != -1 else []),
    ])


@app.function(image=image, gpu="L4", **resources)
def training_shell():
    """Optional interactive shell using the same Volumes and environment."""
