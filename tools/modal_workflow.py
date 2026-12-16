"""Local orchestration for modal.ipynb. Model and dataset logic lives in modal_pipeline.py."""
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from tools.modal_pipeline import E7_FLAGS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/repos"
SCOPES = {
    "manual_train_59.txt": "manual",
    "pilot_repos.txt": "pilot",
    "grepo_swebench_repos.txt": "swebench-repos",
}
API = "https://modelscope.cn/api/v1/datasets/qingpingmomo/Grepo/repo"


def inventory():
    with requests.Session() as client:
        client.mount("https://", HTTPAdapter(max_retries=Retry(
            total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        entries = {}
        page = 1
        while True:
            response = client.get(API + "/tree", params=dict(Revision="master", Root="",
                Recursive="True", PageSize=500, PageNumber=page), timeout=(15, 90))
            response.raise_for_status()
            data = response.json()["Data"]
            rows = data["Files"]
            count = len(entries)
            entries.update((x["Path"], x) for x in rows)
            if not rows or len(entries) != count + len(rows):
                raise RuntimeError("Incomplete or repeated metadata page. Retry the preview.")
            if len(entries) == int(data["TotalCount"]):
                return entries
            page += 1


def required_files(r):
    base = f"03_graph_feature_construction/rewriter/{r}"
    return [f"{base}/anchor_node.json", f"{base}/rewriter_output_post.json",
            f"05_query_embeddings/query_embeddings_output_{r}/issue_query_embeddings.safetensors",
            f"01_graph_construction/pyggraph/{r}.timed.pt",
            f"04_node_content_embeddings/get_content_embedding/{r}/{r}_embeddings.safetensors"]


def names(path):
    return [name for line in path.read_text(encoding="utf-8-sig").splitlines()
            if (name := line.partition("#")[0].strip())]


def select_repos(source, scope, extra_exclude):
    pool = names(CONFIGS / source)
    if scope == "manual":
        test = names(CONFIGS / "manual_eval_9.txt")
        if len(pool) != 59 or len(test) != 9:
            raise ValueError("Expected 59 training and 9 test repositories.")
        pool += test
    allowed = set(names(CONFIGS / "repos_train_swe_bench_holdout.txt"))
    if scope == "swebench-repos":
        swebench = {name.rsplit("/", 1)[-1] for name in names(CONFIGS / "eval_repo_swe_bench.txt")}
        allowed = (swebench & set(names(CONFIGS / "repos_86.txt"))) - allowed
    skipped = set(names(ROOT / "exclude.txt")) | set(extra_exclude)
    if scope == "manual" and skipped.intersection(pool):
        raise ValueError(f"Excluded manual repositories {sorted(skipped.intersection(pool))}")
    unknown = (set(pool) - allowed) | (skipped - set(names(CONFIGS / "repos_86.txt")))
    if unknown or len(pool) != len(set(pool)):
        raise ValueError(f"Check duplicate input names or unknown/ineligible names {unknown}")
    return [r for r in pool if r not in skipped]


def plan_files(index, selected, max_file_gb):
    groups = []
    repos, files = [], []
    missing = []
    for repo in selected:
        paths = required_files(repo)
        bad = [k for k in paths if not index.get(k, {}).get("Size")
               or not re.fullmatch("[0-9a-f]{64}", index[k].get("Sha256") or "")]
        if bad:
            missing.extend(bad)
            continue
        rows = [(k, index[k]["Size"], index[k]["Sha256"]) for k in paths]
        if max_file_gb is not None and max(x[1] for x in rows) > max_file_gb * 1e9:
            print("Skipped by file limit", repo)
            continue
        repos.append(repo)
        files.extend(rows)
        rows.sort(key=lambda row: (row[1], row[0]))
        groups.append(dict(repo=repo, files=rows, size=sum(row[1] for row in rows)))
    if missing:
        raise ValueError(f"Missing files or checksums {missing}")
    groups.sort(key=lambda group: (group["size"], group["repo"]))
    return repos, files, groups


def evaluation_repos(scope, repos):
    if scope == "manual":
        if len(repos) != 68:
            raise ValueError("Remove the file limit to retain the full manual split.")
        return names(CONFIGS / "manual_eval_9.txt")
    if scope == "holdout":
        dev = sorted(set(repos) & set(names(CONFIGS / "grepo_dev_swe_bench_holdout.txt")))
        if not dev:
            raise ValueError("Include a validation repository in the holdout selection.")
        return dev
    return repos


@dataclass
class ModalRun:
    """One notebook experiment, from repository selection through evaluation."""

    source: str = "manual_train_59.txt"
    env: str = "main"
    volume: str = "grepo-data-selective"
    root: str = "/data/datasets/Grepo-LFS"
    gpu: str = "A100-40GB"
    reuse: bool = False
    verify_only: bool = False
    workers: int = 8
    extra_exclude: tuple = ()
    max_file_gb: float | None = None
    _prepared: tuple | None = field(default=None, init=False)

    def __post_init__(self):
        if type(self.workers) is not int or not 1 <= self.workers <= 8:
            raise ValueError("Choose 1 to 8 download workers.")
        if self.max_file_gb is not None and self.max_file_gb <= 0:
            raise ValueError("Set max_file_gb to a positive number or None.")
        self.scope = SCOPES.get(self.source, "holdout")
        self._selected = select_repos(self.source, self.scope, self.extra_exclude)
        self.repos, self.files, self.groups = self._selected.copy(), [], []
        if not self.reuse or self.verify_only or self.max_file_gb is not None:
            self.repos, self.files, self.groups = plan_files(
                inventory(), self._selected, self.max_file_gb)
        if len(self.repos) < (1 if self.scope == "swebench-repos" else 2):
            raise ValueError("Too few repositories for the selected scope.")
        self.validation = evaluation_repos(self.scope, self.repos)

    def preview(self):
        print(f"{self.scope} | {self.env} | {self.volume} | {self.root}")
        if self.scope == "manual":
            print("Training (59)", self.repos[:-9])
            print("Test (9)", self.validation)
        else:
            print("Selected", self.repos, "Evaluation", self.validation)
        if self.files:
            size = sum(row[1] for row in self.files) / 1e9
            print(f"{len(self.files)} files, {size:.3f} GB including existing files")
            for group in self.groups:
                print(group["repo"], round(group["size"] / 1e9, 3), "GB")

    def _launch(self, target, *args, detach=False):
        command = [sys.executable, "-m", "modal", "run", "--env", self.env]
        if detach:
            command.append("--detach")
        runtime = dict(os.environ, GREPO_DATA_VOLUME=self.volume, GREPO_GPU=self.gpu)
        subprocess.run([*command, target, *args], cwd=ROOT, env=runtime, check=True)

    def _check_selection(self):
        if self._selected != select_repos(self.source, self.scope, self.extra_exclude):
            raise RuntimeError("Repository selection changed. Rerun the settings and preview cells.")

    def transfer(self):
        self._check_selection()
        if self.reuse and not self.verify_only:
            print("Using files on the existing volume.")
            return
        self._prepared = None
        plan = dict(groups=self.groups, files=self.files, api=API, root=self.root, workers=self.workers)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf8")
            flags = ["--verify-only"] if self.verify_only else []
            self._launch("modal_transfer.py::main", "--plan-file", str(path), *flags)
        print(f"Verified {len(self.files)} files")

    def _dataset_args(self):
        self._check_selection()
        filename = {"manual": "grepo_selected_manual.txt",
                    "swebench-repos": "grepo_selected_swebench_repos.txt"}.get(self.scope, "grepo_selected.txt")
        path = CONFIGS / filename
        path.write_text("\n".join(self.repos) + "\n", encoding="utf8")
        return ["--scope", self.scope, "--dataset-root", self.root,
                "--repos-file", path.relative_to(ROOT).as_posix()]

    def prepare(self):
        if self.verify_only:
            raise ValueError("Verification only. Disable verify_only to prepare the dataset.")
        self._prepared = None
        args = self._dataset_args()
        if not self.reuse:
            self._launch("modal_grepo.py::check_dependencies")
        flags = ["--reuse"] if self.reuse else []
        self._launch("modal_grepo.py::prepare", *args, *flags)
        self._prepared = self._preparation_key()

    def _preparation_key(self):
        return self.env, self.volume, self.root, self.scope, tuple(self.repos), tuple(self.validation)

    def _gpu_job(self, *args, ablation, hops):
        if ablation not in E7_FLAGS:
            raise ValueError(f"Choose one variant from {list(E7_FLAGS)}.")
        if hops is not None:
            if type(hops) is not int or hops not in range(4):
                raise ValueError("E9 hops must be 0, 1, 2 or 3.")
            args = (*args, "--hops", str(hops))
        if self.verify_only or self._prepared != self._preparation_key():
            self.prepare()
        self._launch("modal_grepo.py::train", *args, "--ablation", ablation, *self._dataset_args(),
                     detach=self.scope != "manual")

    def train(self, epochs=10, max_issues=0, effective_batch_size=1, learning_rate=1e-4,
              ablation="full", hops=None):
        if self.scope == "swebench-repos":
            raise ValueError("Use evaluate(checkpoint) for the SWE-bench repositories.")
        stage = "pilot" if self.scope == "pilot" else "gat"
        self._gpu_job("--stage", stage, "--epochs", str(epochs), "--max-issues", str(max_issues),
                      "--effective-batch-size", str(effective_batch_size),
                      "--learning-rate", str(learning_rate), ablation=ablation, hops=hops)

    def evaluate(self, checkpoint, ablation="full", hops=None):
        if not checkpoint:
            raise ValueError("Select a checkpoint file or its job directory.")
        self._gpu_job("--stage", "eval", "--checkpoint", checkpoint, ablation=ablation, hops=hops)
