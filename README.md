# Repository-Level Bug Localization with Graph Neural Networks

**Deep Learning Course Project**

## Project overview

Our project uses graph neural networks (GNNs) to narrow the search for a bug in a Python repository. The input is a GitHub issue title and description plus a snapshot of the repository from before the fix. The output is a ranked list of likely fix locations. For example, a crash reported in a public API might require a change to a helper function in another file. A graph can connect the two through a function call.

## Dataset

We use GREPO, a benchmark with **47,294 bug-fixing tasks across 86 Python repositories**. Each task pairs an issue with a historical code graph and uses its linked pull request to label the code locations changed by the fix. [GREPO dataset on ModelScope](https://modelscope.cn/datasets/qingpingmomo/Grepo)

## Model pipeline

1. **Represent the repository as a graph.** Nodes represent directories, files, classes, and functions. Edges capture relationships such as containment, calls, and class inheritance.
2. **Retrieve candidate locations.** Code similarity identifies starting points from the issue text. The GETv2 temporal retriever adds candidates using signals from previous code changes.
3. **Rerank candidates with a GNN.** The pipeline extracts a smaller graph around the starting points. A graph attention network (GAT) uses the connections in that subgraph to score and rank code locations for the issue.

## Evaluation

The example workflow splits issues by time within each repository and evaluates on later issues from nine repositories. The evaluation script reports **Hit@1, Hit@5, Hit@10, and Hit@20**. For each issue, Hit@K is the fraction of locations changed by the fix that appear in the top K predictions. If a fix changes three locations and two appear in the top 10, that issue scores 2/3 at Hit@10. The reported score averages across test issues.

The repository also includes experiment scripts for testing on repositories held out of training and for varying the number of repositories used to train the reranker.

## Run the project

### Dense retrieval on Modal

Open [dense_retrieval.ipynb](dense_retrieval.ipynb) in the project directory. On Kaggle the notebook clones the `exp` branch if the project is absent. To run local edits on Kaggle before pushing, run `python tools/export_dense_notebook.py` and upload `runs/dense_retrieval_kaggle.ipynb`. Regenerate that copy after changing the source.

The notebook has six steps. Set the experiment options, confirm the test repositories, prepare and check the inputs on CPU, run the encoders, compare Hit@K and inspect example matches. The last two steps read local JSON summaries and can be repeated without GPU inference.

**Run through step 3 to prepare data without a GPU.** With `prepare_inputs = True`, the notebook checks file sizes against ModelScope and restores missing or wrong-sized files to the selected Modal volume. It downloads all required Arrow shards, `dataset_info.json` and `state.json` under `01_graph_construction/savedata/repos/<repo>/`, plus any missing graphs, query rewrites and labels. Transfers resume partial files and verify downloads with SHA-256. No Qwen embeddings or GAT training are required. On subsequent runs, `prepare_inputs = False` skips ModelScope and still opens each dataset on CPU.

The dense Kaggle notebook reads `MODAL_TOKEN_ID_lv` and `MODAL_TOKEN_SECRET_lv`. Use credentials for the workspace that owns both the data volume and `grepo-lib`. The same volume name in another workspace can refer to different data.

The default selection is `models = ["codesage", "codebert"]`. Each selected encoder runs in its own paid GPU job. To compare all four in one notebook, use `models = ["codesage", "codebert", "unixcoder", "coderankembed"]`.

| Model key | Frozen checkpoint | Encoding |
|---|---|---|
| `codesage` | [CodeSage Base v2](https://huggingface.co/codesage/codesage-base-v2) | Append EOS and use the model's masked mean pooler. The tokenizer and model use the same pinned revision. |
| `codebert` | [CodeBERT Base](https://huggingface.co/microsoft/codebert-base) | Use standard RoBERTa special tokens and mean-pool the last hidden states over non-padding tokens. |
| `unixcoder` | [UniXcoder Base](https://huggingface.co/microsoft/unixcoder-base) | Use the encoder-only prefix and masked mean pooling. |
| `coderankembed` | [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed) | Use the sentence embedding model with a search instruction on queries only. |

| Where to look | What it controls |
|---|---|
| [Manual test list](configs/repos/manual_eval_9.txt) | Default evaluation repositories |
| [Preparation](modal_transfer.py) and [input checks](tools/dense_inputs.py) | Restore the selected files once, then open the graph, raw node table, rewrites and labels on CPU. Validation failures stop the run before GPU inference. |
| [Modal launcher](modal_grepo.py) | Run the CPU check and GPU jobs using the read-only environment on `grepo-lib`. CodeSage and CodeRankEmbed load their publishers' custom code. |
| [Retrieval and metrics](tools/dense_retrieval.py) | Encode queries and code, score candidates in memory and save predictions. Model weights are cached in `/data/runs/dense/huggingface`. |

For a short first run, set `repositories = ["geopandas"]` and `max_issues = 2`. Each issue still searches its entire historical snapshot. Use `[]` and `0` for the complete [manual test set](configs/repos/manual_eval_9.txt).

Each encoder processes the issue rewrites and the node path, name and attributes with a 512-token limit. Each function or class receives its highest cosine similarity across the issue's rewrites. The graph determines which nodes existed at that commit. The GAT data loader determines issue eligibility and ground truth. No training checkpoint or preparation report is required.

Each job prints its output directory under `/data/runs/dense/<model>/`. The per-repository JSONL files contain the top 20 matches for each issue. The file `summary.json` reports Hit@1, Hit@5, Hit@10 and Hit@20 per repository and averaged across issues.

### 1. Set up the environment and data

Run the commands from the repository root in a Linux Bash environment. The Conda environment pins Linux packages.

```bash
conda env create -f repognn_environment.yaml
conda activate repognn
```

Download and extract the benchmark artifacts, or extract an existing archive. Replace the example paths and URL with your own values. [Dataset setup guide](release/DATASET.md)

```bash
# Download and extract from a direct archive URL
bash scripts/data/download_grepo_data.sh --url "DATASET_ARCHIVE_URL" --output_dir "/path/to/data" --extract

# Or extract an archive you already have
bash scripts/data/prepare_from_local_archive.sh --archive "/path/to/archive.zip" --output_dir "/path/to/data"

cp configs/paths.example.env configs/paths.env
# Edit configs/paths.env to point to your extracted data and output directory.
bash scripts/data/verify_data_layout.sh
```

Supply the benchmark's 86-repository list at `configs/repos/repos_86.txt`. Copy the included [nine-repository evaluation list](GNN_Joint_Train/eval_repos_9.txt) to `configs/repos/eval_repos_9.txt`. The scaling example also requires the subset lists under `configs/repos/repo_splits_scaling/`.

### Run on Modal from Kaggle or a terminal

Open [modal.ipynb](modal.ipynb) from the project root or use the Kaggle checkout of the `exp` branch. On Kaggle, attach the `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` secrets. The default manual run trains on 59 repositories for 10 epochs and evaluates the final checkpoint on nine held-out repositories. **Run All launches a paid GPU job by default.**

Use the configuration cell to choose the volume, GPU and run settings. Set `reuse_prepared_data = True` to skip transfer and check existing preparation on CPU. With no size cap this also skips the ModelScope listing. Set `verify_only = True` to check stored files and stop there, or `start_training = False` with an empty checkpoint to stop after preparation. To evaluate a saved model, set `eval_checkpoint` to its Modal path.

| File | Responsibility |
|---|---|
| [tools/modal_workflow.py](tools/modal_workflow.py) | Select repositories, preview files and launch jobs from the notebook. |
| [modal_transfer.py](modal_transfer.py) | Transfer files in parallel, resume partial downloads and verify checksums. |
| [modal_grepo.py](modal_grepo.py) | Mount `grepo-lib` read-only at `/opt/grepo-lib` and the data volume at `/data`. Run the selected job with Python 3.11. |
| [tools/modal_pipeline.py](tools/modal_pipeline.py) | Prepare the dataset and invoke the training and evaluation scripts. |

Manual jobs write to `/data/runs/manual/jobs`. To change the default `grepo-data-selective` volume, set `GREPO_DATA_VOLUME` in the CLI environment or edit `volume` in the notebook.

Use the same Modal environment in which you created the Volumes. With the Python 3.11 environment already installed on `grepo-lib`, check the training imports.

```bash
modal run modal_grepo.py::check_dependencies
```

Prepare the two pilot repositories on CPU, then launch a one-epoch GAT run on an L4.

```bash
modal run modal_grepo.py::prepare --scope pilot
modal run --detach modal_grepo.py::train --stage pilot
```

The preparation step checks for missing files and Git LFS pointers, checks embedding dimensions, converts the query cache, and creates splits for eligible issues when split files are absent. Existing split files are reused. If your dataset is elsewhere within the Volume, pass `--dataset-root /data/your-folder` to both commands.

After the pilot, prepare the SWE-bench repository holdout and measure a capped GAT run before launching the full training run.

```bash
modal run modal_grepo.py::prepare --scope holdout
modal run --detach modal_grepo.py::train --stage gat --epochs 1 --max-issues 500
modal run --detach modal_grepo.py::train --stage gat --epochs 10
```

To request an H100, set `GREPO_GPU=H100` for the launch or set `gpu="H100"` in the notebook. Keep the dataset root, scope, repository list, and Volume the same as for preparation. The GPU name and VRAM are recorded in `run.json`.

GAT and reranker runs accept `--effective-batch-size` and `--learning-rate`. The paper settings use one issue per optimizer update and an initial learning rate of `1e-4`. A larger effective batch accumulates gradients across issues, with one issue on the GPU at a time. Resuming from a checkpoint restores its optimizer state and learning rate.

The holdout includes 79 GREPO repositories and uses five GREPO repositories for validation. Preparation reports missing artifacts instead of removing repositories from the experiment. For a smaller experiment, create a repository list under `configs/repos/` and pass its relative path with `--repos-file` to preparation and training. Include at least one of the five validation repositories.

Each job prints its output directory under `/data/runs/jobs/`. That directory contains `run.json`, `training.log`, checkpoint files, and evaluation results. The CPU preparation report is `/data/runs/prepared_pilot.json` or `prepared_holdout.json`.

For the temporal retriever and reranker experiment, the GETv2 stage builds co-change inputs from the saved training splits, trains the retriever, and exports candidates for every selected repository. Pass the printed candidate directory to the reranker.

```bash
modal run --detach modal_grepo.py::train --stage get --epochs 10
modal run --detach modal_grepo.py::train --stage rerank --epochs 10 \
  --candidates /data/runs/jobs/GET_RUN/export/dumped_candidates
```

Evaluate a GAT checkpoint on GREPO validation issues with the same scope used for training. Add the matching `--candidates` directory when evaluating a temporal reranker checkpoint.

```bash
modal run --detach modal_grepo.py::train --stage eval \
  --checkpoint /data/runs/jobs/GAT_RUN/checkpoints/MODEL/epoch_end_epoch0_issueN.pth
```

Use an `epoch_end_*.pth` checkpoint to continue GAT training. The `--epochs` argument specifies the total target epoch count. GETv2 starts a fresh training run each time. Modal jobs have a 24-hour execution limit, so use completed GAT epochs as restart points for longer experiments.

```bash
modal run --detach modal_grepo.py::train --stage gat --epochs 10 \
  --checkpoint /data/runs/jobs/GAT_RUN/checkpoints/MODEL/epoch_end_epoch0_issueN.pth
modal volume ls grepo-data-selective /runs/jobs
```

SWE-bench Verified remains the external evaluation dataset. These training commands compute GREPO validation metrics. SWE-bench evaluation requires a separate task adapter that constructs inputs at each benchmark base commit.

### 2. Train the retriever and reranker

```bash
bash examples/commands/01_train_getv2_and_dump.sh

# Use the directory printed after "GETv2 run completed".
export TEMP_CAND_DIR="/path/to/getv2-run/dumped_candidates"
bash examples/commands/02_train_reranker_corechange5.sh
```

### 3. Evaluate a checkpoint

Keep `TEMP_CAND_DIR` set to the corresponding candidate directory. Use the full path to a `.pth` file saved in a subdirectory of the reranker run's `checkpoints` directory. The training log prints the checkpoint location.

```bash
export CHECKPOINT="/path/to/reranker-run/checkpoints/model-config/your-checkpoint.pth"
bash examples/commands/03_eval_checkpoint.sh
```

### Zero-shot and scaling experiments

- **Reranker zero-shot:** Pass `--joint_exclude_test_repos_from_train` to `joint_train_arrange.py` to hold the nine evaluation repositories out of reranker training.
- **End-to-end zero-shot:** Also train the retriever with the evaluation repositories held out. Set `GET_EXCLUDE_EVAL_REPOS_FROM_TRAIN=1` when running the GETv2 training script and use the candidates from that run.
- **Scaling:** Run `bash examples/commands/04_scaling_suite.sh` to compare rerankers trained on 10, 20, 40, and 77 repositories. This script already holds out the evaluation repositories during reranker training.

### SWE-bench Verified repository holdout

Use the 79-repository training list and five GREPO validation repositories to train and select models before evaluating on SWE-bench Verified. Use the [SWE-bench Verified repository list](configs/repos/eval_repo_swe_bench.txt) for the external evaluation. Each SWE-bench task needs inputs built from its issue text and base commit.

From the repository root, set these overrides before building the temporal data or launching either training script.

```bash
export GREPO_TRAIN_REPOS_FILE="$PWD/configs/repos/repos_train_swe_bench_holdout.txt"
export GREPO_EVAL_REPOS_FILE="$PWD/configs/repos/grepo_dev_swe_bench_holdout.txt"
export DYGLIB_RUN_DIR="$PWD/runs/data/dyglib_swe_bench_holdout"
source configs/paths.env

python GNN_Joint_Train/build_grepo_joint_cochange_dyglib_dataset.py \
  --repos_file "$GREPO_TRAIN_REPOS_FILE" \
  --eval_repos_file "$GREPO_EVAL_REPOS_FILE" \
  --filtered_issue_ids_dir "$FILTERED_ISSUE_IDS_DIR" \
  --anchor_root "$ANCHOR_ROOT" \
  --output_dir "$DYGLIB_RUN_DIR" \
  --split_strategy train_only
```

Run the retriever and reranker commands above in the same shell. Set `TEMP_CAND_DIR` to the candidates from this holdout retriever run.

### GREPO evaluation on repositories shared with SWE-bench

To evaluate a saved Modal GAT checkpoint on GREPO test issues for these held-out repositories, set `source = "grepo_swebench_repos.txt"` in [modal.ipynb](modal.ipynb) and fill in `eval_checkpoint` in the configuration cell. The list starts with Flask. The checkpoint can be a full `.pth` path or a directory containing completed epochs. A directory selects the latest completed epoch. Use a full file path to evaluate the best checkpoint instead.

`--scope swebench-repos` supports preparation and evaluation. Its reports, caches, splits, and evaluation jobs are stored under `/data/runs/swebench-repos`. These results measure localization on labeled GREPO issues. The SWE-bench Verified task adapter is required for scores on the benchmark's own issues.

## Where to find the code

| What to inspect | File or directory |
| --- | --- |
| Temporal candidate retrieval | [GETv2 training script](GNN_Joint_Train/train_get_issue_conditioned_temporal_retriever.py) |
| Graph reranking and evaluation | [Training and evaluation entry point](GNN_Joint_Train/joint_train_arrange.py) and [model definitions](GNN_Joint_Train/QAGNN.py) |
| End-to-end command examples | [Example scripts](examples/commands/) |
| Optional graph and dataset construction | [Dataset construction guide](dataset_build/README.md) |
| Temporal graph baselines | [DyGLib](third_party/DyGLib/) and [CRAFT](third_party/CRAFT/) |

[Full file index](release/FILE_INDEX.md)

## Reference

The upstream implementation is distributed under the MIT License. [Upstream repository](https://github.com/qingpingmo/GREPO) · [DyGLib license](third_party/DyGLib/LICENSE) · [CRAFT license](third_party/CRAFT/LICENSE)

Wang, J., Chen, L., Wang, X., Kang, S., Yang, H., Zheng, D., & Zhang, M. (2026). *GREPO: A Benchmark for Graph Neural Networks on Repository-Level Bug Localization*. arXiv:2602.13921. [Original paper](https://arxiv.org/abs/2602.13921)
