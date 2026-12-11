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

### Run the GAT pilot on Modal

The [Modal launcher](modal_grepo.py) builds a Python 3.11 training image and opens an L4 shell. It reads the dataset from `/data/dataset` on `grepo-data` and saves query caches, splits, and checkpoints to `grepo-runs`. Create these Volumes in the same Modal environment and use Volume v2 for `grepo-runs`.

From your local project root, build and check the shared image on a CPU container, then open the training shell.

```bash
modal run modal_grepo.py::check_dependencies
modal shell modal_grepo.py::training_shell
```

Inside the shell, check CUDA and run the pilot.

```bash
cd /root/grepo
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
bash examples/commands/00_train_gat_pilot.sh && sync /runs
```

For dependencies installed on `grepo-lib`, run `modal run modal_prepare_lib.py::prepare` to create `/opt/grepo-lib/venv-py311`. A training function using that environment must use a Python 3.11 base image, mount `grepo-lib` at `/opt/grepo-lib`, and launch the environment's `bin/python`. Set `PYTHON=/opt/grepo-lib/venv-py311/bin/python` when using the pilot script with that mount.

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
