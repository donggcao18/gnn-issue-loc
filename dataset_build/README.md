# Optional: GREPO Dataset Build Pipeline (Reference)

This folder contains a reference pipeline for constructing GREPO-style artifacts:
commit-time code graphs, PR/issue metadata, anchor nodes, and embeddings.

Most users do **not** need to run this pipeline to reproduce the bug-localization results.
For reproducibility of the main experiments, use the published GREPO data bundle and follow the
root `README.md`.

## Overview

The pipeline is organized into three main stages:

1. `dataset_build/Crawler/`: download PR/issue metadata from GitHub and post-process it.
2. `dataset_build/BuildGraph/`: build commit-time graphs from the cloned repositories.
3. `dataset_build/Graph_Feature_Construction/`: locate anchor nodes and (optionally) generate embeddings.

The scripts mostly use **relative output directories** (created under the repo root), e.g.:

- `repos/<REPO_NAME>/`: cloned repositories
- `pulldata/<REPO_NAME>/` and `pulldata/<REPO_NAME>_postpro/`: PR/issue datasets
- `savedata/repos/<REPO_NAME>/`: graph snapshots / node tables
- `pyggraph/<REPO_NAME>.timed.pt`: PyG timed graphs
- `taskdata/<REPO_NAME>/`: optional task/embedding caches

These directories are ignored by git via the repo `.gitignore`.

## Environment Variables (Optional)

Some steps may require tokens or large embedding models. The scripts support:

- `GREPO_EMBED_MODEL`: embedding model id (default: `Qwen/Qwen3-Embedding-8B`)
- `GREPO_EMBED_MODEL_PATH`: local path to an embedding model (overrides `GREPO_EMBED_MODEL`)
- `GREPO_TASKDATA_VERBOSE=1`: enable verbose logging in `dataset_build/Crawler/Taskdata.py`

## Minimal Usage (Examples)

Run commands from the **repo root** (so relative paths resolve consistently).

### 1) Crawl PR/issue metadata

```bash
python3 dataset_build/Crawler/GithubRepoAnalysis.py --help

# Example (token required for real crawling)
python3 dataset_build/Crawler/GithubRepoAnalysis.py \
  -o <REPO_OWNER> -n <REPO_NAME> -t <GITHUB_TOKEN> \
  --save_path pulldata --keep merged
```

Post-process the downloaded dataset:

```bash
python3 dataset_build/Crawler/issue_postpro.py <REPO_NAME>
```

### 2) Build graphs from a cloned repository

Clone the repository under `repos/` (path layout is assumed by multiple scripts):

```bash
mkdir -p repos
git clone https://github.com/<REPO_OWNER>/<REPO_NAME>.git repos/<REPO_NAME>
```

Build snapshot/node tables:

```bash
python3 dataset_build/BuildGraph/RepoAnalysis.py <REPO_NAME>
```

Build a PyG timed graph:

```bash
python3 dataset_build/BuildGraph/buildGraphTemporal.py <REPO_NAME>
```

### 3) Anchor nodes and embeddings (optional)

```bash
python3 dataset_build/Graph_Feature_Construction/locate_anchor_node_patch.py --help
python3 dataset_build/Graph_Feature_Construction/generate_query_embeddings_ordered.py --help
python3 dataset_build/Graph_Feature_Construction/generate_content_embeddings.py --help
```

## Notes

- This pipeline is provided as a **reference**; it is research code and may require adaptation to
  match your exact dataset layout and credentials.
- If your goal is to reproduce the bug-localization results only, prefer the published data bundle.

