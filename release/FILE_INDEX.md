# File Index

## Core Training and Evaluation
- `GNN_Joint_Train/joint_train_arrange.py`: main CLI entrypoint for GNN reranker training/evaluation
- `GNN_Joint_Train/bugloc_data.py`: repo loading, joint splits (86-train/9-eval, 0-shot), dataset preparation
- `GNN_Joint_Train/bugloc_query.py`: query embedding generator, temporal candidate cache, ranking loss helpers
- `GNN_Joint_Train/bugloc_subgraph.py`: subgraph selection (extractor/inferer), temporal features, edge-gate, virtual edges
- `GNN_Joint_Train/bugloc_trainer.py`: training/evaluation loops, checkpoint save/load, metric computation
- `GNN_Joint_Train/QAGNN.py`: query-aware GNN reranker model definitions
- `GNN_Joint_Train/train_get_issue_conditioned_temporal_retriever.py`: GETv2 training and candidate dumping
- `GNN_Joint_Train/dump_temporal_candidates_for_filtered_issues.py`: dump candidates from trained temporal retriever
- `GNN_Joint_Train/train_issue_conditioned_craft_retriever.py`: CRAFT-based retriever variant
- `GNN_Joint_Train/scripts/gnn_temporal/coverage_report_bugloc.py`: coverage/recall diagnostics

## Baseline Backbones (Vendored)
- `third_party/DyGLib/models/`: TGAT, DyRep/TGN-style memory, GraphMixer, DyGFormer, etc.
- `third_party/CRAFT/models/`: CRAFT, TGAT, CAWN, TCL, GraphMixer, DyGFormer, EdgeBank, etc.

## Configuration
- `configs/repos/repos_86.txt`: default 86-repo training split
- `configs/repos/eval_repos_9.txt`: 9-repo evaluation split
- `configs/repos/repo_splits_scaling/*.txt`: scale10/20/40/77 splits
- `configs/paths.example.env`: local machine data path template

## Optional: Dataset Construction (Reference)
- `dataset_build/README.md`: overview + usage notes
- `dataset_build/Crawler/`: GitHub PR/issue crawling and post-processing
- `dataset_build/BuildGraph/`: graph construction (commit-time snapshots and timed PyG graphs)
- `dataset_build/Graph_Feature_Construction/`: anchor node location + embedding generation (optional)
- `tasks/`: small helper utilities used by the dataset pipeline (patch parsing, etc.)
- `assets/images/pipeline.png`: pipeline diagram used in README/docs

## Runnable Examples
- `examples/commands/01_train_getv2_and_dump.sh`
- `examples/commands/02_train_reranker_corechange5.sh`
- `examples/commands/03_eval_checkpoint.sh`
- `examples/commands/04_scaling_suite.sh`

## Data Entry Points
- `scripts/data/download_grepo_data.sh`: download from URL and optionally extract
- `scripts/data/prepare_from_local_archive.sh`: extract local zip/tar archive
- `scripts/data/verify_data_layout.sh`: verify required path layout
