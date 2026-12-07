# Dataset Entry Points

This repository expects external GREPO data artifacts.

For completeness, a reference dataset construction pipeline is included under `dataset_build/`,
but it is **not required** for reproducing the main experimental results. See `dataset_build/README.md`.

## Required data artifacts

- Filtered issue IDs (`*_filtered.pkl`) for each repository
- Anchor files (`anchor_node.json`) per repository
- PyG timed graph files (`*.timed.pt`)
- Content embeddings (node/text embeddings; often co-located with query caches in GREPO setups)
- Query embedding cache (per-issue query embeddings)
- DyGLib run directory (for GETv2 temporal retriever)

## Option A: Download from published URL

```bash
bash scripts/data/download_grepo_data.sh --url <DATASET_URL> --output_dir <DATA_DIR> --extract
```

## Option B: Prepare from local archive

```bash
bash scripts/data/prepare_from_local_archive.sh --archive <LOCAL_ARCHIVE.zip|.tar.gz> --output_dir <DATA_DIR>
```

## Bind local paths

```bash
cp configs/paths.example.env configs/paths.env
# edit configs/paths.env
bash scripts/data/verify_data_layout.sh
```

If your published data uses different subdirectory names, update `configs/paths.env` only; training scripts read from that file.
