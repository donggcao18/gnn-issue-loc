"""Convert released GREPO issue embeddings to the reranker's text-keyed cache."""

import argparse
import json
import pickle
import tempfile
from pathlib import Path

from safetensors import safe_open


def prepare_repo_cache(dataset_root: Path, output_dir: Path, repo: str) -> None:
    rewriter_path = (
        dataset_root / "03_graph_feature_construction" / "rewriter" / repo
        / "rewriter_output_post.json"
    )
    embeddings_path = (
        dataset_root / "05_query_embeddings" / f"query_embeddings_output_{repo}"
        / "issue_query_embeddings.safetensors"
    )
    records = json.loads(rewriter_path.read_text(encoding="utf-8"))
    cache = {}
    with safe_open(embeddings_path, framework="pt", device="cpu") as embeddings:
        keys = set(embeddings.keys())
        for issue_id, record in records.items():
            queries = record.get("query", [])
            if not queries:
                continue
            key = f"issue_{issue_id}"
            if key not in keys:
                raise ValueError(f"Missing query embeddings for {repo} issue {issue_id}")
            tensor = embeddings.get_tensor(key).float()
            if not tensor.isfinite().all():
                raise ValueError(f"Non-finite query embedding for {repo} issue {issue_id}")
            vectors = tensor.numpy()
            if vectors.ndim != 2 or vectors.shape[0] != len(queries):
                raise ValueError(
                    f"{repo} issue {issue_id} has {len(queries)} queries "
                    f"but embedding shape {vectors.shape}"
                )
            for query, vector in zip(queries, vectors):
                if query not in cache:
                    cache[query] = vector.copy()

    if not cache:
        raise ValueError(f"No query embeddings to cache for {repo}")

    destination = output_dir / repo / "query_embeddings_cache.pkl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp_file:
        temp_path = Path(temp_file.name)
    try:
        with temp_path.open("wb") as output:
            pickle.dump(cache, output, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"{repo}: saved {len(cache)} query embeddings to {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repos", nargs="+", required=True)
    args = parser.parse_args()
    for repo in args.repos:
        prepare_repo_cache(args.dataset_root, args.output_dir, repo)


if __name__ == "__main__":
    main()
