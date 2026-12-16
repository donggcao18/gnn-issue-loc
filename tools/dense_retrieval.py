"""Zero-shot, full-snapshot retrieval on GREPO's manual test repositories."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen3": "Qwen/Qwen3-Embedding-8B",
    "unixcoder": "microsoft/unixcoder-base",
    "coderankembed": "nomic-ai/CodeRankEmbed",
    "codesage": "codesage/codesage-base-v2",
    "codebert": "microsoft/codebert-base",
}
# CodeSage ships its own Transformers model and tokenizer. Pin both together.
CODESAGE_REVISION = "92eac4f44c8674638f039f1b0d8280f2539cb4c7"
PREFIX = "Represent this query for searching relevant code: "
KS = (1, 5, 10, 20)
DEFAULT_BATCH = 1024
DEFAULT_CHUNK = 8192


class QwenVectors:
    """Memory-map the released vectors. Row IDs match graph IDs, queries use issue IDs."""
    def __init__(self, root, repo, num_nodes, rewrites):
        from safetensors import safe_open
        from tools.dense_inputs import qwen_paths

        code_path, query_path = qwen_paths(repo)
        with safe_open(root / code_path, framework="pt", device="cpu") as data:
            key = "embeddings" if "embeddings" in data.keys() else "tensor"
            self.code = data.get_tensor(key)
        if self.code.ndim != 2 or len(self.code) < num_nodes:
            raise ValueError(f"{repo}: code shape {self.code.shape} does not cover {num_nodes} nodes")
        self.queries = {}
        with safe_open(root / query_path, framework="pt", device="cpu") as data:
            keys = set(data.keys())
            for issue_id, record in rewrites.items():
                queries = record.get("query")
                if not queries:
                    continue
                key = f"issue_{issue_id}"
                if key not in keys:
                    raise ValueError(f"{repo}: missing Qwen3 vectors for {key}")
                vectors = data.get_tensor(key)
                if vectors.shape != (len(queries), self.code.shape[1]):
                    raise ValueError(f"{repo}: mismatched Qwen3 shape {vectors.shape} for {key}")
                self.queries[int(issue_id)] = vectors

    def query_vectors(self, issues):
        vectors = torch.cat([self.queries[row[0]] for row in issues]).float()
        if not torch.isfinite(vectors).all() or (vectors.norm(dim=1) == 0).any():
            raise ValueError("Invalid stored Qwen3 query vector")
        return F.normalize(vectors, dim=1)


class Encoder:
    def __init__(self, name, device, batch_size, max_length):
        self.name, self.device = name, device
        self.batch_size, self.max_length = batch_size, max_length
        if name in {"unixcoder", "codebert"}:
            from transformers import RobertaModel, RobertaTokenizerFast
            self.tokenizer = RobertaTokenizerFast.from_pretrained(MODELS[name])
            self.model = RobertaModel.from_pretrained(MODELS[name]).to(device).eval()
        elif name == "codesage":
            from transformers import AutoModel, AutoTokenizer
            options = dict(revision=CODESAGE_REVISION, trust_remote_code=True)
            self.tokenizer = AutoTokenizer.from_pretrained(
                MODELS[name], add_eos_token=True, **options)
            self.model = AutoModel.from_pretrained(MODELS[name], **options).to(device).eval()
        elif name == "coderankembed":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(MODELS[name], device=device, trust_remote_code=True)
            self.model.max_seq_length = max_length
            self.model.eval()
        else:
            raise ValueError(f"Unknown dense model: {name}")

    def unixcoder_batch(self, texts):
        tok = self.tokenizer
        # Microsoft's encoder-only sequence format and masked mean pooling.
        prefix = [tok.cls_token_id, tok.convert_tokens_to_ids("<encoder-only>"), tok.sep_token_id]
        if prefix[1] == tok.unk_token_id:
            raise ValueError("UniXcoder tokenizer lacks <encoder-only>")
        tokens = tok(texts, add_special_tokens=False, truncation=True,
                     max_length=self.max_length - 4)["input_ids"]
        ids = [prefix + row + [tok.sep_token_id] for row in tokens]
        batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self.device)
        return self.mean_pool(batch)

    def mean_pool(self, batch):
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1)

    @torch.inference_mode()
    def __call__(self, texts, query=False):
        # Group similar lengths to limit padding, then restore the input order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        batches = []
        offset = 0
        while offset < len(order):
            batch = [texts[i] for i in order[offset:offset + self.batch_size]]
            try:
                batches.append(self._encode(batch, query))
                offset += len(batch)
                continue
            except torch.cuda.OutOfMemoryError:
                if len(batch) <= 1:
                    raise
                self.batch_size = len(batch) // 2
            # Leave the exception handler first to release the failed forward pass.
            torch.cuda.empty_cache()
            print(f"{self.name}: CUDA memory limit, retrying with batch size {self.batch_size}", flush=True)
        vectors = F.normalize(torch.cat(batches).float(), dim=-1)
        if not torch.isfinite(vectors).all() or (vectors.norm(dim=1) == 0).any():
            raise ValueError("Invalid encoder output")
        restore = torch.tensor(order).argsort().to(vectors.device)
        return vectors.index_select(0, restore)

    def _encode(self, texts, query):
        if self.name == "coderankembed":
            if query:
                texts = [PREFIX + t for t in texts]
            return self.model.encode(texts, batch_size=self.batch_size, convert_to_tensor=True,
                                     show_progress_bar=False, prompt="")
        if self.name == "unixcoder":
            return self.unixcoder_batch(texts)
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length,
            return_token_type_ids=False, return_tensors="pt",
        ).to(self.device)
        if self.name == "codesage":
            # The checkpoint pools non-padding tokens, including the final EOS.
            return self.model(**batch).pooler_output
        return self.mean_pool(batch)


def read_texts(nodes, idx):
    """Read the selected Arrow rows in one call, preserving graph node order."""
    ids = idx.tolist()
    fields = ("path", "name", "attr")
    if isinstance(nodes, list):
        rows = ([nodes[i].get(key) for key in fields] for i in ids)
    else:
        columns = nodes[ids]
        rows = zip(*(columns[key] for key in fields), strict=True)
    texts = ["\n".join(str(value or "") for value in row).strip() for row in rows]
    if len(texts) != len(ids) or not all(texts):
        raise ValueError("Missing or empty code document in node table")
    return texts


def code_chunks(nodes, candidates, size):
    """Overlap the next CPU read with the current GPU batch. Keep one chunk ahead."""
    if not len(candidates):
        return
    chunks = iter(candidates.split(size))
    with ThreadPoolExecutor(max_workers=1) as pool:
        idx = next(chunks)
        pending = pool.submit(read_texts, nodes, idx)
        for following in chunks:
            texts = pending.result()
            pending = pool.submit(read_texts, nodes, following)
            yield idx, texts
            idx = following
        yield idx, pending.result()


def encode_queries(issues, encode):
    """Flatten rewrites for encoding and remember which issue owns each vector."""
    queries = [row[1] for row in issues]
    if any(not isinstance(q, list) or not q or not all(isinstance(t, str) for t in q) for q in queries):
        raise ValueError("Expected a nonempty list of rewrites per issue")
    if isinstance(encode, QwenVectors):
        vectors = encode.query_vectors(issues)
    else:
        vectors = encode([text for group in queries for text in group], query=True)
    counts = torch.tensor([len(group) for group in queries], device=vectors.device)
    owners = torch.arange(len(issues), device=vectors.device).repeat_interleave(counts)
    return vectors, owners


def candidate_ids(graph, times):
    """Encode each function or class once if it exists at any requested snapshot."""
    start, end = graph.starttimestamp.flatten(), graph.endtimestamp.flatten()
    types = graph.type.flatten()
    # The first issue on or after a node's creation must precede its removal.
    ordered = times.sort().values
    pos = torch.searchsorted(ordered, start.contiguous())
    live = (pos < len(ordered)) & (ordered[pos.clamp_max(len(ordered) - 1)] < end)
    return torch.where(live & ((types == 3) | (types == 4)))[0]


def score_chunk(graph, times, idx, vectors, owners, code):
    """Maximum cosine over rewrites, restricted to each issue's own snapshot."""
    scores = vectors.new_full((len(times), len(idx)), -torch.inf)
    scores.scatter_reduce_(0, owners[:, None].expand(-1, len(idx)), vectors @ code.T, "amax")
    start = graph.starttimestamp.flatten()[idx].to(times.device)
    end = graph.endtimestamp.flatten()[idx].to(times.device)
    valid = (start <= times[:, None]) & (times[:, None] < end)
    return scores.masked_fill_(~valid, -torch.inf)


def merge_top_k(best, ids, scores, idx):
    """Merge current and previous matches, breaking ties by ascending node ID."""
    scores = torch.cat((best, scores), dim=1)
    merged = torch.cat((ids, idx.to(ids.device).expand(len(ids), -1)), dim=1)
    order = scores.argsort(dim=1, descending=True, stable=True)[:, :max(KS)]
    return scores.gather(1, order), merged.gather(1, order)


def score_and_merge(graph, times, idx, vectors, owners, code, best, ids):
    """Retry scoring smaller sections if the issue-by-node matrix exhausts VRAM."""
    try:
        scores = score_chunk(graph, times, idx, vectors, owners, code)
        return merge_top_k(best, ids, scores, idx)
    except torch.cuda.OutOfMemoryError:
        if len(idx) == 1:
            raise
        scores = None
    torch.cuda.empty_cache()
    half = len(idx) // 2
    print(f"Scoring memory limit, splitting {len(idx)} nodes", flush=True)
    for section in (slice(None, half), slice(half, None)):
        best, ids = score_and_merge(graph, times, idx[section], vectors, owners, code[section], best, ids)
    return best, ids


def vector_chunks(nodes, candidates, size, encode):
    if isinstance(encode, QwenVectors):
        for idx in candidates.split(size):
            # Gather first so the full embedding matrix never needs a float32 copy.
            code = encode.code.index_select(0, idx).float()
            if not torch.isfinite(code).all():
                raise ValueError("Non-finite stored Qwen3 code vector")
            valid = code.norm(dim=1) > 0
            if not valid.all():
                print(f"Skipping {int((~valid).sum())} zero code vectors", flush=True)
                idx, code = idx[valid], code[valid]
            if len(idx):
                yield idx, F.normalize(code, dim=1), 0
        return
    for idx, texts in code_chunks(nodes, candidates, size):
        # Identical text can occur at different commits. Keep separate IDs and lifetimes.
        unique = list(dict.fromkeys(texts))
        code = encode(unique)
        if len(unique) < len(texts):
            positions = {text: i for i, text in enumerate(unique)}
            inverse = torch.tensor([positions[text] for text in texts], device=code.device)
            code = code.index_select(0, inverse)
        yield idx, code, len(unique)
        del code


@torch.inference_mode()
def rank(issues, graph, nodes, encode, chunk_size=DEFAULT_CHUNK):
    """Keep only top 20 per issue while streaming code vectors in chunks."""
    if nodes is not None and len(nodes) < graph.num_nodes:
        raise ValueError("Node text table does not cover the graph")
    times = torch.tensor([int(row[-1]["issue_time"]) for row in issues], dtype=torch.long)
    if (times < 0).any():
        raise ValueError("Missing issue snapshot")
    candidates = candidate_ids(graph, times)
    vectors, owners = encode_queries(issues, encode)
    device = vectors.device
    times = times.to(device)
    best = torch.empty((len(issues), 0), device=device)
    ids = best.long()
    print(f"{len(issues)} issues, {len(candidates)} distinct candidate nodes", flush=True)
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    done = encoded = 0
    for idx, code, count in vector_chunks(nodes, candidates, chunk_size, encode):
        best, ids = score_and_merge(graph, times, idx, vectors, owners, code, best, ids)
        del code
        done += len(idx)
        encoded += count
        if done == len(idx) or done == len(candidates) or done % (4 * chunk_size) == 0:
            memory = ""
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                memory = f", peak allocated {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB"
            speed = done / (perf_counter() - started)
            batch = getattr(encode, "batch_size", None)
            source = f"{encoded} encoded, batch limit {batch}" if batch else "stored vectors"
            print(f"Ranked {done}/{len(candidates)} nodes, {source}, "
                  f"{speed:.1f} nodes/s{memory}", flush=True)
    return [[(i, s) for i, s in zip(row, values) if s != -float("inf")]
            for row, values in zip(ids.tolist(), best.tolist())]


def load_inputs(root, repo, need_text=True):
    """Open the prepared GREPO files directly, using the same checks on CPU and GPU."""
    base = root / "01_graph_construction"
    graph = torch.load(base / "pyggraph" / f"{repo}.timed.pt", map_location="cpu",
                       mmap=True, weights_only=False)
    nodes = None
    if need_text:
        from datasets import load_from_disk
        node_dir = base / "savedata/repos" / repo
        nodes = load_from_disk(str(node_dir)).select_columns(["path", "name", "attr"])
        if not len(nodes) or len(nodes) < graph.num_nodes:
            raise ValueError(f"{node_dir} has {len(nodes)} rows for {graph.num_nodes} graph nodes")
    folder = root / "03_graph_feature_construction/rewriter" / repo
    rewrites = json.loads((folder / "rewriter_output_post.json").read_text(encoding="utf8"))
    anchors = json.loads((folder / "anchor_node.json").read_text(encoding="utf8"))
    return graph, nodes, rewrites, anchors


def evaluate_repo(root, repo, encoder, limit, output, chunk_size=DEFAULT_CHUNK):
    from bugloc_data import prepare_training_data_fast

    graph, nodes, rewrites, anchors = load_inputs(root, repo, need_text=encoder is not None)
    if encoder is None:
        encoder = QwenVectors(root, repo, graph.num_nodes, rewrites)
    issues = sorted(prepare_training_data_fast(rewrites, anchors, {}, graph), key=lambda x: x[0])
    if not issues:
        raise ValueError(f"No eligible test issues in {repo}")
    issues = issues[:limit or None]
    ranked = rank(issues, graph, nodes, encoder, chunk_size)
    metrics = []
    with output.open("w", encoding="utf8") as stream:
        for (issue_id, queries, _, _, info), matches in zip(issues, ranked):
            truth = set(info["gt_nodes"])
            pairs = []
            for node_id, score in matches:
                pair = dict(node_id=node_id, score=score)
                if nodes is not None:
                    row = nodes[node_id]
                    pair.update(path=row["path"], name=row["name"])
                pairs.append(pair)
            hits = {f"Hit@{k}": len(truth.intersection(i for i, _ in matches[:k])) / len(truth)
                    for k in KS}
            metrics.append(hits)
            record = dict(repo=repo, issue_id=issue_id, queries=queries, issue_time=int(info["issue_time"]),
                          ground_truth=sorted(truth), matches=pairs, metrics=hits)
            print(json.dumps(record, ensure_ascii=False), file=stream)
    return metrics


def summarize(rows):
    return {"issues": len(rows), **{key: sum(r[key] for r in rows)/len(rows) for key in rows[0]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repos", nargs="+")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-issues", type=int, default=0, help="Per repository, 0 for all")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "GNN_Joint_Train")]
    allowed = (ROOT / "configs/repos/manual_eval_9.txt").read_text().split()
    repos = args.repos or allowed
    if len(set(repos)) != len(repos) or not set(repos) <= set(allowed):
        parser.error("Choose distinct repositories from manual_eval_9.txt")
    if args.chunk_size < 1:
        parser.error("Use a positive chunk size")
    if args.max_issues < 0 or args.batch_size < 1 or not 5 <= args.max_length <= 512:
        parser.error("Use nonnegative issue limit, positive batch size and 5–512 tokens")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(model=MODELS[args.model], max_issues=args.max_issues,
                   chunk_size=args.chunk_size, repositories={})
    if args.model == "qwen3":
        encoder = None
        summary.update(source="precomputed", device="cpu")
        print(f"Ranking stored Qwen3 vectors on CPU, results in {args.output}", flush=True)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {MODELS[args.model]} on {device}, batch size {args.batch_size}, "
              f"chunk size {args.chunk_size}, results in {args.output}", flush=True)
        encoder = Encoder(args.model, device, args.batch_size, args.max_length)
        summary.update(max_length=args.max_length, batch_size=args.batch_size)
    if args.model == "codesage":
        summary["revision"] = CODESAGE_REVISION
    all_rows = []
    for repo in repos:
        print(f"Retrieving {repo}", flush=True)
        rows = evaluate_repo(args.dataset_root, repo, encoder, args.max_issues,
                             args.output / f"{repo}.jsonl", args.chunk_size)
        all_rows.extend(rows)
        summary["repositories"][repo] = summarize(rows)
        print(repo, summarize(rows), flush=True)
    if encoder is not None:
        summary["final_batch_limit"] = encoder.batch_size
    summary["overall"] = summarize(all_rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Overall", summary["overall"], flush=True)


if __name__ == "__main__":
    main()
