"""Zero-shot, full-snapshot retrieval on GREPO's manual test repositories."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"unixcoder": "microsoft/unixcoder-base", "coderankembed": "nomic-ai/CodeRankEmbed"}
PREFIX = "Represent this query for searching relevant code: "
KS = (1, 5, 10, 20)


class Encoder:
    def __init__(self, name, device, batch_size, max_length):
        self.name, self.device = name, device
        self.batch_size, self.max_length = batch_size, max_length
        if name == "unixcoder":
            from transformers import RobertaModel, RobertaTokenizer
            self.tokenizer = RobertaTokenizer.from_pretrained(MODELS[name])
            self.model = RobertaModel.from_pretrained(MODELS[name]).to(device).eval()
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(MODELS[name], device=device, trust_remote_code=True)
            self.model.max_seq_length = max_length
            self.model.eval()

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
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1)

    @torch.inference_mode()
    def __call__(self, texts, query=False):
        while True:
            try:
                return self._encode(texts, query)
            except torch.cuda.OutOfMemoryError:
                size = min(len(texts), self.batch_size)
                if size <= 1:
                    raise
                self.batch_size = size // 2
            # Leave the exception handler first to release the failed forward pass.
            torch.cuda.empty_cache()
            print(f"{self.name}: CUDA memory limit, retrying with batch size {self.batch_size}", flush=True)

    def _encode(self, texts, query):
        if self.name == "coderankembed":
            if query:
                texts = [PREFIX + t for t in texts]
            vectors = self.model.encode(texts, batch_size=self.batch_size, convert_to_tensor=True,
                                        show_progress_bar=False, prompt="")
        else:
            vectors = torch.cat([self.unixcoder_batch(texts[i:i+self.batch_size])
                                 for i in range(0, len(texts), self.batch_size)])
        vectors = F.normalize(vectors.float(), dim=-1)
        if not torch.isfinite(vectors).all() or (vectors.norm(dim=1) == 0).any():
            raise ValueError("Invalid encoder output")
        return vectors


def node_text(row):
    return "\n".join(str(row.get(field) or "") for field in ("path", "name", "attr")).strip()


def encode_queries(issues, encode):
    """Flatten rewrites for encoding and remember which issue owns each vector."""
    queries = [row[1] for row in issues]
    if any(not isinstance(q, list) or not q or not all(isinstance(t, str) for t in q) for q in queries):
        raise ValueError("Expected a nonempty list of rewrites per issue")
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


@torch.inference_mode()
def rank(issues, graph, nodes, encode, chunk_size=1024):
    """Keep only top 20 per issue while streaming code chunks through the encoder."""
    if len(nodes) < graph.num_nodes:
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
    for offset in range(0, len(candidates), chunk_size):
        idx = candidates[offset:offset+chunk_size]
        texts = [node_text(nodes[i]) for i in idx.tolist()]
        if not all(texts):
            raise ValueError("Empty code document in node table")
        code = encode(texts)
        scores = score_chunk(graph, times, idx, vectors, owners, code)
        best, ids = merge_top_k(best, ids, scores, idx)
        done = offset + len(idx)
        if offset % (chunk_size * 25) == 0 or done == len(candidates):
            memory = ""
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                memory = f", peak allocated {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB"
            speed = done / (perf_counter() - started)
            print(f"Ranked {done}/{len(candidates)} nodes, {speed:.1f} nodes/s{memory}", flush=True)
    return [[(i, s) for i, s in zip(row, values) if s != -float("inf")]
            for row, values in zip(ids.tolist(), best.tolist())]


def load_inputs(root, repo):
    """Open the prepared GREPO files directly, using the same checks on CPU and GPU."""
    from datasets import load_from_disk

    base = root / "01_graph_construction"
    graph = torch.load(base / "pyggraph" / f"{repo}.timed.pt", map_location="cpu",
                       mmap=True, weights_only=False)
    node_dir = base / "savedata/repos" / repo
    nodes = load_from_disk(str(node_dir)).select_columns(["path", "name", "attr"])
    if not len(nodes) or len(nodes) < graph.num_nodes:
        raise ValueError(f"{node_dir} has {len(nodes)} rows for {graph.num_nodes} graph nodes")
    folder = root / "03_graph_feature_construction/rewriter" / repo
    rewrites = json.loads((folder / "rewriter_output_post.json").read_text(encoding="utf8"))
    anchors = json.loads((folder / "anchor_node.json").read_text(encoding="utf8"))
    return graph, nodes, rewrites, anchors


def evaluate_repo(root, repo, encoder, limit, output):
    from bugloc_data import prepare_training_data_fast

    graph, nodes, rewrites, anchors = load_inputs(root, repo)
    issues = sorted(prepare_training_data_fast(rewrites, anchors, {}, graph), key=lambda x: x[0])
    if not issues:
        raise ValueError(f"No eligible test issues in {repo}")
    issues = issues[:limit or None]
    ranked = rank(issues, graph, nodes, encoder)
    metrics = []
    with output.open("w", encoding="utf8") as stream:
        for (issue_id, queries, _, _, info), matches in zip(issues, ranked):
            truth = set(info["gt_nodes"])
            pairs = []
            for node_id, score in matches:
                row = nodes[node_id]
                pairs.append(dict(node_id=node_id, path=row["path"], name=row["name"], score=score))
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
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-issues", type=int, default=0, help="Per repository, 0 for all")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "GNN_Joint_Train"))
    allowed = (ROOT / "configs/repos/manual_eval_9.txt").read_text().split()
    repos = args.repos or allowed
    if len(set(repos)) != len(repos) or not set(repos) <= set(allowed):
        parser.error("Choose distinct repositories from manual_eval_9.txt")
    if args.max_issues < 0 or args.batch_size < 1 or not 5 <= args.max_length <= 512:
        parser.error("Use nonnegative issue limit, positive batch size and 5–512 tokens")
    args.output.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODELS[args.model]} on {device}, batch size {args.batch_size}, results in {args.output}", flush=True)
    encoder = Encoder(args.model, device, args.batch_size, args.max_length)
    summary = dict(model=MODELS[args.model], max_length=args.max_length, max_issues=args.max_issues,
                   repositories={})
    all_rows = []
    for repo in repos:
        print(f"Retrieving {repo}", flush=True)
        rows = evaluate_repo(args.dataset_root, repo, encoder, args.max_issues, args.output / f"{repo}.jsonl")
        all_rows.extend(rows)
        summary["repositories"][repo] = summarize(rows)
        print(repo, summarize(rows), flush=True)
    summary["overall"] = summarize(all_rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Overall", summary["overall"], flush=True)


if __name__ == "__main__":
    main()
