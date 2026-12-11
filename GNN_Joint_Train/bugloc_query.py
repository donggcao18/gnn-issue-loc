from __future__ import annotations

import json
import logging
import os
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer


logger = logging.getLogger(__name__)

DEFAULT_QWEN_EMB_MODEL_PATH = os.environ.get("QWEN_EMB_MODEL_PATH")


def ranking_loss(logits, y, margin: float = 1.0):
    pos_mask = (y > 0.5).flatten()
    neg_mask = (y < 0.5).flatten()

    pos_logits = logits.flatten()[pos_mask]
    neg_logits = logits.flatten()[neg_mask]

    pos_mat = pos_logits.unsqueeze(1)  # [n_pos, 1]
    neg_mat = neg_logits.unsqueeze(0)  # [1, n_neg]

    diff = neg_mat - pos_mat + float(margin)  # [n_pos, n_neg]
    loss = torch.clamp(diff, min=0.0)
    return loss.mean()


class TemporalCandidateCache:
    """Lazy per-repo loader for dumped temporal candidates (JSONL).

    File format (per line):
      {"repo": str, "issue_id": int, "cand_ids": [orig_node_id...], "cand_scores": [float...], "temporal_model": str, ...}
    """

    def __init__(self, candidates_dir: str | os.PathLike, max_items: int = 16):
        self.candidates_dir = Path(candidates_dir).expanduser().resolve()
        self.max_items = max(1, int(max_items))
        self._cache: OrderedDict[str, Dict[int, Tuple[List[int], List[float]]]] = OrderedDict()
        self._model_by_repo: Dict[str, str] = {}

    def _load_repo(self, repo_name: str) -> None:
        repo_name = str(repo_name)
        path = self.candidates_dir / f"{repo_name}.jsonl"
        mapping: Dict[int, Tuple[List[int], List[float]]] = {}
        temporal_model: Optional[str] = None

        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    try:
                        issue_id = int(rec.get("issue_id"))
                    except Exception:
                        continue
                    cand_ids = rec.get("cand_ids") or []
                    cand_scores = rec.get("cand_scores") or []
                    if not isinstance(cand_ids, list) or not isinstance(cand_scores, list):
                        continue
                    if len(cand_ids) != len(cand_scores):
                        continue
                    out_ids: List[int] = []
                    out_scores: List[float] = []
                    for cid, sc in zip(cand_ids, cand_scores):
                        try:
                            out_ids.append(int(cid))
                            out_scores.append(float(sc))
                        except Exception:
                            continue
                    if not out_ids:
                        continue
                    mapping[issue_id] = (out_ids, out_scores)
                    if temporal_model is None:
                        tm = rec.get("temporal_model")
                        if tm is not None:
                            temporal_model = str(tm)

        self._cache[repo_name] = mapping
        self._cache.move_to_end(repo_name)
        if temporal_model:
            self._model_by_repo[repo_name] = temporal_model
        if len(self._cache) > self.max_items:
            self._cache.popitem(last=False)

    def get(self, repo_name: str, issue_id: int) -> Optional[Tuple[List[int], List[float]]]:
        repo_name = str(repo_name)
        if repo_name not in self._cache:
            self._load_repo(repo_name)
        return self._cache.get(repo_name, {}).get(int(issue_id))

    def get_temporal_model(self, repo_name: str) -> Optional[str]:
        return self._model_by_repo.get(str(repo_name))


def format_tensor_stats(name: str, tensor: torch.Tensor, include_samples: bool = False) -> str:
    if tensor is None:
        return f"{name}: None"
    if not isinstance(tensor, torch.Tensor):
        return f"{name}: not a tensor ({type(tensor)})"
    if tensor.numel() == 0:
        return f"{name}: empty tensor"
    with torch.no_grad():
        det = tensor.detach()
        nan = torch.isnan(det).sum().item()
        inf = torch.isinf(det).sum().item()
        finite_mask = torch.isfinite(det)
        finite_count = finite_mask.sum().item()
        numel = det.numel()
        finite_vals = det[finite_mask]
        if finite_count > 0:
            finite_vals = finite_vals.float()
            min_val = finite_vals.min().item()
            max_val = finite_vals.max().item()
            mean_val = finite_vals.mean().item()
        else:
            min_val = max_val = mean_val = float("nan")
        sample_str = ""
        if include_samples and finite_count > 0:
            sample_vals = finite_vals.view(-1)[:5].tolist()
            sample_str = f", sample={sample_vals}"
        return (
            f"{name}: shape={tuple(det.shape)}, dtype={det.dtype}, "
            f"nan={nan}, inf={inf}, finite={finite_count}/{numel}, "
            f"min={min_val:.6g}, max={max_val:.6g}, mean={mean_val:.6g}{sample_str}"
        )


class QueryEmbeddingGenerator:
    def __init__(
        self,
        cache_file: str = "query_embeddings_cache.pkl",
        model_path: str = DEFAULT_QWEN_EMB_MODEL_PATH,
        tensor_parallel_size: int = 1,
        use_cache_only: bool = True,
        cache_dir: str | None = None,
        target_level: str | None = None,
        strict_cache: bool = False,
    ):
        self.model = None
        self.tokenizer = None
        self.max_length = 32768
        self.cache_file = cache_file
        self.model_path = model_path
        self.tensor_parallel_size = tensor_parallel_size
        self.use_cache_only = use_cache_only
        self.strict_cache = strict_cache
        self.cache_dir = cache_dir
        self.target_level = target_level
        self._repo_cache_paths: Dict[str, str] = {}
        self._active_repo: str | None = None
        self._active_repo_cache: Dict[str, Any] | None = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.cache = self._load_cache()
        logger.info(
            "Query embedding cache init: global_cache=%d, repo_caches=%d, cache_only=%s, cache_dir=%s",
            len(self.cache),
            len(self._repo_cache_paths),
            self.use_cache_only,
            self.cache_dir,
        )
        self._cache_miss_total = 0
        self._cache_miss_logged = 0
        self._cache_miss_log_first_n = 20
        self._cache_miss_log_every = 200

    def get_model(self):
        if self.model is None:
            from vllm import LLM

            self.model = LLM(
                model=self.model_path,
                task="embed",
                enforce_eager=True,
                tensor_parallel_size=self.tensor_parallel_size,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                padding_side="left",
                trust_remote_code=True,
                local_files_only=True,
            )
            # Some environments need an explicit cuda init for torch kernels used later.
            if self.device == "cuda":
                _ = torch.empty(1, device="cuda")

    def _load_cache(self):
        cache: Dict[str, Any] = {}

        # In cache-only mode with cache_dir provided, avoid loading a huge global cache file;
        # per-repo caches are served lazily.
        load_global = not (self.use_cache_only and self.cache_dir)
        if load_global and self.cache_file and os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "rb") as f:
                    cache = pickle.load(f)
                logger.info("Loaded global query cache: %d entries", len(cache))
            except Exception as e:
                logger.warning("Failed to load global query cache %s: %s", self.cache_file, e)
                cache = {}

        # repo caches
        if self.cache_dir and os.path.isdir(self.cache_dir):
            for root, _, files in os.walk(self.cache_dir):
                for fn in files:
                    if not fn.endswith(".pkl"):
                        continue
                    # heuristics: .../repo_name/query_cache_*.pkl or .../repo_name/*.pkl
                    full = os.path.join(root, fn)
                    repo_name = os.path.basename(root)
                    self._repo_cache_paths[repo_name] = full
        return cache

    def _load_repo_cache(self, repo: str) -> Dict[str, Any]:
        repo = str(repo)
        if self._active_repo == repo and self._active_repo_cache is not None:
            return self._active_repo_cache

        path = self._repo_cache_paths.get(repo)
        if not path:
            self._active_repo = repo
            self._active_repo_cache = {}
            return {}

        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)
            if not isinstance(obj, dict):
                obj = {}
        except Exception as e:
            logger.warning("Failed to load repo query cache %s: %s", path, e)
            obj = {}

        self._active_repo = repo
        self._active_repo_cache = obj
        return obj

    def _save_cache(self):
        if self.cache_file:
            try:
                with open(self.cache_file, "wb") as f:
                    pickle.dump(self.cache, f)
                logger.info("Saved global query cache: %d entries", len(self.cache))
            except Exception as e:
                logger.error("Failed to save global query cache %s: %s", self.cache_file, e)

    def get_embeddings(self, queries: List[str], repo_name: str | None = None) -> torch.Tensor:
        ret: List[torch.Tensor] = []
        base_dtype = None
        repo_cache: Dict[str, Any] = {}
        if repo_name and self.cache_dir:
            repo_cache = self._load_repo_cache(repo_name)

        for query in queries:
            if query in self.cache:
                emb_vec = self.cache[query]
                t = torch.tensor(emb_vec)
                if base_dtype is None:
                    base_dtype = t.dtype
                else:
                    t = t.to(base_dtype)
                ret.append(t)
                continue

            if repo_cache and query in repo_cache:
                emb_vec = repo_cache[query]
                self.cache[query] = emb_vec
                t = torch.tensor(emb_vec)
                if base_dtype is None:
                    base_dtype = t.dtype
                else:
                    t = t.to(base_dtype)
                ret.append(t)
                continue

            if self.use_cache_only:
                if self.strict_cache:
                    raise KeyError(f"Missing query embedding for repository {repo_name}: {query[:120]}")
                self._cache_miss_total += 1
                if self._cache_miss_logged < self._cache_miss_log_first_n or (
                    self._cache_miss_total % self._cache_miss_log_every == 0
                ):
                    logger.warning("Query cache miss (cache-only): %s", query[:80])
                    self._cache_miss_logged += 1
                # Return a zero embedding so training/eval can continue.
                ret.append(torch.zeros(4096))
                continue

            # Generate embedding
            self.get_model()
            if self.tokenizer is None:
                raise ValueError("Tokenizer not initialized")

            tokenized = self.tokenizer(
                query,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            prompts = self.tokenizer.batch_decode(tokenized["input_ids"], skip_special_tokens=True)
            emb_outputs = self.model.embed(prompts)
            out0 = emb_outputs[0]
            if hasattr(out0, "embedding"):
                emb_vec = out0.embedding
            elif hasattr(out0, "outputs") and hasattr(out0.outputs, "embedding"):
                emb_vec = out0.outputs.embedding
            else:
                raise ValueError("Cannot extract embedding from model output")
            self.cache[query] = emb_vec
            t = torch.tensor(emb_vec)
            if base_dtype is None:
                base_dtype = t.dtype
            else:
                t = t.to(base_dtype)
            ret.append(t)

        if not ret:
            return torch.zeros(0, 4096)
        embeddings_tensor = torch.stack(ret)
        return embeddings_tensor

    def save_cache_final(self):
        if self.model is not None:
            self._save_cache()

