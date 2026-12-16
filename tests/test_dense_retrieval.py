import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from tools.dense_inputs import qwen_paths
from tools.dense_retrieval import (
    CODESAGE_REVISION, MODELS, Encoder, PREFIX, QwenVectors, main, rank, evaluate_repo, summarize, score_chunk,
)


def encode(texts, query=False):
    mapping = {"first": [1., 0.], "second": [0., 1.], "third": [-1., 0.]}
    return torch.tensor([mapping[t] for t in texts])


class DenseTest(unittest.TestCase):
    def setUp(self):
        self.graph = SimpleNamespace(num_nodes=5, type=torch.tensor([3, 4, 2, 3, 3]),
                                     starttimestamp=torch.tensor([0, 2, 0, 5, 0]),
                                     endtimestamp=torch.tensor([5, 8, 8, 8, 2]))
        self.nodes = [dict(name=t, path="", attr="") for t in
                      ("first", "second", "first", "third", "first")]
        self.issues = [(1, ["third", "second"], None, None, dict(issue_time=2, gt_nodes=[1, 3])),
                       (2, ["third"], None, None, dict(issue_time=5, gt_nodes=[3]))]

    def test_snapshots_rewrites_and_chunking(self):
        expected = [[(1, 1.), (0, 0.)], [(3, 1.), (1, 0.)]]
        for chunk in (1, 2, 1024):
            self.assertEqual(rank(self.issues, self.graph, self.nodes, encode, chunk), expected)

    def test_stored_qwen_cpu_cli_without_text_or_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "03_graph_feature_construction/rewriter/dvc"
            labels.mkdir(parents=True)
            rewrites = {str(i): {"query": q} for i, q, *_ in reversed(self.issues)}
            (labels / "rewriter_output_post.json").write_text(json.dumps(rewrites))
            (labels / "anchor_node.json").write_text("{}")
            code, query = [root / name for name in qwen_paths("dvc")]
            for path in (code, query):
                path.parent.mkdir(parents=True)
            save_file({"embeddings": 3 * encode([n["name"] for n in self.nodes]).double()}, code)
            save_file({f"issue_{i}": 7 * encode(q) for i, q, *_ in self.issues}, query)
            output = root / "results"
            argv = ["dense_retrieval.py", "--dataset-root", tmp, "--model", "qwen3",
                    "--repos", "dvc", "--chunk-size", "1", "--output", str(output)]
            with patch.dict("sys.modules", {
                "datasets": None,
                "bugloc_data": SimpleNamespace(prepare_training_data_fast=lambda *a: self.issues),
            }), patch("torch.load", return_value=self.graph), patch("sys.argv", argv), \
                    patch("sys.path", sys.path.copy()), \
                    patch("tools.dense_retrieval.Encoder", side_effect=AssertionError):
                main()
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["device"], "cpu")
            self.assertEqual(summary["overall"]["Hit@20"], .75)
            rows = [json.loads(r) for r in (output / "dvc.jsonl").read_text().splitlines()]
            self.assertEqual([[(m["node_id"], m["score"]) for m in r["matches"]] for r in rows],
                             rank(self.issues, self.graph, self.nodes, encode))
            save_file({"issue_1": torch.ones(2, 2)}, query)
            with self.assertRaisesRegex(ValueError, "issue_2"):
                QwenVectors(root, "dvc", 5, rewrites)
            save_file({"issue_2": torch.ones(1, 3)}, query)
            with self.assertRaisesRegex(ValueError, "mismatched"):
                QwenVectors(root, "dvc", 5, rewrites)

    def test_global_denominator_and_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "03_graph_feature_construction/rewriter/dvc"
            folder.mkdir(parents=True)
            for name in ("anchor_node.json", "rewriter_output_post.json"):
                (folder / name).write_text("{}")
            table = Mock()
            table.select_columns.return_value = self.nodes
            out = root / "pairs.jsonl"
            with patch.dict("sys.modules", {
                "datasets": SimpleNamespace(load_from_disk=lambda _: table),
                "bugloc_data": SimpleNamespace(prepare_training_data_fast=lambda *a: self.issues),
            }), patch("torch.load", return_value=self.graph):
                rows = evaluate_repo(root, "dvc", encode, 0, out)
            self.assertEqual(summarize(rows)["Hit@20"], .75)
            records = [json.loads(s) for s in out.read_text().splitlines()]
            self.assertEqual(records[0]["matches"][0]["node_id"], 1)
            self.assertEqual(records[0]["metrics"]["Hit@1"], .5)

    def test_coderank_prompt_only_on_queries(self):
        enc = Encoder.__new__(Encoder)
        enc.name, enc.batch_size, enc.model = "coderankembed", 2, Mock()
        enc.model.encode.return_value = torch.tensor([[0., 5.]])
        for query, expected in [(True, PREFIX + "a"), (False, "a")]:
            self.assertEqual(enc(["a"], query=query).tolist(), [[0., 1.]])
            self.assertEqual(enc.model.encode.call_args.args[0], [expected])

    def test_unixcoder_format_and_padding(self):
        enc = Encoder.__new__(Encoder)
        enc.name, enc.device, enc.batch_size, enc.max_length = "unixcoder", "cpu", 2, 512
        tok = enc.tokenizer = Mock(cls_token_id=0, sep_token_id=2, unk_token_id=3)
        tok.convert_tokens_to_ids.return_value = 6
        tok.return_value = {"input_ids": [[8], [9, 10]]}
        tok.pad.return_value.to.return_value = {"attention_mask": torch.tensor([[1]*5+[0], [1]*6])}
        enc.model = Mock(return_value=SimpleNamespace(last_hidden_state=torch.arange(12.).view(2, 6, 1)))
        pooled = enc.unixcoder_batch(["a", "b"])
        self.assertEqual(tok.pad.call_args.args[0]["input_ids"], [[0, 6, 2, 8, 2], [0, 6, 2, 9, 10, 2]])
        self.assertEqual(pooled.tolist(), [[2.], [8.5]])

    def test_codebert_and_codesage_encode_queries_and_nodes(self):
        for name in ("codebert", "codesage"):
            with self.subTest(name=name):
                tokenizer, model = Mock(), Mock()
                transformers = SimpleNamespace(
                    AutoTokenizer=tokenizer, AutoModel=model,
                    RobertaTokenizerFast=tokenizer, RobertaModel=model,
                )
                with patch.dict("sys.modules", {"transformers": transformers}):
                    encoder = Encoder(name, "cpu", batch_size=2, max_length=32)
                if name == "codesage":
                    options = dict(trust_remote_code=True, revision=CODESAGE_REVISION)
                    tokenizer.from_pretrained.assert_called_once_with(
                        MODELS[name], add_eos_token=True, **options)
                    model.from_pretrained.assert_called_once_with(MODELS[name], **options)
                else:
                    tokenizer.from_pretrained.assert_called_once_with(MODELS[name])
                    model.from_pretrained.assert_called_once_with(MODELS[name])
                encoder.tokenizer.return_value.to.return_value = {
                    "attention_mask": torch.tensor([[1, 1], [1, 0]])}
                encoder.model.return_value = SimpleNamespace(
                    last_hidden_state=torch.tensor([[[2., 2.], [2., -2.]], [[0., 5.], [9., 1.]]]),
                    pooler_output=torch.tensor([[0., 4.], [3., 0.]]),
                )
                for query in (True, False):
                    vectors = encoder(["x", "longer"], query=query)
                    encoder.tokenizer.assert_called_with(
                        ["longer", "x"], padding=True, truncation=True, max_length=32,
                        return_token_type_ids=False, return_tensors="pt")
                    expected = torch.eye(2) if name == "codesage" else torch.eye(2).flip(0)
                    torch.testing.assert_close(vectors, expected)

    def test_notebook_model_selection(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root / "dense_retrieval.ipynb").read_text(encoding="utf8"))["cells"]
        config = next(c for c in cells if c["source"][0].startswith("models = "))
        selection = next(c for c in cells if c["source"][0].startswith("held_out = "))
        env = {"project": root}
        exec("".join(config["source"]), env)
        self.assertEqual(env["models"], ["qwen3"])
        env["models"] = list(MODELS)
        exec("".join(selection["source"]), env)
        self.assertEqual(set(env["available"]), set(MODELS))
        env["models"] = ["codebert", "codebert"]
        with self.assertRaises(ValueError):
            exec("".join(selection["source"]), env)

    def test_retry_only_failed_batch_and_restore_order(self):
        enc = Encoder.__new__(Encoder)
        enc.name, enc.batch_size = "unixcoder", 2
        enc._encode = Mock(side_effect=[torch.eye(2), torch.cuda.OutOfMemoryError(),
                                        torch.tensor([[0., -1.]]), torch.tensor([[-1., 0.]])])
        result = enc(["a", "long", "bb", "ccc"])
        self.assertEqual(result.tolist(), [[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
        self.assertEqual([c.args[0] for c in enc._encode.call_args_list],
                         [["long", "ccc"], ["bb", "a"], ["bb"], ["a"]])

    def test_bulk_read_and_duplicate_node_lifetimes(self):
        from unittest.mock import MagicMock
        table = MagicMock()
        table.__len__.return_value = 5
        table.__getitem__.return_value = dict(path=[""]*3, name=["first", "second", "first"], attr=[""]*3)
        encoder = Mock(side_effect=encode)
        ranked = rank(self.issues, self.graph, table, encoder)
        table.__getitem__.assert_called_once_with([0, 1, 3])
        encoder.assert_called_with(["first", "second"])
        self.assertEqual(ranked, [[(1, 1.), (0, 0.)], [(1, 0.), (3, -1.)]])

    def test_more_than_twenty_candidates(self):
        graph = SimpleNamespace(num_nodes=30, type=torch.full((30,), 3),
                                starttimestamp=torch.zeros(30).long(), endtimestamp=torch.full((30,), 9))
        results = rank(self.issues, graph, [{"name": "first"}]*29 + [{"name": "third"}], encode, 6)
        self.assertEqual([i for i, _ in results[0]], [29, *range(19)])
        def limited_score(graph, times, idx, *args):
            if len(idx) > 10:
                raise torch.cuda.OutOfMemoryError()
            return score_chunk(graph, times, idx, *args)

        with patch("tools.dense_retrieval.score_chunk", side_effect=limited_score):
            self.assertEqual(rank(self.issues, graph, [{"name": "first"}]*29 + [{"name": "third"}],
                                  encode, 8192), results)


if __name__ == "__main__":
    unittest.main()
