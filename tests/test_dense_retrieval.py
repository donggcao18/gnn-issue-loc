import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from tools.dense_retrieval import Encoder, PREFIX, rank, evaluate_repo, summarize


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

    def test_more_than_twenty_candidates(self):
        graph = SimpleNamespace(num_nodes=30, type=torch.full((30,), 3),
                                starttimestamp=torch.zeros(30).long(), endtimestamp=torch.full((30,), 9))
        results = rank(self.issues, graph, [{"name": "first"}]*29 + [{"name": "third"}], encode, 6)
        self.assertEqual([i for i, _ in results[0]], [29, *range(19)])


if __name__ == "__main__":
    unittest.main()
