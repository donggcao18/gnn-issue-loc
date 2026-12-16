import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.dense_inputs import dense_files, qwen_paths


ROOT = Path(__file__).resolve().parents[1]


class DensePreparationTest(unittest.TestCase):
    def setUp(self):
        table = "01_graph_construction/savedata/repos/dvc/"
        self.paths = [
            table + "dataset_info.json", table + "state.json",
            table + "data-00000-of-00002.arrow", table + "data-00001-of-00002.arrow",
            "01_graph_construction/pyggraph/dvc.timed.pt",
            "03_graph_feature_construction/rewriter/dvc/anchor_node.json",
            "03_graph_feature_construction/rewriter/dvc/rewriter_output_post.json",
        ]
        extras = [table.replace("/dvc/", "/poetry/") + "data.arrow",
                  "04_node_content_embeddings/get_content_embedding/dvc/dvc_embeddings.safetensors"]
        self.index = {key: {"Size": 4096, "Sha256": "a" * 64} for key in self.paths + extras}

    def test_only_dense_inputs_and_all_shards(self):
        self.assertEqual([row[0] for row in dense_files("dvc", self.index)], self.paths)
        with self.assertRaisesRegex(ValueError, "No Arrow shards"):
            dense_files("dvc", {k: v for k, v in self.index.items() if not k.endswith(".arrow")})
        del self.index[self.paths[1]]
        with self.assertRaisesRegex(ValueError, "state.json"):
            dense_files("dvc", self.index)

    def test_qwen_needs_only_graph_labels_and_stored_vectors(self):
        vectors = list(qwen_paths("dvc"))
        self.index[vectors[1]] = {"Size": 4096, "Sha256": "b" * 64}
        no_table = {k: v for k, v in self.index.items() if "savedata" not in k}
        self.assertEqual([r[0] for r in dense_files("dvc", no_table, ["qwen3"])],
                         self.paths[4:] + vectors)
        self.assertEqual([r[0] for r in dense_files("dvc", self.index, ["qwen3", "codebert"])],
                         self.paths + vectors)

    def test_empty_partial_and_ready_volume(self):
        # Keep the real entrypoint logic, but run without the Modal SDK or credentials.
        sdk = Mock()
        sdk.App.return_value.local_entrypoint.return_value = lambda fn: fn
        sdk.exception.NotFoundError = FileNotFoundError
        with patch.dict(sys.modules, {"modal": sdk}), patch("tools.modal_workflow.inventory", return_value=self.index):
            import modal_transfer as transfer
            with patch.object(transfer, "run_transfers") as launch:
                listing = transfer.volume.iterdir
                listing.side_effect = FileNotFoundError()
                transfer.prepare_dense("/data/datasets/test", "dvc")
                self.assertEqual([r[0] for r in launch.call_args.args[0][0]["files"]], self.paths)
                listing.side_effect = None
                listing.return_value = [SimpleNamespace(path="datasets/test/" + k, size=4096)
                                        for k in self.paths]
                launch.reset_mock()
                transfer.prepare_dense("/data/datasets/test", "dvc")
                launch.assert_not_called()
                listing.return_value[1].size = 0
                del listing.return_value[3]
                transfer.prepare_dense("/data/datasets/test", "dvc")
                self.assertEqual([r[0] for r in launch.call_args.args[0][0]["files"]],
                                 [self.paths[1], self.paths[3]])
                with self.assertRaises(ValueError):
                    transfer.prepare_dense("/data/datasets/test", "../other")

    def test_notebook_requires_successful_cpu_check(self):
        cells = json.loads((ROOT / "dense_retrieval.ipynb").read_text(encoding="utf8"))["cells"]
        source = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        prepare = next(s for s in source if "def run_modal(" in s)
        retrieve = next(s for s in source if "modal_grepo.py::dense" in s)
        run = Mock(side_effect=[None, RuntimeError("check failed")])
        env = dict(sys=sys, os=SimpleNamespace(environ={}), subprocess=SimpleNamespace(run=run),
                   project=ROOT, env="main", volume="test", dataset_root="/data/datasets/test",
                   repos=["dvc"], models=["codebert"], gpu="T4", prepare_inputs=True)
        with self.assertRaisesRegex(RuntimeError, "check failed"):
            exec(prepare, env)
        self.assertEqual([call.args[0][6] for call in run.call_args_list],
                         ["modal_transfer.py::prepare_dense", "modal_grepo.py::check_dense_inputs"])
        with self.assertRaisesRegex(RuntimeError, "step 3"):
            exec(retrieve, env)
        self.assertEqual(run.call_count, 2)
        run.side_effect = None
        env["prepare_inputs"] = False
        exec(prepare, env)
        self.assertEqual(run.call_count, 3)
        self.assertIn("modal_grepo.py::check_dense_inputs", run.call_args.args[0])
        self.assertEqual(run.call_args.args[0][-2:], ["--models", "codebert"])
        env["models"] = ["qwen3"]
        with self.assertRaisesRegex(RuntimeError, "step 3"):
            exec(retrieve, env)
        env["models"] = ["codebert"]
        env["volume"] = "other"
        with self.assertRaisesRegex(RuntimeError, "step 3"):
            exec(retrieve, env)
