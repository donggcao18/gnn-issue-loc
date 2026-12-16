"""Exercise the notebook wrapper without a Modal account or GPU."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import modal_pipeline as pipeline
from tools import modal_workflow as workflow


class ModalWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        configs = self.root / "configs/repos"
        shutil.copytree(workflow.CONFIGS, configs)
        shutil.copy(workflow.ROOT / "exclude.txt", self.root)
        self.enterContext(patch.object(workflow, "ROOT", self.root))
        self.enterContext(patch.object(workflow, "CONFIGS", configs))
        self.launch = self.enterContext(patch.object(workflow.subprocess, "run"))
        self.inventory = self.enterContext(patch.object(workflow, "inventory"))

    def test_manual_reuse_and_train(self):
        run = workflow.ModalRun(reuse=True)
        run.prepare()
        run.train()
        self.inventory.assert_not_called()
        prepare, train = self.launch.call_args_list
        self.assertIn("--reuse", prepare.args[0])
        self.assertIn("modal_grepo.py::train", train.args[0])
        self.assertNotIn("--detach", train.args[0])
        self.assertEqual(train.kwargs["env"]["GREPO_GPU"], run.gpu)
        self.assertEqual(train.kwargs["env"]["GREPO_DATA_VOLUME"], run.volume)
        selected = workflow.names(workflow.CONFIGS / "grepo_selected_manual.txt")
        self.assertEqual(selected, run.repos)
        self.assertEqual((len(selected), len(run.validation)), (68, 9))

    def test_failed_prepare_never_launches_gpu(self):
        run = workflow.ModalRun(reuse=True)
        self.launch.side_effect = RuntimeError("CPU failed")
        with self.assertRaisesRegex(RuntimeError, "CPU failed"):
            run.train()
        self.launch.assert_called_once()
        self.assertIn("modal_grepo.py::prepare", self.launch.call_args.args[0])

    def test_e7_variants_reuse_preparation_and_reject_typos(self):
        run = workflow.ModalRun(reuse=True)
        with self.assertRaisesRegex(ValueError, "variant"):
            run.train(ablation="woNodeType")
        self.launch.assert_not_called()
        run.train(ablation="woSim")
        run.train(ablation="woAnchor")
        run.evaluate("model.pth", ablation="woET")
        prepare, *jobs = self.launch.call_args_list
        self.assertIn("modal_grepo.py::prepare", prepare.args[0])
        self.assertEqual(len(jobs), 3)
        for call, variant in zip(jobs, ("woSim", "woAnchor", "woET")):
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index("--ablation") + 1], variant)

    def test_e7_manual_train_and_eval_use_same_feature_mask(self):
        paths = dict.fromkeys(("anchor", "graph", "content", "cache", "splits"), self.root)
        checkpoint = self.root / "checkpoints/epoch_end_epoch10_issue0.pth"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"test")
        run = workflow.ModalRun(reuse=True)
        args = SimpleNamespace(scope="manual", stage="gat", epochs=10, max_issues=0,
                               effective_batch_size=1, learning_rate=1e-4, candidates="", checkpoint="", hops=None)
        for variant, flags in (("full", []), ("woSim", ["--ablate_wo_sim"]),
                               ("woAnchor", ["--ablate_wo_anchor"]), ("woET", ["--ablate_wo_edge_type"])):
            with self.subTest(variant=variant), patch.object(pipeline, "execute") as execute:
                args.ablation = variant
                pipeline.run_gat(args, paths, run.repos, run.validation, self.root)
                train, evaluate = [call.args[0] for call in execute.call_args_list]
                for cmd, repos in ((train, run.repos[:-9]), (evaluate, run.validation)):
                    self.assertEqual([x for x in cmd if str(x).startswith("--ablate")], flags)
                    self.assertEqual(cmd[cmd.index("--input_dim") + 1], "6")
                    self.assertEqual(cmd[cmd.index("--repos") + 1:cmd.index("--joint_test_repos")], repos)
                self.assertNotIn("--resume_from", train)
                self.assertIn("--eval_only", evaluate)
                self.assertIn(checkpoint, evaluate)

    def test_e9_checkpoint_sweep(self):
        run = workflow.ModalRun(reuse=True)
        checkpoint = self.root / "full.pth"
        checkpoint.write_bytes(b"test")
        paths = dict.fromkeys(("anchor", "graph", "content", "cache", "splits"), self.root)
        for invalid in (-1, True, 4):
            with self.assertRaises(ValueError):
                run.evaluate(str(checkpoint), hops=invalid)
        self.launch.assert_not_called()
        for hops in range(4):
            run.evaluate(str(checkpoint), hops=hops)
            launch = self.launch.call_args.args[0]
            self.assertEqual(launch[launch.index("--hops") + 1], str(hops))
            self.assertEqual(launch[launch.index("--checkpoint") + 1], str(checkpoint))
            args = SimpleNamespace(scope="manual", stage="eval", epochs=10, max_issues=0,
                                   effective_batch_size=1, learning_rate=1e-4, candidates="",
                                   checkpoint=str(checkpoint), hops=hops, ablation="full")
            cmd = pipeline.gat_command(args, paths, run.repos, run.validation, self.root)
            for flag in ("--num_hops", "--inferer_num_hops"):
                self.assertEqual(cmd[cmd.index(flag) + 1], str(hops))
            self.assertIn("--controlled_radius", cmd)
            self.assertIn("--eval_only", cmd)
            self.assertEqual(cmd[cmd.index("--num_layers") + 1], "4")
            self.assertEqual(cmd[cmd.index("--max_subgraph_size") + 1], "80000")
        self.assertEqual(self.launch.call_count, 5)

    def test_changed_selection_requires_preview(self):
        run = workflow.ModalRun(source="pilot_repos.txt", reuse=True)
        (self.root / "exclude.txt").write_text(run.repos[0])
        with self.assertRaisesRegex(RuntimeError, "selection changed"):
            run.train()
        self.launch.assert_not_called()

    def test_verify_only(self):
        repos = workflow.names(workflow.CONFIGS / "pilot_repos.txt")
        self.inventory.return_value = {
            path: {"Size": 42, "Sha256": "a" * 64}
            for repo in repos for path in workflow.required_files(repo)
        }

        def check_plan(command, **kwargs):
            self.assertIn("--verify-only", command)
            plan = Path(command[command.index("--plan-file") + 1])
            self.assertEqual(len(json.loads(plan.read_text())["files"]), 10)

        self.launch.side_effect = check_plan
        run = workflow.ModalRun(source="pilot_repos.txt", verify_only=True)
        run.transfer()
        with self.assertRaisesRegex(ValueError, "Verification only"):
            run.train()
        self.launch.assert_called_once()
