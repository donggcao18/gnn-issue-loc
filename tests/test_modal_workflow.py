"""Exercise the notebook wrapper without a Modal account or GPU."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
