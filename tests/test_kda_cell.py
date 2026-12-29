"""Integration with the pinned KDA source tree plus tools/ascendc.patch."""

import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from kernelmind.bridge.cell import export, stage
from kernelmind.judge.checks import contract
from kernelmind.tasks import REGISTRY


def available():
    if not find_spec("kda") or not find_spec("kda.tasks"):
        return False
    from kda.tasks import VALID_LANGUAGES

    return "ascendc" in VALID_LANGUAGES


@unittest.skipUnless(available(), "requires full KDA with Ascend C patch")
class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "cell"

    def test_contracts(self):
        for name in REGISTRY:
            with self.subTest(name=name):
                task = export(name, self.root)
                self.assertEqual(task.language.name, "ascendc")
                self.assertEqual(
                    json.loads((task.task_dir / "contract.json").read_text()), contract(name)
                )
                self.assertTrue((task.task_dir / "baseline.cpp").stat().st_size)

    def test_submission(self):
        stage("add", self.root)
        repo = self.root / "repo"
        with self.assertRaises(FileExistsError):
            stage("add", self.root)
        public = repo / "dataset/task"
        self.assertFalse((public / "eval.py").exists())
        self.assertIn("Ascend C", (repo / "AGENTS.md").read_text())
        self.assertEqual(
            (self.root / "repo_base_sha").read_text().strip(),
            subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip(),
        )
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "tools/kda_submit.py"),
            "add",
            "--cell",
            str(self.root),
            "--cpu",
            "--output",
            str(self.root / "results"),
        ]

        def run():
            return subprocess.run(cmd, text=True, capture_output=True, timeout=120)

        (self.root / "tasks/add/eval.py").write_text("raise SystemExit(99)")
        good = run()
        self.assertEqual(good.returncode, 0, good.stderr + good.stdout)
        self.assertIn("submission passed", good.stdout)
        source = repo / "solution/kernel.cpp"
        source.write_text(source.read_text().replace("Add(", "Sub("))
        bad = run()
        self.assertEqual(bad.returncode, 1, bad.stderr + bad.stdout)
        self.assertIn("submission verify", bad.stdout)
        (public / "contract.json").write_text("{}")
        mismatch = run()
        self.assertNotEqual(mismatch.returncode, 0)
        self.assertIn("workspace contract differs", mismatch.stderr)
