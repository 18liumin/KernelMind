import json
import tempfile
import unittest
from pathlib import Path

from kernelmind.agents.plans import validate
from kernelmind.tasks import TASKS
from kernelmind.workflows.generate import run


class TestKernelMind(unittest.TestCase):
    def test_invalid_plans(self):
        for bad in (
            [],
            [["exp", 0]],
            [["sub", "x"]],
            [["add", "x", "y"]],
            [["neg", True]],
            [["evil();", "x"]],
            [["neg", "x"]] * 13,
        ):
            with self.assertRaises(ValueError):
                validate("silu", bad)

    def test_all(self):
        with tempfile.TemporaryDirectory() as d:
            for task in TASKS:
                with self.subTest(task=task):
                    self.assertTrue(run(task, "cpu", "offline", 1, 27, Path(d)))

    def test_feedback_and_repair(self):
        def fake(name, history):
            if not history:
                return '[["sub","x","y"]]'
            self.assertIn("expected", history[-1]["error"])
            return '[["add","x","y"]]'

        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(run("add", "cpu", "codex", 2, 1, Path(d), fake))
            data = json.loads(next(Path(d).glob("*/report.json")).read_text())
            self.assertEqual([x["stage"] for x in data["attempts"]], ["verify", "passed"])

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(run("add", "cpu", "codex", 1, 1, Path(d), lambda *_: "[]"))
