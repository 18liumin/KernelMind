import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kernelmind.evolution.meta import commit, read, rollback, save, split
from kernelmind.evolution.policy import decide
from kernelmind.judge import checks as judge
from kernelmind.judge.evaluator import measure
from kernelmind.judge.verify import cases


class Workflow(unittest.TestCase):
    def test_disjoint(self):
        with self.assertRaises(ValueError):
            split([dict(task="add")], ["add", "silu"])

    def test_policy_gate(self):
        a = dict(
            complete=True,
            new_pass=2,
            old_pass=2,
            same=False,
            widths={str(n): {"accepted": True} for n in (64, 128, 256, 512)},
        )
        self.assertTrue(decide([a, a]))
        self.assertFalse(decide([a, dict(a, new_pass=1)]))
        self.assertFalse(decide([a, dict(a, complete=False)]))
        self.assertFalse(decide([dict(a, same=True)] * 2))

    def test_reject_promote_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = dict(version="base", parent=None)
            new = dict(version="v2", parent="base")
            (root / "base").mkdir()
            save(root / "base/revision.json", old)
            save(root / "active.json", old)
            commit(root, old, new, False)
            self.assertEqual(read(root / "active.json"), old)
            commit(root, old, new, True)
            self.assertEqual(read(root / "active.json"), new)
            rollback(root)
            self.assertEqual(read(root / "active.json"), old)

    def test_stale_rejected(self):
        x, y = list(cases(42))[-1]
        with patch("kernelmind.judge.evaluator.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = (x + y).tobytes() * 2
            run.return_value.stderr = b"KM_US 1\n" * 7
            with self.assertRaisesRegex(ValueError, "stale"):
                measure("stub", dict(seed=42, repeats=1, task="add"))

    def test_scale_shortcut(self):
        x = np.full((1, 64), 5, dtype="f")
        self.assertFalse(judge.matches("rmsnorm", x * 0.17782, x, x))

    def test_capture(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.npz"
            x = np.ones((2, 64), dtype="f")
            np.savez(path, x=x, y=x)
            self.assertEqual(judge.load(path, "add")[0].shape, x.shape)
            np.savez(path, x=x.astype("d"))
            with self.assertRaises(ValueError):
                judge.load(path, "silu")

    def test_private_diagnostics(self):
        with patch("kernelmind.judge.checks.probe", return_value=False):
            with self.assertRaisesRegex(ValueError, "^private check failed$"):
                judge.private("stub", "softmax")
