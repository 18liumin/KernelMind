import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kernelmind.evolution.meta import commit, read, rollback, save, split
from kernelmind.evolution.policy import decide
from kernelmind.judge import checks as judge
from kernelmind.judge.evaluator import measure
from kernelmind.judge.verify import OOD_CLASSES, cases, check_ood, ood_rows, swap3
from kernelmind.tasks import reference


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

    def _rmsnorm_rounds(self, x, y):
        x2 = np.roll(x, 3, axis=1) * np.float32(0.5)
        y2 = -y
        out = [
            reference("rmsnorm", x, y).astype("f"),
            reference("rmsnorm", x2, y2).astype("f"),
        ]
        return x2, y2, out

    def test_rmsnorm_swap3_aba_pass(self):
        x, y = list(cases(42))[-1]
        x2, y2, out = self._rmsnorm_rounds(x, y)
        with patch("kernelmind.judge.verify.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = b"".join(
                o.tobytes() for o in (out[0], out[1], out[0])
            )
            run.return_value.stderr = b""
            results = []
            self.assertTrue(swap3("stub", "rmsnorm", 42, results=results))
            args = run.call_args[0][0]
            self.assertEqual(args[-2:], ["0", "2"])
            payload = run.call_args[1]["input"]
            self.assertEqual(payload, x.tobytes() + y.tobytes() + x2.tobytes()
                             + y2.tobytes() + x.tobytes() + y.tobytes())
        self.assertEqual([r["round"] for r in results], [0, 1, 2])
        self.assertTrue(all(r["failures"] == 0 for r in results))

    def test_rmsnorm_swap3_aaa_fails_round2(self):
        x, y = list(cases(42))[-1]
        _, _, out = self._rmsnorm_rounds(x, y)
        with patch("kernelmind.judge.verify.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = out[0].tobytes() * 3
            run.return_value.stderr = b""
            with self.assertRaisesRegex(ValueError, "round 1"):
                swap3("stub", "rmsnorm", 42)

    def test_rmsnorm_swap3_abb_fails_round3(self):
        x, y = list(cases(42))[-1]
        _, _, out = self._rmsnorm_rounds(x, y)
        with patch("kernelmind.judge.verify.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = b"".join(
                o.tobytes() for o in (out[0], out[1], out[1])
            )
            run.return_value.stderr = b""
            with self.assertRaisesRegex(ValueError, "round 2"):
                swap3("stub", "rmsnorm", 42)

    def test_rmsnorm_swap3_cpu_end_to_end(self):
        from kernelmind.backends.ascend.codegen import generate
        from kernelmind.backends.build import build
        from kernelmind.tasks import REGISTRY
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "kernel.cpp").write_text(
                generate("rmsnorm", REGISTRY["rmsnorm"].baseline)
            )
            exe = build(root, "cpu")
            results = []
            self.assertTrue(swap3(exe, "rmsnorm", results=results))
            self.assertEqual([r["round"] for r in results], [0, 1, 2])
            self.assertTrue(all(r["failures"] == 0 for r in results))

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


class OODRows(unittest.TestCase):
    def test_rmsnorm_ood_rows_pass(self):
        x, y = ood_rows(42)
        self.assertEqual(int(np.count_nonzero(x[7])), 1)
        out = reference("rmsnorm", x, y).astype("f")
        with patch("kernelmind.judge.verify.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = out.tobytes()
            run.return_value.stderr = b""
            results = []
            self.assertTrue(check_ood("stub", "rmsnorm", 42, results=results))
            args = run.call_args[0][0]
            self.assertEqual(args, ["stub", "8", "512"])
            self.assertEqual(run.call_args[1]["input"], x.tobytes() + y.tobytes())
        self.assertEqual([r["cls"] for r in results], list(OOD_CLASSES))
        self.assertTrue(all(r["failures"] == 0 for r in results))

    def test_rmsnorm_ood_fixed_scale_rejected(self):
        x, _ = ood_rows(42)
        coef = 1.0 / np.sqrt((x.astype("float64") ** 2).mean() + 1e-5)
        fake = (x.astype("float64") * coef).astype("f")
        with patch("kernelmind.judge.verify.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = fake.tobytes()
            run.return_value.stderr = b""
            with self.assertRaisesRegex(ValueError, "epsilon"):
                check_ood("stub", "rmsnorm", 42)

    def test_rmsnorm_ood_cpu_end_to_end(self):
        from kernelmind.backends.ascend.codegen import generate
        from kernelmind.backends.build import build
        from kernelmind.tasks import REGISTRY
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "kernel.cpp").write_text(
                generate("rmsnorm", REGISTRY["rmsnorm"].baseline)
            )
            exe = build(root, "cpu")
            results = []
            self.assertTrue(check_ood(exe, "rmsnorm", results=results))
            self.assertEqual(len(results), len(OOD_CLASSES))
            self.assertTrue(all(r["failures"] == 0 for r in results))
