"""CLI-level strict option guards (Issue #21 review): early non-rmsnorm
rejection and strict-mode consistency across resume, mirroring the --team rule.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kernelmind.judge import checks as judge
from kernelmind.records import fingerprint
from kernelmind.tasks import REGISTRY


def run_cli(args):
    return subprocess.run(
        [sys.executable, "-m", "kernelmind.workflows.search", *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=dict(os.environ),
    )


def resume_state(strict):
    return dict(
        env=fingerprint("cpu"),
        task="rmsnorm",
        backend="cpu",
        replay=None,
        strict=strict,
        seed=3,
        repeats=1,
        plan=REGISTRY["rmsnorm"].baseline,
        contract=judge.contract("rmsnorm"),
        captures=judge.manifest("rmsnorm"),
        rows=[],
        failures=[],
    )


class StrictCli(unittest.TestCase):
    def write_state(self, d, state):
        (d / "state.json").write_text(json.dumps(state))
        return (d / "state.json").read_text()

    def test_non_rmsnorm_strict_rejected_before_any_work(self):
        p = run_cli(["add", "--strict", "--budget", "1"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--strict only supports rmsnorm", p.stderr)
        self.assertNotIn("search-add-", p.stdout)  # no run directory created

    def test_resume_strict_mismatch_rejected_state_untouched(self):
        for old, new, label in (
            (False, True, "plain to strict"),
            (True, False, "strict to plain"),
            (None, True, "legacy missing key treated as false"),
        ):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                state = resume_state(old)
                if old is None:
                    state.pop("strict")
                original = self.write_state(root, state)
                p = run_cli(
                    ["rmsnorm", "--resume", str(root), "--budget", "1",
                     "--backend", "cpu", "--repeats", "1"]
                    + (["--strict"] if new else [])
                )
                self.assertNotEqual(p.returncode, 0, label)
                self.assertIn("repeat the original --strict setting", p.stderr, label)
                self.assertEqual((root / "state.json").read_text(), original, label)

    def test_resume_strict_to_strict_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write_state(root, resume_state(True))
            p = run_cli(
                ["rmsnorm", "--resume", str(root), "--budget", "1",
                 "--backend", "cpu", "--repeats", "1", "--strict"]
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            state = json.loads((root / "state.json").read_text())
            self.assertTrue(state["strict"])
            self.assertEqual(len(state["rows"]), 1)
            row = state["rows"][0]
            self.assertEqual(row["stage"], "passed")
            self.assertGreater(row["us"], 0)
            self.assertEqual([r["round"] for r in row["strict_swap3"]], [0, 1, 2])
            self.assertTrue(all(r["failures"] == 0 for r in row["strict_swap3"]))
            self.assertEqual(len(row["strict_ood"]), 8)
            self.assertTrue(all(r["failures"] == 0 for r in row["strict_ood"]))

    def test_resume_legacy_without_strict_key_plain_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            state = resume_state(None)
            state.pop("strict")
            self.write_state(root, state)
            p = run_cli(
                ["rmsnorm", "--resume", str(root), "--budget", "1",
                 "--backend", "cpu", "--repeats", "1"]
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            state = json.loads((root / "state.json").read_text())
            self.assertEqual(len(state["rows"]), 1)
            row = state["rows"][0]
            self.assertEqual(row["stage"], "passed")
            self.assertGreater(row["us"], 0)
            self.assertNotIn("strict_swap3", row)
            self.assertNotIn("strict_ood", row)
