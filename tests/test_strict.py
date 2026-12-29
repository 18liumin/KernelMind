"""Opt-in strict pre-timing checks for rmsnorm candidates (Issue #21)."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from kernelmind.judge.evaluator import evaluate
from kernelmind.tasks import REGISTRY


def stub_state(**kw):
    state = dict(task="rmsnorm", seed=7, repeats=1, backend="cpu",
                 plan=None, captures=[])
    state.update(kw)
    return state


class StrictGate(unittest.TestCase):
    def run_evaluate(self, state, row, swap3, ood):
        order = []

        def fake_verify(exe, name, seed, results, ragged=False):
            results.append(dict(shape=[8, 64], max_abs=0.1, failures=0))

        def fake_measure(exe, state, width=512):
            order.append("measure")
            return [1.0] * 7

        with ExitStack() as stack:
            stack.enter_context(patch("kernelmind.judge.checks.manifest", return_value=[]))
            stack.enter_context(patch("kernelmind.judge.checks.stress"))
            stack.enter_context(patch("kernelmind.judge.checks.private"))
            stack.enter_context(patch("kernelmind.judge.evaluator.verify", fake_verify))
            stack.enter_context(patch("kernelmind.judge.evaluator.measure", fake_measure))
            swap3_mock = stack.enter_context(
                patch("kernelmind.judge.evaluator.swap3", lambda *a, **k: swap3(order, *a, **k)))
            ood_mock = stack.enter_context(
                patch("kernelmind.judge.evaluator.check_ood", lambda *a, **k: ood(order, *a, **k)))
            evaluate("stub", state, row)
        return order, swap3_mock, ood_mock

    def test_default_off_skips_strict(self):
        def boom(order, *a, **k):
            order.append("strict")  # must never run

        row = dict(id=1, action="baseline", schedule={})
        order, _, _ = self.run_evaluate(stub_state(), row, boom, boom)
        self.assertEqual(row["stage"], "passed")
        self.assertIn("samples", row)
        self.assertEqual(order, ["measure"])

    def test_strict_pass_calls_both_before_benchmark(self):
        def fake_swap3(order, exe, name, seed=0, results=None):
            order.append("swap3")
            results.extend(
                dict(round=i, shape=[8, 512], max_abs=1e-07, failures=0) for i in range(3)
            )

        def fake_ood(order, exe, name, seed=0, results=None):
            order.append("ood")
            results.extend(
                dict(row=i, cls="c", max_abs=1e-07, failures=0) for i in range(8)
            )

        row = dict(id=1, action="baseline", schedule={})
        order, _, _ = self.run_evaluate(stub_state(strict=True), row, fake_swap3, fake_ood)
        self.assertEqual(order, ["swap3", "ood", "measure"])
        self.assertEqual(row["stage"], "passed")
        self.assertEqual(len(row["strict_swap3"]), 3)
        self.assertEqual(len(row["strict_ood"]), 8)

    def test_strict_swap3_failure_blocks_timing(self):
        def bad_swap3(order, exe, name, seed=0, results=None):
            order.append("swap3")
            raise ValueError("swap3 boom")

        def boom(order, *a, **k):
            order.append("ood-spy")

        row = dict(id=1, action="baseline", schedule={})
        order, _, _ = self.run_evaluate(stub_state(strict=True), row, bad_swap3, boom)
        self.assertEqual(row["stage"], "strict_swap3")
        self.assertEqual(row["error"], "swap3 boom")
        self.assertNotIn("samples", row)
        self.assertEqual(order, ["swap3"])

    def test_strict_ood_failure_blocks_timing(self):
        def fake_swap3(order, exe, name, seed=0, results=None):
            order.append("swap3")

        def bad_ood(order, exe, name, seed=0, results=None):
            order.append("ood")
            raise ValueError("ood boom")

        row = dict(id=1, action="baseline", schedule={})
        order, _, _ = self.run_evaluate(stub_state(strict=True), row, fake_swap3, bad_ood)
        self.assertEqual(row["stage"], "strict_ood")
        self.assertEqual(row["error"], "ood boom")
        self.assertNotIn("samples", row)
        self.assertEqual(order, ["swap3", "ood"])

    def test_strict_rejects_non_rmsnorm(self):
        def boom(order, *a, **k):
            order.append("spy")  # must never run

        row = dict(id=1, action="baseline", schedule={})
        order, _, _ = self.run_evaluate(stub_state(task="add", strict=True), row, boom, boom)
        self.assertEqual(row["stage"], "strict")
        self.assertIn("rmsnorm", row["error"])
        self.assertNotIn("samples", row)
        self.assertEqual(order, [])

    def test_strict_cpu_end_to_end(self):
        from kernelmind.backends.ascend.codegen import generate
        from kernelmind.backends.build import build
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "kernel.cpp").write_text(
                generate("rmsnorm", REGISTRY["rmsnorm"].baseline)
            )
            exe = build(root, "cpu")
            state = stub_state(strict=True, seed=0)
            row = dict(id=1, action="baseline", schedule={})
            with ExitStack() as stack:
                stack.enter_context(patch("kernelmind.judge.checks.manifest", return_value=[]))
                stack.enter_context(patch("kernelmind.judge.checks.stress"))
                stack.enter_context(patch("kernelmind.judge.checks.private"))
                stack.enter_context(patch("kernelmind.judge.evaluator.measure", lambda *a, **k: [1.0] * 7))
                evaluate(exe, state, row)
            self.assertEqual(row["stage"], "passed")
            self.assertIn("samples", row)
            self.assertEqual([r["round"] for r in row["strict_swap3"]], [0, 1, 2])
            self.assertTrue(all(r["failures"] == 0 for r in row["strict_swap3"]))
            self.assertEqual(len(row["strict_ood"]), 8)
            self.assertTrue(all(r["failures"] == 0 for r in row["strict_ood"]))
