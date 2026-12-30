"""Issue #29: experimental vector-reduction RMSNorm candidate, offline regressions.

Guards that the default codegen path is byte-for-byte unchanged (golden sha256
captured at c88d74a before this PR), that reduction="vector" emits an explicit
WholeReduceSum call (never a scalar loop in its place), and that unsupported
plans (sum/max reductions, unknown reduction names) are rejected. The vector
option is deliberately not part of selection.py's search space, so no default
search, submit or evaluation path can reach it.
"""

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kernelmind.backends.ascend.codegen import generate
from kernelmind.backends.build import build
from kernelmind.judge.checks import matches
from kernelmind.tasks import REGISTRY

PLAN = REGISTRY["rmsnorm"].baseline
# golden sha256 of the generated sources at c88d74a (pre-change)
GOLDEN = {
    "kahan_default": "b5a631aa0139240f9858178d9cd2f03f6287a9c29f0116b4237777a17c3792e5",
    "plain_b4": "372e523a5ce834a44d3e5f595e5974adf6ca4957929fbc8da447496b516d80a1",
    "kahan_b4": "9b2d5445099758afca64ff2546336f414ae025893c75aadf4dfcf545266fbb3e",
}


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class DefaultUnchanged(unittest.TestCase):
    """The default (kahan/plain) generation must be byte-for-byte unchanged."""

    def test_golden_kahan_default(self):
        source = generate("rmsnorm", PLAN)
        self.assertEqual(_sha(source), GOLDEN["kahan_default"])

    def test_golden_kahan_blocks4(self):
        source = generate(
            "rmsnorm", PLAN, blocks=4, layout="stride", reduction="kahan", skip_y=False
        )
        self.assertEqual(_sha(source), GOLDEN["kahan_b4"])

    def test_golden_plain_blocks4(self):
        source = generate(
            "rmsnorm", PLAN, blocks=4, layout="stride", reduction="plain", skip_y=False
        )
        self.assertEqual(_sha(source), GOLDEN["plain_b4"])

    def test_golden_add_default(self):
        # a binary task takes the plain binary path; unchanged too
        source = generate("add", REGISTRY["add"].baseline)
        self.assertTrue(source.startswith("#define KM_BLOCKS 1"))
        self.assertIn("Add(", source)
        self.assertNotIn("WholeReduceSum", source)


class VectorCandidate(unittest.TestCase):
    def test_structure(self):
        source = generate(
            "rmsnorm", PLAN, blocks=4, layout="stride", reduction="vector", skip_y=False
        )
        self.assertIn("#define KM_BLOCKS 4", source)
        self.assertIn("WholeReduceSum(v1, v0, kmask1, krep1, 1, 1, 16);", source)
        self.assertIn(
            "if (n != 64 && n != 128 && n != 256 && n != 512) return;", source
        )
        # the mean step is the vector call plus a <= 4 step combine: the
        # element-wise scalar loop ("j<n") must not appear in the vector source
        self.assertNotIn("j<n", source)
        # eps/sqrt/div chain follows as in the scalar candidates
        self.assertIn("Adds(v2, v1, 1e-5f, n);", source)
        self.assertIn("Sqrt(v3, v2, n);", source)
        self.assertIn("Div(v4, x, v3, n);", source)
        self.assertNotIn("GetValue(j)", source)

    def test_sum_plan_rejected(self):
        with self.assertRaisesRegex(ValueError, "vector reduction only supports mean"):
            generate(
                "reducesum",
                REGISTRY["reducesum"].baseline,
                reduction="vector",
            )

    def test_max_plan_rejected(self):
        with self.assertRaisesRegex(ValueError, "vector reduction only supports mean"):
            generate("softmax", REGISTRY["softmax"].baseline, reduction="vector")

    def test_unknown_reduction_rejected(self):
        with self.assertRaises(ValueError):
            generate("rmsnorm", PLAN, reduction="bogus")

    def test_not_in_search_space(self):
        from kernelmind.evolution.selection import space

        for blocks, layout, reduction, skip_y in space("rmsnorm", PLAN):
            self.assertIn(reduction, ("kahan", "plain"))


class VectorCPU(unittest.TestCase):
    """CPU end-to-end: vector source compiles and matches the reference on all
    four audited widths; a non-audited width produces no output (kernel guard
    returns), not a wrong result."""

    def _build(self):
        d = Path(tempfile.mkdtemp())
        (d / "kernel.cpp").write_text(
            generate(
                "rmsnorm", PLAN, blocks=4, layout="stride", reduction="vector", skip_y=False
            )
        )
        return build(d, "cpu")

    def test_four_widths_match_reference(self):
        import os

        exe = self._build()
        rng = np.random.default_rng(2042)
        for n in (64, 128, 256, 512):
            x = rng.standard_normal((8, n)).astype("f")
            y = rng.standard_normal((8, n)).astype("f")
            out = subprocess.run(
                [str(exe), "8", str(n)],
                input=x.tobytes() + y.tobytes(),
                capture_output=True,
                env=dict(os.environ),
                timeout=60,
            )
            self.assertEqual(out.returncode, 0, out.stderr[-400:])
            self.assertEqual(len(out.stdout), 8 * n * 4)
            actual = np.frombuffer(out.stdout, dtype="f").reshape(8, n)
            expected = (
                x.astype("float64")
                / np.sqrt((x.astype("float64") ** 2).mean(axis=1, keepdims=True) + 1e-5)
            )
            self.assertTrue(
                np.allclose(actual, expected.astype("f"), atol=1e-5, rtol=2e-5), f"width {n}"
            )

    def test_non_audited_width_rejected(self):
        import os

        exe = self._build()
        x = np.ones((8, 320), dtype="f")
        y = x
        out = subprocess.run(
            [str(exe), "8", "320"],
            input=x.tobytes() + y.tobytes(),
            capture_output=True,
            env=dict(os.environ),
            timeout=60,
        )
        # the runner initialises the output buffer to NaN; the width guard in
        # the kernel returns without writing, so the observable behaviour is a
        # NaN result that fails every tolerance check (never a wrong number)
        self.assertEqual(out.returncode, 0)
        actual = np.frombuffer(out.stdout, dtype="f")
        self.assertEqual(actual.size, 8 * 320)
        self.assertTrue(bool(np.isnan(actual).all()))


if __name__ == "__main__":
    unittest.main()
