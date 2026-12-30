"""Issue #29 / PR #30: experimental vector-reduction RMSNorm candidate.

Covers the three review points from the mainline (PR #30 comment 8205702522):
1. fp32 reduces at most 64 elements per repeat: mask[1]=0,
   repeatTime=n/64, srcRepStride=8 (32B blocks). The "each 64-element segment
   holds a unique non-zero value" test at all four audited widths would fail
   if any segment were skipped; the legacy 128-per-repeat parameters are
   shown to be wrong on the CPU shim (which no longer sums both mask words).
2. an explicit V->S event sync (set_flag/wait_flag, HardEvent::V_S) is
   emitted between the WholeReduceSum call and the first scalar read.
3. the experimental entry is isolated: plain generate() rejects
   reduction="vector" for every plan (including 'add') and every replay path;
   codegen.generate_vector_experiment is the only producer, fixed to the
   rmsnorm baseline plan and the agreed schedule blocks=4/stride/skip_y=False.

The default kahan/plain generation stays byte-for-byte unchanged (golden
sha256 captured at c88d74a) and the vector option is not part of
selection.space, so no default search, submit or evaluation path reaches it.
"""

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kernelmind.backends.ascend.codegen import generate, generate_vector_experiment
from kernelmind.backends.build import build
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


def _run(exe, x, y):
    out = subprocess.run(
        [str(exe), str(x.shape[0]), str(x.shape[1])],
        input=x.tobytes() + y.tobytes(),
        capture_output=True,
        env=dict(os.environ),
        timeout=120,
    )
    return out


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


class EntryIsolation(unittest.TestCase):
    """Review point 3: plain generate() must keep rejecting reduction="vector"
    for *every* plan (the previous version accepted 'add' silently), and the
    experiment entry is fixed to the rmsnorm baseline + agreed schedule."""

    def test_plain_generate_rejects_vector_rmsnorm(self):
        with self.assertRaisesRegex(ValueError, "experiment-only"):
            generate("rmsnorm", PLAN, reduction="vector")

    def test_plain_generate_rejects_vector_add(self):
        # regression: generate('add', ..., reduction='vector') used to be
        # accepted (no reduction in the plan) and produced a plain add kernel
        with self.assertRaisesRegex(ValueError, "experiment-only"):
            generate("add", REGISTRY["add"].baseline, reduction="vector")

    def test_plain_generate_rejects_vector_reducesum(self):
        with self.assertRaisesRegex(ValueError, "experiment-only"):
            generate("reducesum", REGISTRY["reducesum"].baseline, reduction="vector")

    def test_unknown_reduction_rejected(self):
        with self.assertRaises(ValueError):
            generate("rmsnorm", PLAN, reduction="bogus")

    def test_plain_generate_rejects_experiment_string(self):
        # regression (second PR #30 review): the retired string sentinel
        # "vector-experiment" must be rejected like any other unknown value
        with self.assertRaises(ValueError):
            generate("rmsnorm", PLAN, blocks=4, reduction="vector-experiment")

    def test_replay_schedule_expansion_rejected(self):
        # the evaluator/replay path calls generate(**schedule) with a schedule
        # loaded from JSON: neither reduction spelling may produce a vector
        # kernel no matter how the schedule is spelled
        for name in ("vector", "vector-experiment"):
            schedule = {
                "blocks": 4, "layout": "stride", "skip_y": False, "reduction": name,
            }
            with self.assertRaises(ValueError):
                generate("rmsnorm", PLAN, **schedule)

    def test_experiment_schedule_fixed(self):
        with self.assertRaisesRegex(ValueError, "agreed schedule"):
            generate_vector_experiment(blocks=1)
        with self.assertRaisesRegex(ValueError, "agreed schedule"):
            generate_vector_experiment(layout="range")
        with self.assertRaisesRegex(ValueError, "agreed schedule"):
            generate_vector_experiment(skip_y=True)

    def test_not_in_search_space(self):
        from kernelmind.evolution.selection import space

        for blocks, layout, reduction, skip_y in space("rmsnorm", PLAN):
            self.assertIn(reduction, ("kahan", "plain"))


class VectorCandidate(unittest.TestCase):
    """Reviews points 1 and 2 in the generated source structure."""

    def test_experiment_source_golden(self):
        # the vector experiment source is pinned byte-for-byte: the entry
        # isolation rework (private emitter, no string sentinel) must not
        # change a single generated byte (sha captured at 8da9462)
        source = generate_vector_experiment()
        self.assertEqual(
            _sha(source),
            "b091a8b00e0d535bf3f21e778cd65fd1b0254d8105295be3e43595d7a13fd7a9",
        )

    def test_structure(self):
        source = generate_vector_experiment()
        self.assertIn("#define KM_BLOCKS 4", source)
        # fp32 semantics: 64 elements per repeat, low mask word only
        self.assertIn("const int32_t krep1 = (int32_t)(n / 64);", source)
        self.assertIn("const uint64_t kmask1[2] = {~0ULL, 0ULL};", source)
        self.assertIn("WholeReduceSum(v1, v0, kmask1, krep1, 1, 1, 8);", source)
        # explicit V->S sync between WholeReduceSum and the first scalar read
        i_call = source.index("WholeReduceSum(v1, v0")
        i_set = source.index("set_flag(PIPE_V, PIPE_S, kev1);")
        i_wait = source.index("wait_flag(PIPE_V, PIPE_S, kev1);")
        i_read = source.index("GetValue(q)")
        self.assertLess(i_call, i_set)
        self.assertLess(i_set, i_wait)
        self.assertLess(i_wait, i_read)
        # width guard
        self.assertIn("if (n != 64 && n != 128 && n != 256 && n != 512) return;", source)
        # the mean step is the vector call plus a <= 8 step combine: the
        # element-wise scalar loop ("j<n") must not appear in the vector source
        self.assertNotIn("j<n", source)
        # eps/sqrt/div chain follows as in the scalar candidates
        self.assertIn("Adds(v2, v1, 1e-5f, n);", source)
        self.assertIn("Sqrt(v3, v2, n);", source)
        self.assertIn("Div(v4, x, v3, n);", source)
        self.assertNotIn("GetValue(j)", source)


class VectorCPU(unittest.TestCase):
    """CPU end-to-end: vector source compiles and matches the reference on all
    four audited widths; a non-audited width produces the runner's NaN
    initialisation (kernel guard returns), not a wrong result."""

    def _build(self, source=None):
        d = Path(tempfile.mkdtemp())
        (d / "kernel.cpp").write_text(
            source if source is not None else generate_vector_experiment()
        )
        return build(d, "cpu")

    def test_four_widths_match_reference(self):
        exe = self._build()
        rng = np.random.default_rng(2042)
        for n in (64, 128, 256, 512):
            x = rng.standard_normal((8, n)).astype("f")
            y = rng.standard_normal((8, n)).astype("f")
            out = _run(exe, x, y)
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

    def test_segment_unique_nonzero_all_widths(self):
        """Mainline-required regression: give every 64-element segment its own
        unique non-zero value; the mean must include *every* segment. The
        legacy 128-per-repeat parameters (mask[1] set, srcRepStride=16) miss
        the second half of each repeat window and fail this test; a shim that
        summed both mask words would hide that."""
        exe = self._build()
        for n in (64, 128, 256, 512):
            x = np.zeros((8, n), dtype="f")
            for seg in range(n // 64):
                x[:, seg * 64 : (seg + 1) * 64] = float(seg + 1)
            y = x
            out = _run(exe, x, y)
            self.assertEqual(out.returncode, 0, out.stderr[-400:])
            actual = np.frombuffer(out.stdout, dtype="f").reshape(8, n)
            expected = (
                x.astype("float64")
                / np.sqrt((x.astype("float64") ** 2).mean(axis=1, keepdims=True) + 1e-5)
            )
            self.assertTrue(
                np.allclose(actual, expected.astype("f"), atol=1e-5, rtol=2e-5),
                f"width {n}: segments not all reduced",
            )

    def test_legacy_mask_params_wrong_on_cpu(self):
        """Negative control: the pre-review parameters (mask high word set,
        ceil(n/128) repeats, srcRepStride=16) must FAIL the segment test on
        the CPU shim, proving the shim independently enforces the fp32 64-bit
        mask and no longer masks the error."""
        legacy = generate_vector_experiment()
        legacy = legacy.replace("(int32_t)(n / 64);", "(int32_t)((n + 127) / 128);")
        legacy = legacy.replace("{~0ULL, 0ULL};", "{~0ULL, ~0ULL};")
        legacy = legacy.replace("krep1, 1, 1, 8);", "krep1, 1, 1, 16);")
        self.assertIn("(n + 127) / 128", legacy)
        exe = self._build(legacy)
        n = 256  # two repeat windows: the second is entirely skipped
        x = np.zeros((8, n), dtype="f")
        for seg in range(n // 64):
            x[:, seg * 64 : (seg + 1) * 64] = float(seg + 1)
        out = _run(exe, x, x)
        self.assertEqual(out.returncode, 0)
        actual = np.frombuffer(out.stdout, dtype="f").reshape(8, n)
        expected = (
            x.astype("float64")
            / np.sqrt((x.astype("float64") ** 2).mean(axis=1, keepdims=True) + 1e-5)
        )
        self.assertFalse(
            np.allclose(actual, expected.astype("f"), atol=1e-5, rtol=2e-5),
            "legacy 128-per-repeat parameters unexpectedly passed: "
            "the shim would be masking the fp32 mask error again",
        )

    def test_non_audited_width_rejected(self):
        exe = self._build()
        x = np.ones((8, 320), dtype="f")
        out = _run(exe, x, x)
        # the runner initialises the output buffer to NaN; the width guard in
        # the kernel returns without writing, so the observable behaviour is a
        # NaN result that fails every tolerance check (never a wrong number)
        self.assertEqual(out.returncode, 0)
        actual = np.frombuffer(out.stdout, dtype="f")
        self.assertEqual(actual.size, 8 * 320)
        self.assertTrue(bool(np.isnan(actual).all()))


if __name__ == "__main__":
    unittest.main()
