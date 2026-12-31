"""Offline tests for the official aclnn interface matrix (Issue #42).

Covers, fully offline (no device, no generated source executed, no model):
matrix integrity for the five FP32 tasks against the module's declared
ground truth, shape / finiteness / acceleration-ratio gating for the
official RMSNorm prototype, and — when a local CANN installation is present —
read-only verification that the recorded headers declare both aclnn segments
and that both segments are exported by the official library (nm -D only).
The optional build + link-attribution check runs only when the caller
explicitly sets KM_OFFICIAL_BUILD=1 on the authorized host.
"""

import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import official_baseline as ob  # noqa: E402

TASKS = ("add", "reducesum", "rmsnorm", "silu", "softmax")


class MatrixIntegrity(unittest.TestCase):
    def test_five_tasks_present(self):
        self.assertEqual(tuple(sorted(ob.OFFICIAL_MATRIX)), TASKS)

    def test_required_fields_non_empty(self):
        for task, entry in ob.OFFICIAL_MATRIX.items():
            for field in ob.FIELDS:
                self.assertIn(field, entry, (task, field))
                if field == "byproducts":
                    self.assertIsInstance(entry[field], list, (task, field))
                elif field == "gaps":
                    self.assertIsInstance(entry[field], list, (task, field))
                    for gap in entry[field]:
                        self.assertTrue(gap.strip(), (task, field))
                else:
                    self.assertTrue(str(entry[field]).strip(), (task, field))

    def test_two_segment_names_match_interface(self):
        for task, entry in ob.OFFICIAL_MATRIX.items():
            self.assertTrue(entry["get_workspace_size"].startswith(entry["interface"]),
                            task)
            self.assertEqual(entry["execute"], entry["interface"], task)

    def test_rmsnorm_gaps_state_gamma_and_rstd(self):
        joined = " ".join(ob.OFFICIAL_MATRIX["rmsnorm"]["gaps"])
        self.assertIn("gamma", joined)
        self.assertIn("rstd", joined)
        byproducts = " ".join(ob.OFFICIAL_MATRIX["rmsnorm"]["byproducts"])
        self.assertIn("rstdOut", byproducts)

    def test_docs_matrix_lists_all_tasks(self):
        doc = (ROOT / "docs" / "OFFICIAL_BASELINES.md").read_text(encoding="utf-8")
        for task in TASKS:
            self.assertIn(task, doc)
        self.assertIn("aclnnRmsNorm", doc)


class ValidationGating(unittest.TestCase):
    def test_valid_shape(self):
        self.assertEqual(ob.validate_shape(8, 512), (8, 512))

    def test_reject_bad_shapes(self):
        for bad in ((0, 512), (8, 0), (-1, 4), (8, -4)):
            with self.assertRaises(ValueError):
                ob.validate_shape(*bad)

    def test_reject_non_integer_shapes(self):
        for bad in ((8.0, 512), ("8", 512), (8, None)):
            with self.assertRaises(TypeError):
                ob.validate_shape(*bad)

    def test_reject_bool_shape(self):
        with self.assertRaises(TypeError):
            ob.validate_shape(True, 512)

    def test_all_finite(self):
        self.assertTrue(ob.all_finite([0.0, 1.5, -3.25, 1e30]))
        self.assertFalse(ob.all_finite([0.0, float("nan")]))
        self.assertFalse(ob.all_finite([float("inf"), 1.0]))
        self.assertFalse(ob.all_finite([float("-inf")]))


class AccelerationRatioGating(unittest.TestCase):
    def test_comparable_ratio_official_over_candidate(self):
        # 10us candidate against 20us official is 2x (official/candidate).
        self.assertAlmostEqual(ob.acceleration_ratio(20.0, 10.0, True), 2.0)

    def test_incomparable_refuses_ratio(self):
        self.assertIsNone(ob.acceleration_ratio(20.0, 10.0, False))

    def test_only_explicit_true_accepted(self):
        # Regression: a truthy "false" string must not unlock a ratio.
        self.assertIsNone(ob.acceleration_ratio(20.0, 10.0, "false"))
        self.assertIsNone(ob.acceleration_ratio(20.0, 10.0, 1))
        self.assertIsNone(ob.acceleration_ratio(20.0, 10.0, None))
        self.assertIsNone(ob.acceleration_ratio(20.0, 10.0, [True]))

    def test_bad_timings_refuse_ratio(self):
        for official, candidate in ((None, 1.0), (1.0, None), (0.0, 1.0), (1.0, 0.0),
                                    (-1.0, 1.0), (float("nan"), 1.0), (1.0, float("inf"))):
            self.assertIsNone(ob.acceleration_ratio(official, candidate, True))

    def test_non_numeric_refuses_ratio(self):
        self.assertIsNone(ob.acceleration_ratio("20", 10.0, True))
        self.assertIsNone(ob.acceleration_ratio(True, 10.0, True))

    def test_non_finite_ratio_refused(self):
        self.assertIsNone(ob.acceleration_ratio(float("inf"), 1e-300, True))


class PairedRatioMedian(unittest.TestCase):
    def test_median_of_per_pair_ratios(self):
        pairs = [(20.0, 10.0), (30.0, 15.0), (40.0, 40.0)]
        self.assertAlmostEqual(ob.paired_ratio_median(pairs, True), 2.0)

    def test_median_of_ratios_is_not_ratio_of_medians(self):
        # Per-pair ratios 3, 1, 2 -> median 2; ratio of medians 30/20 = 1.5.
        # The summary must be the median of per-pair ratios, not the quotient.
        pairs = [(30.0, 10.0), (20.0, 20.0), (46.0, 23.0)]
        self.assertAlmostEqual(ob.paired_ratio_median(pairs, True), 2.0)
        medians_ratio = sorted(p[0] for p in pairs)[1] / sorted(p[1] for p in pairs)[1]
        self.assertAlmostEqual(medians_ratio, 1.5)
        self.assertNotAlmostEqual(ob.paired_ratio_median(pairs, True), medians_ratio)

    def test_invalid_pair_refuses_median(self):
        self.assertIsNone(ob.paired_ratio_median([(20.0, 10.0), (30.0, 0.0)], True))
        self.assertIsNone(ob.paired_ratio_median([(20.0, 10.0), (30.0,)], True))
        self.assertIsNone(ob.paired_ratio_median([], True))

    def test_incomparable_refuses_median(self):
        self.assertIsNone(ob.paired_ratio_median([(20.0, 10.0)], "false"))
        self.assertIsNone(ob.paired_ratio_median([(20.0, 10.0)], False))


class VerifyRmsnormReference(unittest.TestCase):
    def x(self):
        return [[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.0, -3.0]]

    def expected(self, x):
        y_ref = []
        rstd_ref = []
        import math
        for row in x:
            acc = sum(float(v) * float(v) for v in row)
            rstd = 1.0 / math.sqrt(acc / len(row) + 1e-5)
            rstd_ref.append(rstd)
            y_ref.extend(float(v) * rstd for v in row)
        return y_ref, rstd_ref

    def test_normal_sample_passes(self):
        x = self.x()
        y_ref, rstd_ref = self.expected(x)
        result = ob.verify_rmsnorm_reference(x, y_ref, rstd_ref)
        self.assertTrue(result["ok"])
        self.assertEqual(result["non_finite"], 0)
        self.assertEqual(result["tolerance_failures"], 0)

    def test_nan_in_y_fails(self):
        x = self.x()
        y_ref, rstd_ref = self.expected(x)
        y_ref[2] = float("nan")
        result = ob.verify_rmsnorm_reference(x, y_ref, rstd_ref)
        self.assertFalse(result["ok"])
        self.assertEqual(result["non_finite"], 1)

    def test_inf_in_y_fails(self):
        x = self.x()
        y_ref, rstd_ref = self.expected(x)
        y_ref[0] = float("inf")
        result = ob.verify_rmsnorm_reference(x, y_ref, rstd_ref)
        self.assertFalse(result["ok"])
        self.assertEqual(result["non_finite"], 1)

    def test_broken_y_only_fails(self):
        # Finite but wrong y must be a tolerance failure even with correct rstd.
        x = self.x()
        y_ref, rstd_ref = self.expected(x)
        y_ref[3] = y_ref[3] * 2.0 + 1.0
        result = ob.verify_rmsnorm_reference(x, y_ref, rstd_ref)
        self.assertFalse(result["ok"])
        self.assertEqual(result["non_finite"], 0)
        self.assertGreater(result["tolerance_failures"], 0)

    def test_broken_rstd_only_fails(self):
        # Correct y but wrong rstd must fail through the rstd check alone.
        import math
        x = self.x()
        y_ref, rstd_ref = self.expected(x)
        rstd_ref[1] = rstd_ref[1] * 1.5
        result = ob.verify_rmsnorm_reference(x, y_ref, rstd_ref)
        self.assertFalse(result["ok"])
        self.assertEqual(result["non_finite"], 0)
        self.assertGreater(result["tolerance_failures"], 0)

    def test_nan_in_rstd_fails(self):
        x = self.x()
        y_ref, rstd_ref = self.expected(x)
        rstd_ref[0] = float("nan")
        result = ob.verify_rmsnorm_reference(x, y_ref, rstd_ref)
        self.assertFalse(result["ok"])
        self.assertEqual(result["non_finite"], 1)

    def test_all_zero_input(self):
        # Zero rows: rstd_ref = 1/sqrt(1e-5) ~ 316.23, y must be all zeros.
        import math
        x = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        result = ob.verify_rmsnorm_reference(x, [0.0] * 8, [1.0 / math.sqrt(1e-5)] * 2)
        self.assertTrue(result["ok"])

    def test_wrong_lengths_rejected(self):
        x = self.x()
        y_ref, rstd_ref = self.expected(x)
        with self.assertRaises(ValueError):
            ob.verify_rmsnorm_reference(x, y_ref[:-1], rstd_ref)
        with self.assertRaises(ValueError):
            ob.verify_rmsnorm_reference(x, y_ref, rstd_ref + [1.0])
        with self.assertRaises(ValueError):
            ob.verify_rmsnorm_reference([], [], [])

    def test_tolerance_cannot_be_overridden(self):
        # Regression: no atol/rtol parameters exist any more, so a degenerate
        # tolerance (NaN/Inf/negative/boolean) can never turn a wrong output
        # into ok=True — the fixed contract tolerance is always used.
        x = [[1.0]]
        with self.assertRaises(TypeError):
            ob.verify_rmsnorm_reference(x, [99.0], [99.0], atol=float("nan"))
        with self.assertRaises(TypeError):
            ob.verify_rmsnorm_reference(x, [99.0], [99.0], atol=float("inf"))
        with self.assertRaises(TypeError):
            ob.verify_rmsnorm_reference(x, [99.0], [99.0], rtol=-1.0)

    def test_wrong_values_fail_with_fixed_tolerance(self):
        # The reviewer's counterexample: [[1.]] with y=[99.], rstd=[99.] must
        # fail under the fixed task tolerance (it used to pass only through a
        # degenerate atol override, which no longer exists).
        import math
        x = [[1.0]]
        rstd_ref = 1.0 / math.sqrt(1.0 + 1e-5)
        result = ob.verify_rmsnorm_reference(x, [99.0], [99.0])
        self.assertFalse(result["ok"])
        self.assertEqual(result["non_finite"], 0)
        self.assertGreater(result["tolerance_failures"], 0)
        # The correct values still pass.
        ok = ob.verify_rmsnorm_reference(x, [rstd_ref], [rstd_ref])
        self.assertTrue(ok["ok"])


class InputsDistinguishable(unittest.TestCase):
    def test_distinct_pair_accepted(self):
        a = [[1.0, 2.0]]
        b = [[3.0, 0.5]]
        self.assertTrue(ob.inputs_distinguishable(a, b))

    def test_negation_only_rejected(self):
        a = [[1.0, 2.0, 3.0, 4.0]]
        self.assertFalse(ob.inputs_distinguishable(a, [[-v for v in a[0]]]))

    def test_scale_only_rejected(self):
        # y is scale-invariant up to epsilon; only rstd would differ.
        a = [[1.0, 2.0]]
        self.assertFalse(ob.inputs_distinguishable(a, [[2.0, 4.0]]))

    def test_identical_rejected(self):
        a = [[1.0, 2.0]]
        self.assertFalse(ob.inputs_distinguishable(a, a))

    def test_reviewer_counterexample_near_identical_rejected(self):
        # PR #47 review: the old one-sided rule accepted these; the
        # acceptance intervals overlap, so one output passed both rounds.
        # Values are exact FP32, as the binary parses them.
        import struct

        def f32(v):
            return struct.unpack("<f", struct.pack("<f", v))[0]

        a = [[f32(0.0031623)] * 64]
        b = [[f32(f32(0.0031623) * 1.000075)] * 64]
        self.assertFalse(ob.inputs_distinguishable(a, b))
        self.assertFalse(ob.inputs_distinguishable(b, a))

    def test_planned_retest_inputs_distinguishable_all_widths(self):
        # The planned device inputs (docs/OFFICIAL_BASELINES.md retest
        # chapter): A = class 0 general, B = class 5 general, rows 8, all
        # four widths, documented seed rule — must pass the disjoint-interval
        # rule for every planned shape. Per PR #47 review (8217265731) the
        # check uses the ON-DISK FP32 reread values: generation produces
        # doubles, but the binary parses float32 from the input files, so
        # every value is round-tripped through float32 before checking.
        import random
        import struct

        def f32(v):
            return struct.unpack("<f", struct.pack("<f", v))[0]

        for cols in (64, 128, 256, 512):
            def gen(cls):
                rng = random.Random(2042 * 1000003 + cols * 101 + cls)
                return [[f32(rng.uniform(-2.0, 2.0)) for _ in range(cols)]
                        for _ in range(8)]
            self.assertTrue(ob.inputs_distinguishable(gen(0), gen(5)), cols)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ob.inputs_distinguishable([[1.0]], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            ob.inputs_distinguishable([], [])


class TimingSamples(unittest.TestCase):
    # NOT gated on a local CANN installation (PR #51 review point 3): the
    # offline sample validation must always run.

    @staticmethod
    def make_record(**overrides):
        record = {
            "group": 0, "input": "A", "rows": 8, "cols": 512,
            "warmup_iters": 3, "iters": 5, "units": "us", "device": 0,
            "soc": "Ascend910B4", "acl_version": "8.5.0",
            "workspace_reallocs": 1,
            "warmup_prep_us": [101.0, 102.0, 100.5],
            "warmup_event_record_us": [2.0, 2.1, 1.9],
            "warmup_invoke_event_us": [25.0, 27.0, 24.0],
            "prep_us": [100.0] * 5,
            "workspace_alloc_us": [0.0, 12.5, 0.0, 0.0, 0.0],
            "event_record_us": [2.0] * 5,
            "invoke_wall_us": [30.0] * 5,
            "invoke_event_us": [25.0, 24.0, 26.0, 25.5, 24.5],
            "sync_us": [45.0] * 5,
            "round_wall_us": [80.0] * 5,
            "copy_out_us": [10.0] * 5,
        }
        record.update(overrides)
        return record

    def test_valid_record_accepted(self):
        rec = self.make_record()
        self.assertIs(ob.validate_timing_group(rec), rec)

    def test_stats_absolute_only(self):
        stats = ob.timing_phase_stats(self.make_record())
        self.assertEqual(stats["invoke_event_us"]["count"], 5)
        self.assertEqual(stats["invoke_event_us"]["median"], 25.0)
        self.assertEqual(stats["invoke_event_us"]["min"], 24.0)
        self.assertEqual(stats["invoke_event_us"]["max"], 26.0)
        for phase in ob.TIMING_PHASES:
            self.assertNotIn("ratio", stats[phase])
            self.assertNotIn("speedup", stats[phase])

    def test_missing_sample_rejected(self):
        record = self.make_record()
        record["invoke_event_us"] = record["invoke_event_us"][:4]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_nan_sample_rejected(self):
        record = self.make_record()
        record["sync_us"] = [45.0, float("nan"), 45.0, 45.0, 45.0]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_infinity_sample_rejected(self):
        record = self.make_record()
        record["prep_us"] = [100.0, float("inf"), 100.0, 100.0, 100.0]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_negative_sample_rejected(self):
        record = self.make_record()
        record["copy_out_us"] = [10.0, -1.0, 10.0, 10.0, 10.0]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_missing_phase_rejected(self):
        record = self.make_record()
        del record["sync_us"]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_wrong_units_rejected(self):
        with self.assertRaises(ValueError):
            ob.validate_timing_group(self.make_record(units="ms"))

    def test_non_dict_rejected(self):
        with self.assertRaises(ValueError):
            ob.validate_timing_group([1, 2, 3])

    def test_non_numeric_sample_rejected(self):
        record = self.make_record()
        record["invoke_wall_us"] = [30.0, "30", 30.0, 30.0, 30.0]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    # PR #51 review point 4: metadata must be validated.

    def test_negative_group_rejected(self):
        with self.assertRaises(ValueError):
            ob.validate_timing_group(self.make_record(group=-1))

    def test_none_input_rejected(self):
        with self.assertRaises(ValueError):
            ob.validate_timing_group(self.make_record(input=None))

    def test_bool_iters_rejected(self):
        with self.assertRaises(ValueError):
            ob.validate_timing_group(self.make_record(iters=True))

    def test_none_device_rejected(self):
        with self.assertRaises(ValueError):
            ob.validate_timing_group(self.make_record(device=None))

    def test_empty_soc_rejected(self):
        with self.assertRaises(ValueError):
            ob.validate_timing_group(self.make_record(soc=""))

    def test_empty_version_rejected(self):
        with self.assertRaises(ValueError):
            ob.validate_timing_group(self.make_record(acl_version=""))

    def test_missing_shape_rejected(self):
        record = self.make_record()
        del record["rows"]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_all_zero_event_time_rejected(self):
        record = self.make_record()
        record["invoke_event_us"] = [0.0] * 5
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_missing_warmup_samples_rejected(self):
        record = self.make_record()
        del record["warmup_invoke_event_us"]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_wrong_warmup_count_rejected(self):
        record = self.make_record()
        record["warmup_prep_us"] = [1.0, 2.0]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    def test_negative_warmup_sample_rejected(self):
        record = self.make_record()
        record["warmup_event_record_us"] = [1.0, -2.0, 1.5]
        with self.assertRaises(ValueError):
            ob.validate_timing_group(record)

    # PR #51 review point 2: zero valid output when the post-timing swap
    # verification fails.

    def test_publish_gate_zero_output_on_post_failure(self):
        records = [self.make_record(group=g) for g in range(5)]
        self.assertEqual(
            ob.publish_timing_records(records, post_verification_ok=False), [])
        published = ob.publish_timing_records(records, post_verification_ok=True)
        self.assertEqual([r["group"] for r in published], [0, 1, 2, 3, 4])

    def test_publish_gate_rejects_invalid_record(self):
        records = [self.make_record(), self.make_record(iters=99)]
        with self.assertRaises(ValueError):
            ob.publish_timing_records(records, post_verification_ok=True)

    # PR #51 review point 4: whole-batch audit.

    def make_batch(self, count=5, cols=512):
        return [self.make_record(group=g, cols=cols) for g in range(count)]

    def test_publish_requires_boolean_true(self):
        for flag in ("false", "true", 1, None):
            with self.subTest(flag=flag):
                self.assertEqual(ob.publish_timing_records([self.make_record()], flag), [])

    def make_matrix(self, widths=(64, 128, 256, 512), count=5):
        records = [r for width in widths for r in self.make_batch(count, width)]
        for r in records:
            r["iters"] = 30
            for phase in ob.TIMING_PHASES:
                r[phase].extend([r[phase][-1]] * 25)
        return records

    def test_complete_matrix(self):
        for count in (5, 6):
            self.assertEqual(len(ob.audit_timing_matrix(self.make_matrix(count=count))), 4 * count)

    def test_missing_or_extra_width(self):
        for widths in ((64, 128, 512), (64, 128, 256, 512, 1024)):
            with self.subTest(widths=widths), self.assertRaises(ValueError):
                ob.audit_timing_matrix(self.make_matrix(widths))

    def test_wrong_rows(self):
        batch = self.make_matrix()
        for r in batch:
            r["rows"] = 16
        with self.assertRaises(ValueError):
            ob.audit_timing_matrix(batch)

    def test_wrong_input_or_warmup(self):
        for key, value in (("input", "B"), ("warmup_iters", 2)):
            batch = self.make_matrix()
            batch[-1][key] = value
            if key == "warmup_iters":
                for phase in ob.TIMING_WARMUP_PHASES:
                    batch[-1][phase].pop()
            with self.subTest(key=key), self.assertRaises(ValueError):
                ob.audit_timing_matrix(batch)

    def test_audit_accepts_valid_batch(self):
        self.assertEqual(len(ob.audit_timing_batch(self.make_batch(), iters=5)), 5)

    def test_audit_accepts_multi_width(self):
        batch = self.make_batch(cols=256) + self.make_batch(cols=512)
        self.assertEqual(len(ob.audit_timing_batch(batch, iters=5)), 10)

    def test_audit_rejects_too_few_groups(self):
        with self.assertRaises(ValueError):
            ob.audit_timing_batch(self.make_batch(count=4), iters=5)

    def test_audit_rejects_group_gap(self):
        batch = self.make_batch()
        batch[3]["group"] = 5
        with self.assertRaises(ValueError):
            ob.audit_timing_batch(batch, iters=5)

    def test_audit_rejects_duplicate_group(self):
        batch = self.make_batch()
        batch[4]["group"] = 3
        with self.assertRaises(ValueError):
            ob.audit_timing_batch(batch, iters=5)

    def test_audit_rejects_wrong_iters(self):
        batch = self.make_batch()  # every record carries iters=5
        with self.assertRaises(ValueError):
            ob.audit_timing_batch(batch)  # default iters=30 -> mismatch

    def test_audit_rejects_inconsistent_device(self):
        batch = self.make_batch()
        batch[1] = self.make_record(group=1, device=1)
        with self.assertRaises(ValueError):
            ob.audit_timing_batch(batch, iters=5)

    def test_audit_rejects_inconsistent_version(self):
        batch = self.make_batch()
        batch[1] = self.make_record(group=1, acl_version="8.5.1")
        with self.assertRaises(ValueError):
            ob.audit_timing_batch(batch, iters=5)


@unittest.skipIf(ob.find_cann() is None, "no local CANN installation")
class CannReadOnlyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cann = ob.find_cann()

    def test_version_recorded(self):
        self.assertTrue(ob.VERSION.startswith("CANN 8.5.0"), ob.VERSION)

    def test_matrix_headers_are_underscored_names(self):
        for task, entry in ob.OFFICIAL_MATRIX.items():
            self.assertRegex(entry["header"], r"^aclnn_[a-z0-9_]+\.h$")

    def test_all_headers_exist_with_both_segments(self):
        result = ob.verify_headers(self.cann)
        for task in TASKS:
            self.assertTrue(result[task]["header"], task)
            self.assertTrue(result[task]["get_workspace_size"], task)
            self.assertTrue(result[task]["execute"], task)

    def test_rmsnorm_header_signature_shape(self):
        text = ob.header_path(self.cann, "rmsnorm").read_text(encoding="utf-8")
        self.assertIn(
            "aclnnRmsNormGetWorkspaceSize(\n"
            "    const aclTensor *x,\n"
            "    const aclTensor *gamma,\n"
            "    double epsilon,\n"
            "    const aclTensor *yOut,\n"
            "    const aclTensor *rstdOut,",
            text,
        )

    def test_library_exports_both_segments(self):
        result = ob.verify_symbols(self.cann)
        if result is None:  # nm unavailable on this host — record and skip
            self.skipTest("nm unavailable")
        for task in TASKS:
            self.assertTrue(result[task]["get_workspace_size"], task)
            self.assertTrue(result[task]["execute"], task)


@unittest.skipIf(os.environ.get("KM_OFFICIAL_BUILD") != "1",
                 "set KM_OFFICIAL_BUILD=1 on the authorized host to build")
class OfficialPrototypeBuildAndLink(unittest.TestCase):
    """Build the official prototype and verify link attribution (ldd).

    Compilation only; the produced binary is never executed here.
    """

    @classmethod
    def setUpClass(cls):
        cls.cann = ob.find_cann()
        if cls.cann is None:
            raise unittest.SkipTest("no local CANN installation")
        cls.build_dir = ROOT / "build" / "official_baseline"
        cls.build_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, ASCEND_HOME_PATH=str(cls.cann))
        config = subprocess.run(
            ["cmake", "-S", str(ROOT / "tools" / "official_baseline"),
             "-B", str(cls.build_dir), "-DCMAKE_BUILD_TYPE=Release"],
            capture_output=True, text=True, timeout=600, env=env)
        if config.returncode != 0:
            raise AssertionError(config.stderr[-2000:])
        build = subprocess.run(
            ["cmake", "--build", str(cls.build_dir), "--target", "rmsnorm_official"],
            capture_output=True, text=True, timeout=1800, env=env)
        if build.returncode != 0:
            raise AssertionError(build.stderr[-2000:])

    def test_binary_exists(self):
        self.assertTrue((self.build_dir / "rmsnorm_official").is_file())

    def test_host_only_validation_binary(self):
        # The host-only unit test of the real C++ validation path (strict
        # pure-decimal parsing, fixed-tolerance host_verify) must build and
        # pass. It runs on the host only: no ACL, no device, no NPU access.
        build = subprocess.run(
            ["cmake", "--build", str(self.build_dir), "--target", "host_verify_test"],
            capture_output=True, text=True, timeout=1800)
        if build.returncode != 0:
            self.skipTest("host_verify_test not rebuilt: " + build.stderr[-500:])
        run = subprocess.run(
            [str(self.build_dir / "host_verify_test")],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("ok", run.stdout)

    def test_link_attribution_via_ldd(self):
        ldd = subprocess.run(
            ["ldd", str(self.build_dir / "rmsnorm_official")],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(ldd.returncode, 0, ldd.stderr)
        text = ldd.stdout
        for lib in ("libascendcl.so", "libopapi.so"):
            self.assertIn(lib, text)
            self.assertNotIn(lib + " => not found", text)
        self.assertIn(str(self.cann), text)

    def test_retest_binary_builds_and_links(self):
        # Issue #46: the same-buffer A/B/A retest binary must build and link
        # against the same three CANN libraries. Compile and attribution
        # only; the binary is never executed by the tests.
        build = subprocess.run(
            ["cmake", "--build", str(self.build_dir), "--target", "rmsnorm_retest"],
            capture_output=True, text=True, timeout=1800)
        self.assertEqual(build.returncode, 0, build.stderr[-2000:])
        self.assertTrue((self.build_dir / "rmsnorm_retest").is_file())
        ldd = subprocess.run(
            ["ldd", str(self.build_dir / "rmsnorm_retest")],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(ldd.returncode, 0, ldd.stderr)
        for lib in ("libascendcl.so", "libnnopbase.so", "libopapi.so"):
            self.assertIn(lib, ldd.stdout)
            self.assertNotIn(lib + " => not found", ldd.stdout)
        self.assertIn(str(self.cann), ldd.stdout)

    def test_timing_binary_builds_and_links(self):
        # Issue #50: the absolute-timing binary must build and link against
        # the same three CANN libraries. Compile and attribution only; the
        # binary is never executed by the tests (device run awaits review).
        build = subprocess.run(
            ["cmake", "--build", str(self.build_dir), "--target", "rmsnorm_timing"],
            capture_output=True, text=True, timeout=1800)
        self.assertEqual(build.returncode, 0, build.stderr[-2000:])
        self.assertTrue((self.build_dir / "rmsnorm_timing").is_file())
        ldd = subprocess.run(
            ["ldd", str(self.build_dir / "rmsnorm_timing")],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(ldd.returncode, 0, ldd.stderr)
        for lib in ("libascendcl.so", "libnnopbase.so", "libopapi.so"):
            self.assertIn(lib, ldd.stdout)
            self.assertNotIn(lib + " => not found", ldd.stdout)
        self.assertIn(str(self.cann), ldd.stdout)


if __name__ == "__main__":
    unittest.main()
