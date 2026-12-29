"""Synthetic tests for tools/parse_op_summary.py.

Covers: shuffled-order normal summaries (repeats 10 and 3) with exact
median and valid-count assertions, whitespace-padded numeric fields,
missing columns, unit mismatch (renamed unit suffix), empty csv,
unreadable file, unexpected op name / op type / task type, multiple
devices, mixed stream, duplicate start times, non-finite start or
duration, non-positive duration, wrong task count (too few / too many),
and sanitized error output that never echoes input values. The tool
never executes anything and reads only offline CSV text.
"""
import contextlib
import io
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest

TOOLS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"
)
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import parse_op_summary as pos  # noqa: E402

HEADER = [
    "Device_id", "Model ID", "Task ID", "Stream ID", "Op Name", "OP Type",
    "Task Type", "Task Start Time(us)", "Task Duration(us)", "Block Dim",
]


def make_rows(repeats, seed=0, pad=False):
    """72-style rows for 7*repeats+2 tasks with distinct increasing starts."""
    n = 7 * repeats + 2
    rng = random.Random(seed)
    rows = []
    start = 1798583671409417.0
    for i in range(n):
        start += 137.0 + rng.random()
        dur = 90.0 + (i % 13) * 0.5
        row = {
            "Device_id": "0",
            "Model ID": "4294967295",
            "Task ID": str(i),
            "Stream ID": "2",
            "Op Name": "km_op",
            "OP Type": "km_op",
            "Task Type": "AI_VECTOR_CORE",
            "Task Start Time(us)": f"{start:.3f}\t" if pad else f"{start:.3f}",
            "Task Duration(us)": f"{dur:.3f}",
            "Block Dim": "1",
        }
        rows.append(row)
    return rows


def write_csv(directory, rows, header=HEADER):
    import csv as csv_mod

    path = os.path.join(directory, "op_summary_test.csv")
    with open(path, "w", newline="") as f:
        writer = csv_mod.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


class ParsePositive(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_shuffled_repeats_10(self):
        rows = make_rows(10)
        random.Random(11).shuffle(rows)
        path = write_csv(self.tmp, rows)
        result = pos.parse(path, 10)
        ordered = sorted(make_rows(10), key=lambda r: float(r["Task Start Time(us)"]))
        expected = statistics.median(
            [float(r["Task Duration(us)"]) for r in ordered[1:-1]]
        )
        self.assertEqual(result["repeats"], 10)
        self.assertEqual(result["task_count"], 72)
        self.assertEqual(result["valid_count"], 70)
        self.assertEqual(result["median_duration_us"], expected)

    def test_shuffled_repeats_3(self):
        rows = make_rows(3, seed=5)
        random.Random(2).shuffle(rows)
        path = write_csv(self.tmp, rows)
        result = pos.parse(path, 3)
        ordered = sorted(rows, key=lambda r: float(r["Task Start Time(us)"]))
        expected = statistics.median(
            [float(r["Task Duration(us)"]) for r in ordered[1:-1]]
        )
        self.assertEqual(result["task_count"], 23)
        self.assertEqual(result["valid_count"], 21)
        self.assertEqual(result["median_duration_us"], expected)

    def test_whitespace_padded_fields(self):
        rows = make_rows(3, seed=7, pad=True)
        random.Random(3).shuffle(rows)
        path = write_csv(self.tmp, rows)
        result = pos.parse(path, 3)
        self.assertEqual(result["valid_count"], 21)

    def test_reversed_order_same_median(self):
        rows = list(reversed(make_rows(4)))
        path = write_csv(self.tmp, rows)
        a = pos.parse(path, 4)
        straight = pos.parse(write_csv(self.tmp, make_rows(4), header=HEADER), 4)
        self.assertEqual(a, straight)


class ParseRejected(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.rows = make_rows(3)

    def check(self, rows, reason, header=HEADER, repeats=3, path=None):
        p = path or write_csv(self.tmp, rows, header=header)
        with self.assertRaises(pos.Invalid) as ctx:
            pos.parse(p, repeats)
        self.assertEqual(str(ctx.exception), reason)

    def test_missing_column(self):
        rows = [dict(r) for r in self.rows]
        self.check(rows, "missing columns", header=[c for c in HEADER if c != "Block Dim" and c != "Task Duration(us)"])

    def test_unit_mismatch(self):
        header = [c if c != "Task Duration(us)" else "Task Duration(ms)" for c in HEADER]
        self.check(self.rows, "unit mismatch", header=header)

    def test_empty_csv(self):
        self.check([], "empty csv")

    def test_cannot_read(self):
        self.check(None, "cannot read csv",
                   path=os.path.join(self.tmp, "nope.csv"))

    def test_unexpected_op_name(self):
        rows = [dict(r) for r in self.rows]
        rows[4]["Op Name"] = "other_op"
        self.check(rows, "unexpected op")

    def test_unexpected_op_type(self):
        rows = [dict(r) for r in self.rows]
        rows[4]["OP Type"] = "other_type"
        self.check(rows, "unexpected op")

    def test_unexpected_task_type(self):
        rows = [dict(r) for r in self.rows]
        rows[4]["Task Type"] = "AI_CORE"
        self.check(rows, "unexpected op")

    def test_multiple_devices(self):
        rows = [dict(r) for r in self.rows]
        rows[2]["Device_id"] = "1"
        self.check(rows, "multiple devices")

    def test_mixed_stream(self):
        rows = [dict(r) for r in self.rows]
        rows[2]["Stream ID"] = "3"
        self.check(rows, "mixed stream")

    def test_duplicate_start_time(self):
        rows = [dict(r) for r in self.rows]
        rows[5]["Task Start Time(us)"] = rows[4]["Task Start Time(us)"]
        self.check(rows, "duplicate or ambiguous start time")

    def test_non_finite_start(self):
        rows = [dict(r) for r in self.rows]
        rows[3]["Task Start Time(us)"] = "inf"
        self.check(rows, "non-finite value")

    def test_non_finite_duration(self):
        rows = [dict(r) for r in self.rows]
        rows[3]["Task Duration(us)"] = "nan"
        self.check(rows, "non-finite value")

    def test_invalid_number(self):
        rows = [dict(r) for r in self.rows]
        rows[3]["Task Duration(us)"] = "fast"
        self.check(rows, "invalid number")

    def test_non_positive_duration(self):
        rows = [dict(r) for r in self.rows]
        rows[3]["Task Duration(us)"] = "0.000"
        self.check(rows, "non-positive duration")
        rows[3]["Task Duration(us)"] = "-1.5"
        self.check(rows, "non-positive duration")

    def test_too_few_tasks(self):
        self.check(self.rows[:-1], "unexpected task count")

    def test_too_many_tasks(self):
        extra = dict(self.rows[0])
        extra["Task Start Time(us)"] = "1798583671600000.000"
        self.check(self.rows + [extra], "unexpected task count")


class CliBehaviour(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.rows = make_rows(2)
        random.Random(9).shuffle(self.rows)
        self.path = write_csv(self.tmp, self.rows)

    def run_cli(self, *args):
        proc = subprocess.run(
            [sys.executable, os.path.join(TOOLS, "parse_op_summary.py"), *args],
            capture_output=True, text=True, timeout=60,
        )
        return proc

    def test_cli_ok_exit_zero(self):
        proc = self.run_cli(self.path, "--repeats", "2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["valid_count"], 14)
        self.assertEqual(payload["task_count"], 16)
        expected = statistics.median(
            [float(r["Task Duration(us)"]) for r in
             sorted(self.rows, key=lambda r: float(r["Task Start Time(us)"]))[1:-1]]
        )
        self.assertEqual(payload["median_duration_us"], expected)

    def test_cli_error_exit_one_sanitized(self):
        rows = [dict(r) for r in self.rows]
        rows[1]["Stream ID"] = "7"
        path = write_csv(self.tmp, rows)
        proc = self.run_cli(path, "--repeats", "2")
        self.assertEqual(proc.returncode, 1)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload, {"error": "mixed stream"})
        # errors never echo input values
        self.assertNotIn("km_op", proc.stdout + proc.stderr)
        self.assertNotIn("1798583671409562", proc.stdout + proc.stderr)

    def test_cli_missing_repeats_rejected(self):
        proc = self.run_cli(self.path)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("usage:", proc.stderr)


if __name__ == "__main__":
    unittest.main()
