#!/usr/bin/env python3
"""Offline parsing of single-device single-stream msprof op_summary CSV.

Usage:
    python tools/parse_op_summary.py SUMMARY.csv --repeats 10

Reads a previously exported mindstudio_profiler op_summary CSV with the
standard library only. The tool never runs on the device, never re-runs
the profiled application and never touches the online judging logic; it
only re-parses an offline report file.

The parser is constrained to one device, one stream and the fixed target
op km_op on AI_VECTOR_CORE. Required columns (exact names, exact unit
suffix) are Device_id, Task ID, Stream ID, Op Name, OP Type, Task Type,
Task Start Time(us) and Task Duration(us); a column renamed to a
different unit is rejected as a unit mismatch.

Every data row must be the target op; multiple devices and mixed
streams are rejected. Task Start Time(us) values must be finite, unique
and unambiguous after numeric coercion, Task Duration(us) values must be
finite and strictly positive. Rows are sorted numerically by start time
and the task count must equal 7*repeats+2: a warm-up launch and a final
input-rewrite launch bracket 7 batches of `repeats` timed launches, so
dropping the first and the last task leaves exactly 7*repeats valid
durations.

Output is one sanitized JSON object on stdout: the repeats value, the
total task count, the valid count and the median Task Duration(us) of
the valid region. Errors are fixed reason strings; input values are
never echoed in error output. Exit status is 0 when the summary parses
and validates, 1 otherwise.
"""
import argparse
import csv
import json
import math
import statistics
import sys

REQUIRED_COLUMNS = (
    "Device_id",
    "Task ID",
    "Stream ID",
    "Op Name",
    "OP Type",
    "Task Type",
    "Task Start Time(us)",
    "Task Duration(us)",
)
UNIT_COLUMNS = {
    "Task Start Time(us)": "Task Start Time",
    "Task Duration(us)": "Task Duration",
}
OP_NAME = "km_op"
OP_TYPE = "km_op"
TASK_TYPE = "AI_VECTOR_CORE"
BATCHES = 7


class Invalid(Exception):
    """Fixed reason string; never carries values from the input file."""


def _number(field):
    text = (field or "").strip()
    try:
        return float(text)
    except ValueError:
        raise Invalid("invalid number")


def parse(path, repeats):
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            rows = list(reader)
    except OSError:
        raise Invalid("cannot read csv")
    stripped = {c for c in columns if c is not None}
    for column in REQUIRED_COLUMNS:
        if column in stripped:
            continue
        base = UNIT_COLUMNS.get(column)
        if base and any(c is not None and c.startswith(base + "(") for c in stripped):
            raise Invalid("unit mismatch")
        raise Invalid("missing columns")
    if not rows:
        raise Invalid("empty csv")
    devices = set()
    streams = set()
    starts = []
    durations = []
    for row in rows:
        if row.get("Op Name") != OP_NAME or row.get("OP Type") != OP_TYPE:
            raise Invalid("unexpected op")
        if row.get("Task Type") != TASK_TYPE:
            raise Invalid("unexpected op")
        devices.add((row.get("Device_id") or "").strip())
        streams.add((row.get("Stream ID") or "").strip())
        start = _number(row.get("Task Start Time(us)"))
        duration = _number(row.get("Task Duration(us)"))
        if not math.isfinite(start):
            raise Invalid("non-finite value")
        if not math.isfinite(duration):
            raise Invalid("non-finite value")
        if duration <= 0:
            raise Invalid("non-positive duration")
        starts.append(start)
        durations.append((start, duration))
    if len(devices) != 1:
        raise Invalid("multiple devices")
    if len(streams) != 1:
        raise Invalid("mixed stream")
    if len(set(starts)) != len(starts):
        raise Invalid("duplicate or ambiguous start time")
    expected = BATCHES * repeats + 2
    if len(rows) != expected:
        raise Invalid("unexpected task count")
    durations.sort(key=lambda item: item[0])
    valid = [duration for _, duration in durations[1:-1]]
    return {
        "repeats": repeats,
        "task_count": len(rows),
        "valid_count": len(valid),
        "median_duration_us": statistics.median(valid),
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Offline parse of a single-stream km_op msprof op_summary CSV."
    )
    p.add_argument("summary", help="op_summary CSV file (kept local)")
    p.add_argument(
        "--repeats",
        type=int,
        required=True,
        help="timed launches per batch; the file must hold 7*repeats+2 tasks",
    )
    a = p.parse_args(argv)
    if a.repeats <= 0:
        p.error("--repeats must be positive")
    try:
        result = parse(a.summary, a.repeats)
    except Invalid as e:
        print(json.dumps({"error": str(e)}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
