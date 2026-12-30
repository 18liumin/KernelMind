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
Task Start Time(us) and Task Duration(us); missing columns, a renamed
unit and duplicated required columns are rejected. Every data row must
match the header width and carry a non-empty value for every required
column. Unreadable, undecodable or malformed CSV input is rejected with
a fixed reason and never echoes the path or file content.

Every data row must be the target op; multiple devices and mixed
streams are rejected. Task Start Time(us) values must be finite, unique
and unambiguous after numeric coercion, Task Duration(us) values must be
finite and strictly positive. Rows are sorted numerically by start time
and the task count must equal 7*repeats+2: a warm-up launch and a final
input-rewrite launch bracket 7 batches of `repeats` timed launches, so
dropping the first and the last task leaves exactly 7*repeats valid
durations. The median is computed without an overflowing sum and must
be finite; otherwise a fixed overflow error is reported.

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


def _number(text):
    try:
        return float((text or "").strip())
    except ValueError:
        raise Invalid("invalid number")


def _median(sorted_values):
    """Overflow-safe median: never averages two large values directly."""
    n = len(sorted_values)
    if n % 2:
        return sorted_values[n // 2]
    lo = sorted_values[n // 2 - 1]
    hi = sorted_values[n // 2]
    return lo + (hi - lo) / 2.0


def parse(path, repeats):
    try:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                raise Invalid("empty csv")
            raw_rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error):
        raise Invalid("cannot read csv")
    stripped = {name for name in header if name}
    for column in REQUIRED_COLUMNS:
        if column in stripped:
            continue
        base = UNIT_COLUMNS.get(column)
        if base and any(name.startswith(base + "(") for name in stripped):
            raise Invalid("unit mismatch")
        raise Invalid("missing columns")
    if any(header.count(column) != 1 for column in REQUIRED_COLUMNS):
        raise Invalid("duplicate columns")
    if not raw_rows:
        raise Invalid("empty csv")
    width = len(header)
    rows = []
    for raw in raw_rows:
        if len(raw) != width:
            raise Invalid("row width mismatch")
        row = dict(zip(header, raw))
        if any(not (row.get(c) or "").strip() for c in REQUIRED_COLUMNS):
            raise Invalid("empty required field")
        rows.append(row)
    devices = set()
    streams = set()
    starts = []
    durations = []
    for row in rows:
        if row["Op Name"].strip() != OP_NAME or row["OP Type"].strip() != OP_TYPE:
            raise Invalid("unexpected op")
        if row["Task Type"].strip() != TASK_TYPE:
            raise Invalid("unexpected op")
        devices.add(row["Device_id"].strip())
        streams.add(row["Stream ID"].strip())
        start = _number(row["Task Start Time(us)"])
        duration = _number(row["Task Duration(us)"])
        if not math.isfinite(start) or not math.isfinite(duration):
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
    valid = sorted(duration for _, duration in durations[1:-1])
    median = _median(valid)
    if not math.isfinite(median):
        raise Invalid("median overflow")
    return {
        "repeats": repeats,
        "task_count": len(rows),
        "valid_count": len(valid),
        "median_duration_us": median,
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
