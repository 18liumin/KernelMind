#!/usr/bin/env python3
"""Offline re-verification of per-candidate shared-library ownership records.

Usage:
    python tools/verify_ldd.py RECORD.json [RECORD.json ...]

Each record file holds one JSON object (or a JSON array of such objects):

    {
        "candidate": 2,
        "library": "libkm_kernel.so",
        "ldd_text": "<raw ldd text previously captured for this candidate>",
        "expected": "<candidate-relative library path>"
    }

The tool never executes the binary under test, never invokes a shell and
never touches the online judging logic. It only re-reads the already
captured ldd text and checks that the library resolves to the expected
candidate-relative path. A record is rejected when the library is missing
from the text, reported as "not found", appears more than once, resolves to
a different candidate's library, or is reached through a symbolic link.

Output is one sanitized JSON line per record on stdout, in input order,
holding only the candidate number, the library name and a verdict. Errors
never echo paths, load addresses or environment values: fixed reason
strings are used instead. Any invalid record leaves the batch running; the
overall exit status is 1 if any record is invalid.

A verdict of ok certifies record and path consistency only. It does not
prove which library the process actually loads at runtime.
"""
import argparse
import json
import os
import sys

DEFAULT_LIBRARY = "libkm_kernel.so"


class Invalid(Exception):
    """A library-ownership record is missing, malformed or inconsistent."""


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _endswith(path_parts, suffix_parts):
    if len(suffix_parts) > len(path_parts):
        return False
    return list(path_parts[-len(suffix_parts):]) == list(suffix_parts)


def _split_path(path):
    return [part for part in str(path).replace("\\", "/").split("/") if part]


def resolved_library_path(line):
    """Extract the resolved path from one ldd line, without the address."""
    if "=>" in line:
        left, right = line.split("=>", 1)
        if left.strip():
            tokens = right.split()
            if not tokens:
                return None
            return tokens[0]
        return None
    tokens = line.split()
    if len(tokens) >= 2 and tokens[1].startswith("("):
        return tokens[0]
    return None


def verify_record(record):
    """Verify one ownership record and return a sanitized result dict."""
    if not isinstance(record, dict):
        raise Invalid("record must be a JSON object")
    for key in ("candidate", "ldd_text", "expected"):
        if key not in record:
            raise Invalid("record missing field: " + key)
    candidate = record["candidate"]
    if not _integer(candidate) or candidate <= 0:
        raise Invalid("candidate must be a positive integer")
    library = record.get("library", DEFAULT_LIBRARY)
    if not isinstance(library, str) or not library.strip():
        raise Invalid("library must be a non-empty string")
    ldd_text = record["ldd_text"]
    if not isinstance(ldd_text, str):
        raise Invalid("ldd text must be a string")
    expected = record["expected"]
    if not isinstance(expected, str) or not expected.strip():
        raise Invalid("expected path must be a non-empty string")

    matches = []
    for raw_line in ldd_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        head = line.split("=>", 1)[0].strip() if "=>" in line else ""
        if head == library:
            matches.append(line)
    if not matches:
        if "not found" in ldd_text:
            raise Invalid("library is reported as not found")
        raise Invalid("library is missing from the ldd text")
    if len(matches) > 1:
        raise Invalid("library appears more than once in the ldd text")
    line = matches[0]
    if "not found" in line:
        raise Invalid("library is reported as not found")
    path = resolved_library_path(line)
    if path is None:
        raise Invalid("ldd line has no resolved path")

    expected_parts = _split_path(expected)
    resolved_parts = _split_path(path)
    if not _endswith(resolved_parts, expected_parts):
        raise Invalid("resolved path does not match the expected candidate library")
    if expected_parts[-1] != library:
        raise Invalid("expected path does not name the library under review")

    if os.path.lexists(path):
        if os.path.realpath(path) != os.path.normpath(path):
            raise Invalid("library path is redirected by a symbolic link")
    return {
        "candidate": candidate,
        "library": library,
        "verdict": "ok",
    }


def _result_for(record, index):
    context = {}
    if isinstance(record, dict):
        context["candidate"] = record.get("candidate")
        context["library"] = record.get("library", DEFAULT_LIBRARY)
        if not isinstance(context["library"], str) or not context["library"]:
            context["library"] = ""
    try:
        result = verify_record(record)
    except Invalid as exc:
        result = dict(context)
        result["verdict"] = "invalid"
        result["error"] = str(exc)
        result["input_index"] = index
    except Exception as exc:  # unexpected malformed input, never echo details
        result = dict(context)
        result["verdict"] = "invalid"
        result["error"] = type(exc).__name__
        result["input_index"] = index
    for key in ("candidate", "library"):
        value = result.get(key)
        if not isinstance(value, (int, str)) or value is None:
            result[key] = "" if key == "library" else None
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline verification of per-candidate library ownership records"
    )
    parser.add_argument("files", nargs="+", help="record JSON files")
    args = parser.parse_args(argv)
    ok = True
    index = 0
    for path in args.files:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception as exc:
            index += 1
            print(json.dumps(
                {"candidate": None, "library": "", "verdict": "invalid",
                 "error": type(exc).__name__, "input_index": index},
                sort_keys=True))
            ok = False
            continue
        records = data if isinstance(data, list) else [data]
        if not isinstance(records, list):
            records = [records]
        for record in records:
            index += 1
            result = _result_for(record, index)
            if result.get("verdict") != "ok":
                ok = False
            print(json.dumps(result, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
