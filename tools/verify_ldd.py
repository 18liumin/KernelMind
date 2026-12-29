#!/usr/bin/env python3
"""Offline re-verification of per-candidate shared-library ownership records.

Usage:
    python tools/verify_ldd.py RECORD.json [RECORD.json ...]

Each record file holds one JSON object (or a JSON array of such objects):

    {
        "candidate": 2,
        "run_root": "<trusted per-run root directory>",
        "ldd_text": "<raw ldd text previously captured for this candidate>"
    }

The tool never executes the binary under test, never invokes a shell and
never touches the online judging logic. For every record it rebuilds the
expected library location from the caller-provided trusted run root as
<run_root>/<candidate>/build/lib/libkm_kernel.so, re-reads the already
captured ldd text and checks that the library resolves exactly there.

The recorded path is matched strictly by structure: its final four
segments must be exactly the candidate number followed by the fixed
suffix build/lib/libkm_kernel.so, and the remaining prefix must resolve
(with aliases allowed) to the trusted run root. Only the prefix is
alias-resolved; a reverse alias that reaches the right file through a
different candidate directory is rejected, because the candidate segment
must match literally and no component below the root may be a link.

A record is rejected when the library is missing from the text, reported
as "not found", appears more than once, resolves to a bare library name,
escapes the run root through `..` segments, refers to another run or
candidate, cannot be verified against an accessible regular file, or when
any component below the trusted root (candidate directory, build or lib
directories, or the library file itself) is redirected by a symbolic link.
The trusted root itself may be an alias: it is normalized with realpath
before the checks, and the recorded ldd path may use either form.

Only the fixed library name libkm_kernel.so is accepted; custom library
names are rejected.

Output is one sanitized JSON line per record on stdout: the validated
candidate number (or null), the fixed library name and a verdict. Error
messages are fixed reason strings: paths, markers, load addresses and
environment values from the input are never echoed, on stdout or stderr.
Any invalid record leaves the batch running; an empty record list fails;
the overall exit status is 1 if any record is invalid.

A verdict of ok certifies record and path consistency against an accessible
file. It does not prove which library the process actually loads at runtime.
"""
import argparse
import json
import os
import sys

LIBRARY = "libkm_kernel.so"
LIB_DIR = ("build", "lib")


class Invalid(Exception):
    """A library-ownership record is missing, malformed or inconsistent."""


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _split_path(path):
    return [part for part in str(path).replace("\\", "/").split("/") if part]


def resolved_library_path(line, library):
    """Extract the resolved path from one ldd line, without the address."""
    if "=>" not in line:
        return None
    left, right = line.split("=>", 1)
    if left.strip() != library:
        return None
    tokens = right.split()
    if not tokens:
        return None
    return tokens[0]


def verify_record(record):
    """Verify one ownership record and return a sanitized result dict."""
    if not isinstance(record, dict):
        raise Invalid("record must be a JSON object")
    for key in ("candidate", "run_root", "ldd_text"):
        if key not in record:
            raise Invalid("record missing field: " + key)
    candidate = record["candidate"]
    if not _integer(candidate) or candidate <= 0:
        raise Invalid("candidate must be a positive integer")
    if "library" in record and record["library"] != LIBRARY:
        raise Invalid("custom library names are rejected")
    run_root = record["run_root"]
    if not isinstance(run_root, str) or not run_root.strip():
        raise Invalid("run root must be a non-empty string")
    ldd_text = record["ldd_text"]
    if not isinstance(ldd_text, str):
        raise Invalid("ldd text must be a string")

    matches = [line.strip() for line in ldd_text.splitlines()
               if line.strip() and "=>" in line
               and line.split("=>", 1)[0].strip() == LIBRARY]
    if not matches:
        if "not found" in ldd_text:
            raise Invalid("library is reported as not found")
        raise Invalid("library is missing from the ldd text")
    if len(matches) > 1:
        raise Invalid("library appears more than once in the ldd text")
    line = matches[0]
    if "not found" in line:
        raise Invalid("library is reported as not found")
    if "ldd" in line.split() or "warning" in line.lower():
        raise Invalid("ldd text contains a diagnostic line")
    path = resolved_library_path(line, LIBRARY)
    if path is None:
        raise Invalid("ldd line has no resolved path")

    parts = _split_path(path)
    if len(parts) <= 1:
        raise Invalid("resolved path must not be a bare library name")
    if ".." in parts:
        raise Invalid("resolved path must not traverse outside the run root")

    root_norm = os.path.realpath(run_root)
    if not os.path.isdir(root_norm):
        raise Invalid("run root is not an accessible directory")

    suffix = [str(candidate), LIB_DIR[0], LIB_DIR[1], LIBRARY]
    # The last four segments must match the candidate number and the fixed
    # suffix literally; only the prefix before them is alias-resolved.
    if len(parts) < len(suffix) or parts[-len(suffix):] != suffix:
        raise Invalid("resolved path does not match the expected candidate library")
    prefix_parts = parts[:-len(suffix)]
    if str(path).startswith("/") or str(path).startswith("\\"):
        prefix = "/" + "/".join(prefix_parts) if prefix_parts else "/"
    else:
        prefix = "/".join(prefix_parts) if prefix_parts else os.curdir
    if os.path.normcase(os.path.realpath(prefix)) != os.path.normcase(root_norm):
        raise Invalid("resolved path does not match the expected candidate library")

    # No component below the trusted root may be redirected by a symlink;
    # the file must be an accessible regular file at the expected location.
    walk = root_norm
    for name in suffix:
        walk = os.path.join(walk, name)
        if os.path.islink(walk):
            raise Invalid("candidate path is redirected by a symbolic link")
    if not os.path.isfile(walk):
        raise Invalid("library file is not accessible")
    return {
        "candidate": candidate,
        "library": LIBRARY,
        "verdict": "ok",
    }


def _result_for(record, index):
    candidate = None
    if isinstance(record, dict):
        value = record.get("candidate")
        if _integer(value) and value > 0:
            candidate = value
    try:
        result = verify_record(record)
    except Invalid as exc:
        result = {"candidate": candidate, "library": LIBRARY,
                  "verdict": "invalid", "error": str(exc), "input_index": index}
    except Exception as exc:  # unexpected malformed input, never echo details
        result = {"candidate": candidate, "library": LIBRARY,
                  "verdict": "invalid", "error": type(exc).__name__,
                  "input_index": index}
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
                {"candidate": None, "library": LIBRARY, "verdict": "invalid",
                 "error": type(exc).__name__, "input_index": index},
                sort_keys=True))
            ok = False
            continue
        records = data if isinstance(data, list) else [data]
        if not isinstance(records, list) or not records:
            index += 1
            print(json.dumps(
                {"candidate": None, "library": LIBRARY, "verdict": "invalid",
                 "error": "records must be a non-empty JSON array",
                 "input_index": index},
                sort_keys=True))
            ok = False
            continue
        for record in records:
            index += 1
            result = _result_for(record, index)
            if result.get("verdict") != "ok":
                ok = False
            print(json.dumps(result, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
