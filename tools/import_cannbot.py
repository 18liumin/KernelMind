#!/usr/bin/env python3
"""Local import of reviewed CANNBot skill notes into knowledge cards.

Usage:
    python tools/import_cannbot.py SNAPSHOT MAPPING OUTPUT

Reads a read-only local snapshot of the CANNBot skills repository and a
human-reviewed JSON mapping, then writes a UTF-8 JSON array of knowledge
cards in the schema consumed by kernelmind knowledge selection (see
docs/KNOWLEDGE.md and examples/knowledge.json).

The tool never touches the network and never executes upstream code: it
only reads plain files from the snapshot directory. Every entry must name
a relative regular file inside the snapshot (symlinks, absolute paths,
parent traversal and escapes are rejected; the snapshot root itself must
not be a symlink - after that check every comparison happens on resolved
paths so aliased ancestor directories are fine), the recorded SHA-256
must match the file bytes (digest drift is rejected), the reviewed line
range must lie inside the file, and the extracted text must decode as
UTF-8, contain no NUL and fit the 600 character card limit. Duplicate
JSON keys, wrong field types and unknown keys are rejected. Identifiers,
tasks, stages and source URLs follow the same rules as kernelmind
knowledge selection. The tool stamps the fixed SoC (Ascend910B4) and
CANN version (8.5.0): the mapping cannot override them.

The output is written as a new exclusive regular file (never over an
existing path, hard link, symlink or the mapping file), sized including
its trailing newline against the 256 KiB card-file limit.

Mappings are reviewed by hand before this tool runs; the output is still
a review artifact - the mainline decides whether any card is wired into
generation. Nothing here auto-imports into a run.

Exit status is 1 on any rejected input, with a fixed reason on stderr;
in that case OUTPUT is never created or modified.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent / "src"))

from kernelmind.tasks import REGISTRY  # noqa: E402

SOC = "Ascend910B4"
CANN = "8.5.0"
STAGES = ("design", "codegen", "optimize")
FIELDS_OUT = ("id", "task", "stage", "soc", "cann", "source", "text")
MAPPING_KEYS = {"soc", "cann", "entries"}
ENTRY_KEYS = {"id", "task", "stage", "source", "file", "sha256", "start_line", "end_line"}
MAX_CARDS = 128
MAX_TEXT = 600
MAX_SOURCE = 300
MAX_BYTES = 256 * 1024


class Reject(Exception):
    """A fixed, desensitized rejection reason."""


def _reject_dup_keys(pairs):
    """object_pairs_hook: reject duplicate keys at any JSON depth."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise Reject("mapping contains duplicate json keys")
        obj[key] = value
    return obj


def _checked_relpath(snapshot: Path, snap_resolved: Path, rel) -> Path:
    if not isinstance(rel, str) or not rel or "\\" in rel or "\0" in rel:
        raise Reject("entry file must be a relative posix path")
    pure = PurePosixPath(rel)
    if pure.is_absolute() or not pure.parts or any(p in ("..", ".") for p in pure.parts):
        raise Reject("entry file must stay inside the snapshot")
    if any(p == "" for p in pure.parts):
        raise Reject("entry file must not contain empty path segments")
    # every component inside the snapshot must be a real dir/file, no symlinks
    cur = snapshot
    for part in pure.parts[:-1]:
        cur = cur / part
        if cur.is_symlink() or not cur.is_dir():
            raise Reject("entry path must traverse real snapshot directories")
    path = cur / pure.parts[-1]
    if path.is_symlink() or not path.is_file():
        raise Reject("entry file must be a regular snapshot file")
    resolved = path.resolve()
    if snap_resolved != resolved and snap_resolved not in resolved.parents:
        raise Reject("entry path escapes the snapshot")
    return path


def _extract(path: Path, sha_expect, start, end) -> str:
    if not isinstance(sha_expect, str) or not re.fullmatch(r"[0-9a-f]{64}", sha_expect):
        raise Reject("entry sha256 must be a lowercase hex digest")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha_expect:
        raise Reject("snapshot digest drift for entry")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Reject("entry file must be UTF-8")
    if not isinstance(start, int) or isinstance(start, bool) \
            or not isinstance(end, int) or isinstance(end, bool):
        raise Reject("entry line range must use integers")
    lines = text.split("\n")
    if start < 1 or end < start or end > len(lines):
        raise Reject("entry line range out of bounds")
    excerpt = "\n".join(lines[start - 1:end]).strip()
    if not excerpt:
        raise Reject("entry text is empty")
    if "\0" in excerpt:
        raise Reject("entry text contains NUL")
    if len(excerpt) > MAX_TEXT:
        raise Reject("entry text exceeds %d characters" % MAX_TEXT)
    return excerpt


def _check_source(source):
    if not isinstance(source, str) or not source or "\0" in source or len(source) > MAX_SOURCE:
        raise Reject("entry source must be a short non-empty string")
    url = urlsplit(source)
    if url.scheme != "https" or not url.hostname or url.username is not None or url.query:
        raise Reject("entry source must be a public https link")


def _load_mapping(path: Path):
    if path.is_symlink() or not path.is_file():
        raise Reject("expected a regular mapping file")
    try:
        raw = path.read_bytes()
        mapping = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_dup_keys)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise Reject("cannot read mapping json")
    except Reject:
        raise
    if not isinstance(mapping, dict) or set(mapping) != MAPPING_KEYS:
        raise Reject("mapping keys must be exactly soc, cann and entries")
    if mapping["soc"] != SOC or mapping["cann"] != CANN:
        raise Reject("mapping soc/cann must match %s / %s" % (SOC, CANN))
    entries = mapping["entries"]
    if not isinstance(entries, list) or len(entries) > MAX_CARDS:
        raise Reject("mapping must hold at most %d entries" % MAX_CARDS)
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            raise Reject("entry keys must be exactly id, task, stage, source, file, sha256, start_line, end_line")
        if not isinstance(entry["id"], str) \
                or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", entry["id"]):
            raise Reject("entry id must be 1-64 ascii letters, digits, dot, underscore or hyphen")
        if entry["id"] in seen:
            raise Reject("duplicate entry id")
        seen.add(entry["id"])
        if entry["task"] not in REGISTRY:
            raise Reject("entry task must be a registered task")
        if entry["stage"] not in STAGES:
            raise Reject("entry stage must be design, codegen or optimize")
        _check_source(entry["source"])
    return entries


def _write_exclusive(output: Path, data: bytes):
    """Write all of data to a new exclusive file; on a short write loop
    until complete; on zero progress or a mid-write error remove the
    partially written file (it was created by this very call, so the
    unlink can never damage pre-existing data) and raise Reject."""
    try:
        fd = os.open(str(output), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise Reject("output must be a new exclusive path")
    except OSError:
        raise Reject("cannot create output")
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if not isinstance(written, int) or written <= 0:
                raise Reject("output write made no progress")
            view = view[written:]
    except Reject:
        _discard_new_file(output)
        raise
    except OSError:
        _discard_new_file(output)
        raise Reject("cannot write output")
    finally:
        os.close(fd)


def _discard_new_file(output: Path):
    try:
        os.unlink(str(output))
    except OSError:
        pass


def import_cards(snapshot: Path, mapping_path: Path, output: Path) -> int:
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise Reject("expected a snapshot directory")
    snap_resolved = snapshot.resolve()
    entries = _load_mapping(mapping_path)
    map_resolved = mapping_path.resolve()
    if not output.is_absolute():
        output = Path.cwd() / output
    if output.is_symlink():
        raise Reject("output must not be a symlink")
    out_resolved = output.resolve()
    if snap_resolved == out_resolved or snap_resolved in out_resolved.parents:
        raise Reject("output must stay outside the snapshot")
    if out_resolved == map_resolved:
        raise Reject("output must differ from the mapping")
    cards = []
    for entry in entries:
        path = _checked_relpath(snapshot, snap_resolved, entry["file"])
        text = _extract(path, entry["sha256"], entry["start_line"], entry["end_line"])
        cards.append({k: entry[k] if k in ("id", "task", "stage", "source") else
                      (SOC if k == "soc" else CANN if k == "cann" else text)
                      for k in FIELDS_OUT})
    data = json.dumps(cards, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    if len(data) > MAX_BYTES:
        raise Reject("knowledge output exceeds %d bytes" % MAX_BYTES)
    _write_exclusive(output, data)
    return len(cards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        n = import_cards(args.snapshot, args.mapping, args.output)
    except (Reject, OSError) as exc:
        print("import_cannbot: %s" % exc, file=sys.stderr)
        return 1
    print("imported %d cards" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
