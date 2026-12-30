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
parent traversal and escapes are rejected), the recorded SHA-256 must
match the file bytes (digest drift is rejected), the reviewed line range
must lie inside the file, and the extracted text must decode as UTF-8 and
fit the 600 character card limit. Identifiers, tasks, stages and source
URLs are validated with the same rules as kernelmind knowledge selection.
The tool stamps the fixed SoC (Ascend910B4) and CANN version (8.5.0):
the mapping cannot override them.

Mappings are reviewed by hand before this tool runs; the output is still a
review artifact - the mainline decides whether any card is wired into
generation. Nothing here auto-imports into a run.

Exit status is 1 on any rejected input, with a fixed reason on stderr;
nothing is written to OUTPUT in that case.
"""
import argparse
import hashlib
import json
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


def _checked_relpath(snapshot: Path, rel: str) -> Path:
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
    if snapshot not in path.resolve().parents and path.resolve() != snapshot.resolve():
        raise Reject("entry path escapes the snapshot")
    return path


def _extract(path: Path, sha_expect: str, start: int, end: int) -> str:
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if not isinstance(sha_expect, str) or not re.fullmatch(r"[0-9a-f]{64}", sha_expect):
        raise Reject("entry sha256 must be a lowercase hex digest")
    if got != sha_expect:
        raise Reject("snapshot digest drift for entry")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Reject("entry file must be UTF-8")
    lines = text.split("\n")
    if not isinstance(start, int) or isinstance(start, bool) \
            or not isinstance(end, int) or isinstance(end, bool):
        raise Reject("entry line range must use integers")
    if start < 1 or end < start or end > len(lines):
        raise Reject("entry line range out of bounds")
    excerpt = "\n".join(lines[start - 1:end]).strip()
    if not excerpt:
        raise Reject("entry text is empty")
    if len(excerpt) > MAX_TEXT:
        raise Reject("entry text exceeds %d characters" % MAX_TEXT)
    return excerpt


def _check_source(source):
    if not isinstance(source, str) or not source or len(source) > MAX_SOURCE:
        raise Reject("entry source must be a short non-empty string")
    url = urlsplit(source)
    if url.scheme != "https" or not url.hostname or url.username is not None or url.query:
        raise Reject("entry source must be a public https link")


def _load_mapping(path: Path):
    if path.is_symlink() or not path.is_file():
        raise Reject("expected a regular mapping file")
    try:
        raw = path.read_bytes()
        mapping = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise Reject("cannot read mapping json")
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


def import_cards(snapshot: Path, mapping_path: Path, output: Path) -> int:
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise Reject("expected a snapshot directory")
    entries = _load_mapping(mapping_path)
    if not output.is_absolute():
        output = Path.cwd() / output
    if snapshot.resolve() in output.resolve().parents or output.resolve() == snapshot.resolve():
        raise Reject("output must stay outside the snapshot")
    cards = []
    for entry in entries:
        path = _checked_relpath(snapshot, entry["file"])
        text = _extract(path, entry["sha256"], entry["start_line"], entry["end_line"])
        cards.append({k: entry[k] if k in ("id", "task", "stage", "source") else
                      (SOC if k == "soc" else CANN if k == "cann" else text)
                      for k in FIELDS_OUT})
    payload = json.dumps(cards, ensure_ascii=False, indent=2).encode("utf-8")
    if len(payload) > MAX_BYTES:
        raise Reject("knowledge output exceeds %d bytes" % MAX_BYTES)
    output.write_bytes(payload + b"\n")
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
