"""Synthetic tests for tools/import_cannbot.py.

All fixtures are self-written: no third-party skill text is embedded. The
tests build a tiny fake snapshot directory and mapping, then cover the
happy path plus every rejection branch (digest drift, line bounds, non
UTF-8, symlinks, path escapes, duplicate or malformed ids, unregistered
tasks, bad stages, source URL rules, text limits, card count limits,
output size limits, output inside the snapshot and malformed mappings).
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"
)
sys.path.insert(0, TOOLS)

import import_cannbot  # noqa: E402

SNAP_FILE = "ops/fake-skill/SKILL.md"
SNAP_TEXT = "line one\nsecond line\nthird\nfourth\n"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.snap = self.root / "snapshot"
        (self.snap / "ops" / "fake-skill").mkdir(parents=True)
        (self.snap / SNAP_FILE).write_text(SNAP_TEXT, encoding="utf-8")
        self.mapping = self.root / "mapping.json"
        self.output = self.root / "out" / "cards.json"
        self.output.parent.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def entry(self, **over):
        e = {"id": "fake.card.one", "task": "rmsnorm", "stage": "codegen",
             "source": "https://github.com/example/repo/blob/abc123/docs/x.md",
             "file": SNAP_FILE,
             "sha256": hashlib.sha256(SNAP_TEXT.encode()).hexdigest(),
             "start_line": 1, "end_line": 2}
        e.update(over)
        return e

    def write_mapping(self, entries):
        self.mapping.write_text(json.dumps(
            {"soc": "Ascend910B4", "cann": "8.5.0", "entries": entries}),
            encoding="utf-8")

    def run_ok(self, entries):
        self.write_mapping(entries)
        n = import_cannbot.import_cards(self.snap, self.mapping, self.output)
        cards = json.loads(self.output.read_text(encoding="utf-8"))
        return n, cards

    def run_reject(self, entries):
        self.write_mapping(entries)
        with self.assertRaises(import_cannbot.Reject) as cm:
            import_cannbot.import_cards(self.snap, self.mapping, self.output)
        return str(cm.exception)

    def run_reject_args(self, snapshot=None, mapping=None, output=None):
        with self.assertRaises(import_cannbot.Reject) as cm:
            import_cannbot.import_cards(
                snapshot or self.snap, mapping or self.mapping,
                output or self.output)
        return str(cm.exception)


class HappyPath(Base):
    def test_imports_cards_with_fixed_env(self):
        n, cards = self.run_ok([self.entry()])
        self.assertEqual(n, 1)
        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertEqual(set(card), {"id", "task", "stage", "soc", "cann", "source", "text"})
        self.assertEqual(card["id"], "fake.card.one")
        self.assertEqual(card["task"], "rmsnorm")
        self.assertEqual(card["stage"], "codegen")
        self.assertEqual(card["soc"], "Ascend910B4")
        self.assertEqual(card["cann"], "8.5.0")
        self.assertEqual(card["text"], "line one\nsecond line")
        raw = self.output.read_bytes()
        raw.decode("utf-8")  # UTF-8 output
        self.assertIn(b"\"text\"", raw)

    def test_multiple_entries_and_stages(self):
        n, cards = self.run_ok([
            self.entry(),
            self.entry(id="fake.card.two", stage="design", start_line=3, end_line=4),
            self.entry(id="fake.card.three", stage="optimize", source="https://example.org/x"),
        ])
        self.assertEqual(n, 3)
        self.assertEqual({c["stage"] for c in cards}, {"codegen", "design", "optimize"})
        self.assertEqual(cards[1]["text"], "third\nfourth")

    def test_empty_mapping_yields_empty_array(self):
        n, cards = self.run_ok([])
        self.assertEqual((n, cards), (0, []))


class MappingRejections(Base):
    def test_rejects_non_json_mapping(self):
        self.mapping.write_text("not json{", encoding="utf-8")
        self.assertEqual(self.run_reject_args(), "cannot read mapping json")

    def test_rejects_wrong_top_level_keys(self):
        self.mapping.write_text(json.dumps({"soc": "Ascend910B4", "cann": "8.5.0"}), encoding="utf-8")
        self.assertEqual(self.run_reject_args(), "mapping keys must be exactly soc, cann and entries")

    def test_rejects_env_mismatch(self):
        self.mapping.write_text(json.dumps({"soc": "Ascend910", "cann": "8.5.0", "entries": []}), encoding="utf-8")
        self.assertEqual(self.run_reject_args(), "mapping soc/cann must match Ascend910B4 / 8.5.0")

    def test_rejects_entry_extra_key(self):
        msg = self.run_reject([dict(self.entry(), extra=1)])
        self.assertIn("entry keys", msg)

    def test_rejects_duplicate_id(self):
        msg = self.run_reject([self.entry(), self.entry()])
        self.assertEqual(msg, "duplicate entry id")

    def test_rejects_bad_id_charset(self):
        for bad in ("with spaces", "x" * 65, "", "café", "a/b"):
            msg = self.run_reject([self.entry(id=bad)])
            self.assertIn("entry id", msg)

    def test_rejects_unregistered_task(self):
        msg = self.run_reject([self.entry(task="not-a-task")])
        self.assertEqual(msg, "entry task must be a registered task")

    def test_rejects_bad_stage(self):
        msg = self.run_reject([self.entry(stage="benchmark")])
        self.assertEqual(msg, "entry stage must be design, codegen or optimize")


class SourceRejections(Base):
    def test_rejects_non_https_source(self):
        msg = self.run_reject([self.entry(source="http://github.com/x")])
        self.assertIn("entry source", msg)

    def test_rejects_query_or_credentials(self):
        for bad in ("https://u:p@example.com/x", "https://example.com/x?token=1", "", "x" * 301):
            with self.subTest(bad=bad[:20]):
                msg = self.run_reject([self.entry(source=bad)])
                self.assertIn("entry source", msg)


class FileRejections(Base):
    def test_rejects_digest_drift(self):
        (self.snap / SNAP_FILE).write_text(SNAP_TEXT + "changed\n", encoding="utf-8")
        msg = self.run_reject([self.entry()])
        self.assertEqual(msg, "snapshot digest drift for entry")

    def test_rejects_bad_sha_format(self):
        msg = self.run_reject([self.entry(sha256="ZZ" + "0" * 62)])
        self.assertIn("sha256", msg)

    def test_rejects_line_bounds(self):
        for start, end in ((0, 2), (2, 1), (1, 99), (5, 6)):
            with self.subTest(start=start, end=end):
                msg = self.run_reject([self.entry(start_line=start, end_line=end)])
                self.assertEqual(msg, "entry line range out of bounds")

    def test_rejects_boolean_line_values(self):
        msg = self.run_reject([self.entry(start_line=True, end_line=2)])
        self.assertEqual(msg, "entry line range must use integers")

    def test_rejects_non_utf8_snapshot_file(self):
        p = self.snap / SNAP_FILE
        p.write_bytes(b"\xff\xfe not utf8\n")
        e = self.entry(sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        msg = self.run_reject([e])
        self.assertEqual(msg, "entry file must be UTF-8")

    def test_rejects_symlink_file(self):
        (self.snap / "ops" / "fake-skill" / "link.md").symlink_to(
            self.snap / SNAP_FILE)
        msg = self.run_reject([self.entry(file="ops/fake-skill/link.md",
                                          sha256="0" * 64)])
        self.assertEqual(msg, "entry file must be a regular snapshot file")

    def test_rejects_symlink_directory_component(self):
        (self.snap / "ops" / "alias").symlink_to(self.snap / "ops" / "fake-skill")
        e = self.entry(file="ops/alias/SKILL.md")
        self.assertEqual(self.run_reject([e]),
                         "entry path must traverse real snapshot directories")

    def test_rejects_escape_paths(self):
        outside = self.root / "outside.md"
        outside.write_text("secret\n", encoding="utf-8")
        (self.snap / "escape").symlink_to(self.root)
        for bad in ("/etc/passwd", "../outside.md", "escape/../outside.md"):
            with self.subTest(bad=bad):
                msg = self.run_reject([self.entry(file=bad, sha256="0" * 64)])
                self.assertIn("snapshot", msg)

    def test_rejects_empty_text(self):
        self.snap.joinpath("ops", "fake-skill", "empty.md").write_text("\n\n", encoding="utf-8")
        p = self.snap / "ops" / "fake-skill" / "empty.md"
        e = self.entry(file="ops/fake-skill/empty.md",
                       sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                       start_line=1, end_line=2)
        self.assertEqual(self.run_reject([e]), "entry text is empty")

    def test_rejects_text_over_limit(self):
        big = "x" * 601 + "\n"
        p = self.snap / "ops" / "fake-skill" / "big.md"
        p.write_text(big, encoding="utf-8")
        e = self.entry(id="big", file="ops/fake-skill/big.md",
                       sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                       start_line=1, end_line=1)
        self.assertEqual(self.run_reject([e]), "entry text exceeds 600 characters")


class LimitRejections(Base):
    def test_rejects_over_card_limit(self):
        entries = [self.entry(id="c%d" % i) for i in range(129)]
        msg = self.run_reject(entries)
        self.assertEqual(msg, "mapping must hold at most 128 entries")

    def test_rejects_oversize_output(self):
        big = "长" * 600 + "\n"
        p = self.snap / "ops" / "fake-skill" / "cjk.md"
        p.write_text(big, encoding="utf-8")
        e = {"id": "cjk", "task": "rmsnorm", "stage": "codegen",
             "source": "https://example.com/" + "s" * 230,
             "file": "ops/fake-skill/cjk.md",
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
             "start_line": 1, "end_line": 1}
        entries = [dict(e, id="cjk%d" % i) for i in range(128)]
        self.write_mapping(entries)
        with self.assertRaises(import_cannbot.Reject) as cm:
            import_cannbot.import_cards(self.snap, self.mapping, self.output)
        self.assertEqual(str(cm.exception),
                         "knowledge output exceeds %d bytes" % import_cannbot.MAX_BYTES)

    def test_rejects_output_inside_snapshot(self):
        self.write_mapping([self.entry()])
        out = self.snap / "cards.json"
        self.assertEqual(self.run_reject_args(output=out),
                         "output must stay outside the snapshot")

    def test_rejects_missing_snapshot(self):
        self.assertEqual(self.run_reject_args(snapshot=self.root / "nope"),
                         "expected a snapshot directory")


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = Path(TOOLS).parent

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_roundtrip_and_rejection(self):
        snap = self.root / "snapshot"
        snap.mkdir()
        (snap / "a.md").write_text("hello\nworld\n", encoding="utf-8")
        import hashlib
        mapping = self.root / "m.json"
        mapping.write_text(json.dumps({
            "soc": "Ascend910B4", "cann": "8.5.0",
            "entries": [{"id": "cli.ok", "task": "rmsnorm", "stage": "codegen",
                         "source": "https://example.com/s",
                         "file": "a.md",
                         "sha256": hashlib.sha256(b"hello\nworld\n").hexdigest(),
                         "start_line": 1, "end_line": 1}]}), encoding="utf-8")
        out = self.root / "out.json"
        r = subprocess.run([sys.executable, str(self.repo / "tools" / "import_cannbot.py"),
                            str(snap), str(mapping), str(out)],
                           capture_output=True, text=True, cwd=self.repo)
        self.assertEqual(r.returncode, 0, r.stderr)
        cards = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(cards[0]["text"], "hello")
        mapping.write_text("{", encoding="utf-8")
        r2 = subprocess.run([sys.executable, str(self.repo / "tools" / "import_cannbot.py"),
                             str(snap), str(mapping), str(out)],
                            capture_output=True, text=True, cwd=self.repo)
        self.assertEqual(r2.returncode, 1)
        self.assertIn("cannot read mapping json", r2.stderr)


if __name__ == "__main__":
    unittest.main()
