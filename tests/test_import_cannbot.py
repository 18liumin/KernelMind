"""Synthetic tests for tools/import_cannbot.py.

All fixtures are self-written: no third-party skill text is embedded. The
tests build a tiny fake snapshot directory and mapping, then cover the
happy path plus every rejection branch (digest drift, line bounds, non
UTF-8, symlinks, path escapes, aliased snapshot ancestors, duplicate or
malformed ids, unregistered tasks, bad stages, source URL rules, text
limits incl. NUL, card count limits, output size limits incl. trailing
newline, duplicate JSON keys, wrong field types, output overwrite via
hard links / the mapping file / symlinks / pre-existing paths, output
inside the snapshot, malformed mappings) and an integration regression
that feeds a valid conversion through kernelmind knowledge selection.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = str(ROOT / "tools")
sys.path.insert(0, TOOLS)
sys.path.insert(0, str(ROOT / "src"))

import import_cannbot  # noqa: E402
from kernelmind import knowledge  # noqa: E402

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
        self.write_raw_mapping(json.dumps(
            {"soc": "Ascend910B4", "cann": "8.5.0", "entries": entries}))

    def write_raw_mapping(self, text):
        self.mapping.write_text(text, encoding="utf-8")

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

    def run_reject_args(self, snapshot=None, mapping=None, output=None, prepare=True):
        if prepare:
            self.write_mapping([self.entry()])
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
        self.output.read_bytes().decode("utf-8")  # UTF-8 output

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

    def test_aliased_snapshot_ancestor_passes(self):
        # macOS-style temporary directory alias: the snapshot itself is a
        # real directory, only an ancestor path component is aliased, and
        # the entry is a plain relative file next to nothing special.
        real_parent = self.root / "real"
        (real_parent / "snapshot").mkdir(parents=True)
        (real_parent / "snapshot" / "note").write_text("plain note\n", encoding="utf-8")
        alias = self.root / "alias"
        alias.symlink_to(real_parent)
        snap_arg = alias / "snapshot"
        e = {"id": "alias.ok", "task": "rmsnorm", "stage": "codegen",
             "source": "https://example.com/s", "file": "note",
             "sha256": hashlib.sha256(b"plain note\n").hexdigest(),
             "start_line": 1, "end_line": 1}
        self.write_mapping([e])
        out = self.root / "out" / "alias.json"
        n = import_cannbot.import_cards(snap_arg, self.mapping, out)
        self.assertEqual(n, 1)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))[0]["text"],
                         "plain note")


class MappingRejections(Base):
    def test_rejects_non_json_mapping(self):
        self.write_raw_mapping("not json{")
        self.assertEqual(self.run_reject_args(prepare=False),
                         "cannot read mapping json")

    def test_rejects_duplicate_json_keys(self):
        self.write_raw_mapping(
            '{"soc":"Ascend910B4","soc":"Ascend910B4","cann":"8.5.0","entries":[]}')
        self.assertEqual(self.run_reject_args(prepare=False),
                         "mapping contains duplicate json keys")

    def test_rejects_duplicate_keys_inside_entry(self):
        self.write_raw_mapping(json.dumps(
            {"soc": "Ascend910B4", "cann": "8.5.0",
             "entries": [dict(self.entry(), id="a", id2=None)]}).replace('"id2": null', '"id": "b"'))
        self.assertEqual(self.run_reject_args(prepare=False),
                         "mapping contains duplicate json keys")

    def test_rejects_wrong_top_level_keys(self):
        self.write_raw_mapping(json.dumps({"soc": "Ascend910B4", "cann": "8.5.0"}))
        self.assertEqual(self.run_reject_args(prepare=False),
                         "mapping keys must be exactly soc, cann and entries")

    def test_rejects_env_mismatch(self):
        self.write_raw_mapping(json.dumps({"soc": "Ascend910", "cann": "8.5.0", "entries": []}))
        self.assertEqual(self.run_reject_args(prepare=False),
                         "mapping soc/cann must match Ascend910B4 / 8.5.0")

    def test_rejects_entry_extra_key(self):
        msg = self.run_reject([dict(self.entry(), extra=1)])
        self.assertIn("entry keys", msg)

    def test_rejects_duplicate_id(self):
        msg = self.run_reject([self.entry(), self.entry()])
        self.assertEqual(msg, "duplicate entry id")

    def test_rejects_bad_id_type_or_charset(self):
        for bad in (None, 7, "with spaces", "x" * 65, "", "café", "a/b"):
            with self.subTest(bad=bad):
                msg = self.run_reject([self.entry(id=bad)])
                self.assertIn("entry id", msg)

    def test_rejects_unregistered_or_mistyped_task(self):
        for bad in ("not-a-task", None, 3):
            with self.subTest(bad=bad):
                msg = self.run_reject([self.entry(task=bad)])
                self.assertEqual(msg, "entry task must be a registered task")

    def test_rejects_bad_stage(self):
        for bad in ("benchmark", None, 2):
            with self.subTest(bad=bad):
                msg = self.run_reject([self.entry(stage=bad)])
                self.assertEqual(msg, "entry stage must be design, codegen or optimize")

    def test_rejects_mistyped_file_field(self):
        msg = self.run_reject([self.entry(file=None)])
        self.assertEqual(msg, "entry file must be a relative posix path")


class SourceRejections(Base):
    def test_rejects_non_https_source(self):
        msg = self.run_reject([self.entry(source="http://github.com/x")])
        self.assertEqual(msg, "entry source must be a public https link")

    def test_rejects_query_or_credentials(self):
        for bad in ("https://u:p@example.com/x", "https://example.com/x?token=1",
                    "", "x" * 301, None):
            with self.subTest(bad=str(bad)[:20]):
                msg = self.run_reject([self.entry(source=bad)])
                self.assertIn("entry source", msg)


class FileRejections(Base):
    def test_rejects_digest_drift(self):
        (self.snap / SNAP_FILE).write_text(SNAP_TEXT + "changed\n", encoding="utf-8")
        msg = self.run_reject([self.entry()])
        self.assertEqual(msg, "snapshot digest drift for entry")

    def test_rejects_bad_sha_format_or_type(self):
        for bad in ("ZZ" + "0" * 62, None, 123):
            with self.subTest(bad=str(bad)[:6]):
                msg = self.run_reject([self.entry(sha256=bad)])
                self.assertEqual(msg, "entry sha256 must be a lowercase hex digest")

    def test_rejects_line_bounds(self):
        for start, end in ((0, 2), (2, 1), (1, 99), (5, 6)):
            with self.subTest(start=start, end=end):
                msg = self.run_reject([self.entry(start_line=start, end_line=end)])
                self.assertEqual(msg, "entry line range out of bounds")

    def test_rejects_non_integer_line_values(self):
        for start, end in ((True, 2), (1.0, 2), ("1", 2), (None, 2)):
            with self.subTest(start=start):
                msg = self.run_reject([self.entry(start_line=start, end_line=end)])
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
        e = self.entry(file="ops/fake-skill/link.md")
        self.assertEqual(self.run_reject([e]),
                         "entry file must be a regular snapshot file")

    def test_rejects_symlink_directory_component(self):
        (self.snap / "ops" / "alias").symlink_to(self.snap / "ops" / "fake-skill")
        e = self.entry(file="ops/alias/SKILL.md")
        self.assertEqual(self.run_reject([e]),
                         "entry path must traverse real snapshot directories")

    def test_rejects_escape_paths(self):
        (self.snap / "escape").symlink_to(self.root)
        for bad in ("/etc/passwd", "../outside.md", "escape/../outside.md"):
            with self.subTest(bad=bad):
                msg = self.run_reject([self.entry(file=bad, sha256="0" * 64)])
                self.assertIn("snapshot", msg)

    def test_rejects_snapshot_root_symlink(self):
        real = self.root / "real-snap"
        real.mkdir()
        linked = self.root / "linked-snap"
        linked.symlink_to(real)
        msg = self.run_reject_args(snapshot=linked)
        self.assertEqual(msg, "expected a snapshot directory")

    def test_rejects_empty_text(self):
        p = self.snap / "ops" / "fake-skill" / "empty.md"
        p.write_text("\n\n", encoding="utf-8")
        e = self.entry(id="e", file="ops/fake-skill/empty.md",
                       sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                       start_line=1, end_line=2)
        self.assertEqual(self.run_reject([e]), "entry text is empty")

    def test_rejects_nul_in_excerpt(self):
        p = self.snap / "ops" / "fake-skill" / "nul.md"
        p.write_text("has\x00nul\n", encoding="utf-8")
        e = self.entry(id="n", file="ops/fake-skill/nul.md",
                       sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                       start_line=1, end_line=1)
        self.assertEqual(self.run_reject([e]), "entry text contains NUL")

    def test_rejects_text_over_limit(self):
        p = self.snap / "ops" / "fake-skill" / "big.md"
        p.write_text("x" * 601 + "\n", encoding="utf-8")
        e = self.entry(id="big", file="ops/fake-skill/big.md",
                       sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                       start_line=1, end_line=1)
        self.assertEqual(self.run_reject([e]), "entry text exceeds 600 characters")


class OutputRejections(Base):
    def test_rejects_existing_output_and_keeps_it(self):
        self.output.write_text("keep me\n", encoding="utf-8")
        msg = self.run_reject_args(output=self.output)
        self.assertEqual(msg, "output must be a new exclusive path")
        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep me\n")

    def test_rejects_output_hardlinked_to_snapshot_file(self):
        out = self.root / "out" / "hard.json"
        os.link(self.snap / SNAP_FILE, out)
        msg = self.run_reject_args(output=out)
        self.assertEqual(msg, "output must be a new exclusive path")
        self.assertEqual((self.snap / SNAP_FILE).read_text(encoding="utf-8"),
                         SNAP_TEXT)  # snapshot content untouched

    def test_rejects_output_hardlinked_to_mapping(self):
        self.write_mapping([self.entry()])
        out = self.root / "out" / "hard-map.json"
        os.link(self.mapping, out)
        msg = self.run_reject_args(output=out)
        self.assertEqual(msg, "output must be a new exclusive path")
        self.assertIn("fake.card.one", self.mapping.read_text(encoding="utf-8"))

    def test_rejects_output_equal_to_mapping(self):
        msg = self.run_reject_args(output=self.mapping)
        self.assertEqual(msg, "output must differ from the mapping")
        self.assertIn("fake.card.one", self.mapping.read_text(encoding="utf-8"))

    def test_rejects_output_symlink(self):
        target = self.root / "out" / "target.json"
        target.write_text("t\n", encoding="utf-8")
        link = self.root / "out" / "link.json"
        link.symlink_to(target)
        msg = self.run_reject_args(output=link)
        self.assertEqual(msg, "output must not be a symlink")
        self.assertEqual(target.read_text(encoding="utf-8"), "t\n")

    def test_oversize_output_leaves_no_file(self):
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
        out = self.root / "out" / "big.json"
        with self.assertRaises(import_cannbot.Reject) as cm:
            import_cannbot.import_cards(self.snap, self.mapping, out)
        self.assertEqual(str(cm.exception),
                         "knowledge output exceeds %d bytes" % import_cannbot.MAX_BYTES)
        self.assertFalse(out.exists())

    def test_rejects_output_inside_snapshot(self):
        out = self.snap / "cards.json"
        self.assertEqual(self.run_reject_args(output=out),
                         "output must stay outside the snapshot")

    def test_short_write_completes_file(self):
        # mainline's reproduction: os.write returns after one byte; the
        # converter must loop until the whole payload is on disk.
        import unittest.mock as mock
        original = os.write

        def short_write(fd, data):
            return original(fd, bytes(data[:1]))

        self.write_mapping([self.entry()])
        with mock.patch("os.write", side_effect=short_write):
            n = import_cannbot.import_cards(self.snap, self.mapping, self.output)
        self.assertEqual(n, 1)
        cards = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["text"], "line one\nsecond line")

    def test_zero_progress_write_fails_and_cleans_up(self):
        import unittest.mock as mock
        self.write_mapping([self.entry()])
        with mock.patch("os.write", return_value=0):
            with self.assertRaises(import_cannbot.Reject) as cm:
                import_cannbot.import_cards(self.snap, self.mapping, self.output)
        self.assertEqual(str(cm.exception), "output write made no progress")
        self.assertFalse(self.output.exists())

    def test_mid_write_failure_fails_and_cleans_up(self):
        import unittest.mock as mock
        original = os.write
        calls = {"n": 0}

        def flaky(fd, data):
            calls["n"] += 1
            if calls["n"] == 1:
                return original(fd, bytes(data[:1]))
            raise OSError("device gone")

        self.write_mapping([self.entry()])
        with mock.patch("os.write", side_effect=flaky):
            with self.assertRaises(import_cannbot.Reject) as cm:
                import_cannbot.import_cards(self.snap, self.mapping, self.output)
        self.assertEqual(str(cm.exception), "cannot write output")
        self.assertFalse(self.output.exists())


class LimitRejections(Base):
    def test_rejects_over_card_limit(self):
        entries = [self.entry(id="c%d" % i) for i in range(129)]
        self.assertEqual(self.run_reject(entries),
                         "mapping must hold at most 128 entries")

    def test_rejects_missing_snapshot(self):
        self.assertEqual(self.run_reject_args(snapshot=self.root / "nope"),
                         "expected a snapshot directory")


class KnowledgeIntegration(Base):
    """Feed a valid conversion through kernelmind knowledge selection."""

    def test_select_hits_and_misses(self):
        _, cards = self.run_ok([
            self.entry(source="https://example.com/a"),
            self.entry(id="fake.card.two", start_line=3, end_line=3,
                       source="https://example.com/b"),
        ])
        self.assertEqual(len(cards), 2)
        hit = knowledge.select(self.output, "rmsnorm", "codegen",
                               "Ascend910B4", "8.5.0")
        self.assertEqual(len(hit["cards"]), 2)
        self.assertEqual({c["id"] for c in hit["cards"]},
                         {"fake.card.one", "fake.card.two"})
        self.assertEqual(hit["stage"], "codegen")
        miss = knowledge.select(self.output, "rmsnorm", "codegen",
                                "Ascend910B4", "8.5.1")
        self.assertEqual(miss["cards"], [])

    def test_select_stage_miss(self):
        self.run_ok([self.entry()])
        staged = knowledge.select(self.output, "rmsnorm", "optimize",
                                  "Ascend910B4", "8.5.0")
        self.assertEqual(staged["cards"], [])


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_roundtrip_and_rejection(self):
        snap = self.root / "snapshot"
        snap.mkdir()
        (snap / "a.md").write_text("hello\nworld\n", encoding="utf-8")
        mapping = self.root / "m.json"
        mapping.write_text(json.dumps({
            "soc": "Ascend910B4", "cann": "8.5.0",
            "entries": [{"id": "cli.ok", "task": "rmsnorm", "stage": "codegen",
                         "source": "https://example.com/s",
                         "file": "a.md",
                         "sha256": hashlib.sha256(b"hello\nworld\n").hexdigest(),
                         "start_line": 1, "end_line": 1}]}), encoding="utf-8")
        out = self.root / "out.json"
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "import_cannbot.py"),
                            str(snap), str(mapping), str(out)],
                           capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(r.returncode, 0, r.stderr)
        cards = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(cards[0]["text"], "hello")
        # rerun must refuse to overwrite the now-existing output
        r1 = subprocess.run([sys.executable, str(ROOT / "tools" / "import_cannbot.py"),
                             str(snap), str(mapping), str(out)],
                            capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(r1.returncode, 1)
        self.assertIn("output must be a new exclusive path", r1.stderr)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))[0]["text"], "hello")


if __name__ == "__main__":
    unittest.main()
