"""Offline pair-audit tests for tools/compare_proposals.py (Issue #35).

All fixtures are synthetic proposals written directly on disk (no model call, no
network, no compilation, no execution). Verifies: comparability conditions
(codex method, same task / public contract / baseline / parent / feedback /
model, at least one matching knowledge card on the enabled side), tamper and
malformed-input rejection (edited source, symlinks, duplicate keys, missing
fields, bad digests), sanitized output (no paths, no source, no card text),
the identical-source case, and the explicit refusal to claim verification of
knowledge digests without the original card library.
"""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import compare_proposals  # noqa: E402
from kernelmind.backends.ascend.codegen import generate  # noqa: E402
from kernelmind.tasks import REGISTRY  # noqa: E402
from kernelmind.judge.checks import contract  # noqa: E402

CODE_DISABLED = "// synthetic disabled source\nint a;\n"
CODE_ENABLED = "// synthetic enabled source\nint b;\n"
H64 = "a" * 64


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def card(cid="k.match", task="rmsnorm", stage="codegen", soc="Ascend910B4",
         cann="8.5.0", source=None):
    return dict(id=cid, task=task, stage=stage, soc=soc, cann=cann,
                source=source or ("https://example.com/" + cid),
                text="secret-card-text " + cid)


def knowledge_ctx(cards):
    return dict(sha256=H64, stage="codegen", soc="Ascend910B4", cann="8.5.0", cards=cards)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.disabled = self.write("dis", CODE_DISABLED)
        self.enabled = self.write("en", CODE_ENABLED, knowledge=knowledge_ctx([card()]))

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, code, *, task="rmsnorm", method="codex", model="test-model",
              feedback=None, knowledge=..., overrides=None, raw_meta=None):
        folder = self.root / name
        folder.mkdir(parents=True)
        baseline = generate(task, REGISTRY[task].baseline)
        meta = dict(attempt=1, task=task, contract=contract(task), method=method,
                    model=model, feedback=feedback, sha256=digest(code),
                    parent_sha256=digest(baseline), baseline_sha256=digest(baseline),
                    status="unreviewed")
        if knowledge is not ...:
            meta["knowledge"] = knowledge
        if overrides:
            meta.update(overrides)
        (folder / "kernel.cpp").write_text(code, encoding="utf-8")
        target = folder / "proposal.json"
        if raw_meta is not None:
            target.write_text(raw_meta, encoding="utf-8")
        else:
            target.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return folder

    def run_audit(self, disabled=None, enabled=None):
        argv = [str(disabled or self.disabled), str(enabled or self.enabled)]
        out = io.StringIO()
        with redirect_stdout(out):
            code = compare_proposals.main(argv)
        return code, json.loads(out.getvalue()), out.getvalue()


class Comparable(Base):
    def test_comparable_source_changed(self):
        code, out, raw = self.run_audit()
        self.assertEqual(code, 0)
        self.assertTrue(out["comparable"])
        self.assertTrue(out["source_changed"])
        self.assertEqual(out["card_ids"], ["k.match"])
        self.assertTrue(out["verified"]["source_digests"])
        self.assertTrue(out["reason"])
        self.assertIn("not verified", raw)
        # sanitized: no paths, no source text, no card text
        self.assertNotIn(str(self.tmp.name), raw)
        self.assertNotIn("synthetic", raw)
        self.assertNotIn("secret-card-text", raw)

    def test_identical_source_is_comparable_and_unchanged(self):
        same = self.write("same", CODE_DISABLED, knowledge=knowledge_ctx([card()]))
        code, out, _ = self.run_audit(enabled=same)
        self.assertEqual(code, 0)
        self.assertFalse(out["source_changed"])
        self.assertIn("not evidence of quality", json.dumps(out))

    def test_knowledge_digest_never_claimed_verified(self):
        code, out, _ = self.run_audit()
        self.assertEqual(out["knowledge_sha256"],
                         "self-reported, not verified: original card library not supplied")
        self.assertIn("knowledge_sha256", out["self_reported_only"])


class Conditions(Base):
    def assert_not(self, code, out, reason):
        self.assertEqual(code, 1)
        self.assertFalse(out["comparable"])
        self.assertEqual(out["reason"], reason)

    def test_task_differs(self):
        other = self.write("other-task", "// other task\nint c;\n", task="add",
                           knowledge=knowledge_ctx([card(task="add")]))
        code, out, _ = self.run_audit(enabled=other)
        self.assertEqual(code, 1)
        self.assertFalse(out["comparable"])
        self.assertIn("task", out["reason"])

    def test_method_not_codex(self):
        replay = self.write("replay", CODE_DISABLED, method="replay")
        code, out, _ = self.run_audit(disabled=replay)
        self.assertEqual(code, 1)
        self.assertFalse(out["comparable"])
        self.assertIn("codex", out["reason"])

    def test_model_missing(self):
        broken = self.write("nomodel", CODE_DISABLED, model=None)
        code, out, _ = self.run_audit(disabled=broken)
        self.assertEqual(out["reason"], "proposal model identifier missing")

    def test_model_differs(self):
        twin = self.write("twin", CODE_ENABLED, model="other-model",
                          knowledge=knowledge_ctx([card()]))
        code, out, _ = self.run_audit(enabled=twin)
        self.assert_not(code, out, "model identifiers differ")

    def test_feedback_differs(self):
        fb = self.write("fb", CODE_ENABLED, feedback="build",
                        knowledge=knowledge_ctx([card()]))
        code, out, _ = self.run_audit(enabled=fb)
        self.assert_not(code, out, "feedback differs")

    def test_contract_tampered(self):
        tampered = self.write("ct", CODE_ENABLED,
                              overrides={"contract": dict(task="rmsnorm", fake=1)},
                              knowledge=knowledge_ctx([card()]))
        code, out, _ = self.run_audit(enabled=tampered)
        self.assertEqual(code, 1)
        self.assertIn("public contract", out["reason"])

    def test_baseline_digest_wrong(self):
        bad = self.write("bl", CODE_ENABLED, overrides={"baseline_sha256": "0" * 64},
                         knowledge=knowledge_ctx([card()]))
        code, out, _ = self.run_audit(enabled=bad)
        self.assertIn("baseline", out["reason"])

    def test_parent_digest_differs(self):
        dep = self.write("dep", CODE_ENABLED, overrides={"parent_sha256": "b" * 64},
                         knowledge=knowledge_ctx([card()]))
        code, out, _ = self.run_audit(enabled=dep)
        self.assert_not(code, out, "parent source digests differ")

    def test_enabled_without_knowledge(self):
        plain = self.write("plain", CODE_ENABLED)
        code, out, _ = self.run_audit(enabled=plain)
        self.assert_not(code, out, "enabled proposal records no knowledge")

    def test_disabled_with_knowledge(self):
        loaded = self.write("loaded", CODE_DISABLED, knowledge=knowledge_ctx([card()]))
        code, out, _ = self.run_audit(disabled=loaded)
        self.assert_not(code, out, "first proposal must be knowledge-disabled")

    def test_no_matching_cards(self):
        empty = self.write("empty", CODE_ENABLED, knowledge=knowledge_ctx([]))
        code, out, _ = self.run_audit(enabled=empty)
        self.assertIn("no matching knowledge cards", out["reason"])

    def test_cards_do_not_match_task_or_stage(self):
        off = self.write("off", CODE_ENABLED,
                         knowledge=knowledge_ctx([card(cid="k.wrong", task="add")]))
        code, out, _ = self.run_audit(enabled=off)
        self.assertIn("no knowledge card matches", out["reason"])

    def test_card_soc_mismatch_not_counted(self):
        soc = self.write("soc", CODE_ENABLED,
                         knowledge=knowledge_ctx([card(cid="k.soc", soc="other")]))
        code, out, _ = self.run_audit(enabled=soc)
        self.assertIn("no knowledge card matches the task and environment", out["reason"])

    def test_card_cann_mismatch_not_counted(self):
        ver = self.write("ver", CODE_ENABLED,
                         knowledge=knowledge_ctx([card(cid="k.ver", cann="8.5.1")]))
        code, out, _ = self.run_audit(enabled=ver)
        self.assertIn("no knowledge card matches the task and environment", out["reason"])

    def test_only_environment_matching_cards_counted(self):
        mixed = self.write("mixed", CODE_ENABLED, knowledge=knowledge_ctx([
            card(cid="k.match"), card(cid="k.off", soc="other", task="add")]))
        code, out, _ = self.run_audit(enabled=mixed)
        self.assertEqual(code, 0)
        self.assertEqual(out["card_ids"], ["k.match"])

    def test_context_soc_empty_rejected(self):
        bad = self.write("soc-ctx", CODE_ENABLED,
                         knowledge=knowledge_ctx([card()]) | {"soc": ""})
        code, out, _ = self.run_audit(enabled=bad)
        self.assertIn("invalid knowledge environment", out["error"])

    def test_context_cann_non_string_rejected(self):
        bad = self.write("cann-ctx", CODE_ENABLED,
                         knowledge=knowledge_ctx([card()]) | {"cann": None})
        code, out, _ = self.run_audit(enabled=bad)
        self.assertIn("invalid knowledge environment", out["error"])


class MalformedInput(Base):
    def assert_err(self, code, out, fragment):
        self.assertEqual(code, 2)
        self.assertIn(fragment, out["error"])

    def test_source_tampered_after_write(self):
        (self.enabled / "kernel.cpp").write_text("// tampered\nint z;\n", encoding="utf-8")
        code, out, _ = self.run_audit()
        self.assertIn("digest mismatch", out["error"])

    def test_symlinked_kernel_refused(self):
        link = self.root / "linked"
        link.mkdir()
        os.symlink(self.enabled / "kernel.cpp", link / "kernel.cpp")
        (link / "proposal.json").write_text("{}", encoding="utf-8")
        code, out, _ = self.run_audit(enabled=link)
        self.assertIn("proposal files", out["error"])

    def test_duplicate_json_key(self):
        dup = self.write("dup", CODE_ENABLED, knowledge=knowledge_ctx([card()]))
        text = (dup / "proposal.json").read_text(encoding="utf-8")
        (dup / "proposal.json").write_text(text.replace('"task":',
                                                        '"task": "rmsnorm", "task":', 1),
                                           encoding="utf-8")
        code, out, _ = self.run_audit(enabled=dup)
        self.assertIn("duplicate proposal key", out["error"])

    def test_missing_field(self):
        text = json.loads((self.enabled / "proposal.json").read_text(encoding="utf-8"))
        del text["model"]
        hole = self.write("hole", CODE_ENABLED, raw_meta=json.dumps(text))
        code, out, _ = self.run_audit(enabled=hole)
        self.assertIn("missing proposal field", out["error"])

    def test_bad_knowledge_digest_rejected(self):
        bad = self.write("badkd", CODE_ENABLED,
                         knowledge=knowledge_ctx([card()]) | {"sha256": "zz"})
        code, out, _ = self.run_audit(enabled=bad)
        self.assertIn("digest", out["error"])

    def test_duplicate_card_id(self):
        tw = self.write("tw", CODE_ENABLED,
                        knowledge=knowledge_ctx([card(), card(cid="k.match")]))
        code, out, _ = self.run_audit(enabled=tw)
        self.assertIn("duplicate knowledge card id", out["error"])

    def test_nonexistent_directory(self):
        code, out, _ = self.run_audit(enabled=self.root / "missing")
        self.assertIn("proposal directory", out["error"])

    def test_crlf_rewrite_detected_as_tamper(self):
        raw = (self.enabled / "kernel.cpp").read_bytes()
        (self.enabled / "kernel.cpp").write_bytes(raw.replace(b"\n", b"\r\n"))
        code, out, _ = self.run_audit()
        self.assertIn("stored source digest mismatch", out["error"])

    def test_source_invalid_utf8_rejected(self):
        (self.enabled / "kernel.cpp").write_bytes(b"\xff\xfe invalid \x00\n")
        code, out, _ = self.run_audit()
        self.assertIn("not valid UTF-8", out["error"])

    def test_proposal_not_json(self):
        bad = self.write("brace", CODE_ENABLED, raw_meta="{",
                         knowledge=knowledge_ctx([card()]))
        code, out, _ = self.run_audit(enabled=bad)
        self.assertIn("not valid JSON", out["error"])

    def test_task_array_rejected(self):
        text = json.loads((self.enabled / "proposal.json").read_text(encoding="utf-8"))
        text["task"] = ["rmsnorm"]
        arr = self.write("arr", CODE_ENABLED, raw_meta=json.dumps(text))
        code, out, _ = self.run_audit(enabled=arr)
        self.assertIn("unknown task", out["error"])


class CLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_usage_error(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_proposals.py")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("usage", r.stdout)

    def test_cli_requires_two_dirs(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_proposals.py"),
                            "/nonexistent-a", "/nonexistent-b"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        payload = json.loads(r.stdout)
        self.assertFalse(payload["comparable"])

    def test_cli_bad_json_no_traceback_no_paths(self):
        a = self.root / "a"
        a.mkdir()
        (a / "kernel.cpp").write_text("int x;\n", encoding="utf-8")
        (a / "proposal.json").write_text("{", encoding="utf-8")
        b = self.root / "b"
        b.mkdir()
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_proposals.py"),
                            str(a), str(b)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertEqual(r.stderr, "")
        self.assertNotIn("Traceback", r.stdout + r.stderr)
        self.assertNotIn(str(self.tmp.name), r.stdout + r.stderr)
        payload = json.loads(r.stdout)
        self.assertFalse(payload["comparable"])
        self.assertIn("proposal", payload["error"])


if __name__ == "__main__":
    unittest.main()
