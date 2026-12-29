"""Synthetic tests for tools/verify_ldd.py.

Covers: normal accepted record, missing library, not found, duplicate
lines, cross-candidate resolution, symbolic-link redirection, malformed
records, batch continuation and sanitized output. No binary is executed
and no shell is invoked by the tool under test.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

TOOLS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"
)
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import verify_ldd as vl  # noqa: E402


def ldd_line(path, library="libkm_kernel.so"):
    return "\t%s => %s (0x0000ffff00000000)" % (library, path)


def record(candidate, ldd_text, expected, library="libkm_kernel.so"):
    return {
        "candidate": candidate,
        "library": library,
        "ldd_text": ldd_text,
        "expected": expected,
    }


class VerifyLdd(unittest.TestCase):
    def test_normal_accept(self):
        r = record(2, ldd_line("/abs/run/search/2/build/lib/libkm_kernel.so"),
                   "run/search/2/build/lib/libkm_kernel.so")
        result = vl.verify_record(r)
        self.assertEqual(result, {"candidate": 2,
                                  "library": "libkm_kernel.so",
                                  "verdict": "ok"})

    def test_default_library(self):
        r = {"candidate": 3,
             "ldd_text": ldd_line("/abs/c/3/build/lib/libkm_kernel.so"),
             "expected": "c/3/build/lib/libkm_kernel.so"}
        result = vl.verify_record(r)
        self.assertEqual(result["library"], "libkm_kernel.so")
        self.assertEqual(result["verdict"], "ok")

    def test_missing_library(self):
        r = record(1, "\tlibother.so => /abs/libother.so (0x1)",
                   "run/search/1/build/lib/libkm_kernel.so")
        with self.assertRaises(vl.Invalid) as ctx:
            vl.verify_record(r)
        self.assertIn("missing", str(ctx.exception))

    def test_not_found(self):
        r = record(1, "\tlibkm_kernel.so => not found",
                   "run/search/1/build/lib/libkm_kernel.so")
        with self.assertRaises(vl.Invalid) as ctx:
            vl.verify_record(r)
        self.assertIn("not found", str(ctx.exception))

    def test_not_found_mixed(self):
        text = "\tlibother.so => /abs/libother.so (0x1)\n\tlibkm_kernel.so => not found"
        r = record(1, text, "run/search/1/build/lib/libkm_kernel.so")
        with self.assertRaises(vl.Invalid) as ctx:
            vl.verify_record(r)
        self.assertIn("not found", str(ctx.exception))

    def test_duplicate_lines(self):
        text = ldd_line("/abs/a/1/build/lib/libkm_kernel.so") + "\n" + \
               ldd_line("/abs/a/1/build/lib/libkm_kernel.so")
        r = record(1, text, "a/1/build/lib/libkm_kernel.so")
        with self.assertRaises(vl.Invalid) as ctx:
            vl.verify_record(r)
        self.assertIn("more than once", str(ctx.exception))

    def test_cross_candidate(self):
        r = record(1, ldd_line("/abs/a/2/build/lib/libkm_kernel.so"),
                   "a/1/build/lib/libkm_kernel.so")
        with self.assertRaises(vl.Invalid) as ctx:
            vl.verify_record(r)
        self.assertIn("does not match", str(ctx.exception))

    def test_symlink_redirection(self):
        with tempfile.TemporaryDirectory() as tmp:
            real = os.path.join(tmp, "2", "build", "lib", "libkm_kernel.so")
            os.makedirs(os.path.dirname(real))
            with open(real, "w", encoding="utf-8") as handle:
                handle.write("x")
            link = os.path.join(tmp, "1", "build", "lib", "libkm_kernel.so")
            os.makedirs(os.path.dirname(link))
            os.symlink(real, link)
            r = record(1, ldd_line(link), "1/build/lib/libkm_kernel.so")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(r)
            self.assertIn("symbolic link", str(ctx.exception))

    def test_symlink_free_file_accepts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "1", "build", "lib", "libkm_kernel.so")
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("x")
            r = record(1, ldd_line(path), "1/build/lib/libkm_kernel.so")
            result = vl.verify_record(r)
            self.assertEqual(result["verdict"], "ok")

    def test_missing_fields(self):
        for drop in ("candidate", "ldd_text", "expected"):
            r = record(1, ldd_line("/abs/a/1/build/lib/libkm_kernel.so"),
                       "a/1/build/lib/libkm_kernel.so")
            del r[drop]
            with self.assertRaises(vl.Invalid):
                vl.verify_record(r)

    def test_bad_types(self):
        base = record(1, ldd_line("/abs/a/1/build/lib/libkm_kernel.so"),
                      "a/1/build/lib/libkm_kernel.so")
        for key, value in (("candidate", True), ("candidate", 0),
                           ("candidate", "1"), ("ldd_text", None),
                           ("expected", None), ("library", "")):
            r = dict(base)
            r[key] = value
            with self.assertRaises(vl.Invalid):
                vl.verify_record(r)

    def test_non_object_record(self):
        with self.assertRaises(vl.Invalid):
            vl.verify_record([1, 2, 3])

    def test_batch_and_sanitized_output(self):
        allowed = {"candidate", "library", "verdict", "error", "input_index"}
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, "secret_good_dir.json")
            with open(good, "w", encoding="utf-8") as handle:
                json.dump(record(1, ldd_line("/abs/s/1/build/lib/libkm_kernel.so"),
                                 "s/1/build/lib/libkm_kernel.so"), handle)
            bad = os.path.join(tmp, "secret_bad_dir.json")
            with open(bad, "w", encoding="utf-8") as handle:
                json.dump(record(2, "\tlibkm_kernel.so => not found",
                                 "s/2/build/lib/libkm_kernel.so"), handle)
            multi = os.path.join(tmp, "secret_multi_dir.json")
            with open(multi, "w", encoding="utf-8") as handle:
                json.dump([
                    record(3, ldd_line("/abs/s/3/build/lib/libkm_kernel.so"),
                           "s/3/build/lib/libkm_kernel.so"),
                    record(4, "irrelevant text without the library",
                           "s/4/build/lib/libkm_kernel.so"),
                ], handle)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = vl.main([good, bad, multi])
            self.assertEqual(code, 1)
            text = out.getvalue()
            self.assertNotIn(tmp, text)
            for path in (good, bad, multi):
                self.assertNotIn(path, text)
            payload = [json.loads(line) for line in text.strip().splitlines()]
            self.assertEqual(len(payload), 4)
            self.assertEqual([p["verdict"] for p in payload],
                             ["ok", "invalid", "ok", "invalid"])
            self.assertEqual(payload[2]["candidate"], 3)
            self.assertEqual(payload[3]["input_index"], 4)
            for entry in payload:
                self.assertTrue(set(entry) <= allowed)
                if entry["verdict"] == "invalid":
                    error = entry.get("error", "")
                    self.assertNotIn(tmp, error)
                    self.assertNotIn("/abs", error)

    def test_read_error_is_sanitized(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "secret_missing.json")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = vl.main([missing])
            self.assertEqual(code, 1)
            payload = json.loads(out.getvalue().strip())
            self.assertEqual(payload["verdict"], "invalid")
            self.assertNotIn(tmp, out.getvalue())


class ToolContract(unittest.TestCase):
    """The tool must not spawn processes: its module has no subprocess use."""

    def test_no_subprocess_in_tool(self):
        source_dir = os.fsdecode(TOOLS)
        path = os.path.join(source_dir, "verify_ldd.py")
        with open(path, "r", encoding="utf-8") as handle:
            source = handle.read()
        self.assertNotIn("subprocess", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("popen", source.lower().replace("popen(", "popen("))


if __name__ == "__main__":
    unittest.main()
