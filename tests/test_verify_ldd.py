"""Synthetic tests for tools/verify_ldd.py.

Covers: accepted records against real run roots, library missing / not
found / duplicated, custom library names, bare library names, ".."
escape, cross-candidate and cross-run resolution, candidate binding to
a real file, symbolic-link redirects below the trusted root (explicit
root alias, cross-platform), reverse-alias rejection, root aliases,
malformed records, marker-leak regression on
stdout and stderr, empty-array rejection, and batch continuation with
sanitized output. No binary is executed and no shell is invoked by the
tool under test.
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


def record(candidate, run_root, ldd_text, library=None):
    result = {"candidate": candidate, "run_root": run_root, "ldd_text": ldd_text}
    if library is not None:
        result["library"] = library
    return result


def make_run(root, candidate):
    """Create <root>/<candidate>/build/lib/libkm_kernel.so; return its path."""
    lib = os.path.join(root, str(candidate), "build", "lib", "libkm_kernel.so")
    os.makedirs(os.path.dirname(lib), exist_ok=True)
    with open(lib, "w", encoding="utf-8") as handle:
        handle.write("x")
    return lib


def make_symlink(target, link):
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        raise unittest.SkipTest("symbolic links are not supported here")


class VerifyLdd(unittest.TestCase):
    def test_normal_accept(self):
        with tempfile.TemporaryDirectory() as root:
            lib = make_run(root, 2)
            result = vl.verify_record(record(2, root, ldd_line(lib)))
            self.assertEqual(result, {"candidate": 2,
                                      "library": "libkm_kernel.so",
                                      "verdict": "ok"})

    def test_root_alias_accept(self):
        """The trusted root itself may be an alias; both forms are accepted."""
        with tempfile.TemporaryDirectory() as tmp:
            real_root = os.path.join(tmp, "real_root")
            alias_root = os.path.join(tmp, "root_alias")
            os.makedirs(real_root)
            make_symlink(real_root, alias_root)
            lib = make_run(real_root, 1)
            alias_lib = os.path.join(alias_root, "1", "build", "lib",
                                     "libkm_kernel.so")
            for run_root, path in ((alias_root, alias_lib),
                                   (alias_root, lib),
                                   (real_root, lib)):
                result = vl.verify_record(record(1, run_root, ldd_line(path)))
                self.assertEqual(result["verdict"], "ok")

    def test_custom_library_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            make_run(root, 1)
            text = ldd_line("/abs/1/build/lib/libother.so", "libother.so")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, text))
            self.assertIn("missing", str(ctx.exception))

    def test_custom_library_field_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            lib = make_run(root, 1)
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, ldd_line(lib),
                                        library="libmarker.so"))
            self.assertIn("custom library", str(ctx.exception))

    def test_missing_library(self):
        with tempfile.TemporaryDirectory() as root:
            make_run(root, 1)
            text = "\tlibother.so => /abs/libother.so (0x1)"
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, text))
            self.assertIn("missing", str(ctx.exception))

    def test_not_found(self):
        with tempfile.TemporaryDirectory() as root:
            make_run(root, 1)
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root,
                                        "\tlibkm_kernel.so => not found"))
            self.assertIn("not found", str(ctx.exception))

    def test_not_found_mixed(self):
        with tempfile.TemporaryDirectory() as root:
            make_run(root, 1)
            text = ("\tlibother.so => /abs/libother.so (0x1)\n"
                    "\tlibkm_kernel.so => not found")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, text))
            self.assertIn("not found", str(ctx.exception))

    def test_duplicate_lines(self):
        with tempfile.TemporaryDirectory() as root:
            lib = make_run(root, 1)
            text = ldd_line(lib) + "\n" + ldd_line(lib)
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, text))
            self.assertIn("more than once", str(ctx.exception))

    def test_bare_library_name(self):
        with tempfile.TemporaryDirectory() as root:
            make_run(root, 1)
            text = "\tlibkm_kernel.so => libkm_kernel.so (0x1)"
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, text))
            self.assertIn("bare library name", str(ctx.exception))

    def test_dotdot_escape(self):
        with tempfile.TemporaryDirectory() as root:
            make_run(root, 1)
            make_run(root, 2)
            escape = os.path.join(root, "1", "..", "2", "build", "lib",
                                  "libkm_kernel.so")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, ldd_line(escape)))
            self.assertIn("outside the run root", str(ctx.exception))

    def test_cross_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            make_run(root, 1)
            lib2 = make_run(root, 2)
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, ldd_line(lib2)))
            self.assertIn("does not match", str(ctx.exception))

    def test_cross_run_same_suffix(self):
        """Same candidate number under a different run root is rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            root_a = os.path.join(tmp, "run_a")
            root_b = os.path.join(tmp, "run_b")
            os.makedirs(root_a)
            lib_b = make_run(root_b, 1)
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root_a, ldd_line(lib_b)))
            self.assertIn("does not match", str(ctx.exception))

    def test_binding_missing_file(self):
        """A same-suffix path that does not exist is not verified as ok."""
        with tempfile.TemporaryDirectory() as root:
            make_run(root, 1)
            ghost = os.path.join(root, "2", "build", "lib", "libkm_kernel.so")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(2, root, ldd_line(ghost)))
            self.assertIn("not accessible", str(ctx.exception))

    def test_binding_directory_instead_of_file(self):
        with tempfile.TemporaryDirectory() as root:
            fake = os.path.join(root, "1", "build", "lib", "libkm_kernel.so")
            os.makedirs(fake)
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, root, ldd_line(fake)))
            self.assertIn("not accessible", str(ctx.exception))

    def test_symlink_candidate_dir_redirected(self):
        """Reproduces on any platform: explicit root alias, candidate dir link."""
        with tempfile.TemporaryDirectory() as tmp:
            real_root = os.path.join(tmp, "real_root")
            alias_root = os.path.join(tmp, "root_alias")
            os.makedirs(real_root)
            make_symlink(real_root, alias_root)
            make_run(real_root, 2)
            make_symlink(os.path.join(real_root, "2"),
                         os.path.join(real_root, "1"))
            redirected = os.path.join(alias_root, "1", "build", "lib",
                                      "libkm_kernel.so")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, alias_root, ldd_line(redirected)))
            self.assertIn("symbolic link", str(ctx.exception))

    def test_symlink_file_redirected(self):
        """Reproduces on any platform: explicit root alias, library file link."""
        with tempfile.TemporaryDirectory() as tmp:
            real_root = os.path.join(tmp, "real_root")
            alias_root = os.path.join(tmp, "root_alias")
            os.makedirs(real_root)
            make_symlink(real_root, alias_root)
            lib2 = make_run(real_root, 2)
            lib1 = os.path.join(real_root, "1", "build", "lib",
                                "libkm_kernel.so")
            os.makedirs(os.path.dirname(lib1))
            make_symlink(lib2, lib1)
            redirected = os.path.join(alias_root, "1", "build", "lib",
                                      "libkm_kernel.so")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, alias_root, ldd_line(redirected)))
            self.assertIn("symbolic link", str(ctx.exception))

    def test_reverse_alias_rejected(self):
        """Reaching candidate 1's file through a link at candidate 2 is rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            real_root = os.path.join(tmp, "real_root")
            os.makedirs(real_root)
            make_run(real_root, 1)
            make_symlink(os.path.join(real_root, "1"),
                         os.path.join(real_root, "2"))
            redirected = os.path.join(real_root, "2", "build", "lib",
                                      "libkm_kernel.so")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, real_root, ldd_line(redirected)))
            self.assertIn("does not match", str(ctx.exception))

    def test_reverse_alias_via_root_alias_rejected(self):
        """Same reverse alias, reached through a root alias: still rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            real_root = os.path.join(tmp, "real_root")
            alias_root = os.path.join(tmp, "root_alias")
            os.makedirs(real_root)
            make_symlink(real_root, alias_root)
            make_run(real_root, 1)
            make_symlink(os.path.join(real_root, "1"),
                         os.path.join(real_root, "2"))
            redirected = os.path.join(alias_root, "2", "build", "lib",
                                      "libkm_kernel.so")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, alias_root, ldd_line(redirected)))
            self.assertIn("does not match", str(ctx.exception))

    def test_run_root_not_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = os.path.join(tmp, "plain_file")
            with open(plain, "w", encoding="utf-8") as handle:
                handle.write("x")
            with self.assertRaises(vl.Invalid) as ctx:
                vl.verify_record(record(1, plain, ldd_line(plain)))
            self.assertIn("run root", str(ctx.exception))

    def test_missing_fields(self):
        for drop in ("candidate", "run_root", "ldd_text"):
            with tempfile.TemporaryDirectory() as root:
                lib = make_run(root, 1)
                r = record(1, root, ldd_line(lib))
                del r[drop]
                with self.assertRaises(vl.Invalid):
                    vl.verify_record(r)

    def test_bad_types(self):
        with tempfile.TemporaryDirectory() as root:
            lib = make_run(root, 1)
            base = record(1, root, ldd_line(lib))
            for key, value in (("candidate", True), ("candidate", 0),
                               ("candidate", -3), ("candidate", "1"),
                               ("candidate", None), ("run_root", None),
                               ("run_root", ""), ("run_root", 7),
                               ("ldd_text", None), ("ldd_text", 5)):
                r = dict(base)
                r[key] = value
                with self.assertRaises(vl.Invalid):
                    vl.verify_record(r)

    def test_non_object_record(self):
        with self.assertRaises(vl.Invalid):
            vl.verify_record([1, 2, 3])


class CliBehaviour(unittest.TestCase):
    """CLI-level regressions: no marker leakage on stdout or stderr."""

    def run_main_captured(self, files):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = vl.main(files)
        return code, out.getvalue(), err.getvalue()

    def test_marker_leak_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "secret_marker_dir.json")
            payload = {"candidate": "PRIVATE_MARKER",
                       "library": "SECRET_MARKER",
                       "run_root": "/abs/private_root_marker",
                       "ldd_text": "\tSECRET_MARKER.so => /abs/p/SECRET_MARKER/build/lib/SECRET_MARKER.so (0x1)"}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            code, out, err = self.run_main_captured([path])
            self.assertEqual(code, 1)
            combined = out + err
            self.assertNotIn("PRIVATE_MARKER", combined)
            self.assertNotIn("SECRET_MARKER", combined)
            self.assertNotIn(tmp, combined)
            entry = json.loads(out.strip())
            self.assertIsNone(entry["candidate"])
            self.assertEqual(entry["library"], "libkm_kernel.so")
            self.assertEqual(entry["verdict"], "invalid")

    def test_empty_array_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump([], handle)
            code, out, err = self.run_main_captured([path])
            self.assertEqual(code, 1)
            entry = json.loads(out.strip())
            self.assertEqual(entry["verdict"], "invalid")
            self.assertIn("non-empty JSON array", entry["error"])
            self.assertNotIn(tmp, out + err)

    def test_batch_continuation_and_sanitized_output(self):
        allowed = {"candidate", "library", "verdict", "error", "input_index"}
        with tempfile.TemporaryDirectory() as tmp, \
                tempfile.TemporaryDirectory() as root_a, \
                tempfile.TemporaryDirectory() as root_b:
            lib1 = make_run(root_a, 1)
            lib3 = make_run(root_b, 3)
            good = os.path.join(tmp, "f_a.json")
            with open(good, "w", encoding="utf-8") as handle:
                json.dump(record(1, root_a, ldd_line(lib1)), handle)
            bad = os.path.join(tmp, "f_b.json")
            with open(bad, "w", encoding="utf-8") as handle:
                json.dump(record(2, root_b,
                                 "\tlibkm_kernel.so => not found"), handle)
            multi = os.path.join(tmp, "f_c.json")
            with open(multi, "w", encoding="utf-8") as handle:
                json.dump([record(3, root_b, ldd_line(lib3)),
                           record(4, root_b,
                                  "irrelevant text without the library")],
                          handle)
            code, out, err = self.run_main_captured([good, bad, multi])
            self.assertEqual(code, 1)
            combined = out + err
            for secret in (tmp, root_a, root_b):
                self.assertNotIn(secret, combined)
            payload = [json.loads(line) for line in out.strip().splitlines()]
            self.assertEqual(len(payload), 4)
            self.assertEqual([p["verdict"] for p in payload],
                             ["ok", "invalid", "ok", "invalid"])
            self.assertEqual([p["candidate"] for p in payload], [1, 2, 3, 4])
            self.assertEqual(payload[3]["input_index"], 4)
            for entry in payload:
                self.assertTrue(set(entry) <= allowed)
                self.assertEqual(entry["library"], "libkm_kernel.so")
                if entry["verdict"] == "invalid":
                    self.assertNotIn(tmp, entry.get("error", ""))

    def test_read_error_is_sanitized(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "secret_missing.json")
            code, out, err = self.run_main_captured([missing])
            self.assertEqual(code, 1)
            entry = json.loads(out.strip())
            self.assertEqual(entry["verdict"], "invalid")
            self.assertNotIn(tmp, out + err)


class ToolContract(unittest.TestCase):
    """The tool must not spawn processes: its module has no subprocess use."""

    def test_no_subprocess_in_tool(self):
        path = os.path.join(os.fsdecode(TOOLS), "verify_ldd.py")
        with open(path, "r", encoding="utf-8") as handle:
            source = handle.read()
        self.assertNotIn("subprocess", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("popen", source.lower())


if __name__ == "__main__":
    unittest.main()
