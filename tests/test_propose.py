import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelmind.workflows.propose import digest, parse, propose


class Proposals(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "out"
        self.response = self.base / "response.json"
        self.response.write_text(json.dumps({"kernel.cpp": "// review only"}))

    def test_one_file_only(self):
        for text in [
            "{}",
            '{"../kernel.cpp":"a"}',
            '{"kernel.cpp":" "}',
            '{"kernel.cpp":"x","kernel.cpp":"y"}',
            '{"kernel.cpp":1}',
            '{"kernel.cpp":"x","run.sh":"y"}',
            "[]",
            "",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse(text)

    def test_replay_never_starts_process(self):
        with patch("subprocess.Popen", side_effect=AssertionError("unexpected execution")):
            first = propose("add", self.root)
            second = propose("add", self.root, parent=first / "kernel.cpp", response=self.response)
            self.assertEqual(second, propose("add", self.root, response=self.response))
            meta = json.loads((second / "proposal.json").read_text())
            self.assertEqual(meta["parent_sha256"], digest((first / "kernel.cpp").read_text()))
            self.assertEqual(meta["attempt"], 2)
            self.assertEqual(meta["status"], "unreviewed")
            with self.assertRaises(ValueError):
                propose("softmax", self.root)

    def test_codex_contract(self):
        with patch(
            "kernelmind.workflows.propose.ask", return_value=self.response.read_text()
        ) as ask:
            folder = propose("add", self.root, codex=True, feedback="build")
            self.assertIn('"feedback": "build"', ask.call_args[0][0])
            self.assertEqual((folder / "kernel.cpp").read_text(), "// review only\n")

    def test_symlinks_and_edits(self):
        link = self.base / "link"
        link.symlink_to(self.response)
        with self.assertRaises(ValueError):
            propose("add", self.root, response=link)
        first = propose("add", self.root)
        (first / "kernel.cpp").write_text("changed")
        with self.assertRaises(ValueError):
            propose("add", self.root)
        (self.root / "000000").symlink_to(self.base)
        with self.assertRaises(ValueError):
            propose("add", self.root)

    def test_interruption(self):
        with patch.object(Path, "rename", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                propose("add", self.root)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(propose("add", self.root).name, "000001")
