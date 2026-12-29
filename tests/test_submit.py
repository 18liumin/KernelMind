import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class Submission(unittest.TestCase):
    def test_source_is_actually_evaluated(self):
        example = Path(__file__).resolve().parents[1] / "examples/source-add/kernel.cpp"
        with tempfile.TemporaryDirectory() as d:
            wrong = Path(d) / "wrong.cpp"
            wrong.write_text(example.read_text().replace("Add(v0,", "Sub(v0,"))
            p = subprocess.run(
                [sys.executable, "-m", "kernelmind", "submit", "add", str(wrong), "--output", d],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 1, p.stderr)
            data = json.loads(next(Path(d).glob("*/submission.json")).read_text())
            self.assertEqual([r["stage"] for r in data["trials"]], ["passed", "verify"])
