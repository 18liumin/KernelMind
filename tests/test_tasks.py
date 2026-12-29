import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kernelmind.inspect_kda import inspect
from kernelmind.tasks import discover


class Tasks(unittest.TestCase):
    def test_external(self):
        path = Path(__file__).resolve().parents[1] / "examples/custom-task"
        with self.assertRaises(ValueError):
            discover([path, path])
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "kernelmind",
                    "run",
                    "square",
                    "--budget",
                    "1",
                    "--output",
                    d,
                ],
                env=dict(os.environ, KM_TASKS_DIR=str(path)),
                check=True,
            )

    def test_metadata_only(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            (d / "task.toml").write_text('schema_version=1\nname="custom"\n[eval]\nentry="eval.py"')
            (d / "eval.py").write_text("raise AssertionError('must never be imported')")
            self.assertEqual(inspect(d)["evaluation"]["entry"], "eval.py")
