import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kernelmind.agents.plans import TASKS
from kernelmind.backends.ascend.codegen import generate
from kernelmind.evolution.selection import BASE, genes, select, space


class SearchTests(unittest.TestCase):
    def test_population(self):
        plan = TASKS["reducesum"][1]
        rows = []
        while True:
            batch = select("reducesum", plan, rows, 42, 2)
            if not batch:
                break
            for row in batch:
                for parent in row["parents"]:
                    self.assertLess(parent, row["id"])
                    self.assertIn("us", rows[parent - 1])
                if row["id"] != 5:
                    row["us"] = 1.0
                rows.append(row)
        self.assertEqual(genes(rows[0]), BASE)
        self.assertEqual(len(set(map(genes, rows))), len(rows))
        self.assertEqual(len(rows), len(list(space("reducesum", plan))))
        self.assertTrue({"mutation", "crossover", "rewrite"} <= {r["action"] for r in rows})

    def test_illegal_schedule(self):
        for opts in ({"blocks": 3}, {"blocks": True}, {"skip_y": True}, {"layout": "invalid"}):
            with self.assertRaises(ValueError):
                generate("add", TASKS["add"][1], **opts)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:

            def call(*args, expected=0):
                p = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "kernelmind",
                        "run",
                        "add",
                        "--output",
                        tmp,
                        "--repeats",
                        "2",
                        *args,
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p.returncode, expected, p.stderr)
                return Path(p.stdout.splitlines()[0])

            d = call("--budget", "1")
            call("--resume", str(d), "--budget", "2")
            report = json.loads((d / "state.json").read_text())
            self.assertEqual(len(report["rows"]), 2)
            for row in report["rows"]:
                self.assertEqual(len(row["samples"]), 7)
                self.assertEqual([x["shape"][0] for x in row["cases"]], [8] * 4 + [1, 3, 7, 5])
            self.assertIn("trial.json", (d / "index.html").read_text())
            replay = call("--replay", str(d / "best.json"))
            self.assertEqual(
                json.loads((replay / "best.json").read_text())["schedule"],
                json.loads((d / "best.json").read_text())["schedule"],
            )
            wrong = Path(tmp) / "wrong.json"
            wrong.write_text('[["sub","x","y"]]')
            failed = call("--plan", str(wrong), "--budget", "1", expected=1)
            self.assertFalse((failed / "best.json").exists())
