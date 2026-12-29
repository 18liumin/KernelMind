import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelmind.workflows import loop


class Search(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(task="add", agent="offline", backend="cpu", captures=[], env={})

    def state(self):
        return json.loads((self.root / "loop.json").read_text())

    async def test_resume_after_interrupt(self):
        calls = []

        async def fake(root, config, key, schedule):
            calls.append(key)
            if len(calls) == 2:
                raise RuntimeError("interrupted")
            return dict(id=key, schedule=schedule, stage="passed", score=2.0, accepted=True)

        with patch.object(loop, "evaluate", fake):
            with self.assertRaises(RuntimeError):
                await loop.run(self.root, self.config, 2, 2, False)
            self.assertEqual(self.state()["pending"], ["2"])
            await loop.run(self.root, self.config, 3, 1, True)
            self.assertEqual(calls[:3], ["1", "2", "2"])
            self.assertEqual(len(set(calls)), 3)
            self.assertEqual(self.state()["winner"], "1")
            with self.assertRaises(ValueError):
                await loop.run(self.root, dict(self.config, backend="ascend"), 4, 1, True)

    async def test_failure_is_not_winner(self):
        async def fake(root, config, key, schedule):
            if key == "1":
                return dict(id=key, schedule=schedule, stage="private")
            return dict(id=key, schedule=schedule, stage="passed", score=3, accepted=False)

        with patch.object(loop, "evaluate", fake):
            self.assertEqual(await loop.run(self.root, self.config, 99, 2, False), 0)
            self.assertIsNone(self.state()["winner"])
            self.assertEqual(len(self.state()["history"]), len(loop.candidates("add")))

    def test_agent_restricted_to_menu(self):
        with patch.object(loop, "ask", return_value="not a schedule"):
            self.assertIsNone(loop.choose("add", {"1": {}}, [], "codex"))

    def test_evidence(self):
        report = dict(
            self.config,
            contract=loop.contract("add"),
            source_sha256="hash",
            trials=[dict(stage="passed"), dict(stage="passed")],
            confirmation=dict(
                widths={
                    str(n): dict(median_ratio=n / 64, accepted=n != 64) for n in [64, 128, 256, 512]
                }
            ),
        )
        row = loop.summarize(report, "1", {}, self.config, "hash", 0)
        self.assertEqual(row["score"], 1)
        self.assertFalse(row["accepted"])
        with self.assertRaises(ValueError):
            loop.summarize(report, "1", {}, self.config, "wrong", 0)
        with self.assertRaises(RuntimeError):
            loop.summarize(report, "1", {}, self.config, "hash", 1)
