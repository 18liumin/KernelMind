import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelmind.knowledge import select
from kernelmind.workflows.propose import propose


class Knowledge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "cards.json"
        example = Path(__file__).resolve().parents[1] / "examples/knowledge.json"
        self.path.write_bytes(example.read_bytes())
        self.cards = json.loads(self.path.read_text())
        self.args = dict(stage="codegen", soc="Ascend910B4", cann="8.5.0")

    def test_filter_and_limit(self):
        for key in self.args:
            args = dict(self.args)
            args[key] = "design" if key == "stage" else "unknown"
            self.assertFalse(select(self.path, "rmsnorm", **args)["cards"])
        self.assertFalse(select(self.path, "add", **self.args)["cards"])
        items = [dict(self.cards[0], id=str(i)) for i in range(5)]
        self.path.write_text(json.dumps(items))
        self.assertEqual(select(self.path, "rmsnorm", **self.args)["cards"], items[:3])

    def test_invalid(self):
        for raw in ['[{"id":"a","id":"b"}]', ' ' * 262145, json.dumps(self.cards * 2),
                    json.dumps([dict(self.cards[0], text="x" * 601)]),
                    json.dumps([dict(self.cards[0], source="https://user:key@example.org")])]:
            self.path.write_text(raw)
            with self.assertRaises(ValueError):
                select(self.path, "rmsnorm", **self.args)

    @patch("kernelmind.workflows.propose.ask")
    def test_miss_before_model(self, ask):
        for mode in (True, False):
            with self.assertRaises(ValueError):
                propose("add", self.path.parent, cards=self.path, codex=mode, **self.args)
        ask.assert_not_called()

    @patch("kernelmind.workflows.propose.ask", return_value='{"kernel.cpp":"// mock"}')
    def test_audit(self, ask):
        def run():
            return propose("rmsnorm", self.path.parent, cards=self.path, codex=True, **self.args)

        self.path.write_text(json.dumps(self.cards + [dict(
            self.cards[0], id="other", task="add", text="NONMATCH")]))
        folder = run()
        prompt = ask.call_args[0][0]
        self.assertIn(self.cards[0]["text"], prompt)
        self.assertNotIn("NONMATCH", prompt)
        record = json.loads((folder / "proposal.json").read_text())
        self.assertEqual(record["knowledge"]["cards"], self.cards)
        self.assertEqual(run(), folder)
        self.path.write_text(json.dumps(self.cards[:1]))
        self.assertNotEqual(run(), folder)
