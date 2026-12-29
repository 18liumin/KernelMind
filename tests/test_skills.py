import unittest

from kernelmind.agents.plans import TASKS
from kernelmind.evolution.selection import BASE, FIELDS
from kernelmind.evolution.skills import accepted, compatible, mine, preferred


class Skills(unittest.TestCase):
    def setUp(self):
        cfg = dict(zip(FIELDS, BASE))
        self.rows = [
            dict(id=1, schedule=cfg, stage="passed", us=5),
            dict(id=2, schedule=dict(cfg, reduction="plain"), stage="verify", error="expected 0"),
        ]
        self.state = dict(task="reducesum", backend="cpu", rows=self.rows)

    def test_pair(self):
        rule = mine(self.state)[0]
        self.assertTrue(compatible(rule, "softmax", TASKS["softmax"][1]))
        self.assertFalse(compatible(rule, "reducesum", TASKS["reducesum"][1]))
        self.assertFalse(compatible(rule, "add", TASKS["add"][1]))
        self.rows[1]["schedule"]["blocks"] = 4
        self.assertFalse(mine(self.state))

    def test_gate(self):
        self.assertTrue(accepted("accuracy", *self.rows[::-1], {}))
        self.assertFalse(accepted("speed", *self.rows[::-1], {}))
        self.rows[1]["stage"] = "build"
        self.assertFalse(mine(self.state))

    def test_scope(self):
        plan = TASKS["softmax"][1]
        card = dict(
            status="validated",
            target="softmax",
            plan=plan,
            rule=mine(self.state)[0],
            trials=self.rows[::-1],
            widths={},
            env={},
        )
        self.assertEqual(preferred(card, "softmax", plan, {}), BASE)
        with self.assertRaises(ValueError):
            preferred(card, "softmax", plan, {"soc": "different"})
