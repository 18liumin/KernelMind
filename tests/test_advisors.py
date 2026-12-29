import json
import unittest

from kernelmind.agents.advisors import confirm, diagnose, nominate, validate_profile
from kernelmind.agents.plans import TASKS
from kernelmind.evolution.selection import BASE, FIELDS


class AdvisorTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(
            task="softmax",
            backend="cpu",
            plan=TASKS["softmax"][1],
            env={"soc": "fixture"},
            rows=[
                dict(
                    id=1, schedule=dict(zip(FIELDS, BASE)), stage="passed", us=10, samples=[10] * 7
                )
            ],
        )

    def test_profile(self):
        profile = dict(
            task="softmax",
            shape=[8, 512],
            soc="fixture",
            plan=self.state["plan"],
            schedule=dict(zip(FIELDS, BASE)),
            compute_pct=35,
            bandwidth_pct=85,
            source="fixture",
        )
        with self.assertRaises(ValueError):
            validate_profile(profile, self.state)
        self.state["backend"] = "ascend"
        self.state["profile"] = validate_profile(profile, self.state)
        self.assertEqual(diagnose(self.state)["signal"], "bandwidth")
        self.assertEqual(nominate(self.state, [])["decision"]["changed"], ["skip_y"])
        for override in (dict(soc="bad"), dict(shape=[2, 64]), dict(compute_pct=float("nan"))):
            with self.assertRaises(ValueError):
                validate_profile({**profile, **override}, self.state)

    def test_review(self):
        prompts = []

        def mock(prompt):
            prompts.append(prompt)
            return json.dumps(dict(index=len(prompts) - 1, reason="trial"))

        row = nominate(self.state, [], True, mock)
        self.assertIn("trial", prompts[1])
        self.assertEqual(row["decision"]["selected"], 1)
        self.assertEqual(row["schedule"], row["decision"]["choices"][1])
        with self.assertRaises(ValueError):
            nominate(self.state, [], True, lambda _: '{"index":99,"reason":"bad"}')

    def test_noise_and_order(self):
        calls = []

        def measure(r):
            calls.append(r["id"])
            return [100 if r["id"] == 1 else 99] * 7

        r = confirm({"id": 1}, {"id": 2}, measure)
        self.assertFalse(r["accepted"])
        self.assertEqual(calls[:4], [1, 2, 2, 1])
        self.assertTrue(confirm({"id": 1}, {"id": 2}, lambda x: [100 / x["id"]] * 7)["accepted"])

    def test_no_survivor(self):
        self.state["rows"] = []
        self.assertIsNone(nominate(self.state, []))
