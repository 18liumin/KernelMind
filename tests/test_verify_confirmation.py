"""Synthetic tests for tools/verify_confirmation.py.

Covers: normal accepted case, normal loss, missing pair, missing field,
wrong order, wrong candidate, non-finite value, forged statistics,
contradictory overall verdict, extra width and output desensitization.
"""
import contextlib
import io
import json
import os
import statistics
import sys
import tempfile
import unittest

TOOLS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"
)
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import verify_confirmation as vc  # noqa: E402

WIDTHS = ("64", "128", "256", "512")


def pair(order_a, order_b, a, b):
    return {
        "order": [order_a, order_b],
        "baseline_us": a,
        "winner_us": b,
        "ratio": a / b,
    }


def make(baseline=1, challenger=2, timings=None, mutate=None):
    if timings is None:
        timings = {name: [(100.0, 50.0)] * 5 for name in WIDTHS}
    widths = {}
    for name in WIDTHS:
        pairs = []
        for i, (a, b) in enumerate(timings[name]):
            if i % 2 == 0:
                pairs.append(pair(baseline, challenger, a, b))
            else:
                pairs.append(pair(challenger, baseline, a, b))
        ratios = [p["ratio"] for p in pairs]
        median = statistics.median(ratios)
        wins = sum(1 for r in ratios if r > 1)
        widths[name] = {
            "baseline": baseline,
            "challenger": challenger,
            "pairs": pairs,
            "median_ratio": median,
            "wins": wins,
            "accepted": median >= 1.03 and wins >= 0.8 * 5,
        }
    doc = {
        "baseline": baseline,
        "challenger": challenger,
        "widths": widths,
        "accepted": all(w["accepted"] for w in widths.values()),
    }
    if mutate is not None:
        mutate(doc)
    return doc


def drop_pair(doc):
    doc["widths"]["128"]["pairs"].pop()


def drop_field(doc):
    del doc["widths"]["256"]["median_ratio"]


def wrong_order(doc):
    p = doc["widths"]["64"]["pairs"][1]
    first, second = p["order"]
    p["order"] = [second, first]


def wrong_candidate(doc):
    p = doc["widths"]["512"]["pairs"][0]
    p["order"] = [p["order"][0], 9]


def non_finite(doc):
    doc["widths"]["128"]["pairs"][2]["winner_us"] = float("nan")


def infinite_time(doc):
    doc["widths"]["64"]["pairs"][3]["baseline_us"] = float("inf")


def forged_median(doc):
    doc["widths"]["64"]["median_ratio"] += 1.0


def forged_wins(doc):
    doc["widths"]["256"]["wins"] = 0


def forged_accepted(doc):
    doc["widths"]["128"]["accepted"] = True


def forged_overall(doc):
    doc["accepted"] = not doc["accepted"]


def extra_width(doc):
    doc["widths"]["1024"] = dict(doc["widths"]["64"])


class VerifyConfirmation(unittest.TestCase):
    def test_normal_accept(self):
        result = vc.verify(make())
        self.assertEqual(result["verdict"], "ok")
        self.assertEqual(result["baseline"], 1)
        self.assertEqual(result["challenger"], 2)
        self.assertTrue(result["accepted"])
        for name in WIDTHS:
            self.assertEqual(result["widths"][name]["wins"], 5)
            self.assertTrue(result["widths"][name]["accepted"])

    def test_normal_loss(self):
        timings = {name: [(100.0, 110.0)] * 5 for name in WIDTHS}
        result = vc.verify(make(timings=timings))
        self.assertEqual(result["verdict"], "ok")
        self.assertFalse(result["accepted"])
        for name in WIDTHS:
            self.assertFalse(result["widths"][name]["accepted"])
            self.assertEqual(result["widths"][name]["wins"], 0)

    def test_missing_pair(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=drop_pair))

    def test_missing_field(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=drop_field))

    def test_wrong_order(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=wrong_order))

    def test_wrong_candidate(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=wrong_candidate))

    def test_non_finite_value(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=non_finite))

    def test_infinite_value(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=infinite_time))

    def test_forged_median(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=forged_median))

    def test_forged_wins(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=forged_wins))

    def test_forged_accepted(self):
        timings = {name: [(100.0, 110.0)] * 5 for name in WIDTHS}
        with self.assertRaises(vc.Invalid):
            vc.verify(make(timings=timings, mutate=forged_accepted))

    def test_contradictory_overall(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=forged_overall))

    def test_extra_width(self):
        with self.assertRaises(vc.Invalid):
            vc.verify(make(mutate=extra_width))

    def test_desensitized_output(self):
        allowed = {
            "baseline",
            "challenger",
            "widths",
            "accepted",
            "verdict",
            "input_index",
            "error",
            "pairs",
            "median_ratio",
            "wins",
        }
        good = make()
        bad = make(mutate=forged_median)
        with tempfile.TemporaryDirectory() as tmp:
            secret_paths = []
            for label, doc in (("ok", good), ("bad", bad)):
                path = os.path.join(tmp, "secret_%s_dir.json" % label)
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(doc, handle)
                secret_paths.append(path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = vc.main(secret_paths)
            self.assertEqual(code, 1)
            text = out.getvalue()
            self.assertNotIn(tmp, text)
            for path in secret_paths:
                self.assertNotIn(path, text)
                self.assertNotIn(os.path.basename(path), text)
            for line in text.strip().splitlines():
                payload = json.loads(line)
                self.assertTrue(set(payload) <= allowed)
                if payload.get("verdict") == "ok":
                    self.assertTrue(payload["accepted"])


if __name__ == "__main__":
    unittest.main()
