#!/usr/bin/env python3
"""Offline re-verification of kernelmind confirmation pair timings.

Usage:
    python tools/verify_confirmation.py FILE [FILE ...]

Reads confirmation JSON files as produced by kernelmind workflows, validates
their structure (four widths, five alternating pairs per width, candidate
numbers, positive finite timings), recomputes ratio / median_ratio / wins /
accepted for every width, and rejects missing or contradictory fields.

Output is a sanitized JSON summary per input, printed to stdout in input
order: only widths, candidate numbers, statistics and verdicts are emitted.
File paths, environment values and raw inputs are never echoed. Exit status
is 0 when every input re-verifies, 1 otherwise.
"""
import argparse
import json
import math
import statistics
import sys

WIDTHS = ("64", "128", "256", "512")
ROUNDS = 5
WIN = 1.03
WIN_RATE = 0.8
TOL = 1e-9


class Invalid(Exception):
    """A confirmation file is missing or contradictory."""


def _positive(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def recompute_width(width, baseline, challenger):
    for key in ("pairs", "median_ratio", "wins", "accepted"):
        if key not in width:
            raise Invalid("width missing field %r" % key)
    pairs = width["pairs"]
    if not isinstance(pairs, list) or len(pairs) != ROUNDS:
        raise Invalid("pairs must be a list of %d entries" % ROUNDS)
    ratios = []
    for i, pair in enumerate(pairs):
        for key in ("order", "baseline_us", "winner_us", "ratio"):
            if key not in pair:
                raise Invalid("pair %d missing field %r" % (i, key))
        expected = [baseline, challenger] if i % 2 == 0 else [challenger, baseline]
        if list(pair["order"]) != expected:
            raise Invalid("pair %d order does not alternate correctly" % i)
        a, b = pair["baseline_us"], pair["winner_us"]
        if not _positive(a) or not _positive(b):
            raise Invalid("pair %d timing is not positive and finite" % i)
        ratio = pair["ratio"]
        if not _positive(ratio) or abs(ratio - a / b) > TOL * max(1.0, a / b):
            raise Invalid("pair %d stored ratio contradicts its timings" % i)
        ratios.append(ratio)
    median = statistics.median(ratios)
    wins = sum(1 for r in ratios if r > 1)
    accepted = median >= WIN and wins >= WIN_RATE * ROUNDS
    return median, wins, accepted


def verify(data):
    if not isinstance(data, dict):
        raise Invalid("confirmation must be a JSON object")
    for key in ("baseline", "challenger", "widths"):
        if key not in data:
            raise Invalid("missing field %r" % key)
    baseline, challenger = data["baseline"], data["challenger"]
    if not isinstance(baseline, int) or isinstance(baseline, bool):
        raise Invalid("baseline must be an integer candidate number")
    if not isinstance(challenger, int) or isinstance(challenger, bool):
        raise Invalid("challenger must be an integer candidate number")
    if baseline == challenger:
        raise Invalid("baseline and challenger must differ")
    widths = data["widths"]
    if not isinstance(widths, dict) or set(widths) != set(WIDTHS):
        raise Invalid("widths must contain exactly %s" % ", ".join(WIDTHS))
    summary_widths = {}
    for name in WIDTHS:
        median, wins, accepted = recompute_width(widths[name], baseline, challenger)
        stored = widths[name]
        if not isinstance(stored["median_ratio"], (int, float)) or not math.isfinite(stored["median_ratio"]):
            raise Invalid("width %s stored median_ratio is not finite" % name)
        if abs(stored["median_ratio"] - median) > TOL * max(1.0, abs(median)):
            raise Invalid("width %s stored median_ratio contradicts pairs" % name)
        if stored["wins"] != wins or not isinstance(stored["wins"], int):
            raise Invalid("width %s stored wins contradicts pairs" % name)
        if stored["accepted"] is not accepted:
            raise Invalid("width %s stored accepted contradicts pairs" % name)
        summary_widths[name] = {
            "pairs": ROUNDS,
            "median_ratio": round(median, 6),
            "wins": wins,
            "accepted": accepted,
        }
    if "accepted" in data and data["accepted"] is not all(
        summary_widths[name]["accepted"] for name in WIDTHS
    ):
        raise Invalid("overall accepted contradicts widths")
    return {
        "baseline": baseline,
        "challenger": challenger,
        "widths": summary_widths,
        "accepted": all(summary_widths[name]["accepted"] for name in WIDTHS),
        "verdict": "ok",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline confirmation re-verification")
    parser.add_argument("files", nargs="+", help="confirmation JSON files")
    args = parser.parse_args(argv)
    ok = True
    for index, path in enumerate(args.files, 1):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            result = verify(data)
        except Invalid as exc:
            result = {"input_index": index, "verdict": "invalid", "error": str(exc)}
            ok = False
        except (OSError, ValueError) as exc:
            result = {"input_index": index, "verdict": "invalid", "error": type(exc).__name__}
            ok = False
        print(json.dumps(result, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
