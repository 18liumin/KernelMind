#!/usr/bin/env python3
"""Offline re-verification of kernelmind confirmation pair timings.

Usage:
    python tools/verify_confirmation.py FILE [FILE ...]

Reads confirmation JSON files as produced by kernelmind workflows, validates
their structure (four widths, five alternating pairs per width, candidate
numbers, positive finite timings), recomputes ratio / median_ratio / wins /
accepted for every width, and rejects missing or contradictory fields.

All statistics are recomputed from the raw timings (baseline_us / winner_us):
a stored ratio is only cross-checked, never trusted for statistics or the
verdict. Candidate numbers must be distinct positive integers, each width's
baseline / challenger must match the top-level values, and booleans are
rejected wherever a number or candidate id is expected. Type errors, missing
or malformed entries and numeric overflow make one input invalid without
aborting the batch: each input yields one sanitized JSON line on stdout and
processing continues; the overall exit status is 1 if any input is invalid.

Output contains only widths, candidate numbers, statistics and verdicts.
File paths, environment values and raw inputs are never echoed.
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
    """A confirmation file is missing, malformed or contradictory."""


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _safe_ratio(a, b):
    """Divide two positive finite numbers, rejecting overflow to infinity."""
    try:
        ratio = a / b
    except (OverflowError, ZeroDivisionError, ValueError):
        raise Invalid("pair ratio overflows or is undefined")
    if not math.isfinite(ratio):
        raise Invalid("pair ratio overflows or is undefined")
    return ratio


def _require_mapping(obj, name):
    if not isinstance(obj, dict):
        raise Invalid("%s must be a JSON object" % name)
    return obj


def _require_sequence(obj, name):
    if not isinstance(obj, list):
        raise Invalid("%s must be a JSON array" % name)
    return obj


def recompute_width(width, baseline, challenger):
    _require_mapping(width, "width entry")
    for key in ("baseline", "challenger", "pairs", "median_ratio", "wins", "accepted"):
        if key not in width:
            raise Invalid("width missing field %r" % key)
    for key in ("baseline", "challenger"):
        if not _integer(width[key]):
            raise Invalid("width field %r must be an integer candidate number" % key)
    if width["baseline"] != baseline or width["challenger"] != challenger:
        raise Invalid("width candidate numbers contradict the top-level values")
    pairs = _require_sequence(width["pairs"], "width pairs")
    if len(pairs) != ROUNDS:
        raise Invalid("pairs must be a list of %d entries" % ROUNDS)
    ratios = []
    for i, pair in enumerate(pairs):
        _require_mapping(pair, "pair %d" % i)
        for key in ("order", "baseline_us", "winner_us"):
            if key not in pair:
                raise Invalid("pair %d missing field %r" % (i, key))
        order = _require_sequence(pair["order"], "pair %d order" % i)
        if len(order) != 2 or not all(_integer(v) for v in order):
            raise Invalid("pair %d order must hold two integer candidate numbers" % i)
        expected = [baseline, challenger] if i % 2 == 0 else [challenger, baseline]
        if order != expected:
            raise Invalid("pair %d order does not alternate correctly" % i)
        a, b = pair["baseline_us"], pair["winner_us"]
        if not _positive_finite(a) or not _positive_finite(b):
            raise Invalid("pair %d timing is not positive and finite" % i)
        ratio = _safe_ratio(a, b)
        if "ratio" in pair and pair["ratio"] is not None:
            if not _positive_finite(pair["ratio"]):
                raise Invalid("pair %d stored ratio is not positive and finite" % i)
            if abs(pair["ratio"] - ratio) > TOL * max(1.0, ratio):
                raise Invalid("pair %d stored ratio contradicts its timings" % i)
        ratios.append(ratio)
    median = statistics.median(ratios)
    if not math.isfinite(median):
        raise Invalid("width median ratio is not finite")
    wins = sum(1 for r in ratios if r > 1)
    accepted = median >= WIN and wins >= WIN_RATE * ROUNDS
    return median, wins, accepted


def verify(data):
    _require_mapping(data, "confirmation")
    for key in ("baseline", "challenger", "widths", "accepted"):
        if key not in data:
            raise Invalid("missing field %r" % key)
    baseline, challenger = data["baseline"], data["challenger"]
    for key, value in (("baseline", baseline), ("challenger", challenger)):
        if not _integer(value):
            raise Invalid("%s must be an integer candidate number" % key)
    if baseline <= 0 or challenger <= 0:
        raise Invalid("candidate numbers must be positive integers")
    if baseline == challenger:
        raise Invalid("baseline and challenger must differ")
    if not isinstance(data["accepted"], bool):
        raise Invalid("accepted must be a boolean")
    widths = _require_mapping(data["widths"], "widths")
    if set(widths) != set(WIDTHS):
        raise Invalid("widths must contain exactly %s" % ", ".join(WIDTHS))
    summary_widths = {}
    for name in WIDTHS:
        median, wins, accepted = recompute_width(widths[name], baseline, challenger)
        width = widths[name]
        if not _positive_finite(width["median_ratio"]):
            raise Invalid("width %s stored median_ratio is not positive and finite" % name)
        if abs(width["median_ratio"] - median) > TOL * max(1.0, abs(median)):
            raise Invalid("width %s stored median_ratio contradicts its recomputed value" % name)
        if not _integer(width["wins"]):
            raise Invalid("width %s stored wins must be an integer" % name)
        if width["wins"] != wins:
            raise Invalid("width %s stored wins contradicts its recomputed value" % name)
        if not isinstance(width["accepted"], bool):
            raise Invalid("width %s stored accepted must be a boolean" % name)
        if width["accepted"] is not accepted:
            raise Invalid("width %s stored accepted contradicts its recomputed value" % name)
        summary_widths[name] = {
            "pairs": ROUNDS,
            "median_ratio": round(median, 6),
            "wins": wins,
            "accepted": accepted,
        }
    overall = all(summary_widths[name]["accepted"] for name in WIDTHS)
    if data["accepted"] is not overall:
        raise Invalid("overall accepted contradicts the recomputed widths")
    return {
        "baseline": baseline,
        "challenger": challenger,
        "widths": summary_widths,
        "accepted": overall,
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
        except Exception as exc:  # malformed JSON, unreadable file, overflow, ...
            result = {"input_index": index, "verdict": "invalid", "error": type(exc).__name__}
            ok = False
        print(json.dumps(result, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
