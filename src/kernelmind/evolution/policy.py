"""Bounded workflow optimization. No model output is executable."""

from collections import Counter

from kernelmind.evolution.selection import FIELDS, genes, space

DEFAULT = {"bias": {}, "period": 0}


def derive(states, old):
    votes = Counter()
    bad = Counter()
    for s in states:
        valid = [r for r in s["rows"] if r.get("us")]
        if not valid:
            raise ValueError("training run has no survivor")
        winner = min(valid, key=lambda r: r["us"])
        for k, v in winner["schedule"].items():
            votes[k, v] += 1
        for r in s["rows"]:
            if r["stage"] in ("verify", "holdout") and "expected" in r.get("error", ""):
                for key in FIELDS:
                    if r["schedule"][key] != winner["schedule"][key]:
                        bad[key, r["schedule"][key]] += 1
    bias = {}
    for k in FIELDS:
        values = [v for field, v in votes if field == k]
        bias[k] = max(values, key=lambda v: votes[k, v] - bad[k, v])
    period = 2 if bad else 3
    if old["bias"] == bias:
        period = 1 if old["period"] != 1 else 3
    return dict(bias=bias, period=period)


def choose(policy, state, blocked):
    rows = state["rows"]
    if not rows or not policy["period"] or (len(rows) - 1) % policy["period"]:
        return None
    available = set(space(state["task"], state["plan"])) - {genes(r) for r in rows + blocked}
    if not available:
        return None
    target = policy["bias"]

    def cost(g):
        return (sum(target[k] != v for k, v in zip(FIELDS, g)), g)

    return dict(action="policy", parents=[], schedule=dict(zip(FIELDS, min(available, key=cost))))


def decide(results):
    return (
        len(results) >= 2
        and all(
            r["complete"]
            and r["new_pass"] >= r["old_pass"]
            and (
                r["same"]
                or (
                    set(r["widths"]) == {"64", "128", "256", "512"}
                    and all(v["accepted"] for v in r["widths"].values())
                )
            )
            for r in results
        )
        and any(not r["same"] for r in results)
    )
