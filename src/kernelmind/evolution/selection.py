"""Finite schedule search. Only fully verified candidates enter the population."""

import itertools
import math
import random
from collections import Counter

from kernelmind.tasks import spec

FIELDS = ("blocks", "layout", "reduction", "skip_y")
BASE = (1, "stride", "kahan", False)


def space(task, plan):
    reductions = ("kahan", "plain") if any(i[0] in ("sum", "mean") for i in plan) else ("kahan",)
    for genes in itertools.product(
        (1, 2, 4, 8),
        ("stride", "range"),
        reductions,
        (False,) if spec(task).binary else (False, True),
    ):
        if genes[0] != 1 or genes[1] == "stride":
            yield genes


def genes(row):
    return tuple(row["schedule"][key] for key in FIELDS)


def select(task, plan, rows, seed, count, preferred=None):
    rng = random.Random(seed + len(rows))
    unused = set(space(task, plan)) - {genes(r) for r in rows}
    elite = sorted((r for r in rows if r.get("us")), key=lambda r: r["us"])[:5]
    best = min((r["us"] for r in elite), default=None)
    arms = Counter(r["action"] for r in rows)
    rewards = Counter()
    for r in rows:
        if r.get("us"):
            rewards[r["action"]] += best / r["us"]

    def ucb(arm):
        n = arms[arm]
        if not n:
            return float("inf")
        return rewards[arm] / n + math.sqrt(2 * math.log(2 + sum(arms.values())) / n)

    picks = []
    while unused and len(picks) < count:
        options = {"crossover": {}, "mutation": {}, "rewrite": {}}
        for g in sorted(unused):
            options["rewrite"][g] = []
            for p in elite:
                a = genes(p)
                if sum(x != y for x, y in zip(g, a)) == 1:
                    options["mutation"].setdefault(g, [p["id"]])
                for q in elite:
                    b = genes(q)
                    if g != a and g != b and all(v in pair for v, pair in zip(g, zip(a, b))):
                        options["crossover"].setdefault(g, [p["id"], q["id"]])
        if BASE in unused:
            action, g, parents = "baseline", BASE, []
        elif preferred in unused:
            action, g, parents = "memory", preferred, []
        else:
            action = max((k for k in options if options[k]), key=ucb)
            pool = options[action]
            g = rng.choice(list(pool))
            parents = pool[g]
        arms[action] += 1
        unused.remove(g)
        picks.append(
            dict(
                id=len(rows) + len(picks) + 1,
                action=action,
                parents=parents,
                schedule=dict(zip(FIELDS, g)),
            )
        )
    return picks
