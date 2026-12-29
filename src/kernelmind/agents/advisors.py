"""Evidence-based scheduling. Advisors can only nominate untested schedules."""

import json
import statistics

from kernelmind.agents.plans import ask
from kernelmind.evolution.selection import FIELDS, genes, space


def validate_profile(data, state):
    if not isinstance(data, dict) or state["backend"] != "ascend":
        raise ValueError("hardware counters require an Ascend run")
    for k, v in dict(
        task=state["task"],
        soc=state["env"]["soc"],
        shape=[8, 512],
        plan=state["plan"],
        schedule=dict(zip(FIELDS, (1, "stride", "kahan", False))),
    ).items():
        if data.get(k) != v:
            raise ValueError("profile mismatch: " + k)
    for k in ("bandwidth_pct", "compute_pct"):
        if type(data.get(k)) not in (int, float) or not 0 <= data[k] <= 100:
            raise ValueError("expected percentage: " + k)
    if not isinstance(data.get("source"), str) or not data["source"].strip():
        raise ValueError("missing profile source")
    return {
        k: data[k]
        for k in (
            "task",
            "soc",
            "shape",
            "plan",
            "schedule",
            "bandwidth_pct",
            "compute_pct",
            "source",
        )
    }


def diagnose(state):
    rows = state["rows"]
    valid = [r for r in rows if r.get("us")]
    failures = [
        r["id"]
        for r in rows
        if r["stage"] in ("verify", "holdout") and "expected" in r.get("error", "")
    ]
    result = dict(
        numerical_failures=failures, passed=len(valid), measured=len(rows), signal="timing_only"
    )
    if valid:
        best = min(valid, key=lambda r: r["us"])
        result.update(
            leader=best["id"],
            median_us=best["us"],
            mad_pct=100
            * statistics.median(abs(t - best["us"]) for t in best["samples"])
            / best["us"],
        )
    profile = state.get("profile")
    if profile:
        bw, compute = profile["bandwidth_pct"], profile["compute_pct"]
        result["signal"] = (
            "bandwidth"
            if bw >= 75 and bw - compute >= 20
            else "compute"
            if compute >= 75 and compute - bw >= 20
            else "mixed"
        )
        result.update(bandwidth_pct=bw, compute_pct=compute)
    return result


def nominate(state, blocked, model=False, query=ask):
    rows = state["rows"]
    unused = sorted(set(space(state["task"], state["plan"])) - {genes(r) for r in rows + blocked})
    evidence = diagnose(state)
    if not unused or not evidence["passed"]:
        return None
    parent = next(r for r in rows if r["id"] == evidence["leader"])
    base = genes(parent)
    unsafe = {genes(r)[2] for r in rows if r["id"] in evidence["numerical_failures"]}

    # Compare changes to one field at a time whenever feasible.
    def rank(g):
        changed = [k for k, (x, y) in enumerate(zip(base, g)) if x != y]
        focus = {"bandwidth": 3, "compute": 0}.get(evidence["signal"])
        return (g[2] in unsafe, len(changed), focus not in changed, not g[3], -g[0], g)

    pool = sorted(unused, key=rank)
    choices = [dict(zip(FIELDS, g)) for g in pool[:5]]
    decision = dict(
        evidence=evidence, parent=parent["id"], choices=choices, mode="codex" if model else "rules"
    )
    index = 0
    if model:
        context = dict(
            task=state["task"],
            backend=state["backend"],
            plan=state["plan"],
            current=parent["schedule"],
            evidence=evidence,
            choices=choices,
        )
        for role, goal in [
            ("architect", "Choose one next experiment. Minimize confounding changes."),
            (
                "reviewer",
                "Check the architect proposal against failures and evidence. Select your final experiment.",
            ),
        ]:
            prompt = (
                f"You are the {role}. {goal} No tools. Only JSON with zero-based integer index "
                "and short string reason. CPU timing cannot establish hardware bottlenecks. "
                + json.dumps(context, ensure_ascii=False)
            )
            answer = json.loads(query(prompt))
            if (
                not isinstance(answer, dict)
                or type(answer.get("index")) is not int
                or not 0 <= answer["index"] < len(choices)
            ):
                raise ValueError("invalid advisor index")
            if not isinstance(answer.get("reason"), str) or not answer["reason"].strip():
                raise ValueError("invalid advisor reason")
            index = answer["index"]
            decision[role] = context[role] = dict(index=index, reason=answer["reason"][:500])
    if pool[index][2] in unsafe and any(g[2] not in unsafe for g in pool):
        decision["override"] = "avoid previously failed reduction"
        index = 0
    decision["selected"] = index
    decision["changed"] = [k for k, x, y in zip(FIELDS, base, pool[index]) if x != y]
    return dict(
        action="advisor", schedule=choices[index], parents=[parent["id"]], decision=decision
    )


def confirm(baseline, winner, measure, rounds=5):
    """Alternate order, never combine samples across different shapes or backends."""
    pairs = []
    for i in range(rounds):
        order = [baseline, winner] if i % 2 == 0 else [winner, baseline]
        times = {r["id"]: statistics.median(measure(r)) for r in order}
        a, b = times[baseline["id"]], times[winner["id"]]
        pairs.append(dict(order=[r["id"] for r in order], baseline_us=a, winner_us=b, ratio=a / b))
    ratio = statistics.median(p["ratio"] for p in pairs)
    wins = sum(p["ratio"] > 1 for p in pairs)
    return dict(
        baseline=baseline["id"],
        challenger=winner["id"],
        pairs=pairs,
        median_ratio=ratio,
        wins=wins,
        accepted=ratio >= 1.03 and wins >= 0.8 * rounds,
    )
