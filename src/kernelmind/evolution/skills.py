"""Derive single-field hypotheses and require fresh cross-task evidence."""

import argparse
import hashlib
import itertools
import json
import tempfile
from pathlib import Path

from kernelmind.agents.plans import TASKS
from kernelmind.evolution.selection import FIELDS, genes, space


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def mine(state):
    rules = []
    for a, b in itertools.combinations(state["rows"], 2):
        changed = [k for k in FIELDS if a["schedule"][k] != b["schedule"][k]]
        if len(changed) != 1:
            continue
        if not a.get("us"):
            a, b = b, a
        if not a.get("us"):
            continue
        if b.get("us"):
            if b["us"] < a["us"]:
                a, b = b, a
            if b["us"] / a["us"] < 1.03:
                continue
            kind = "speed"
        elif b["stage"] in ("verify", "holdout") and "expected" in b.get("error", ""):
            kind = "accuracy"
        else:
            continue
        rules.append(
            dict(
                kind=kind,
                field=changed[0],
                control=b["schedule"],
                candidate=a["schedule"],
                evidence=[b["id"], a["id"]],
                source=state["task"],
                backend=state["backend"],
                source_hash=digest(state),
            )
        )
    return rules


def compatible(rule, task, plan):
    allowed = set(space(task, plan))
    return task != rule["source"] and all(
        genes({"schedule": rule[k]}) in allowed for k in ("control", "candidate")
    )


def accepted(kind, control, candidate, widths):
    if candidate["stage"] != "passed":
        return False
    if kind == "accuracy":
        return control["stage"] in ("verify", "holdout") and "expected" in control.get("error", "")
    return (
        control["stage"] == "passed"
        and set(widths) == {"64", "128", "256", "512"}
        and all(r["accepted"] for r in widths.values())
    )


def preferred(card, task, plan, env):
    if (
        card["status"] != "validated"
        or card["target"] != task
        or card["env"] != env
        or card["plan"] != plan
        or not compatible(card["rule"], task, plan)
        or not accepted(card["rule"]["kind"], *card["trials"], card["widths"])
    ):
        raise ValueError("skill not validated for this task, plan and environment")
    return genes(card["trials"][1])


def compare(root, state, rows):
    from kernelmind.agents.advisors import confirm
    from kernelmind.judge.evaluator import measure

    binary = "run_kernel" if state["backend"] == "cpu" else "build/run_kernel"

    def run(n):
        return confirm(*rows, lambda r: measure(root / str(r["id"]) / binary, state, n))

    return {str(n): run(n) for n in (64, 128, 256, 512)}


def check(root, state, rule):
    from kernelmind.judge.evaluator import compile_one, evaluate
    from kernelmind.records import save

    root.mkdir(parents=True)
    rows = []
    for i, key in enumerate(("control", "candidate"), 1):
        row = dict(id=i, schedule=rule[key], action=key, parents=[])
        evaluate(compile_one(root, state, row), state, row)
        save(root / str(i) / "trial.json", row)
        rows.append(row)
    widths = compare(root, state, rows) if all(r.get("us") for r in rows) else {}
    ok = accepted(rule["kind"], *rows, widths)
    card = dict(
        **state,
        rule=rule,
        target=state["task"],
        trials=rows,
        widths=widths,
        status="validated" if ok else "rejected",
    )
    save(root / "skill.json", card)
    (root / "SKILL.md").write_text(
        f"# {rule['source']} → {state['task']} · {card['status']}\n\n"
        f"字段 {rule['field']}，目标 {rule['kind']}，后端 {state['backend']}。\n\n"
        f"原配置 {rule['control']}\n\n候选 {rule['candidate']}\n\n"
        f"对照 {rows[0]['stage']}，候选 {rows[1]['stage']}。仅对 skill.json 所列环境和计划有效。\n"
    )
    return card


def main():
    from kernelmind.paths import ROOT
    from kernelmind.records import fingerprint, save

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("target", choices=TASKS)
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    a = p.parse_args()
    source = json.loads(a.state.read_text())
    env = fingerprint(source["backend"])
    if source["env"] != env or a.limit < 1:
        p.error("use a fresh search on this machine and a positive limit")
    plan = TASKS[a.target][1]
    rules = [r for r in mine(source) if compatible(r, a.target, plan)]
    if not rules:
        p.error("no compatible cross-task evidence; increase source search budget")
    a.output.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="skills-", dir=str(a.output.resolve())))
    save(root / "source.json", source)
    from kernelmind.judge import checks as judge

    state = dict(
        captures=judge.manifest(a.target),
        task=a.target,
        plan=plan,
        seed=source["seed"] + 1000,
        backend=source["backend"],
        env=env,
        repeats=source["repeats"],
    )
    print(root, flush=True)
    index = []
    for i, rule in enumerate(sorted(rules, key=lambda x: x["kind"])[: a.limit], 1):
        card = check(root / str(i), state, rule)
        index.append(dict(path=f"{i}/skill.json", status=card["status"], field=rule["field"]))
        save(root / "index.json", index)
        print(i, rule["field"], card["status"], flush=True)
    return int(
        any(
            r["stage"] in ("build", "benchmark")
            for x in index
            for r in json.loads((root / x["path"]).read_text())["trials"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
