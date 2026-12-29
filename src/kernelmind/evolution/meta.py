"""Train workflow revisions, run matched trials, promote or roll back."""

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

from kernelmind.agents.advisors import confirm
from kernelmind.agents.plans import TASKS
from kernelmind.evolution.policy import DEFAULT, decide, derive
from kernelmind.evolution.skills import digest
from kernelmind.judge.evaluator import measure
from kernelmind.records import fingerprint, save


def read(path):
    return json.loads(path.read_text())


def split(states, targets):
    used = {s["task"] for s in states}
    if len(set(targets)) < 2 or len(targets) != len(set(targets)) or used.intersection(targets):
        raise ValueError("need >=2 distinct held-out tasks, disjoint from training")


def trial(folder, task, record, budget, seed, token):
    folder.mkdir()
    save(folder / "policy.json", record)
    cmd = [
        sys.executable,
        "-m",
        "kernelmind",
        "run",
        task,
        "--jobs",
        "1",
        "--budget",
        str(budget),
        "--backend",
        record["backend"],
        "--seed",
        str(seed),
        "--policy",
        str(folder / "policy.json"),
        "--output",
        str(folder),
    ]
    with (folder / "run.log").open("w") as log:
        subprocess.run(
            cmd,
            env=dict(os.environ, KM_INTERNAL_PROBE=token),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    d = next(folder.glob("search-*"))
    return d, read(d / "state.json")


def compare(arms, budget):
    result = {}
    binaries = {}
    winners = []
    complete = True
    for label in ("old", "new"):
        root, state = arms[label]
        complete &= len(state["rows"]) == budget and all(
            r["stage"] == "passed"
            or (r["stage"] in ("verify", "holdout") and "expected" in r.get("error", ""))
            for r in state["rows"]
        )
        valid = [r for r in state["rows"] if r.get("us")]
        result[label + "_pass"] = len(valid)
        best = min(valid, key=lambda r: r["us"])
        result[label] = best["schedule"]
        winners.append(dict(id=label))
        binaries[label] = (
            root
            / str(best["id"])
            / ("run_kernel" if state["backend"] == "cpu" else "build/run_kernel")
        )
    if arms["old"][1]["captures"] != arms["new"][1]["captures"]:
        raise ValueError("A/B capture sets differ")
    same = result["old"] == result["new"]
    widths = {}
    if not same:
        for n in (64, 128, 256, 512):
            widths[str(n)] = confirm(*winners, lambda r: measure(binaries[r["id"]], state, n))
    return dict(**result, task=state["task"], complete=complete, same=same, widths=widths)


def commit(store, old, new, approved):
    if approved:
        if read(store / "active.json") != old:
            raise RuntimeError("active revision changed")
        save(store / "active.json", new)


def rollback(store):
    current = read(store / "active.json")
    if not current["parent"]:
        raise ValueError("already at baseline")
    parent = read(store / current["parent"] / "revision.json")
    commit(store, current, parent, True)


def next_policy(store, states, old):
    """Avoid resubmitting a rejected policy for the same parent and evidence."""
    proposal = derive(states, old["policy"])
    history = []
    for path in store.glob("revision-*/report.json"):
        report = read(path)
        if report["status"] != "rejected" or report["training"] != [digest(s) for s in states]:
            continue
        revision = read(path.parent / "revision.json")
        if revision["parent"] == old["version"]:
            history.append(revision["policy"])
    for period in dict.fromkeys([proposal["period"], 1, 2, 3]):
        variant = dict(proposal, period=period)
        if variant != old["policy"] and variant not in history:
            return variant
    raise ValueError("all bounded variants tried; collect new training trajectories")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("--train", type=Path, nargs="+")
    p.add_argument("--holdout", choices=TASKS, nargs="+", default=["silu", "softmax"])
    p.add_argument("--budget", type=int, default=3, choices=range(2, 8))
    p.add_argument("--seed", type=int, default=8041)
    p.add_argument("--rollback", action="store_true")
    a = p.parse_args()
    store = a.store.resolve()
    if a.rollback:
        rollback(store)
        print("active:", read(store / "active.json")["version"])
        return
    if not a.train or a.seed < 0:
        p.error("provide training state files and a nonnegative seed")
    states = [read(path) for path in a.train]
    split(states, a.holdout)
    backend = states[0]["backend"]
    env = fingerprint(backend)
    if any(s["env"] != env or s["backend"] != backend for s in states):
        p.error("training requires matching fresh runs")
    store.mkdir(parents=True, exist_ok=True)
    active = store / "active.json"
    if not active.exists():
        base = dict(env=env, backend=backend, policy=DEFAULT, version="base", parent=None, seen=[])
        (store / "base").mkdir(exist_ok=True)
        save(store / "base/revision.json", base)
        save(active, base)
    old = read(active)
    if old["env"] != env or old["backend"] != backend:
        p.error("use a new store for this build or backend")
    if set(old["seen"]).intersection(a.holdout):
        p.error("ancestor training task cannot be used as holdout")
    root = Path(tempfile.mkdtemp(prefix="revision-", dir=str(store)))
    new = dict(
        env=env,
        backend=backend,
        version=root.name,
        parent=old["version"],
        policy=next_policy(store, states, old),
        seen=sorted(set(old["seen"] + [s["task"] for s in states])),
    )
    save(root / "revision.json", new)
    save(root / "training.json", states)
    report = dict(
        training=[digest(s) for s in states],
        budget=a.budget,
        seed=a.seed,
        holdout=a.holdout,
        results=[],
        status="running",
    )
    save(root / "report.json", report)
    print(root, flush=True)
    for i, task in enumerate(a.holdout):
        token = secrets.token_hex(16)
        arms = {}
        order = [("old", old), ("new", new)]
        for label, record in order[::-1] if i % 2 else order:
            arms[label] = trial(
                root / (task + "-" + label), task, record, a.budget, a.seed + i, token
            )
        result = compare(arms, a.budget)
        report["results"].append(result)
        save(root / "report.json", report)
        print(task, result["old_pass"], result["new_pass"], "same", result["same"], flush=True)
    approved = decide(report["results"])
    report["status"] = "promoted" if approved else "rejected"
    save(root / "report.json", report)
    commit(store, old, new, approved)
    print(report["status"], "active:", read(active)["version"])


if __name__ == "__main__":
    main()
