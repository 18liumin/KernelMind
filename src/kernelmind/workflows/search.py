"""Search launch schedules for a validated KernelMind program."""

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kernelmind.agents.advisors import confirm, diagnose, nominate, validate_profile
from kernelmind.agents.plans import TASKS, propose, validate
from kernelmind.dashboard import render
from kernelmind.evolution.selection import genes, select
from kernelmind.judge import checks as judge
from kernelmind.judge.evaluator import compile_one, evaluate, measure
from kernelmind.paths import ROOT
from kernelmind.records import fingerprint, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--backend", choices=["cpu", "ascend"], default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--codex", action="store_true")
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--replay", type=Path, help="best.json from an earlier search")
    p.add_argument("--memory", type=Path, help="prior state.json for a warm start")
    p.add_argument("--team", choices=["rules", "codex"])
    p.add_argument("--profile", type=Path)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--strict", action="store_true", help="opt-in rmsnorm strict pre-timing checks (swap3 + check_ood)")
    p.add_argument("--skill", type=Path)
    p.add_argument("--policy", type=Path)
    a = p.parse_args()
    if a.strict and a.task != "rmsnorm":
        p.error("--strict only supports rmsnorm")
    if a.policy and (a.resume or a.replay or a.memory or a.skill or a.team):
        p.error("policy requires a fresh standalone run")
    if a.skill and (a.resume or a.memory or a.replay):
        p.error("skill requires new search without memory")
    if a.profile and (not a.team or a.resume or a.replay):
        p.error("profile requires a new team search")
    if a.replay and (a.team or a.confirm):
        p.error("replay only evaluates one configuration")
    if not (1 <= a.jobs <= 8 and 1 <= a.repeats <= 1000 and a.budget > 0 and a.seed >= 0):
        p.error("jobs 1..8, repeats 1..1000, positive budget and nonnegative seed required")
    if a.backend == "ascend" and (
        not os.getenv("KM_SOC")
        or not os.getenv("ASCEND_HOME_PATH")
        or not os.getenv("KM_DEVICE", "0").isdigit()
    ):
        p.error("check KM_SOC, ASCEND_HOME_PATH and KM_DEVICE")
    env = fingerprint(a.backend)
    if a.resume:
        root = a.resume.resolve()
        state = json.loads((root / "state.json").read_text())
        if state.get("strict", False) != a.strict:
            p.error(
                "repeat the original --strict setting when resuming; "
                "switching strict mode requires a fresh run"
            )
        if (
            state["env"] != env
            or a.task != state["task"]
            or state["backend"] != a.backend
            or a.memory
            or state.get("replay")
        ):
            p.error(
                "resume requires same task, backend, source and environment without --memory or replay"
            )
    else:
        replay = None
        if a.replay:
            entry = json.loads(a.replay.read_text())
            if entry["task"] != a.task or a.memory:
                p.error("replay requires matching task and no memory")
            plan = entry["plan"]
            replay = entry["schedule"]
        elif a.codex:
            plan = json.loads(propose(a.task, []))
        else:
            plan = json.loads(a.plan.read_text()) if a.plan else TASKS[a.task][1]
        validate(a.task, plan)
        state = dict(
            task=a.task,
            plan=plan,
            seed=a.seed,
            backend=a.backend,
            env=env,
            repeats=a.repeats,
            rows=[],
            replay=replay,
            strict=a.strict,
        )
        if a.policy:
            record = json.loads(a.policy.read_text())
            if record["env"] != env or record["backend"] != a.backend:
                p.error("policy environment mismatch")
            state["policy"] = record["policy"]
        if a.skill:
            from kernelmind.evolution.skills import digest, preferred

            card = json.loads(a.skill.read_text())
            state["preferred"] = preferred(card, a.task, plan, env)
            state["skill_hash"] = digest(card)
        if a.memory:
            prev = json.loads(a.memory.read_text())
            if any(state[k] != prev[k] for k in ("task", "plan", "env", "backend")):
                p.error("incompatible prior experiment")
            valid = [r for r in prev["rows"] if r.get("us")]
            if valid:
                state["preferred"] = genes(min(valid, key=lambda r: r["us"]))
            state["failures"] = [
                r["schedule"]
                for r in prev["rows"]
                if r["stage"] in ("verify", "holdout") and "expected" in r.get("error", "")
            ]
        a.output.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="search-" + a.task + "-", dir=str(a.output.resolve())))
    if not a.resume:
        state["team"] = a.team
        if a.profile:
            try:
                state["profile"] = validate_profile(json.loads(a.profile.read_text()), state)
            except (ValueError, OSError) as e:
                p.error(str(e))
    elif state.get("team") != a.team:
        p.error("repeat the original --team setting when resuming")
    manifests = judge.manifest(a.task)
    if a.resume and state.get("captures") != manifests:
        p.error("capture set changed")
    state.update(contract=judge.contract(a.task), captures=manifests)
    print(root, flush=True)
    rows = state["rows"]
    validate(a.task, state["plan"])
    save(root / "state.json", state)
    blocked = [dict(schedule=s, action="prior_failure") for s in state.get("failures", [])]
    # Only numerical failures from an explicitly supplied compatible run are excluded.
    while len(rows) < a.budget:
        if state["replay"]:
            batch = [dict(id=1, action="replay", parents=[], schedule=state["replay"])]
        else:
            prior = tuple(state.get("preferred", []))
            count = min(a.jobs, a.budget - len(rows))
            batch = []
            if state.get("policy"):
                from kernelmind.evolution.policy import choose

                pick = choose(state["policy"], state, blocked)
                if pick:
                    batch.append(pick)
            if a.team and rows and not (prior and prior not in {genes(r) for r in rows + blocked}):
                pick = nominate(state, blocked, a.team == "codex")
                if pick:
                    batch.append(pick)
            batch.extend(
                select(
                    a.task,
                    state["plan"],
                    rows + blocked + batch,
                    state["seed"],
                    count - len(batch),
                    prior,
                )
            )
            for i, r in enumerate(batch):
                r["id"] = len(rows) + i + 1
        if not batch:
            break
        with ThreadPoolExecutor(a.jobs) as pool:
            compiled = list(pool.map(lambda r: compile_one(root, state, r), batch))
        for row, exe in zip(batch, compiled):
            evaluate(exe, state, row)
            save(root / str(row["id"]) / "trial.json", row)
            rows.append(row)
            print(row["id"], row["action"], row["stage"], row.get("us", ""), flush=True)
        state.pop("confirmation", None)
        state["analysis"] = diagnose(state)
        save(root / "state.json", state)
        render(root, state)
        valid = [r for r in rows if r.get("us")]
        if valid:
            best = min(valid, key=lambda r: r["us"])
            save(root / "best.json", dict(task=a.task, plan=state["plan"], **best))
        if state["replay"] or all(r["stage"] == "build" for r in batch):
            break
    if a.confirm:
        baseline = next((r for r in rows if r["action"] == "baseline" and r.get("us")), None)
        others = [r for r in rows if r.get("us") and r is not baseline]
        if not baseline or not others:
            p.error("confirmation requires a passing baseline and challenger")
        challenger = min(others, key=lambda r: r["us"])
        binary = "run_kernel" if state["backend"] == "cpu" else "build/run_kernel"

        def comparison(width):
            def repeat(r):
                return measure(root / str(r["id"]) / binary, state, width)

            return confirm(baseline, challenger, repeat)

        widths = {str(n): comparison(n) for n in (64, 128, 256, 512)}
        state["confirmation"] = dict(
            baseline=baseline["id"],
            challenger=challenger["id"],
            widths=widths,
            accepted=all(v["accepted"] for v in widths.values()),
        )
        save(root / "state.json", state)
        render(root, state)
        print("confirmed:", state["confirmation"]["accepted"], flush=True)
    print(root / "index.html", flush=True)
    return 0 if any(r.get("us") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
