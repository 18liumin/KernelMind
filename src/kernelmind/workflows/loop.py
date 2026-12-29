"""Fresh proposals and serial KDA evaluations with resumable, bounded search."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from kernelmind.agents.advisors import diagnose, validate_profile
from kernelmind.agents.plans import ask
from kernelmind.backends.ascend.codegen import generate
from kernelmind.backends.doctor import inspect
from kernelmind.bridge.cell import stage
from kernelmind.bridge.lease import devices
from kernelmind.evolution.selection import FIELDS, space
from kernelmind.judge.checks import contract, manifest
from kernelmind.records import fingerprint, save
from kernelmind.tasks import REGISTRY


def candidates(name):
    task = REGISTRY[name]
    seen = {generate(name, task.baseline)}
    result = {}
    for genes in space(name, task.baseline):
        schedule = dict(zip(FIELDS, genes))
        code = generate(name, task.baseline, **schedule)
        if code not in seen:
            seen.add(code)
            result[str(len(result) + 1)] = schedule
    return result


def choose(name, options, history, agent, signal="timing_only"):
    # The model can select a validated schedule but cannot supply executable code.
    if agent == "offline":
        valid = [r for r in history if "score" in r]
        initial = {"skip_y": True} if signal == "bandwidth" else {}
        best = max(valid, key=lambda r: r["score"], default={}).get("schedule", initial)
        return min(options, key=lambda k: sum(v != best.get(f) for f, v in options[k].items()))
    prompt = (
        "Select one Ascend C schedule for the best worst-width speedup. "
        "Return only its integer ID. No tools. "
        + json.dumps(
            dict(
                contract=contract(name),
                options=options,
                history=history[-8:],
                baseline_signal=signal,
            )
        )
    )
    try:
        key = ask(prompt).strip()
        if key in options:
            return key
    except (OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired):
        pass
    return None


def summarize(report, key, schedule, config, digest, exit_code):
    if (
        report["source_sha256"] != digest
        or report["task"] != config["task"]
        or report["backend"] != config["backend"]
        or report["captures"] != config["captures"]
        or report["env"] != config["env"]
        or report["contract"] != contract(config["task"])
    ):
        raise ValueError("submission and controller disagree on source, environment or contract")
    trials = report["trials"]
    if not trials or trials[0]["stage"] != "passed" or len(trials) != 2:
        raise RuntimeError("baseline failed or evaluation interrupted")
    row = dict(id=key, schedule=schedule, stage=trials[1]["stage"], sha256=digest)
    if row["stage"] == "passed":
        if exit_code:
            raise RuntimeError("confirmation interrupted")
        widths = report["confirmation"]["widths"]
        ratios = {n: widths[n]["median_ratio"] for n in ("64", "128", "256", "512")}
        row.update(
            ratios=ratios,
            score=min(ratios.values()),
            accepted=all(widths[n]["accepted"] for n in ratios),
        )
    return row


async def evaluate(root, config, key, schedule):
    from kernelmind.bridge.submission import submit

    name = config["task"]
    attempt = Path(tempfile.mkdtemp(prefix=f"candidate-{key}-", dir=root))
    cell = attempt / "cell"
    stage(name, cell)
    source = cell / "repo/solution/kernel.cpp"
    code = generate(name, REGISTRY[name].baseline, **schedule)
    source.write_text(code)
    args = SimpleNamespace(
        task=name,
        cell=cell,
        source=source,
        output=attempt,
        confirm=True,
        devices=config["device"],
        cpu=config["backend"] == "cpu",
        python=sys.executable,
        wait=60,
        timeout=900,
    )
    with tempfile.TemporaryDirectory() as tmp:
        rc = await submit(args, Path(tmp).resolve())
    files = list(attempt.glob("submit-*/submission.json"))
    if rc not in (0, 1) or len(files) != 1:
        raise RuntimeError(f"judge unavailable or interrupted (exit {rc}), see {attempt}")
    row = summarize(
        json.loads(files[0].read_text()),
        key,
        schedule,
        config,
        hashlib.sha256(code.encode()).hexdigest(),
        rc,
    )
    row["directory"] = attempt.name
    return row


async def run(root, config, budget, jobs, resume):
    file = root / "loop.json"
    if resume:
        state = json.loads(file.read_text())
        if state["config"] != config:
            raise ValueError("task, environment, agent or workload changed")
    else:
        state = dict(config=config, history=[], pending=[], winner=None)
        save(file, state)
    history = state["history"]
    name = config["task"]
    options = candidates(name)
    for row in history:
        del options[row["id"]]
    while len(history) < budget and options:
        if not state["pending"]:
            count = min(jobs, budget - len(history), len(options))
            groups = [dict(list(options.items())[i::count]) for i in range(count)]
            # Every proposer sees the same bounded feedback, never raw judge records.
            public = [
                {k: v for k, v in r.items() if k not in ("directory", "sha256")} for r in history
            ]
            signal = diagnose(dict(rows=[], profile=config.get("profile")))["signal"]
            with ThreadPoolExecutor(max_workers=count) as pool:
                keys = list(
                    pool.map(lambda g: choose(name, g, public, config["agent"], signal), groups)
                )
            if None in keys:
                raise RuntimeError("agent failed or returned an ID outside its options")
            state["pending"] = keys
            save(file, state)
        key = state["pending"][0]
        row = await evaluate(root, config, key, options.pop(key))
        history.append(row)
        state["pending"].pop(0)
        eligible = [r for r in history if r.get("accepted")]
        state["winner"] = max(eligible, key=lambda r: r["score"])["id"] if eligible else None
        save(file, state)
    print(json.dumps(dict(completed=len(history), winner=state["winner"], remaining=len(options))))
    return 0 if any(r["stage"] == "passed" for r in history) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=REGISTRY)
    p.add_argument("directory", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--profile", type=Path, help="normalized Ascend baseline counters")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--budget", type=int, default=4)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--agent", choices=["offline", "codex"], default="offline")
    a = p.parse_args()
    if a.budget < 1 or not 1 <= a.jobs <= 8:
        p.error("positive budget and 1..8 jobs required")
    try:
        from kda.tasks import VALID_LANGUAGES

        if "ascendc" not in VALID_LANGUAGES:
            raise ImportError()
    except ImportError:
        p.error("full KDA with Ascend C patch required (docs/BRIDGE.md)")
    backend = "cpu" if a.cpu else "ascend"
    if not inspect(backend)["ready"]:
        p.error("backend prerequisites missing: " + backend)
    device = os.getenv("KM_DEVICE", "0")
    if len(devices(device)) != 1:
        p.error("set KM_DEVICE to one logical device")
    config = dict(
        task=a.task,
        agent=a.agent,
        backend=backend,
        device=device,
        env=fingerprint(backend),
        captures=manifest(a.task),
        model=os.getenv("KM_MODEL") if a.agent == "codex" else None,
    )
    root = a.directory.resolve()
    try:
        if a.profile:
            config["profile"] = validate_profile(
                json.loads(a.profile.read_text()), dict(config, plan=REGISTRY[a.task].baseline)
            )
        if not a.resume:
            root.mkdir(parents=True, exist_ok=False)
        with (root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return asyncio.run(run(root, config, a.budget, a.jobs, a.resume))
    except (OSError, RuntimeError, ValueError) as e:
        p.error(str(e))
