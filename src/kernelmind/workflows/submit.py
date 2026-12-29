"""Compile a trusted single-file implementation and check it against a task baseline."""

import argparse
import hashlib
from pathlib import Path
import tempfile

from kernelmind.agents.advisors import confirm
from kernelmind.backends.doctor import inspect
from kernelmind.judge import checks
from kernelmind.judge.evaluator import compile_one, evaluate, measure
from kernelmind.paths import ROOT
from kernelmind.records import fingerprint, save
from kernelmind.tasks import TASKS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("source", type=Path, help="trusted kernel.cpp; runs with local permissions")
    parser.add_argument("--backend", choices=["cpu", "ascend"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--confirm", action="store_true")
    a = parser.parse_args(argv)
    if not inspect(a.backend)["ready"] or a.seed < 0:
        parser.error("check backend prerequisites and nonnegative seed")
    source = a.source.read_text()
    a.output.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="submit-" + a.task + "-", dir=str(a.output.resolve())))
    print(root, flush=True)
    state = dict(
        task=a.task,
        backend=a.backend,
        env=fingerprint(a.backend),
        seed=a.seed,
        plan=TASKS[a.task][1],
        repeats=30,
        captures=checks.manifest(a.task),
        contract=checks.contract(a.task),
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        trials=[],
    )
    binaries = {}
    for i, action in enumerate(("baseline", "submission"), 1):
        row = dict(id=i, action=action, schedule={})
        exe = compile_one(root, state, row, source=source if i == 2 else None)
        evaluate(exe, state, row)
        state["trials"].append(row)
        save(root / "submission.json", state)
        print(action, row["stage"], row.get("error", ""))
        if row["stage"] != "passed":
            return 1
        binaries[i] = exe
    if a.confirm:
        widths = {}
        for n in (64, 128, 256, 512):
            widths[str(n)] = confirm(
                *state["trials"], lambda r: measure(binaries[r["id"]], state, n)
            )
        state["confirmation"] = dict(
            widths=widths, accepted=all(v["accepted"] for v in widths.values())
        )
        save(root / "submission.json", state)
        print("confirmed:", state["confirmation"]["accepted"])
    return 0
