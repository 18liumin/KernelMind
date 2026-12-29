import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from kernelmind.agents.plans import TASKS, propose
from kernelmind.backends.ascend.codegen import generate
from kernelmind.backends.build import build
from kernelmind.judge.verify import verify
from kernelmind.paths import ROOT


def run(name, backend, agent, attempts, seed, root, provider=propose):
    root.mkdir(exist_ok=True, parents=True)
    path = Path(tempfile.mkdtemp(prefix=name + "-", dir=str(root.resolve())))
    history = []
    report = dict(
        task=name, backend=backend, agent=agent, seed=seed, attempts=history, passed=False
    )
    for step in range(attempts if agent == "codex" else 1):
        d = path / str(step + 1)
        d.mkdir()
        record = dict(cases=[], stage="generate")
        try:
            raw = provider(name, history) if agent != "offline" else json.dumps(TASKS[name][1])
            (d / "response.txt").write_text(raw)
            record["stage"] = "validate"
            plan = json.loads(raw)
            src = generate(name, plan)
            record["plan"] = plan
            (d / "kernel.cpp").write_text(src)
            record["stage"] = "build"
            exe = build(d, backend)
            record["stage"] = "verify"
            report["passed"] = verify(exe, name, seed, record["cases"])
            record["stage"] = "passed"
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
            record["error"] = str(e)
            if record["stage"] == "build" and (d / "build.log").exists():
                record["error"] += " " + (d / "build.log").read_text()[-900:]
        history.append(record)
        (path / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(name, backend, step + 1, record["stage"], record.get("error", ""), path, flush=True)
        if report["passed"] or record["stage"] == "generate":
            break
    return report["passed"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=[*TASKS, "all"])
    p.add_argument("--agent", choices=["offline", "codex"], default="offline")
    p.add_argument("--backend", choices=["cpu", "ascend"], default="cpu")
    p.add_argument("--attempts", type=int, choices=range(1, 11), default=3)
    p.add_argument("--replay", type=Path, help="read a saved JSON plan instead of calling Codex")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    a = p.parse_args()
    if a.backend == "ascend" and not (os.getenv("ASCEND_HOME_PATH") and os.getenv("KM_SOC")):
        p.error("source CANN set_env.sh and set KM_SOC")
    if a.replay:
        if a.task == "all" or a.agent != "offline":
            p.error("replay requires one task and no agent flag")
        raw = a.replay.read_text()
        raise SystemExit(
            0 if run(a.task, a.backend, "replay", 1, a.seed, a.output, lambda *_: raw) else 1
        )
    ok = [
        run(t, a.backend, a.agent, a.attempts, a.seed, a.output)
        for t in (TASKS if a.task == "all" else [a.task])
    ]
    raise SystemExit(0 if all(ok) else 1)
