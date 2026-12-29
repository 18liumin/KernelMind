"""Recompile saved plans without any model calls and summarize verification."""

import argparse
import json
import tempfile
from pathlib import Path

from kernelmind.paths import ROOT
from kernelmind.tasks import TASKS
from kernelmind.workflows.generate import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["cpu", "ascend"], default="cpu")
    args = parser.parse_args()
    base = ROOT / "runs"
    base.mkdir(exist_ok=True)
    suite = Path(tempfile.mkdtemp(prefix="examples-", dir=str(base)))
    summary = [
        "# KernelMind v1.1 · " + args.backend,
        "",
        "FP32 · seed 828 · 每个宽度 8 行 · 从任务目录回放",
        "",
        "|算子|通过的宽度数|最大绝对误差|详情|",
        "|---|---:|---:|---|",
    ]
    success = True
    for task in TASKS:
        raw = json.dumps(TASKS[task][1])
        ok = run(task, args.backend, "replay", 1, 828, suite, lambda *_: raw)
        success &= ok
        report = next(suite.glob(task + "-*/report.json"))
        cases = json.loads(report.read_text())["attempts"][0]["cases"]
        worst = max((c["max_abs"] for c in cases if c["max_abs"] is not None), default=None)
        count = sum(c["failures"] == 0 for c in cases)
        summary.append(f"|{task}|{count}/4|{worst}|[报告]({report.relative_to(suite)})|")
    (suite / "summary.md").write_text("\n".join(summary) + "\n")
    print(suite / "summary.md")
    raise SystemExit(0 if success else 1)
