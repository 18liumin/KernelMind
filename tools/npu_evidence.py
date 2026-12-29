"""Audit trusted smoke builds and export the original host timer samples."""

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

from kernelmind.backends.build import runner_env


def audit(root):
    state = json.loads((root / "state.json").read_text())
    if state["backend"] != "ascend" or state["task"] != "reducesum":
        raise ValueError("expected Ascend ReduceSum")
    results = []
    for row in state["rows"]:
        if row["stage"] != "passed":
            continue
        exe = root / str(row["id"]) / "build/run_kernel"
        expected = exe.parent / "lib/libkm_kernel.so"
        text = subprocess.check_output(
            ["ldd", str(exe)], env=runner_env(exe), text=True, timeout=15
        )
        match = re.search(r"^\s*libkm_kernel\.so\s+=>\s+(.+?)\s+\(0x", text, re.M)
        if not match or not expected.samefile(match.group(1)):
            raise ValueError(f"{exe}: wrong or unresolved libkm_kernel.so")
        samples = row["samples"]
        if len(samples) != 7 or not all(math.isfinite(x) and x > 0 for x in samples):
            raise ValueError("invalid timer samples")
        results.append(
            dict(
                id=row["id"],
                schedule=row["schedule"],
                samples_us=samples,
                library_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
            )
        )
    if not results:
        raise ValueError("no passing build")
    return dict(seed=state["seed"], repeats=state["repeats"], rows=results)


if __name__ == "__main__":
    search, replay = map(Path, sys.argv[1:])
    report = dict(
        timer="host synchronized microseconds per launch",
        search=audit(search),
        replay=audit(replay),
    )
    best = json.loads((search / "best.json").read_text())
    if (
        report["replay"]["seed"] != 123
        or report["replay"]["rows"][0]["schedule"] != best["schedule"]
    ):
        raise ValueError("replay seed or schedule mismatch")
    print(json.dumps(report, indent=2))
