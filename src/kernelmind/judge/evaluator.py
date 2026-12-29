"""The verifier owns compilation, testing and timing; no strategy imports."""

import math
import statistics
import subprocess

import numpy as np

from kernelmind.backends.ascend.codegen import generate
from kernelmind.backends.build import build, runner_env
from kernelmind.judge import checks as judge
from kernelmind.judge.verify import cases, check_ood, swap3, verify


def measure(exe, state, width=512):
    x, y = next(pair for pair in cases(state["seed"]) if pair[0].shape[1] == width)
    x2 = np.roll(x, 3, axis=1) * np.float32(0.5)
    y2 = -y
    result = subprocess.run(
        [str(exe), "8", str(width), str(state["repeats"])],
        env=runner_env(exe),
        input=x.tobytes() + y.tobytes() + x2.tobytes() + y2.tobytes(),
        capture_output=True,
        timeout=120,
    )
    log = result.stderr.decode(errors="replace")
    if result.returncode or len(result.stdout) != 2 * x.nbytes:
        raise ValueError(
            f"benchmark rc={result.returncode} bytes={len(result.stdout)} " + log[-500:]
        )
    values = [float(line.split()[1]) for line in log.splitlines() if line.startswith("KM_US ")]
    if len(values) != 7 or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("invalid timer samples")
    actual, changed = np.frombuffer(result.stdout, dtype="f").reshape(2, *x.shape)
    if not judge.matches(state["task"], changed, x2, y2):
        raise ValueError("stale output after input rewrite")
    if not judge.matches(state["task"], actual, x, y):
        raise ValueError("benchmark output mismatch")
    return values


def compile_one(root, state, row, source=None):
    d = root / str(row["id"])
    d.mkdir(exist_ok=True)
    row["stage"] = "build"
    if source is None:
        source = generate(state["task"], state["plan"], **row["schedule"])
    (d / "kernel.cpp").write_text(source)
    try:
        return build(d, state["backend"])
    except (OSError, subprocess.SubprocessError) as e:
        row["error"] = str(e) + " " + (d / "build.log").read_text(errors="replace")[-800:]
        return None


def strict_gate(exe, state, row):
    """Opt-in strict pre-timing checks (Issue #21, rmsnorm only).

    Runs swap3 (same-buffer A->B->A rewrite regression) and check_ood
    (row-magnitude out-of-distribution regression) after the regular
    correctness gates and before benchmarking, so a candidate failing
    either check is never timed or selected. The failing stage is
    recorded in row["stage"]. Explicitly rejects non-rmsnorm tasks.
    Timing, the default protocol and the default evaluation path are
    unchanged when the option is off. Boundary: swap3 needs a runner
    built with the optional swaps argument; pre-8bb85be runners reject
    it at the strict_swap3 stage.
    """
    row["stage"] = "strict"
    if state["task"] != "rmsnorm":
        raise ValueError("strict checks only support rmsnorm")
    row["stage"] = "strict_swap3"
    row["strict_swap3"] = []
    swap3(exe, state["task"], state["seed"], results=row["strict_swap3"])
    row["stage"] = "strict_ood"
    row["strict_ood"] = []
    check_ood(exe, state["task"], state["seed"], results=row["strict_ood"])


def evaluate(exe, state, row):
    row["cases"] = []
    if not exe:
        return
    try:
        for i in range(2):
            row["stage"] = ("verify", "holdout")[i]
            verify(exe, state["task"], state["seed"] + i, row["cases"], ragged=bool(i))
        row["stage"] = "stress"
        if state.get("captures", []) != judge.manifest(state["task"]):
            raise ValueError("capture dataset changed")
        judge.stress(exe, state["task"])
        row["stage"] = "private"
        judge.private(exe, state["task"])
        if state.get("strict"):
            strict_gate(exe, state, row)
        row["stage"] = "benchmark"
        row["samples"] = measure(exe, state)
        row["us"] = statistics.median(row["samples"])
        row["stage"] = "passed"
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        row["error"] = str(e)
