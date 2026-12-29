"""Public stress, optional captured tensors, and non-diagnostic private probes."""

import hashlib
import os
import secrets
import subprocess
from pathlib import Path

import numpy as np

from kernelmind.agents.plans import TASKS
from kernelmind.backends.build import runner_env
from kernelmind.tasks import reference, spec

_TOKEN = os.environ.pop("KM_INTERNAL_PROBE", None) or secrets.token_hex(16)


def contract(name):
    return dict(
        task=name,
        formula=TASKS[name][0],
        reference="task.reference/float64",
        inputs=spec(name).inputs,
        layout="C",
        dtype="float32",
        rows=[1, 1024],
        widths=[64, 128, 256, 512],
        outputs={
            "result": dict(
                atol=spec(name).atol,
                rtol=spec(name).rtol,
                finite=True,
                shape="rows,1 broadcast" if spec(name).row else "rows,n",
            )
        },
    )


def captures(name):
    if not os.getenv("KM_WORKLOAD_DIR"):
        return []
    root = Path(os.environ["KM_WORKLOAD_DIR"]) / name
    files = sorted(root.glob("*.npz"))
    if not files:
        raise ValueError("missing captured workloads for " + name)
    return files


def manifest(name):
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in captures(name)]


def load(path, name):
    with np.load(path, allow_pickle=False) as src:
        x = src["x"]
        y = src["y"] if spec(name).binary else np.zeros_like(x)
        if (
            x.ndim != 2
            or x.shape != y.shape
            or not 1 <= x.shape[0] <= 1024
            or x.shape[1] not in contract(name)["widths"]
        ):
            raise ValueError("invalid workload shape")
        for a in (x, y):
            if a.dtype != np.float32 or not a.flags.c_contiguous or not np.isfinite(a).all():
                raise ValueError("expected finite contiguous FP32 workload")
        return x, y


def matches(name, actual, x, y):
    c = contract(name)["outputs"]["result"]
    return (
        actual.shape == x.shape
        and np.isfinite(actual).all()
        and np.allclose(actual, reference(name, x, y), rtol=c["rtol"], atol=c["atol"])
    )


def probe(exe, name, x, y):
    p = subprocess.run(
        [str(exe), *map(str, x.shape)],
        env=runner_env(exe),
        input=x.tobytes() + y.tobytes(),
        capture_output=True,
        timeout=60,
    )
    return (
        not p.returncode
        and len(p.stdout) == x.nbytes
        and matches(name, np.frombuffer(p.stdout, dtype="f").reshape(x.shape), x, y)
    )


def stress(exe, name):
    x = np.zeros((6, 256), dtype="f")
    x[0, 0] = 64
    x[1, -1] = -64
    x[2, ::2] = 32
    x[2, 1::2] = -32
    x[3] = np.linspace(-0.001, 0.001, 256)
    x[4, :3] = [80, 80, -80]
    x[5] = np.arange(256) % 7 - 3
    if not probe(exe, name, x, np.roll(x, 1, axis=1)):
        raise ValueError("stress mismatch: sparse, alternating, ties or small values")
    for i, path in enumerate(captures(name)):
        if not probe(exe, name, *load(path, name)):
            raise ValueError("capture mismatch at index " + str(i))


def private_cases():
    rng = np.random.default_rng(int(_TOKEN, 16))
    for n in (64, 512):
        x = rng.uniform(-1, 1, (9, n)) * np.geomspace(0.0001, 5, 9)[:, None]
        x[rng.random(x.shape) < 0.35] = 0
        yield x.astype("f"), rng.normal(size=x.shape).astype("f")


def private(exe, name):
    try:
        for x, y in private_cases():
            if not probe(exe, name, x, y):
                raise ValueError()
    except (ValueError, OSError, subprocess.SubprocessError):
        raise ValueError("private check failed") from None
