"""Discover trusted task directories; reference modules load only for evaluation."""

import json
import math
import os
import re
import runpy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib
from kernelmind.paths import ASSETS


@dataclass(frozen=True)
class Task:
    directory: Path
    formula: str
    inputs: list
    row: bool
    atol: float
    rtol: float
    baseline: list

    @property
    def binary(self):
        return len(self.inputs) == 2


def discover(roots):
    registry = {}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"task root missing: {root}")
        for f in sorted(root.glob("*/task.toml")):
            data = tomllib.loads(f.read_text())
            d = f.parent
            if (
                data.get("schema_version") != 1
                or data.get("name") != d.name
                or not re.fullmatch("[a-z][a-z0-9_]*", d.name)
            ):
                raise ValueError(f"invalid task identifier or schema in {f}")
            if d.name in registry:
                raise ValueError(f"duplicate task {d.name}")
            cfg = data.get("kernelmind", {})
            if (
                cfg.get("inputs") not in (["x"], ["x", "y"])
                or cfg.get("output") not in ("row", "matrix")
                or not (d / "reference.py").is_file()
                or "ascendc" not in data.get("languages", [])
            ):
                raise ValueError(f"incomplete KernelMind contract in {d}")
            for k in ("atol", "rtol"):
                if type(cfg.get(k)) not in (int, float) or not math.isfinite(cfg[k]) or cfg[k] < 0:
                    raise ValueError(f"invalid {k} in {d}")
            registry[d.name] = Task(
                d,
                data["definition"],
                cfg["inputs"],
                cfg["output"] == "row",
                cfg["atol"],
                cfg["rtol"],
                json.loads((d / "baseline.json").read_text()),
            )
    return registry


roots = [ASSETS / "tasks"]
if os.getenv("KM_TASKS_DIR"):
    roots.append(Path(os.environ["KM_TASKS_DIR"]).resolve())
REGISTRY = discover(roots)
TASKS = {name: (t.formula, t.baseline) for name, t in REGISTRY.items()}


def spec(name):
    return REGISTRY[name]


@lru_cache(None)
def load_reference(name):
    return runpy.run_path(str(spec(name).directory / "reference.py"))["reference"]


def reference(name, x, y):
    out = load_reference(name)(x, y)
    if out.shape != ((len(x), 1) if spec(name).row else x.shape):
        raise ValueError("unexpected reference shape")
    return out
